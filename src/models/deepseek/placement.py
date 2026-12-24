"""Three virtual devices, one CPU and one shared PCIe link. No device access."""

from collections import Counter, defaultdict, OrderedDict
from itertools import chain, product
from typing import NamedTuple

from src.core.gguf import check
from src.models.deepseek.layout import EXPERTS, RATIOS, TOP, WIDTH
from src.models.deepseek.residency import Dispatch, POLICIES, schedule

THREE_POLICIES = (*POLICIES, "pcie")
DEVICES = range(3)
OWNERS = tuple(i*len(DEVICES)//len(RATIOS) for i in range(len(RATIOS)))
ROW_BYTES = WIDTH*4


class Link(NamedTuple):
    bytes_per_tick: int
    sync: int
    row_bytes = ROW_BYTES

    def ticks(self, size):
        return (size+self.bytes_per_tick-1)//self.bytes_per_tick

    def activation(self, rows, picks):
        return self.ticks(rows*self.row_bytes) + self.ticks(picks*self.row_bytes)


def forecasts(rows, prompt):
    """Rank the next row after each observation, starting with the last prompt row."""
    history = Counter()
    successors = defaultdict(Counter)
    previous = frozenset()
    hits = Counter()
    result = {"frequency": [], "transition": []}
    for position, picks in enumerate(rows):
        if position >= prompt:
            hits["recent"] += sum(e in previous for e in picks)
            for name, ranks in result.items():
                hits[name] += sum(ranks[-1][e] < TOP for e in picks)
        successors[previous].update(picks)
        history.update(picks)
        previous = frozenset(picks)
        if position+1 >= prompt:
            for name, scores in (("frequency", history), ("transition", successors[previous])):
                ordered = sorted(range(EXPERTS), key=lambda e: (-scores[e], -history[e], e))
                result[name].append({e: rank for rank, e in enumerate(ordered)})
    return hits, result


def _ranked(counts, capacities):
    ranked = sorted(((i, e) for i in range(len(OWNERS)) for e in range(EXPERTS)),
                    key=lambda p: (-counts[p[0]][p[1]], p[1], p[0]))
    return ranked[:sum(capacities)]


def placement(counts, capacities, local):
    """Assign each hot (layer, expert) once. Both layouts use the same hot set."""
    remaining = list(capacities)
    slots = [[[] for _ in DEVICES] for _ in OWNERS]
    work = [[0]*len(DEVICES) for _ in OWNERS]

    def put(i, expert, device):
        remaining[device] -= 1
        slots[i][device].append(expert)
        work[i][device] += counts[i][expert]

    overflow = []
    for i, expert in _ranked(counts, capacities):
        home = OWNERS[i]
        if local and remaining[home]:
            put(i, expert, home)
        else:
            overflow.append((i, expert))
    # Reserve local slots before placing spillover from another layer.
    for i, expert in overflow:
        available = (d for d in DEVICES if remaining[d])
        device = min(available, key=lambda d: (work[i][d], d != OWNERS[i], -remaining[d], d))
        put(i, expert, device)
    return [[ids[::-1] for ids in layer] for layer in slots]


class Layer:
    """Only the owner's slots can be replaced. Peer experts stay pinned."""

    def __init__(self, owner, slots):
        self.owner = owner
        self.cache = OrderedDict.fromkeys(slots[owner])
        self.peers = {e: d for d, ids in enumerate(slots) if d != owner for e in ids}

    def candidate(self, rank):
        missing = (e for e in rank if rank[e] < TOP and e not in self.cache and e not in self.peers)
        return min(missing, key=rank.__getitem__, default=None)

    def prefetch(self, rank, available, costs, *, temporary=False):
        """Return the loaded expert and any owner slot it displaced."""
        if available < costs.load:
            return None
        expert = self.candidate(rank)
        if expert is None:
            return None
        if temporary:
            return expert, None
        if not self.cache:
            return None
        victim = max(self.cache, key=rank.__getitem__)
        if rank[expert] >= rank[victim]:
            return None
        del self.cache[victim]
        self.cache[expert] = None
        return expert, victim

    def route(self, picks, policy, costs, link=None, *, rank=None, buffered=None, stage=None):
        if rank is not None:
            check(len(picks) == len(set(picks)) == TOP, "prediction requires one decode row")
        remote = {}
        local = []
        for slot, expert in enumerate(picks):
            if expert in self.peers:
                remote.setdefault(expert, []).append(slot)
            else:
                local.append(slot)

        score = None
        if stage is not None:
            # Replay a specific legal decode decision. Timing still comes from
            # the normal scheduler, including any reuse of newly filled slots.
            misses = sum(picks[s] not in self.cache for s in local)
            check(policy == "pcie" and rank is not None and buffered is None and link is not None
                  and type(stage) is int and 0 <= stage <= (misses if self.cache else 0),
                  "invalid decode fill count")

            def score(elapsed, cpu_slots):
                return int(sum(1 for _ in cpu_slots) != misses-stage)
        elif policy == "pcie":
            check(link is not None, "PCIe scheduling requires link costs")
            peer_work = [0]*len(DEVICES)
            for expert, slots in remote.items():
                peer_work[self.peers[expert]] += len(slots)*costs.device
            peer_ticks = max(peer_work)

            def score(elapsed, cpu_slots):
                # Peer messages are identical for every staging choice. A CPU
                # round trip can disappear, as can a CPU-only barrier.
                rows = [local[s]//TOP for s in cpu_slots]
                transfer = link.activation(len(set(rows)), len(rows))
                sync = link.sync if remote or rows else 0
                return max(elapsed, peer_ticks) + transfer + sync

        jobs, timing = schedule(self.cache, (picks[s] for s in local), policy, costs,
                                score=score, rank=rank, buffered=buffered)
        routed = [(self.peers[e], Dispatch(e, slots, "peer")) for e, slots in remote.items()]
        for job in jobs:
            device = None if job.lane == "cpu" else self.owner
            routed.append((device, job._replace(slots=[local[s] for s in job.slots])))
        return routed, timing


def _account(totals, owner, routed, timing, costs, link, expert_bytes, buffer_release):
    by_device = [0]*len(DEVICES)
    inputs = {}
    outputs = {}
    for device, job in routed:
        n = len(job.slots)
        if device is None:
            totals["cpu"] += n
        else:
            by_device[device] += n
            totals[job.lane] += n
        if device != owner:
            # Send x once per token and destination, return one FP32 term per pick
            # so the owner can sum in router order without a partial reduction.
            inputs.setdefault(device, set()).update(s//TOP for s in job.slots)
            outputs[device] = outputs.get(device, 0)+n

    # Serialize scatter and gather around the concurrent compute interval.
    transfer = 0
    for device, rows in inputs.items():
        send, receive = len(rows)*link.row_bytes, outputs[device]*link.row_bytes
        transfer += link.activation(len(rows), outputs[device])
        totals["cpu_bytes" if device is None else "peer_bytes"] += send+receive
    for d in DEVICES:
        totals["device_picks"][d] += by_device[d]
    parallel = max(timing["ticks"], max(by_device)*costs.device)
    sync = link.sync if inputs else 0
    totals["fill_bytes"] += timing["fills"]*expert_bytes
    totals["copy_wait_ticks"] += timing["copy_wait_ticks"]
    totals["activation_ticks"] += transfer
    totals["parallel_ticks"] += parallel
    totals["sync_ticks"] += sync
    totals["ticks"] += transfer+parallel+sync
    # The link and the destination slot must both be free for the whole copy.
    return parallel-max(timing["dma_end"], buffer_release)


def _totals():
    return dict(device_picks=[0]*len(DEVICES), resident=0, peer=0, staged=0,
                cpu=0, peer_bytes=0, cpu_bytes=0, fill_bytes=0,
                activation_ticks=0, parallel_ticks=0, copy_wait_ticks=0,
                sync_ticks=0, ticks=0)


def _step(layer, picks, policy, costs, link, expert_bytes, totals, rank=None, *,
          buffered=None, next_owner=None, stage=None):
    routed, timing = layer.route(picks, policy, costs, link, rank=rank, buffered=buffered, stage=stage)
    release = costs.device if next_owner == layer.owner and buffered in picks else 0
    return _account(totals, layer.owner, routed, timing, costs, link, expert_bytes, release)


def joint_placement(profile, batch, capacities, policy, costs, link, expert_bytes):
    """Fit the validated prefix as batched prefill then single-token decode."""
    counts = [Counter(chain.from_iterable(rows)) for rows in profile]
    ranked = _ranked(counts, capacities)
    states = {(0, 0, 0): (0, 0, [])}
    for i, rows in enumerate(profile):
        hot = [e for layer, e in reversed(ranked) if layer == i]
        groups = [tuple(chain.from_iterable(rows[j:j+batch])) for j in range(0, len(rows), batch)]
        options = {}
        for assignment in product(DEVICES, repeat=len(hot)):
            used = tuple(assignment.count(d) for d in DEVICES)
            if any(u > c for u, c in zip(used, capacities)):
                continue
            slots = [[] for _ in DEVICES]
            for expert, device in zip(hot, assignment):
                slots[device].append(expert)
            layer = Layer(OWNERS[i], slots)
            totals = _totals()
            for picks in groups:
                _step(layer, picks, policy, costs, link, expert_bytes, totals)
            prefill = totals["ticks"]
            for picks in rows:
                _step(layer, picks, policy, costs, link, expert_bytes, totals)
            score = (totals["ticks"], totals["ticks"]-prefill, slots)
            if used not in options or score < options[used]:
                options[used] = score

        # Layer barriers serialize time and each cache is private. Only the
        # three occupied slot counts constrain the remaining layers.
        following = {}
        for prior, (elapsed, singles, layout) in states.items():
            for used, (ticks, decode, slots) in options.items():
                key = tuple(a+b for a, b in zip(prior, used))
                if any(u > c for u, c in zip(key, capacities)):
                    continue
                candidate = (elapsed+ticks, singles+decode, layout+[slots])
                if key not in following or candidate < following[key]:
                    following[key] = candidate
        states = following
    total, decode, initial = min(states.values())
    return initial, dict(prefill=total-decode, decode=decode)


def _resident(layers):
    cards = [set() for _ in DEVICES]
    for i, layer in enumerate(layers):
        cards[layer.owner].update((i, e) for e in layer.cache)
        for expert, device in layer.peers.items():
            cards[device].add((i, expert))
    return cards


def _transition(placements, boundary, policy, expert_bytes, costs, link):
    # Drop obsolete slots first. Reload missing weights from the host, even
    # when a peer has a copy, so swaps need no spare device memory.
    source = boundary["balanced", policy]
    target = boundary["local", policy]
    reloads = [len(target[d]-source[d]) for d in DEVICES]
    fills = sum(reloads)
    transition = fills*costs.load + (link.sync if fills else 0)

    # The target includes the local policy's LRU order, which costs no weight
    # traffic to restore. Its decode replay is therefore identical.
    local = placements["local"]["phases"]
    balanced = placements["balanced"]["phases"]
    prefill = balanced["prefill"][policy]["ticks"]
    decode = local["decode"][policy]["ticks"]
    return dict(prefill_ticks=prefill, reloads=reloads, reload_bytes=fills*expert_bytes,
                transition_ticks=transition, decode_ticks=decode, ticks=prefill+transition+decode,
                local_ticks=local["prefill"][policy]["ticks"]+decode,
                balanced_ticks=prefill+balanced["decode"][policy]["ticks"])


def simulate_three(counts, requests, expert_bytes, budgets, costs, link, *,
                   profile=None, batch=1, predictions=None, overlap=False, buffers=None):
    """Replay validated fixture requests. Budgets exclude all non-expert memory."""
    check(len(budgets) == 3 and all(type(b) is int and b >= 0 for b in budgets),
          "expected three nonnegative byte budgets")
    check(all(type(v) is int and v > 0 for v in (*costs, link.bytes_per_tick, expert_bytes))
          and type(link.sync) is int and link.sync >= 0, "invalid transfer or compute cost")
    capacities = [b//expert_bytes for b in budgets]
    if buffers is not None:
        check(len(buffers) == len(DEVICES) and
              all(type(b) is int and b in (0, 1) and b <= c for b, c in zip(buffers, capacities)),
              "each card needs space for its zero or one buffer")
        overlap = True
    check(not overlap or predictions is not None, "overlap requires forecasts")
    costs = costs._replace(load=max(costs.load, link.ticks(expert_bytes)))
    result = dict(budgets=budgets, owners=OWNERS, expert_bytes=expert_bytes,
                  costs=costs._asdict(), link=link._asdict(), placements={})
    batches = [(phase, i, tuple(picks)) for phase, i, picks in requests]

    def replay(initial, policy, method=None, prefetch=False, reserved=None):
        if method is not None:
            rankings = [iter(layer[method]) for layer in predictions]
            prior = [next(rows) for rows in rankings]
        previous = None
        available = 0
        layers = [Layer(owner, slots) for owner, slots in zip(OWNERS, initial)]
        phases = {}
        boundary = None
        for phase, i, picks in batches:
            if phase == "decode" and boundary is None:
                boundary = _resident(layers)
            if phase not in phases:
                phases[phase] = _totals()
                if prefetch and phase == "decode":
                    phases[phase].update(windows=0, prefetches=0, prefetch_hits=0, victim_hits=0)
            totals = phases[phase]
            rank = buffered = None
            if method is not None and phase == "decode":
                enabled = reserved is None or reserved[OWNERS[i]]
                if prefetch and enabled and previous == i-1 and available >= costs.load:
                    totals["windows"] += 1
                    move = layers[i].prefetch(prior[i], available, costs, temporary=reserved is not None)
                    if move is not None:
                        expert, victim = move
                        totals["prefetches"] += 1
                        totals["prefetch_hits"] += expert in picks
                        if victim is None:
                            buffered = expert
                        else:
                            totals["victim_hits"] += victim in picks
                # Only after prefetch is the target route known.
                rank = prior[i] = next(rankings[i])
            next_owner = OWNERS[i+1] if i+1 < len(OWNERS) else None
            available = _step(layers[i], picks, policy, costs, link, expert_bytes, totals, rank,
                              buffered=buffered, next_owner=next_owner)
            previous = i if phase == "decode" else None
        return phases, boundary

    def used_bytes(initial):
        return [sum(len(layer[d]) for layer in initial)*expert_bytes for d in DEVICES]

    boundary = {}
    for name in ("local", "balanced"):
        initial = placement(counts, capacities, name == "local")
        phases = {}
        for policy in THREE_POLICIES:
            stats, resident = replay(initial, policy)
            if resident is not None:
                boundary[name, policy] = resident
            for phase, totals in stats.items():
                phases.setdefault(phase, {})[policy] = totals
        result["placements"][name] = dict(initial=initial, used_bytes=used_bytes(initial), phases=phases)
    result["balanced_to_local"] = {}
    if boundary and batches[0][0] == "prefill":
        for policy in THREE_POLICIES:
            result["balanced_to_local"][policy] = _transition(
                result["placements"], boundary, policy, expert_bytes, costs, link)

    def compare(initial, report, reserved=None):
        report["prediction"] = {}
        if overlap:
            report["overlap"] = {}
        if not boundary:
            return
        for method in predictions[0]:
            phases, _ = replay(initial, "pcie", method)
            report["prediction"][method] = phases["decode"]
            if overlap:
                phases, _ = replay(initial, "pcie", method, prefetch=True, reserved=reserved)
                totals = phases["decode"]
                totals["prefetch_bytes"] = totals["prefetches"]*expert_bytes
                totals["weight_bytes"] = totals["fill_bytes"]+totals["prefetch_bytes"]
                totals["overlap_ticks"] = totals["prefetches"]*costs.load
                totals["serialized_ticks"] = totals["ticks"]+totals["overlap_ticks"]
                report["overlap"][method] = totals

    if predictions is not None:
        compare(result["placements"]["local"]["initial"], result)
    if buffers is not None:
        initial = placement(counts, [c-b for c, b in zip(capacities, buffers)], True)
        resident = used_bytes(initial)
        reserved = [b*expert_bytes for b in buffers]
        phases, _ = replay(initial, "pcie")
        buffered = dict(initial=initial, resident_bytes=resident, buffer_bytes=reserved,
                        used_bytes=[a+b for a, b in zip(resident, reserved)],
                        prefill=phases.get("prefill", {}))
        compare(initial, buffered, buffers)
        result["buffered"] = buffered
    if profile is not None:
        result["joint"] = {}
        fixed = joint_placement(profile, batch, capacities, "fixed", costs, link, expert_bytes)
        # When all experts fit, neither policy has any misses to schedule.
        pcie = fixed if sum(capacities) >= len(OWNERS)*EXPERTS else joint_placement(
            profile, batch, capacities, "pcie", costs, link, expert_bytes)
        for policy, (initial, ticks) in (("fixed", fixed), ("pcie", pcie)):
            phases, _ = replay(initial, policy)
            result["joint"][policy] = dict(initial=initial, used_bytes=used_bytes(initial),
                                           profile_ticks=ticks, phases=phases,
                                           ticks=sum(row["ticks"] for row in phases.values()))
    return result
