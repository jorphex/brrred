"""Offline simulation for small Maya 1.2.18 DS4_ROUTE_TRACE windows."""

from collections import OrderedDict
from itertools import chain
from typing import NamedTuple
import struct

from src.core.gguf import check


def _parse(data):
    check(len(data) <= 1 << 20, "trace exceeds small replay budget")
    pos = 0

    def read(n, code="i"):
        nonlocal pos
        size = n * (4 if code == "i" else 1)
        check(n >= 0 and pos + size <= len(data), "truncated trace")
        result = struct.unpack_from(f"<{n}{code}", data, pos)
        pos += size
        return result

    initial = {}
    requests = []
    while pos < len(data):
        tag, layer, n = read(3)
        check(layer >= 0, "negative layer")
        if tag == ord("P"):
            check(not requests and layer not in initial, "invalid initial placement")
            ids = read(n)
            check(len(set(ids)) == n and all(i >= 0 for i in ids), "invalid resident IDs")
            initial[layer] = ids
            continue
        check(tag == ord("R") and layer in initial and n > 0, "invalid request")
        k, = read(1)
        check(k > 0, "invalid expert count")
        ids = read(n*k)
        flags = read(n*k, "B")
        check(all(i >= 0 for i in ids) and all(f in (0, 1) for f in flags), "invalid selection")
        requests.append((layer, ids, flags))
    check(requests, "no selections")
    return initial, requests


def replay(data, expert_bytes):
    """Compare initial residency and per-layer LRU under equal, fixed-size slots."""
    check(type(expert_bytes) is int and expert_bytes > 0, "invalid expert size")
    initial, requests = _parse(data)
    lru = {layer: OrderedDict.fromkeys(ids) for layer, ids in initial.items()}
    fixed = {layer: set(ids) for layer, ids in initial.items()}
    picks = resident = fixed_hits = lru_hits = fills = 0
    for layer, ids, flags in requests:
        cache = lru[layer]
        for expert, flag in zip(ids, flags):
            picks += 1
            resident += flag
            fixed_hits += expert in fixed[layer]
            if expert in cache:
                lru_hits += 1
                cache.move_to_end(expert)
            elif cache:
                cache.popitem(last=False)
                cache[expert] = None
                fills += 1
    return {"budget_bytes": sum(map(len, initial.values())) * expert_bytes,
            "selections": picks, "recorded_hits": resident, "fixed_hits": fixed_hits,
            "lru_hits": lru_hits, "lru_fill_bytes": fills * expert_bytes}


class Costs(NamedTuple):
    device: int  # per selection
    cpu: int     # per selection
    load: int    # per whole expert


class Dispatch(NamedTuple):
    expert: int
    slots: list[int]  # flattened token-major picks, including repeated expert IDs
    lane: str


POLICIES = ("fixed", "lru", "split")


def schedule(cache, picks, policy, costs, *, score=None, rank=None, buffered=None):
    """One layer barrier. Mutate its ordered cache only for the chosen schedule."""
    groups = {}
    for slot, expert in enumerate(picks):
        groups.setdefault(expert, []).append(slot)
    if buffered is not None:
        check(rank is not None and buffered not in cache, "expected a separate decode buffer")
    if rank is not None:
        check(policy == "pcie" and all(len(slots) == 1 for slots in groups.values()),
              "prediction requires single-pick PCIe jobs")
        # Single-token jobs have equal cost. Release cold slots and run cold
        # hits first so hotter hits survive when a miss needs their slot.
        for expert in sorted(cache, key=rank.__getitem__, reverse=True):
            cache.move_to_end(expert)
        groups = dict(sorted(groups.items(), key=lambda item: rank[item[0]], reverse=True))
    hits = []
    missing = []
    release = {}
    device = 0
    if buffered in groups:
        # Consume the transient slot first. It never joins the eviction queue.
        hits.append(Dispatch(buffered, groups.pop(buffered), "resident"))
        device = costs.device
    for expert, slots in groups.items():
        if expert in cache:
            hits.append(Dispatch(expert, slots, "resident"))
            device += len(slots)*costs.device
            release[expert] = device
            cache.move_to_end(expert)
        else:
            missing.append(expert)

    # Stage high-reuse misses first. For a ranked decode row, the groups
    # above are coldest first, so reverse the misses to stage hot ones.
    if rank is None:
        missing.sort(key=lambda e: -len(groups[e]))
    else:
        missing.reverse()
    cpu = sum(len(groups[e]) for e in missing)*costs.cpu
    def objective(elapsed, count):
        if score is None:
            return elapsed
        return score(elapsed, (s for e in missing[count:] for s in groups[e]))

    best = (max(device, cpu), 0, 0, max(0, cpu-device), 0)
    minimum = objective(best[0], 0)
    if cache and policy != "fixed":
        dma = wait = 0
        # A staged expert can itself be evicted once its last use completes.
        for count, (expert, victim) in enumerate(zip(missing, chain(cache, missing)), 1):
            dma = max(dma, release.get(victim, 0)) + costs.load
            wait += max(0, dma-device)
            n = len(groups[expert])
            device = max(device, dma) + n*costs.device
            release[expert] = device
            cpu -= n*costs.cpu
            elapsed = max(device, cpu)
            candidate = objective(elapsed, count)
            if policy == "lru" or candidate < minimum:
                minimum = candidate
                best = elapsed, count, wait, max(0, cpu-device), dma

    elapsed, fills, wait, tail, dma_end = best
    if rank is not None and fills > len(cache):
        # Only the last cache-sized suffix of these equal-cost fills survives.
        missing[:fills] = missing[len(cache):fills] + missing[:len(cache)]
    jobs = hits
    for j, expert in enumerate(missing):
        if j < fills:
            cache.popitem(last=False)
            cache[expert] = None
        jobs.append(Dispatch(expert, groups[expert], "staged" if j < fills else "cpu"))
    return jobs, {"ticks": elapsed, "copy_wait_ticks": wait, "cpu_tail_ticks": tail,
                  "fills": fills, "dma_end": dma_end}


def simulate(initial, requests, expert_bytes, costs):
    """Compare validated (phase, layer, picks) requests at identical warm capacity."""
    check(type(expert_bytes) is int and expert_bytes > 0, "invalid expert size")
    check(all(type(v) is int and v > 0 for v in costs), "expected positive integer costs")
    caches = {policy: {layer: OrderedDict.fromkeys(ids) for layer, ids in initial.items()}
              for policy in POLICIES}
    phases = {}
    for phase, layer, picks in requests:
        picks = tuple(picks)  # Every policy must see the same input, including streamed batches.
        if phase not in phases:
            phases[phase] = {p: dict(resident=0, staged=0, cpu=0, fill_bytes=0, ticks=0,
                                     copy_wait_ticks=0, cpu_tail_ticks=0) for p in POLICIES}
        for policy, totals in phases[phase].items():
            jobs, timing = schedule(caches[policy][layer], picks, policy, costs)
            for job in jobs:
                totals[job.lane] += len(job.slots)
            totals["fill_bytes"] += timing["fills"]*expert_bytes
            for key in ("ticks", "copy_wait_ticks", "cpu_tail_ticks"):
                totals[key] += timing[key]
    return {"budget_bytes": sum(map(len, initial.values()))*expert_bytes,
            "expert_bytes": expert_bytes, "costs": costs._asdict(), "phases": phases}


def simulate_maya(data, expert_bytes, costs):
    """Keep the recorded R boundaries. No prompt/decode split is recorded."""
    initial, requests = _parse(data)
    return simulate(initial, (("window", layer, ids) for layer, ids, _ in requests),
                    expert_bytes, costs)
