"""Offline, exact decode oracle for the eight-expert fixture only."""

from itertools import combinations, product

from src.core.gguf import check
from src.models.deepseek.layout import EXPERTS, TOP
from src.models.deepseek.placement import DEVICES, Layer, _step, _totals


def successors(resident, requested, fills):
    """All reachable slot sets under the scheduler's idle-before-hit eviction rule."""
    idle = resident-requested
    hits = resident & requested
    missing = requested-resident
    remaining = max(0, len(resident)-fills)
    keep_hits = min(remaining, len(hits))
    for a, b, c in product(combinations(sorted(idle), remaining-keep_hits),
                           combinations(sorted(hits), keep_hits),
                           combinations(sorted(missing), len(resident)-remaining)):
        yield frozenset(a+b+c)


def priorities(keep):
    # Higher priority keeps hits and idle slots, and stages misses first.
    # On overflow the scheduler rotates the hottest fills into the surviving suffix.
    return {e: e if e in keep else e+EXPERTS for e in range(EXPERTS)}


def optimal(layer, rows, costs, link, size):
    """Return (ticks, loads, decisions) from this layer's actual warm state."""
    universe = set(range(EXPERTS))
    check(layer.cache.keys() <= universe and layer.peers.keys() <= universe,
          "oracle restricted to the tiny fixture")
    states = {frozenset(layer.cache): (0, 0, ())}
    times = {}
    for picks in rows:
        check(len(picks) == len(set(picks)) == TOP and set(picks) <= universe, "invalid oracle row")
        local = set(picks)-layer.peers.keys()
        remote = tuple(sum(layer.peers.get(e) == d for e in picks) for d in DEVICES)
        following = {}
        for resident, (ticks, loads, path) in states.items():
            hits = len(local & resident)
            for n in range(1+(len(local)-hits if resident else 0)):
                # For single-token requests all jobs cost the same. Identities
                # affect future hits but not the timing of this fill count.
                key = remote, hits, n
                if key not in times:
                    trial = Layer(layer.owner, [[], [], []])
                    trial.cache.update(dict.fromkeys(resident))
                    trial.peers = layer.peers
                    stats = _totals()
                    _step(trial, picks, "pcie", costs, link, size, stats, priorities(()), stage=n)
                    times[key] = stats["ticks"]
                score = ticks+times[key], loads+n
                for keep in successors(resident, local, n):
                    if keep not in following or score < following[keep][:2]:
                        following[keep] = (*score, path+((n, keep),))
        states = following
    return min(states.values(), key=lambda state: state[:2])
