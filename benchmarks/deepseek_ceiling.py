"""Decode cache policy comparisons with a common PCIe prefill."""

from collections import Counter
from copy import deepcopy
from itertools import chain

from benchmarks.deepseek import routes
from src.core.gguf import check
from src.models.deepseek.adaptive import Demand, admit
from src.models.deepseek.layout import EXPERTS
from src.models.deepseek.optimal import optimal, priorities
from src.models.deepseek.placement import Layer, Link, OWNERS, _step, _totals, placement
from src.models.deepseek.residency import Costs


def online(warm, history, rows, costs, link, size, experts):
    layers = {name: deepcopy(warm) for name in ("local", "frequency", "recent", "adaptive")}
    stats = {name: _totals() for name in layers}
    demand = Demand(experts)
    for picks in history:
        demand.observe(picks)
    for picks in rows:
        demand.observe(picks)
        recent = demand.rank(True)
        ranks = {"local": None, "frequency": demand.rank(False), "recent": recent, "adaptive": recent}
        for name, layer in layers.items():
            stage = admit(layer, picks, recent, costs, link, size) if name == "adaptive" else None
            _step(layer, picks, "pcie", costs, link, size, stats[name], ranks[name], stage=stage)
    return stats


def ceiling(warm, rows, costs, link, size):
    ticks, loads, path = optimal(warm, rows, costs, link, size)
    stats = _totals()
    for picks, (n, keep) in zip(rows, path, strict=True):
        _step(warm, picks, "pcie", costs, link, size, stats, priorities(keep), stage=n)
        check(warm.cache.keys() == keep, "oracle placement mismatch")
    check((stats["ticks"], stats["fill_bytes"]) == (ticks, loads*size), "oracle timing mismatch")
    return stats


def compare(prompt, layers, size, slots, link):
    check(prompt > 8, "prompt must extend beyond the eight profiling rows")
    costs = Costs(1, 4, max(3, link.ticks(size)))
    counts = [Counter(chain.from_iterable(rows[:8])) for rows in layers]
    initial = placement(counts, slots, True)
    prefill = _totals()
    totals = {}
    # Layer-local caches and serialized barriers allow summing independent replays.
    for owner, layout, rows in zip(OWNERS, initial, layers, strict=True):
        warm = Layer(owner, layout)
        for j in range(8, prompt, 8):
            picks = tuple(chain.from_iterable(rows[j:min(j+8, prompt)]))
            _step(warm, picks, "pcie", costs, link, size, prefill)
        stats = online(warm, rows[:prompt], rows[prompt:], costs, link, size, EXPERTS)
        stats["oracle"] = ceiling(warm, rows[prompt:], costs, link, size)
        for name, row in stats.items():
            check(row["ticks"] >= stats["oracle"]["ticks"], "oracle exceeded feasible cost")
            totals.setdefault(name, Counter()).update({k: row[k] for k in ("ticks", "fill_bytes", "cpu")})
    for name, row in totals.items():
        yield dict(mode=name, prefill_ticks=prefill["ticks"], decode_ticks=row["ticks"],
                   ticks=prefill["ticks"]+row["ticks"], decode_cpu=row["cpu"],
                   decode_loads=row["fill_bytes"]//size, weight_bytes=prefill["fill_bytes"]+row["fill_bytes"])


def cases(trace, size, slots, rate):
    prompt, layers = routes(trace)
    for row in compare(prompt, layers, size, slots, Link(rate, 2)):
        yield dict(expert_bytes=size, slots="/".join(map(str, slots)), rate=rate,
                   prefill_positions=prompt-8, decode_positions=len(layers[0])-prompt, **row)
