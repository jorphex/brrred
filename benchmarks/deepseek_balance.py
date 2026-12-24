"""Paired CPU splits on seeded, owner-local Maya-XS decode workloads."""

import argparse
from copy import deepcopy
import csv
import sys

from benchmarks.deepseek_scale import EXPERTS, SIZES, ScaleLink, capacity, workload
from src.core.gguf import check
from src.models.deepseek.balance import dispatch
from src.models.deepseek.layout import STREAMS
from src.models.deepseek.placement import _account, _totals
from src.models.deepseek.residency import Costs


SPLITS = ("local", "one", "best")
PIPELINE = ("serial", "early", "prefetch")


def replay(warm, rate, cpu, mode):
    link = ScaleLink(rate, 2)
    layers = [(deepcopy(layer), rows, size, Costs(10, cpu, link.ticks(size)))
              for layer, _, rows, size in warm]
    stats = _totals()
    moved = host_reads = 0
    pipeline = mode in PIPELINE
    split = "best" if pipeline else mode
    forecast = [None]*len(layers)
    copies = hits = used = victims = copied = hidden = boundaries = 0
    for pos in range(len(layers[0][1])):
        available = 0
        for i, (layer, rows, size, costs) in enumerate(layers):
            # Only the preceding layer's idle link tail can fund this copy.
            # The target's route is unknown until after the owner handoff.
            candidate = forecast[i]
            preload = mode == "prefetch" and candidate is not None and available >= costs.load
            if preload:
                victim, _ = layer.cache.popitem(last=False)
                layer.cache[candidate] = None
                copies += 1
                copied += size
                hidden += costs.load
            if pipeline and i and layer.owner != layers[i-1][0].owner:
                boundaries += 1
                stats["ticks"] += link.ticks(STREAMS*link.row_bytes)+link.sync
            picks = rows[pos]
            shared = costs.device if mode in ("early", "prefetch") else 0
            routed, timing = dispatch(layer, picks, costs, link, split, shared=shared)
            if preload:
                hits += candidate in picks
                victims += victim in picks
                used += any(device is not None and job.expert == candidate for device, job in routed)
            if mode == "prefetch":
                forecast[i] = next((e for e in picks if e not in layer.cache), None)
            moved += timing["moved"]
            host_reads += size*sum(device is None for device, _ in routed)
            available = _account(stats, layer.owner, routed, timing, costs, link, size, 0)
            if mode == "serial":
                stats["ticks"] += costs.device
    result = dict(ticks=stats["ticks"], moved=moved, cpu=stats["cpu"], staged=stats["staged"],
                  fill_bytes=stats["fill_bytes"], cpu_bytes=stats["cpu_bytes"], host_reads=host_reads)
    if pipeline:
        result.update(handoff_bytes=boundaries*STREAMS*link.row_bytes, prefetches=copies,
                      prefetch_hits=hits, prefetch_used=used, victim_hits=victims, prefetch_bytes=copied,
                      hidden_ticks=hidden, serialized_ticks=stats["ticks"]+hidden)
    return result


def sweep(overlap=False):
    modes = PIPELINE if overlap else SPLITS
    for scenario in ("uniform", "concentrated", "shift"):
        for gib in (20, 26):
            slots, _ = capacity(gib*2**30)
            warm = list(workload(scenario, slots))
            for rate in (32768, 131072, 524288):
                for cpu in (20, 40, 80):
                    results = [replay(warm, rate, cpu, mode) for mode in modes]
                    if overlap:
                        check(results[1]["ticks"] <= results[0]["ticks"], "shared work delayed execution")
                    else:
                        check(results[2]["ticks"] == min(r["ticks"] for r in results), "suboptimal split")
                    fallback = results[0]["cpu"]-results[0]["moved"]
                    for mode, row in zip(modes, results):
                        if mode != "prefetch":
                            check(row["fill_bytes"] == results[0]["fill_bytes"]
                                  and row["cpu"]-row["moved"] == fallback, "changed demand")
                        yield dict(scenario=scenario, gib_per_card=gib, rate=rate, cpu_ticks=cpu,
                                   mode=mode, host_bytes=sum(SIZES)*EXPERTS, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlap", action="store_true", help="compare shared work and next-layer copies")
    rows = list(sweep(parser.parse_args().overlap))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
