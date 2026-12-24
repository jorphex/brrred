"""Maya-XS trunk dimensions, synthetic routes and virtual memory only."""

import argparse
from collections import Counter
import csv
from itertools import chain
from random import Random
import sys

from benchmarks.deepseek_ceiling import online
from src.core.gguf import check
from src.models.deepseek.placement import DEVICES, Layer, Link, TOP
from src.models.deepseek.residency import Costs

EXPERTS = 384
WIDTH = 5120
BLOCKS = WIDTH*2304//256
# Saved Maya-XS header. IQ1_S packs 50 bytes per block, IQ2_XXS packs 66.
IQ2_DOWN = {2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15}
SIZES = tuple(BLOCKS*(100+(66 if i in IQ2_DOWN else 50)) for i in range(40))
OWNERS = tuple(i*len(DEVICES)//len(SIZES) for i in range(len(SIZES)))
PROFILE = 256
DECODE = 64


class ScaleLink(Link):
    row_bytes = WIDTH*4


def capacity(budget):
    # One more slot per owned layer costs this many bytes on each card.
    increments = [sum(s for d, s in zip(OWNERS, SIZES) if d == card) for card in DEVICES]
    slots = [min(EXPERTS, budget//step) for step in increments]
    return slots, [n*step for n, step in zip(slots, increments)]


def routes(scenario, layer):
    rng = Random(42+layer)
    ids = list(range(EXPERTS))
    rng.shuffle(ids)
    rows = []
    for pos in range(PROFILE+DECODE):
        if scenario == "uniform":
            picks = rng.sample(ids, TOP)
        else:
            if scenario == "shift" and pos == PROFILE+DECODE//2:
                ids[:256] = ids[128:256]+ids[:128]
            picks = rng.sample(ids[:128], TOP-1) + [rng.choice(ids[128:])]
            rng.shuffle(picks)
        rows.append(tuple(picks))
    return rows[:PROFILE], rows[PROFILE:]


def workload(scenario, slots):
    for i, (owner, size) in enumerate(zip(OWNERS, SIZES)):
        history, rows = routes(scenario, i)
        counts = Counter(chain.from_iterable(history))
        hot = sorted(range(EXPERTS), key=lambda e: (-counts[e], e))
        layout = [[] for _ in DEVICES]
        layout[owner] = hot[:slots[owner]][::-1]
        yield Layer(owner, layout), history, rows, size


def simulate(scenario, gib, rate):
    slots, used = capacity(gib*2**30)
    link = ScaleLink(rate, 2)
    totals = {}
    for layer, history, rows, size in workload(scenario, slots):
        costs = Costs(10, 40, link.ticks(size))
        results = online(layer, history, rows, costs, link, size, EXPERTS)
        for name, row in results.items():
            check(row["resident"]+row["cpu"]+row["staged"] == DECODE*TOP
                  and row["fill_bytes"] == row["staged"]*size, "inconsistent demand traffic")
            totals.setdefault(name, Counter()).update({
                k: row[k] for k in ("ticks", "resident", "cpu", "staged", "fill_bytes", "cpu_bytes")})
    for name, total in totals.items():
        yield dict(scenario=scenario, gib_per_card=gib, slots_per_layer="/".join(map(str, slots)),
                   used_bytes="/".join(map(str, used)), rate=rate, mode=name, decode_positions=DECODE, **total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("uniform", "concentrated", "shift"))
    args = parser.parse_args()
    rows = [row for gib in (20, 26) for kib in (32, 128, 512)
            for row in simulate(args.scenario, gib, kib*1024)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
