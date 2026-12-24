"""Paired short and long runs on the reduced DeepSeek CPU fixture."""

import argparse
import csv
from itertools import product
from pathlib import Path
import subprocess
import sys

from benchmarks.deepseek import expert_size, native_trace, report
from benchmarks.deepseek_ceiling import cases as ceiling_cases
from src.core.gguf import check
from src.models.deepseek.placement import Link
from src.models.deepseek.residency import Costs

LIMITS = (12, 40)
PROMPTS = {
    "prose": "The river runs east.",
    "code": "for i in range(10):\n",
    "multilingual": "café 東京 🎹",
    "repetition": "abc "*6,
    "numbers": "0123456789abcdef ",
    "json": '{"items":[1,2,3]}',
}


def paired(short, long):
    """Require both native sessions to agree up to the shorter stop."""
    runs = []
    for trace, limit in zip((short, long), LIMITS):
        steps, _, tail = trace.partition("\noutput ")
        output, raw, stop = tail.splitlines()
        ids = tuple(map(int, output.split()))
        check(stop in ("eos 0", "eos 1") and raw.split()[:1] == ["bytes"], "invalid trace footer")
        eos = stop == "eos 1"
        check(0 < len(ids) <= limit and (eos or len(ids) == limit), "invalid generation length")
        runs.append((steps+"\n", ids, raw.split()[1:], eos))
    (steps, ids, raw, eos), (full, output, data, ended) = runs
    check(full.startswith(steps) and ids == output[:LIMITS[0]] and raw == data[:len(raw)]
          and eos == (ended and len(output) <= LIMITS[0]), "short and long traces diverged")
    return ("eos" if eos else "limit", "eos" if ended else "limit")


def metrics(prefill, decode):
    ticks = decode.get("ticks", 0)
    return dict(prefill_ticks=prefill["ticks"], decode_ticks=ticks, ticks=prefill["ticks"]+ticks,
                weight_bytes=prefill["fill_bytes"]+decode.get("fill_bytes", 0)+decode.get("prefetch_bytes", 0),
                prefetches=decode.get("prefetches", 0), prefetch_hits=decode.get("prefetch_hits", 0),
                victim_hits=decode.get("victim_hits", 0))


def cases(trace, size, slots, rate):
    budgets = [size*s for s in slots]
    masks = product(*(range(2) if n else range(1) for n in slots))
    baseline = True
    for mask in masks:
        if not any(mask):
            continue
        result = report(trace, size, None, 8, 8, Costs(1, 4, 3), budgets=budgets,
                        link=Link(rate, 2), buffers=mask)
        common = dict(expert_bytes=size, slots="/".join(map(str, slots)), rate=rate,
                      prefill_positions=result["prefill_positions"], decode_positions=result["decode_positions"])
        if baseline:
            # The full-cache controls are identical for every reservation.
            phases = result["placements"]["local"]["phases"]
            prefill = phases["prefill"]["pcie"]
            local = phases.get("decode", {}).get("pcie", {})
            yield dict(common, method="none", buffers="000", mode="local", **metrics(prefill, local))
            for method in ("frequency", "transition"):
                for mode, source in (("predict", "prediction"), ("replace", "overlap")):
                    yield dict(common, method=method, buffers="000", mode=mode,
                               **metrics(prefill, result[source].get(method, {})))
            baseline = False
        buffered = result["buffered"]
        for method in ("frequency", "transition"):
            for mode, source in (("idle", "prediction"), ("buffer", "overlap")):
                yield dict(common, method=method, buffers="".join(map(str, mask)), mode=mode,
                           **metrics(buffered["prefill"], buffered[source].get(method, {})))


def sweep(native, fixture, *, ceiling=False):
    evaluate = ceiling_cases if ceiling else cases
    size = expert_size(fixture)
    for name, text in PROMPTS.items():
        traces = [native_trace(native, fixture, text, limit) for limit in LIMITS]
        stops = paired(*traces)
        for limit, trace, stop in zip(LIMITS, traces, stops):
            for slots in ((8, 8, 4), (10, 10, 0), (16, 16, 8)):
                for rate in (128, 1024, 4096):
                    for row in evaluate(trace, size, slots, rate):
                        yield dict(workload=name, limit=limit, stop=stop, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--ceiling", action="store_true", help="compare adaptive decode with the offline optimum")
    args = parser.parse_args()
    try:
        rows = list(sweep(args.native, args.fixture, ceiling=args.ceiling))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
