"""Reconcile one isolated llama-server step log with one reference.py report."""

import argparse
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple

from benchmarks.reference import require


class Step(NamedTuple):
    task: int
    depth: int
    proposed: int
    verified: int
    accepted: int
    emitted: int
    draft_us: int
    decode_us: int
    post_us: int
    other_us: int


def analyze(report, lines):
    settings = report["result"]["generation_settings"]
    mode = settings["speculative.types"]
    require(mode in ("none", "draft-dflash2"), "expected target-only or DFlash2")
    draft = mode == "draft-dflash2"
    payloads = (line.partition("ENGINE_STEP ")[2] for line in lines if "ENGINE_STEP " in line)
    steps = (Step(*map(int, payload.split())) for payload in payloads)
    groups = [list(rows) for _, rows in groupby(steps, key=lambda row: row.task)]
    trials = report["trials"]
    warm = int(report["options"]["cache_prompt"])
    require(len(groups) == len(trials)+warm and trials, "wrong number of traced requests")
    require(all(a[0].task < b[0].task for a, b in zip(groups, groups[1:])), "task order changed")
    tokens = len(report["result"]["tokens"])
    require(tokens > 1, "no decode after first token")
    totals = dict.fromkeys(("draft_us", "decode_us", "post_us", "other_us"), 0)
    requests = []
    for rows, trial in zip(groups[warm:], trials, strict=True):
        counters = trial["counters"]
        require(sum(s.emitted for s in rows) == tokens-1 and
              counters["tokens_predicted_total"] == tokens, "wrong emitted count")
        for field, counter in (("proposed", "draft_tokens"), ("accepted", "accepted_tokens"),
                               ("verified", "drafts")):
            require(sum(getattr(s, field) for s in rows) ==
                  counters[f"spec_decode_num_{counter}_total"], f"wrong {field} count")
        rounds = []
        elapsed = proposed = 0
        for s in rows:
            require(min(s) >= 0 and s.verified in (0, 1), "invalid step")
            require((s.depth == 6 and s.proposed <= s.depth) if draft else
                  not (s.proposed or s.accepted or s.verified or s.draft_us), "wrong draft mode or depth")
            for name in totals:
                totals[name] += getattr(s, name)
                elapsed += getattr(s, name)
            proposed += s.proposed
            # A checkpoint restore emits nothing. Its replay finishes the same round.
            if not s.emitted:
                require(proposed and not (s.verified or s.accepted), "invalid restore")
                continue
            require(bool(proposed) == bool(s.verified) and s.accepted <= proposed,
                  "inconsistent verification")
            rounds.append(dict(us=elapsed, emitted=s.emitted, proposed=proposed, accepted=s.accepted))
            elapsed = proposed = 0
        require(not proposed, "missing replay")
        requests.append(dict(task=rows[0].task, rounds=rounds))
    require(not draft or any(r["proposed"] for t in requests for r in t["rounds"]),
          "no DFlash2 verification")
    count = (tokens-1)*len(trials)
    costs = {name: value/count for name, value in totals.items()}
    return dict(mode=mode, emitted=count, us_per_emitted=costs,
                largest_host_phase=max(costs, key=costs.get), requests=requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(errors="replace") as log:
        print(json.dumps(analyze(json.loads(args.report.read_bytes()), log), indent=2))
