"""Replay synthetic native DeepSeek routes with explicit, hypothetical lane costs."""

import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path
import subprocess

from src.core.gguf import GGUF, check
from src.models.deepseek.layout import CONTEXT, EXPERTS, Layout, RATIOS, TOP
from src.models.deepseek.placement import Link, forecasts, simulate_three
from src.models.deepseek.residency import Costs, simulate


def native_trace(native, fixture, prompt, tokens):
    check(0 < tokens <= CONTEXT, "invalid generation budget")
    return subprocess.check_output([native.resolve(strict=True), fixture, prompt,
                                    "--seed", "42", "--tokens", str(tokens), "--trace"],
                                   text=True, timeout=30)


def expert_size(path):
    file = GGUF(path)
    Layout().load(file)
    sizes = {sum(len(file.tensors[f"blk.{i}.ffn_{op}_exps.weight"].data)
                 for op in ("gate", "up", "down")) // EXPERTS for i in range(len(RATIOS))}
    check(len(sizes) == 1, "expected equal routed expert sizes")
    return sizes.pop()


def routes(trace):
    prompt = output = 0
    layers = [[] for _ in RATIOS]
    count = 0
    for line in trace.splitlines():
        name, _, rest = line.partition(" ")
        if name == "prompt":
            check(not prompt and not count, "unexpected prompt")
            prompt = len(rest.split())
        elif name.startswith("ffn_moe_topk-"):
            i = count % len(layers)
            check(prompt and not output and name == f"ffn_moe_topk-{i}", "unexpected route order")
            ids = tuple(map(int, rest.split()))
            check(len(ids) == len(set(ids)) == TOP and all(0 <= e < EXPERTS for e in ids),
                  "invalid expert IDs")
            layers[i].append(ids)
            count += 1
        elif name == "output":
            check(not output, "duplicate output")
            output = len(rest.split())
    # The first sampled token uses the last prompt logits. The final ID isn't fed back.
    check(prompt and output and prompt+output <= CONTEXT and
          count == (prompt+output-1)*len(layers), "incomplete route trace")
    return prompt, layers


def report(trace, expert_bytes, slots, profile, batch, costs, *,
           budgets=None, link=None, joint=False, predict=False, overlap=False, buffers=None):
    prompt, layers = routes(trace)
    check(0 < profile < prompt and 0 < batch <= CONTEXT, "invalid profile length or batch size")
    prefix = [layer[:profile] for layer in layers]
    counts = [Counter(chain.from_iterable(rows)) for rows in prefix]

    def requests():
        for start in range(profile, prompt, batch):
            end = min(start+batch, prompt)
            for i, layer in enumerate(layers):
                yield "prefill", i, chain.from_iterable(layer[start:end])
        for pos in range(prompt, len(layers[0])):
            for i, layer in enumerate(layers):
                yield "decode", i, layer[pos]

    if budgets is not None:
        check(slots is None and link is not None, "three budgets require PCIe costs instead of slots")
        predictions = None
        if predict or overlap or buffers is not None:
            hits, predictions = zip(*(forecasts(rows, prompt) for rows in layers))
        result = simulate_three(counts, requests(), expert_bytes, budgets, costs, link,
                                profile=prefix if joint else None, batch=batch, predictions=predictions,
                                overlap=overlap, buffers=buffers)
        if predictions is not None:
            result["forecast_hits"] = dict(sum(hits, Counter()))
    else:
        check(not (joint or predict or overlap) and buffers is None, "placement experiments require three budgets")
        check(link is None and type(slots) is int and 0 <= slots <= EXPERTS,
              "expected slots without PCIe costs")
        initial = {}
        for i, freq in enumerate(counts):
            hot = sorted(range(EXPERTS), key=lambda e: (-freq[e], e))[:slots]
            initial[i] = hot[::-1]  # coldest first for eviction
        result = simulate(initial, requests(), expert_bytes, costs)
        result["initial"] = initial
    result.update(profile=profile, batch=batch, prefill_positions=prompt-profile,
                  decode_positions=len(layers[0])-prompt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="local engine-cpu executable")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=12, help="maximum generated IDs including EOS")
    capacity = parser.add_mutually_exclusive_group(required=True)
    capacity.add_argument("--slots", type=int, help="resident experts per layer")
    capacity.add_argument("--budgets", type=int, nargs=3, metavar=("GPU0", "GPU1", "GPU2"),
                          help="routed expert bytes available per virtual device")
    parser.add_argument("--pcie", type=int, nargs=2, metavar=("BYTES_PER_TICK", "SYNC_TICKS"),
                        help="shared link and layer barrier costs, required with --budgets")
    parser.add_argument("--buffers", type=int, nargs=3, choices=(0, 1), metavar=("GPU0", "GPU1", "GPU2"),
                        help="reserve zero or one expert slot per card for prefetch, includes --overlap")
    parser.add_argument("--overlap", action="store_true",
                        help="try one next-layer prefetch during decode, includes --predict")
    parser.add_argument("--predict", action="store_true",
                        help="compare next-route forecasts for local PCIe decode with --budgets")
    parser.add_argument("--joint", action="store_true",
                        help="fit a single placement for both phases with --budgets")
    parser.add_argument("--profile", type=int, required=True, help="prompt tokens for placement only")
    parser.add_argument("--batch", type=int, required=True, help="positions per prefill group")
    parser.add_argument("--costs", type=int, nargs=3, required=True, metavar=("DEVICE", "CPU", "LOAD"),
                        help="ticks per device pick, CPU pick and expert transfer")
    args = parser.parse_args()
    if (args.budgets is None) != (args.pcie is None):
        parser.error("--budgets and --pcie must be used together")
    if (args.joint or args.predict or args.overlap or args.buffers is not None) and args.budgets is None:
        parser.error("placement experiments require --budgets")
    try:
        size = expert_size(args.fixture)
        trace = native_trace(args.native, args.fixture, args.prompt, args.tokens)
        result = report(trace, size, args.slots, args.profile, args.batch, Costs(*args.costs),
                        budgets=args.budgets, link=Link(*args.pcie) if args.pcie else None,
                        joint=args.joint, predict=args.predict, overlap=args.overlap, buffers=args.buffers)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
