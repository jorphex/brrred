"""Independent malformed-file tests for the C++ reader."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from tiny import draft_parts, pack, tiny_parts
from tiny_deepseek import parts as deepseek_parts
from src.core.gguf import GGUF
from src.models.qwen4.layout import Layout


def check(path, expected=None, *, model=False, draft=None):
    args = [sys.argv[1], path]
    if model:
        args.append("model")
    if draft:
        args.extend(["draft", draft])
    run = subprocess.run(args, capture_output=True, text=True)
    if run.returncode != int(expected is not None) or (expected and expected not in run.stderr):
        raise AssertionError((expected, run.returncode, run.stderr))


def generate(path, q8):
    raw = subprocess.check_output([sys.argv[2], path, "G", "--seed", "42"], text=True)
    expected = ("30 68 183 169 115 72 89 252 5 123 179 51" if q8 else "129 262")
    lines = raw.splitlines()
    if lines[:2] != ["prompt 38", "output " + expected] or lines[-1] != f"eos {int(not q8)}":
        raise AssertionError(raw)
    raw = subprocess.check_output([sys.argv[2], path, "<|start|>hello hello!🎹", "--tokens", "1"],
                                  text=True)
    if raw.splitlines() != ["prompt 261 259 260 0 172 253 236 117", "output 22", "bytes 55", "eos 0"]:
        raise AssertionError(raw)


def assisted(path, draft, q8):
    def verify(prompt, budget, seed, proposed, accepted, *options):
        cmd = [sys.argv[2], path, prompt, "--tokens", str(budget), "--seed", str(seed)]
        plain = subprocess.check_output(cmd, text=True).splitlines()
        result = subprocess.check_output([*cmd, "--drafter", draft, *options], text=True).splitlines()
        if result != [plain[0], f"proposed {proposed}", f"accepted {accepted}", *plain[1:]]:
            raise AssertionError(result)

    verify("(", 8, 217, 21 if q8 else 27, int(q8))
    verify("(", 8, 217, 6 if q8 else 7, int(q8), "--depth", "1")
    verify("0"*62, 2, 217, 1, 0, "--depth", "7")
    verify("G", 1, 42, 0, 0)
    if not q8:
        verify("G", 12, 42, 6, 0)
    for args in (["--depth", "2"], ["--drafter", draft, "--depth", "0"],
                 ["--drafter", draft, "--depth", "8"]):
        run = subprocess.run([sys.argv[2], path, "G", *args], capture_output=True)
        if run.returncode != 1 or b"depth" not in run.stderr or run.stdout:
            raise AssertionError(run)


def deepseek(path):
    def reject(error, *args):
        run = subprocess.run([sys.argv[2], path, "[", *args], capture_output=True)
        if run.returncode != 1 or error not in run.stderr or run.stdout:
            raise AssertionError(run)

    for q8 in (False, True):
        meta, tensors = deepseek_parts(q8)
        path.write_bytes(pack(meta, tensors))
        subprocess.run([sys.argv[1], path, "deepseek"], check=True)
        prompt, ids = ("[", "217 142 119 150 262") if q8 else ("'", "146 63 179 7 19 169 14 199 108 261 165 262")
        output = subprocess.check_output([sys.argv[2], path, prompt, "--seed", "42"], text=True)
        if output.splitlines()[1] != "output " + ids or output.splitlines()[-1] != "eos 1":
            raise AssertionError(output)
        report = json.loads(subprocess.check_output([
            sys.executable, "-B", "-m", "benchmarks.deepseek", sys.argv[2], path, "0123456789",
            "--profile", "3", "--slots", "4", "--batch", "4", "--costs", "1", "4", "3"]))
        if report["budget_bytes"] != 20*(3264 if q8 else 12288) or report["prefill_positions"] != 7:
            raise AssertionError(report)
        for phase, stats in report["phases"].items():
            for totals in stats.values():
                picks = totals["resident"] + totals["staged"] + totals["cpu"]
                if picks != 30*report[phase+"_positions"]:
                    raise AssertionError(report)
        long_run = json.loads(subprocess.check_output([
            sys.executable, "-B", "-m", "benchmarks.deepseek", sys.argv[2], path, "café 東京 🎹",
            "--tokens", "40", "--profile", "8", "--slots", "4", "--batch", "8", "--costs", "1", "4", "3"]))
        if (long_run["prefill_positions"], long_run["decode_positions"]) != (9, 39):
            raise AssertionError(long_run)
        multi = json.loads(subprocess.check_output([
            sys.executable, "-B", "-m", "benchmarks.deepseek", sys.argv[2], path, "0123456789",
            "--buffers", "1", "1", "0", "--joint", "--profile", "3",
            "--budgets", "30000", "20000", "10000", "--pcie", "512", "2",
            "--batch", "4", "--costs", "1", "4", "3"]))
        size = report["expert_bytes"]
        for policy in ("fixed", "pcie"):
            joint = multi["joint"][policy]
            if joint["used_bytes"] != [b//size*size for b in multi["budgets"]]:
                raise AssertionError(joint)
            if joint["ticks"] != sum(t["ticks"] for t in joint["phases"].values()):
                raise AssertionError(joint)
            for phase, totals in joint["phases"].items():
                if sum(totals["device_picks"])+totals["cpu"] != 30*multi[phase+"_positions"]:
                    raise AssertionError(totals)
                if policy == "fixed" and totals["fill_bytes"]:
                    raise AssertionError(totals)
        picks = 30*multi["decode_positions"]
        for method in ("recent", "frequency", "transition"):
            if not 0 <= multi["forecast_hits"][method] <= picks:
                raise AssertionError(multi["forecast_hits"])
        for method in ("frequency", "transition"):
            stats = multi["prediction"][method]
            if sum(stats["device_picks"])+stats["cpu"] != picks:
                raise AssertionError(stats)
            overlap = multi["overlap"][method]
            if (sum(overlap["device_picks"])+overlap["cpu"] != picks or
                    overlap["weight_bytes"] != overlap["fill_bytes"]+size*overlap["prefetches"] or
                    overlap["serialized_ticks"] != overlap["ticks"]+multi["costs"]["load"]*overlap["prefetches"]):
                raise AssertionError(overlap)
        buffered = multi["buffered"]
        if (buffered["buffer_bytes"] != [size, size, 0] or
                buffered["used_bytes"] != [b//size*size for b in multi["budgets"]]):
            raise AssertionError(buffered)
        for method in ("frequency", "transition"):
            stats = buffered["overlap"][method]
            if stats["victim_hits"] or sum(stats["device_picks"])+stats["cpu"] != picks:
                raise AssertionError(stats)
        switched = multi["balanced_to_local"]["pcie"]
        local = multi["placements"]["local"]["phases"]
        balanced = multi["placements"]["balanced"]["phases"]
        reloads = sum(switched["reloads"])
        move = reloads*max(3, (size+511)//512) + (2 if reloads else 0)
        expected = balanced["prefill"]["pcie"]["ticks"]+move+local["decode"]["pcie"]["ticks"]
        if switched["ticks"] != expected or switched["reload_bytes"] != reloads*size:
            raise AssertionError(switched)
        for layout in multi["placements"].values():
            if layout["used_bytes"] != [b//size*size for b in (30000, 20000, 10000)]:
                raise AssertionError(layout)
            for phase, stats in layout["phases"].items():
                for totals in stats.values():
                    if sum(totals["device_picks"])+totals["cpu"] != 30*report[phase+"_positions"]:
                        raise AssertionError(totals)
        reject(b"drafter", "--drafter", path)
        reject(b"context", "--tokens", "64")

    for changes in ({"attention.kv_source_layers": (1, 4)}, {"expert_weights_norm": 1}, {"unknown": 1}):
        path.write_bytes(pack(meta | {"deepseek41."+k: v for k, v in changes.items()}, tensors))
        reject(b"DeepSeek")
    for changes in ({"blk.1.engram_gate.weight": ((4, 32), 8, bytes(4*34))},
                    {"output_norm.weight": ((32,), 1, bytes(64))},
                    {"blk.3.indexer.attn_k.weight": ((16, 64), 8, bytes(32*34))},
                    {"extra": tensors["output.weight"]}):
        path.write_bytes(pack(meta, tensors | changes))
        reject(b"tensor" if "output_norm.weight" not in changes else b"type")

    meta, tensors = deepseek_parts(mixed=True)
    path.write_bytes(pack(meta, tensors))
    subprocess.run([sys.argv[1], path, "deepseek"], check=True)
    out = subprocess.check_output([sys.argv[2], path, "B", "--seed", "42"], text=True)
    if out.splitlines()[1] != "output 25 150 89 86 15 82 155 262" or out.splitlines()[-1] != "eos 1":
        raise AssertionError(out)
    name = "blk.1.ffn_down_exps.weight"
    path.write_bytes(pack(meta, tensors | {name: tensors["blk.0.ffn_down_exps.weight"]}))
    reject(b"invalid tensor")
    for kind, size, scale in ((19, 50, 0), (16, 66, 0), (14, 210, 208)):
        path.write_bytes(pack(meta, {name: ((1, 255), kind, bytes(size))}))
        reject(b"unsupported tensor format")
        path.write_bytes(pack(meta, {name: ((1, 256), kind, bytes(size-1))}))
        reject(b"truncated tensor")
        data = bytes(scale)+struct.pack("<e", float("nan"))+bytes(size-scale-2)
        path.write_bytes(pack(meta, {name: ((1, 256), kind, data)}))
        reject(b"bad expert scale")


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    deepseek(root / "deepseek.gguf")
    first = root / "fixture-00001-of-00002.gguf"
    second = root / "fixture-00002-of-00002.gguf"
    meta = {"split.no": 0, "split.count": 2, "split.tensors.count": 3}
    data = b"".join(struct.pack("<ebb", 1, n, n) + bytes(30) for n in (1, 0, 0, -1))
    table = {"table": ((2, 64), 8, data)}
    vectors = {"half": ((2,), 1, struct.pack("<ee", 2, -3)), "float": ((1,), 0, struct.pack("<f", -4))}
    first.write_bytes(pack(meta, table))
    second.write_bytes(pack(meta, vectors))
    check(first, "invalid split")
    meta["split.no"] = 1
    second.write_bytes(pack(meta, vectors))
    check(first)
    second.write_bytes(pack(meta, table))
    check(first, "duplicate tensor")
    second.write_bytes(pack({}, {**table, **vectors}))
    check(second, "first GGUF shard")
    try:
        GGUF(second)
    except ValueError as error:
        if "first GGUF shard" not in str(error):
            raise
    else:
        raise AssertionError("expected second shard to be rejected")
    single = root / "bad.gguf"
    for shape, kind, value, error in [
        ((2, 64), 8, data[:-1], "truncated"),
        ((2, 63), 8, data, "format"),
        ((2**63, 64), 0, data, "tensor size"),
        ((2, 64), 8, struct.pack("<e", float("nan")) + data[2:], "scale"),
    ]:
        single.write_bytes(pack({}, {"table": (shape, kind, value)}))
        check(single, error)
    single.write_bytes(pack({}, {"x": ((9,), 0, bytes(32)), **vectors}))
    check(single, "overlapping")

    for q8 in (False, True):
        meta, tensors = tiny_parts(q8)
        single.write_bytes(pack(meta, tensors))
        check(single, model=True)
        generate(single, q8)
        draft = root / "draft.gguf"
        params, weights = draft_parts(q8)
        draft.write_bytes(pack(params, weights))
        check(single, draft=draft)
        assisted(single, draft, q8)
    # Prefix projection errors must surface at the original stage, even on a cold cache.
    for scale, error, last in ((3e38, "nonfinite draft.inp_g_embeddings", "logits"),
                               (3e12, "invalid activation scale", "draft.attn_conv_in-0")):
        norm = ((64,), 0, struct.pack("<f", scale)*64)
        draft.write_bytes(pack(params, {**weights, "enc.output_norm.weight": norm}))
        run = subprocess.run([sys.argv[2], single, "G", "--drafter", draft, "--trace"],
                             capture_output=True, text=True)
        if run.returncode != 1 or error not in run.stderr or run.stdout.splitlines()[-1].split()[0] != last:
            raise AssertionError((scale, run.stderr, last))
    for key, value, error in (
        ("dflash.target_layers", (False, True), "target_layers"),
        ("dflash.attention.sliding_window_pattern", (1,)*5, "sliding_window_pattern"),
        ("dflash.block_size", 9, "block_size"),
        ("dflash.unknown", 1, "unknown"),
        ("tokenizer.ggml.mask_token_id", 1, "invalid mask"),
        ("tokenizer.ggml.tokens", ("wrong",), "draft and target differ"),
    ):
        draft.write_bytes(pack({**params, key: value}, weights))
        check(single, error, draft=draft)
    draft.write_bytes(pack(params, {**weights, "fc.weight": weights["blk.0.attn_q.weight"]}))
    check(single, "invalid tensor fc", draft=draft)
    draft.write_bytes(pack(params, {**weights, "extra": weights["fc.weight"]}))
    check(single, "unexpected draft tensor", draft=draft)
    # The last partial value block must reduce exactly like a zero-padded full block.
    traces = []
    for context in (63, 64):
        single.write_bytes(pack(*tiny_parts(True, context=context)))
        traces.append(subprocess.check_output(
            [sys.argv[2], single, "0"*62, "--tokens", "1", "--trace"]))
    if traces[0] != traces[1]:
        raise AssertionError("context padding changed attention")
    single.write_bytes(pack(*tiny_parts(True, sparse=True, context=1024)))
    check(single, model=True)
    for ratios in ((0, 3), (4, 0)):
        invalid = {**meta, "qwen4exp.attention.compress_ratios": ratios}
        single.write_bytes(pack(invalid, tensors))
        check(single, "indexer pools", model=True)
        try:
            Layout(invalid)
        except ValueError as error:
            if "indexer pools" not in str(error):
                raise
        else:
            raise AssertionError("invalid pool schedule accepted")
    items = list(tensors.items())
    split = {"split.count": 2, "split.tensors.count": len(items)}
    first.write_bytes(pack({**meta, **split, "split.no": 0}, dict(items[:15])))
    second.write_bytes(pack({**split, "split.no": 1}, dict(items[15:])))
    check(first, model=True)
    generate(first, True)
    single.write_bytes(pack({**meta, "qwen4exp.ple.head_vocab_sizes": (0,)*4}, tensors))
    check(single, "PLE range", model=True)
    single.write_bytes(pack({**meta, "qwen4exp.expert_count": 3}, tensors))
    check(single, "invalid tensor", model=True)
    single.write_bytes(pack({**meta, "qwen4exp.attention.recurrent_layers": (False, True)}, tensors))
    check(single, "hybrid", model=True)
