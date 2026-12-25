"""Independent malformed-file tests for the C++ reader."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from tiny import draft_parts, pack, tiny_parts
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


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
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
