"""Optional differential test against a local, explicitly CPU-only llama.cpp build."""

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tiny_deepseek import parts as deepseek_parts
from tiny import draft_parts, metadata, pack, tiny, tiny_parts

from benchmarks.deepseek_sweep import LIMITS, PROMPTS
from src.core.generate import Session
from src.core.gguf import GGUF, check
from src.core.q8 import Projection, encode
from src.core.tokens import Tokenizer, sample
from src.models.qwen4.dflash import Draft, WINDOW
from src.models.qwen4.model import Model
from src.models.deepseek.model import Model as DeepSeek


def reference_lib(src, build):
    flags = (build / "CMakeCache.txt").read_text().splitlines()
    revision = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    check(revision == "f78cebff8f05932b309cb827699a854cab08eed0"
          and f"CMAKE_HOME_DIRECTORY:INTERNAL={src}" in flags, "wrong llama.cpp reference")
    for key in ("BACKEND_DL", "CUDA", "HIP", "METAL", "MUSA", "OPENCL", "SYCL", "VULKAN",
                "WEBGPU", "RPC", "HEXAGON", "OPENVINO"):
        check(f"GGML_{key}:BOOL=OFF" in flags, f"need CPU-only build with GGML_{key}=OFF")
    subprocess.run(["git", "-C", src, "diff", "--quiet", "HEAD", "--", "include", "src", "ggml"],
                   check=True)
    pending = subprocess.check_output(["ninja", "-C", build, "-n", "llama"], text=True)
    check(pending.endswith("ninja: no work to do.\n"), "stale CPU build, rebuild llama")
    lib = build / "bin"
    for name in ("llama", "ggml", "ggml-base", "ggml-cpu"):
        with (lib / f"lib{name}.so").open("rb") as binary:
            print(name, hashlib.file_digest(binary, "sha256").hexdigest())
    return lib


def build_oracle(src, lib, exe):
    subprocess.run(["c++", "-std=c++17", f"-I{src}/include", f"-I{src}/ggml/include",
                    "tests/llama_oracle.cpp", "tests/dflash_oracle.cpp", f"-L{lib}", f"-Wl,-rpath,{lib}",
                    "-lllama", "-lggml-cpu", "-lggml-base", "-o", exe], check=True)


def compare_tokenizers(exe, file, native):
    meta = metadata()
    alphabet = Tokenizer(meta).alphabet

    def symbol(text):
        return "".join(alphabet[b] for b in text.encode())

    tokens = list(meta["tokenizer.ggml.tokens"])
    merges = list(meta["tokenizer.ggml.merges"])
    # Several legal merges must never cross pre-token boundaries.
    for word in ("12", "a1", "!!", "!!\r\n", "  ", " a", "'RE", "'REa", "é", "🎹", "漢",
                 "e\u0301", "e\u0301x", "a!", "\r\n", "\n ", "١٢"):
        value = symbol(word)
        for i in range(1, len(value)):
            if value[:i+1] not in tokens:
                merges.append(value[:i] + " " + value[i])
                tokens.append(value[:i+1])
    # Only Qwen4 may emit these vocabulary entries without merge rules.
    tokens.extend((symbol("whole"), symbol(" café"), symbol("'ſa"), symbol("!\x1c!"),
                   "<|tag|>", "Ġb"))
    meta["tokenizer.ggml.tokens"] = tuple(tokens)
    meta["tokenizer.ggml.merges"] = tuple(merges)
    types = meta["tokenizer.ggml.token_type"]
    meta["tokenizer.ggml.token_type"] = types + (1,)*(len(tokens)-len(types)-2) + (4, 4)
    prompts = ("<|start|>whole café<|tag|><|end|>", "a12١٢  a!  !!\r\n a",
               "we'REa e\u0301x 🎹漢", "e\u0301x\r\n \t\n  hello🎹", "é<|tag|>hello hello!",
               "'ſa", "!\x1c!")
    for pre in ("qwen2", "qwen35", "qwen4"):
        meta["tokenizer.ggml.pre"] = pre
        file.write_bytes(pack(meta, {"dummy": ((1,), 0, bytes(4))}))
        tokenizer = Tokenizer(meta)
        for prompt in prompts:
            ref = run_trace([exe, file, prompt, "--tokenize"])["prompt"]
            ids = tokenizer.encode(prompt)
            np.testing.assert_array_equal([ids], ref, err_msg=f"{pre} {prompt!r}")
            check(tokenizer.decode(ids) == prompt.encode(), "BPE round trip failed")
            if native:
                result = run_trace([native.resolve(strict=True), file, prompt, "--tokenize"])
                np.testing.assert_array_equal(result["prompt"], ref, err_msg=f"{pre} {prompt!r}")
        print(pre, len(prompts), "tokenization cases passed")

    # Qwen4 also checks literal marker spellings against byte-encoded words.
    collision = [len(tokens)-1]
    check(tokenizer.encode(" b") == collision, "whole marker lookup")
    for binary in [exe] + ([native.resolve(strict=True)] if native else []):
        result = run_trace([binary, file, " b", "--tokenize"])
        np.testing.assert_array_equal(result["prompt"], [collision])

    # The token and type arrays together exceed 2^18 entries even before merges.
    extra = tuple(f"v{i}" for i in range(150000)) + ("finalword",)
    meta["tokenizer.ggml.tokens"] += extra
    meta["tokenizer.ggml.token_type"] += (1,)*len(extra)
    file.write_bytes(pack(meta, {"dummy": ((1,), 0, bytes(4))}))
    last = len(meta["tokenizer.ggml.tokens"])-1
    check(Tokenizer(GGUF(file).meta).encode("finalword") == [last], "large vocabulary lookup")
    for binary in [exe] + ([native.resolve(strict=True)] if native else []):
        result = run_trace([binary, file, "finalword", "--tokenize"])
        np.testing.assert_array_equal(result["prompt"], [[last]])
    print(last+1, "vocabulary entries passed")


def compare_q8(exe, data):
    packed = encode(data[0:1], activation=False)
    activation = encode(data[1], activation=True)
    expected = subprocess.check_output([exe, "--q8"], input=data.tobytes())
    dot = Projection(packed) @ data[1]
    check(packed.tobytes() + activation.tobytes() + dot.tobytes() == expected,
          "Q8_0 encoding or dot product differs")


def run_trace(command, data=b""):
    env = dict(os.environ, OMP_NUM_THREADS="1", LD_LIBRARY_PATH="", GGML_BACKEND_PATH="",
               ROCR_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    run = subprocess.run(command, input=data, capture_output=True, env=env, timeout=30)
    check(run.returncode == 0, run.stderr[-1500:])
    saved = defaultdict(list)
    for line in run.stdout.decode("ascii").splitlines():
        name, *values = line.split()
        saved[name].append(np.array(values, dtype="f4"))
    return saved


def assert_trace_equal(actual, expected, name):
    check(np.isfinite(actual).all() and np.isfinite(expected).all(), f"nonfinite {name}")
    if actual.dtype.kind == "f":
        check(actual.dtype == expected.dtype == np.float32, f"expected FP32 {name}")
        actual, expected = actual.view("u4"), expected.view("u4")
    np.testing.assert_array_equal(actual, expected, err_msg=name)


def compare_draft(exe, file, q8, native, *, tied=False):
    model = Model(file)
    path = file.with_name("draft.gguf")
    path.write_bytes(pack(*draft_parts(q8)))
    draft = Draft(path, model)
    cases = ((3, "G"),) if tied else ((6, "hello abc"), (3, "0123456789abcd"), (7, "G"))
    for depth, prompt in cases:
        cmd = [exe, file, prompt, "--draft", path, str(depth)]
        ref = run_trace(cmd)
        ids = Tokenizer(model.meta).encode(prompt)
        state = model.buffers()
        features = np.empty((len(ids), len(model.layout.recurrent), model.layout.width), "f4")
        for i, token in enumerate(ids):
            logits = model.step(token, ids[:i], state, features=features[i])["logits"]
        anchor = int(logits.argmax())
        np.testing.assert_array_equal([[anchor]], ref.pop("anchor"))
        expected = np.stack(ref.pop("features")).reshape(features.shape)
        assert_trace_equal(features, expected, "features")
        proposals = np.stack(ref.pop("proposal")).ravel()
        # Isolate the draft twice, using identical captured rows from each
        # target. Also check every stage against the independent pipeline.
        for source in (expected, features):
            trace = {}
            actual = draft.propose(source, anchor, depth, trace=trace)
            np.testing.assert_array_equal(actual, proposals)
            check(trace.keys() == ref.keys(), "draft traces differ")
            matched = ref
            if source is features:
                matched = run_trace(cmd, features.tobytes())
                np.testing.assert_array_equal(actual, np.stack(matched["proposal"]).ravel())
            for name, value in trace.items():
                value = value.ravel()
                baseline = np.asarray(ref[name]).ravel()
                target = np.asarray(matched[name]).ravel()
                if name == "inp_g_embeddings":
                    # The full injection has older, permanently masked rows.
                    check(target.size == baseline.size == features.size//len(model.layout.recurrent)
                          and value.size == min(len(ids), WINDOW-1)*model.layout.width, name)
                    target, baseline = target[-value.size:], baseline[-value.size:]
                assert_trace_equal(value, target, name)
                assert_trace_equal(value, baseline, name)
        if native:
            # The CLI can start another block after a correction. The oracle
            # returns the initial block, including all selector rows.
            run = run_trace([native.resolve(strict=True), file, prompt, "--drafter", path,
                             "--depth", str(depth), "--tokens", str(depth+1), "--trace"])
            capture = np.stack(run["draft.features"][:len(ids)])
            assert_trace_equal(capture, expected.reshape(len(ids), -1), "native features")
            np.testing.assert_array_equal(run["draft.anchor"][0], [anchor])
            np.testing.assert_array_equal(run["draft.proposal"][0], proposals)
            for name, reference in ref.items():
                count = depth if name in ("candidates", "transitions") else 1
                rows = np.stack(run["draft."+name][:count]).ravel()
                baseline = np.asarray(reference).ravel()
                if name == "inp_g_embeddings":
                    baseline = baseline[-min(len(ids), WINDOW-1)*model.layout.width:]
                assert_trace_equal(rows, baseline, f"native draft {name}")
        print(f"DFlash2 depth {depth} bitwise match", actual)


def compare(exe, file, text, mode, native, *, drafting=False, deepseek=False, budget=12):
    oracle = [exe, file, text, mode]
    if budget != 12:
        oracle.append(str(budget))
    saved = run_trace(oracle)
    if native:
        cmd = [native.resolve(strict=True), file, text, "--trace"]
        if budget != 12:
            cmd.extend(["--tokens", str(budget)])
        if mode == "seeded":
            cmd.extend(["--seed", "42"])
        result = run_trace(cmd)
        check(result.keys() == saved.keys(), "native trace names differ")
        for name, expected in saved.items():
            if name.startswith("selected-"):
                for row, ref in zip(result[name], expected, strict=True):
                    np.testing.assert_array_equal(row, ref)
                continue
            assert_trace_equal(np.stack(result[name]), np.stack(expected), f"native {name}")
        if drafting:
            verified = run_trace([*cmd, "--drafter", file.with_name("draft.gguf")])
            for name, rows in result.items():
                for actual, expected in zip(verified[name], rows, strict=True):
                    assert_trace_equal(actual, expected, f"assisted {name}")
        print("native bitwise match", end=" ")
    model = DeepSeek(file) if deepseek else Model(file)
    if not deepseek and model.layout.ratios[1]:
        check(any(len(row) < i+1 for i, row in enumerate(saved["selected-1"])),
              "reference never dropped a pool")
    tokenizer = Tokenizer(model.meta)
    ids = tokenizer.encode(text)
    np.testing.assert_array_equal(saved.pop("prompt"), [ids])
    output = saved.pop("output")[0].astype(int).tolist()
    check(0 < len(output) <= budget and (len(output) == budget or output[-1] == tokenizer.eos),
          "missing output tokens")
    np.testing.assert_array_equal(saved.pop("bytes"), [list(tokenizer.decode(output))])
    np.testing.assert_array_equal(saved.pop("eos"), [[output[-1] == tokenizer.eos]])
    rng = None if mode == "greedy" else np.random.RandomState(42)
    state = model.buffers()
    past = []
    for pos, token in enumerate(ids + output[:-1]):
        trace = model.step(token, past, state)
        past.append(token)
        check(saved.keys() == trace.keys(), f"trace differs {saved.keys() ^ trace.keys()}")
        for name, actual in trace.items():
            assert_trace_equal(actual.ravel(), saved[name][pos], f"{name} at position {pos}")
        index = pos + 1 - len(ids)
        if index >= 0:
            chosen = sample(trace["logits"], rng)
            check(chosen == output[index], f"position {pos+1} expected {output[index]}, got {chosen}")
    check(all(len(values) == len(past) for values in saved.values()), "trace count differs")
    seed = None if mode == "greedy" else 42
    session = Session(model, seed)
    session.prefill(ids)
    result = session.generate(budget)
    check(list(result.ids) == output and result.stop == ("eos" if output[-1] == tokenizer.eos
                                                        else "limit"), "session diverged")
    if drafting:
        assisted = Session(model, seed, drafter=Draft(file.with_name("draft.gguf"), model))
        assisted.prefill(ids)
        replay = assisted.generate(budget)
        check(replay.proposed and replay.ids == result.ids and replay.stop == result.stop,
              "assisted session diverged")
        assert_trace_equal(assisted.state.logits, session.state.logits, "assisted logits")
        if native:
            np.testing.assert_array_equal(verified["proposed"], [[replay.proposed]])
            np.testing.assert_array_equal(verified["accepted"], [[replay.accepted]])
    print(mode, len(past), "positions, Python bitwise match, IDs", output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--native", type=Path)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--mixed", action="store_true", help="only compare mixed DeepSeek generation")
    suite.add_argument("--workloads", action="store_true", help="only the extended DeepSeek prompts")
    suite.add_argument("--iq", action="store_true", help="only compare CPU dot products and packed expert kernels")
    args = parser.parse_args()
    if args.iq and args.native:
        parser.error("--iq runs separately from model comparisons")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "oracle"
        file = Path(tmp) / "tiny.gguf"
        src = args.src.resolve()
        lib = reference_lib(src, args.build.resolve())
        if args.iq:
            subprocess.run(["c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                            "-Isrc", f"-I{src}/ggml/include", "tests/iq_oracle.cpp", "src/kernels/iq.cpp", "src/core/cpu.cpp",
                            f"-L{lib}", f"-Wl,-rpath,{lib}", "-lggml-cpu", "-lggml-base", "-o", exe],
                           check=True)
            subprocess.run([exe], check=True)
            raise SystemExit(0)
        build_oracle(src, lib, exe)
        if args.mixed:
            file.write_bytes(pack(*deepseek_parts(mixed=True)))
            for text, mode in (("hello abc", "greedy"), ("café 東京 🎹", "seeded"), ("B", "seeded")):
                result = compare(exe, file, text, mode, args.native, deepseek=True)
                check(result.stop == ("eos" if text == "B" else "limit"), "unexpected mixed stop")
            raise SystemExit(0)
        if args.workloads:
            for q8 in (False, True):
                file.write_bytes(pack(*deepseek_parts(q8)))
                for name, text in PROMPTS.items():
                    print("DeepSeek V4.1", "Q8_0" if q8 else "F32", name)
                    compare(exe, file, text, "seeded", args.native, deepseek=True, budget=max(LIMITS))
            raise SystemExit(0)
        compare_tokenizers(exe, file, args.native)
        data = np.random.default_rng(123).normal(size=(2, 96)).astype("<f4")
        compare_q8(exe, data)
        data[:, :32] = 0
        data[:, 32:39] = [127, -127, 0.5, 1.5, -0.5, -1.5, 2.5]
        data[1, 32:39] *= -1
        compare_q8(exe, data)
        # A tiny accumulator breaks a later halfway tie in a fused FP32 dot.
        data.fill(0)
        data[:, :3] = np.array([[1, 127, 0], [1, 0, 127]]) * 2.0**-24
        data[0, 32:34] = np.array([127, 4]) * (1025/1024)
        data[1, 32:34] = [127, 65]
        compare_q8(exe, data)
        # Force unary ties. A different top-k permutation misindexes the lattice.
        meta, tensors = tiny_parts()
        shape, kind, data = tensors["output.weight"]
        tensors["output.weight"] = shape, kind, bytes(len(data))
        file.write_bytes(pack(meta, tensors))
        compare_draft(exe, file, False, args.native, tied=True)
        for q8 in (False, True):
            print("Q8_0" if q8 else "F32")
            file.write_bytes(tiny(q8))
            for text in ("<|start|>hello hello!🎹", "7\r\né<|end|>hello 123", "G"):
                for mode in ("greedy", "seeded"):
                    compare(exe, file, text, mode, args.native)
            file.write_bytes(tiny(q8, sparse=True))
            compare_draft(exe, file, q8, args.native)
            for mode in ("greedy", "seeded"):
                compare(exe, file, "<|start|>hello hello!🎹", mode, args.native, drafting=True)

            # One inactive query head produces ties at the pool cutoff.
            meta, tensors = tiny_parts(q8, sparse=True)
            meta["qwen4exp.attention.indexer.top_k"] = 16
            key = "blk.1.indexer.q_proj.weight"
            shape, kind, data = tensors[key]
            half = len(data)//2
            tensors[key] = shape, kind, data[:half] + bytes(half)
            file.write_bytes(pack(meta, tensors))
            compare(exe, file, "The quick brown fox jumps over the lazy dog.", "greedy",
                    args.native)
            file.write_bytes(tiny(q8, sparse=True, context=256))
            compare(exe, file, "0123456789abcdef "*14, "greedy", args.native)

        for q8 in (False, True):
            print("DeepSeek V4.1", "Q8_0" if q8 else "F32")
            file.write_bytes(pack(*deepseek_parts(q8)))
            for text in ("hello abc", "<|start|>7\r\né<|end|>🎹", "0123456789abcdef "*3):
                for mode in ("greedy", "seeded"):
                    compare(exe, file, text, mode, args.native, deepseek=True)
            stopped = compare(exe, file, "[" if q8 else "'", "seeded", args.native, deepseek=True)
            check(stopped.stop == "eos", "missing DeepSeek EOS case")
