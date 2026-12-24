"""Capture and time text-only native llama-server completions on loopback."""

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import tempfile
import time
from itertools import zip_longest
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hashes(path):
    split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    paths = [path]
    if split:
        prefix, index, count = split.groups()
        require(index == "00001" and int(count) > 0, "expected first GGUF shard")
        paths = [path.with_name(f"{prefix}-{i:05}-of-{count}.gguf")
                 for i in range(1, int(count) + 1)]
    result = []
    for part in paths:
        with part.open("rb") as src:
            result.append(hashlib.file_digest(src, "sha256").hexdigest())
    return result


def request(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        data = None if body is None else json.dumps(body, allow_nan=False)
        conn.request("GET" if body is None else "POST", path, data,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, f"{path} returned HTTP {response.status}")
        raw = response.read().decode("utf-8")
        return raw if path == "/metrics" else json.loads(raw)
    finally:
        conn.close()


def counters(port):
    result = {}
    for line in request(port, "/metrics").splitlines():
        if line.startswith(("llamacpp:spec_decode_num_", "llamacpp:tokens_predicted_total ")):
            name, value = line.split()
            result[name.removeprefix("llamacpp:")] = int(value)
    return result


def delta(before, after, count):
    require("tokens_predicted_total" in before and before.keys() <= after.keys(),
            "missing server counters")
    changes = {k: after[k] - before.get(k, 0) for k in before.keys() | after.keys()}
    require(min(changes.values()) >= 0 and changes["tokens_predicted_total"] == count,
            "metrics reset or other requests during trial")
    return changes


def check_ids(ids):
    require(isinstance(ids, list) and ids and all(type(x) is int and x >= 0 for x in ids),
            "expected a nonempty array of token IDs")


def align(name, expected, actual, offset=0):
    check_ids(expected)
    check_ids(actual)
    for index, (a, b) in enumerate(zip_longest(expected, actual)):
        if a != b:
            raise ValueError(f"{name}[{index}] at position {offset + index} "
                             f"expected {a}, got {b}")


def options(n_predict, temperature, seed, cache_prompt):
    require(type(n_predict) is int and n_predict > 0, "invalid token budget")
    require(type(seed) is int and 0 <= seed < 2**32 - 1, "need a fixed uint32 seed")
    require(type(temperature) in (float, int) and 0 <= temperature <= 1, "invalid temperature")
    require(type(cache_prompt) is bool, "invalid cache mode")
    return dict(n_predict=n_predict, temperature=temperature, seed=seed,
                cache_prompt=cache_prompt, top_k=20, top_p=0.95, min_p=0,
                stream=False, return_tokens=True)


def measure(response, inputs, opts, wall_ms, priming=False):
    output = response["tokens"]
    check_ids(output)
    n = len(output)
    timing = response["timings"]
    cache, prompt = timing["cache_n"], timing["prompt_n"]
    require(all(type(x) is int for x in (cache, prompt, response["tokens_evaluated"],
                                         response["tokens_predicted"], timing["predicted_n"])),
            "invalid token counts")
    require(response["stop"] is True and response["truncated"] is False and
            isinstance(response["content"], str) and response["stopping_word"] == "",
            "incomplete or truncated completion")
    response["content"].encode("utf-8")
    require(n == response["tokens_predicted"] == timing["predicted_n"] and
            n <= opts["n_predict"] and response["stop_type"] in ("limit", "eos") and
            (response["stop_type"] != "limit" or n == opts["n_predict"]),
            "invalid output count or stop reason")
    require(len(inputs) == response["tokens_evaluated"] == cache + prompt
            and prompt > 0 and cache >= 0, "prompt accounting mismatch")
    require(priming or (cache > 0) == opts["cache_prompt"], "wrong cache state")
    settings = response["generation_settings"]
    for key in ("seed", "temperature", "n_predict", "top_k", "top_p", "min_p"):
        require(math.isclose(settings[key], opts[key], rel_tol=1e-6)
                if key in ("temperature", "top_p") else settings[key] == opts[key],
                f"server changed {key}")
    require(isinstance(settings["samplers"], list) and settings["samplers"] and
            all(isinstance(x, str) and x for x in settings["samplers"]),
            "missing sampler order")
    ms, decode = timing["prompt_ms"], timing["predicted_ms"]
    require(all(type(x) in (int, float) and math.isfinite(x) for x in (ms, decode)) and ms > 0 and
            (decode > 0 or (n == 1 and decode == 0)), "invalid server timing")
    # llama.cpp counts the first generated token in n, but starts decode timing after it.
    return dict(timings=timing, wall_ms=wall_ms, server_ttft_ms=ms,
                prefill_tps=1000 * prompt / ms,
                decode_tps=1000 * (n - 1) / decode if n > 1 else None)


def compare(expected, actual, offset):
    align("output", expected["tokens"], actual["tokens"], offset)
    for key in ("content", "stop_type", "stopping_word"):
        require(expected[key] == actual[key], f"{key} differs")
    a, b = expected["generation_settings"], actual["generation_settings"]
    for key in a.keys() | b.keys():
        if not key.startswith("speculative."):
            require(key in a and key in b and a[key] == b[key], f"generation setting {key} differs")


def run(args):
    require(0 < args.port <= 65535 and args.repeat >= 2, "invalid port or fewer than two trials")
    require(not args.output.exists(), "output already exists")
    info = json.loads(args.run_info.read_bytes())
    for key in ("rng", "devices", "build_flags", "runtime", "cache"):
        require(info[key], f"missing run metadata {key}")
    ref = None
    if args.command == "capture":
        text = args.prompt.read_bytes().decode("utf-8")
        opts = options(args.tokens, args.temperature, args.seed, args.warm)
    else:
        ref = json.loads(args.reference.read_bytes())
        require(ref["version"] == 1, "unknown reference format")
        text = ref["prompt"]
        raw = ref["options"]
        opts = options(raw["n_predict"], raw["temperature"], raw["seed"], raw["cache_prompt"])
        require(opts == raw, "unexpected request settings")
        require(info["rng"] == ref["run_info"]["rng"], "RNG changed")
    require(isinstance(text, str) and text, "missing prompt")
    text.encode("utf-8")
    props = request(args.port, "/props")
    served_model = Path(props["model_path"])
    require(served_model.is_absolute(), "start the server with an absolute model path")
    require(served_model.resolve(strict=True) == args.model.resolve(strict=True),
            "server model path differs")
    model = {k: props[k] for k in ("model_ftype", "bos_token", "eos_token", "chat_template")}
    # llama.cpp discovers the other shards from its original filename, even through symlinks.
    model.update(sha256=hashes(served_model), n_ctx=props["default_generation_settings"]["n_ctx"])
    if ref:
        require(model == ref["model"], "model, tokenizer, template or context differs")
    ids = request(args.port, "/tokenize", dict(content=text, add_special=True,
                                              parse_special=True))["tokens"]
    check_ids(ids)
    require(len(ids) + opts["n_predict"] <= model["n_ctx"], "request exceeds context")
    if ref:
        align("input", ref["input_ids"], ids)
    report = dict(version=1, run_info=info, model=model, build=props["build_info"],
                  draft_sha256=hashes(args.draft) if args.draft else None,
                  prompt=text, input_ids=ids, options=opts, trials=[])
    for i in range(-int(opts["cache_prompt"]), args.repeat):
        before = counters(args.port) if props["endpoint_metrics"] else None
        start = time.perf_counter()
        response = request(args.port, "/completion", dict(opts, prompt=ids))
        elapsed = (time.perf_counter() - start) * 1000
        trial = measure(response, ids, opts, elapsed, priming=i < 0)
        if before is not None:
            trial["counters"] = delta(before, counters(args.port), len(response["tokens"]))
        result = {k: response[k] for k in ("tokens", "content", "stop_type",
                                           "stopping_word", "generation_settings")}
        if "result" not in report:
            if ref:
                compare(ref["result"], result, len(ids))
            spec = result["generation_settings"]["speculative.types"]
            require(("draft" in spec) == bool(args.draft), "--draft must match server draft mode")
            report["result"] = result
        else:
            compare(report["result"], result, len(ids))
            require(report["result"]["generation_settings"] == result["generation_settings"],
                    "settings changed between trials")
        if i >= 0:
            if ref:
                require(trial["timings"]["cache_n"] == ref["trials"][0]["timings"]["cache_n"],
                        "cached prefix length differs from reference")
            if i:
                require(trial["timings"]["cache_n"] == report["trials"][0]["timings"]["cache_n"],
                        "cache reuse changed between trials")
            report["trials"].append(trial)

    report["median"] = {key: statistics.median(t[key] for t in report["trials"])
                        for key in ("wall_ms", "server_ttft_ms", "prefill_tps", "decode_tps")
                        if trial[key] is not None}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "report"
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        path.chmod(0o600)
        os.link(path, args.output)
    print(json.dumps(dict(input_tokens=len(ids), output_tokens=len(result["tokens"]),
                          median=report["median"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    capture = modes.add_parser("capture")
    capture.add_argument("--prompt", type=Path, required=True, help="rendered UTF-8 file")
    capture.add_argument("--tokens", type=int, default=320)
    capture.add_argument("--temperature", type=float, default=0)
    capture.add_argument("--seed", type=int, default=42)
    capture.add_argument("--warm", action="store_true", help="prime and require prefix reuse")
    replay = modes.add_parser("replay")
    replay.add_argument("--reference", type=Path, required=True)
    for mode in (capture, replay):
        mode.add_argument("--port", type=int, required=True)
        mode.add_argument("--model", type=Path, required=True, help="first GGUF shard")
        mode.add_argument("--draft", type=Path)
        mode.add_argument("--run-info", type=Path, required=True, help="local run metadata JSON")
        mode.add_argument("--repeat", type=int, default=3)
        mode.add_argument("--output", type=Path, required=True)
    try:
        run(parser.parse_args())
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError,
            OverflowError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
