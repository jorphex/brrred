"""Opt-in NemoChonk 3-GPU production smoke test: tools, sampled MTP, cache, checkpoints, slots and cancel."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from benchmarks.glimmer_service import LONG, loopback, stream
from src.serve import SupervisedModel


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


ENGINE = Path(__file__).resolve().parents[1]
MODEL_DIR = ENGINE.parent / "models/nemochonk-nano-95b-a7b/ggml-mxfp4-f3fb9c7"
TARGET = MODEL_DIR / "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
DRAFT = MODEL_DIR / "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"


def tools_test(request):
    item = dict(type="object", properties={"path": {"type": "string"}}, required=["path"], additionalProperties=False)
    schema = dict(type="object", properties={"files": dict(type="array", items=item)},
                  required=["files"], additionalProperties=False)
    tools = [dict(type="function", function=dict(name="read_files", parameters=schema,
                                                 description="Read the listed repository files."))]
    history = []
    for i, path in enumerate(("alpha.py", "beta.py", "gamma.py")):
        history.append(dict(role="user", content=f'Call read_files now, once, to read {path}. Use files=[{{"path":"{path}"}}].'))
        reply, usage = request(history, 256, "tool_calls", tools=tools, parallel_tool_calls=False)
        call, = reply["tool_calls"]
        fn = call["function"]
        require(call["id"] and call["type"] == "function" and fn["name"] == "read_files"
                and json.loads(fn["arguments"]) == {"files": [{"path": path}]}, "unexpected NemoChonk tool call")
        if i:
            require(usage["prompt_tokens_details"]["cached_tokens"] > 0, "no NemoChonk tool history reuse")
        history.extend([reply, dict(role="tool", tool_call_id=call["id"], content=f"value = {i + 1}\n")])
    history.append(dict(role="user", content="Reply only with the sum of the three values as a number."))
    reply, _ = request(history, 256, "stop", tools=tools, tool_choice="none")
    require(reply["content"].strip() == "6", f"wrong NemoChonk tool sum: {reply['content']!r}")


def cache_checkpoint_slot_test(request):
    filler = "The quick brown fox jumps over the lazy dog while servers process logs cleanly. "
    base = (filler * 280) + "\nSECRET CODEWORD: OAK-865470.\n" + (filler * 100)
    # 1. Cold >5K prompt (creates checkpoint at 4096 and VRAM anchor at end)
    m1 = [dict(role="user", content=base + "\nWhat is the SECRET CODEWORD? Reply with only the codeword.")]
    reply, usage = request(m1, 128, "stop")
    require("OAK-865470" in reply["content"], f"cold recall failed: {reply['content']!r}")
    p1_tokens = usage["prompt_tokens"]
    require(p1_tokens > 4096, f"expected >4096 prompt tokens, got {p1_tokens}")

    # 2. Edit after token 4096 -> must hit checkpoint 4096!
    edited = (filler * 280) + "\nSECRET CODEWORD: OAK-865470.\n" + (filler * 100) + "\nState ONLY the codeword now."
    m2 = [dict(role="user", content=edited)]
    reply, usage = request(m2, 128, "stop")
    require("OAK-865470" in reply["content"], f"checkpoint recall failed: {reply['content']!r}")
    require(usage["prompt_tokens_details"]["cached_tokens"] == 4096,
            f"expected 4096 checkpoint hit, got {usage['prompt_tokens_details']['cached_tokens']}")

    # 3. Switch to unrelated conversation -> spills m2 to inactive slot
    reply, usage = request([dict(role="user", content="What is 19 + 23? Answer with only the number.")], 128, "stop")
    require("42" in reply["content"], f"unrelated convo failed: {reply['content']!r}")
    require(usage["prompt_tokens_details"]["cached_tokens"] == 0, "unexpected cache hit on unrelated convo")

    # 4. Return to m2 (extending it) -> must hit spilled inactive slot!
    m2_follow = m2 + [
        dict(role="assistant", content="OAK-865470"),
        dict(role="user", content="Repeat the codeword one more time."),
    ]
    reply, usage = request(m2_follow, 128, "stop")
    require("OAK-865470" in reply["content"], f"slot restore recall failed: {reply['content']!r}")
    require(usage["prompt_tokens_details"]["cached_tokens"] > 4096,
            f"expected slot restore hit >4096, got {usage['prompt_tokens_details']['cached_tokens']}")


def exercise(client, model):
    pid = None

    def request(messages, limit, expected, **options):
        nonlocal pid
        if isinstance(messages, str):
            messages = [dict(role="user", content=messages)]
        body = dict(model=model.id, messages=messages, temperature=0, reasoning_effort="low", max_tokens=limit)
        body.update(options)
        t0 = time.monotonic()
        reply, finish, usage = stream(client, body, disconnect=False)
        wall = time.monotonic() - t0
        require(finish == expected, f"expected {expected}, got {finish}")
        metrics = client.get("/metrics").raise_for_status().json()
        status = model.status()
        require(status["ready"] and not metrics["active"] and status["worker_pid"] > 0, "worker not ready")
        if pid is None:
            pid = status["worker_pid"]
        else:
            require(status["worker_pid"] == pid, "worker restarted unexpectedly")
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(f"ok finish={finish} wall={wall:.2f}s prompt={usage['prompt_tokens']} cached={cached} "
              f"out={usage['completion_tokens']} pp={status['pp']:.1f} tg={status['tg']:.1f} "
              f"temp={status['gpu_temp_c']:.1f}C free={status['free_vram_mib']}MiB", flush=True)
        return reply, usage

    print("--- 1. Multi-turn tool calls + generated-suffix reuse ---", flush=True)
    tools_test(request)

    print("--- 2. Sampled MTP + structured JSON schema ---", flush=True)
    reply, _ = request(
        [dict(role="developer", content="Be concise."),
         dict(role="user", content="Write a Python function to check if a number is prime.")],
        256, "stop", temperature=1.0, top_p=0.95, top_k=40, seed=42,
    )
    require("def " in reply["content"], f"unexpected sampled output: {reply['content']!r}")
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"],
              "additionalProperties": False}
    reply, _ = request(
        "Compute 13 * 7 and return JSON with key answer.",
        128, "stop",
        response_format={"type": "json_schema", "json_schema": {"name": "math_answer", "schema": schema}},
    )
    parsed = json.loads(reply["content"])
    require(parsed == {"answer": 91}, f"unexpected json_schema output: {reply['content']!r}")

    print("--- 3. Periodic 4096 SSM checkpoint + 2-slot LRU spill/restore ---", flush=True)
    cache_checkpoint_slot_test(request)

    print("--- 4. Mid-stream client disconnect + same-worker recovery ---", flush=True)
    body = dict(model=model.id, messages=[dict(role="user", content=LONG)],
                temperature=0, reasoning_effort="low", max_tokens=512)
    stream(client, body, disconnect=True)
    deadline = time.monotonic() + 30
    while client.get("/metrics").raise_for_status().json()["active"]:
        require(time.monotonic() < deadline, "cancelled request did not drain")
        time.sleep(.05)
    reply, _ = request("Reply with only OK.", 64, "stop")
    require("OK" in reply["content"], f"post-cancel reply failed: {reply['content']!r}")
    print("ALL NEMOCHONK SERVICE CHECKS PASSED!", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--gpus", default="0000:01:00.0,0000:02:00.0,0000:03:00.0")
    args = parser.parse_args(argv)
    model = SupervisedModel(
        "nemochonk", (ENGINE / "src/supervisor.py").resolve(), args.binary.resolve(),
        TARGET.resolve(), DRAFT.resolve(), gpus=args.gpus, production=True,
        max_output_tokens=16384, checkpoint_step=4096, cache_slots=2, cache_generated=True,
    )
    with closing(model), loopback(model) as client:
        exercise(client, model)


if __name__ == "__main__":
    main()
