"""Opt-in Glimmer production smoke test on GPU 2, with an optional residency soak."""

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import socket
import threading
import time

import httpx
import uvicorn

from src.chat_api import create_app
from src.hip.guard import require
from src.serve import SupervisedModel


ENGINE = Path(__file__).resolve().parents[1]
TARGET = (ENGINE.parent / "models/muse-glimmer-1.5-30b/meta-int4-916bf4e6" /
          "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
CHAT = "/v1/chat/completions"
LONG = ("Output the numbers from 1 to 2000 inclusive, in ascending order, each integer on its own line. "
        "This is a test of a text streaming system. Do not write code. No commentary, no omissions, no ellipses.")


@contextmanager
def loopback(model):
    key = secrets.token_hex()
    app = create_app(model, api_key=key, queue_size=2)
    server = uvicorn.Server(uvicorn.Config(app, ws="none", log_config=None, access_log=False, proxy_headers=False))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started:
                require(thread.is_alive() and time.monotonic() < deadline, "server failed to start")
                time.sleep(.01)
            with httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"},
                              timeout=320, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(5)
            require(not thread.is_alive(), "server failed to stop")


def stream(client, body, disconnect):
    message = dict(role="assistant", content="", reasoning_content="", tool_calls=[])
    finish = usage = None
    with client.stream("POST", CHAT, json=dict(body, stream=True, stream_options={"include_usage": True})) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            if line == "data: [DONE]":
                require(finish and usage and not disconnect, "unexpected end of stream")
                return message, finish, usage
            require(line.startswith("data: ") and usage is None, "unexpected stream event")
            event = json.loads(line[6:])
            require("error" not in event, "generation failed")
            if not event["choices"]:
                require(finish and event["usage"], "unexpected usage event")
                usage = event["usage"]
                continue
            choice, = event["choices"]
            require(finish is None, "choice after finish")
            finish = choice["finish_reason"]
            delta = choice["delta"]
            for key in ("content", "reasoning_content"):
                message[key] += delta.get(key) or ""
            for call in delta.get("tool_calls", []):
                require(call.pop("index") == len(message["tool_calls"]), "wrong call index")
                message["tool_calls"].append(call)
            if disconnect and message["content"]:
                require(not finish and client.get("/metrics").raise_for_status().json()["active"],
                        "generation already ended")
                return
    raise RuntimeError("incomplete stream")


def tools_test(request):
    item = dict(type="object", properties={"path": {"type": "string"}}, required=["path"], additionalProperties=False)
    schema = dict(type="object", properties={"files": dict(type="array", items=item)},
                  required=["files"], additionalProperties=False)
    tools = [dict(type="function", function=dict(name="read_files", parameters=schema,
                                                 description="Read the listed repository files."))]
    history = []
    for i, path in enumerate(("alpha.py", "beta.py", "gamma.py", "delta.py", "epsilon.py")):
        history.append(dict(role="user", content=f'Call read_files now, once, to read {path}. Use files=[{{"path":"{path}"}}].'))
        reply, usage = request(history, 256, "tool_calls", tools=tools, parallel_tool_calls=False)
        call, = reply["tool_calls"]
        function = call["function"]
        require(call["id"] and call["type"] == "function" and function["name"] == "read_files"
                and json.loads(function["arguments"]) == {"files": [{"path": path}]}, "unexpected tool call")
        if i:
            require(usage["prompt_tokens_details"]["cached_tokens"] > 0, "no tool history reuse")
        history.extend([reply, dict(role="tool", tool_call_id=call["id"], content=f"value = {i}\n")])
    history.append(dict(role="user", content="Reply only with the sum of the five values as a number."))
    reply, _ = request(history, 256, "stop", tools=tools, tool_choice="none")
    require(reply["content"].strip() == "10", "wrong tool result sum")


def exercise(client, model, soak):
    pid = None

    def request(messages, limit, expected, **options):
        nonlocal pid
        if isinstance(messages, str):
            messages = [dict(role="user", content=messages)]
        body = dict(model=model.id, messages=messages, temperature=0, reasoning_effort="low", max_tokens=limit, **options)
        if expected == "stop":
            data = client.post(CHAT, json=body).raise_for_status().json()
            choice, = data["choices"]
            message, finish, usage = choice["message"], choice["finish_reason"], data["usage"]
        elif expected == "disconnect":
            stream(client, body, True)
            start = time.monotonic()
            while True:
                active = client.get("/metrics", timeout=5).raise_for_status().json()["active"]
                elapsed = time.monotonic() - start
                require(elapsed < 5, "disconnect failed to drain")
                if not active:
                    break
                time.sleep(.01)
            print(f"disconnect drained in {elapsed:.3f}s", flush=True)
            return
        else:
            message, finish, usage = stream(client, body, False)
        status = model.status()
        if pid is None:
            pid = status["worker_pid"]
        require(status["ready"] and status["worker_pid"] == pid, "worker lost or replaced")
        prompt, count = usage["prompt_tokens"], usage["completion_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        require(finish == expected and 0 < count <= limit and usage["total_tokens"] == prompt + count
                and 0 <= usage["completion_tokens_details"]["reasoning_tokens"] <= count
                and 0 <= cached < prompt and cached == status["cached_tokens"], "wrong finish or usage")
        print(f"{finish} pid={pid} prompt={prompt} cached={cached} completion={count}", flush=True)
        return message, usage

    def control():
        reply, usage = request("Reply with exactly OK and nothing else.", 128, "stop")
        require(reply["content"].strip() == "OK", "control failed")
        return reply, usage["completion_tokens"]

    require(client.get("/ready").status_code == 503, "expected a cold worker")
    initial = control()
    tools_test(request)
    reply, usage = request(LONG, 2048, "length")
    require(reply["content"] and usage["completion_tokens"] == 2048, "short stream")
    request(LONG, 2048, "disconnect")
    require(control() == initial, "control changed after disconnect")
    if soak:
        for _ in range(6):
            time.sleep(152)
            client.get("/ready").raise_for_status()
            require(control() == initial, "control changed during soak")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--soak", action="store_true", help="add six idle intervals totaling over 15 minutes")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", os.getenv("ENGINE_GLIMMER_SHA256", "")):
        parser.error("set ENGINE_GLIMMER_SHA256 to the approved binary digest")
    os.environ.pop("ENGINE_API_KEY", None)
    model = SupervisedModel("glimmer", ENGINE / "src/glimmer_supervisor.py", args.binary.absolute(),
                            TARGET, TARGET.with_name("dflash-" + TARGET.name), production=True, gpus=args.gpus)
    with closing(model), loopback(model) as client:
        exercise(client, model, args.soak)
    print("Glimmer service checks passed")


if __name__ == "__main__":
    main()
