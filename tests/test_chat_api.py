import asyncio
from concurrent.futures import CancelledError
import json
import socket
import threading
import time
from types import SimpleNamespace
import unittest

import httpx
import uvicorn

from src.chat_api import create_app
from src.chat_model import ToolCalls


CHAT = "/v1/chat/completions"
AUTH = {"Authorization": "Bearer test-key"}
MESSAGES = [{"role": "user", "content": "Hello"}]
BODY = {"model": "local/chat", "messages": MESSAGES}
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
CALLS = ToolCalls((("lookup", '{"city":"Zürich"}'), ("time", "{}")))


class Model:
    id = "local/chat"
    tokens = ("", "🎹", None)
    failure = False
    prepared = None

    def prepare(self, body):
        if body != {"messages": MESSAGES}:
            raise ValueError("expected messages only")
        self.prepared = SimpleNamespace(prompt_tokens=7, limit=4)
        return self.prepared

    def generate(self, request):
        assert request is self.prepared
        yield from self.tokens
        if self.failure:
            raise ValueError("private postcheck details")


class TestChatAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = Model()
        app = create_app(self.model, api_key="test-key")
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                        base_url="http://test", headers=AUTH)
        self.addAsyncCleanup(self.client.aclose)

    async def test_auth_and_models(self):
        with self.assertRaises(ValueError):
            create_app(self.model, api_key="")
        for method, path in (("GET", "/v1/models"), ("GET", "/v1/models/local/chat"), ("POST", CHAT)):
            for key in ("", "Basic test-key", "Bearer incorrect"):
                res = await self.client.request(method, path, headers={"authorization": key})
                self.assertEqual(res.status_code, 401)
                self.assertEqual(res.headers["www-authenticate"], "Bearer")
                self.assertIn("error", res.json())
        res = await self.client.get("/v1/models")
        self.assertEqual(res.json()["object"], "list")
        model, = res.json()["data"]
        self.assertEqual(model["id"], self.model.id)
        self.assertEqual(model["object"], "model")
        self.assertEqual((await self.client.get("/v1/models/local/chat")).json(), model)
        self.assertEqual((await self.client.get("/v1/models/other")).status_code, 404)

    async def test_status(self):
        self.client.headers.clear()
        self.assertEqual((await self.client.get("/ready")).status_code, 200)
        metrics = {"gpu_temp_c": 70, "free_vram_mib": 11000, "pp": 1412, "tg": 100, "cached_tokens": 128}
        for ready in (False, True):
            self.model.status = lambda: {**metrics, "ready": ready, "worker_pid": 1234, "private": "secret"}
            self.assertEqual((await self.client.get("/health")).json(), {"status": "ok"})
            response = await self.client.get("/ready")
            self.assertEqual(response.status_code, 200 if ready else 503)
            self.assertEqual(response.json(), {"ready": ready})
            self.assertEqual((await self.client.get("/metrics")).json(),
                             {**metrics, "ready": ready, "active": False, "queued": 0, "queue_size": 0})

    async def test_bad_requests(self):
        for data in ([], {}, {**BODY, "model": 4}, {**BODY, "stream": 1}, {**BODY, "n": True},
                     {**BODY, "n": 1.0}, {**BODY, "n": 2}, {**BODY, "stream_options": {}},
                     {**BODY, "stream": True, "stream_options": None},
                     {**BODY, "stream": True, "stream_options": {"include_usage": 1}},
                     {**BODY, "stream": True, "stream_options": {"bogus": True}},
                     {**BODY, "unknown": 1}, {**BODY, "messages": []}):
            with self.subTest(body=data):
                res = await self.client.post(CHAT, json=data)
                self.assertEqual(res.status_code, 400)
                self.assertEqual(res.json()["error"]["type"], "invalid_request_error")
        res = await self.client.post(CHAT, json={**BODY, "model": "other"})
        self.assertEqual(res.status_code, 404)
        for malformed in (b"{", b"\xff"):
            res = await self.client.post(CHAT, content=malformed, headers={"content-type": "application/json"})
            self.assertEqual(res.status_code, 400)
        self.assertIsNone(self.model.prepared)

    async def test_chunked_request_limit(self):
        async def oversized():
            yield b" " * 1048576
            yield json.dumps(BODY).encode()
        response = await self.client.post(CHAT, content=oversized())
        self.assertEqual(response.status_code, 413)
        self.assertIsNone(self.model.prepared)

    async def test_json(self):
        for tokens, content, reason in ((("", "🎹", None), "🎹", "stop"), ((None,), "", "stop"),
                                        (("a", "", "b", "c"), "abc", "length")):
            self.model.tokens = tokens
            res = await self.client.post(CHAT, json={**BODY, "n": 1, "stream": False})
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["object"], "chat.completion")
            self.assertEqual(data["model"], self.model.id)
            self.assertEqual(data["choices"], [{"index": 0, "finish_reason": reason,
                                                 "message": {"role": "assistant", "content": content}}])
            self.assertEqual(data["usage"], {**USAGE, "completion_tokens": len(tokens), "total_tokens": 7 + len(tokens)})

    async def test_stream(self):
        text = "🎹\u2028line\u0085break"
        self.model.tokens = ("", text, None)
        for usage in (True, False):
            body = {**BODY, "stream": True, "stream_options": {"include_usage": usage}}
            res = await self.client.post(CHAT, json=body)
            self.assertTrue(res.headers["content-type"].startswith("text/event-stream"))
            events = res.text.split("\n\n")
            self.assertEqual(events[-2:], ["data: [DONE]", ""])
            chunks = [json.loads(line.removeprefix("data: ")) for line in res.iter_lines()
                      if line and line != "data: [DONE]"]
            self.assertEqual(len({(c["id"], c["created"]) for c in chunks}), 1)
            for chunk in chunks:
                self.assertTrue(chunk["id"].startswith("chatcmpl-"))
                self.assertEqual(chunk["model"], self.model.id)
                self.assertEqual(chunk["object"], "chat.completion.chunk")
            if usage:
                last = chunks.pop()
                self.assertEqual(last["choices"], [])
                self.assertEqual(last["usage"], USAGE)
            self.assertTrue(all(("usage" in c) == usage and c.get("usage") is None for c in chunks))
            choices = [c["choices"][0] for c in chunks]
            self.assertEqual(choices[0]["delta"]["role"], "assistant")
            self.assertEqual("".join(c["delta"].get("content", "") for c in choices), text)
            self.assertTrue(all(c["finish_reason"] is None for c in choices[:-1]))
            self.assertEqual(choices[-1], {"index": 0, "delta": {}, "finish_reason": "stop"})

    def assert_tool_calls(self, calls, *, stream):
        self.assertEqual(len(calls), len(CALLS.calls))
        self.assertEqual(len({call["id"] for call in calls}), len(calls))
        for index, (call, (name, arguments)) in enumerate(zip(calls, CALLS.calls)):
            self.assertTrue(call["id"].startswith("call_"))
            expected = {"id": call["id"], "type": "function", "function": {"name": name, "arguments": arguments}}
            if stream:
                expected["index"] = index
            self.assertEqual(call, expected)

    async def test_tool_calls(self):
        self.model.tokens = ("", "", CALLS)
        res = await self.client.post(CHAT, json=BODY)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["usage"], USAGE)
        choice, = data["choices"]
        self.assert_tool_calls(choice["message"].pop("tool_calls"), stream=False)
        self.assertEqual(choice, {"index": 0, "finish_reason": "tool_calls",
                                  "message": {"role": "assistant", "content": None}})

    async def test_tool_call_stream(self):
        self.model.tokens = ("", "", CALLS)
        for usage in (True, False):
            body = {**BODY, "stream": True, "stream_options": {"include_usage": usage}}
            res = await self.client.post(CHAT, json=body)
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.text.endswith("data: [DONE]\n\n"))
            chunks = [json.loads(line.removeprefix("data: ")) for line in res.iter_lines()
                      if line and line != "data: [DONE]"]
            if usage:
                last = chunks.pop()
                self.assertEqual(last["choices"], [])
                self.assertEqual(last["usage"], USAGE)
            self.assertTrue(all(("usage" in c) == usage and c.get("usage") is None for c in chunks))
            role, calls, finish = [c["choices"][0] for c in chunks]
            self.assertEqual(role["delta"], {"role": "assistant", "content": None})
            self.assertIsNone(role["finish_reason"])
            self.assertIsNone(calls["finish_reason"])
            self.assert_tool_calls(calls["delta"]["tool_calls"], stream=True)
            self.assertEqual(finish, {"index": 0, "delta": {}, "finish_reason": "tool_calls"})

    async def test_tool_call_postcheck_failure(self):
        self.model.tokens = ("", "", CALLS)
        self.model.failure = True
        for stream in (True, False):
            res = await self.client.post(CHAT, json={**BODY, "stream": stream})
            self.assertEqual(res.status_code, 500)
            self.assertEqual(res.json()["error"]["message"], "Model execution failed.")
            self.assertNotIn("lookup", res.text)

    async def test_failures(self):
        for tokens in ((), ("truncated",), (None, "extra"), ("a",) * 5, (42, None),
                       (CALLS, None), ("visible", CALLS), (ToolCalls(()),)):
            self.model.tokens = tokens
            res = await self.client.post(CHAT, json=BODY)
            self.assertEqual(res.status_code, 500)
            self.assertIn("error", res.json())
        self.model.tokens = ("ok", None)
        self.model.failure = True
        for stream in (True, False):
            res = await self.client.post(CHAT, json={**BODY, "stream": stream})
            self.assertNotIn("private", res.text)
            if stream:
                self.assertNotIn("[DONE]", res.text)
                self.assertNotIn('"stop"', res.text)
                self.assertIn("error", json.loads(res.text.strip().split("\n")[-1].removeprefix("data: ")))
            else:
                self.assertEqual(res.status_code, 500)
                self.assertIn("error", res.json())
        self.model.failure = False
        self.assertEqual((await self.client.post(CHAT, json=BODY)).status_code, 200)

    async def test_bounded_fifo(self):
        for size in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                create_app(self.model, api_key="test-key", queue_size=size)

        order, producers = [], set()
        checking, release = threading.Event(), threading.Event()

        class Paused(Model):
            def prepare(self, body):
                producers.add(threading.current_thread())
                order.append(body.pop("seed"))
                return super().prepare(body)

            def generate(self, request):
                yield from super().generate(request)
                if order[-1] == 0:
                    checking.set()
                    if not release.wait(5):
                        raise TimeoutError
                elif order[-1] == 1:
                    raise RuntimeError("private postcheck details")

        app = create_app(Paused(), api_key="test-key", queue_size=3)
        waiting = asyncio.Queue()

        def finish_active():
            # Let the producer promote the next job before the HTTP handler resumes.
            release.set()
            producer, = producers
            producer.join(1)

        async def observe(scope, receive, send):
            consumed = False

            async def read():
                nonlocal consumed
                if consumed:
                    disconnected = asyncio.Event()
                    waiting.put_nowait(disconnected)
                    await disconnected.wait()
                    asyncio.get_running_loop().call_soon(finish_active)
                    return {"type": "http.disconnect"}
                message = await receive()
                consumed = not message.get("more_body")
                return message

            await app(scope, read, send)

        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=observe), base_url="http://test", headers=AUTH)
        self.addAsyncCleanup(client.aclose)

        async def enqueue(seed, stream=False):
            task = asyncio.create_task(client.post(CHAT, json={**BODY, "seed": seed, "stream": stream}))
            return task, await asyncio.wait_for(waiting.get(), 1)

        first, _ = await enqueue(0)
        try:
            self.assertTrue(await asyncio.to_thread(checking.wait, 1))
            cancelled, _ = await enqueue(8)
            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled
            dropped, disconnected = await enqueue(9)
            second, _ = await enqueue(1)
            third, _ = await enqueue(2, stream=True)
            overflow = await asyncio.wait_for(client.post(CHAT, json={**BODY, "seed": 3}), 1)
            self.assertEqual(overflow.status_code, 429)
            self.assertEqual(overflow.headers["retry-after"], "1")
            self.assertEqual((await client.get("/metrics")).json(),
                             {"active": True, "queued": 3, "queue_size": 3, "ready": True})
            self.assertEqual(order, [0])
            disconnected.set()
            self.assertEqual((await asyncio.wait_for(dropped, 1)).status_code, 499)
        finally:
            release.set()
        responses = await asyncio.wait_for(asyncio.gather(first, second, third), 2)
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual([r.status_code for r in responses], [200, 500, 200])
        self.assertNotIn("private", responses[1].text)
        self.assertTrue(responses[2].text.endswith("data: [DONE]\n\n"))
        producer, = producers
        self.assertFalse(producer.is_alive())


class TestDisconnect(unittest.TestCase):
    def serve(self, model):
        app = create_app(model, api_key="test-key")
        server = uvicorn.Server(uvicorn.Config(app, ws="none", log_config=None, access_log=False))
        sock = self.enterContext(socket.socket())
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})

        def stop():
            server.should_exit = True
            thread.join(3)
            self.assertFalse(thread.is_alive())

        thread.start()
        self.addCleanup(stop)
        deadline = time.monotonic() + 3
        while not server.started and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(server.started)
        return self.enterContext(httpx.Client(base_url=url, headers=AUTH, timeout=2, trust_env=False))

    def test_production_cancellation(self):
        generating, draining, release = threading.Event(), threading.Event(), threading.Event()
        events = []

        class Production(Model):
            production = True

            def generate(self, request, *, cancel):
                events.append(cancel)
                if len(events) == 4:
                    yield from super().generate(request)
                    return
                generating.set()
                if len(events) != 1:
                    yield "visible"
                if not cancel.wait(3):
                    raise TimeoutError
                draining.set()
                if not release.wait(3):
                    raise TimeoutError
                raise CancelledError

        client = self.serve(Production())
        self.addCleanup(release.set)
        for stream, visible in ((True, False), (False, False), (True, True)):
            with self.subTest(stream=stream, visible=visible):
                generating.clear()
                draining.clear()
                release.clear()
                body = {**BODY, "stream": stream}
                if visible:
                    with client.stream("POST", CHAT, json=body) as response:
                        self.assertTrue(any("visible" in line for line in response.iter_lines()))
                else:
                    payload = json.dumps(body).encode()
                    with socket.create_connection(("127.0.0.1", client.base_url.port), timeout=2) as sock:
                        sock.sendall(f"POST {CHAT} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-key\r\n"
                                     f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
                        self.assertTrue(generating.wait(1))
                self.assertTrue(draining.wait(1))
                self.assertEqual(client.post(CHAT, json=BODY).status_code, 429)
                release.set()
                deadline = time.monotonic() + 1
                while client.get("/metrics").json()["active"]:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
        self.assertEqual(client.post(CHAT, json=BODY).status_code, 200)
        self.assertEqual(len(set(events)), 4)
        self.assertFalse(events[-1].is_set())

    def test_inflight_postcheck_owns_model(self):
        release, checking, finished = threading.Event(), threading.Event(), threading.Event()

        class Paused(Model):
            def generate(self, request):
                yield "visible"
                yield None
                checking.set()
                if not release.wait(5):
                    raise TimeoutError
                finished.set()

        client = self.serve(Paused())
        self.addCleanup(release.set)
        with client.stream("POST", CHAT, json={**BODY, "stream": True}) as res:
            self.assertTrue(any("visible" in line for line in res.iter_lines()))
        self.assertTrue(checking.wait(1))
        self.assertEqual(client.post(CHAT, json=BODY).status_code, 429)
        self.assertEqual(client.get("/v1/models").status_code, 200)
        release.set()
        self.assertTrue(finished.wait(1))
        deadline = time.monotonic() + 1
        while (res := client.post(CHAT, json=BODY)).status_code == 429 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(res.status_code, 200)

    def test_tokenize_detokenize_and_props(self):
        class TokenModel(Model):
            def tokenize(self, body):
                if "content" in body:
                    return [10, 20, 30]
                if "messages" in body:
                    return [1, 2, 3, 4]
                raise ValueError("expected content, prompt, or messages")

            def detokenize(self, body):
                if isinstance(body.get("tokens"), list):
                    return "hello"
                raise ValueError("expected tokens list")

            def props(self):
                return {"model_alias": self.id, "default_generation_settings": {"n_ctx": 262144}, "total_slots": 1}

        client = self.serve(TokenModel())
        res = client.post("/tokenize", json={"content": "hello"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"tokens": [10, 20, 30], "count": 3})
        res = client.post("/tokenize", json={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"tokens": [1, 2, 3, 4], "count": 4})
        self.assertEqual(client.post("/tokenize", json={}).status_code, 400)
        self.assertEqual(client.post("/tokenize", content="not-json").status_code, 400)

        res = client.post("/detokenize", json={"tokens": [10, 20, 30]})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"content": "hello"})
        self.assertEqual(client.post("/detokenize", json={}).status_code, 400)

        res = client.get("/props")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["default_generation_settings"]["n_ctx"], 262144)

    def test_max_concurrent_parallel(self):
        barrier = threading.Barrier(2, timeout=5)

        class ParallelModel:
            id = "test-model"

            def prepare(self, body):
                return SimpleNamespace(prompt_tokens=1, limit=4, stop=(), parallel=False, row={})

            def generate(self, request):
                barrier.wait()
                yield "ok"
                yield None

        app = create_app(ParallelModel(), api_key=None, queue_size=0, max_concurrent=2)

        async def _run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                self.assertEqual((await client.get("/props")).json()["total_slots"], 2)
                req = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
                r1, r2 = await asyncio.gather(
                    client.post("/v1/chat/completions", json=req),
                    client.post("/v1/chat/completions", json=req),
                )
                for r in (r1, r2):
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["choices"][0]["message"]["content"], "ok")
                m = (await client.get("/metrics")).json()
                self.assertEqual(m["max_concurrent"], 2)
                self.assertEqual(m["active_slots"], 0)

        asyncio.run(_run())
