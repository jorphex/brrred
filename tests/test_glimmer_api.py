"""Production Glimmer stream and non-stream compatibility using synthetic channels."""

import json
import unittest
from unittest.mock import Mock

import httpx

from src.chat_api import create_app
from src.chat_model import ChatModel
from src.models.glimmer.channels import Delta
from src.models.glimmer.chat import WIDE_CONTEXT


class Model(ChatModel):
    production = True
    glimmer_context = WIDE_CONTEXT
    max_output_tokens = 16384

    def __init__(self):
        tokenizer = Mock()
        tokenizer.chat.return_value = tokenizer.render.return_value = [1] * 160
        super().__init__("glimmer", tokenizer, 4)

    def generate(self, request, cancel=None):
        self.drained = False
        try:
            yield from self.deltas
        finally:
            self.drained = True

    def status(self):
        return {"ready": True, "cached_tokens": 128}


class GlimmerAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = Model()
        app = create_app(self.model, api_key="test")
        self.client = httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app),
                                        headers={"authorization": "Bearer test"})
        self.addAsyncCleanup(self.client.aclose)
        self.body = {"model": self.model.id, "messages": [{"role": "user", "content": "hello"}],
                     "tools": [{"type": "function", "function": {"name": "read"}}]}

    async def post(self, **fields):
        return await self.client.post("/v1/chat/completions", json=self.body | fields)

    async def events(self, **fields):
        res = await self.post(stream=True, stream_options={"include_usage": True}, **fields)
        self.assertEqual(res.status_code, 200)
        data = [s[6:] for s in res.iter_lines() if s.startswith("data: ")]
        self.assertEqual(data.pop(), "[DONE]")
        return [json.loads(event) for event in data]

    async def test_channels(self):
        self.model.deltas = [Delta(reasoning_content="check", reasoning=True), Delta(content="hello"),
                             Delta(call=("read", "{}")), Delta(call=("read", "{}"), stop=True)]
        chunks = await self.events()
        usage = chunks.pop()["usage"]
        self.assertEqual(usage["prompt_tokens_details"], {"cached_tokens": 128})
        self.assertEqual(usage["completion_tokens_details"], {"reasoning_tokens": 1})
        self.assertEqual(usage["completion_tokens"], 4)
        choices = [c["choices"][0] for c in chunks]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        deltas = [c["delta"] for c in choices[1:-1]]
        self.assertEqual(deltas[:2], [{"reasoning_content": "check"}, {"content": "hello"}])
        calls = [d["tool_calls"][0] for d in deltas[2:]]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        data = (await self.post()).json()
        msg = data["choices"][0]["message"]
        self.assertEqual((msg["content"], msg["reasoning_content"]), ("hello", "check"))
        self.assertEqual(len(msg["tool_calls"]), 2)
        self.assertEqual(data["usage"], usage)

    async def test_stops(self):
        self.model.deltas = [Delta(reasoning_content="end", reasoning=True), Delta(content="a🎹é"),
                             Delta(content="n"), Delta(content="dleak"), Delta(content="oops"), Delta(stop=True)]
        for stops in ("énd", ["zz", "énd", "🎹x"]):
            msg = (await self.post(stop=stops)).json()
            self.assertEqual(msg["choices"][0]["message"]["content"], "a🎹")
            self.assertEqual(msg["usage"]["completion_tokens"], 4)
            self.assertTrue(self.model.drained)
            events = await self.events(stop=stops)
            self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in events[:-1]), "a🎹")
        self.model.deltas = [Delta(content="a🎹é"), Delta(stop=True)]
        self.assertEqual((await self.post(stop="énd")).json()["choices"][0]["message"]["content"], "a🎹é")

    async def test_one_call(self):
        self.model.deltas = [Delta(content="hi a"), Delta(call=("read", "{}")),
                             Delta(call=("read", "{}"), stop=True)]
        events = await self.events(parallel_tool_calls=False, stop="abc")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 2)
        steps = [e["choices"][0] for e in events[:-1]]
        self.assertEqual(steps[-1]["finish_reason"], "tool_calls")
        self.assertEqual([s["delta"].get("content") for s in steps[1:3]], ["hi ", "a"])
        self.assertEqual(len(steps[3]["delta"]["tool_calls"]), 1)
        self.assertTrue(self.model.drained)

    async def test_mixed_stop(self):
        self.model.deltas = [Delta(content="aEN"), Delta(reasoning_content="check", reasoning=True),
                             Delta(call=("read", "{}")), Delta(content="D leak"), Delta(stop=True)]
        reply = (await self.post(stop="END")).json()
        choice = reply["choices"][0]
        self.assertEqual(choice["message"]["content"], "a")
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(reply["usage"]["completion_tokens"], 4)
        chunks = await self.events(stop="END")
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-1]), "a")

    async def test_history(self):
        self.model.deltas = [Delta(content="hi"), Delta(stop=True)]
        assistant = {"role": "assistant", "content": "ok", "reasoning_content": "consider"}
        messages = (self.body["messages"] + [assistant]) * 25 + self.body["messages"]
        self.assertEqual((await self.post(messages=messages, tools=[])).status_code, 200)
        self.assertEqual(self.model.tokenizer.render.call_args.args[0], messages)
        assistant["reasoning_content"] = 1
        self.assertEqual((await self.post(messages=messages, tools=[])).status_code, 400)

    async def test_options(self):
        self.model.deltas = [Delta(content="hi"), Delta(stop=True)]
        opts = dict(min_p=0, presence_penalty=0, frequency_penalty=0, metadata={}, store=False,
                    user="local", parallel_tool_calls=False, tool_choice="none", max_tokens=2048)
        for k in (1, 21, 64):
            self.assertEqual((await self.post(top_k=k, **opts)).status_code, 200)
            self.assertIsNone(self.model.tokenizer.render.call_args.kwargs["tools"])
        messages = self.body["messages"] * 51
        self.assertEqual((await self.post(messages=messages, tools=[])).status_code, 200)
        for bad in (dict(store=True), dict(store="yes"), dict(top_k=65), dict(min_p=.1), dict(stop=""), dict(stop=["x"] * 5),
                    dict(stop=[4]), dict(frequency_penalty=1), dict(tool_choice="required")):
            self.assertEqual((await self.post(**bad)).status_code, 400)
