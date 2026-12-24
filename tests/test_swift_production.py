"""Swift production HTTP tests with synthetic GGUF headers and native draws."""
from concurrent.futures import CancelledError
from io import StringIO
import json
import os
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import patch

import httpx

from src.chat_api import create_app
from src.models.glimmer.frames import decode_swift, encode
from src.serve import SupervisedModel, main


EXE = Path("/usr/bin/true")
FIRST = Path("/model-00001-of-00002.gguf")
SECOND = Path("/model-00002-of-00002.gguf")
GPUS = "0000:01:00.0,0000:03:00.0"
MESSAGES = [{"role": "user", "content": "hi"}]


class SwiftProduction(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("src.serve.read_shards", return_value=[{}]))
        self.enterContext(patch("src.serve.write_index", side_effect=lambda _, f, **kw: f.write("weights")))
        self.enterContext(patch("src.serve.write_draft_index", side_effect=lambda _, m, f: f.write("draft")))
        self.tok = self.enterContext(patch("src.serve.SwiftTokenizer")).return_value
        self.tok.chat_effort.return_value = [1, 2, 3]
        self.tok.decode.side_effect = bytes
        self.args = ["swift", str(FIRST), "--binary", str(EXE), "--supervisor", str(EXE), "--serve-production",
                     "--draft", str(EXE), "--gpus", GPUS]

    def model(self, **kwargs):
        model = SupervisedModel("swift", EXE, EXE, FIRST, EXE, production=True, **({"gpus": GPUS} | kwargs))
        self.addCleanup(model.close)
        return model

    def test_options(self):
        for extra, maximum in (([], 16384), (["--prefill-chunk", "14", "--max-output-tokens", "38"], 38)):
            with (patch.dict(os.environ, ENGINE_API_KEY="test"), patch("src.serve.uvicorn.run"),
                  patch("src.serve.create_app") as app):
                main(self.args + extra)
                model = app.call_args.args[0]
                self.assertIsNotNone(app.call_args.kwargs["lifespan"])
                self.assertEqual((model.swift_context, model.prefill_chunk, model.depth), (262144, 14, 6))
                self.assertEqual(model.max_request_bytes, 2 << 20)
                self.assertEqual(model.tokenizer.max_bytes, model.max_request_bytes)
                self.assertEqual(model.session.command, [EXE, "swift-production", EXE, FIRST, SECOND, EXE,
                                                       "--gpus", GPUS, "--max-output-tokens", str(maximum)])
                self.assertEqual(model.session.files, {"weights.txt": "weights", "draft.txt": "draft"})
                self.assertEqual(model.session.family, "swift")
                self.assertTrue(model.session.closed)
                self.assertEqual(model.max_output_tokens, maximum)

    def test_invalid_options(self):
        one = GPUS.split(",")[0]
        bad = [self.args[:-2], self.args[:-4] + self.args[-2:], self.args + ["--gpus", GPUS]]
        for value in (one, f"{one},{one}", GPUS + ",0000:02:00.0"):
            bad.append(self.args[:-1] + [value])
        for option in ("--prefill-chunk 28", "--swift-context 4096", "--mirror", "--mirror-three",
                       "--cache-slots 1", "--checkpoint-step 0", "--cache-generated", "--reuse-prefix",
                       "--resident", "--sample-depth 6", "--max-output-tokens 262144", "--max-output-tokens 0"):
            bad.append(self.args + option.split())
        for args in bad:
            with (self.subTest(args=args), patch.dict(os.environ, ENGINE_API_KEY="test"),
                  patch("sys.stderr", new_callable=StringIO), patch("src.serve.uvicorn.run"),
                  self.assertRaises(SystemExit)):
                main(args)
        for kwargs in (dict(cache_generated=True), dict(checkpoint_step=4096), dict(cache_slots=2),
                       dict(sample_depth=6), dict(swift_context=4096), dict(prefill_chunk=28),
                       dict(gpus=one), dict(gpus=None), dict(max_output_tokens=0), dict(resident=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.model(**kwargs)

    def test_prepare(self):
        model = self.model(max_output_tokens=16385)
        self.tok.chat_effort.return_value = [248319] * (262144 - 16385)
        body = dict(messages=MESSAGES, max_tokens=16385, top_k=20)
        for options in (dict(temperature=0), dict(seed=2**32-1, presence_penalty=1.5, temperature=.7)):
            request = model.prepare(body | options)
            self.assertEqual(request.row["depth"], 6)
            self.assertEqual(decode_swift(encode(request, "swift"), 16385).limit, 16385)
        for bad in (dict(max_tokens=16386), dict(top_k=64), dict(top_k=1), dict(temperature=0, presence_penalty=1)):
            with self.assertRaises(ValueError):
                model.prepare(body | bad)
        self.tok.chat_effort.return_value.append(1)
        with self.assertRaisesRegex(ValueError, "262144"):
            model.prepare(body)

    def test_cancel(self):
        model = self.model()
        event = Event()
        event.set()
        with self.assertRaises(CancelledError):
            list(model.generate(model.prepare(dict(messages=MESSAGES)), cancel=event))
        self.assertIsNone(model.session.child)

    async def test_http(self):
        model = self.model()
        finished = []

        def tokens(request, cancel):
            self.assertIsInstance(cancel, Event)
            try:
                yield from [88, 248069, *"éENDlater".encode(), 248046]
            finally:
                finished.append(True)

        model.session.tokens = tokens
        app = create_app(model, api_key="test")
        async with httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(app=app),
                                     headers={"authorization": "Bearer test"}) as client:
            async def post(**fields):
                body = dict(model=model.id, messages=MESSAGES, **fields)
                return await client.post("/v1/chat/completions", json=body)

            self.assertEqual((await client.get("/ready")).status_code, 503)
            self.assertEqual((await post(top_k=64)).status_code, 400)
            data = (await post()).json()
            self.assertEqual(data["choices"][0]["message"], {"role": "assistant", "content": "éENDlater"})
            self.assertEqual(data["usage"]["completion_tokens"], 13)
            self.assertEqual(data["usage"]["completion_tokens_details"], {"reasoning_tokens": 1})
            self.assertEqual(data["usage"]["prompt_tokens_details"], {"cached_tokens": 0})
            stream = await post(stream=True, stop="END", stream_options={"include_usage": True})
            self.assertTrue(stream.text.endswith("data: [DONE]\n\n"))
            events = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: {")]
            self.assertEqual(events[-1]["usage"]["completion_tokens"], 7)
            self.assertEqual(events[-2]["choices"][0]["finish_reason"], "stop")
            self.assertEqual("".join(x["choices"][0]["delta"].get("content", "") for x in events[:-1]), "é")
            self.assertEqual(finished, [True, True])
