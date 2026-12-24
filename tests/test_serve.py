"""Supervisor contract tests use only synthetic output and optional GGUF header reads."""

import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import httpx

from src.chat_model import ChatRequest, MODELS
from src.serve import main, _Resident, _tokens


SWIFT = """device 0 start 30000 MiB free
device 1 start 30000 MiB free
device 0 loaded 8000 MiB free
device 1 loaded 8000 MiB free
token 0 0 32
token 0 1 248046
device 0 end 8000 MiB free
device 1 end 8000 MiB free
replay passed
"""
GLIMMER = """token 0 0 200007
prefill 0 1 5000
token 0 1 200008
step 0 1 1 1 1234
finish 0 2 stop
Glimmer passed
"""
# Pinned IDs for a private message, EOM and a public "visible" answer.
GLIMMER_DRAFT = """token 0 0 328
prefill 0 {0} 17
token 0 1 19669
token 0 2 200023
token 0 3 13361
step 0 {0} 5 3 44
token 0 4 200007
token 0 5 200022
token 0 6 140680
step 0 {1} 4 3 32
token 0 7 328
step 0 {2} 1 1 11
token 0 8 76976
token 0 9 200023
token 0 10 18017
token 0 11 200008
step 0 {3} 5 4 33
finish 0 12 stop
Glimmer passed
"""


class TestServe(unittest.TestCase):
    def test_repeated_retirement_limits_retry_to_current_request(self):
        session = _Resident(["supervisor"], {})
        self.addCleanup(session.close)
        retired = Mock(returncode=os.EX_TEMPFAIL)
        retired.poll.return_value = os.EX_TEMPFAIL
        live = Mock(returncode=0)
        live.poll.return_value = None

        def launch(*args, cwd, **kwargs):
            if start.call_count <= 2:
                (cwd / "retired").touch()
                return retired
            return live

        with patch("src.serve.subprocess.Popen", side_effect=launch) as start, patch.object(
                session, "_send", side_effect=[BytesIO(b"ok"), BytesIO(b"Glimmer passed\n")]) as send:
            with self.assertRaisesRegex(RuntimeError, "retire"):
                with session.request("first", None):
                    self.fail("request replayed after two retirements")
            self.assertEqual(start.call_count, 2)
            send.assert_not_called()
            with session.request("next", None) as (stream, seq):
                self.assertEqual((stream.read(), seq), (b"ok", 0))
            send.assert_called_once_with(b"R")
            session.close()

    def test_native_records(self):
        request = ChatRequest([12], 2, {}, False)
        for family, output, ids in (("swift", SWIFT, [32, 248046]), ("glimmer", GLIMMER, [200007, 200008])):
            self.assertEqual(list(_tokens(BytesIO(output.encode()), family, request)), ids)
            for bad in (output[:-1], output + "extra\n", output.replace("token 0 1", "token 0 0"),
                        output.replace("token 0 0", "token 1 0"), output.replace("token 0 0", "token 0 1"),
                        output.replace("step 0 1", "step 0 2").replace("device 1 end", "device 0 end"),
                        output.replace("finish 0 2 stop", "finish 0 2 limit").replace("248046", "248046 0")):
                with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                    list(_tokens(BytesIO(bad.encode()), family, request))
        limit = GLIMMER.replace("200008", "65").replace("stop", "limit")
        self.assertEqual(list(_tokens(BytesIO(limit.encode()), "glimmer", request)), [200007, 65])

    def test_glimmer_draft_records(self):
        def parse(output, limit=128, depth=4):
            request = ChatRequest([12], limit, {"depth": depth}, False)
            return list(_tokens(BytesIO(output.encode()), "glimmer", request))

        output = GLIMMER_DRAFT.format(1, 4, 7, 8)
        self.assertEqual(parse(output)[-2:], [18017, 200008])
        self.assertEqual(parse(output.replace("200008", "200001"))[-1], 200001)
        limit = output.replace("200008", "65").replace("stop", "limit").replace("8 5 4", "8 4 4")
        self.assertEqual(len(parse(limit, limit=12)), 12)
        with self.assertRaises(RuntimeError):
            parse(output, depth=0)
        for bad in (output.split("step 0 4")[0], output.replace("4 4 3 32", "4 5 3 32"),
                    output.replace("1 5 3 44", "1 5 2 44"), output.replace("7 1 1 11", "6 1 1 11"),
                    output.replace("token 0 6", "token 0 7"), output.replace("18017", "200001"),
                    output.replace("token 0 7 328\nstep 0 7 1 1", "step 0 7 1 0"),
                    output.replace("step 0 7 1 1 11\ntoken 0 8 76976", "token 0 8 76976\nstep 0 7 1 2 11")):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                parse(bad)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.supervisor = self.root / "supervisor with spaces"
        self.binary = self.root / "native"
        self.binary.write_text(f"#!{sys.executable} -B\nraise SystemExit(1)\n")
        self.binary.chmod(0o700)

    def app(self, family, target, script, draft=None, *, chunk=None, swift_context=None):
        self.supervisor.write_text(f"""#!{sys.executable} -B
import json, os, pathlib, sys
root = pathlib.Path(__file__).parent
cwd = pathlib.Path.cwd()
assert cwd.stat().st_mode & 0o777 == 0o700
assert 'ENGINE_API_KEY' not in os.environ
with (root / 'calls').open('a') as log:
    print(json.dumps([sys.argv, str(cwd), {{p.name:p.read_text() for p in cwd.iterdir()}}]), file=log)
{script}
""")
        self.supervisor.chmod(0o700)
        args = [family, str(target), "--binary", str(self.binary), "--supervisor", str(self.supervisor)]
        if draft:
            args += ["--draft", str(draft)]
        if swift_context is not None:
            args += ["--swift-context", str(swift_context)]
        if chunk is not None:
            args += ["--prefill-chunk", str(chunk)]
        self.enterContext(patch.dict(os.environ, ENGINE_API_KEY="key"))
        with patch("src.serve.uvicorn.run") as run:
            main(args)
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        return run.call_args.args[0]

    def send(self, app, family, **fields):
        async def post():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                body = {"model": MODELS[family], "messages": [{"role": "user", "content": "Hi"}], **fields}
                return await client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer key"})
        return asyncio.run(post())

    def call(self, family, *paths):
        argv, cwd, files = json.loads((self.root / "calls").read_text())
        self.assertEqual(argv, [str(self.supervisor), family, str(self.binary), *map(str, paths)])
        self.assertFalse(Path(cwd).exists())
        return files

    def test_incompatible_prefill_chunk(self):
        for family, chunk in (("glimmer", 14), ("glimmer", 16), ("glimmer", 28), ("swift", 32)):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.app(family, self.binary, "", chunk=chunk)
        self.assertFalse((self.root / "calls").exists())

    def test_swift_context(self):
        for family, context, chunk in (("glimmer", 8192, None), ("swift", 2048, None), ("swift", 8192, 28),
                                       ("swift", 16384, 28)):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.app(family, self.binary, "", chunk=chunk, swift_context=context)

        first = self.root / "swift-00001-of-00002.gguf"
        second = self.root / "swift-00002-of-00002.gguf"
        tok = Mock(pieces=range(248320))
        for context in (8192, 16384):
            for draft, chunk in ((None, None), (self.binary, 14)):
                with (patch("src.serve.read_shards", return_value=[{}]),
                      patch("src.serve.SwiftTokenizer", return_value=tok),
                      patch("src.serve.write_index") as write_index, patch("src.serve.write_draft_index")):
                    app = self.app("swift", first, f"print({SWIFT!r}, end='')", draft, chunk=chunk, swift_context=context)
                self.assertTrue(write_index.call_args.kwargs["indexed"])
                tok.chat_effort.return_value = [1] * (context-127)
                self.assertEqual(self.send(app, "swift").status_code, 400)
                self.assertFalse((self.root / "calls").exists())
                tok.chat_effort.return_value = [1] * (context-128)
                self.assertEqual(self.send(app, "swift", temperature=0).status_code, 200)
                files = self.call("swift", first, second, *([draft] if draft else []))
                self.assertEqual(files["context.txt"], f"{context} 14\n")
                self.assertEqual(files.get("depth.txt"), "4\n" if draft else None)
                self.assertTrue(files["requests.txt"].startswith(f"1\n{context-128} 128 -1 "))
                (self.root / "calls").unlink()

    def test_glimmer_prefill_protocol(self):
        tok = Mock()
        tok.chat.return_value = [1] * 49
        script = "print('token 0 0 200001\\nprefill 0 49 42\\nfinish 0 1 stop\\nGlimmer passed')"
        for chunk, trial, header in ((None, "chat", "1 19"), (32, "chat32-v1", "chat32-v1 1 18")):
            for draft in (None, self.root / "draft"):
                with (patch("src.serve.target", return_value=("52 42\n", {})),
                      patch("src.serve.GlimmerTokenizer", return_value=tok),
                      patch("src.serve.draft_layout", return_value="draft\n")):
                    app = self.app("glimmer", self.binary, script, draft, chunk=chunk)
                self.assertEqual(self.send(app, "glimmer", seed=42).status_code, 200)
                files = self.call("glimmer", self.binary, *([draft] if draft else []))
                self.assertEqual(files["trial.txt"], trial + "\n")
                self.assertEqual(files.get("draft.txt"), "draft\n" if draft else None)
                row = f"49 128 42 1 0.95 {4 if draft else 0} 20" + " 1" * 49
                self.assertEqual(files["requests.txt"], f"{header}\n{row}\n")
                (self.root / "calls").unlink()

    def test_fresh_directory_after_success(self):
        tok = Mock()
        tok.chat.return_value = [1]
        with patch("src.serve.target", return_value=("52 42\n", {})), patch(
                "src.serve.GlimmerTokenizer", return_value=tok):
            app = self.app("glimmer", self.binary, f"print({GLIMMER!r}, end='')")
        for _ in range(2):
            self.assertEqual(self.send(app, "glimmer").status_code, 200)
        first, second = (json.loads(line)[1] for line in (self.root / "calls").read_text().splitlines())
        self.assertNotEqual(first, second)
        self.assertFalse(Path(first).exists() or Path(second).exists())

    def test_staging_error_does_not_block_next_request(self):
        tok = Mock()
        tok.chat.return_value = [1]
        with patch("src.serve.target", return_value=("52 42\n", {})), patch(
                "src.serve.GlimmerTokenizer", return_value=tok):
            app = self.app("glimmer", self.binary, f"print({GLIMMER!r}, end='')")
        with patch.object(Path, "write_text", side_effect=OSError("staging failed")):
            self.assertEqual(self.send(app, "glimmer").status_code, 500)
        self.assertFalse((self.root / "calls").exists())
        self.assertEqual(self.send(app, "glimmer").status_code, 200)
        self.call("glimmer", self.binary)

    def test_failure_drains_and_latches(self):
        tok = Mock()
        tok.chat.return_value = [1]
        for script in (f"print({GLIMMER!r}, end='')\nsys.exit(1)",
                       "print('malformed\\n' + 'x'*1000000, flush=True)\n(root / 'drained').touch()"):
            with patch("src.serve.target", return_value=("52 42\n", {})), patch(
                    "src.serve.GlimmerTokenizer", return_value=tok):
                app = self.app("glimmer", self.binary, script)
            for _ in range(2):
                self.assertEqual(self.send(app, "glimmer").status_code, 500)
            self.call("glimmer", self.binary)
            (self.root / "calls").unlink()
        self.assertTrue((self.root / "drained").exists())

    @unittest.skipUnless(os.getenv("CHAT_TEST_MODELS"), "requires pinned Swift and DFlash2 headers")
    def test_swift_wide(self):
        root = Path(os.environ["CHAT_TEST_MODELS"]).resolve() / "qwen4-35b-a3b"
        first = root / "swift-q8-ple-q8-660ec6c/Q8_0/Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
        app = self.app("swift", first, f"print({SWIFT!r}, end='')", chunk=28)
        for n in (512, 513, 3968):
            with patch("src.serve.SwiftTokenizer.chat_effort", return_value=[1] * n):
                response = self.send(app, "swift", reasoning_effort="off", temperature=0)
            self.assertEqual(response.json()["usage"]["prompt_tokens"], n)
        files = [json.loads(line)[2] for line in (self.root / "calls").read_text().splitlines()]
        self.assertEqual([f["context.txt"] for f in files], ["4096 28\n"] * 3)

    @unittest.skipUnless(os.getenv("CHAT_TEST_MODELS"), "requires pinned Swift and DFlash2 headers")
    def test_swift(self):
        root = Path(os.environ["CHAT_TEST_MODELS"]).resolve() / "qwen4-35b-a3b"
        first = root / "swift-q8-ple-q8-660ec6c/Q8_0/Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
        second = first.with_name(first.name.replace("00001", "00002"))
        draft = root / "dflash2-radixark/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
        app = self.app("swift", first, f"print({SWIFT!r}, end='')", draft)
        response = self.send(app, "swift", reasoning_effort="off", temperature=0).json()
        self.assertEqual(response["choices"][0]["message"]["content"], "A")
        self.assertEqual(response["usage"]["completion_tokens"], 2)
        files = self.call("swift", first, second, draft)
        self.assertEqual(files["depth.txt"], "4\n")
        self.assertEqual(files["context.txt"], "4096 14\n")
        self.assertIn("indexer.", files["weights.txt"])
        self.assertIn("selector_hidden.weight", files["draft.txt"])
        self.assertTrue(files["requests.txt"].startswith(f"1\n{response['usage']['prompt_tokens']} 128 -1 "))

    @unittest.skipUnless(os.getenv("CHAT_TEST_MODELS"), "requires pinned Glimmer header")
    def test_glimmer(self):
        path = Path(os.environ["CHAT_TEST_MODELS"]).resolve() / (
            "muse-glimmer-1.5-30b/meta-int4-916bf4e6/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        script = """n = int((cwd / 'requests.txt').read_text().split()[2])
print(f'token 0 0 200001\\nprefill 0 {n} 42\\nfinish 0 1 stop\\nGlimmer passed')"""
        app = self.app("glimmer", path, script)
        response = self.send(app, "glimmer", seed=42, top_k=64).json()
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(response["usage"]["completion_tokens"], 1)
        n = response["usage"]["prompt_tokens"]
        files = self.call("glimmer", path)
        self.assertEqual(files["trial.txt"], "chat\n")
        self.assertTrue(files["layout.txt"].startswith("52 "))
        self.assertTrue(files["requests.txt"].startswith(f"1 {(n+15)//16+15}\n{n} 128 42 1 0.95 0 64 "))

    @unittest.skipUnless(os.getenv("CHAT_TEST_MODELS"), "requires pinned Glimmer and DFlash2 headers")
    def test_glimmer_draft(self):
        path = Path(os.environ["CHAT_TEST_MODELS"]).resolve() / (
            "muse-glimmer-1.5-30b/meta-int4-916bf4e6/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        draft = path.with_name("dflash-" + path.name)
        script = f"""n = int((cwd / 'requests.txt').read_text().split()[2])
print({GLIMMER_DRAFT!r}.format(n, n+3, n+6, n+7), end='')"""
        app = self.app("glimmer", path, script, draft)
        response = self.send(app, "glimmer", seed=42, top_k=64, stream=True, stream_options={"include_usage": True})
        events = response.text.strip().split("\n\n")
        self.assertEqual(events.pop(), "data: [DONE]")
        chunks = [json.loads(event.removeprefix("data: ")) for event in events]
        usage = chunks.pop()["usage"]
        self.assertEqual(usage["completion_tokens"], 12)
        choices = [chunk["choices"][0] for chunk in chunks]
        self.assertEqual("".join(choice["delta"].get("content", "") for choice in choices), "visible")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        n = usage["prompt_tokens"]
        files = self.call("glimmer", path, draft)
        self.assertEqual(files["trial.txt"], "chat\n")
        self.assertTrue(files["draft.txt"].startswith("5 1883980192\nselector_predecessor "))
        self.assertTrue(files["requests.txt"].startswith(f"1 {(n+15)//16+15}\n{n} 128 42 1 0.95 4 64 "))
