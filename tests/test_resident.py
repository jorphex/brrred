"""Exercise a synthetic trusted supervisor without a model, GPU or listener."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import httpx

from src.chat_api import create_app
from src.chat_model import MODELS
from src.serve import SupervisedModel, main
from tests.test_serve import GLIMMER_DRAFT


FAKE = r"""
import json, os, pathlib, socket, sys, time
root = pathlib.Path(__file__).parent
cwd = pathlib.Path.cwd()
assert cwd.stat().st_mode & 0o777 == 0o700 and 'ENGINE_API_KEY' not in os.environ
assert sys.argv[1] == 'glimmer-resident'
if mode == 'selected':
    assert sys.argv[2:] == [str(root/'native')]*2 + ['--gpus', '0000:03:00.0']
trial = (cwd/'trial.txt').read_text()
assert trial == ('resident32-cache-mirror-v1\n' if mode == 'cache128-mirror' else
                 'resident128-cache-v1\n' if mode == 'cache128' else
                 'resident32-cache-v1\n' if mode == 'cache32' else
                 'resident-cache-v1\n' if mode.startswith('cache') else 'resident\n')
assert (cwd/'layout.txt').read_text() == '52 42\n'
assert (cwd/'draft.txt').exists() == (len(sys.argv) == 5)
with (root/'starts').open('a') as log:
    print(cwd, file=log)
control = socket.socket(fileno=0)
for seq in range(10):
    cmd, fds, _, _ = socket.recv_fds(control, 1, 1)
    if cmd == b'':
        (root/'aborted').touch()
        sys.exit(1)
    fd, = fds
    with os.fdopen(fd, 'w') as out:
        if cmd == b'Q':
            (root/'quit').touch()
            print('Glimmer passed', file=out)
            if mode == 'bad-close':
                print('extra', file=out)
            sys.exit(1 if mode == 'bad-exit' else 0)
        assert cmd == b'R'
        path = cwd/str(seq)
        assert not (cwd/str(seq-1)).exists()
        wire = (path/'requests.txt').read_text()
        with (root/'requests').open('a') as log:
            print(json.dumps(wire), file=log)
        n = int(wire.split('\n', 1)[1].split(' ', 1)[0])
        if mode.startswith('cache'):
            cached = ([0, 261888][seq] if mode.startswith('cache128') else
                      [0, 144, 128, 0][seq] if mode == 'cache32' else [0, 144, 144, 0][seq])
            print('Glimmer cached', seq, 16 if mode == 'cache-bad' else cached, file=out)
        if mode == 'malformed':
            print('invalid\n' + 'x'*1000000, file=out, flush=True)
            (root/'drained').touch()
            continue
        if mode == 'draft' or mode.startswith('cache128'):
            print(draft.format(n, n+3, n+6, n+7), end='', file=out)
        else:
            print(f'token 0 0 12\nprefill 0 {n} 1\ntoken 0 1 200023\nstep 0 {n} 1 1 1', file=out)
            print(f'token 0 2 65\nstep 0 {n+1} 1 1 1\ntoken 0 3 200008\nstep 0 {n+2} 1 1 1', file=out)
            print('finish 0 4 stop', file=out, flush=True)
        if mode == 'pause' and seq == 0:
            (root/'checking').touch()
            deadline = time.monotonic()+5
            while not (root/'release').exists():
                assert time.monotonic() < deadline
                time.sleep(.005)
        if mode == 'eof':
            sys.exit(1)
        if mode in ('retire', 'unverified') and seq == 0:
            (cwd/'retiring').touch()
        print(f'Glimmer checked {seq + int(mode == "stale")}', file=out)
        if mode == 'trailing':
            print('extra', file=out)
    if mode in ('retire', 'unverified'):
        time.sleep(.1)
        if mode == 'retire':
            (cwd/'retired').touch()
        sys.exit(75)
"""

URL = "/v1/chat/completions"
BODY = {"model": MODELS["glimmer"], "messages": [{"role": "user", "content": "Hi"}], "seed": 42}
AUTH = {"Authorization": "Bearer key"}


def send(app, **fields):
    async def post():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post(URL, json=BODY | fields, headers=AUTH)
    return asyncio.run(post())


class TestResident(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.binary = self.root / "native"
        self.binary.write_text("#!/bin/sh\nexit 1\n")
        self.binary.chmod(0o700)
        self.supervisor = self.root / "fake supervisor"
        self.tok = Mock()
        self.tok.chat.side_effect = lambda messages, effort: [ord(c) for c in messages[0]["content"]]
        self.tok.decode.side_effect = lambda ids: {12: b" to=user", 65: b"A"}.get(ids[0], b"")
        self.enterContext(patch("src.serve.target", return_value=("52 42\n", {})))
        self.enterContext(patch("src.serve.draft_layout", return_value="draft\n"))
        self.enterContext(patch("src.serve.GlimmerTokenizer", return_value=self.tok))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("ENGINE_API_KEY", None)

    def fake(self, mode):
        draft = GLIMMER_DRAFT.removesuffix("Glimmer passed\n")
        self.supervisor.write_text(f"#!{sys.executable} -B\nmode={mode!r}\ndraft={draft!r}\n{FAKE}")
        self.supervisor.chmod(0o700)

    def app(self, mode):
        self.fake(mode)
        self.model = SupervisedModel("glimmer", self.supervisor, self.binary, self.binary,
                                     self.binary if mode == "draft" else None, resident=True,
                                     prefill_chunk=32 if mode == "cache32" else None,
                                     reuse_prefix=mode.startswith("cache"))
        self.addCleanup(self.model.close)
        return create_app(self.model, api_key="key")

    def launches(self):
        return (self.root / "starts").read_text().splitlines()

    def wires(self):
        return list(map(json.loads, (self.root / "requests").read_text().splitlines()))

    def test_operator_opt_in(self):
        self.fake("ok")
        args = [str(self.binary), "--supervisor", str(self.supervisor), "--binary", str(self.binary), "--resident"]
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main(["swift", *args])
        os.environ["ENGINE_API_KEY"] = "key"

        def requests(app):
            result = send(app, top_k=64).json()
            self.assertEqual(result["choices"][0]["message"]["content"], "A")
            result = send(app, messages=[{"role": "user", "content": "X"}], temperature=0, max_tokens=8)
            self.assertEqual(result.json()["usage"]["completion_tokens"], 4)

        def serve(app, **kwargs):
            async def lifespan():
                async with app.router.lifespan_context(app):
                    await asyncio.to_thread(requests, app)
                self.assertTrue((self.root / "quit").exists())
            asyncio.run(lifespan())

        with patch("src.serve.uvicorn.run", side_effect=serve):
            main(["glimmer", *args])
        cwd, = self.launches()
        self.assertFalse(Path(cwd).exists())
        self.assertTrue((self.root / "quit").exists())
        self.assertEqual(self.wires(), ["1 16\n2 128 42 1 0.95 0 64 72 105\n", "1 1\n1 8 -1 1 0.95 0 20 88\n"])

    def test_wide_opt_in(self):
        self.check_wide("cache128")

    def test_gpu_opt_in(self):
        self.fake("selected")
        args = [str(self.binary), "--supervisor", str(self.supervisor), "--binary", str(self.binary)]
        selected = ["--gpus", "0000:03:00.0"]
        os.environ["ENGINE_API_KEY"] = "key"
        invalid = [["swift", *args, *selected], ["glimmer", *args, *selected],
                   ["glimmer", *args, "--resident", *selected, *selected]]
        for gpus in ("", "2", "0000:ff:00.0", "0000:03:00.0,0000:01:00.0"):
            invalid.append(["glimmer", *args, "--resident", "--gpus", gpus])
        with patch("src.serve.target") as target, patch("sys.stderr"):
            for argv in invalid:
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    main(argv)
            with self.assertRaises(ValueError):
                SupervisedModel("glimmer", self.supervisor, self.binary, self.binary, None, gpus=selected[1])
            target.assert_not_called()
        with patch("src.serve.uvicorn.run", side_effect=lambda app, **kw: self.assertEqual(send(app).status_code, 200)):
            main(["glimmer", *args, "--resident", *selected])
        self.assertTrue((self.root / "quit").exists())

    def test_wide_mirror_opt_in(self):
        self.check_wide("cache128-mirror", "--mirror")

    def check_wide(self, mode, *flags):
        self.fake(mode)
        options = dict(resident=True, reuse_prefix=True, prefill_chunk=128, draft=self.binary)
        for invalid in ({"resident": False}, {"reuse_prefix": False}, {"draft": None}, {"mirror_three": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                SupervisedModel("glimmer", self.supervisor, self.binary, self.binary, **(options | invalid))

        args = ["glimmer", str(self.binary), "--supervisor", str(self.supervisor), "--binary", str(self.binary),
                "--resident", "--reuse-prefix", "--prefill-chunk", "128"]
        os.environ["ENGINE_API_KEY"] = "key"
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main([*args, *flags])
        with patch("sys.stderr"), patch("src.serve.uvicorn.run"), self.assertRaises(SystemExit):
            main([*args, "--draft", str(self.binary), "--mirror-three"])
        self.tok.chat.side_effect = lambda messages, effort: [201999] * (len(messages[0]["content"]) // 5)

        def serve(app, **kwargs):
            self.assertEqual(self.tok.max_bytes, 2097152)
            for size, status in ((2097152, 413), (5 * 262017, 400), (5 * 262016, 200), (5 * 262016, 200)):
                result = send(app, messages=[{"role": "user", "content": "a" * size}])
                self.assertEqual(result.status_code, status)
                if status == 200:
                    self.assertEqual(result.json()["usage"]["prompt_tokens"], 262016)

        with patch("src.serve.uvicorn.run", side_effect=serve):
            main([*args, "--draft", str(self.binary), *flags])
        first, repeat = self.wires()
        self.assertTrue(first.startswith("chat128-v1 1 2062\n262016 128 42 1 0.95 4 20 "))
        self.assertEqual(first, repeat)
        self.assertEqual(len(self.launches()), 1)

    def test_mirror_opt_in(self):
        self.check_mirror("--mirror", "resident32-cache-mirror-v1\n", mirror=True)

    def test_mirror_three_opt_in(self):
        self.check_mirror("--mirror-three", "resident32-cache-three-v1\n", mirror_three=True)

    def check_mirror(self, flag, trial, **profile):
        self.fake("ok")
        options = dict(resident=True, reuse_prefix=True, prefill_chunk=32, draft=self.binary)
        for key in options:
            with self.subTest(key=key), self.assertRaises(ValueError):
                SupervisedModel("glimmer", self.supervisor, self.binary, self.binary,
                                **profile, **(options | {key: None}))

        args = ["glimmer", str(self.binary), "--supervisor", str(self.supervisor), "--binary", str(self.binary),
                "--resident", "--reuse-prefix", "--prefill-chunk", "32", flag]
        os.environ["ENGINE_API_KEY"] = "key"
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main(args)
        gpus = "0000:03:00.0,0000:01:00.0" + (",0000:02:00.0" if flag == "--mirror-three" else "")
        with patch("src.serve.uvicorn.run"), patch("src.serve.create_app") as app:
            main([*args, "--draft", str(self.binary), "--gpus", gpus])
        model = app.call_args.args[0]
        self.addCleanup(model.close)
        self.assertEqual(model.session.command, [self.supervisor, "glimmer-resident", self.binary, self.binary,
                                                 self.binary, "--gpus", gpus])
        self.assertEqual(model.depth, 4)
        self.assertEqual(model.files["trial.txt"], trial)

    def test_exclusive_mirrors(self):
        self.fake("ok")
        with self.assertRaises(ValueError):
            SupervisedModel("glimmer", self.supervisor, self.binary, self.binary, self.binary,
                            resident=True, reuse_prefix=True, prefill_chunk=32, mirror=True, mirror_three=True)
        os.environ["ENGINE_API_KEY"] = "key"
        with patch("sys.stderr"), patch("src.serve.uvicorn.run"), self.assertRaises(SystemExit):
            main(["glimmer", str(self.binary), "--supervisor", str(self.supervisor), "--binary", str(self.binary),
                  "--resident", "--reuse-prefix", "--prefill-chunk", "32", "--draft", str(self.binary),
                  "--mirror", "--mirror-three"])

    def test_cached_prefix(self):
        for mode in ("cache", "cache32"):
            app = self.app(mode)
            for prompt in ("a"*157, "a"*157, "a"*160, "x"*160):
                result = send(app, messages=[{"role": "user", "content": prompt}])
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["usage"]["prompt_tokens"], len(prompt))
            self.model.close()
        app = self.app("cache-bad")
        self.assertEqual(send(app).status_code, 500)
        self.assertTrue(self.model.session.closed)

    def test_draft(self):
        app = self.app("draft")
        for seed in (42, 77):
            response = send(app, seed=seed, stream=True, stream_options={"include_usage": True})
            self.assertIn('"completion_tokens": 12', response.text)
            self.assertTrue(response.text.endswith("data: [DONE]\n\n"))
        self.assertEqual(self.wires(), [f"1 16\n2 128 {seed} 1 0.95 4 20 72 105\n" for seed in (42, 77)])
        self.assertEqual(len(self.launches()), 1)

    def test_restart_only_after_verified_retirement(self):
        for mode in ("retire", "unverified"):
            app = self.app(mode)
            self.assertEqual(send(app).status_code, 200)
            prior = self.model.session.child
            self.fake("ok")
            if mode == "retire":
                self.assertEqual(send(app).status_code, 200)
                self.assertEqual(self.model.session.seq, 1)
                self.assertIsNot(self.model.session.child, prior)
            else:
                self.assertEqual(send(app).status_code, 500)
                self.assertTrue(self.model.session.closed)
            self.assertEqual(prior.returncode, 75)
            self.model.close()
        self.assertEqual(len(self.launches()), 3)
        self.assertEqual(len(self.wires()), 3)

    def test_staging_and_launch(self):
        app = self.app("ok")
        with patch.object(Path, "write_text", side_effect=OSError):
            self.assertEqual(send(app).status_code, 500)
        self.assertFalse((self.root / "starts").exists())
        with patch("src.serve.subprocess.Popen", side_effect=OSError) as launch:
            self.assertEqual(send(app).status_code, 500)
            self.assertEqual(send(app).status_code, 500)
            launch.assert_called_once()

    def test_drain_and_latch(self):
        for mode in ("malformed", "stale", "eof", "trailing"):
            with self.subTest(mode=mode):
                app = self.app(mode)
                response = send(app, stream=True)
                self.assertIn("error", response.text)
                self.assertNotIn("[DONE]", response.text)
                self.assertEqual(send(app).status_code, 500)
                self.assertFalse(Path(self.launches()[-1]).exists())
        self.assertTrue((self.root / "drained").exists())
        self.assertTrue((self.root / "aborted").exists())
        self.assertEqual(len(self.launches()), 4)

    def test_cli_reports_failed_lifespan_shutdown(self):
        self.fake("bad-exit")
        os.environ["ENGINE_API_KEY"] = "key"

        def serve(app, **kwargs):
            async def lifecycle():
                # A server can log shutdown failure and still return normally.
                with self.assertRaisesRegex(RuntimeError, "supervisor failed"):
                    async with app.router.lifespan_context(app):
                        self.assertEqual((await asyncio.to_thread(send, app)).status_code, 200)
            asyncio.run(lifecycle())

        with patch("src.serve.uvicorn.run", side_effect=serve), self.assertRaisesRegex(RuntimeError, "supervisor failed"):
            main(["glimmer", str(self.binary), "--supervisor", str(self.supervisor),
                  "--binary", str(self.binary), "--resident"])

    def test_shutdown_fails_closed(self):
        for mode in ("bad-close", "bad-exit"):
            app = self.app(mode)
            self.assertEqual(send(app).status_code, 200)
            with self.assertRaises(RuntimeError):
                self.model.close()
            self.assertEqual(send(app).status_code, 500)
            self.assertFalse(Path(self.launches()[-1]).exists())

    def test_disconnect_while_checking(self):
        app = self.app("pause")
        received = asyncio.Event()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "method": "POST",
                 "path": URL, "query_string": b"", "headers": [(b"authorization", b"Bearer key")]}
        body = json.dumps(BODY | {"stream": True}).encode()

        async def receive():
            nonlocal body
            if body:
                data, body = body, None
                return {"type": "http.request", "body": data}
            await received.wait()
            return {"type": "http.disconnect"}

        async def transmit(event):
            if b'"content": "A"' in event.get("body", b""):
                received.set()

        async def disconnect():
            await asyncio.wait_for(app(scope, receive, transmit), 3)

        try:
            asyncio.run(disconnect())
            self.assertTrue(received.is_set())
            deadline = time.monotonic() + 1
            while not (self.root / "checking").exists() and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertTrue((self.root / "checking").exists())
            self.assertEqual(send(app).status_code, 429)
            closer = threading.Thread(target=self.model.close)
            closer.start()
            closer.join(.05)
            self.assertTrue(closer.is_alive())
        finally:
            (self.root / "release").touch()
        closer.join(2)
        self.assertFalse(closer.is_alive())
        self.assertTrue((self.root / "quit").exists())
        self.assertFalse((self.root / "aborted").exists())

    def test_dispatch_failure_releases_lock_before_wait(self):
        import fcntl
        app = self.app("ok")
        self.assertEqual(send(app).status_code, 200)
        session = self.model.session
        wait = session.child.wait
        observed = []

        def check_lock():
            fd = os.open(session.root, os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                observed.append(True)
            except BlockingIOError:
                observed.append(False)
            finally:
                os.close(fd)
            return wait()

        with patch.object(session, "_send", side_effect=OSError), patch.object(session.child, "wait", check_lock):
            self.assertEqual(send(app).status_code, 500)
        self.assertEqual(observed, [True])
