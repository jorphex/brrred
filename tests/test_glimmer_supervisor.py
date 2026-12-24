"""Supervisor boundaries without device access."""
from contextlib import chdir
import fcntl
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from src.glimmer_supervisor import ProductionSession, Session, main, markers, run, send, worker
from src.hip.guard import CARDS
from src.models.glimmer.exchange import Exchange


class TestMarkers(unittest.TestCase):
    def test_swift_shutdown(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(chdir(root))
        child = Mock(returncode=0)
        child.poll.return_value = 0
        log = self.enterContext(tempfile.TemporaryFile())
        session = ProductionSession(None, child, log, None, Mock())
        session.swift = True
        with self.assertRaisesRegex(RuntimeError, "native shutdown"):
            session.await_exit()
        Path("closed").touch()
        for line in (b"Glimmer passed\n", b""):
            log.write(line)
            log.flush()
            with self.assertRaisesRegex(RuntimeError, "native shutdown"):
                session.await_exit()
        log.write(b"Swift passed\n")
        log.flush()
        session.await_exit()
        session.verify.assert_called_once()


    def test_recheck_all_markers(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        expected = {"go", "done0"}
        (path / "requests.txt").write_text("request")
        (path / "go").touch()
        previous = path / "done0"
        previous.touch()
        markers(path, expected)
        (path / "extra").touch()
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            markers(path, expected)
        (path / "extra").unlink()
        previous.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing"):
            markers(path, expected)
        for kind in ("symlink", "hardlink", "nonempty"):
            with self.subTest(kind=kind):
                if kind == "symlink":
                    previous.symlink_to("go")
                elif kind == "hardlink":
                    previous.hardlink_to(path / "go")
                else:
                    previous.write_text("x")
                with self.assertRaisesRegex(RuntimeError, "invalid marker"):
                    markers(path, expected)
                previous.unlink()
        with self.assertRaisesRegex(RuntimeError, "directory"):
            markers(path / "go", set())


class TestResponses(unittest.TestCase):
    def setUp(self):
        reader, writer = os.pipe()
        self.reader = self.enterContext(os.fdopen(reader, "rb", buffering=0))
        self.writer = self.enterContext(os.fdopen(writer, "wb", buffering=0))
        os.set_blocking(reader, False)
        os.set_blocking(writer, False)
        self.capacity = fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)

    def test_partial_write_then_full_pipe(self):
        record = b"x" * self.capacity + b"tail"
        received = bytearray()
        wait = select.select

        def drain(*args):
            received.extend(self.reader.read(self.capacity))
            return wait(*args)

        session = Mock()
        with patch("src.glimmer_supervisor.select.select", side_effect=drain):
            send(self.writer, record, session)
        session.guard.monitor.assert_called_once()
        session.check.assert_called_once()
        self.writer.close()
        self.assertEqual(received + self.reader.read(), record)

    def test_guard_failure_during_backpressure(self):
        session = Mock()
        session.guard.monitor.side_effect = RuntimeError("resident limit")
        pipe = Mock()
        pipe.write.side_effect = [BlockingIOError(), 4]
        with patch("src.glimmer_supervisor.select.select"), self.assertRaisesRegex(RuntimeError, "resident limit"):
            send(pipe, b"test", session)
        pipe.write.assert_called_once()

    def test_full_pipe_timeout(self):
        self.writer.write(b"x" * self.capacity)
        with self.assertRaisesRegex(RuntimeError, "response deadline"):
            send(self.writer, b"blocked")

    def test_broken_pipe(self):
        self.reader.close()
        with self.assertRaises(BrokenPipeError):
            send(self.writer, b"lost")


class TestLifecycle(unittest.TestCase):
    def test_supervisor_arguments(self):
        args = ["glimmer-resident", "/binary", "/model"]
        with patch("src.glimmer_supervisor.socket.socket") as sock, patch("src.glimmer_supervisor.run") as launch:
            channel = sock.return_value.__enter__.return_value
            channel.family, channel.type = socket.AF_UNIX, socket.SOCK_STREAM
            for draft in ([], ["/draft"]):
                for gpu in ([], ["--gpus", "0000:03:00.0"]):
                    main([*args, *draft, *gpu])
                    launch.assert_called_with(channel, *map(Path, args[1:] + draft), gpus=gpu[-1] if gpu else None)
            for bad in (["--gpus"], ["--gpus", "a", "--gpus", "b"], ["--gpus", "a", "/draft"]):
                with self.subTest(args=bad), self.assertRaises(RuntimeError):
                    main(args + bad)

    def test_wide_mirror_launch(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        Path("trial.txt").write_bytes(b"resident32-cache-mirror-v1\n")
        Path("0").mkdir()
        Path("0/requests.txt").write_bytes(b"chat128-v1 1 1\n1 1 -1 1 0.95 7 20 1\n")
        binary, model, draft = map(Path, ("engine-glimmer-long", "model", "draft"))
        self.enterContext(patch("src.glimmer_supervisor.signal.signal"))
        self.enterContext(patch("src.glimmer_supervisor.receive", return_value=(b"R", None)))
        pins = self.enterContext(patch("src.glimmer_supervisor.pins"))
        for invalid in ("0000:03:00.0", "0000:03:00.0,0000:03:00.0"):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                run(None, binary, model, draft, gpus=invalid)
        pins.assert_not_called()
        for gpus, identities in ((None, None), ("0000:03:00.0,0000:01:00.0", CARDS[::-1])):
            with patch("src.glimmer_supervisor.Guard") as guard, \
                 patch("src.glimmer_supervisor.worker", side_effect=RuntimeError("launch")) as launch, \
                 self.assertRaisesRegex(RuntimeError, "launch"):
                run(None, binary, model, draft, gpus=gpus)
            self.assertFalse(guard.call_args.kwargs["triple"])
            self.assertEqual(guard.call_args.kwargs["identities"], identities)
            guard.return_value.start.assert_called_once_with(True, mirror=True, long_context=True)
            self.assertEqual(launch.call_args.args[1], [binary, "--guarded-serve128-mirror-v1", model, draft])

    def test_ready_checks_identified_worker(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        guard = Mock()
        session = Session(guard, Mock(), Mock(), Mock(), Mock())
        session.wait = Mock()
        session.read = Mock(return_value=b'{"event":"preflight_passed"}')
        guard.ready.side_effect = lambda draft: self.assertEqual(guard.worker_pid, 53)
        with patch("src.glimmer_supervisor.identify", return_value=53):
            session.load([], False)
        guard.ready.assert_called_once_with(False)

    def run_two_blocks(self, replay=False):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        path = Path("0")
        path.mkdir()
        wire = b"1 2\n17 1 -1 1 0.95 0 20" + b" 1" * 17 + b"\n"
        (path / "requests.txt").write_bytes(wire)
        exchange = Exchange(wire, b"resident\n", False, 0)
        session = Session(Mock(), Mock(), Mock(), Mock(), Mock())
        session.check = Mock()
        session.proc.stdin.write.side_effect = lambda _: (path / "ready").touch() or 1
        session.read = Mock(side_effect=[b"", b"", b"", b"", b"",
                                         b"token 0 0 1\nprefill 0 17 1\nfinish 0 1 limit\nGlimmer idle 0\n"])

        def complete(until, deadline=None):
            if deadline is not None:
                k = exchange.index
                self.assertTrue((path / f"permit{k}").exists())
                (path / f"done{k}").touch()
            self.assertTrue(until())

        def admit(wall):
            if wall:
                self.assertFalse((path / "permit0").exists())
                self.assertFalse((path / "done0").exists())
                if replay:
                    (path / "done0").touch()

        session.wait = complete
        session.guard.admit.side_effect = admit
        reply = Mock()
        reply.write.side_effect = len
        session.generate(exchange, reply)
        self.assertEqual(session.guard.admit.call_count, 2)
        self.assertTrue(exchange.finished)

    def test_consumed_markers(self):
        self.run_two_blocks()

    def test_replayed_completion(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected request markers"):
            self.run_two_blocks(replay=True)
        self.assertFalse(Path("0/permit1").exists())

    def test_partial_retirement(self):
        unlink = Path.unlink

        def fail_done(path):
            if path.name == "done0":
                raise OSError("retirement failed")
            unlink(path)

        with patch.object(Path, "unlink", fail_done), self.assertRaisesRegex(OSError, "retirement failed"):
            self.run_two_blocks()
        self.assertFalse(Path("0/permit0").exists())
        self.assertTrue(Path("0/done0").exists())
        self.assertFalse(Path("0/permit1").exists())

    def test_late_completion(self):
        session = Session(Mock(), Mock(), Mock(), Mock(), Mock())
        session.check = Mock()
        with patch("src.glimmer_supervisor.time.monotonic", side_effect=[1, 17]):
            with self.assertRaisesRegex(RuntimeError, "deadline"):
                session.wait(lambda: True)

    def test_stuck_wrapper(self):
        proc = Mock()
        proc.poll.return_value = None
        timeout = subprocess.TimeoutExpired("guard", 20)
        proc.wait.side_effect = [timeout, -signal.SIGKILL]
        guard = Mock(command=[], env={})
        with patch("src.glimmer_supervisor.subprocess.Popen", return_value=proc), \
             patch("src.glimmer_supervisor.child_pid", return_value=None):
            with worker(guard, [Path("/native")], Mock()):
                pass
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)

    def test_unresponsive_or_dead_process(self):
        proc = Mock(pid=10)
        proc.poll.return_value = None
        session = Session(Mock(), proc, Mock(), Mock(), Mock())
        session.pid = 11
        with patch("src.glimmer_supervisor.child_pid", return_value=11), \
             patch("src.glimmer_supervisor.marker", return_value=True):
            for states in ("SR", "SZ", "TS"):
                with self.subTest(states=states), patch.object(
                        Path, "read_bytes", side_effect=[f"1 (a) b) {s} 0".encode() for s in states]):
                    if states == "SR":
                        session.health()
                    else:
                        with self.assertRaises(RuntimeError):
                            session.health()

    def test_immediate_completion_checks_resources(self):
        guard = Mock()
        guard.monitor.side_effect = RuntimeError("resident limit")
        session = Session(guard, Mock(), Mock(), Mock(), Mock())
        session.check = Mock()
        with self.assertRaisesRegex(RuntimeError, "resident limit"):
            session.wait(lambda: True)

    def test_slow_idle_line_does_not_extend_permit(self):
        session = Session(Mock(), Mock(), Mock(), Mock(), Mock())
        session.check = Mock()
        current = 0

        parts = iter([(0, b"")] * 3 + [(0, b"finish 0 1 stop\n"), (10, b"G"), (20, b"limmer idle 0\n")])

        def read():
            nonlocal current
            current, data = next(parts)
            return data

        session.read = read
        exchange = Mock(seq=0, index=0, gates=1, prefix=b"", idle=b"Glimmer idle 0\n")
        with patch("src.glimmer_supervisor.markers"), patch("src.glimmer_supervisor.marker", return_value=True), \
             patch("src.glimmer_supervisor.os.fstat", return_value=Mock(st_size=1000)), \
             patch("src.glimmer_supervisor.time.monotonic", side_effect=lambda: current), \
             patch.object(Path, "touch"), self.assertRaisesRegex(RuntimeError, "deadline"):
            session.proc.stdin.write.return_value = 1
            session.generate(exchange, Mock(write=len))


class ProductionOptions(unittest.TestCase):
    def test_checkpoint_options(self):
        from src.serve import main as serve

        exe = "/usr/bin/true"
        args = ["glimmer", exe, "--binary", exe, "--supervisor", exe, "--draft", exe, "--gpus", "0000:03:00.0"]
        base = ["glimmer-production", exe, exe, exe, "--gpus", args[-1], "--max-output-tokens", "16384"]
        self.enterContext(patch("src.serve.target", return_value=("52 rows", {})))
        self.enterContext(patch("src.serve.draft_layout", return_value="5"))
        self.enterContext(patch("src.serve.GlimmerTokenizer"))
        self.enterContext(patch("src.serve.uvicorn.run"))
        app = self.enterContext(patch("src.serve.create_app"))
        for flags in (["--resident", "--checkpoint-step", "4096"], ["--serve-production", "--checkpoint-step", "128"]):
            with self.subTest(flags=flags), patch.dict(os.environ, ENGINE_API_KEY="key"), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    serve(args + flags)
                self.assertEqual(error.exception.code, 2)
        sock = self.enterContext(patch("src.glimmer_supervisor.socket.socket"))
        channel = sock.return_value.__enter__.return_value
        channel.family, channel.type = socket.AF_UNIX, socket.SOCK_STREAM
        for step in (0, 4096, 8192):
            with self.subTest(step=step), patch.dict(os.environ, ENGINE_API_KEY="key"):
                serve(args + ["--serve-production", "--checkpoint-step", str(step)])
                command = list(map(str, app.call_args.args[0].command[1:]))
                suffix = ["--checkpoint-step", str(step)] if step else []
                self.assertEqual(command, base + suffix)
                with patch("src.glimmer_supervisor.production") as launch:
                    main(command)
                    launch.assert_called_once_with(channel, *([Path(exe)] * 3), args[-1], 16384, step, False, 1)
                with patch("src.glimmer_supervisor.production") as launch:
                    main(command + ["--cache-generated"])
                    launch.assert_called_once_with(channel, *([Path(exe)] * 3), args[-1], 16384, step, True, 1)
                with patch("src.glimmer_supervisor.production") as launch:
                    main(command + ["--cache-slots", "3", "--cache-generated"])
                    launch.assert_called_once_with(channel, *([Path(exe)] * 3), args[-1], 16384, step, True, 3)
        for suffix in (["--checkpoint-step"], ["--other", "4096"], ["--checkpoint-step", "128"],
                       ["--cache-slots", "0"], ["--cache-slots", "5"]):
            with self.subTest(suffix=suffix), self.assertRaises(RuntimeError):
                main(base + suffix)

    def test_checkpoint_worker(self):
        from src.glimmer_supervisor import production

        self.enterContext(patch("src.glimmer_supervisor.operation", return_value=(b"R", None)))
        self.enterContext(patch("src.glimmer_supervisor.recv_frame"))
        self.enterContext(patch("src.glimmer_supervisor.decode"))
        self.enterContext(patch("src.glimmer_supervisor.pins"))
        self.enterContext(patch("src.glimmer_supervisor.interruption"))
        self.enterContext(patch("src.glimmer_supervisor.worker"))
        guard = self.enterContext(patch("src.glimmer_supervisor.Guard")).return_value
        session = self.enterContext(patch("src.glimmer_supervisor.ProductionSession")).return_value
        session.load.side_effect = RuntimeError("launch")
        for step in (0, 8192):
            guard.env = {}
            with self.assertRaisesRegex(RuntimeError, "launch"):
                production(None, None, None, None, "0000:03:00.0", 16384, step, bool(step))
            self.assertEqual(guard.env.get("ENGINE_GLIMMER_CACHE_GENERATED"), "1" if step else None)
            self.assertEqual(session.cache_generated, bool(step))
            self.assertEqual(guard.env.get("ENGINE_GLIMMER_CHECKPOINT_STEP"), str(step) if step else None)
            self.assertEqual(session.checkpoint_step, step)

    def test_long_only(self):
        from src.serve import SupervisedModel
        exe = Path("/usr/bin/true")
        gpus = "0000:03:00.0"
        for opts in ({"mirror": True}, {"gpus": None}, {"prefill_chunk": 32}, {"max_output_tokens": 262144},
                     {"checkpoint_step": 128}, {"checkpoint_step": 4096.0}):
            with self.assertRaises(ValueError):
                SupervisedModel("glimmer", exe, exe, exe, exe, production=True, **({"gpus": gpus} | opts))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            SupervisedModel("glimmer", exe, exe, exe, exe, checkpoint_step=4096)

        with patch("src.serve.target", return_value=("52 rows", {})), patch("src.serve.draft_layout", return_value="5"), \
                patch("src.serve.GlimmerTokenizer") as tokenizer:
            tokenizer.return_value.chat.return_value = [10] * 160
            model = SupervisedModel("glimmer", exe, exe, exe, exe, production=True, gpus=gpus)
            self.addCleanup(model.close)
            self.assertEqual(model.command, [exe, "glimmer-production", exe, exe, exe, "--gpus", gpus,
                                             "--max-output-tokens", "16384"])
            self.assertFalse(model.status()["ready"])
            self.assertEqual(set(model.files), {"layout.txt", "draft.txt"})
            body = {"messages": [{"role": "user", "content": "test"}], "max_tokens": 2048}
            self.assertEqual(model.prepare(body).limit, 2048)
            with self.assertRaises(ValueError):
                model.prepare(body | {"max_tokens": 16385})
            tokenizer.return_value.chat.return_value = [1] * (262144 - 2048 + 1)
            with self.assertRaises(ValueError):
                model.prepare(body)


class ProductionLoss(unittest.TestCase):
    def test_queued_cancel_does_not_admit_work(self):
        from src.glimmer_supervisor import ProductionSession
        from src.models.glimmer.frames import LENGTH, Prompt, recv_frame, send_frame
        g = Mock(current_free=12345)
        g.sweeps.check.return_value = (43000, 44000)
        session = ProductionSession(g, Mock(), Mock(), None, Mock())
        session.check = Mock()
        session.pid = 42
        session.read = Mock(return_value=b"")
        previous = Prompt((1,) * 8193, 4096, 7)
        prompt = Prompt((1,) * 4096 + (2,), 1, 7)
        stored = ((9,) * 4096,)
        session.cache_slots = 2
        session.inactive = stored
        for step, cached, old in ((0, 0, None), (4096, 4096, previous), (8192, 0, previous)):
            native, peer = socket.socketpair()
            channel, client = socket.socketpair()
            with self.subTest(step=step), native, peer, channel, client:
                session.native = native
                session.checkpoint_step = step
                deadline = time.monotonic() + 2
                send_frame(client, b"C", deadline)
                send_frame(peer, b"K" + LENGTH.pack(cached), deadline)
                send_frame(peer, b"C", deadline)
                self.assertIsNone(session.exchange(channel, b"R", prompt, old))
                self.assertEqual(session.inactive, stored)
                self.assertEqual(recv_frame(peer, deadline), b"R")
                self.assertEqual(recv_frame(peer, deadline), b"C")
                g.safety.assert_called_once()
                g.safety.reset_mock()
        g.admit.assert_not_called()


    def test_eof_during_idle_monitor_differs_from_early_frame(self):
        from src.glimmer_supervisor import ProductionSession
        g = Mock()
        session = ProductionSession(g, Mock(), Mock(), None, Mock())
        session.health = Mock()
        native, peer = socket.socketpair()
        with native, peer:
            session.native = native
            peer.sendall(b"G")
            with self.assertRaisesRegex(RuntimeError, "unexpected native traffic"):
                session.poll_idle()
            self.assertEqual(native.recv(1), b"G")
            g.monitor.side_effect = peer.close
            with self.assertRaises(EOFError):
                session.poll_idle()


class GeneratedHistory(unittest.TestCase):
    def setUp(self):
        from src.glimmer_supervisor import ProductionSession
        from src.models.glimmer.frames import Prompt

        self.prompt = Prompt((5,) * 160, 512, 7)
        self.generated = list(range(512))
        control, self.caller = socket.socketpair()
        native, self.worker = socket.socketpair()
        for pipe in (control, self.caller, native, self.worker):
            self.enterContext(pipe)
        self.session = ProductionSession(Mock(), Mock(), Mock(), control, Mock())
        self.session.native = native
        self.session.health = Mock()
        self.session.read = Mock(return_value=b"")

    def test_spill_requires_headroom_before_release(self):
        from src.models.glimmer.frames import LENGTH, Prompt, recv_frame, send_frame

        self.session.check = Mock()
        self.session.cache_slots = 2
        self.session.guard.ram = 16384 + 134
        channel, client = socket.socketpair()
        with channel, client:
            deadline = time.monotonic() + 1
            send_frame(self.worker, b"K" + LENGTH.pack(0), deadline)
            with self.assertRaisesRegex(RuntimeError, "spill headroom"):
                self.session.exchange(channel, b"R", Prompt((8,), 1, 7), self.prompt)
            self.assertEqual(recv_frame(self.worker, deadline), b"R")
            self.assertFalse(select.select([self.worker], [], [], 0)[0])
            self.assertEqual(self.session.inactive, ())

    def test_preemption_during_admission(self):
        self.session.guard.admit.side_effect = lambda wall: self.caller.sendall(b"Q")
        self.assertIs(self.session.warm(self.prompt, self.generated), self.prompt)
        self.assertFalse(select.select([self.worker], [], [], 0)[0])

    def test_preemption_after_tile(self):
        from src.models.glimmer.frames import LENGTH, recv_frame, send_frame

        def complete():
            deadline = time.monotonic() + 1
            cmd = recv_frame(self.worker, deadline)
            self.assertEqual(cmd, b"A" + LENGTH.pack(256))
            self.caller.sendall(b"R")
            send_frame(self.worker, cmd, deadline)

        with patch("src.glimmer_supervisor.send_frame", wraps=send_frame) as send:
            def dispatch(*args):
                send_frame(*args)
                complete()
            send.side_effect = dispatch
            result = self.session.warm(self.prompt, self.generated)
        self.assertEqual(result.ids, self.prompt.ids + tuple(range(97)))
        self.assertEqual(result.limit, self.prompt.limit)
        self.session.guard.admit.assert_called_once_with(())
        self.session.guard.safety.assert_called_once()

    def test_cancel_between_last_admission_and_reply(self):
        from src.models.glimmer.frames import BLOCK, LENGTH, send_frame

        self.session.check = Mock()
        self.session.guard.current_free = 12000
        self.session.guard.sweeps.check.return_value = (55000, 45000)
        self.session.pid = 42
        self.session.cache_generated = True
        prompt = self.prompt.__class__((1,) * 128, 1, 7)
        channel, client = socket.socketpair()
        with channel, client:
            def dispatch(pipe, body, *args):
                send_frame(pipe, body, *args)
                deadline = time.monotonic() + 1
                if body == b"R":
                    send_frame(self.worker, b"K" + LENGTH.pack(0), deadline)
                if body == b"G":
                    send_frame(client, b"C", deadline)
                    send_frame(self.worker, BLOCK.pack(b"P", 128, 1) + LENGTH.pack(7), deadline)
                    send_frame(self.worker, b"F", deadline)

            generated = []
            with patch("src.glimmer_supervisor.send_frame", side_effect=dispatch):
                self.assertEqual(self.session.exchange(channel, b"R", prompt, None, generated), prompt)
            self.assertEqual(generated, [])

    def test_wrong_end(self):
        from src.models.glimmer.frames import LENGTH, send_frame

        def dispatch(*args):
            send_frame(*args)
            send_frame(self.worker, b"A" + LENGTH.pack(384), time.monotonic() + 1)

        with patch("src.glimmer_supervisor.send_frame", side_effect=dispatch):
            with self.assertRaisesRegex(RuntimeError, "suffix cache report"):
                self.session.warm(self.prompt, self.generated)
