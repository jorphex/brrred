"""Production lifecycle using real subprocesses and descriptor passing, without a GPU."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.chat_model import ChatRequest
from src.models.glimmer.client import Production


REQUEST = ChatRequest([101, 102], 3, {"depth": 7}, False)
FILES = {"layout.txt": "layout", "draft.txt": "draft"}

SUPERVISOR = r"""
import json, os, pathlib, socket, struct, sys, time

root = pathlib.Path(__file__).parent
cwd = pathlib.Path.cwd()
assert sys.argv[1:] == ["glimmer-production"]
assert cwd.stat().st_mode & 0o777 == 0o700
assert {f.name: f.read_text() for f in cwd.iterdir()} == {"layout.txt": "layout", "draft.txt": "draft"}
with (root/"starts").open("a") as log:
    print(cwd, file=log)
control = socket.socket(fileno=0)
control.settimeout(5)

def read(n):
    data = b""
    while len(data) < n:
        chunk = s.recv(n - len(data))
        assert chunk
        data += chunk
    return data

def receive():
    return read(struct.unpack("<I", read(4))[0])

def send(body):
    s.sendall(struct.pack("<I", len(body)) + body)

for seq in range(8):
    cmd, fds, _, _ = socket.recv_fds(control, 1, 1)
    if not cmd:
        sys.exit(1)
    fd, = fds
    mode = (root/"mode").read_text()
    with socket.socket(fileno=fd) as s:
        s.settimeout(5)
        if cmd == b"Q":
            (root/"quit").touch()
            send(b"Q")
            sys.exit(int(mode == "bad-exit"))
        assert cmd == b"R"
        assert receive() == struct.pack("<cIIqffIIII", b"R", 2, 3, -1, 1, .95, 7, 20, 101, 102)
        with (root/"requests").open("a") as log:
            print(seq, file=log)
        if mode == "cancel-cold":
            (root/"waiting").touch()
            assert receive() == b"C"
        send(struct.pack("<cI", b"K", seq))
        if mode != "cancel-cold":
            send(struct.pack("<cIQ", b"P", 1, 15))
            send(struct.pack("<cIQI", b"P", 1, 17, 41))
        if mode in ("crash", "unsafe", "missing", "nonempty", "symlink", "linked"):
            marker = cwd/"recoverable"
            if mode == "symlink":
                (cwd/"other").touch()
                marker.symlink_to("other")
            elif mode == "linked":
                marker.touch()
                os.link(marker, "other")
            elif mode != "missing":
                marker.write_text("bad" if mode == "nonempty" else "")
            sys.exit(1 if mode == "unsafe" else 75)
        if mode in ("cancel", "late-reset"):
            assert receive() == b"C" if mode == "cancel" else s.recv(5, socket.MSG_PEEK) == b"\1\0\0\0C"
        if mode != "cancel-cold":
            send(struct.pack("<cIQII", b"D", 2, 19, 42, 43))
        metrics = dict(gpu_temp_c=72, free_vram_mib=10100, pp=1200.5, tg=75.3, cached_tokens=seq,
                       worker_pid=os.getpid())
        send(b"M" + json.dumps(metrics).encode())
        send(b"C" if mode.startswith("cancel") else b"F")
        if mode == "warm":
            assert receive() == b"W"
        if mode == "trailing":
            send(b"F")
    if mode == "late":
        (root/"finished").touch()
    if mode == "unsafe-idle":
        control.shutdown(socket.SHUT_WR)
        sys.exit(1)
    if mode == "idle":
        control.shutdown(socket.SHUT_WR)
        (root/"teardown").touch()
        time.sleep(.3)
        (cwd/"recoverable").touch()
        sys.exit(75)
"""


class ProductionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = self.root / "fake.py"
        script.write_text(SUPERVISOR)
        self.command = [sys.executable, "-B", script, "glimmer-production"]
        self.session = Production(self.command, FILES)
        self.addCleanup(self.session.close)
        self.mode("ok")

    def mode(self, name):
        (self.root / "mode").write_text(name)

    def wait(self, condition):
        deadline = time.monotonic() + 3
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.005)

    def runs(self):
        return (self.root / "requests").read_text().splitlines()

    def cleaned(self):
        for name in (self.root / "starts").read_text().splitlines():
            self.assertFalse(Path(name).exists())

    def test_lifecycle(self):
        self.assertFalse(self.session.status()["ready"])
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            list(self.session.tokens(REQUEST, cancel))
        self.assertFalse((self.root / "starts").exists())
        for i in range(2):
            self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
            self.assertEqual(self.session.status(), dict(ready=True, gpu_temp_c=72, free_vram_mib=10100,
                                                        pp=1200.5, tg=75.3, cached_tokens=i,
                                                        worker_pid=self.session.child.pid))
        self.assertEqual(self.runs(), ["0", "1"])
        self.session.close()
        self.assertFalse(self.session.status()["ready"])
        self.assertTrue((self.root / "quit").exists())
        self.cleaned()
        with self.assertRaises(RuntimeError):
            list(self.session.tokens(REQUEST))

    def test_cancel_before_first_reply(self):
        self.mode("cancel-cold")
        cancel = threading.Event()
        with ThreadPoolExecutor() as pool:
            pending = pool.submit(list, self.session.tokens(REQUEST, cancel))
            self.wait(lambda: (self.root / "waiting").exists())
            cancel.set()
            with self.assertRaises(CancelledError):
                pending.result(timeout=3)
        self.mode("ok")
        self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
        self.assertEqual(self.runs(), ["0", "1"])

    def test_cancel_races_finish(self):
        for mode in ("cancel", "late", "late-reset"):
            with self.subTest(mode=mode):
                self.mode(mode)
                cancel = threading.Event()
                tokens = self.session.tokens(REQUEST, cancel)
                self.addCleanup(tokens.close)
                self.assertEqual(next(tokens), 41)
                if mode == "late":
                    self.wait(lambda: (self.root / "finished").exists())
                cancel.set()
                with self.assertRaises(CancelledError):
                    next(tokens)
                self.mode("ok")
                self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
        self.assertEqual(self.runs(), list("012345"))

    def test_shutdown_waits_for_drain(self):
        self.mode("cancel")
        tokens = self.session.tokens(REQUEST)
        self.addCleanup(tokens.close)
        self.assertEqual(next(tokens), 41)
        with ThreadPoolExecutor() as pool:
            closing = pool.submit(self.session.close)
            self.assertRaises(TimeoutError, closing.result, timeout=.05)
            tokens.close()
            closing.result(timeout=3)
        self.assertTrue((self.root / "quit").exists())
        self.cleaned()

    def test_no_replay_and_safe_recovery(self):
        self.mode("crash")
        tokens = self.session.tokens(REQUEST)
        self.addCleanup(tokens.close)
        self.assertEqual(next(tokens), 41)
        with self.assertRaises(EOFError):
            next(tokens)
        self.assertFalse(self.session.status()["ready"])
        self.assertEqual(self.runs(), ["0"])
        self.cleaned()
        self.mode("ok")
        with patch("src.models.glimmer.client.sleep") as sleep:
            self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
            sleep.assert_called_once_with(.25)
        self.assertEqual(self.runs(), ["0", "0"])

    def test_stalled_shutdown_retains_ownership(self):
        self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
        child = self.session.child
        with patch.object(child, "wait", side_effect=subprocess.TimeoutExpired("supervisor", 45)) as wait:
            with self.assertRaises(subprocess.TimeoutExpired):
                self.session.close()
            self.assertGreater(wait.call_args.kwargs["timeout"], 0)
        self.assertFalse(self.session.status()["ready"])
        self.assertTrue(Path((self.root / "starts").read_text().strip()).is_dir())
        child.wait(timeout=3)
        self.session.close()
        self.cleaned()

    def test_idle_failure_propagates_on_close(self):
        self.mode("unsafe-idle")
        self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
        self.wait(lambda: not self.session.status()["ready"])
        with self.assertRaisesRegex(RuntimeError, "supervisor failed"):
            self.session.close()
        self.cleaned()

    def test_idle_crash(self):
        self.mode("idle")
        self.assertEqual(list(self.session.tokens(REQUEST)), [41, 42, 43])
        self.wait(lambda: (self.root / "teardown").exists())
        self.assertFalse(self.session.status()["ready"])
        self.mode("ok")
        tokens = self.session.tokens(REQUEST)
        self.addCleanup(tokens.close)
        self.assertEqual(next(tokens), 41)
        self.assertTrue(self.session.status()["ready"])
        self.assertNotIn("worker_pid", self.session.status())
        self.assertEqual(list(tokens), [42, 43])
        self.assertEqual(self.runs(), ["0", "0"])

    def test_crash_loop_bounded(self):
        self.mode("crash")
        with patch("src.models.glimmer.client.sleep") as sleep:
            for _ in range(4):
                with self.assertRaises(EOFError):
                    list(self.session.tokens(REQUEST))
            self.assertEqual([c.args for c in sleep.call_args_list], [(.25,), (.5,), (1,)])
        with self.assertRaises(RuntimeError):
            list(self.session.tokens(REQUEST))
        self.assertEqual(self.runs(), ["0"] * 4)
        self.cleaned()

    def test_fail_closed(self):
        for mode in ("unsafe", "missing", "nonempty", "symlink", "linked", "trailing", "bad-exit"):
            with self.subTest(mode=mode):
                self.mode(mode)
                session = Production(self.command, FILES)
                self.addCleanup(session.close)
                with self.assertRaises((RuntimeError, EOFError)):
                    list(session.tokens(REQUEST))
                    session.close()
                with self.assertRaises(RuntimeError):
                    list(session.tokens(REQUEST))
                self.cleaned()

    def test_acknowledged_reply_is_final(self):
        from src.models.glimmer.client import _end

        self.mode("warm")
        session = Production(self.command, FILES, cache_generated=True)
        self.addCleanup(session.close)
        event = threading.Event()

        def finish(channel, sent=False):
            event.set()
            _end(channel, sent)

        with patch("src.models.glimmer.client._end", side_effect=finish):
            self.assertEqual(list(session.tokens(REQUEST, event)), [41, 42, 43])
        self.assertTrue(event.is_set())

    def test_startup_failure(self):
        with patch("src.models.glimmer.client.subprocess.Popen", side_effect=OSError) as launch:
            with self.assertRaises(OSError):
                list(self.session.tokens(REQUEST))
        self.assertFalse(launch.call_args.kwargs["cwd"].exists())
        with self.assertRaises(RuntimeError):
            list(self.session.tokens(REQUEST))
