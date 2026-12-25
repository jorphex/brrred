"""Serialized production requests over per-request supervisor sockets."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import select
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
from time import sleep

from src.models.glimmer import frames


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def marker(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    require(stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1, "invalid marker")
    return True


_BACKOFF = (.25, .5, 1)


def _metrics(body, cached):
    data = json.loads(body.decode("utf-8"))
    require(isinstance(data, dict) and data.keys() == {
        "gpu_temp_c", "free_vram_mib", "pp", "tg", "cached_tokens", "worker_pid",
    } and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in data.values())
        and data["cached_tokens"] == cached and type(data["worker_pid"]) is int and data["worker_pid"] > 0,
        "invalid supervisor metrics")
    return data


def _end(channel, cancelled=False):
    channel.settimeout(5)
    try:
        require(not channel.recv(1), "trailing supervisor output")
    except ConnectionResetError:
        # Closing a socket with an unread late C can reset it after a complete F.
        if not cancelled:
            raise


class Production:
    """The producer and shutdown serialize ownership through the final reply."""

    def __init__(self, command, files, *, cache_generated=False, family="glimmer"):
        require(family in ("glimmer", "swift", "nemochonk"), "invalid production family")
        require(family != "swift" or not cache_generated, "Swift suffix caching is unavailable")
        if family == "nemochonk":
            require(not files, "invalid production files")
        else:
            target = "weights.txt" if family == "swift" else "layout.txt"
            require(files.keys() == {target, "draft.txt"}, "invalid production files")
        self.family = family
        self.cache_generated = cache_generated
        self.command, self.files = command, files
        self.lock = threading.Lock()
        self.closed = False
        self.restarts = 0
        self.child = self.ready = None
        self.metrics = {}

    def _alive(self):
        child = self.child
        if child is None or child.poll() is not None:
            return False
        poll = select.poll()
        fd = self.control.fileno()
        if fd < 0:
            return False
        poll.register(fd, select.POLLIN)
        return not poll.poll(0)

    def status(self):
        return {**self.metrics, "ready": self.ready is not None and self._alive()}

    def _start(self):
        self.metrics = {}
        self.root = root = Path(tempfile.mkdtemp())
        try:
            for name, content in self.files.items():
                (root / name).write_text(content)
            self.control, peer = socket.socketpair()
            try:
                with peer:
                    self.child = subprocess.Popen(self.command, cwd=root, stdin=peer, stdout=subprocess.DEVNULL)
            except BaseException:
                self.control.close()
                raise
        except BaseException:
            self.closed = True
            shutil.rmtree(self.root)
            raise

    @contextmanager
    def _channel(self, command):
        channel, peer = socket.socketpair()
        with channel:
            with peer:
                require(socket.send_fds(self.control, [command], [peer.fileno()]) == 1,
                        "supervisor delivery failed")
            yield channel

    def _stop(self, clean):
        self.closed = True
        self.ready = None
        code = None
        try:
            try:
                if clean:
                    with self._channel(b"Q") as channel:
                        require(frames.recv_frame(channel, time.monotonic() + 90, maximum=1) == b"Q",
                                "invalid supervisor shutdown")
                        _end(channel)
            finally:
                self.control.close()
                code = self.child.wait(timeout=45)
            if clean:
                require(code == 0, "supervisor failed")
            elif code == os.EX_TEMPFAIL and self.restarts < len(_BACKOFF) and marker(
                    self.root / "recoverable"):
                self.restarts += 1
                self.closed = False
            return code
        finally:
            # A stuck supervisor still owns its files and may have a live child.
            if code is not None:
                self.child = None
                shutil.rmtree(self.root)

    def close(self):
        with self.lock:
            try:
                if self.child is not None:
                    code = self._stop(not self.closed and self._alive())
                    require(code == 0, "supervisor failed during shutdown")
            finally:
                self.closed = True

    def tokens(self, request, cancel=None):
        with self.lock:
            require(not self.closed, "supervisor failed or closed, restart required")
            if self.child is not None and not self._alive():
                self._stop(False)
            require(not self.closed, "supervisor failed or closed, restart required")
            if cancel is not None and cancel.is_set():
                raise CancelledError
            wire = frames.encode(request, self.family)
            if self.child is None:
                if self.restarts:
                    delay = _BACKOFF[self.restarts - 1]
                    if cancel is None:
                        sleep(delay)
                    elif cancel.wait(delay):
                        raise CancelledError
                self._start()
            try:
                with self._channel(b"R") as channel:
                    n_lp = request.row.get("n_logprobs", 0) if self.family in ("nemochonk", "glimmer") else 0
                    cancelled = yield from self._reply(channel, wire, cancel, n_lp)
            except GeneratorExit:
                # yield from propagated close() after _reply cancelled and drained.
                raise
            except BaseException:
                # Delivery may have succeeded. Only a later request may restart.
                self._stop(False)
                raise
            self.restarts = 0
            if cancelled:
                raise CancelledError

    def _reply(self, channel, wire, cancel, n_lp=0):
        sent = abandoned = False

        def poll():
            nonlocal sent
            if not sent and (abandoned or cancel is not None and cancel.is_set()):
                sent = True
                try:
                    frames.send_frame(channel, b"C", time.monotonic() + 1)
                except (BrokenPipeError, ConnectionResetError):
                    # The supervisor may already have queued the terminal reply.
                    pass

        # First admission includes pinning, sustained idle, and model loading.
        deadline = time.monotonic() + 300
        frames.send_frame(channel, wire, deadline)
        body = frames.recv_frame(channel, deadline, poll, maximum=5)
        require(len(body) == 5 and body[:1] == b"K", "missing supervisor cache record")
        cached, = frames.LENGTH.unpack_from(body, 1)
        if self.family == "swift" and cached:
            require(cached >= frames.SWIFT_FIRST and (cached - frames.SWIFT_FIRST) % frames.SWIFT_TILE == 0
                    and cached < frames.SWIFT_HEADER.unpack_from(wire)[1], "invalid Swift cache hit")
        self.ready = self.child
        while True:
            body = frames.recv_frame(channel, time.monotonic() + 60, poll, maximum=2048)
            if body[:1] == b"M":
                metrics = _metrics(body[1:], cached)
                break
            stride = 4 + 8 * n_lp
            size = len(body) - frames.BLOCK.size
            require(body[:1] in (b"P", b"D") and 0 <= size <= 8 * stride and size % stride == 0,
                    "invalid supervisor block")
            count = size // stride
            ids_end = frames.BLOCK.size + 4 * count
            ids = [t for t, in frames.LENGTH.iter_unpack(body[frames.BLOCK.size:ids_end])]
            lps = list(frames.LP_ENTRY.iter_unpack(body[ids_end:])) if n_lp else None
            for idx, token in enumerate(ids):
                poll()
                if not sent:
                    try:
                        yield (token, tuple(lps[idx * n_lp:(idx + 1) * n_lp])) if lps is not None else token
                    except GeneratorExit:
                        abandoned = True

        end = frames.recv_frame(channel, time.monotonic() + 5, maximum=1)
        require(end == b"F" or sent and end == b"C", "invalid supervisor terminal")
        if self.cache_generated and self.family == "glimmer" and end == b"F":
            poll()
            if not sent:
                frames.send_frame(channel, b"W", time.monotonic() + 1)
        _end(channel, sent)
        self.metrics = metrics
        if self.cache_generated and self.family == "glimmer":
            # W/C commits the outcome even if the HTTP client subsequently leaves.
            return sent and not abandoned
        return not abandoned and (sent or cancel is not None and cancel.is_set())
