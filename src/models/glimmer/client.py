"""Serialized production requests over per-request supervisor sockets."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import queue
import select
import shutil
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time
from time import sleep

from src.models.glimmer import frames

_MUX_BLOCK = struct.Struct("<cIIQ")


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

    def __init__(self, command, files, *, cache_generated=False, family="glimmer", max_concurrent=1):
        require(family in ("glimmer", "swift", "nemochonk"), "invalid production family")
        require(family != "swift" or not cache_generated, "Swift suffix caching is unavailable")
        require(type(max_concurrent) is int and 1 <= max_concurrent <= 4, "invalid max concurrent slots")
        require(max_concurrent == 1 or family == "glimmer", "max concurrent > 1 requires Glimmer")
        if family == "nemochonk":
            require(not files, "invalid production files")
        else:
            target = "weights.txt" if family == "swift" else "layout.txt"
            require(files.keys() == {target, "draft.txt"}, "invalid production files")
        self.family = family
        self.cache_generated = cache_generated
        self.max_concurrent = max_concurrent
        self.command, self.files = command, files
        self.lock = threading.Lock()
        self.closed = False
        self.restarts = 0
        self.child = self.ready = None
        self.metrics = {}
        self._last_stats = threading.local()
        self._mux_channel = None
        self._mux_write_lock = threading.Lock()
        self._mux_reader = None
        self._mux_error = None
        self._mux_shutdown_ev = threading.Event()
        self._next_req_id = 1
        self._pending = {}
        self._pending_lock = threading.Lock()
        self._sys_metrics = {}

    def request_status(self):
        stats = getattr(self._last_stats, "value", None)
        if stats is not None:
            return {**stats, "ready": self.ready is not None and self._alive()}
        return self.status()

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
                if self._mux_channel is not None:
                    if clean and self._mux_error is None:
                        try:
                            with self._mux_write_lock:
                                frames.send_frame(self._mux_channel, b"Q", time.monotonic() + 5)
                            require(self._mux_shutdown_ev.wait(timeout=90), "supervisor shutdown timeout")
                        finally:
                            self._mux_channel.close()
                            self._mux_channel = None
                    else:
                        try:
                            self._mux_channel.close()
                        except OSError:
                            pass
                        self._mux_channel = None
                elif clean:
                    with self._channel(b"Q") as channel:
                        require(frames.recv_frame(channel, time.monotonic() + 90, maximum=1) == b"Q",
                                "invalid supervisor shutdown")
                        _end(channel)
            finally:
                self.control.close()
                code = self.child.wait(timeout=45)
                if self._mux_reader is not None:
                    self._mux_reader.join(timeout=5)
                    self._mux_reader = None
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

    def _mux_reader_loop(self, channel):
        try:
            while True:
                if not select.select([channel], [], [], 1.0)[0]:
                    continue
                body = frames.recv_frame(channel, time.monotonic() + 30, maximum=4096)
                tag = body[:1]
                if tag == b"Q":
                    self._mux_shutdown_ev.set()
                    return
                if tag == b"S":
                    data = json.loads(body[1:].decode("utf-8"))
                    self._sys_metrics = data
                    self.metrics = {**self.metrics, **data}
                    continue
                require(len(body) >= 5 and tag in (b"K", b"P", b"D", b"F"), "invalid multiplexed frame")
                rid, = frames.LENGTH.unpack_from(body, 1)
                with self._pending_lock:
                    q = self._pending.get(rid)
                if q is not None:
                    q.put(body)
        except Exception as exc:
            self._mux_error = exc
            with self._pending_lock:
                for q in self._pending.values():
                    q.put(exc)
            self._mux_shutdown_ev.set()

    def _ensure_mux(self, cancel):
        with self.lock:
            require(not self.closed, "supervisor failed or closed, restart required")
            if self._mux_channel is not None and self._alive() and self._mux_error is None:
                return
            if self.child is not None:
                self._stop(False)
            require(not self.closed, "supervisor failed or closed, restart required")
            if cancel is not None and cancel.is_set():
                raise CancelledError
            if self.restarts:
                delay = _BACKOFF[self.restarts - 1]
                if cancel is None:
                    sleep(delay)
                elif cancel.wait(delay):
                    raise CancelledError
            self._mux_error = None
            self._mux_shutdown_ev.clear()
            self._start()
            channel, peer = socket.socketpair()
            try:
                with peer:
                    require(socket.send_fds(self.control, [b"M"], [peer.fileno()]) == 1,
                            "supervisor delivery failed")

                def poll():
                    if cancel is not None and cancel.is_set():
                        raise CancelledError

                body = frames.recv_frame(channel, time.monotonic() + 300, poll, maximum=4096)
                require(body[:1] == b"R", "missing supervisor ready frame")
                data = json.loads(body[1:].decode("utf-8"))
                self._sys_metrics = data
                self.metrics = {**data, "pp": 0.0, "tg": 0.0, "cached_tokens": 0}
                self._mux_channel = channel
                self.ready = self.child
                self.restarts = 0
                self._mux_reader = threading.Thread(target=self._mux_reader_loop, args=(channel,), daemon=True)
                self._mux_reader.start()
            except BaseException:
                channel.close()
                self._stop(False)
                raise

    def _tokens_mux(self, request, cancel):
        self._ensure_mux(cancel)
        if cancel is not None and cancel.is_set():
            raise CancelledError
        wire = frames.encode(request, self.family)
        n_lp = request.row.get("n_logprobs", 0)
        q = queue.Queue()
        with self._pending_lock:
            rid = self._next_req_id
            self._next_req_id = (rid + 1) & 0xFFFFFFFF or 1
            self._pending[rid] = q
        sent_cancel = abandoned = False

        def maybe_cancel():
            nonlocal sent_cancel
            if not sent_cancel and (abandoned or (cancel is not None and cancel.is_set())):
                sent_cancel = True
                try:
                    with self._mux_write_lock:
                        if self._mux_channel is not None:
                            frames.send_frame(self._mux_channel, b"C" + frames.LENGTH.pack(rid),
                                              time.monotonic() + 2)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        try:
            with self._mux_write_lock:
                require(self._mux_channel is not None and self._mux_error is None,
                        "supervisor channel closed")
                for offset, h_p, w_p, rgb in getattr(request, "images", ()):
                    v_frame = b"V" + struct.pack("<IIII", rid, offset, h_p, w_p) + rgb
                    frames.send_frame(self._mux_channel, v_frame, time.monotonic() + 30,
                                      maximum=frames.MAX_VISION_BODY)
                frames.send_frame(self._mux_channel, b"R" + frames.LENGTH.pack(rid) + wire,
                                  time.monotonic() + 15)

            cached = 0
            got_k = False
            prompt_ns = prompt_toks = decode_ns = decode_toks = 0
            finished_cancelled = False

            while True:
                maybe_cancel()
                try:
                    item = q.get(timeout=0.025)
                except queue.Empty:
                    if self._mux_error is not None:
                        raise self._mux_error
                    continue
                if isinstance(item, Exception):
                    raise item
                tag = item[:1]
                if not got_k:
                    require(tag == b"K" and len(item) == 9, "missing multiplexed cache record")
                    cached, = frames.LENGTH.unpack_from(item, 5)
                    got_k = True
                    continue
                if tag == b"F":
                    require(len(item) == 6, "invalid multiplexed finish")
                    finished_cancelled = bool(item[5])
                    break
                require(tag in (b"P", b"D") and len(item) >= _MUX_BLOCK.size, "invalid multiplexed block")
                _, _, width, ns = _MUX_BLOCK.unpack_from(item, 0)
                stride = 4 + 8 * n_lp
                size = len(item) - _MUX_BLOCK.size
                require(0 <= size <= 8 * stride and size % stride == 0, "invalid multiplexed block payload")
                count = size // stride
                if tag == b"P":
                    prompt_ns += ns
                    prompt_toks += width
                else:
                    decode_ns += ns
                    decode_toks += count
                ids_end = _MUX_BLOCK.size + 4 * count
                ids = [t for t, in frames.LENGTH.iter_unpack(item[_MUX_BLOCK.size:ids_end])]
                lps = list(frames.LP_ENTRY.iter_unpack(item[ids_end:])) if n_lp else None
                for idx, token in enumerate(ids):
                    maybe_cancel()
                    if not sent_cancel:
                        try:
                            yield (token, tuple(lps[idx * n_lp:(idx + 1) * n_lp])) if lps is not None else token
                        except GeneratorExit:
                            abandoned = True
                            maybe_cancel()
                            # Drain until native F confirms slot release.

            pp = (prompt_toks * 1e9 / prompt_ns) if prompt_ns else 0.0
            tg = (decode_toks * 1e9 / decode_ns) if decode_ns else 0.0
            stats = {
                **self._sys_metrics,
                "pp": pp,
                "tg": tg,
                "cached_tokens": cached,
            }
            self._last_stats.value = stats
            self.metrics = stats
            if finished_cancelled or (not abandoned and (sent_cancel or (cancel is not None and cancel.is_set()))):
                raise CancelledError
        finally:
            with self._pending_lock:
                self._pending.pop(rid, None)

    def close(self):
        with self.lock:
            try:
                if self.child is not None:
                    code = self._stop(not self.closed and self._alive())
                    require(code == 0, "supervisor failed during shutdown")
            finally:
                self.closed = True

    def tokens(self, request, cancel=None):
        if self.max_concurrent > 1:
            yield from self._tokens_mux(request, cancel)
            return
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
