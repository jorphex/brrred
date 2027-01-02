"""Serve one text model on loopback with a trusted GPU supervisor."""

import argparse
import asyncio
from contextlib import asynccontextmanager, closing, contextmanager
from io import StringIO
import queue
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

import uvicorn

from src.chat_api import create_app
from src.chat_model import ChatModel, MODELS
from src.core.gguf import check, read_shards
from src.hip.chat import END as SWIFT_END, SwiftTokenizer
from src.hip.cli import request as swift_request
from src.hip.dflash import write_draft_index
from src.hip.swift import write_index
from src.models.glimmer.chat import END as GLIMMER_END, GlimmerTokenizer, WIDE_BYTES, WIDE_CONTEXT
from src.models.glimmer.cli import request as glimmer_request
from src.models.glimmer.exchange import MIRROR_TRIAL, THREE_TRIAL, WIDE_TRIAL, admission, cached_tokens
from src.models.glimmer.frames import CACHE_SLOTS, CHECKPOINT_STEPS, SAMPLE_DEPTHS
from src.models.glimmer.layout import draft_layout, target
from src.models.nemochonk.chat import NemoChonkTokenizer
from src.models.nemochonk.layout import target as nemochonk_target
from src.supervisor import discover_amd_gpus

DEFAULT_BINARIES = {
    "nemochonk": Path(__file__).resolve().parents[1] / "build-prod" / "engine-nemochonk-target",
    "glimmer": Path(__file__).resolve().parents[1] / "build-prod" / "engine-glimmer-long",
    "swift": Path(__file__).resolve().parents[1] / "build-prod" / "engine-swift-target",
    "hy41": Path(__file__).resolve().parents[1] / "build-prod" / "engine-hy41-target",
}
PRODUCTION_GPU_COUNTS = {"nemochonk": 3, "swift": 2, "glimmer": 1, "hy41": 3}


def _tokens(stream, family, request, *, session_request=None, cached=None):
    def expect(pattern, line=None):
        record = re.fullmatch((pattern + "\n").encode(), stream.readline(128) if line is None else line)
        if not record:
            raise RuntimeError("unexpected native output")
        return record

    def devices(phase):
        for device in (0, 1):
            expect(f"device {device} {phase} [0-9]+ MiB free")

    if family == "swift":
        devices("start")
        devices("loaded")
        for i in range(request.limit):
            token = int(expect(f"token 0 {i} ([0-9]+)").group(1))
            yield token
            if token in SWIFT_END:
                break
        devices("end")
        expect("replay passed")
    else:
        if cached is not None:
            expect(f"Glimmer cached {session_request} {cached}")
        stops = GLIMMER_END[0], GLIMMER_END[2]
        n, depth = request.prompt_tokens, request.row.get("depth", 0)
        token = int(expect("token 0 0 ([0-9]+)").group(1))
        expect(f"prefill 0 {n} [0-9]+")
        yield token
        emitted = 1
        while emitted < request.limit and token not in stops:
            width = min(depth + 1, request.limit - emitted, 8 - emitted % 8)
            # Validate the whole committed prefix before exposing any draw from this round.
            batch = []
            line = stream.readline(128)
            for i in range(emitted, emitted + width):
                token = int(expect(f"token 0 {i} ([0-9]+)", line).group(1))
                batch.append(token)
                line = stream.readline(128)
                if token in stops or line.startswith(b"step "):
                    break
            expect(f"step 0 {n+emitted-1} {width} {len(batch)} [0-9]+", line)
            emitted += len(batch)
            yield from batch
        reason = "stop" if token in stops else "limit"
        expect(f"finish 0 {emitted} {reason}")
        expect("Glimmer passed" if session_request is None else f"Glimmer checked {session_request}")
    if stream.read(1):
        raise RuntimeError("trailing native output")


class _Hy41Resident:
    """Resident 3-GPU native HY4.1 Flash MXFP4 + DFly 2.1 subprocess (single-slot or multi-slot)."""

    def __init__(self, binary: Path, model_dir: Path, *, max_ctx: int = 262144, spec_k: int = 5,
                 cache_ram_gb: int = 4, max_concurrent: int = 1, gpus: str | None = None,
                 abliterate: Path | None = None, abliterate_strength: float = 1.0):
        self.binary = binary
        self.model_dir = model_dir
        self.max_ctx = max_ctx
        self.spec_k = spec_k
        self.cache_ram_gb = cache_ram_gb or 4
        self.max_concurrent = max_concurrent
        self.gpus = gpus
        self.abliterate = abliterate
        self.abliterate_strength = abliterate_strength
        self.lock = threading.Lock()
        self.stdin_lock = threading.Lock()
        self._q_lock = threading.Lock()
        self.proc = None
        self.ready = False
        self.closed = False
        self._monitor = None
        self._gpu_env: dict[str, str] | None = None
        if gpus:
            from src.supervisor import ThermalMonitor, resolve_gpus, rocm_env
            bdfs, visible, cards = resolve_gpus(gpus, 3)
            self._gpu_env = rocm_env(bdfs, visible)
            self._monitor = ThermalMonitor(cards)
            self._monitor.start()
        self._last_cached = 0
        self._last_pp = 0.0
        self._last_tg = 0.0
        self._tls = threading.local()
        self._next_id = 0
        self._queues: dict[int, queue.Queue] = {}
        self._demux: threading.Thread | None = None

    def _check_thermal(self):
        if self._monitor is not None:
            self._monitor.check()

    def _ensure_started(self):
        if self.closed:
            raise RuntimeError("HY4.1 worker is closed")
        self._check_thermal()
        if self.proc is not None and self.proc.poll() is None:
            return
        self.ready = False
        env = os.environ.copy()
        if self._gpu_env is not None:
            env.update(self._gpu_env)
        else:
            rocm = env.setdefault("ROCM_PATH", "/opt/rocm")
            ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{rocm}/lib:{ld}" if ld else f"{rocm}/lib"
            env["HSA_ENABLE_SDMA"] = "1"
            env["HSA_USE_SVM"] = "0"
            env["GPU_MAX_HW_QUEUES"] = "1"
            env["HSA_USERPTR_FOR_PAGED_MEM"] = "0"
        cmd = [str(self.binary), str(self.model_dir), "--ctx", str(self.max_ctx),
               "--spec-k", str(self.spec_k), "--cache-ram-gb", str(self.cache_ram_gb), "--serve"]
        if self.max_concurrent > 1:
            cmd.extend(["--max-concurrent", str(self.max_concurrent)])
        if self.abliterate is not None:
            cmd.extend(["--abliterate", str(self.abliterate),
                        "--abliterate-strength", f"{self.abliterate_strength:g}"])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        line = self.proc.stdout.readline()
        if line.strip() != "READY":
            self.proc.kill()
            self.proc.wait()
            self.proc = None
            raise RuntimeError(f"HY4.1 worker failed to start: {line!r}")
        self.ready = True
        if self.max_concurrent > 1:
            self._demux = threading.Thread(target=self._demux_loop, daemon=True)
            self._demux.start()

    def _demux_loop(self):
        proc = self.proc
        try:
            while proc is not None:
                line = proc.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 2)
                if len(parts) < 2:
                    continue
                kind = parts[0]
                try:
                    rid = int(parts[1])
                except ValueError:
                    continue
                payload = parts[2] if len(parts) > 2 else ""
                with self._q_lock:
                    q = self._queues.get(rid)
                if q is not None:
                    q.put((kind, payload))
        finally:
            with self._q_lock:
                for q in self._queues.values():
                    q.put(("EOF", ""))
                self._queues.clear()

    def _telemetry(self):
        if self._monitor is None:
            return {}
        return {
            "gpu_temp_c": self._monitor.temp_c,
            "free_vram_mib": self._monitor.free_vram_mib,
        }

    def status(self):
        alive = self.proc is not None and self.proc.poll() is None
        thermal_ok = self._monitor is None or self._monitor.error is None
        return {
            "ready": self.ready and alive and not self.closed and thermal_ok,
            "cached_tokens": self._last_cached,
            "pp": self._last_pp,
            "tg": self._last_tg,
            **self._telemetry(),
        }

    def request_status(self):
        alive = self.proc is not None and self.proc.poll() is None
        thermal_ok = self._monitor is None or self._monitor.error is None
        req = getattr(self._tls, "status", None)
        if req is not None:
            return {"ready": self.ready and alive and not self.closed and thermal_ok, **self._telemetry(), **req}
        return self.status()

    def _parse_done(self, line: str):
        parts = line.split()
        cached = self._last_cached
        pp = self._last_pp
        tg = self._last_tg
        if len(parts) >= 4:
            try:
                cached = int(parts[2])
                self._last_cached = cached
            except ValueError:
                pass
        if len(parts) >= 7:
            try:
                pp = float(parts[5])
                tg = float(parts[6])
                self._last_pp = pp
                self._last_tg = tg
            except ValueError:
                pass
        self._tls.status = {"cached_tokens": cached, "pp": pp, "tg": tg}

    def _signal_cancel(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGUSR1)
            except ProcessLookupError:
                pass

    def _tokens_concurrent(self, request, cancel=None):
        from concurrent.futures import CancelledError
        self._tls.status = None
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        with self.stdin_lock:
            self._ensure_started()
            with self._q_lock:
                self._next_id += 1
                rid = self._next_id
                q: queue.Queue = queue.Queue()
                self._queues[rid] = q
        tmpdir = None
        finished = False
        req_sent = False
        if self._monitor is not None:
            self._monitor.set_active(True)
        try:
            row = request.row
            temp = float(row.get("temperature", 0.0))
            top_p = float(row.get("top_p", 1.0))
            top_k = int(row.get("top_k", 0))
            min_p = float(row.get("min_p", 0.0))
            pres = float(row.get("presence_penalty", 0.0))
            freq = float(row.get("frequency_penalty", 0.0))
            rep = float(row.get("repetition_penalty", 1.0))
            seed = int(row.get("seed", 0))
            has_seed = 1 if row.get("has_seed") else 0
            n_lp = int(row.get("n_logprobs", 0))
            img_lines = []
            if request.images:
                tmpdir = tempfile.TemporaryDirectory(prefix="hy41-img-")
                for idx, (offset, gh, gw, rgb) in enumerate(request.images):
                    p = Path(tmpdir.name) / f"img_{idx}.rgb"
                    p.write_bytes(rgb)
                    img_lines.append(f"IMG {rid} {offset} {gh} {gw} {p}\n")
            ids_str = ",".join(str(i) for i in request.ids)
            if cancel is not None and cancel.is_set():
                finished = True
                raise CancelledError()
            with self.stdin_lock:
                if self.closed or self.proc is None or self.proc.poll() is not None:
                    finished = True
                    raise RuntimeError("HY4.1 worker is not running")
                self.proc.stdin.write(
                    f"SAMPLE {rid} {temp:.6g} {top_p:.6g} {top_k} {min_p:.6g} "
                    f"{pres:.6g} {freq:.6g} {rep:.6g} {seed} {n_lp} {has_seed}\n"
                )
                for iline in img_lines:
                    self.proc.stdin.write(iline)
                self.proc.stdin.write(f"REQ {rid} {request.limit} {self.spec_k} {ids_str}\n")
                self.proc.stdin.flush()
                req_sent = True

            cancel_sent = False
            while True:
                self._check_thermal()
                if cancel is not None and cancel.is_set() and not cancel_sent:
                    cancel_sent = True
                    with self.stdin_lock:
                        if self.proc is not None and self.proc.poll() is None:
                            self.proc.stdin.write(f"CANCEL {rid}\n")
                            self.proc.stdin.flush()
                try:
                    kind, payload = q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == "TOK":
                    if cancel is None or not cancel.is_set():
                        parts = payload.split()
                        tid = int(parts[0])
                        if len(parts) >= 2:
                            lps = [(tid, float(parts[1]))]
                            if len(parts) >= 3:
                                for pair in parts[2].split(","):
                                    aid, alp = pair.split(":")
                                    lps.append((int(aid), float(alp)))
                            yield (tid, lps)
                        else:
                            yield tid
                elif kind == "DONE":
                    self._parse_done("DONE " + payload)
                    finished = True
                    if cancel_sent or (cancel is not None and cancel.is_set()):
                        raise CancelledError()
                    break
                elif kind == "ERR":
                    finished = True
                    raise RuntimeError(f"HY4.1 worker error: {payload}")
                elif kind == "EOF":
                    finished = True
                    raise RuntimeError("HY4.1 worker terminated unexpectedly")
        finally:
            if req_sent and not finished:
                sent_cancel = False
                with self.stdin_lock:
                    if self.proc is not None and self.proc.poll() is None:
                        try:
                            self.proc.stdin.write(f"CANCEL {rid}\n")
                            self.proc.stdin.flush()
                            sent_cancel = True
                        except OSError:
                            pass
                if sent_cancel:
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline:
                        try:
                            kind, payload = q.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        if kind == "DONE":
                            self._parse_done("DONE " + payload)
                            break
                        if kind in ("ERR", "EOF"):
                            break
            with self._q_lock:
                self._queues.pop(rid, None)
            if self._monitor is not None:
                self._monitor.set_active(False)
            if tmpdir is not None:
                tmpdir.cleanup()

    def tokens(self, request, cancel=None):
        if self.max_concurrent > 1:
            yield from self._tokens_concurrent(request, cancel)
            return
        from concurrent.futures import CancelledError
        self._tls.status = None
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        with self.lock:
            self._ensure_started()
            tmpdir = None
            finished = False
            req_sent = False
            if self._monitor is not None:
                self._monitor.set_active(True)
            try:
                row = request.row
                temp = float(row.get("temperature", 0.0))
                top_p = float(row.get("top_p", 1.0))
                top_k = int(row.get("top_k", 0))
                min_p = float(row.get("min_p", 0.0))
                pres = float(row.get("presence_penalty", 0.0))
                freq = float(row.get("frequency_penalty", 0.0))
                rep = float(row.get("repetition_penalty", 1.0))
                seed = int(row.get("seed", 0))
                has_seed = 1 if row.get("has_seed") else 0
                n_lp = int(row.get("n_logprobs", 0))
                self.proc.stdin.write(
                    f"SAMPLE {temp:.6g} {top_p:.6g} {top_k} {min_p:.6g} "
                    f"{pres:.6g} {freq:.6g} {rep:.6g} {seed} {n_lp} {has_seed}\n"
                )
                self.proc.stdin.flush()
                sack = self.proc.stdout.readline().strip()
                if sack != "OK":
                    finished = True
                    raise RuntimeError(f"HY4.1 worker sample error: {sack!r}")
                if request.images:
                    tmpdir = tempfile.TemporaryDirectory(prefix="hy41-img-")
                    for idx, (offset, gh, gw, rgb) in enumerate(request.images):
                        p = Path(tmpdir.name) / f"img_{idx}.rgb"
                        p.write_bytes(rgb)
                        self.proc.stdin.write(f"IMG {offset} {gh} {gw} {p}\n")
                        self.proc.stdin.flush()
                        ack = self.proc.stdout.readline().strip()
                        if ack != "OK":
                            finished = True
                            raise RuntimeError(f"HY4.1 worker image error: {ack!r}")
                if cancel is not None and cancel.is_set():
                    finished = True
                    raise CancelledError()
                self._last_cached = 0
                ids_str = ",".join(str(i) for i in request.ids)
                self.proc.stdin.write(f"REQ {request.limit} {self.spec_k} {ids_str}\n")
                self.proc.stdin.flush()
                req_sent = True
                done_evt = threading.Event()
                watcher = None
                if cancel is not None:
                    def _watch():
                        while not done_evt.is_set():
                            if cancel.wait(0.05):
                                while not done_evt.is_set():
                                    self._signal_cancel()
                                    if done_evt.wait(0.05):
                                        return
                                return
                    watcher = threading.Thread(target=_watch, daemon=True)
                    watcher.start()
                try:
                    while True:
                        self._check_thermal()
                        line = self.proc.stdout.readline()
                        if not line:
                            finished = True
                            raise RuntimeError("HY4.1 worker terminated unexpectedly")
                        line = line.strip()
                        if line.startswith("TOK "):
                            if cancel is None or not cancel.is_set():
                                parts = line[4:].split()
                                tid = int(parts[0])
                                if len(parts) >= 2:
                                    lps = [(tid, float(parts[1]))]
                                    if len(parts) >= 3:
                                        for pair in parts[2].split(","):
                                            aid, alp = pair.split(":")
                                            lps.append((int(aid), float(alp)))
                                    yield (tid, lps)
                                else:
                                    yield tid
                        elif line.startswith("DONE "):
                            self._parse_done(line)
                            finished = True
                            if cancel is not None and cancel.is_set():
                                raise CancelledError()
                            break
                        elif line.startswith("ERR "):
                            finished = True
                            raise RuntimeError(f"HY4.1 worker error: {line[4:]}")
                finally:
                    done_evt.set()
                    if watcher is not None:
                        watcher.join(timeout=0.5)
            finally:
                if req_sent and not finished and self.proc is not None and self.proc.poll() is None:
                    self._signal_cancel()
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            break
                        if line.startswith("DONE "):
                            self._parse_done(line)
                            break
                        if line.startswith("ERR "):
                            break
                if tmpdir is not None:
                    tmpdir.cleanup()
                if self._monitor is not None:
                    self._monitor.set_active(False)

    def close(self):
        with self.lock, self.stdin_lock:
            self.closed = True
            self.ready = False
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
                    self.proc.wait()
            self.proc = None
        if self._monitor is not None:
            self._monitor.close()


class _Resident:
    """One private session. Only the producer and shutdown may own the lock."""

    def __init__(self, command, files):
        self.command = [command[0], "glimmer-resident", *command[2:]]
        self.files = files
        self.lock = threading.Lock()
        self._new_session()

    def _new_session(self):
        self.previous = None
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.seq = 0
        self.child = self.control = None
        self.closed = False

    def _send(self, command):
        # Each command has its own response pipe. Release admission before waiting on it.
        reader, writer = os.pipe()
        try:
            if socket.send_fds(self.control, [command], [writer]) != 1:
                raise RuntimeError("supervisor delivery failed")
            return os.fdopen(reader, "rb")
        except BaseException:
            os.close(reader)
            raise
        finally:
            os.close(writer)

    def _retired(self):
        return (self.child is not None and self.child.poll() == os.EX_TEMPFAIL
                and (self.root / "retired").is_file())

    def _shutdown(self, clean):
        self.closed = True
        try:
            if self.child is None:
                return
            try:
                if clean:
                    with admission(self.root):
                        retiring = (self.root / "retiring").exists()
                        reply = None if retiring else self._send(b"Q")
                    if reply is not None:
                        with reply:
                            if reply.readline(128) != b"Glimmer passed\n" or reply.read(1):
                                raise RuntimeError("invalid supervisor shutdown")
            finally:
                self.control.close()
                self.child.wait()
            if not self._retired() and (not clean or retiring or self.child.returncode):
                raise RuntimeError("supervisor failed")
        finally:
            self.directory.cleanup()

    def close(self):
        with self.lock:
            if not self.closed:
                self._shutdown(True)

    def _dispatch(self, wire):
        path = self.root / str(self.seq)
        if self.child is None:
            for name, content in self.files.items():
                (self.root / name).write_text(content)
        path.mkdir(mode=0o700)
        try:
            (path / "requests.txt").write_text(wire)
        except BaseException:
            shutil.rmtree(path)
            raise
        try:
            with admission(self.root):
                if self.child is None:
                    self.control, peer = socket.socketpair()
                    with peer:
                        self.child = subprocess.Popen(self.command, cwd=self.root, stdin=peer, stdout=subprocess.DEVNULL)
                if self.child.poll() is None and not (self.root / "retiring").exists():
                    return path, self._send(b"R")
        except BaseException:
            if self.child is None and self.control is not None:
                self.control.close()
            self._shutdown(False)
            raise

        # No command was sent. Only a verified retirement permits a fresh session.
        self._shutdown(False)
        self._new_session()
        return None

    @contextmanager
    def request(self, wire, request):
        with self.lock:
            if self.closed:
                raise RuntimeError("session closed, restart required")
            for _ in range(2):
                dispatched = self._dispatch(wire)
                if dispatched is not None:
                    path, stream = dispatched
                    break
            else:
                raise RuntimeError("repeated supervisor retirement")
            try:
                with stream:
                    try:
                        yield stream, self.seq
                    finally:
                        while stream.read(65536):
                            pass
                if self.child.poll() is not None and not self._retired():
                    raise RuntimeError("unexpected supervisor exit")
                shutil.rmtree(path)
                self.previous = request
                self.seq += 1
            except BaseException:
                self._shutdown(False)
                self._new_session()
                raise


def _valid_prefill(family, chunk, swift_context):
    if swift_context is not None:
        if family != "swift" or type(swift_context) is not int or swift_context not in (4096, 8192, 16384, 32768):
            return False
        if swift_context > 4096 and chunk not in (None, 14):
            return False
    return chunk is None or type(chunk) is int and (
        family == "swift" and chunk in (14, 28) or family == "glimmer" and chunk in (32, 128))


DEFAULT_SUPERVISOR = Path(__file__).resolve().parent / "supervisor.py"
_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")


def _check_gpus(gpus, resident, mirror, mirror_three, swift_production, nemochonk_production=False, glimmer_production=False):
    if gpus is not None:
        check(resident or swift_production or nemochonk_production,
              "--gpus requires --resident or production Swift/NemoChonk")
        names = [n.strip().lower() for n in gpus.split(",") if n.strip()]
        if glimmer_production:
            check(len(names) in (1, 2) and len(set(names)) == len(names) and all(_BDF_RE.fullmatch(n) for n in names),
                  "--gpus: expected 1 or 2 distinct PCI BDF(s) for Glimmer production")
            return
        want = 3 if (mirror_three or nemochonk_production) else 2 if (mirror or swift_production) else 1
        check(len(names) == want and len(set(names)) == want and all(_BDF_RE.fullmatch(n) for n in names),
              f"--gpus: expected {want} distinct PCI BDF(s)")


class SupervisedModel(ChatModel):
    def __init__(self, family, supervisor, binary, model, draft, *,
                 prefill_chunk=None, swift_context=None, resident=False, reuse_prefix=False,
                 mirror=False, mirror_three=False, gpus=None, production=False, max_output_tokens=None,
                 checkpoint_step=0, cache_slots=1, cache_generated=False, sample_depth=None,
                 cache_ram_gb=0, lora=None, lora_scale=1.0, max_concurrent=1, mmproj=None,
                 abliterate=None, abliterate_strength=1.0):
        self.production = production
        self.total_slots = max_concurrent
        self.has_vision = mmproj is not None
        swift_production = production and family == "swift"
        nemochonk_production = production and family == "nemochonk"
        hy41_production = production and family == "hy41"
        check(family not in ("nemochonk", "hy41") or production, f"{family} requires production mode")
        check(type(max_concurrent) is int and 1 <= max_concurrent <= 4,
              "max_concurrent must be an integer in 1..4")
        check(max_concurrent == 1 or (production and family in ("glimmer", "hy41")),
              "--max-concurrent > 1 requires Glimmer or HY4.1 production mode")
        check(mmproj is None or (production and family == "glimmer" and max_concurrent > 1),
              "--mmproj requires Glimmer production mode with --max-concurrent > 1")
        glimmer_concurrent = production and family == "glimmer" and max_concurrent > 1
        check(type(cache_ram_gb) is int and 0 <= cache_ram_gb <= 64 and
              (not cache_ram_gb or nemochonk_production or hy41_production or glimmer_concurrent),
              "cache RAM budget requires NemoChonk, HY4.1, or concurrent Glimmer production mode (0..64 GiB)")
        check(lora is None or nemochonk_production or glimmer_concurrent,
              "--lora requires NemoChonk or concurrent Glimmer production mode")
        check(sample_depth is None or production and family == "glimmer" and
              type(sample_depth) is int and sample_depth in SAMPLE_DEPTHS,
              "sample depth requires Glimmer production mode and a value in 4..7")
        check(type(checkpoint_step) is int and checkpoint_step in CHECKPOINT_STEPS, "invalid checkpoint step")
        check(type(cache_slots) is int and cache_slots in CACHE_SLOTS, "invalid cache slots")
        check(type(cache_generated) is bool, "invalid cache_generated flag")
        if production:
            if swift_production:
                check(draft and gpus and prefill_chunk in (None, 14) and swift_context is None and
                      not (mirror or mirror_three), "Swift production requires draft, two GPUs and prefill chunk 14")
            elif nemochonk_production:
                check(gpus and prefill_chunk is None and swift_context is None and not (mirror or mirror_three),
                      "NemoChonk production requires three GPUs without chunk or mirror flags")
            elif hy41_production:
                check(gpus and prefill_chunk is None and swift_context is None and not (mirror or mirror_three),
                      "HY4.1 production requires three GPUs without chunk or mirror flags")
            else:
                check(family == "glimmer" and draft and gpus and prefill_chunk in (None, 128) and
                      not (mirror or mirror_three), "production requires single-card long Glimmer with draft and --gpus")
                resident = reuse_prefix = True
                prefill_chunk = 128
            self.max_output_tokens = 16384 if max_output_tokens is None else max_output_tokens
            check(type(self.max_output_tokens) is int and 1 <= self.max_output_tokens < WIDE_CONTEXT,
                  "invalid production output limit")
        else:
            check(max_output_tokens is None, "output configuration requires production mode")
        if not production or swift_production:
            check(not checkpoint_step, "checkpoint step requires Glimmer or NemoChonk production mode")
            check(cache_slots == 1, "cache slots require Glimmer or NemoChonk production mode")
            check(not cache_generated, "caching generated tokens requires Glimmer or NemoChonk production mode")
        check(not reuse_prefix or resident, "prefix reuse requires residency")
        check(not resident or family == "glimmer", "resident mode requires Glimmer")
        check(_valid_prefill(family, prefill_chunk, swift_context), "invalid context or prefill chunk for model")
        check(prefill_chunk != 128 or (reuse_prefix and draft), "128-row Glimmer requires prefix reuse and draft")
        check(type(mirror) is bool and type(mirror_three) is bool and not (mirror and mirror_three),
              "select at most one mirror mode")
        check(not mirror or (reuse_prefix and prefill_chunk in (32, 128) and draft),
              "mirror requires cached 32- or 128-row Glimmer with draft")
        check(not mirror_three or (reuse_prefix and prefill_chunk == 32 and draft),
              "three-card mirror requires cached 32-row Glimmer with draft")
        _check_gpus(gpus, resident, mirror, mirror_three, swift_production, nemochonk_production or hy41_production,
                    glimmer_production=production and family == "glimmer")
        self.prefill_chunk = 14 if family == "swift" and prefill_chunk is None else prefill_chunk
        for exe in (supervisor, binary):
            check(exe.is_file() and os.access(exe, os.X_OK), "expected executable supervisor and binary")
        self.command = [supervisor, family, binary, model]
        self.blocked = False
        if family == "swift":
            if swift_production:
                self.swift_context = WIDE_CONTEXT
            elif swift_context is not None:
                self.swift_context = swift_context
            meta = read_shards(model, headers_only=True)[0]
            tokenizer = SwiftTokenizer(meta)
            weights = StringIO()
            write_index(model, weights, indexed=True)
            self.files = {"weights.txt": weights.getvalue()}
            prefix = model.name.removesuffix("-00001-of-00002.gguf")
            self.command.append(model.with_name(prefix + "-00002-of-00002.gguf"))
            if draft:
                index = StringIO()
                write_draft_index(draft, meta, index)
                self.files["draft.txt"] = index.getvalue()
                if not production:
                    self.files["depth.txt"] = "4\n"
        elif family == "nemochonk":
            _, meta = nemochonk_target(model)
            tokenizer = NemoChonkTokenizer(meta)
            self.files = {}
        elif family == "hy41":
            from src.models.hy41.chat import Hy41Tokenizer
            tokenizer = Hy41Tokenizer(model)
            self.files = {}
        else:
            layout, meta = target(model)
            check(layout.startswith("52 "), "expected full Glimmer model")
            tokenizer = GlimmerTokenizer(meta)
            self.files = {"layout.txt": layout}
            if not production:
                self.files["trial.txt"] = "chat32-v1\n" if prefill_chunk == 32 else "chat\n"
            if draft:
                self.files["draft.txt"] = draft_layout(draft)
        if draft:
            self.command.append(draft)
        if gpus is not None:
            self.command.extend(["--gpus", gpus])
        depth = 5 if hy41_production else 1 if nemochonk_production else 6 if swift_production else (sample_depth or 4)
        super().__init__(family, tokenizer, depth=depth if (draft or hy41_production) else 0)

        self.reuse_prefix = reuse_prefix
        if prefill_chunk == 128:
            self.glimmer_context = WIDE_CONTEXT
        if production or prefill_chunk == 128:
            self.max_request_bytes = tokenizer.max_bytes = WIDE_BYTES
        if self.has_vision or hy41_production:
            self.has_vision = True
            self.max_request_bytes = 16 << 20
        if production:
            if hy41_production:
                self.session = _Hy41Resident(binary, model, max_ctx=262144, spec_k=depth,
                                             cache_ram_gb=cache_ram_gb or 4, max_concurrent=max_concurrent,
                                             gpus=gpus, abliterate=abliterate,
                                             abliterate_strength=abliterate_strength)
                return
            from src.models.glimmer.client import Production
            self.command[1] = f"{family}-production"
            self.command.extend(["--max-output-tokens", str(self.max_output_tokens)])
            if checkpoint_step:
                self.command.extend(["--checkpoint-step", str(checkpoint_step)])
            if cache_slots != 1:
                self.command.extend(["--cache-slots", str(cache_slots)])
            if cache_generated:
                self.command.append("--cache-generated")
            if cache_ram_gb:
                self.command.extend(["--cache-ram-gb", str(cache_ram_gb)])
            if lora is not None:
                self.command.extend(["--lora", str(lora)])
                if str(lora_scale) != "1.0":
                    self.command.extend(["--lora-scale", str(lora_scale)])
            if max_concurrent > 1:
                self.command.extend(["--max-concurrent", str(max_concurrent)])
            if mmproj is not None:
                self.command.extend(["--mmproj", str(mmproj)])
            self.session = Production(self.command, self.files, family=family, cache_generated=cache_generated,
                                      max_concurrent=max_concurrent)
            return
        if prefill_chunk == 128:
            self.files["trial.txt"] = (MIRROR_TRIAL if mirror else WIDE_TRIAL).decode()
        elif mirror or mirror_three:
            self.files["trial.txt"] = (THREE_TRIAL if mirror_three else MIRROR_TRIAL).decode()
        elif reuse_prefix:
            self.files["trial.txt"] = "resident32-cache-v1\n" if prefill_chunk == 32 else "resident-cache-v1\n"
        elif resident:
            self.files["trial.txt"] = "resident32-v1\n" if prefill_chunk == 32 else "resident\n"
        self.session = _Resident(self.command, self.files) if resident else None

    def close(self):
        if self.session is not None:
            self.session.close()

    def status(self):
        if self.production:
            return self.session.status()
        return {"ready": not self.blocked and (self.session is None or not self.session.closed)}

    def request_status(self):
        if self.production:
            return self.session.request_status()
        return self.status()

    def generate(self, request, *, cancel=None):
        if self.production:
            tokens = self.session.tokens(request, cancel)
            if self.family == "hy41":
                with closing(tokens):
                    yield from self.tokenizer.iter_deltas(tokens, start_in_think=request.thinking)
                return
            if self.family in ("swift", "nemochonk"):
                with closing(tokens):
                    yield from self.pieces(request, tokens)
            else:
                from src.models.glimmer.channels import deltas
                yield from deltas(self.tokenizer, tokens, request.schemas, request.limit,
                                  lenient=True, continue_final=bool(request.row.get("continue_final")))
            return
        # create_app serializes requests. Only a fully verified run can reopen admission.
        if self.blocked:
            raise RuntimeError("supervisor failed, restart required")
        files = self.files.copy()
        if self.family == "swift":
            row = swift_request(request.row, self.tokenizer, context=self.swift_context,
                                prefill_chunk=self.prefill_chunk, speculative=bool(self.depth))
            files["context.txt"] = f"{self.swift_context} {self.prefill_chunk}\n"
            wire = f"1\n{row}\n"
        else:
            row, releases = glimmer_request(request.row, self.tokenizer, draft=bool(self.depth), chat=True,
                                             prefill_chunk=self.prefill_chunk)
            prefix = f"chat{self.prefill_chunk}-v1 " if self.prefill_chunk else ""
            wire = f"{prefix}1 {releases}\n{row}\n"
        if self.session is not None:
            with self.session.request(wire, request if self.reuse_prefix else None) as (stream, seq):
                cached = cached_tokens(self.session.previous, request, self.prefill_chunk) if self.reuse_prefix else None
                yield from self.pieces(request, _tokens(stream, self.family, request, session_request=seq, cached=cached))
            return
        files["requests.txt"] = wire
        with tempfile.TemporaryDirectory() as cwd:
            for name, content in files.items():
                (Path(cwd) / name).write_text(content)
            self.blocked = True
            # The supervisor owns timeouts, admission, cleanup, and postchecks.
            with subprocess.Popen(self.command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as child:
                try:
                    yield from self.pieces(request, _tokens(child.stdout, self.family, request))
                finally:
                    # Keep consuming stdout even on parse failure so postchecks can finish.
                    while child.stdout.read(65536):
                        pass
            if child.returncode:
                raise RuntimeError("supervisor failed")
        self.blocked = False


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    model_group = parser.add_argument_group("model and hardware")
    model_group.add_argument("family", choices=MODELS, help="model family")
    model_group.add_argument("model", type=Path, help="target GGUF file (first shard for Swift)")
    model_group.add_argument("--draft", type=Path, help="matching MTP or DFlash2 draft GGUF")
    model_group.add_argument("--mmproj", type=Path,
                             help="multimodal projector GGUF for vision (Glimmer TP=2 production)")
    model_group.add_argument("--lora", type=str, help="GGUF LoRA adapter file(s), comma-separated for stacking")
    model_group.add_argument("--lora-scale", type=str, default="1.0",
                             help="LoRA multiplier scale(s), comma-separated to match --lora (default 1.0)")
    model_group.add_argument("--abliterate", type=Path,
                             help="optional HY4.1 refusal-direction .npz applied in-place at load time (0 runtime overhead)")
    model_group.add_argument("--abliterate-strength", type=float, default=1.0,
                             help="HY4.1 abliteration strength multiplier (default 1.0, range 0..2)")
    model_group.add_argument("--gpus", action="append", metavar="BDF[,BDF...]",
                             help="comma-separated PCI addresses, primary GPU first (auto-discovered by default)")
    model_group.add_argument("--binary", type=Path,
                             help="native HIP executable (defaults to build-prod/engine-<family>-target)")

    server_group = parser.add_argument_group("server and API")
    server_group.add_argument("--host", default="127.0.0.1", help="TCP bind address (default 127.0.0.1)")
    server_group.add_argument("--port", type=int, default=8000, help="TCP listen port (default 8000)")
    server_group.add_argument("--no-auth", action="store_true",
                              help="disable bearer token authentication (accept any or no API key)")
    server_group.add_argument("--any-model", action="store_true",
                              help="accept omitted or arbitrary model IDs and lenient client fields")
    server_group.add_argument("--queue-size", type=int, default=0,
                              help="maximum waiting requests beyond active slots (default 0)")
    server_group.add_argument("--max-concurrent", type=int, choices=(1, 2, 3, 4), default=1,
                              help="maximum concurrent active requests (Glimmer production, 1..4, default 1)")
    server_group.add_argument("--max-output-tokens", type=int,
                              help="production reply ceiling (default 16384)")
    server_group.add_argument("--warm", action="store_true",
                              help="pre-load GPU weights on startup so /ready returns 200 automatically")

    cache_group = parser.add_argument_group("caching")
    cache_group.add_argument("--cache-ram-gb", type=int, default=0,
                             help="host-RAM LRU cache pool budget in GiB (0..64, overrides --cache-slots)")
    cache_group.add_argument("--cache-slots", type=int, choices=CACHE_SLOTS,
                             help="production cache slots including the active slot (default 1)")
    cache_group.add_argument("--checkpoint-step", type=int, choices=CHECKPOINT_STEPS,
                             help="prompt checkpoint interval in tokens (default 0, last anchor only)")
    cache_group.add_argument("--cache-generated", action="store_true",
                             help="reuse generated tokens when they match the next prompt")

    adv_group = parser.add_argument_group("advanced and legacy modes")
    adv_group.add_argument("--serve-production", action="store_true",
                           help="262144-token production mode (default when --supervisor is omitted)")
    adv_group.add_argument("--supervisor", type=Path,
                           help="custom supervisor executable (defaults to portable src/supervisor.py)")
    adv_group.add_argument("--sample-depth", type=int, choices=SAMPLE_DEPTHS,
                           help="production Glimmer DFlash2 proposals per sampled round (default 4)")
    adv_group.add_argument("--resident", action="store_true",
                           help="legacy resident Glimmer mode (requires --supervisor)")
    adv_group.add_argument("--reuse-prefix", action="store_true",
                           help="reuse complete Glimmer prompt blocks in legacy resident mode")
    mirrors = adv_group.add_mutually_exclusive_group()
    mirrors.add_argument("--mirror", action="store_true",
                         help="mirror 26 Glimmer layers on a second GPU for long prefill")
    mirrors.add_argument("--mirror-three", action="store_true",
                         help="mirror 18 Glimmer layers per peer across two peer GPUs")
    adv_group.add_argument("--prefill-chunk", type=int, choices=(14, 28, 32, 128),
                           help="prefill chunk size (Swift 14 or 28; Glimmer 32 or 128)")
    adv_group.add_argument("--swift-context", type=int, choices=(4096, 8192, 16384, 32768),
                           help="legacy Swift total context size (default 4096)")

    args = parser.parse_args(argv)
    if args.binary is None:
        args.binary = DEFAULT_BINARIES[args.family]
    explicit_supervisor = args.supervisor is not None
    if not explicit_supervisor:
        if args.resident or args.mirror or args.mirror_three or args.swift_context is not None:
            parser.error("--supervisor is required outside --serve-production")
        args.serve_production = True
        args.supervisor = DEFAULT_SUPERVISOR
    swift_production = args.serve_production and args.family == "swift"
    nemochonk_production = args.serve_production and args.family == "nemochonk"
    hy41_production = args.serve_production and args.family == "hy41"
    if args.family in ("nemochonk", "hy41") and not args.serve_production:
        parser.error(f"{args.family} requires --serve-production")
    if args.warm and not args.serve_production:
        parser.error("--warm requires --serve-production")
    if args.gpus and len(args.gpus) != 1:
        parser.error("specify --gpus only once")
    gpus = args.gpus[0] if args.gpus else None
    if gpus is None and args.serve_production and not explicit_supervisor:
        try:
            gpus = discover_amd_gpus(PRODUCTION_GPU_COUNTS[args.family])
        except ValueError as exc:
            parser.error(str(exc))
    if swift_production:
        if (not args.draft or not gpus or args.mirror or args.mirror_three or
                args.prefill_chunk not in (None, 14) or args.swift_context is not None):
            parser.error("Swift --serve-production requires --draft, two --gpus and chunk 14, without --swift-context")
        if (args.sample_depth is not None or args.checkpoint_step is not None or
                args.cache_slots is not None or args.cache_generated):
            parser.error("sample depth and cache options require production Glimmer")
    elif nemochonk_production or hy41_production:
        if (not gpus or args.mirror or args.mirror_three or
                args.prefill_chunk is not None or args.swift_context is not None):
            parser.error(f"{args.family} --serve-production requires three --gpus without chunk, mirror or --swift-context")
        if args.sample_depth is not None:
            parser.error("--sample-depth requires production Glimmer")
    elif args.serve_production:
        if (args.family != "glimmer" or not args.draft or not gpus or args.mirror or args.mirror_three
                or args.prefill_chunk not in (None, 128)):
            parser.error("--serve-production requires single-card long Glimmer with --draft and --gpus")
        args.resident = args.reuse_prefix = True
        args.prefill_chunk = 128
    if args.max_output_tokens is not None and (not args.serve_production or not 1 <= args.max_output_tokens < WIDE_CONTEXT):
        parser.error("--max-output-tokens requires --serve-production and a value in 1..262143")
    if args.sample_depth is not None and not args.serve_production:
        parser.error("--sample-depth requires --serve-production")
    if args.checkpoint_step is not None and not args.serve_production:
        parser.error("--checkpoint-step requires --serve-production")
    if args.cache_slots is not None and not args.serve_production:
        parser.error("--cache-slots requires --serve-production")
    if args.cache_generated and not args.serve_production:
        parser.error("--cache-generated requires --serve-production")
    glimmer_concurrent = args.serve_production and args.family == "glimmer" and args.max_concurrent > 1
    if args.cache_ram_gb and (not (nemochonk_production or hy41_production or glimmer_concurrent) or
                              not 0 <= args.cache_ram_gb <= 64):
        parser.error("--cache-ram-gb requires NemoChonk, HY4.1, or concurrent Glimmer --serve-production (0..64)")
    if args.lora is not None and not (nemochonk_production or glimmer_concurrent):
        parser.error("--lora requires NemoChonk or concurrent Glimmer --serve-production")
    lora_arg = None
    if args.lora is not None:
        lora_paths = [Path(p.strip()) for p in args.lora.split(",") if p.strip()]
        if not lora_paths:
            parser.error("--lora must specify at least one file")
        for lp in lora_paths:
            if not lp.is_file():
                parser.error(f"--lora file not found: {lp}")
        lora_arg = ",".join(str(lp.absolute()) for lp in lora_paths)
        if len(lora_paths) == 1:
            lora_arg = lora_paths[0].absolute()
    if args.abliterate is not None:
        if not hy41_production:
            parser.error("--abliterate requires HY4.1 --serve-production")
        if not args.abliterate.is_file():
            parser.error(f"--abliterate file not found: {args.abliterate}")
        if not 0.0 <= args.abliterate_strength <= 2.0:
            parser.error("--abliterate-strength must be in [0.0, 2.0]")
    if args.queue_size < 0:
        parser.error("--queue-size must be nonnegative")
    if args.max_concurrent > 1 and not (args.serve_production and args.family in ("glimmer", "hy41")):
        parser.error("--max-concurrent > 1 requires Glimmer or HY4.1 --serve-production")
    if args.mmproj is not None:
        if not (args.serve_production and args.family == "glimmer" and args.max_concurrent > 1):
            parser.error("--mmproj requires Glimmer --serve-production with --max-concurrent > 1")
        if len([n.strip() for n in (gpus or "").split(",") if n.strip()]) != 2:
            parser.error("--mmproj requires 2 GPUs (TP=2)")
        if not args.mmproj.is_file():
            parser.error(f"--mmproj file not found: {args.mmproj}")
    if not _valid_prefill(args.family, args.prefill_chunk, args.swift_context):
        parser.error("--prefill-chunk accepts 14 or 28 for Swift and 32 or 128 for Glimmer. "
                     "--swift-context requires Swift and contexts above 4096 require --prefill-chunk 14")
    if args.reuse_prefix and not args.resident:
        parser.error("--reuse-prefix requires --resident")
    if args.resident and args.family != "glimmer":
        parser.error("--resident requires Glimmer")
    if args.prefill_chunk == 128 and not (args.reuse_prefix and args.draft):
        parser.error("--prefill-chunk 128 requires --resident, --reuse-prefix and --draft")
    if args.mirror and not (args.reuse_prefix and args.prefill_chunk in (32, 128) and args.draft):
        parser.error("--mirror requires --reuse-prefix, --prefill-chunk 32 or 128 and --draft")
    if args.mirror_three and not (args.reuse_prefix and args.prefill_chunk == 32 and args.draft):
        parser.error("--mirror-three requires --reuse-prefix, --prefill-chunk 32 and --draft")
    try:
        _check_gpus(gpus, args.resident, args.mirror, args.mirror_three, swift_production, nemochonk_production or hy41_production,
                    glimmer_production=args.serve_production and args.family == "glimmer")
    except ValueError as exc:
        parser.error(str(exc))
    key = os.environ.pop("ENGINE_API_KEY", "")
    if args.no_auth:
        key = None
    elif not key:
        parser.error("set ENGINE_API_KEY to a bearer token")
    model = SupervisedModel(args.family, args.supervisor.absolute(), args.binary.absolute(),
                            args.model.absolute(), args.draft.absolute() if args.draft else None,
                            prefill_chunk=args.prefill_chunk, swift_context=args.swift_context,
                            resident=args.resident, reuse_prefix=args.reuse_prefix,
                            mirror=args.mirror, mirror_three=args.mirror_three, gpus=gpus,
                            production=args.serve_production, max_output_tokens=args.max_output_tokens,
                            checkpoint_step=args.checkpoint_step or 0, cache_slots=args.cache_slots or 1,
                            cache_generated=args.cache_generated, sample_depth=args.sample_depth,
                            cache_ram_gb=args.cache_ram_gb,
                            lora=lora_arg,
                            lora_scale=args.lora_scale,
                            max_concurrent=args.max_concurrent,
                            mmproj=args.mmproj.absolute() if args.mmproj else None,
                            abliterate=args.abliterate.absolute() if args.abliterate else None,
                            abliterate_strength=args.abliterate_strength)

    shutdown_error = None

    def _warm_worker():
        req = model.prepare({
            "messages": [{"role": "user", "content": "ok"}],
            "temperature": 0,
            "max_completion_tokens": 1,
        })
        for _ in model.generate(req):
            pass

    @asynccontextmanager
    async def lifespan(app):
        nonlocal shutdown_error
        warm_task = asyncio.create_task(asyncio.to_thread(_warm_worker)) if args.warm else None
        try:
            yield
        finally:
            if warm_task is not None and not warm_task.done():
                warm_task.cancel()
                try:
                    await warm_task
                except BaseException:
                    pass
            # Uvicorn can re-raise SIGTERM before run() returns.
            try:
                await asyncio.to_thread(model.close)
            except Exception as exc:
                # Uvicorn can log a lifespan failure and still return normally.
                shutdown_error = exc
                raise

    try:
        app = create_app(model, api_key=key,
                         lifespan=lifespan if args.resident or swift_production or nemochonk_production or hy41_production else None,
                         queue_size=args.queue_size, any_model=args.any_model,
                         max_concurrent=args.max_concurrent)
        uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=False, ws="none", access_log=False)
    finally:
        model.close()
    if shutdown_error is not None:
        raise shutdown_error


if __name__ == "__main__":
    main()
