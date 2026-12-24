#!/usr/bin/env -S python3 -IB
"""Supervised Glimmer and Swift workers for the pinned localllm R9700 host."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

ENGINE = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ENGINE))

from src.hip.ownership import WorkerLost  # noqa: E402
from src.hip.guard import Guard, require, selection  # noqa: E402
from src.models.glimmer.chat import WIDE_CONTEXT  # noqa: E402
from src.models.glimmer.frames import CACHE_SLOTS, CHECKPOINT_STEPS, LENGTH, Progress, Prompt, decode, recv_frame, send_frame  # noqa: E402
from src.models.glimmer.frames import NemoChonkProgress, SwiftProgress, decode_nemochonk, decode_swift  # noqa: E402
from src.models.glimmer.exchange import Exchange, admission  # noqa: E402
from src.models.glimmer.layout import draft_layout, layout  # noqa: E402

ROOT = ENGINE.parent
HIP = Path("/opt/rocm-10.1.0/lib/libamdhip64.so").resolve()
THERMAL = ROOT / "scripts/gpu-thermal-guard.py"
TARGET_HASH = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
DRAFT_HASH = "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"


def stamp(path):
    s = path.lstat()
    require(stat.S_ISREG(s.st_mode), "expected regular file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


SWIFT_HASHES = (
    "657e8f1d7e59073bb6edef638c4e0e0faf53c667aba64ffe1b3c1303037a6e30",
    "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    "cff2f6807137b7462d50745f1f730d15b4682f6f8afbf4f5b72f0bcdcfba07d6",
)


def swift_layout(model, second, draft):
    from io import StringIO
    from src.core.gguf import read_shards
    from src.hip.swift import write_index
    from src.hip.dflash import write_draft_index

    prefix = model.name.removesuffix("-00001-of-00002.gguf")
    require(second == model.with_name(prefix + "-00002-of-00002.gguf"), "Swift shard pair")
    weights, index = StringIO(), StringIO()
    write_index(model, weights, indexed=True)
    write_draft_index(draft, read_shards(model, headers_only=True)[0], index)
    require(Path("weights.txt").read_text() == weights.getvalue() and
            Path("draft.txt").read_text() == index.getvalue(), "Swift layout")


def pins(binary, model, draft=None, *, second=None, nemochonk=False):
    env_key = "ENGINE_NEMOCHONK_SHA256" if nemochonk else "ENGINE_SWIFT_SHA256" if second else "ENGINE_GLIMMER_SHA256"
    paths = {
        binary: os.environ[env_key],
        HIP: "bddbf3553ee64ae5d45c86d2acff458d18dcc04213973bb303050eee910d84e9",
        THERMAL: "c76ce9a47048ec58648e6193ce0c88667c22e0d2a128efebf40783ddfcedd116",
    }
    if not nemochonk:
        paths[model] = SWIFT_HASHES[0] if second else TARGET_HASH
    if second:
        require(draft and not nemochonk, "Swift draft required")
        paths[second] = SWIFT_HASHES[1]
    if draft and not nemochonk:
        paths[draft] = SWIFT_HASHES[2] if second else DRAFT_HASH
    all_paths = list(paths) + ([model, *([draft] if draft else [])] if nemochonk else [])
    require(len(set(all_paths)) == 4 + int(bool(draft)) + int(bool(second)), "duplicate inputs")
    saved = {p: stamp(p) for p in all_paths}
    for path, expected in paths.items():
        require(path.is_absolute(), "expected absolute path")
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"identity failure for {path.name}")
    if nemochonk:
        from src.models.nemochonk.layout import draft as nemochonk_draft, target as nemochonk_target

        require(model.is_absolute(), "expected absolute path")
        nemochonk_target(model)
        if draft:
            require(draft.is_absolute(), "expected absolute path")
            nemochonk_draft(draft)
    elif second:
        saved.update({p: stamp(p) for p in (Path("weights.txt"), Path("draft.txt"))})
        swift_layout(model, second, draft)
    else:
        require(Path("layout.txt").read_text() == layout(model), "target layout")
        if draft:
            require(Path("draft.txt").read_text() == draft_layout(draft), "draft layout")

    def verify():
        require(all(stamp(p) == value for p, value in saved.items()), "session files changed")

    verify()
    return verify


def receive(control):
    cmd, fds, flags, _ = socket.recv_fds(control, 1, 1, socket.MSG_CMSG_CLOEXEC)
    require(cmd in (b"R", b"Q") and len(fds) == 1 and not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC),
            "invalid supervisor command")
    fd, = fds
    require(stat.S_ISFIFO(os.fstat(fd).st_mode), "expected response pipe")
    os.set_blocking(fd, False)
    return cmd, os.fdopen(fd, "wb", buffering=0)


def send(pipe, record, session=None):
    deadline = time.monotonic() + 1
    pending = memoryview(record)
    while pending:
        require(time.monotonic() < deadline, "response deadline")
        try:
            written = pipe.write(pending)
        except BlockingIOError:
            written = None
        if written is not None:
            require(written > 0, "response write failed")
            pending = pending[written:]
            continue
        remaining = deadline - time.monotonic()
        require(remaining > 0, "response deadline")
        select.select([], [pipe], [], min(.05, remaining))
        if session is not None:
            session.guard.monitor()
            session.check()


def _check_marker(info):
    require(stat.S_ISREG(info.st_mode) and info.st_size == 0 and info.st_nlink == 1, "invalid marker")


def marker(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    _check_marker(info)
    return True


def markers(path, expected):
    require(stat.S_ISDIR(path.lstat().st_mode), "invalid request directory")
    remaining = expected | {"requests.txt"}
    with os.scandir(path) as entries:
        for entry in entries:
            require(entry.name in remaining, "unexpected request markers")
            remaining.remove(entry.name)
            if entry.name != "requests.txt":
                _check_marker(entry.stat(follow_symlinks=False))
    require(not remaining, "missing marker")


def running(pid):
    state = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1][:1]
    return state in (b"R", b"S", b"D")


def child_pid(proc):
    pid = proc.pid
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except FileNotFoundError:
        return None
    return int(children[0]) if len(children) == 1 else None


def identify(proc, argv, env):
    pid = child_pid(proc)
    require(pid and os.getpgid(pid) == pid, "native process group")
    root = Path(f"/proc/{pid}")
    require((root / "exe").resolve() == argv[0] and
            (root / "cmdline").read_bytes().split(b"\0") == [*map(os.fsencode, argv), b""], "native process")
    environment = (root / "environ").read_bytes().split(b"\0")
    require(all(f"{k}={v}".encode() in environment for k, v in env.items()), "native environment")
    hips = {line.split()[-1] for line in (root / "maps").read_text().splitlines() if "libamdhip64.so" in line}
    require(hips == {str(HIP)}, "loaded HIP runtime")
    print(f"native resident PID {pid}", file=sys.stderr, flush=True)
    return pid


@contextmanager
def worker(guard, argv, log, channel=None):
    proc = subprocess.Popen([*guard.command, *argv], env=guard.env, stdin=channel or subprocess.PIPE, bufsize=0,
                            stdout=log, stderr=log)
    if channel is not None:
        channel.close()
    try:
        yield proc
    finally:
        pid = child_pid(proc)
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                if pid and Path(f"/proc/{pid}/exe").resolve() == argv[0] and os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                proc.kill()
                proc.wait(timeout=5)
        finally:
            if proc.stdin is not None:
                proc.stdin.close()


class Session:
    swift = False
    nemochonk = False

    def __init__(self, guard, proc, log, control, verify):
        self.guard, self.proc, self.log = guard, proc, log
        self.control, self.verify = control, verify
        self.offset = 0
        self.wall = []
        self.pid = None

    def health(self):
        require(not os.path.lexists("hold"), "hold")
        try:
            if self.proc.poll() is not None or not running(self.proc.pid):
                raise WorkerLost("thermal guard exited or stopped")
            if self.pid:
                if child_pid(self.proc) != self.pid or not running(self.pid):
                    raise WorkerLost("native worker lost")
                require(marker(Path("go")) and marker(Path("ready")), "missing session markers")
        except FileNotFoundError as error:
            raise WorkerLost("worker disappeared") from error

    def check(self):
        self.health()
        if select.select([self.control], [], [], 0)[0]:
            raise RuntimeError("unexpected command or control loss")

    def wait(self, until, deadline=None, delay=.001):
        if deadline is None:
            deadline = time.monotonic() + 15
        while True:
            ready = until()
            self.guard.monitor()
            self.check()
            require(time.monotonic() < deadline, "native deadline")
            if ready:
                return
            time.sleep(delay)

    def read(self):
        raw = os.pread(self.log.fileno(), 8193, self.offset)
        require(len(raw) < 8193, "excess output")
        self.offset += len(raw)
        return raw

    def load(self, args, draft):
        def loading():
            if self.guard.scoped:
                self.guard.worker_pid = child_pid(self.proc)
            return marker(Path("ready"))

        self.wait(loading, time.monotonic() + 105, .05)
        require(json.loads(self.read())["event"] == "preflight_passed", "thermal preflight")
        self.pid = identify(self.proc, args, self.guard.env)
        self.guard.worker_pid = self.pid
        self.guard.ready(draft)
        self.verify()
        Path("go").touch(exist_ok=False)

    def generate(self, exchange, reply):
        path = Path(str(exchange.seq))
        markers(path, set())
        self.check()
        self.verify()
        require(not self.read() and self.proc.stdin.write(b"R") == 1, "request dispatch")
        self.wait(lambda: marker(path / "ready"))
        require(self.read() == exchange.prefix, "cache report")
        markers(path, {"ready"})
        send(reply, exchange.prefix, self)
        (path / "go").touch(exist_ok=False)
        expected = {"ready", "go"}
        while exchange.index < exchange.gates:
            k = exchange.index
            self.guard.admit(self.wall)
            self.check()
            markers(path, expected)
            require(not self.read(), "early output")
            start = time.monotonic()
            deadline = start + 15
            (path / f"permit{k}").touch(exist_ok=False)
            self.wait(lambda: marker(path / f"done{k}"), deadline)
            completed = expected | {f"permit{k}", f"done{k}"}
            markers(path, completed)
            # done follows a flush. The final idle line can arrive just after it.
            raw = self.read()
            if b"finish " in raw:
                while not raw.endswith(exchange.idle):
                    self.wait(lambda: os.fstat(self.log.fileno()).st_size > self.offset, deadline)
                    raw += self.read()
                    require(len(raw) <= 8192, "excess final output")
                raw = raw[:-len(exchange.idle)]
            finished = exchange.accept(raw)
            self.wall.append(time.monotonic() - start)
            require(self.wall[-1] < 15, "native deadline")
            send(reply, raw, self)
            if finished:
                self.guard.safety()
                self.guard.monitor()
                self.verify()
                self.check()
            markers(path, completed)
            if finished:
                send(reply, f"Glimmer checked {exchange.seq}\n".encode(), self)
                return
            # The native worker never reopens a completed pair. Retire it so
            # both directory checks stay bounded and replay becomes an error.
            (path / f"permit{k}").unlink()
            (path / f"done{k}").unlink()
        raise RuntimeError("release budget exhausted")

    def close(self):
        require(self.proc.stdin.write(b"Q") == 1, "close command")
        self.proc.stdin.close()
        self.await_exit()

    def await_exit(self):
        deadline = time.monotonic() + 15
        while self.proc.poll() is None:
            self.guard.monitor(closing=True)
            require(time.monotonic() < deadline, "native shutdown deadline")
            time.sleep(.02)
        require(time.monotonic() < deadline, "native shutdown deadline")
        passed = b"NemoChonk passed\n" if self.nemochonk else b"Swift passed\n" if self.swift else b"Glimmer passed\n"
        require(self.proc.returncode == 0 and marker(Path("closed")) and self.read() == passed,
                "native shutdown")
        self.verify()


def interruption():
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    return lambda: interrupted or os.path.lexists(ENGINE / "STOP")


def run(control, binary, model, draft=None, *, gpus=None):
    stopped = interruption()
    cmd, reply = receive(control)
    require(cmd == b"R", "initial request")
    trial = Path("trial.txt").read_bytes()
    previous = None
    current = Exchange(Path("0/requests.txt").read_bytes(), trial, bool(draft), 0)
    identities = None if gpus is None else selection(gpus, mirror=current.mirror, triple=current.triple)
    verify = pins(binary, model, draft)
    flag = "--guarded-serve32-v1" if current.paired else "--guarded-serve-v1"
    if current.triple:
        flag = "--guarded-serve32-three-v1"
    elif current.mirror:
        flag = f"--guarded-serve{current.chunk}-mirror-v1"
    elif current.chunk == 128:
        flag = "--guarded-serve128-v1"
    args = [binary, flag, model] + ([draft] if draft else [])
    guard = Guard(ROOT, Path.cwd(), stopped,
                  triple=current.triple, identities=identities)
    with guard, tempfile.TemporaryFile() as log:
        verify()
        guard.start(bool(draft), mirror=current.mirror, long_context=current.chunk == 128)
        with worker(guard, args, log) as proc:
            session = Session(guard, proc, log, control, verify)
            session.load(args, bool(draft))
            while True:
                with reply:
                    session.generate(current, reply)
                previous = current
                idle = time.monotonic() + 90
                while time.monotonic() < idle and guard.elapsed() < 500:
                    guard.monitor()
                    session.health()
                    if select.select([control], [], [], .05)[0]:
                        break
                else:
                    # Retire while there is still ample room for synchronized teardown.
                    with admission(Path.cwd()):
                        if not select.select([control], [], [], 0)[0]:
                            Path("retiring").touch(exist_ok=False)
                            cmd = None
                            break
                cmd, reply = receive(control)
                if cmd == b"Q":
                    break
                n = previous.seq + 1
                current = Exchange(Path(str(n), "requests.txt").read_bytes(), trial, bool(draft), n, previous,
                                   checkpoint=lambda: guard.sweeps.check(time.monotonic()))
            session.close()
    if cmd is None:
        Path("retired").touch(exist_ok=False)
        return os.EX_TEMPFAIL
    with reply:
        send(reply, b"Glimmer passed\n")
    return 0


def operation(control):
    cmd, fds, flags, _ = socket.recv_fds(control, 1, 1, socket.MSG_CMSG_CLOEXEC)
    try:
        require(cmd in (b"R", b"Q") and len(fds) == 1 and not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC),
                "invalid production command")
        channel = socket.socket(fileno=fds[0])
        fds.clear()
    finally:
        for fd in fds:
            os.close(fd)
    if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM:
        channel.close()
        raise RuntimeError("invalid response channel")
    return cmd, channel


class ProductionSession(Session):
    checkpoint_step = 0
    cache_slots = 1
    cache_ram_gb = 0
    inactive = ()
    floor = 0
    cache_generated = False
    prev_generated = ()

    def poll(self):
        self.check()
        self.guard.monitor()

    def quiet(self):
        if select.select([self.native], [], [], 0)[0]:
            if not self.native.recv(1, socket.MSG_PEEK):
                raise EOFError("native worker closed")
            raise RuntimeError("unexpected native traffic")

    def exchange(self, channel, wire, prompt, previous, generated=None):
        self.poll()
        self.verify()
        require(not self.read(), "unexpected native output")
        if self.nemochonk:
            state = NemoChonkProgress(prompt, previous, self.checkpoint_step, self.cache_slots,
                                      self.inactive, self.floor, self.prev_generated, self.cache_ram_gb)
        elif self.swift:
            state = SwiftProgress(prompt, previous)
        else:
            state = Progress(prompt, previous, self.checkpoint_step, self.cache_slots, self.inactive, self.floor)
        deadline = time.monotonic() + 15
        send_frame(self.native, wire, deadline, self.poll)
        header = recv_frame(self.native, deadline, self.poll, maximum=5)
        require(header == b"K" + LENGTH.pack(state.cached), "cache report")
        send_frame(channel, header, time.monotonic() + 1)
        end = b"F"
        while not state.done:
            pending = select.select([channel], [], [], 0)[0]
            if not pending:
                self.guard.admit(())
            self.check()
            deadline = time.monotonic() + 15
            if pending or select.select([channel], [], [], 0)[0]:
                require(recv_frame(channel, time.monotonic() + 1, self.poll, maximum=1) == b"C",
                        "invalid cancellation")
                end = b"C"
                send_frame(self.native, end, deadline)
                break
            self.quiet()
            if state.spill_mib and not state.prompt_ns:
                require(self.guard.ram >= 16384 + state.spill_mib, "insufficient spill headroom")
            send_frame(self.native, b"G", deadline)
            block = recv_frame(self.native, deadline, self.poll, maximum=45)
            ids = state.accept(block)
            if generated is not None:
                generated.extend(ids)
            self.poll()
            send_frame(channel, block, time.monotonic() + 1)
        require(recv_frame(self.native, deadline, self.poll, maximum=1) == end, "native finish")
        self.guard.safety()
        self.poll()
        self.verify()
        require(not self.read(), "unexpected native output")
        if state.prompt_ns:
            self.inactive = state.inactive
        self.floor = state.floor if state.draws else 0
        stats = state.metrics()
        stats.update(worker_pid=self.pid, gpu_temp_c=self.guard.sweeps.check()[1] / 1000,
                     free_vram_mib=self.guard.current_free)
        send_frame(channel, b"M" + json.dumps(stats, allow_nan=False).encode(), time.monotonic() + 1)
        send_frame(channel, end, time.monotonic() + 1)
        if generated is not None and not self.nemochonk:
            # A cancel may have raced the last release. Replay only if the
            # client explicitly accepted the finished stream.
            decision = end if end == b"C" else recv_frame(channel, time.monotonic() + 5, self.poll, maximum=1)
            require(decision in (b"W", b"C"), "invalid cache decision")
            if decision == b"C":
                generated.clear()
        if self.nemochonk:
            self.prev_generated = tuple(generated) if (generated is not None and end == b"F") else ()
        return prompt if state.draws and (not self.swift or end == b"F") else None

    def warm(self, prompt, generated):
        # A new request or shutdown may queue while the last admitted tile finishes.
        def monitor():
            self.health()
            self.guard.monitor()

        n = prompt.prompt_tokens
        used = 0
        for end in range((n + 127) // 128 * 128, n + len(generated), 128):
            if select.select([self.control], [], [], 0)[0]:
                break
            self.guard.admit(())
            self.poll_idle()
            self.verify()
            if select.select([self.control], [], [], 0)[0]:
                break
            command = b"A" + LENGTH.pack(end)
            deadline = time.monotonic() + 15
            send_frame(self.native, command, deadline)
            require(recv_frame(self.native, deadline, monitor, maximum=5) == command, "suffix cache report")
            self.poll_idle()
            self.guard.safety()
            self.verify()
            require(not self.read(), "unexpected native output")
            used = end + 1 - n
        if not used:
            return prompt
        return Prompt(prompt.ids + tuple(generated[:used]), prompt.limit, prompt.depth)

    def serve(self, reply, wire, prompt, maximum):
        previous = None
        while True:
            generated = [] if self.cache_generated else None
            with reply:
                previous = self.exchange(reply, wire, prompt, previous, generated)
            if generated and not self.nemochonk:
                previous = self.warm(previous, generated)
            while not select.select([self.control], [], [], .05)[0]:
                self.poll_idle()
            cmd, reply = operation(self.control)
            if cmd == b"Q":
                send_frame(self.native, b"Q", time.monotonic() + 1)
                self.await_exit()
                return reply
            wire = recv_frame(reply, time.monotonic() + 15, self.poll)
            decoder = decode_nemochonk if self.nemochonk else decode_swift if self.swift else decode
            prompt = decoder(wire, maximum)

    def poll_idle(self):
        self.health()
        self.guard.monitor()
        self.quiet()


def production(control, binary, model, draft, gpus, maximum, checkpoint_step=0, cache_generated=False, cache_slots=1, *, second=None, nemochonk=False, shared_gpus=False, cache_ram_gb=0):
    require(1 <= maximum < WIDE_CONTEXT, "invalid production reply ceiling")
    require(type(checkpoint_step) is int and checkpoint_step in CHECKPOINT_STEPS, "invalid checkpoint step")
    require(type(cache_slots) is int and cache_slots in CACHE_SLOTS, "invalid conversation slots")
    require(type(cache_ram_gb) is int and 0 <= cache_ram_gb <= 64, "invalid cache RAM GB")
    swift = second is not None
    require(not (swift and nemochonk), "select at most one family")
    require(not swift or (not checkpoint_step and not cache_generated and cache_slots == 1 and not cache_ram_gb),
            "cache options require Glimmer or NemoChonk")
    identities = selection(gpus, mirror=swift or nemochonk, triple=nemochonk)
    cmd, reply = operation(control)
    require(cmd == b"R", "initial request")
    wire = recv_frame(reply, time.monotonic() + 15)
    decoder = decode_nemochonk if nemochonk else decode_swift if swift else decode
    prompt = decoder(wire, maximum)
    verify = pins(binary, model, draft, second=second, nemochonk=nemochonk)
    args = [binary, "--serve-production", model, *([second] if swift else []), *([draft] if draft else [])]
    guard = Guard(ROOT, Path.cwd(), interruption(), triple=nemochonk, identities=identities,
                  continuous=True, swift=swift, nemochonk=nemochonk, shared_gpus=shared_gpus)
    max_env = ("ENGINE_NEMOCHONK_MAX_OUTPUT_TOKENS" if nemochonk else
               "ENGINE_SWIFT_MAX_OUTPUT_TOKENS" if swift else "ENGINE_GLIMMER_MAX_OUTPUT_TOKENS")
    guard.env[max_env] = str(maximum)
    prefix = "ENGINE_NEMOCHONK" if nemochonk else "ENGINE_GLIMMER"
    if cache_generated:
        guard.env[f"{prefix}_CACHE_GENERATED"] = "1"
    if cache_slots > 1:
        guard.env[f"{prefix}_CACHE_SLOTS"] = str(cache_slots)
    if cache_ram_gb > 0:
        guard.env["ENGINE_NEMOCHONK_CACHE_RAM_GB"] = str(cache_ram_gb)
    if checkpoint_step:
        guard.env[f"{prefix}_CHECKPOINT_STEP"] = str(checkpoint_step)
    lost = False
    with guard, tempfile.TemporaryFile() as log:
        verify()
        guard.start(bool(draft), mirror=swift, long_context=True)
        parent, child = socket.socketpair()
        with parent, child, worker(guard, args, log, child) as proc:
            session = ProductionSession(guard, proc, log, control, verify)
            session.swift = swift
            session.nemochonk = nemochonk
            session.native = parent
            session.checkpoint_step = checkpoint_step
            session.cache_slots = cache_slots
            session.cache_ram_gb = cache_ram_gb
            session.cache_generated = cache_generated
            session.load(args, bool(draft))
            try:
                shutdown = session.serve(reply, wire, prompt, maximum)
            except (WorkerLost, EOFError, ConnectionError):
                # Only an externally killed native process with a clean thermal
                # wrapper exit and both postchecks can authorize a fresh session.
                code = proc.wait(timeout=1)
                diagnostic = session.read()
                if diagnostic:
                    print(f"native worker exited {code}: {diagnostic[-512:]!r}", file=sys.stderr)
                if code != 256 - signal.SIGKILL or diagnostic or Path(f"/proc/{session.pid}").exists():
                    raise
                verify()
                lost = True
            finally:
                # Advertise teardown before the two mandatory postchecks.
                control.shutdown(socket.SHUT_WR)
    if lost:
        Path("recoverable").touch(exist_ok=False)
        return os.EX_TEMPFAIL
    with shutdown:
        send_frame(shutdown, b"Q", time.monotonic() + 1)
    return 0


def main(argv):
    if argv[:1] == ["nemochonk-production"]:
        shared_gpus = argv[-1] == "--shared-gpus"
        if shared_gpus:
            argv = argv[:-1]
        cache_ram_gb = 0
        if argv[-2:-1] == ["--cache-ram-gb"]:
            cache_ram_gb = int(argv[-1])
            argv = argv[:-2]
        cache_generated = argv[-1] == "--cache-generated"
        if cache_generated:
            argv = argv[:-1]
        cache_slots = 1
        if argv[-2:-1] == ["--cache-slots"]:
            cache_slots = int(argv[-1])
            argv = argv[:-2]
        checkpoint_step = 0
        if argv[-2:-1] == ["--checkpoint-step"]:
            checkpoint_step = int(argv[-1])
            argv = argv[:-2]
        if len(argv) == 8:
            require(argv[4] == "--gpus" and argv[6] == "--max-output-tokens", "NemoChonk production arguments")
            binary, model, draft, gpus, maximum = Path(argv[1]), Path(argv[2]), Path(argv[3]), argv[5], int(argv[7])
        else:
            require(len(argv) == 7 and argv[3] == "--gpus" and argv[5] == "--max-output-tokens",
                    "NemoChonk production arguments")
            binary, model, draft, gpus, maximum = Path(argv[1]), Path(argv[2]), None, argv[4], int(argv[6])
        with socket.socket(fileno=0) as channel:
            require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM, "control socket")
            return production(channel, binary, model, draft, gpus, maximum, checkpoint_step,
                              cache_generated, cache_slots, nemochonk=True, shared_gpus=shared_gpus,
                              cache_ram_gb=cache_ram_gb)
    if argv[:1] == ["swift-production"]:
        require(len(argv) == 9 and argv[5] == "--gpus" and argv[7] == "--max-output-tokens", "Swift production arguments")
        with socket.socket(fileno=0) as channel:
            require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM, "control socket")
            return production(channel, Path(argv[1]), Path(argv[2]), Path(argv[4]), argv[6], int(argv[8]),
                              second=Path(argv[3]))
    if argv[:1] == ["glimmer-production"]:
        cache_generated = argv[-1] == "--cache-generated"
        if cache_generated:
            argv = argv[:-1]
        cache_slots = 1
        if argv[-2:-1] == ["--cache-slots"]:
            cache_slots = int(argv[-1])
            argv = argv[:-2]
        require((len(argv) == 8 or len(argv) == 10 and argv[8] == "--checkpoint-step")
                and argv[4] == "--gpus" and argv[6] == "--max-output-tokens", "production arguments")
        checkpoint_step = int(argv[9]) if len(argv) == 10 else 0
        with socket.socket(fileno=0) as channel:
            require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM, "control socket")
            return production(channel, *map(Path, argv[1:4]), argv[5], int(argv[7]), checkpoint_step,
                              cache_generated, cache_slots)
    gpus = None
    if len(argv) in (5, 6) and argv[-2] == "--gpus":
        argv, gpus = argv[:-2], argv[-1]
    require(len(argv) in (3, 4) and argv[0] == "glimmer-resident" and "--gpus" not in argv,
            "expected resident Glimmer")
    with socket.socket(fileno=0) as channel:
        require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM, "control socket")
        return run(channel, *map(Path, argv[1:]), gpus=gpus)


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main(sys.argv[1:]))
