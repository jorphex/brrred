#!/usr/bin/env -S python3 -B
"""Portable production supervisor for Glimmer, Swift, and NemoChonk on Linux ROCm GPUs."""

from contextlib import contextmanager
import argparse
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

ENGINE = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ENGINE))

from src.models.glimmer.chat import WIDE_CONTEXT  # noqa: E402
from src.models.glimmer.frames import (  # noqa: E402
    CACHE_SLOTS,
    CHECKPOINT_STEPS,
    LENGTH,
    MAX_BODY,
    MAX_VISION_BODY,
    NemoChonkProgress,
    Progress,
    Prompt,
    SwiftProgress,
    decode,
    decode_nemochonk,
    decode_swift,
    recv_frame,
    send_frame,
)

PCI = Path("/sys/bus/pci/devices")
BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")
WARN_MC = 105_000
ABORT_MC = 108_000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def discover_amd_gpus(count: int) -> str:
    """Return the first `count` ROCm-capable AMD GPU PCI BDFs from sysfs."""
    if not PCI.is_dir():
        raise ValueError("cannot discover GPUs: /sys/bus/pci/devices not found")
    found = sorted(
        d.name for d in PCI.iterdir()
        if (d / "vendor").is_file() and (d / "vendor").read_text().strip() == "0x1002"
        and (d / "unique_id").is_file() and (d / "hwmon").is_dir() and any((d / "hwmon").glob("hwmon*"))
    )
    if len(found) < count:
        raise ValueError(f"auto-discovery found {len(found)} AMD GPU(s), need {count}; pass --gpus explicitly")
    return ",".join(found[:count])


def resolve_gpus(gpus: str, expected_count: int | tuple[int, ...]):
    """Validate PCI BDFs from sysfs and return (bdfs, visible_ids, hwmon_paths)."""
    bdfs = [b.strip().lower() for b in gpus.split(",") if b.strip()]
    allowed = (expected_count,) if isinstance(expected_count, int) else expected_count
    require(len(bdfs) in allowed and len(set(bdfs)) == len(bdfs),
            f"expected {expected_count} distinct GPU PCI address(es)")
    visible, cards = [], []
    for bdf in bdfs:
        require(bool(BDF_RE.fullmatch(bdf)), f"invalid PCI BDF: {bdf!r}")
        card = PCI / bdf
        require(card.is_dir(), f"GPU PCI device not found: {bdf}")
        uid = (card / "unique_id").read_text().strip()
        hw, = (card / "hwmon").glob("hwmon*")
        visible.append(f"GPU-{uid}")
        cards.append((card, hw))
    return bdfs, visible, cards


def rocm_env(bdfs, visible):
    rocm = os.environ.get("ROCM_PATH")
    if not rocm:
        for candidate in ("/opt/rocm", "/opt/rocm-10.1.0"):
            if Path(candidate).is_dir():
                rocm = candidate
                break
        else:
            rocm = "/opt/rocm"
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    lib = f"{rocm}/lib"
    env = dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
        HOME=os.environ.get("HOME", "/tmp"),
        LC_ALL="C",
        ROCM_PATH=rocm,
        LD_LIBRARY_PATH=f"{lib}:{ld}" if ld else lib,
        ROCR_VISIBLE_DEVICES=",".join(visible),
        ENGINE_GLIMMER_BDFS=",".join(bdfs),
        HSA_ENABLE_SDMA="1",
        HSA_USE_SVM="0",
        GPU_MAX_HW_QUEUES="1",
        HSA_USERPTR_FOR_PAGED_MEM="0",
    )
    return env


class ThermalMonitor:
    """Adaptive non-blocking sysfs thermal & VRAM monitor (0.5 s >=90 C, 1 s active, 5 s warm, 30 s cool idle)."""

    HOT_POLL_S = 0.5
    ACTIVE_POLL_S = 1.0
    WARM_POLL_S = 5.0
    IDLE_POLL_S = 30.0
    HOT_C = 90.0
    WARM_C = 60.0

    def __init__(self, cards):
        self.cards = cards
        self._sensors = []
        for card, hw in cards:
            temps = tuple(p for i in (1, 2, 3) if (p := hw / f"temp{i}_input").exists())
            total = int((card / "mem_info_vram_total").read_text().strip())
            self._sensors.append((card.name, temps, card / "mem_info_vram_used", total))
        self._cond = threading.Condition()
        self._stopped = False
        self._active = 0
        self.error = None
        self.temp_c = 0.0
        self.peak_c = 0.0
        self.free_vram_mib = 0
        self._warned = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def poll_interval(self) -> float:
        if self.temp_c >= self.HOT_C:
            return self.HOT_POLL_S
        if self._active > 0:
            return self.ACTIVE_POLL_S
        if self.temp_c >= self.WARM_C:
            return self.WARM_POLL_S
        return self.IDLE_POLL_S

    def set_active(self, active: bool) -> None:
        with self._cond:
            if active:
                was_idle = self._active == 0
                self._active += 1
                if was_idle:
                    self._cond.notify()
            else:
                self._active = max(0, self._active - 1)

    @contextmanager
    def busy(self):
        self.set_active(True)
        try:
            yield
        finally:
            self.set_active(False)

    def _sample(self):
        cur_mc = 0
        min_free = None
        for name, temps, used_path, total in self._sensors:
            for p in temps:
                t = int(p.read_text().strip())
                require(0 < t < ABORT_MC, f"critical GPU temperature {t / 1000:.1f} C on {name}")
                cur_mc = max(cur_mc, t)
            used = int(used_path.read_text().strip())
            free_mib = max(0, (total - used) >> 20)
            min_free = free_mib if min_free is None else min(min_free, free_mib)
        if cur_mc >= WARN_MC and not self._warned:
            self._warned = True
            print(f"GPU temperature warning at {cur_mc / 1000:.1f} C", file=sys.stderr, flush=True)
        self.temp_c = cur_mc / 1000.0
        self.peak_c = max(self.peak_c, self.temp_c)
        self.free_vram_mib = min_free or 0

    def _run(self):
        try:
            while True:
                with self._cond:
                    if self._stopped:
                        return
                    interval = self.poll_interval()
                    self._cond.wait(timeout=interval)
                    if self._stopped:
                        return
                self._sample()
        except Exception as exc:
            self.error = exc

    def start(self):
        self._sample()
        self._thread.start()

    def check(self):
        if self.error is not None:
            raise self.error

    def close(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join(timeout=2)


def _receive_op(control):
    cmd, fds, flags, _ = socket.recv_fds(control, 1, 1, socket.MSG_CMSG_CLOEXEC)
    try:
        require(cmd in (b"R", b"Q", b"M") and len(fds) == 1 and not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC),
                "invalid supervisor command")
        channel = socket.socket(fileno=fds[0])
        fds.clear()
    finally:
        for fd in fds:
            os.close(fd)
    if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM:
        channel.close()
        raise RuntimeError("invalid response channel")
    return cmd, channel


@contextmanager
def _worker(argv, env, log, child_sock):
    proc = subprocess.Popen(
        argv, env=env, stdin=child_sock, stdout=log, stderr=None, bufsize=0, start_new_session=True,
    )
    child_sock.close()
    try:
        yield proc
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)


def _serve_concurrent(control, channel, args, env, passed, maximum, monitor):
    interrupted = False

    def _stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _stop)

    try:
        with tempfile.TemporaryFile() as log:
            parent, child = socket.socketpair()
            with parent, child, channel, _worker(args, env, log, child) as proc:
                def poll():
                    require(not interrupted, "interrupted")
                    monitor.check()
                    require(proc.poll() is None, "native worker exited unexpectedly")

                deadline = time.monotonic() + 180
                while not Path("ready").is_file():
                    poll()
                    require(time.monotonic() < deadline, "native load deadline")
                    time.sleep(0.05)
                print(f"native resident PID {proc.pid}", file=sys.stderr, flush=True)
                Path("go").touch(exist_ok=False)

                def _telemetry():
                    return json.dumps({
                        "worker_pid": proc.pid,
                        "gpu_temp_c": monitor.temp_c,
                        "free_vram_mib": monitor.free_vram_mib,
                    }, allow_nan=False).encode()

                send_frame(channel, b"R" + _telemetry(), time.monotonic() + 5, poll)

                try:
                    while True:
                        poll()
                        readable, _, _ = select.select([channel, parent], [], [], 0.25)
                        for sock in readable:
                            poll()
                            if sock is channel:
                                body = recv_frame(channel, time.monotonic() + 30, poll, maximum=MAX_VISION_BODY)
                                if body == b"Q":
                                    send_frame(parent, b"Q", time.monotonic() + 5)
                                    proc.wait(timeout=15)
                                    log.seek(0)
                                    require(proc.returncode == 0 and Path("closed").is_file() and log.read() == passed,
                                            "native shutdown")
                                    send_frame(channel, b"Q", time.monotonic() + 5)
                                    return 0
                                require(len(body) >= 5 and body[:1] in (b"R", b"C", b"V"),
                                        "invalid concurrent command")
                                if body[:1] == b"V":
                                    require(len(body) >= 17, "invalid vision frame header")
                                    _, _, h_p, w_p = struct.unpack_from("<IIII", body, 1)
                                    require(h_p > 0 and w_p > 0 and h_p % 2 == 0 and w_p % 2 == 0
                                            and len(body) == 17 + h_p * w_p * 14 * 14 * 3,
                                            "invalid vision frame payload")
                                    send_frame(parent, body, time.monotonic() + 30, poll, maximum=MAX_VISION_BODY)
                                else:
                                    require(len(body) <= MAX_BODY, "invalid concurrent frame size")
                                    if body[:1] == b"R":
                                        decode(body[5:], maximum)
                                        monitor.set_active(True)
                                    send_frame(parent, body, time.monotonic() + 15, poll)
                            else:
                                body = recv_frame(parent, time.monotonic() + 15, poll, maximum=4096)
                                send_frame(channel, body, time.monotonic() + 5, poll)
                                if body[:1] == b"F":
                                    monitor.set_active(False)
                                    send_frame(channel, b"S" + _telemetry(), time.monotonic() + 5, poll)
                finally:
                    control.shutdown(socket.SHUT_WR)
    finally:
        monitor.close()
    return 0


def serve_production(family, control, binary, model, draft, gpus, maximum, *,
                     second=None, checkpoint_step=0, cache_slots=1, cache_generated=False, cache_ram_gb=0,
                     lora=None, lora_scale=1.0, max_concurrent=1, mmproj=None):
    require(family in ("glimmer", "swift", "nemochonk"), "unsupported production family")
    require(1 <= maximum < WIDE_CONTEXT, "invalid production reply ceiling")
    require(checkpoint_step in CHECKPOINT_STEPS, "invalid checkpoint step")
    require(cache_slots in CACHE_SLOTS, "invalid conversation slots")
    require(1 <= max_concurrent <= 4, "invalid max concurrent slots")
    require(max_concurrent == 1 or family == "glimmer", "max concurrent > 1 requires Glimmer")
    expected_gpus = 3 if family == "nemochonk" else 2 if family == "swift" else (1, 2)
    bdfs, visible, cards = resolve_gpus(gpus, expected_gpus)

    cmd, reply = _receive_op(control)
    env = rocm_env(bdfs, visible)
    max_env = {"nemochonk": "ENGINE_NEMOCHONK_MAX_OUTPUT_TOKENS",
               "swift": "ENGINE_SWIFT_MAX_OUTPUT_TOKENS",
               "glimmer": "ENGINE_GLIMMER_MAX_OUTPUT_TOKENS"}[family]
    env[max_env] = str(maximum)
    if family == "glimmer" and max_concurrent > 1:
        env["ENGINE_GLIMMER_MAX_CONCURRENT"] = str(max_concurrent)
        if mmproj is not None:
            env["ENGINE_GLIMMER_MMPROJ"] = str(mmproj)
    if family in ("glimmer", "nemochonk"):
        prefix = "ENGINE_NEMOCHONK" if family == "nemochonk" else "ENGINE_GLIMMER"
        if checkpoint_step:
            env[f"{prefix}_CHECKPOINT_STEP"] = str(checkpoint_step)
        if cache_slots > 1:
            env[f"{prefix}_CACHE_SLOTS"] = str(cache_slots)
        if cache_generated:
            env[f"{prefix}_CACHE_GENERATED"] = "1"
        if cache_ram_gb > 0 and (family == "nemochonk" or (family == "glimmer" and max_concurrent > 1)):
            env[f"{prefix}_CACHE_RAM_GB"] = str(cache_ram_gb)
        if family == "nemochonk" and os.environ.get("ENGINE_NEMOCHONK_EP_SPLIT"):
            env["ENGINE_NEMOCHONK_EP_SPLIT"] = os.environ["ENGINE_NEMOCHONK_EP_SPLIT"]
        if lora is not None and (family == "nemochonk" or (family == "glimmer" and max_concurrent > 1)):
            env[f"{prefix}_LORA"] = str(lora)
            env[f"{prefix}_LORA_SCALE"] = str(lora_scale)

    args = [str(binary), "--serve-production", str(model),
            *([str(second)] if second else []), *([str(draft)] if draft else [])]
    passed = {"nemochonk": b"NemoChonk passed\n", "swift": b"Swift passed\n", "glimmer": b"Glimmer passed\n"}[family]

    monitor = ThermalMonitor(cards)
    monitor.start()

    if family == "glimmer" and max_concurrent > 1:
        if cmd == b"Q":
            monitor.close()
            with reply:
                send_frame(reply, b"Q", time.monotonic() + 1)
            return 0
        require(cmd == b"M", "expected multiplexed control channel")
        rc = _serve_concurrent(control, reply, args, env, passed, maximum, monitor)
        print(f"Peak {monitor.peak_c:.1f} C, free VRAM {monitor.free_vram_mib} MiB", file=sys.stderr, flush=True)
        return rc

    require(cmd == b"R", "initial request")
    decoder = decode_nemochonk if family == "nemochonk" else decode_swift if family == "swift" else decode
    wire = recv_frame(reply, time.monotonic() + 15)
    prompt = decoder(wire, maximum)
    interrupted = False

    def _stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _stop)

    try:
        with tempfile.TemporaryFile() as log:
            parent, child = socket.socketpair()
            with parent, child, _worker(args, env, log, child) as proc:
                def poll():
                    require(not interrupted, "interrupted")
                    monitor.check()
                    require(proc.poll() is None, "native worker exited unexpectedly")

                # Wait for native worker to load weights and publish 'ready'.
                deadline = time.monotonic() + 180
                while not Path("ready").is_file():
                    poll()
                    require(time.monotonic() < deadline, "native load deadline")
                    time.sleep(0.05)
                print(f"native resident PID {proc.pid}", file=sys.stderr, flush=True)
                Path("go").touch(exist_ok=False)

                previous = None
                inactive = ()
                floor = 0
                prev_generated = ()
                shutdown = None

                try:
                    while True:
                        generated = [] if cache_generated else None
                        with reply, monitor.busy():
                            poll()
                            if family == "nemochonk":
                                state = NemoChonkProgress(prompt, previous, checkpoint_step, cache_slots,
                                                          inactive, floor, prev_generated, cache_ram_gb)
                            elif family == "swift":
                                state = SwiftProgress(prompt, previous)
                            else:
                                state = Progress(prompt, previous, checkpoint_step, cache_slots, inactive, floor)
                            req_deadline = time.monotonic() + 15
                            send_frame(parent, wire, req_deadline, poll)
                            header = recv_frame(parent, req_deadline, poll, maximum=5)
                            require(header == b"K" + LENGTH.pack(state.cached), "cache report")
                            send_frame(reply, header, time.monotonic() + 1)
                            end = b"F"
                            while not state.done:
                                poll()
                                step_deadline = time.monotonic() + 15
                                if select.select([reply], [], [], 0)[0]:
                                    require(recv_frame(reply, time.monotonic() + 1, poll, maximum=1) == b"C",
                                            "invalid cancellation")
                                    end = b"C"
                                    send_frame(parent, end, step_deadline)
                                    break
                                send_frame(parent, b"G", step_deadline)
                                block = recv_frame(parent, step_deadline, poll, maximum=2048)
                                ids = state.accept(block)
                                if generated is not None:
                                    generated.extend(ids)
                                send_frame(reply, block, time.monotonic() + 1)
                            require(recv_frame(parent, time.monotonic() + 15, poll, maximum=1) == end, "native finish")
                            if state.prompt_ns:
                                inactive = state.inactive
                            floor = state.floor if state.draws else 0
                            stats = state.metrics()
                            stats.update(worker_pid=proc.pid, gpu_temp_c=monitor.temp_c,
                                         free_vram_mib=monitor.free_vram_mib)
                            send_frame(reply, b"M" + json.dumps(stats, allow_nan=False).encode(), time.monotonic() + 1)
                            send_frame(reply, end, time.monotonic() + 1)
                            if generated is not None and family == "glimmer":
                                decision = end if end == b"C" else recv_frame(reply, time.monotonic() + 5, poll, maximum=1)
                                require(decision in (b"W", b"C"), "invalid cache decision")
                                if decision == b"C":
                                    generated.clear()
                            if family == "nemochonk":
                                prev_generated = tuple(generated) if (generated is not None and end == b"F") else ()
                            previous = prompt if state.draws and (family != "swift" or end == b"F") else None

                        if generated and family == "glimmer" and previous is not None:
                            n = previous.prompt_tokens
                            used = 0
                            for tile_end in range((n + 127) // 128 * 128, n + len(generated), 128):
                                if select.select([control], [], [], 0)[0]:
                                    break
                                poll()
                                command = b"A" + LENGTH.pack(tile_end)
                                send_frame(parent, command, time.monotonic() + 15)
                                require(recv_frame(parent, time.monotonic() + 15, poll, maximum=5) == command,
                                        "suffix cache report")
                                used = tile_end + 1 - n
                            if used:
                                previous = Prompt(previous.ids + tuple(generated[:used]), previous.limit, previous.depth)

                        while not select.select([control], [], [], 0.05)[0]:
                            poll()
                        cmd, reply = _receive_op(control)
                        if cmd == b"Q":
                            send_frame(parent, b"Q", time.monotonic() + 1)
                            proc.wait(timeout=15)
                            log.seek(0)
                            require(proc.returncode == 0 and Path("closed").is_file() and log.read() == passed,
                                    "native shutdown")
                            shutdown = reply
                            break
                        wire = recv_frame(reply, time.monotonic() + 15, poll)
                        prompt = decoder(wire, maximum)
                finally:
                    control.shutdown(socket.SHUT_WR)
    finally:
        monitor.close()

    with shutdown:
        send_frame(shutdown, b"Q", time.monotonic() + 1)
    print(f"Peak {monitor.peak_c:.1f} C, free VRAM {monitor.free_vram_mib} MiB", file=sys.stderr, flush=True)
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("glimmer-production", "swift-production", "nemochonk-production"))
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--max-output-tokens", required=True, type=int)
    parser.add_argument("--checkpoint-step", type=int, default=0)
    parser.add_argument("--cache-slots", type=int, default=1)
    parser.add_argument("--cache-generated", action="store_true")
    parser.add_argument("--cache-ram-gb", type=int, default=0)
    parser.add_argument("--lora", type=str)
    parser.add_argument("--lora-scale", type=str, default="1.0")
    parser.add_argument("--max-concurrent", type=int, default=1)
    parser.add_argument("--mmproj", type=Path)
    args = parser.parse_args(argv)

    family = args.mode.removesuffix("-production")
    pos = args.paths
    if family == "swift":
        require(len(pos) == 4, "Swift production requires binary, shard1, shard2, draft")
        binary, model, second, draft = pos
    elif family == "glimmer":
        require(len(pos) == 3, "Glimmer production requires binary, model, draft")
        binary, model, draft = pos
        second = None
    else:
        require(len(pos) in (2, 3), "NemoChonk production requires binary, model[, mtp]")
        binary, model = pos[0], pos[1]
        draft = pos[2] if len(pos) == 3 else None
        second = None

    with socket.socket(fileno=0) as channel:
        require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM, "control socket")
        return serve_production(
            family, channel, binary, model, draft, args.gpus, args.max_output_tokens,
            second=second, checkpoint_step=args.checkpoint_step, cache_slots=args.cache_slots,
            cache_generated=args.cache_generated, cache_ram_gb=args.cache_ram_gb,
            lora=args.lora, lora_scale=args.lora_scale, max_concurrent=args.max_concurrent,
            mmproj=args.mmproj,
        )


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main(sys.argv[1:]))
