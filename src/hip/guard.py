"""Operator controls for one bounded Glimmer session on R9700 cards."""

import fcntl
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from src.hip.ownership import Ownership

CARDS = (
    ("0000:01:00.0", "0000000000000001", "0x1002", "0x0001"),
    ("0000:03:00.0", "0000000000000003", "0x1002", "0x0003"),
)
TRIPLE_CARDS = (
    CARDS[0],
    ("0000:02:00.0", "0000000000000002", "0x1002", "0x0002"),
    CARDS[1],
)
LOCKS = Path(f"/run/user/{os.getuid()}")
PCI = Path("/sys/bus/pci/devices")
DEV = Path("/dev")
MEMINFO = Path("/proc/meminfo")
IDLE = 59_940_864
WARNING = 105_000
CRITICAL = 108_000
TIMER = "localllm-gpu-smu-refresh.timer"
SERVICE = "localllm-gpu-smu-refresh.service"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return path.read_text().strip()


def run(*args, code=0, env=None):
    result = subprocess.run(args, capture_output=True, text=True, timeout=5, env=env)
    require(result.returncode == code and not result.stderr, f"failed {args[0]}")
    return result.stdout.strip()


def systemctl(*args):
    return run("/usr/bin/systemctl", "--user", *args)


def state(unit):
    return systemctl("show", unit, "-p", "ActiveState", "--value")


def restore():
    systemctl("start", TIMER)
    require(state(TIMER) == "active", "telemetry timer restoration failed")
    print("Telemetry timer restored", file=sys.stderr, flush=True)


def journal(*args):
    return run("/usr/bin/journalctl", "-q", "-k", "-b", "--no-pager", "-o", "cat", *args)


def selection(gpus: str, *, mirror: bool, triple: bool):
    names = gpus.split(",")
    known = {card[0]: card for card in TRIPLE_CARDS}
    require(len(names) == (3 if triple else 2 if mirror else 1) and
            len(set(names)) == len(names) and all(name in known for name in names),
            "expected distinct GPU PCI addresses matching the Glimmer profile")
    return tuple(known[name] for name in names)


STOCK = (300, 0, 0, 1259)


def profile(policy, identity, card):
    bdf, uid, vendor, device = identity
    rows = [r for r in policy["cards"] if r["bdf"] == bdf]
    require(policy["schema_version"] == 1 and len(rows) == 1, f"{bdf} power policy")
    row = rows[0]
    require((row["unique_id"], row["subsystem_vendor"], row["subsystem_device"]) == (uid, vendor, device),
            f"{bdf} policy identity")
    expected = tuple(row[k] for k in ("power_w", "voltage_mv", "core_mhz", "memory_mhz"))
    require(all(type(v) is int for v in expected) and 0 < expected[0] <= 300, f"{bdf} policy values")
    hw, = (card / "hwmon").glob("hwmon*")
    return STOCK if settings(card, hw) == STOCK else expected


def settings(card, hw):
    od = read(card / "pp_od_clk_voltage")

    def offset(key, unit):
        values = re.findall(rf"^{key}(-?[0-9]+){unit}$", od, re.M | re.I)
        require(len(values) == 1, f"{card.name} missing or ambiguous clock data")
        return int(values[0])

    cap = int(read(hw / "power1_cap"))
    require(cap % 1_000_000 == 0 and offset("0: ", "Mhz") == 97, f"{card.name} clock or power")
    return (cap // 1_000_000, offset(r"OD_VDDGFX_OFFSET:\n", "mv"), offset(r"OD_SCLK_OFFSET:\n", "Mhz"),
            offset("1: ", "Mhz"))


def check_card(card, hw, identity, tuning):
    bdf, *expected = identity
    names = ("unique_id", "subsystem_vendor", "subsystem_device")
    require([read(card / k) for k in names] == expected, f"{bdf} GPU identity")
    require(read(hw / "name") == "amdgpu", f"{bdf} hwmon")
    labels = ("freq1", "freq2", "power1", "temp2")
    require([read(hw / f"{k}_label") for k in labels] == ["sclk", "mclk", "PPT", "junction"],
            f"{bdf} sensor labels")
    require(read(card / "power_dpm_force_performance_level") == "auto", f"{bdf} profile")
    require(read(hw / "power1_cap_default") == "300000000" and settings(card, hw) == tuning,
            f"{bdf} GPU power, clocks or voltage changed")


class Sweeps:
    """One writer publishes complete timestamped sweeps, preserving every peak."""

    def __init__(self, cards):
        self.cards = cards
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.observe, daemon=True)
        self.error = None
        self.started = time.monotonic()
        self.latest = None
        self.changed = threading.Condition()

    def observe(self):
        try:
            last = [self.started] * len(self.cards)
            peak = 0
            while not self.stop.is_set():
                start = time.monotonic()
                current = 0
                for i, (card, hw) in enumerate(self.cards):
                    names = ("freq1_input", "freq2_input", "power1_average", "temp1_input", "temp2_input", "temp3_input")
                    values = [int(read(hw / name)) for name in names]
                    busy = int(read(card / "gpu_busy_percent"))
                    end = time.monotonic()
                    require(0 <= end - last[i] <= .1, "thermal sample gap")
                    require(min(values) >= 0 and 0 <= busy <= 100, "invalid sensor")
                    require(all(0 < t < CRITICAL for t in values[-3:]), "critical or invalid temperature")
                    last[i] = end
                    current = max(current, *values[-3:])
                with self.changed:
                    peak = max(peak, current)
                    self.latest = start, peak, current
                    self.changed.notify_all()
                self.stop.wait(.01)
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()

    def check(self, after=None):
        with self.changed:
            if after is not None:
                self.changed.wait_for(
                    lambda: self.error or (self.latest and self.latest[0] >= after), timeout=.1
                )
            if self.error is not None:
                raise self.error
            latest = self.latest
        stamp, peak, current = latest or (self.started, 0, 0)
        require(0 <= time.monotonic() - stamp <= .1 and
                (after is None or (latest and stamp >= after)), "stale thermal sweep")
        return peak, current

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        require(not self.thread.is_alive(), "sensor thread timeout")
        self.check()


class Guard:
    """Hold the host reservation through native teardown and both postchecks."""

    def __init__(self, root: Path, work: Path, interrupted, *, triple: bool = False, identities=None, continuous=False, swift=False, nemochonk=False, shared_gpus=False):
        self.triple = triple
        self.scoped = identities is not None
        self.identities = identities if self.scoped else TRIPLE_CARDS if triple else CARDS
        require(not (swift and nemochonk), "select at most one family")
        require(not (swift or nemochonk) or continuous, "Swift and NemoChonk require continuous mode")
        require(not shared_gpus or nemochonk, "shared GPU mode requires NemoChonk")
        expected = 3 if nemochonk else 2 if swift else 1
        msg = ("NemoChonk requires three scoped GPUs" if nemochonk else
               "Swift requires two scoped GPUs" if swift else "continuous mode requires one scoped GPU")
        require(not continuous or (self.scoped and len(identities) == expected), msg)
        self.swift = swift
        self.nemochonk = nemochonk
        self.shared_gpus = shared_gpus
        self.continuous = continuous
        self.owners = []
        self.worker_pid = None
        self.tunings = {}
        if self.scoped:
            bdfs = ",".join(card[0] for card in identities)
            require(identities == selection(bdfs, mirror=len(identities) > 1, triple=triple), "GPU identities")
            policy = json.loads(read(root / "config/gpu-power-policy.json"))
            for identity in identities:
                bdf = identity[0]
                self.tunings[bdf] = profile(policy, identity, PCI / bdf)
        self.idle_bytes = [IDLE] * len(self.identities)
        self.root = root.resolve(strict=True)
        work = work.resolve(strict=True)
        self.stops = [p / "STOP" for p in (work, work.parent, work.parent.parent, self.root)]
        self.stops.append(self.root / "config/gpu-maintenance.json")
        self.interrupted = interrupted
        self.stack = ExitStack()
        self.started = None
        self.sweeps = None
        launcher = ["/usr/bin/python3", "-IB", str(self.root / "scripts/gpu-thermal-guard.py")]
        critical = str(CRITICAL // 1000)
        min_start_vram = "19000" if self.shared_gpus else "30000"
        limits = [
            "--start-max-junction-c", "65", "--abort-edge-c", critical, "--abort-memory-c", critical,
            "--fan-required-c", "70", "--min-fan-rpm", "300",
            "--min-start-vram-mib", min_start_vram, "--min-runtime-vram-mib", "2048",
            "--min-start-ram-mib", "32768", "--min-runtime-ram-mib", "8192",
        ]
        devices = []
        for bdf, _, vendor, device in self.identities:
            devices.extend(["--bdf", bdf, "--expected-subsystem-vendor", vendor,
                                 "--expected-subsystem-device", device,
                                 "--expected-power-cap-uw", str(self.tunings.get(bdf, STOCK)[0] * 1_000_000),
                                 "--abort-junction-c", critical])
        self.preflight = [*launcher, "check", *limits, *devices]
        self.command = [*launcher, "run", "--poll-seconds", "0.2", "--idle-poll-seconds", "0.2",
                        *limits, "--ram-bad-samples", "2", *devices, "--"]
        self.env = dict(PATH="/usr/bin:/bin", HOME=os.environ["HOME"], LC_ALL="C",
                        LD_LIBRARY_PATH="/opt/rocm-10.1.0/lib", ROCM_PATH="/opt/rocm-10.1.0",
                        ROCR_VISIBLE_DEVICES=",".join("GPU-" + c[1] for c in self.identities),
                        HSA_ENABLE_SDMA="1", HSA_USE_SVM="0", GPU_MAX_HW_QUEUES="1",
                        HSA_USERPTR_FOR_PAGED_MEM="0")
        if self.scoped:
            self.env["ENGINE_GLIMMER_BDFS"] = bdfs
        self.peak = 0
        self.free = self.ram = math.inf

    def _stop(self):
        require(not self.interrupted(), "interrupted")
        for path in self.stops:
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            raise RuntimeError(f"stop requested at {path}")

    def _idle(self, cold, *, wait=False):
        quiet = True
        if self.scoped:
            current = [IDLE + owner.verify() for owner in self.owners]
            quiet = current == self.idle_bytes
            self.idle_bytes = current
        for (card, hw), identity, idle in zip(self.cards, self.identities, self.idle_bytes, strict=True):
            check_card(card, hw, identity, self.tunings.get(card.name, STOCK))
            busy = int(read(card / "gpu_busy_percent"))
            sample = f"{card.name} busy={busy}%"
            try:
                used = int(read(card / "mem_info_vram_used"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"GPU idle check failed {sample} VRAM=unavailable") from exc
            if self.shared_gpus:
                require(abs(used - idle) <= (128 << 20), f"GPU not idle {sample} VRAM={used} bytes")
                quiet &= busy <= 5 or used > IDLE + (64 << 20)
            else:
                require(used == idle and 0 <= busy <= (5 if self.scoped and wait else 0),
                        f"GPU not idle {sample} VRAM={used} bytes")
                quiet &= busy == 0
            if cold:
                require(all(0 < int(read(hw / f"temp{i}_input")) < 65_000 for i in (1, 2, 3)),
                        "cooldown required")
        if self.scoped:
            return quiet
        renders = list((DEV / "dri").glob("render*"))
        require(renders and (DEV / "kfd").exists(), "missing device nodes")
        run("/usr/bin/fuser", DEV / "kfd", *renders, code=1)
        run("/usr/bin/pgrep", "-x", "llama-server", code=1)
        return True

    def _await_refresh(self):
        # The timer can fire between the initial state check and timer stop.
        deadline = time.monotonic() + 2
        while (status := state(SERVICE)) == "activating":
            self._stop()
            require(time.monotonic() < deadline, "telemetry refresh timeout")
            time.sleep(.05)
        require(status == "inactive" and systemctl("show", SERVICE, "-p", "Result", "--value") == "success",
                "telemetry unavailable")

    def __enter__(self):
        self._stop()
        with ExitStack() as stack:
            lock = os.open(self.root, os.O_DIRECTORY)
            stack.callback(os.close, lock)
            fcntl.flock(lock, (fcntl.LOCK_SH if self.scoped else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            if self.scoped:
                for bdf, *_ in sorted(self.identities):
                    path = LOCKS / f"localllm-gpu-{bdf}.lock"
                    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                    stack.callback(os.close, fd)
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                require(state(TIMER) == "active", "telemetry unavailable")
                self._await_refresh()
                stack.callback(restore)
                systemctl("stop", TIMER)
                require(state(TIMER) == "inactive", "telemetry active")
                self._await_refresh()
            self.cards = []
            for bdf, *_ in self.identities:
                card = PCI / bdf
                hw, = (card / "hwmon").glob("hwmon*")
                self.cards.append((card, hw))
            if self.scoped:
                self.owners = [Ownership(card, uid, DEV, shared_gpus=self.shared_gpus)
                               for (card, _), (_, uid, *_) in zip(self.cards, self.identities, strict=True)]
                self.idle_bytes = [IDLE + owner.overhead for owner in self.owners]
            consecutive = 0
            for _ in range(90):
                self._stop()
                consecutive = consecutive + 1 if self._idle(cold=True, wait=self.scoped) else 0
                time.sleep(1)
                if consecutive == 31:
                    break
            require(consecutive == 31, "sustained idle timeout")
            require(journal("-n", "1") and not journal("--since", "15 min ago", "-p", "warning"),
                    "kernel journal unavailable or recent warning")
            self.stack = stack.pop_all()
        return self

    def start(self, draft: bool, *, mirror: bool = False, long_context: bool = False):
        self._stop()
        require(self.started is None, "session already started")
        require(self.nemochonk or mirror is False or (mirror is True and draft), "mirror requires draft")
        require(self.nemochonk or not long_context or (draft and not self.triple), "long context requires one- or two-card draft")
        if self.scoped:
            require(len(self.identities) == (3 if self.triple else 2 if mirror else 1), "GPU count")
        if self.triple:
            require(self.nemochonk or mirror, "triple requires mirror")
            self.peer_limit = 6496 << 20
            self.peer_need = IDLE + 4_900_000_000
        else:
            # Additional bytes for the 26-layer wide mirror, including lookup, KV and scratch.
            extra = 2_519_928_832 if long_context and mirror else 0
            self.peer_limit = ((8448 if mirror else 1024) << 20) + extra
            self.peer_need = IDLE + (7_000_000_000 if mirror else 0) + extra
        self.draft = draft
        # Long context includes 256K KV, 260 flash records per 128-row head and 16 logits rows.
        self.extra = (4045 << 20) if long_context else 0
        self.limit = ((17736 if draft else 17104) << 20) + self.extra
        if self.swift:
            require(draft and long_context and mirror, "Swift deployment")
            self.limit = self.peer_limit = 28 << 30
            self.peer_need = IDLE + (20 << 30)
        elif self.nemochonk:
            require(long_context and self.triple, "NemoChonk deployment")
            self.limit = self.peer_limit = (30 << 30) if self.shared_gpus else (28 << 30)
            self.peer_need = IDLE + (15 << 30)
        run(*self.preflight, env=self.env)
        if not self.scoped:
            require(state(TIMER) == state(SERVICE) == "inactive", "telemetry active")
        require(self._idle(cold=True), "GPU ownership changed after admission")
        self.since = "@" + str(int(time.time()))
        self._check_journal("10 seconds ago")
        self._stop()
        self.started = self.last_check = time.monotonic()
        self.owner_check = self.started

    def elapsed(self):
        return time.monotonic() - self.started

    def _check_journal(self, since):
        messages = journal("--since", since)
        if self.scoped:
            # Restrict exceptions to unrelated container network lifecycle and Ubuntu Pro AppArmor audit events.
            ignored = (r"(?:br-[0-9a-f]+: port [0-9]+\(veth\w+\) entered (?:blocking|disabled|forwarding) state|"
                       r"(?:eth[0-9]+|veth\w+): renamed from (?:eth[0-9]+|veth\w+)|"
                       r"veth\w+: (?:entered|left) (?:allmulticast|promiscuous) mode|"
                       r"audit: type=1400 audit\([^)]+\): apparmor=\"DENIED\" .* profile=\"ubuntu_pro_\w+\".*)")
            messages = [line for line in messages.splitlines() if not re.fullmatch(ignored, line)]
        require(not messages, "kernel journal changed")

    def safety(self):
        since = "@" + str(int(time.time()) - 1)
        self._check_journal(self.since)
        if self.continuous:
            self.since = since
        self.last_check = time.monotonic()
        self._stop()
        require(self.continuous or self.elapsed() < 600, "session timeout")
        if self.sweeps:
            self.sweeps.check()

    def _record(self, peak):
        if self.peak < WARNING <= peak:
            print(f"GPU temperature warning at {peak / 1000:g} C", file=sys.stderr, flush=True)
        self.peak = max(self.peak, peak)

    def monitor(self, *, closing=False):
        self._stop()
        require(self.continuous or self.elapsed() < 600, "session timeout")
        if self.sweeps:
            self._record(self.sweeps.check()[0])
        current = 0
        self.current_free = math.inf
        limits = (self.limit,) + (self.peer_limit,) * (len(self.identities) - 1)
        for (card, hw), limit in zip(self.cards, limits, strict=True):
            for i in (1, 2, 3):
                temp = int(read(hw / f"temp{i}_input"))
                require(0 < temp < CRITICAL, "critical or invalid temperature")
                current = max(current, temp)
            used = int(read(card / "mem_info_vram_used"))
            require(0 <= used < limit, "resident limit")
            self.current_free = min(self.current_free, (int(read(card / "mem_info_vram_total")) - used) >> 20)
            self.free = min(self.free, self.current_free)
        self._record(current)
        ram, = re.findall(r"^MemAvailable:\s+(\d+) kB$", read(MEMINFO), re.M)
        self.ram = min(self.ram, int(ram) // 1024)
        require(self.free >= 2048 and self.ram >= 8192, "memory pressure")
        if self.scoped and time.monotonic() - self.owner_check >= 1:
            self._ownership(resident=self.sweeps is not None and not closing)
        if time.monotonic() - self.last_check >= 1:
            self.safety()
        return current

    def _ownership(self, *, resident=True):
        require(not resident or self.worker_pid, "missing worker identity")
        for owner in self.owners:
            owner.verify(self.worker_pid, resident=resident)
        self.owner_check = time.monotonic()

    def ready(self, draft: bool):
        if self.scoped:
            self._ownership()
        self.monitor()
        require(self.sweeps is None and draft == self.draft, "unexpected resident mode")
        primary, *peers = (int(read(card / "mem_info_vram_used")) for card, _ in self.cards)
        need = self.idle_bytes[0] + self.extra + 14_916_956_160 + (1_575_400_448 if draft else 0)
        if self.swift:
            need = self.idle_bytes[0] + (19 << 30)
        elif self.nemochonk:
            need = self.idle_bytes[0] + (16 << 30)
        require(need <= primary < self.limit and all(self.peer_need + idle - IDLE <= peer < self.peer_limit
                                                     for peer, idle in zip(peers, self.idle_bytes[1:], strict=True)),
                "model residency")
        self.safety()
        self.sweeps = Sweeps(self.cards)
        self.sweeps.thread.start()
        self.stack.callback(self.sweeps.close)

    def admit(self, wall):
        require(self.sweeps is not None, "resident session unavailable")
        deadline = time.monotonic() + 4
        while True:
            after = time.monotonic()
            self.safety()
            current = self.monitor()
            peak, fresh = self.sweeps.check(after)
            self._record(peak)
            require(time.monotonic() < deadline, "thermal admission timeout")
            if max(current, fresh) < WARNING:
                break
            time.sleep(.05)
        self._stop()
        require(all(math.isfinite(t) and t > 0 for t in wall), "permit timing")
        reserve = max(15, 2 * max(wall, default=0) + 1)
        min_free = 2048 if self.shared_gpus else 4096
        require(self.free >= min_free and self.ram >= 16384 and
                (self.continuous or self.elapsed() + reserve < 585), "release withheld")

    def __exit__(self, *exc):
        with self.stack:
            if self.started is not None:
                failures = []
                for delay in (3, 12):
                    time.sleep(delay)
                    try:
                        self._idle(cold=False)
                        self._check_journal(self.since)
                        print("Postcheck passed", file=sys.stderr, flush=True)
                    except Exception as error:
                        failures.append(error)
                if failures:
                    raise failures[0]
                self._stop()
                if self.sweeps:
                    self._record(self.sweeps.check()[0])
                print(f"Peak {self.peak / 1000} C, free VRAM {self.free} MiB, RAM {self.ram} MiB",
                      file=sys.stderr, flush=True)
