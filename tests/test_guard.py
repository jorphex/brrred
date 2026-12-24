"""Exercise the operator guard entirely against synthetic sensor and service data."""

import io
import json
import mmap
import os
import subprocess
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from src.hip import guard, ownership


class ClientTest(unittest.TestCase):
    @unittest.skipUnless(Path("/usr/bin/fuser").is_file(), "requires host fuser")
    def test_mapped_file(self):
        with tempfile.NamedTemporaryFile() as f:
            f.truncate(4096)
            with mmap.mmap(f.fileno(), 4096):
                self.assertEqual(ownership.clients(Path(f.name)), {os.getpid()})

    def test_device_labels(self):
        for name in ("/dev/dri/card2", "/dev/dri/renderD130"):
            result = subprocess.CompletedProcess([], 0, " 12 13", f"{name + ':':20}m\n")
            with patch.object(subprocess, "run", return_value=result):
                self.assertEqual(ownership.clients(Path(name)), {12, 13})

    def test_bad_client_report(self):
        for pids, report in ((" 12", "/dev/foo:m\nerror"), (" 12", "/dev/foo:x"),
                             (" 12", "/dev/foo:mm"), (" -1", "/dev/foo:"), ("", "/dev/foo:m")):
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, pids, report)):
                with self.assertRaises(RuntimeError):
                    ownership.clients(Path("/dev/foo"))


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.work = self.root / "sessions/run"
        self.work.mkdir(parents=True)
        (self.root / "dri").mkdir()
        (self.root / "dri/renderD128").touch()
        (self.root / "kfd").touch()
        self.mem = self.root / "meminfo"
        self.mem.write_text("MemAvailable: 33554432 kB\n")
        self.enterContext(patch.multiple(guard, PCI=self.root, DEV=self.root, MEMINFO=self.mem))
        self.enterContext(patch.object(subprocess, "run", side_effect=self.run_command))
        self.sleep = self.enterContext(patch.object(time, "sleep"))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.timer = "active"
        self.service = "inactive"
        self.result = "success"
        self.clients = False
        self.messages = ""
        self.interrupt = False
        for bdf, uid, vendor, device in guard.TRIPLE_CARDS:
            card = self.root / bdf
            hw = card / "hwmon/hwmon1"
            hw.mkdir(parents=True)
            for k, v in dict(
                unique_id=uid, subsystem_vendor=vendor, subsystem_device=device,
                power_dpm_force_performance_level="auto", gpu_busy_percent=0,
                mem_info_vram_used=guard.IDLE, mem_info_vram_total=32768 << 20,
                pp_od_clk_voltage="OD_SCLK_OFFSET:\n0Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1259MHz\nOD_VDDGFX_OFFSET:\n0mV",
            ).items():
                (card / k).write_text(str(v))
            for k, v in dict(
                name="amdgpu", power1_cap=300000000, power1_cap_default=300000000,
                freq1_label="sclk", freq2_label="mclk", power1_label="PPT", temp2_label="junction",
                freq1_input=1, freq2_input=1, power1_average=1, temp1_input=36000,
                temp2_input=39000, temp3_input=37000,
            ).items():
                (hw / k).write_text(str(v))
        self.primary = self.root / guard.CARDS[0][0]
        self.used = self.primary / "mem_info_vram_used"
        self.peer = self.root / guard.CARDS[1][0] / "hwmon/hwmon1"

    def run_command(self, args, **kwargs):
        rc, output = 0, ""
        exe = Path(args[0]).name
        if exe == "systemctl":
            action, unit = args[2:4]
            if action in ("start", "stop"):
                self.assertEqual(unit, guard.TIMER)
                self.timer = "active" if action == "start" else "inactive"
            elif "Result" in args:
                output = self.result
            else:
                output = self.timer if unit == guard.TIMER else self.service
        elif exe == "journalctl":
            output = "boot" if "-n" in args else self.messages
        elif exe in ("pgrep", "fuser"):
            rc = 0 if self.clients and exe == "fuser" else 1
        else:
            self.assertEqual(args[:4], ("/usr/bin/python3", "-IB",
                             str(self.root / "scripts/gpu-thermal-guard.py"), "check"))
            self.assertNotIn("LOCALLLM_MEMINFO", kwargs["env"])
            self.assertNotIn("AMDGPU_SYSFS_ROOT", kwargs["env"])
        return subprocess.CompletedProcess(args, rc, output, "")

    def session(self, *, triple=False):
        return guard.Guard(self.root, self.work, lambda: self.interrupt, triple=triple)

    def scoped(self, *, continuous=False):
        bdf, uid, vendor, device = guard.CARDS[1]
        mock = self.enterContext(patch.object(guard, "Ownership"))
        mock.return_value.overhead = mock.return_value.verify.return_value = 0
        self.enterContext(patch.object(guard, "LOCKS", self.root))
        (self.root / "config").mkdir()
        (self.root / "config/gpu-power-policy.json").write_text(json.dumps({
            "schema_version": 1, "cards": [dict(bdf=bdf, unique_id=uid, subsystem_vendor=vendor,
                subsystem_device=device, power_w=260, core_mhz=0, voltage_mv=-60, memory_mhz=1350)]}))
        return lambda: guard.Guard(self.root, self.work, lambda: False, identities=(guard.CARDS[1],), continuous=continuous)

    def test_continuous_safety_after_old_deadline(self):
        with self.assertRaisesRegex(RuntimeError, "one scoped GPU"):
            guard.Guard(self.root, self.work, lambda: False, continuous=True)
        with self.scoped(continuous=True)() as g:
            g.start(True, long_context=True)
            g.started -= 1000
            g.worker_pid = 13
            used = self.peer.parent.parent / "mem_info_vram_used"
            used.write_text(str(21000 << 20))
            try:
                g.ready(True)
                g.admit(())
                self.messages = "amdgpu: GPU reset"
                with self.assertRaisesRegex(RuntimeError, "journal"):
                    g.admit(())
                self.messages = ""
                self.mem.write_text("MemAvailable: 8191000 kB")
                with self.assertRaisesRegex(RuntimeError, "pressure"):
                    g.monitor()
            finally:
                used.write_text(str(guard.IDLE))

    def test_swift_continuous_residency(self):
        self.scoped()
        policy = self.root / "config/gpu-power-policy.json"
        rows = json.loads(policy.read_text())
        bdf, uid, vendor, device = guard.CARDS[0]
        rows["cards"].append(dict(bdf=bdf, unique_id=uid, subsystem_vendor=vendor,
            subsystem_device=device, power_w=300, core_mhz=0, voltage_mv=0, memory_mhz=1259))
        policy.write_text(json.dumps(rows))
        with self.assertRaisesRegex(RuntimeError, "two scoped GPUs"):
            guard.Guard(self.root, self.work, lambda: False, identities=guard.CARDS[:1], continuous=True, swift=True)
        with guard.Guard(self.root, self.work, lambda: False, identities=guard.CARDS, continuous=True, swift=True) as g:
            g.start(True, mirror=True, long_context=True)
            g.worker_pid = 13
            peer = self.peer.parent.parent / "mem_info_vram_used"
            self.used.write_text(str(23 << 30))
            try:
                with self.assertRaisesRegex(RuntimeError, "residency"):
                    g.ready(True)
                peer.write_text(str(22 << 30))
                g.ready(True)
                g.admit(())
                self.assertEqual(g.current_free, 9 << 10)
                peer.write_text(str(28 << 30))
                with self.assertRaisesRegex(RuntimeError, "resident limit"):
                    g.monitor()
            finally:
                for path in (self.used, peer):
                    path.write_text(str(guard.IDLE))

    def test_verified_passive_change_restarts_idle_count(self):
        create = self.scoped()
        card = self.peer.parent.parent
        busy = card / "gpu_busy_percent"
        used = card / "mem_info_vram_used"

        def activity(_):
            if self.sleep.call_count == 5:
                guard.Ownership.return_value.verify.return_value = 20480
                used.write_text(str(guard.IDLE + 20480))
                busy.write_text("5")
            else:
                busy.write_text("0")

        self.sleep.side_effect = activity
        with create() as g:
            self.assertEqual(self.sleep.call_count, 37)
            for load, delta, wait in ((6, 20480, True), (1, 20480, False), (3, 24576, True)):
                busy.write_text(str(load))
                used.write_text(str(guard.IDLE + delta))
                with self.assertRaisesRegex(RuntimeError, "GPU not idle"):
                    g._idle(cold=True, wait=wait)

    def test_scoped_lock_idle_and_policy(self):
        create = self.scoped()
        self.clients = True
        self.used.write_text(str(22 << 30))
        self.assertEqual(create().preflight[-3], "300000000")
        (self.peer / "power1_cap").write_text("260000000")
        with self.assertRaisesRegex(RuntimeError, "power"), create():
            self.fail()
        card = self.peer.parent.parent
        od = card / "pp_od_clk_voltage"
        od.write_text(od.read_text().replace("0mV", "-60mV").replace("1259MHz", "1350MHz"))
        busy = card / "gpu_busy_percent"
        busy.write_text("4")
        self.sleep.side_effect = lambda _: busy.write_text("0")
        with patch.object(guard, "systemctl", side_effect=AssertionError), create() as g:
            self.assertEqual(self.sleep.call_count, 32)
            self.assertEqual(g.env["ROCR_VISIBLE_DEVICES"], "GPU-" + guard.CARDS[1][1])
            self.assertEqual(g.env["ENGINE_GLIMMER_BDFS"], guard.CARDS[1][0])
            self.assertEqual(g.preflight[-3], "260000000")
            with self.assertRaises(BlockingIOError), create():
                self.fail()
            with self.assertRaisesRegex(RuntimeError, "GPU count"):
                g.start(True, mirror=True)
            g.start(True, long_context=True)
            g.worker_pid = 13
            g.owner_check = 0
            g.monitor()
            g.owners[0].verify.assert_called_with(13, resident=False)
            g.sweeps = Mock()
            g.sweeps.check.return_value = (39000, 39000)
            g.owner_check = 0
            g.monitor()
            g.owners[0].verify.assert_called_with(13, resident=True)
            g.owner_check = 0
            g.monitor(closing=True)
            g.owners[0].verify.assert_called_with(13, resident=False)
            g.sweeps = None
            self.messages = "br-231b88bc45d7: port 6(vethc15de58) entered forwarding state"
            g.safety()
            for msg in ("amdgpu: GPU reset", "kfd: VM fault", "unexpected", "ring gfx timeout"):
                self.messages += "\n" + msg
                with self.assertRaisesRegex(RuntimeError, "journal"):
                    g.safety()
            self.messages = ""
        self.assertEqual(self.timer, "active")

    def test_passive_discovery_is_not_compute(self):
        bdf, uid, *_ = guard.CARDS[1]
        card = self.root / bdf
        (card / "drm/renderD128").mkdir(parents=True)
        (card / "drm/card2").mkdir()
        topo = self.root / "topology/nodes/0"
        topo.mkdir(parents=True)
        (topo / "properties").write_text(f"drm_render_minor 128\nunique_id {int(uid,16)}")
        (topo / "gpu_id").write_text("6928")
        proc = self.root / "proc/12"
        for name in ("fd", "fdinfo", "queues/0"):
            (proc / name).mkdir(parents=True)
        (proc / "queues/0/gpuid").write_text("34362")
        (proc / "vram_6928").write_text("0")
        (proc / "llama-server").touch()
        (proc / "exe").symlink_to(proc / "llama-server")
        (proc / "stat").write_text("12 (llama-server) " + "1 " * 20)
        (proc / "cgroup").write_text("0::/app.slice/localllm-embedding-stock.service")
        info = (f"drm-driver: amdgpu\ndrm-client-id: 42\ndrm-pdev: {bdf}\n"
                "drm-total-vram: 12 KiB\ndrm-total-gtt: 2 MiB\ndrm-total-doorbell: 0\n")
        for fd in ("3", "4"):
            (proc / "fd" / fd).symlink_to(self.root / "dri/renderD128")
            (proc / "fdinfo" / fd).write_text(info)
        pids = {12}
        primary = set()
        with patch.multiple(ownership, PROC=self.root / "proc", KFD=self.root), \
                patch.object(ownership, "clients", side_effect=lambda n: primary if n.name == "card2" else pids):
            owner = ownership.Ownership(card, uid, self.root)
            self.assertEqual(owner.verify(), 12 * 1024)
            for path, value in (("queues/0/gpuid", "6928"), ("vram_6928", "1024"),
                                ("fdinfo/3", info + "drm-engine-compute: 20 ns"),
                                ("fdinfo/3", info.replace("12 KiB", "1 MiB")),
                                ("cgroup", "0::/untrusted.service"), ("stat", "12 (pid) " + "2 " * 20)):
                with self.subTest(path=path):
                    f = proc / path
                    old = f.read_text()
                    f.write_text(value)
                    with self.assertRaises(RuntimeError):
                        owner.verify()
                    f.write_text(old)
            with self.assertRaisesRegex(ownership.WorkerLost, "missing"):
                owner.verify(13)
            (proc / "vram_6928").write_text("1024")
            with self.assertRaisesRegex(RuntimeError, "competing"):
                owner.verify(13)
            (proc / "vram_6928").write_text("0")
            pids.clear()
            with self.assertRaisesRegex(RuntimeError, "change"):
                owner.verify(13)
            pids.add(12)
            owner.verify(13, resident=False)
            primary.add(15)
            with self.assertRaisesRegex(RuntimeError, "primary"):
                owner.verify(13, resident=False)
            primary.clear()
            pids.add(13)
            owner.verify(13)
            pids.clear()
            with self.assertRaisesRegex(RuntimeError, "change"):
                owner.verify()

    def test_idle_failure_records_original_readings(self):
        card = self.root / guard.CARDS[1][0]
        for busy, used in ((1, guard.IDLE), (6, guard.IDLE), (0, guard.IDLE + 4096)):
            (card / "gpu_busy_percent").write_text(str(busy))
            (card / "mem_info_vram_used").write_text(str(used))
            with self.assertRaises(RuntimeError) as failure, self.session():
                self.fail()
            self.assertEqual(str(failure.exception), f"GPU not idle {card.name} busy={busy}% VRAM={used} bytes")
            self.assertEqual(self.timer, "active")

        (card / "gpu_busy_percent").write_text("6")
        (card / "mem_info_vram_used").unlink()
        with self.assertRaisesRegex(RuntimeError, "busy=6% VRAM=unavailable"), self.session():
            self.fail()
        self.assertEqual(self.timer, "active")

    def test_refresh_during_reservation(self):
        self.service = "activating"

        def finish_refresh(_):
            self.service = "inactive"

        self.sleep.side_effect = finish_refresh
        with self.session():
            self.assertEqual(self.timer, "inactive")
            self.assertEqual(sum(c.args == (1,) for c in self.sleep.call_args_list), 31)
        self.assertEqual(self.timer, "active")

    def test_failed_refresh_during_timer_stop(self):
        def command(args, **kwargs):
            result = self.run_command(args, **kwargs)
            if "stop" in args:
                self.service = "activating"
            return result

        def finish_refresh(_):
            self.service, self.result = "inactive", "exit-code"

        self.sleep.side_effect = finish_refresh
        with patch.object(subprocess, "run", side_effect=command), self.assertRaisesRegex(RuntimeError, "telemetry"):
            with self.session():
                self.fail()
        self.assertEqual(self.result, "exit-code")
        self.assertEqual(self.timer, "active")

    def test_stalled_refresh(self):
        self.service = "activating"
        with patch.object(time, "monotonic", side_effect=[0, 30]), self.assertRaisesRegex(RuntimeError, "telemetry"):
            with self.session():
                self.fail()
        self.assertEqual(self.timer, "active")

    def test_permits_and_cleanup(self):
        with self.session() as g:
            self.assertEqual(self.timer, "inactive")
            self.assertEqual(self.sleep.call_count, 31)
            with self.assertRaises(BlockingIOError), self.session():
                self.fail()
            g.start(True)
            self.used.write_text(str((17736 << 20) - 1))
            g.monitor()
            self.used.write_text(str(17736 << 20))
            with self.assertRaisesRegex(RuntimeError, "resident limit"):
                g.ready(True)
            self.used.write_text(str(guard.IDLE + 14916956160 + 1575400448))
            try:
                g.ready(True)
                g.admit([])
                g.admit([.1])
                self.assertEqual(self.sleep.call_count, 31)
                self.assertEqual(g.peak, 39000)
                with patch.object(g, "elapsed", return_value=570), self.assertRaisesRegex(RuntimeError, "withheld"):
                    g.admit([.1])
                sensor = self.peer / "temp1_input"
                with redirect_stderr(io.StringIO()) as errors:
                    cool = self.peer / "cool"
                    for temp in (80000, 90000, 104999):
                        cool.write_text(str(temp))
                        cool.replace(sensor)
                        g.admit([.1])
                    self.assertFalse(errors.getvalue())
                    cool.write_text("105000")
                    cool.replace(sensor)
                    cool.write_text("69000")

                    def recover(delay):
                        if delay < 1 and cool.exists():
                            cool.replace(sensor)

                    self.sleep.side_effect = recover
                    g.admit([.1])
                    self.assertFalse(cool.exists())
                    self.assertIn("105", errors.getvalue())
                    self.assertEqual(g.peak, 105000)
                    g.admit([.1])
                    self.assertEqual(errors.getvalue().count("warning"), 1)
            finally:
                self.used.write_text(str(guard.IDLE))
        self.assertEqual([c.args for c in self.sleep.call_args_list if c.args[0] >= 1], [(1,)] * 31 + [(3,), (12,)])
        self.assertEqual(self.timer, "active")

    def test_mirror_residency(self):
        peer = self.peer.parents[1] / "mem_info_vram_used"
        with self.session() as g:
            with self.assertRaisesRegex(RuntimeError, "draft"):
                g.start(False, mirror=True)
        for mirror, wide in ((False, False), (True, False), (True, True)):
            with self.session() as g:
                g.start(True, mirror=mirror, long_context=wide)
                try:
                    extra = 10_267_975_940 - 7_748_047_108 if wide else 0
                    cap = ((8448 if mirror else 1024) << 20) + extra
                    primary = 4045 << 20 if wide else 0
                    self.used.write_text(str(guard.IDLE + 14_916_956_160 + 1_575_400_448 + primary))
                    minimum = guard.IDLE + (7_000_000_000 if mirror else 0) + extra
                    peer.write_text(str(minimum - 1))
                    with self.assertRaisesRegex(RuntimeError, "residency"):
                        g.ready(True)
                    peer.write_text(str(cap))
                    with self.assertRaisesRegex(RuntimeError, "resident limit"):
                        g.ready(True)
                    peer.write_text(str(minimum))
                    g.ready(True)
                    peer.write_text(str(cap - 1))
                    g.admit([])
                finally:
                    self.used.write_text(str(guard.IDLE))
                    peer.write_text(str(guard.IDLE))

    def test_triple_profile(self):
        with self.session(triple=True) as g:
            bdfs = ["0000:01:00.0", "0000:02:00.0", "0000:03:00.0"]
            self.assertEqual([card.name for card, _ in g.cards], bdfs)
            self.assertEqual(g.env["ROCR_VISIBLE_DEVICES"],
                             "GPU-0000000000000001,GPU-0000000000000002,GPU-0000000000000003")
            for command in (g.preflight, g.command):
                self.assertEqual([command[i+1] for i, arg in enumerate(command) if arg == "--bdf"], bdfs)
                self.assertEqual([command[i+1] for i, arg in enumerate(command) if arg == "--abort-junction-c"],
                                 ["108"] * 3)
            with self.assertRaisesRegex(RuntimeError, "mirror"):
                g.start(True)
            with self.assertRaisesRegex(RuntimeError, "draft"):
                g.start(False, mirror=True)
            with self.assertRaisesRegex(RuntimeError, "one- or two-card draft"):
                g.start(True, mirror=True, long_context=True)
            g.start(True, mirror=True)
            minimum, cap = guard.IDLE + 4_900_000_000, 6496 << 20
            peers = [card / "mem_info_vram_used" for card, _ in g.cards[1:]]
            try:
                self.used.write_text(str(guard.IDLE + 14_916_956_160 + 1_575_400_448))
                for peer in peers:
                    peer.write_text(str(minimum))
                for peer in peers:
                    peer.write_text(str(minimum - 1))
                    with self.assertRaisesRegex(RuntimeError, "residency"):
                        g.ready(True)
                    peer.write_text(str(cap))
                    with self.assertRaisesRegex(RuntimeError, "resident limit"):
                        g.ready(True)
                    peer.write_text(str(minimum))
                g.ready(True)
                for peer in peers:
                    peer.write_text(str(cap))
                    with self.assertRaisesRegex(RuntimeError, "resident limit"):
                        g.admit([])
                    peer.write_text(str(cap - 1))
                g.admit([])
            finally:
                for used in (self.used, *peers):
                    used.write_text(str(guard.IDLE))
        self.assertEqual(self.timer, "active")

    def test_triple_idle_and_temperature(self):
        used = self.root / "0000:02:00.0/mem_info_vram_used"
        used.write_text(str(guard.IDLE + 1))
        with self.assertRaisesRegex(RuntimeError, "GPU not idle 0000:02"), self.session(triple=True):
            self.fail()
        used.write_text(str(guard.IDLE))
        with self.assertRaisesRegex(RuntimeError, "GPU not idle 0000:02"), self.session(triple=True) as g:
            g.start(True, mirror=True)
            for _, hw in g.cards:
                sensor = hw / "temp2_input"
                sensor.write_text("108000")
                with self.assertRaisesRegex(RuntimeError, "temperature"):
                    g.monitor()
                sweep = guard.Sweeps(g.cards)
                sweep.thread.start()
                sweep.thread.join(timeout=1)
                with self.assertRaisesRegex(RuntimeError, "temperature"):
                    sweep.close()
                sensor.write_text("39000")
            used.write_text(str(guard.IDLE - 1))
        self.assertEqual([c.args for c in self.sleep.call_args_list[-2:]], [(3,), (12,)])
        self.assertEqual(self.timer, "active")

    def test_fail_closed_and_restore(self):
        for file, bad in ((self.primary / "unique_id", "other"),
                          (self.peer / "power1_cap", "260000000"),
                          (self.peer / "temp3_input", "65000"),
                          (self.primary / "pp_od_clk_voltage", "OD_SCLK_OFFSET:\n1Mhz")):
            with self.subTest(file=file):
                original = file.read_text()
                file.write_text(bad)
                with self.assertRaises(RuntimeError), self.session():
                    self.fail()
                file.write_text(original)
                self.assertEqual(self.timer, "active")
        self.clients = True
        with self.assertRaisesRegex(RuntimeError, "fuser"), self.session():
            self.fail()
        self.assertEqual(self.timer, "active")

    def test_fault_does_not_skip_second_postcheck(self):
        with self.assertRaisesRegex(RuntimeError, "journal"), self.session() as g:
            g.start(False)
            self.messages = "fault"
            g.safety()
        self.assertEqual([c.args for c in self.sleep.call_args_list[-2:]], [(3,), (12,)])
        self.assertEqual(self.timer, "active")

    def test_long_context_residency(self):
        with self.session() as g:
            with self.assertRaisesRegex(RuntimeError, "one- or two-card draft"):
                g.start(False, long_context=True)
            g.start(True, long_context=True)
            minimum = guard.IDLE + 14_916_956_160 + 1_575_400_448 + (4045 << 20)
            try:
                self.used.write_text(str(21781 << 20))
                with self.assertRaisesRegex(RuntimeError, "resident limit"):
                    g.ready(True)
                self.used.write_text(str(minimum - 1))
                with self.assertRaisesRegex(RuntimeError, "residency"):
                    g.ready(True)
                self.used.write_text(str(minimum))
                g.ready(True)
                g.admit([])
            finally:
                self.used.write_text(str(guard.IDLE))

    def test_target_placement_stop_and_timeout(self):
        with self.session() as g:
            g.start(False)
            self.used.write_text(str((17104 << 20) - 1))
            g.monitor()
            self.used.write_text(str(17104 << 20))
            with self.assertRaisesRegex(RuntimeError, "resident limit"):
                g.ready(False)
            self.used.write_text(str(guard.IDLE))
            with self.assertRaisesRegex(RuntimeError, "residency"):
                g.ready(False)
            self.mem.write_text("MemAvailable: 16777215 kB\n")
            self.used.write_text(str(guard.IDLE + 14916956160))
            g.ready(False)
            with self.assertRaisesRegex(RuntimeError, "withheld"):
                g.admit([])
            self.used.write_text(str(guard.IDLE))
            with patch.object(g, "elapsed", return_value=600), self.assertRaisesRegex(RuntimeError, "timeout"):
                g.monitor()
            self.interrupt = True
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                g.monitor()
            self.interrupt = False
            stop = self.work.parent / "STOP"
            stop.symlink_to("missing")
            with self.assertRaisesRegex(RuntimeError, "stop requested"):
                g.monitor()
            stop.unlink()

    def test_hot_sweep_keeps_permit_closed(self):
        g = self.session()
        g.sweeps = Mock()
        g.sweeps.check.return_value = (105000, 105000)
        g.monitor = Mock(return_value=70000)
        g.safety = Mock()
        with patch.object(time, "monotonic", side_effect=[1, 1, 1, 5, 5]):
            with self.assertRaisesRegex(RuntimeError, "thermal admission timeout"):
                g.admit([])
        self.assertEqual(g.monitor.call_count, 2)

    def test_critical_temperature(self):
        with self.session() as g:
            for command in (g.preflight, g.command):
                for name in ("edge", "junction", "memory"):
                    values = [command[i+1] for i, arg in enumerate(command) if arg == f"--abort-{name}-c"]
                    self.assertEqual(values, ["108"] * (2 if name == "junction" else 1))
            g.start(False)
            for i in (1, 2, 3):
                sensor = self.peer / f"temp{i}_input"
                sensor.write_text("107999")
                g.monitor()
                sensor.write_text("108000")
                with self.assertRaisesRegex(RuntimeError, "temperature"):
                    g.monitor()
                sweep = guard.Sweeps(g.cards)
                sweep.thread.start()
                sweep.thread.join(timeout=1)
                with self.assertRaisesRegex(RuntimeError, "temperature"):
                    sweep.close()
                sensor.write_text("39000")

    def test_cumulative_peak(self):
        (self.peer / "temp2_input").write_text("80000")
        g = self.session()
        cards = [(self.primary, self.primary / "hwmon/hwmon1"), (self.peer.parents[1], self.peer)]
        g.sweeps = guard.Sweeps(cards)
        g.sweeps.thread.start()
        try:
            self.assertEqual(g.sweeps.check(time.monotonic()), (80000, 80000))
            (self.peer / "cool").write_text("39000")
            (self.peer / "cool").replace(self.peer / "temp2_input")
            self.assertEqual(g.sweeps.check(time.monotonic()), (80000, 39000))
        finally:
            g.sweeps.close()

    def test_stale_and_missing_sweep(self):
        sweeps = guard.Sweeps([])
        with self.assertRaisesRegex(RuntimeError, "stale"):
            sweeps.check(time.monotonic())
        sweeps.latest = time.monotonic() - .101, 50000, 50000
        with self.assertRaisesRegex(RuntimeError, "stale"):
            sweeps.check(sweeps.latest[0])
