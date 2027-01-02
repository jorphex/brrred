import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import supervisor


class PortableSupervisorTest(unittest.TestCase):
    def test_resolve_gpus_from_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            for bdf, uid in (("0000:01:00.0", "aaaa1111"), ("0000:02:00.0", "bbbb2222")):
                card = pci / bdf
                (card / "hwmon" / "hwmon0").mkdir(parents=True)
                (card / "unique_id").write_text(uid + "\n")
            with patch.object(supervisor, "PCI", pci):
                bdfs, visible, cards = supervisor.resolve_gpus("0000:01:00.0,0000:02:00.0", 2)
                self.assertEqual(bdfs, ["0000:01:00.0", "0000:02:00.0"])
                self.assertEqual(visible, ["GPU-aaaa1111", "GPU-bbbb2222"])
                self.assertEqual(len(cards), 2)
                with self.assertRaises(RuntimeError):
                    supervisor.resolve_gpus("0000:01:00.0", 2)
                with self.assertRaises(RuntimeError):
                    supervisor.resolve_gpus("bad-bdf,0000:02:00.0", 2)

    def test_thermal_monitor_sample_and_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "0000:01:00.0"
            hw = card / "hwmon" / "hwmon0"
            hw.mkdir(parents=True)
            (hw / "temp1_input").write_text("50000\n")
            (hw / "temp2_input").write_text("62000\n")
            (card / "mem_info_vram_total").write_text(str(32 << 30) + "\n")
            (card / "mem_info_vram_used").write_text(str(20 << 30) + "\n")

            mon = supervisor.ThermalMonitor([(card, hw)])
            mon._sample()
            self.assertAlmostEqual(mon.temp_c, 62.0)
            self.assertEqual(mon.free_vram_mib, 12 * 1024)
            self.assertEqual(mon.poll_interval(), supervisor.ThermalMonitor.WARM_POLL_S)

            with mon.busy():
                self.assertEqual(mon.poll_interval(), supervisor.ThermalMonitor.ACTIVE_POLL_S)

            (hw / "temp2_input").write_text("42000\n")
            mon._sample()
            self.assertEqual(mon.poll_interval(), supervisor.ThermalMonitor.IDLE_POLL_S)

            (hw / "temp2_input").write_text("92000\n")
            mon._sample()
            self.assertEqual(mon.poll_interval(), supervisor.ThermalMonitor.HOT_POLL_S)
            with mon.busy():
                self.assertEqual(mon.poll_interval(), supervisor.ThermalMonitor.HOT_POLL_S)

            (hw / "temp2_input").write_text("109000\n")
            with self.assertRaisesRegex(RuntimeError, "critical GPU temperature"):
                mon._sample()

    def test_discover_amd_gpus_from_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci = Path(tmp)
            for bdf, vendor, uid in (
                ("0000:05:00.0", "0x1002", "cccc3333"),
                ("0000:01:00.0", "0x1002", "aaaa1111"),
                ("0000:02:00.0", "0x10de", "ignored"),
                ("0000:03:00.0", "0x1002", "bbbb2222"),
            ):
                card = pci / bdf
                (card / "hwmon" / "hwmon0").mkdir(parents=True)
                (card / "vendor").write_text(vendor + "\n")
                (card / "unique_id").write_text(uid + "\n")
            with patch.object(supervisor, "PCI", pci):
                self.assertEqual(supervisor.discover_amd_gpus(1), "0000:01:00.0")
                self.assertEqual(supervisor.discover_amd_gpus(3), "0000:01:00.0,0000:03:00.0,0000:05:00.0")
                with self.assertRaisesRegex(ValueError, "found 3 AMD GPU"):
                    supervisor.discover_amd_gpus(4)

    def test_serve_cli_smart_defaults_and_host(self):
        from src import serve

        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "engine-nemochonk-target"
            fake_bin.write_text("#!/bin/sh\n")
            fake_bin.chmod(0o700)
            fake_model = Path(tmp) / "model.gguf"
            fake_model.touch()
            with (
                patch.dict(serve.DEFAULT_BINARIES, {"nemochonk": fake_bin}),
                patch("src.serve.discover_amd_gpus", return_value="0000:01:00.0,0000:02:00.0,0000:03:00.0") as disc,
                patch("src.serve.SupervisedModel") as sup_model,
                patch("src.serve.uvicorn.run") as run,
            ):
                serve.main(["nemochonk", str(fake_model), "--no-auth", "--host", "0.0.0.0", "--port", "8099", "--warm"])
            disc.assert_called_once_with(3)
            _, kwargs = sup_model.call_args
            self.assertTrue(kwargs["production"])
            self.assertEqual(kwargs["gpus"], "0000:01:00.0,0000:02:00.0,0000:03:00.0")
            self.assertEqual(run.call_args.kwargs["host"], "0.0.0.0")
            self.assertEqual(run.call_args.kwargs["port"], 8099)


if __name__ == "__main__":
    unittest.main()
