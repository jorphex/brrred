"""Static invariants guarding HIP determinism, VRAM bounds, and public-repo hygiene."""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _extract_function_body(text: str, name: str) -> str:
    """Return the brace-delimited body of a C++/HIP function by exact name."""
    match = re.search(rf"\b{re.escape(name)}\s*\(", text)
    if not match:
        raise AssertionError(f"Function {name!r} not found")
    brace = text.find("{", match.end())
    if brace == -1:
        raise AssertionError(f"Opening brace for {name!r} not found")
    depth = 0
    for idx in range(brace, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace : idx + 1]
    raise AssertionError(f"Unmatched braces in {name!r}")


class HipDeterminismInvariantsTest(unittest.TestCase):
    def test_public_repo_hygiene(self) -> None:
        """No host PCI BDFs or personal home paths in tracked repo files."""
        tracked = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True
        ).splitlines()
        bdf_re = re.compile(r"\b(?:2f|32|35):00\.[0-7]\b", re.IGNORECASE)
        home_marker = "/" + "home/" + "j"
        for rel in tracked:
            path = ROOT / rel
            if not path.is_file() or path.suffix in {".png", ".jpg", ".webp", ".gguf", ".bin"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(bdf_re.search(text), f"Host PCI BDF leaked in {rel}")
            self.assertNotIn(home_marker, text, f"Personal home path leaked in {rel}")

    def test_no_nondeterministic_atomics_in_moe_and_sparse_selectors(self) -> None:
        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        for fn in ("hy41_moe_mxfp4_down_grouped", "hy41_moe_mxfp4_down_ver"):
            with self.subTest(fn=fn):
                body = _extract_function_body(hy_kernels, fn)
                self.assertNotIn(
                    "atomicAdd", body, f"{fn} must not use FP32 atomicAdd"
                )

        # Sparse selectors may use integer atomicAdd for radix histograms only, never for
        # output emission (must use deterministic ballot/prefix-sum compaction).
        nemo_kernels = (ROOT / "src/models/nemochonk/hip/kernels.cuh").read_text(encoding="utf-8")
        for src, fn in ((hy_kernels, "hy41_idx_top511"), (nemo_kernels, "idx_select_top2048")):
            with self.subTest(fn=fn):
                body = _extract_function_body(src, fn)
                self.assertIn("__ballot(", body, f"{fn} must use deterministic ballot compaction")
                for line in body.splitlines():
                    if "atomicAdd" in line:
                        self.assertRegex(
                            line,
                            r"atomicAdd\(&(?:bins|hist)\[",
                            f"{fn} has non-histogram atomicAdd: {line.strip()!r}",
                        )

    def test_tp_rs_q8_avoids_cross_lane_scale_reread(self) -> None:
        tp_kernels = (ROOT / "src/models/nemochonk/hip/tp_kernels.cuh").read_text(encoding="utf-8")
        body = _extract_function_body(tp_kernels, "tp_rs_q8")
        self.assertNotIn(
            "red_q[blk].data.d",
            body,
            "tp_rs_q8 must reconstruct from register scale, never reread red_q[blk].data.d",
        )

    def test_nemochonk_lora_syncs_stack_h2d_upload(self) -> None:
        lora = (ROOT / "src/models/nemochonk/hip/lora.hpp").read_text(encoding="utf-8")
        body = _extract_function_body(lora, "load_pair")
        b_upload = body.find("pair->b.upload")
        self.assertNotEqual(b_upload, -1, "Expected pair->b.upload in load_pair")
        self.assertIn(
            "s.sync()",
            body[b_upload:],
            "load_pair must sync stream before host stack buffers go out of scope",
        )

    def test_hy41_smem_reuse_has_syncthreads_after_smem0_reads(self) -> None:
        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        for fn in ("hy41_engram_gate_add", "hy41_hc_head_norm"):
            with self.subTest(fn=fn):
                body = _extract_function_body(hy_kernels, fn)
                lines = body.splitlines()
                for idx, line in enumerate(lines):
                    if "smem[0]" not in line or "smem[0] =" in line:
                        continue
                    # If any later line writes to smem[, there must be a __syncthreads() before it.
                    for nxt in lines[idx + 1 :]:
                        if "__syncthreads()" in nxt:
                            break
                        if re.search(r"\bsmem\[[^\]]+\]\s*=", nxt):
                            self.fail(
                                f"{fn}: missing __syncthreads() between smem[0] read "
                                f"({line.strip()!r}) and smem write ({nxt.strip()!r})"
                            )

    def test_hy41_event_ring_and_vram_tile_cap(self) -> None:
        tp = (ROOT / "src/models/hy41/tp_engine.hpp").read_text(encoding="utf-8")
        ev_match = re.search(r"kArEvents\s*=\s*(\d+)", tp)
        self.assertIsNotNone(ev_match, "kArEvents constant missing in hy41/tp_engine.hpp")
        assert ev_match is not None
        self.assertGreaterEqual(int(ev_match.group(1)), 128)

        tile_match = re.search(r"kMaxTile\s*=\s*(\d+)", tp)
        self.assertIsNotNone(tile_match, "kMaxTile constant missing in hy41/tp_engine.hpp")
        assert tile_match is not None
        self.assertLessEqual(int(tile_match.group(1)), 1024)

    def test_hip_targets_disable_fp_contraction(self) -> None:
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        for target in (
            "engine-swift-target",
            "engine-nemochonk-target",
            "engine-qwen3-embed",
            "engine-hy41-target",
        ):
            with self.subTest(target=target):
                self.assertRegex(
                    cmake,
                    rf"target_compile_options\(\s*{re.escape(target)}\b[^\n]*-ffp-contract=off",
                )
        self.assertRegex(
            cmake,
            r"target_compile_options\(\s*\$\{model\}\s+[^\n]*-ffp-contract=off",
        )

    def test_supervisor_shebang_glimmer_pair_and_mxfp8_clamp(self) -> None:
        sup = (ROOT / "src/supervisor.py").read_text(encoding="utf-8")
        first_line = sup.splitlines()[0]
        self.assertEqual(first_line, "#!/usr/bin/env -S python3 -B")

        serve = (ROOT / "src/serve.py").read_text(encoding="utf-8")
        self.assertIn('"engine-glimmer-long"', serve)

        for rel in ("benchmarks/glimmer-pair.hip", "benchmarks/glimmer-resident.hpp"):
            self.assertTrue((ROOT / rel).is_file(), f"Required by engine-glimmer-long: {rel}")
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertRegex(cmake, r"benchmarks/glimmer-pair\.hip[^\n]*-fno-offload-lto")

        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        self.assertIn("if (e < 113) e = 113;", hy_kernels)


if __name__ == "__main__":
    unittest.main()
