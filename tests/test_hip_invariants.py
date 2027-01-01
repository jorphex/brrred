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
        for fn in ("hy41_engram_compute_gates2", "hy41_engram_compute_basev", "hy41_hc_head_norm"):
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

    def test_hy41_dfly_top_g_and_thread_safety_invariants(self) -> None:
        tp = (ROOT / "src/models/hy41/tp_engine.hpp").read_text(encoding="utf-8")
        target = (ROOT / "benchmarks/hy41-target.hip").read_text(encoding="utf-8")

        # 1. Prefill must never overwrite valid dfly_top_g with stale dfly_top_g_ver.
        fwd_body = _extract_function_body(tp, "int32_t forward_tile_with_engram")
        self.assertNotIn(
            "dfly_top_g_ver",
            fwd_body,
            "forward_tile_with_engram must not read dfly_top_g_ver (overwrites prefill dfly_top_g)",
        )

        # 2. Decode & speculative commit must gate dfly_top_g_ver -> dfly_top_g on >= 2048
        #    (below 2048, idx_top_g is unwritten and aliases mlp_g FP32 scratch).
        dec_body = _extract_function_body(tp, "int32_t decode_step")
        self.assertIn("pos0 >= 2048", dec_body, "decode_step must gate dfly_top_g copy on pos0 >= 2048")
        spec_body = _extract_function_body(tp, "int32_t speculative_step")
        self.assertIn("(a + n_acc) >= 2048", spec_body, "speculative_step must gate dfly_top_g copy on >= 2048")

        # 3. Background std::threads must have RAII join/detach guards so exceptions
        #    cannot trigger std::terminate() and swallow e.what().
        for fn in ("int32_t prefill", "int32_t prefill_with_images"):
            with self.subTest(fn=fn):
                body = _extract_function_body(tp, fn)
                self.assertIn("std::thread producer", body)
                self.assertIn("JoinGuard", body, f"{fn} must guard std::thread producer with JoinGuard")
        self.assertIn("ReaderGuard", target, "hy41-target.hip must guard std::thread reader with ReaderGuard")

        # 4. Sticky HIP errors must exit non-zero so serve.py auto-respawns a clean worker.
        self.assertIn('"illegal memory access"', target)
        self.assertIn("std::_Exit(1)", target)

        # 5. hy41_logits_top_chunks must barrier after reading si[0] before next-iter smem writes.
        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        topk_body = _extract_function_body(hy_kernels, "hy41_logits_top_chunks")
        win_idx = topk_body.find("si[0]")
        self.assertNotEqual(win_idx, -1)
        self.assertIn("__syncthreads();", topk_body[win_idx:])

    def test_hy41_paged_kv_fp8_decode_and_vision_lds_invariants(self) -> None:
        tp = (ROOT / "src/models/hy41/tp_engine.hpp").read_text(encoding="utf-8")
        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        vision = (ROOT / "src/models/hy41/vision.hpp").read_text(encoding="utf-8")

        # 1. Paged MLA KV pool: reuse_prefix must move snapshot out of kv_pool_ before
        #    ensure_slot_blocks (reclaim mutates kv_pool_) and release excess blocks on in-place reuse.
        reuse_body = _extract_function_body(tp, "int reuse_prefix")
        host_branch = reuse_body[reuse_body.find("if (best_src >= 0)") :]
        mv_idx = host_branch.find("KvSnapshot snap = std::move(kv_pool_[best_src])")
        ens_idx = host_branch.find("ensure_slot_blocks(active_vram_slot_, best_pos")
        self.assertNotEqual(mv_idx, -1, "reuse_prefix must move snap out of kv_pool_ before reclaim")
        self.assertNotEqual(ens_idx, -1)
        self.assertLess(mv_idx, ens_idx, "KvSnapshot move must precede ensure_slot_blocks")
        self.assertIn("release_slot_blocks(active_vram_slot_, best_pos)", reuse_body)

        # 2. No off-by-one +2 block OOM in speculative_step / batched_step; per-slot top_k truncation.
        spec_body = _extract_function_body(tp, "int32_t speculative_step")
        self.assertNotIn("pos_ + K_draft + 2", spec_body)
        batch_body = _extract_function_body(tp, "void batched_step")
        self.assertNotIn("pos_ + K_draft + 2", batch_body)
        self.assertIn("detail::require(ensure_slot_blocks(", batch_body)
        topk_dist_body = _extract_function_body(tp, "void build_dist_from_topk")
        self.assertIn("sampling_.top_k", topk_dist_body)

        # 3. 2048-token SWA checkpoint step for >=95% multi-turn cache hits.
        self.assertRegex(tp, r"kSwaCkptStep\s*=\s*2048\b")

        # 4. Decode/verify/DFly MXFP8 GEMVs must use hardware v_cvt_pk_f32_fp8, never LDS s_fp8.
        for fn in (
            "hy41_gemv_mxfp8",
            "hy41_gemv_mxfp8_m",
            "hy41_gemv_mxfp8_k512",
            "hy41_gemv_mxfp8_m_k512",
            "hy41_gemv_mxfp8_swiglu_m",
        ):
            with self.subTest(fn=fn):
                body = _extract_function_body(hy_kernels, fn)
                self.assertNotIn("s_fp8", body, f"{fn} must not regress to LDS s_fp8 LUT")

        # 5. part_acc layout [T, n_splits, local_NH, 512] must match across writers & combine.
        comb_body = _extract_function_body(hy_kernels, "hy41_mla_attn_combine")
        self.assertIn("(size_t(t) * n_splits + s) * NH + h", comb_body)
        wmma_split_body = _extract_function_body(hy_kernels, "hy41_mla_attn_fp8_split_wmma")
        self.assertIn("(size_t(t) * n_splits + sp) * local_NH + (h_base + r)", wmma_split_body)

        # 6. Vision WMMA FlashAttn must not use __builtin_memcpy / private stack uint16_t[]
        #    (triggers amdgpu-promote-alloca-to-lds 6.4 KB -> 39.2 KB LDS regression).
        vit_fa_body = _extract_function_body(vision, "vit_flash_attn_bf16_wmma")
        self.assertNotIn("__builtin_memcpy", vit_fa_body)
        self.assertNotRegex(
            vit_fa_body,
            r"(?<!__shared__\s)\buint16_t\s+\w+\s*\[\s*\d+\s*\]",
            "vit_flash_attn_bf16_wmma must use typed uint4/Bf16_8 regs, not stack uint16_t[]",
        )


if __name__ == "__main__":
    unittest.main()
