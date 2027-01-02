"""Static invariants guarding HIP determinism, VRAM bounds, and public-repo hygiene."""
from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _strip_cpp_comments_and_strings(text: str) -> str:
    """Replace C++ comments and string/char literals with spaces, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if text[i] == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_function_body(text: str, name: str) -> str:
    """Return the brace-delimited body of a C++/HIP function definition by exact name."""
    clean = _strip_cpp_comments_and_strings(text)
    for match in re.finditer(rf"\b{re.escape(name)}\s*\(", clean):
        # Skip calls or forward declarations (';' before '{' at paren depth 0).
        pdepth = 0
        idx = match.end() - 1
        while idx < len(clean):
            c = clean[idx]
            if c == "(":
                pdepth += 1
            elif c == ")":
                pdepth -= 1
                if pdepth == 0:
                    idx += 1
                    break
            idx += 1
        brace = -1
        for j in range(idx, len(clean)):
            if clean[j] == ";":
                break
            if clean[j] == "{":
                brace = j
                break
        if brace == -1:
            continue
        depth = 0
        for j in range(brace, len(clean)):
            if clean[j] == "{":
                depth += 1
            elif clean[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace : j + 1]
    raise AssertionError(f"Function definition {name!r} not found")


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
        """Every __global__ kernel in hy41 kernels.cuh & vision.hpp must barrier before overwriting smem after smem[0] read."""
        for rel in ("src/models/hy41/kernels.cuh", "src/models/hy41/vision.hpp"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            clean = _strip_cpp_comments_and_strings(src)
            kernels = re.findall(r"__global__\s+void\s+(\w+)\s*\(", clean)
            self.assertTrue(kernels, f"No __global__ kernels found in {rel}")
            for fn in kernels:
                with self.subTest(file=rel, fn=fn):
                    body = _extract_function_body(src, fn)
                    lines = _strip_cpp_comments_and_strings(body).splitlines()
                    for idx, line in enumerate(lines):
                        if not re.search(r"\bsmem\[0\]", line) or re.search(r"\bsmem\[0\]\s*=", line):
                            continue
                        for nxt in lines[idx + 1 :]:
                            if "__syncthreads()" in nxt:
                                break
                            if re.search(r"\bsmem\[[^\]]+\]\s*=", nxt):
                                self.fail(
                                    f"{rel}:{fn}: missing __syncthreads() between smem[0] read "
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

        # 2. Decode, speculative & batched commit must gate dfly_top_g_ver -> dfly_top_g on >= 2048
        #    (below 2048, idx_top_g is unwritten and aliases mlp_g FP32 scratch).
        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        commit_body = _extract_function_body(hy_kernels, "hy41_spec_commit_state")
        self.assertIn("(*d_pos_gate) >= 2048", commit_body, "hy41_spec_commit_state must gate on *d_pos_gate >= 2048")
        emit_body = _extract_function_body(tp, "uint32_t emit_target_graph_rank")
        self.assertIn("hy41_spec_commit_state", emit_body, "decode_exec must run gated hy41_spec_commit_state")
        spec_body = _extract_function_body(tp, "int32_t speculative_step")
        self.assertIn("(a + n_acc) >= 2048", spec_body, "speculative_step must gate dfly_top_g copy on >= 2048")
        batch_body = _extract_function_body(tp, "void batched_step")
        self.assertIn("(pos_a[si] + n_acc[si]) >= 2048", batch_body, "batched_step must gate dfly_top_g copy on >= 2048")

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

    def test_hy41_audit_regression_invariants(self) -> None:
        """Guard audit-fixed P2P atomics, DMA staging, KV/DSA state, and decode barrier ordering."""
        hy_kernels = (ROOT / "src/models/hy41/kernels.cuh").read_text(encoding="utf-8")
        tp = (ROOT / "src/models/hy41/tp_engine.hpp").read_text(encoding="utf-8")
        target = (ROOT / "benchmarks/hy41-target.hip").read_text(encoding="utf-8")

        # 1. P2P barrier must use system-scope HIP atomics, never plain volatile loads/stores.
        bar_body = _extract_function_body(hy_kernels, "hy41_p2p_barrier")
        self.assertIn("__hip_atomic_store", bar_body)
        self.assertIn("__hip_atomic_load", bar_body)
        self.assertIn("__HIP_MEMORY_SCOPE_SYSTEM", bar_body)
        self.assertNotIn("volatile", _strip_cpp_comments_and_strings(bar_body))

        # 2. PinnedUploader::acquire() must not be called twice back-to-back without an intervening DMA.
        clean_tp = _strip_cpp_comments_and_strings(tp)
        acq_matches = list(re.finditer(r"\bup\.acquire\(", clean_tp))
        self.assertGreater(len(acq_matches), 0)
        for a, b in zip(acq_matches, acq_matches[1:]):
            between = clean_tp[a.end() : b.start()]
            # Only check pairs within the same brace block (no '}' closing the scope between them).
            if "}" not in between:
                self.assertIn(
                    "hipMemcpyAsync",
                    between,
                    "Back-to-back up.acquire() without hipMemcpyAsync risks overwriting active DMA staging",
                )

        # 3. decode_exec must commit DFly state BEFORE the final P2P barrier so ranks 1 & 2 finish
        #    reading coherent ver_pos before rank 0 wakes the host.
        emit_body = _extract_function_body(tp, "uint32_t emit_target_graph_rank")
        commit_pos = emit_body.find("hy41_spec_commit_state")
        final_bar_pos = emit_body.rfind("hy41_p2p_barrier")
        self.assertNotEqual(commit_pos, -1)
        self.assertLess(
            commit_pos,
            final_bar_pos,
            "decode_exec hy41_spec_commit_state must precede final hy41_p2p_barrier",
        )

        # 4. KV/DSA/image-prefix state hygiene: reuse_prefix tracks idx_ring_valid_from and uses
        #    prefix-aware clamp_prefix_for_images, reset/invalidate reset dfly_top_g,
        #    prefill_with_images prepares img_spans_ before prefill, and hy41-target chunks image prefills.
        hy_eng = tp[tp.find("class Hy41Engine") :]
        reuse_body = _extract_function_body(hy_eng, "int reuse_prefix")
        self.assertIn("idx_ring_valid_from", reuse_body)
        self.assertIn("clamp_prefix_for_images(", reuse_body)
        for fn in ("void reset", "void invalidate_vram_slot"):
            self.assertIn("reset_slot_dfly_top_g(", _extract_function_body(hy_eng, fn))
        prep_body = _extract_function_body(hy_eng, "void prepare_image_prefill")
        self.assertIn("img_spans_ = spans", prep_body)
        pwi_body = _extract_function_body(hy_eng, "int32_t prefill_with_images")
        prep_pos = pwi_body.find("prepare_image_prefill(")
        fwd_pos = pwi_body.find("forward_tile_with_engram(")
        self.assertNotEqual(prep_pos, -1)
        self.assertLess(prep_pos, fwd_pos, "prefill_with_images must call prepare_image_prefill before prefill")
        self.assertIn("pick_best_vram_slot(", target)
        self.assertIn("prefill_image_chunk(", target)

        # 5. IPC stdout purity: serve_mode must never emit non-protocol output to stdout.
        serve_start = target.find("if (serve_mode)")
        self.assertNotEqual(serve_start, -1)
        clean_target = _strip_cpp_comments_and_strings(target)
        brace = clean_target.find("{", serve_start)
        depth, serve_end = 0, brace
        for j in range(brace, len(clean_target)):
            if clean_target[j] == "{":
                depth += 1
            elif clean_target[j] == "}":
                depth -= 1
                if depth == 0:
                    serve_end = j + 1
                    break
        serve_body = target[brace:serve_end]
        self.assertNotIn("std::cout", serve_body)
        self.assertNotIn("std::puts", serve_body)
        for m in re.finditer(r'std::printf\(\s*"([^"]+)"', serve_body):
            fmt = m.group(1)
            self.assertRegex(
                fmt,
                r"^(?:(?:READY|TOK|DONE|ERR|OK)\b| |\\n|%s%d:%.6f$)",
                f"Non-protocol stdout printf in hy41-target.hip serve_mode: {fmt!r}",
            )


if __name__ == "__main__":
    unittest.main()
