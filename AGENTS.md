# brrred — Repo Rules & Pinned Checks

Native ROCm/HIP inference engine for gfx1201 (Radeon AI PRO R9700). Public repo (`jorphex/brrred`).

## Pinned Verification Commands
- **Offline CI gate (ruff + CPU build + ctest):** `python3 -B benchmarks/check.py`
- **Python unit & invariant tests:** `python3 -B -m unittest discover -s tests -p "test_*.py" -v`
- **Production HIP builds (`build-prod/`, `-DENGINE_BUILD_HIP=ON`):**
  - HY4.1 Flash: `cmake --build build-prod --target engine-hy41-target -j`
  - Muse Glimmer (live serving binary): `cmake --build build-prod --target engine-glimmer-long -j` (never deploy `engine-glimmer-target` for 256K serving)
  - Mistral NemoChonk: `cmake --build build-prod --target engine-nemochonk-target -j`
  - Qwen3 Embedding (CPU AVX2/OpenMP): `cmake --build build-prod --target engine-qwen3-embed-cpu -j`

## Hard Invariants
1. **Public repo hygiene (enforced by `tests/test_hip_invariants.py`):** Never commit host-specific PCI BDFs, personal home paths, tokens, or secrets in tracked files.
2. **HIP numerical determinism (enforced by `tests/test_hip_invariants.py`):**
   - **Zero FP32 `atomicAdd`** in MoE down-projection (`hy41_moe_mxfp4_down_grouped`, `hy41_moe_mxfp4_down_ver`) — write per-slot buffers and reduce in fixed slot order.
   - **Zero `atomicAdd`** in sparse index selectors (`hy41_idx_top511`, `idx_select_top2048`) — use parallel prefix-sum compaction in ascending position order with smallest-position cutoff tie-breaking.
   - **No cross-lane write-then-read hazards:** keep freshly packed Q8 scales/bytes in registers (`tp_rs_q8`), never read back `red_q[blk].data.d` across lanes without a barrier.
   - **Shared-memory reuse barrier:** place `__syncthreads()` after every `smem[0]` read before subsequent `smem` writes (`hy41_engram_gate_add`, `hy41_hc_head_norm`).
   - **Async H2D lifetime:** always `s.sync()` before host stack vectors go out of scope (`LoraAdapter::load_pair`).
   - **Per-tile event rings:** never reuse one `hipEvent_t` across dozens of in-flight P2P syncs (`kArEvents >= 128` in HY4.1).
   - **FP contraction:** keep `-ffp-contract=off` on every HIP engine target and standalone qualification harness.
3. **HY4.1 VRAM ceiling (3×32 GiB R9700, 262K ctx):** Keep `kMaxTile = 512` (`kSwaCacheCap = 1024`, ~72 MiB aliased `scratch_pool`, `570–902 MiB` free/GPU). Do not add permanent large scratch allocations.
4. **Streaming telemetry & protocol:**
   - When closing a concurrent HY4.1 generator early (stop string / non-parallel tool call), drain `DONE` so decode throughput is never reported as `0.0`.
   - Outside `in_tools`, suppress HY4.1 tool/arg control tokens (`skip_special_tokens=True`) so stray tags never leak into `delta.content`.
5. **GPU coordination:** Before running live HIP tests or reloading `:8091`, check `curl -s http://127.0.0.1:8091/metrics` (`active_slots == 0`) and restore the active service afterward.
