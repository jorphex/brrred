# brrred — Repo Rules & Pinned Checks

Native ROCm/HIP inference engine for gfx1201 (Radeon AI PRO R9700). Public repo (`jorphex/brrred`).

## Pinned Verification Commands
- **Offline CI gate (ruff + CPU build + ctest + invariant tests):** `python3 -B benchmarks/check.py`
- **Production HIP builds (`build-prod/`, `-DENGINE_BUILD_HIP=ON`):**
  - `cmake --build build-prod --target engine-hy41-target engine-glimmer-long engine-nemochonk-target engine-qwen3-embed-cpu -j`

## Hard Invariants
1. **Automated invariants (`tests/test_hip_invariants.py`, `tests/test_hy41_chat.py`):** Public-repo hygiene (no host PCI BDFs / home paths), HIP determinism (zero FP32 `atomicAdd` in MoE, ballot compaction in sparse selectors, register-only `tp_rs_q8`, `s.sync()` on LoRA upload, `smem` barriers, `kArEvents >= 128`, `-ffp-contract=off`, MXFP8 scale clamp `>= 113`), HY4.1 `kMaxTile <= 1024`, `supervisor.py` `-B` shebang, `engine-glimmer-long` default, and HY4.1 streaming/control-token contracts are enforced in CI.
2. **HY4.1 VRAM headroom (`500–544 MiB` free/GPU at 262K, `kMaxTile=1024`):** Do not add permanent large scratch allocations.
3. **GPU coordination:** Check `curl -sf http://127.0.0.1:8091/metrics` (`active_slots == 0`) before stopping `:8091` for live HIP tests; restore `:8091` afterward.
