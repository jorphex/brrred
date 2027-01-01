# Architecture and design decisions

This document explains why the engine is built directly on HIP without GGML, how each model family executes on AMD RDNA4 GPUs, and how the supervisor manages hardware safety.

## Why native HIP instead of GGML

General-purpose runtimes trade peak throughput for broad hardware support.
Targeting `gfx1201` directly lets each model use kernels shaped for its exact layer structure, quantization format, and memory budget.

Three choices drive most of the speedup over `llama.cpp`.

- Model-specific fused kernels avoid intermediate global memory writes between projections, norms, activations, and speculative verification.
- Single-conversation resident serving keeps weights, RoPE tables, KV caches, and recurrent state pinned on the GPUs with zero per-request reallocation.
- Native multi-GPU placement matches the actual PCIe 4.0 x4 topology instead of generic tensor-parallel splits that stall on every layer.

## Mistral NemoChonk 95B A7B on three GPUs

NemoChonk is a 40-layer hybrid architecture with 28 MXFP4 MoE layers, 32 3-Householder Gated DeltaNet SSM layers, and 8 NoPE multi-query attention layers with a Lightning Indexer.
The production engine (`src/models/nemochonk/hip/tp_engine.hpp`) uses 3-GPU tensor and expert parallelism (TP/EP=3) so all three R9700 cards compute every decode token in parallel.

- **Sharded weights across three GPUs.** Each GPU loads 8 of 24 SSM heads (with all 6 input projections fused into one `w_proj` matrix), 4,096 of 12,288 dense FFN rows, 171 or 170 of 512 MXFP4 routed experts (optionally rebalanced via `ENGINE_NEMOCHONK_EP_SPLIT=c0,c1,c2` for heterogeneous VRAM/power setups), 3 or 2 of 8 attention layers (keeping GPU 1 VRAM lowest for shared workloads), and one third of the 262,144-row `output.weight`. Three host threads load all three partitions in parallel in about 13 seconds. Hosts without full 3-GPU P2P automatically fall back to 3-GPU pipeline parallelism (`NemoChonkEngine`, or force with `ENGINE_NEMOCHONK_PP=1`).
- **Single-graph P2P spin-barrier decode.** Each GPU captures all 40 layers into one HIP graph per batch size (`n=1..3`), synchronizing across GPUs with a wrap-safe monotonic coherent spin-barrier, FP16 (`Half4`) direct-BAR-read partials (`p2p_sum3_hc_write_mix`, `p2p_sum3_hc_write_mix_add`, `p2p_moe_sum_norm_pack`, 6× smaller FP16 layer-0 embed broadcast; automatic FP32 fallback when LoRA is active), hybrid TP=3 sharded decode `shexp` (`1408/1344/1344`, folded into the existing FFN barrier), overlapped non-owner routed MoE on attention layers, 2-row-per-wave `q8_gemv_n` and `mxfp4_expert_dedup_down2`, fused `mxfp4_expert_dedup_up_q8`, 1-read `router_gemv_n`, and per-rank `TpHead` HIP graphs with parallel pinned readback. This delivers 160 to 197 tok/s live over HTTP (`114 tok/s` at 245K).
- **Overlapped Q8_0 RS+AG and wide-tile WMMA prefill.** For prefill tiles (`tp_max_batch = 2048`, with 512-row chunked `idx_scores` to save 1.44 GB/GPU), inter-GPU reductions use 2/3-packed Q8_0 reduce-scatter + all-gather and split-broadcast over a dedicated `copy_stream` overlapped with routed MoE (`z_split=4` `mxfp4_expert_wmma_up_q8` / `down_4t`, 4-tile weight reuse, 64-bit loads), replicated zero-allreduce `shexp`, 8-tile `q8_wmma_i8_8t` and fused `tp_q8_wmma_i8_8t_pack` (`latent_down`, `up_shexp`, `dense_up`), fused `tp_hc_read_norm_dual` / `tp_hc_write_mix_read_norm`, `float4` `tp_hc_write_mix_add2`, parallel-over-`t` `tp_gdp_conv_silu_prefill`, barrier-free `float4` `tp_gdp_recur`, and 4-tile grid-clamped `idx_scores_wmma_4t`. This reaches 3,890 to 4,082 tok/s live over HTTP (`4,757` to `4,912 tok/s` raw CLI, `3,255 tok/s` at 245K).
- **Zero-host-sync GPU-chained MTP-2 speculative decoding.** The `blk.40` MTP head chains 2 draft tokens directly into `forward_tile(3)` with zero host syncs between drafts (`p2p_merge_argmax3_dev`, `p2p_merge_triple_dev`, fused `add_copy_rms_norm_pack`, `add3_rms_norm_pack`, `mxfp4_expert_single_up_q8`, and 2-row `mxfp4_expert_single_down2`) using a ~1.5 MB `MtpScratch` on GPU 2 and a 3-GPU sharded Q4_0 copy of `output.weight` (~47 MB per GPU), while target verification uses exact Q8_0 vocab-parallel `output.weight` with native `temperature`, `top_p`, `min_p`, and `top_k` sampling.
- **Runtime GGUF v3 LoRA adapters.** Passing `--lora` loads `F16`/`F32` adapters directly into GPU memory (`src/models/nemochonk/hip/lora.hpp`) and applies exact FP32 `lora_a_q8` + `lora_b_add` updates to sharded projections with zero extra P2P traffic on TP=3 (supported on both TP=3 and PP=3). Supports comma-separated multi-LoRA stacking (`LoraStack`) and `[THINK]`-gated `ffn_in_res` / `output_norm.readout` adapters.
- **VRAM anchor, checkpoints, and host-RAM LRU pool.** The active conversation keeps a 30.19 MiB SSM prompt anchor in VRAM for instant follow-ups. Periodic checkpoints (`--checkpoint-step 4096`) and inactive conversations (with their checkpoints) spill into a GiB-budgeted host-RAM LRU pool (`--cache-ram-gb 16`), so editing an earlier message in a backgrounded conversation restores from its checkpoint instead of replaying from token 0.

## Muse Glimmer 1.5 30B on one or two GPUs

Muse Glimmer fits on a single 32 GiB R9700 in INT4 Q4_K with a 262,144-token F16 KV cache, or scales across two GPUs with native TP=2 (`--gpus BDF0,BDF1`).
The engine lives in `src/models/glimmer/` (`device.cuh`, `tp_device.cuh`, `draft.cuh`, `flash.cuh`) and `benchmarks/glimmer-target.hip`.

- **1-GPU fused decode and 128-row FP16 WMMA prefill.** Fused `norm_pack_hidden`, `qk_norm_rope_store_kv`, `apply_gate_quantize`, `activate_quantize`, `ff_gate_up_dot`, and 128-row FP16 `Q/K/V/gate` + fused `activate_pack_half` push single-GPU throughput to 1,531 tok/s prefill and up to 143 tok/s sampled decode (`--sample-depth 7`).
- **2-GPU TP=2 with full-256K HIP-graphed P2P spin-barrier decode and TP=2 DFlash2.** Passing two PCI BDFs via `--gpus` automatically enables TP=2 (`tp_device.cuh`): 16/16 attention heads, 1/1 KV head, 9,984/9,984 FFN rows, sharded `output.weight` across both GPUs, fused 128-row FP16 WMMA prefill (`project_half_qkvg` + `project_half_pair` + WMMA `TpDraft::inject`) with 16-byte `uint4` direct-BAR Q8_0 all-reduce + norm + `pack_half`, and per-rank single-graph decode across the full 256K window (`flash_merge_long_tp_dyn` above 32K) with FP16 (`Half4`) direct-BAR partials and layer-boundary fused all-reduce + norm + pack. DFlash2's 5-layer FFN and 202K LM head are also TP=2 sharded and captured into 1 HIP graph per GPU with fused `draft_mix_quantize`, `draft_qk_norm_rope_store_dyn`, `draft_mix_add_norm`, and `draft_p2p_sum2_mix_add_norm`. Production serving also supports exact vocab-wide `logprobs`/`top_logprobs` and `continue_final_message`. This reaches 1,843 tok/s 13.5K prefill and 173 to 186 tok/s decode (`176 tok/s` at 67K) while leaving ~20+ GiB free per GPU.
- **DFlash2 speculative decoding.** The engine runs depth 7 in greedy mode and configurable depth 4 to 7 in sampled mode (`--sample-depth`), with GPU logit shortlisting to reduce CPU synchronization.
- **Continuous batching (`--max-concurrent 1..4`), WMMA Vision, and LoRA.** On TP=2, passing `--max-concurrent` allocates up to 4 independent 256K KV slots (`1.79 GiB/GPU` per slot) plus per-slot VRAM ring checkpoints, periodic checkpoints, sub-millisecond cross-slot GPU D2D prefix cloning, and a `--cache-ram-gb`-budgeted host-RAM LRU spill pool. Solo decode runs `191` to `212 tok/s` with hoisted `dot_rows<N>` unpack, coarse-bucketed `g_chunks`, and shared-KV multi-wave full-attention decode (`flash_tiles_tp_dyn_shared`). Multi-slot decode uses 16-token INT8 WMMA (`muse::project`) + batched HIP-graphed `TpDraft::propose_batch` (`B=2: W=8`, `B=3: W=5`, `B=4: W=4`), reaching **`252 tok/s` aggregate at `B=2`** and **`209 tok/s` aggregate at `B=4`**. Prefill uses `width=16/32/64/128` WMMA (`Cols=1` for `l.o`/`l.down`) and shared-KV multi-wave SWA (`flash_swa_shared_tp`). Optional `--mmproj` runs a native FP16 WMMA ViT + WMMA Flash Attention encoder (~0.61 s end-to-end for 512×512 PNG) with vision-signature prefix caching; optional `--lora` applies HIP-graphed TP=2 GGUF LoRAs.

### HY4.1 Flash (`src/models/hy41/`, `benchmarks/hy41-target.hip`)

- **3-GPU TP/EP=3 with 262K context.** Balances 512 MXFP4 routed experts `170/171/171`, SWA heads `22/21/21`, and 4 Engram `kv_w` projections `2/2/1` (`keys 0-1 / keys 2-3 / value`) across 3×32 GiB GPUs with a 32 MiB/8 MiB `DevArena`, offloads `embed_w` (`742 MiB`) to portable zero-copy pinned host RAM, quantizes `q_a/kv_a/r_down/r_up/lm_head` and replicated `sh_gate/sh_up/sh_down` to MXFP8 at load time, and aliases disjoint Engram/Attention/DSA/split-KV/MLP prefill scratch (`144 MiB` `scratch_pool`, `kMaxTile=1024`, `kSwaCacheCap=1536`), unlocking a full `262,144`-token context window (or `S=2..4` resident in-VRAM KV slices of `65.5K`/slot) with ~652–890 MiB headroom per GPU.
- **Fast cold load, deterministic WMMA sparse MLA/MoE, and O(1) DFly 2.1.** Uses a double-buffered 64 MiB `PinnedUploader` (`~42.8 s` cold load), `first_t=64` prefill scheduling on NVMe BF16 Engram shards (`1.0–1.2 ms` prefill stall, pinned `staged_h2d`), 3-way sharded Engram `kv_w` (`189 → 63 MB/GPU`, `0` extra barriers), 8× smaller BF16 `[T, 3072]` embed/Engram P2P broadcasts, native `gfx1201` `__builtin_amdgcn_cvt_pk_f32_fp8` hardware FP8 decode in all MXFP8 WMMA and FP8 MLA FlashAttn kernels, prefill-fused `hy41_hc_pre_fused` + 43 vectorized 4B-BAR `hy41_p2p_sum3_q8_rms_hc_post` (128B/wave TLPs, `__shfl` scales, bit-exact 256-thread reduction), `128×64` MXFP8 WMMA with `Float8` epilogue stores, fused `64×64` `sh_swiglu` WMMA, flat 64-tok MoE work-tile schedule (`hy41_moe_mxfp4_*_grouped`, deterministic per-slot reduction, zero FP32 atomics), dynamic `dsa_chunk` up to `256` (zero extra VRAM, 4× fewer DSA launches up to 64K) + 32-pool 4-WG/CU `hy41_idx_score_pools_wmma`, zero-atomic ascending `hy41_idx_top511`, `zout_part` Q8 publish overlapped with replicated MXFP8 shared expert (`-67%` MLP P2P BAR traffic), LDS-tiled `64×64` FP16 WMMA `absorb_q`/`v_gate` + register-resident `Q` 2× occupancy FP8/sparse/split MLA FlashAttn (**`2,645–2,693 tok/s`** deterministic prefill at 5.4K–20.9K), and TP=3 sharded O(1) DFly 2.1 with direct 3-GPU portable `embed_w`, 1–2 KB LDS `s_fp8`/`s_fp4` LUTs (`ds_load_b32/b64`) in all decode/verify MXFP8/MXFP4 GEMVs, spill-free `K=512` 16-lane half-wave `sh_down` (`-48%` HBM vs BF16), fused `_Float16` P2P output epilogues (`-53` `f32_to_f16` launches/step), coalesced coherent `StepParams` (`-19` H2D copies/step), fused BF16/MXFP8/MXFP4 SwiGLU GEMVs, fused post-AR norm/IHC and DFly post-AR norms + LC `cat2_norm_embed` (`-15–17` launches/step), `<2048` DSA query early-exit, GPU per-chunk top-K (`top_k <= 32`), in-graph 3-rank greedy argmax, FP32 `base_v+gates` Engram BAR broadcast, overlapped `T=1..8` Engram NVMe fetches (`hy41_wait_host_flag` on coherent mapped host `VerifyEngramIO` behind layers `{1,11,21,31}`), and `n_splits=16` bank-free split-KV WMMA (`96–158 tok/s` decode; `121–130 tok/s` at 5.4K–20.9K).
- **WMMA Vision, In-VRAM KV Slicing, Batched Multi-Slot Verify, and Chunked Prefill Interleaving (`--max-concurrent 1..4`).** Streams ViT weights from a contiguous pinned host slab on demand (`0 MiB` resident VRAM) with double-buffered `copy_st_` H2D/compute overlap, a single temporary GPU 0 arena, 1-shot 245 KiB norms upload, fused QKV, `64×64` BF16 WMMA GEMMs with vectorized epilogue stores, and `uint4` 64-query BF16 WMMA FlashAttention (`vit_flash_attn_bf16_wmma`, `6.4 KB` LDS; **`739 ms`** end-to-end for 1024×1024 + 1,099-tok prefill, **`1,300 ms`** for 2048×1024 + 2,126-tok). Multi-slot concurrency virtually partitions the 262K MLA KV cache into `S = max_concurrent` slices (`slice_cap = 65.5K` for `S=4`, `0 MiB` extra MLA VRAM) with per-slot SWA rings and DFly state (`0.01 ms` slot switch, `0.28 ms` GPU D2D cross-slot prefix cloning), executes **ONE** HIP-graphed 42-layer batched target pass (`batch_exec[2..8]`, `T_tot <= 8`, `0 MiB` extra VRAM) across all active decoding slices (**`140.2 tok/s`** combined 2× 14.4K decode; **`146.8 tok/s`** 4× mixed greedy+sampled aggregate), and interleaves newly arriving long prompts in `<= 1024`-token overlapped `prefill_chunk` tiles with active decode steps (cutting streaming max inter-token latency under cold 14.4K arrival from **`4,178 ms` to `445 ms`**, `9.4×`), automatically spilling to host `SlotKvState` (16 MiB pinned staging + daisy-chain `Host→G0→G1→G2` P2P SDMA + 512-row active SWA + adaptive quantum `8/12/16`) when any slot exceeds `slice_cap`, with per-request `CANCEL` (including mid-prefill) and shared `--cache-ram-gb` host-RAM LRU prefix snapshots.
- **Checkpoints and multi-slot cache.** Sliding-window attention state is checkpointed every 4,096 or 8,192 tokens so edits or multi-turn branches restore without replaying the full prompt.

## Swift Qwen4 35B A3B on two GPUs

Swift Qwen4 uses Q8_0 weights with 262K sparse indexed attention and large per-layer embedding (PLE) tables.
The engine lives in `src/hip/` and `benchmarks/swift-target.hip`.

- **Host-RAM PLE tables.** Keeping PLE tables in pinned host memory preserves GPU VRAM for Q8_0 weights and the 262K KV cache across two R9700 cards.
- **4-tile WMMA prefill and 1-read DFlash2 routing.** Prefill uses 4-tile (64-token) weight reuse in both `dense_wmma_i8` and `grouped_wide` MoE (up to 3,472 tok/s), while DFlash2 depth-6 decode reads the FP32 router matrix once across all 7 candidate tokens (`gates_n`).

## Portable supervisor

Production serving defaults to `src/supervisor.py`.

- Auto-discovers GPUs and `hwmon` sensors from `/sys/bus/pci/devices` with no host-specific constants.
- Runs a background thread that checks GPU temperature every 250 ms without stalling inference. It logs a warning at 105 C and aborts the worker at 108 C.
- Allows shared GPU coexistence, such as running `Qwen3-Embedding-8B` on GPU 1 alongside 3-GPU NemoChonk.

## Repository layout

Regenerate the top-level directory listing with `find src tests benchmarks systemd docs -maxdepth 2 -type d | sort`.

| Path | Role |
| --- | --- |
| `src/core/` | GGUF parser, CPU reference math, and standalone CPU generator (`engine-cpu`). |
| `src/kernels/` | Shared quantization and reference kernels (`Q4_K`, `Q8_0`). |
| `src/models/nemochonk/` | NemoChonk chat template, tool-call parser, CPU reference, and 3-GPU HIP engine (`hip/`). |
| `src/models/glimmer/` | Glimmer chat template, ATEM tool-call parser, channels, cache frames, and CPU reference. |
| `src/models/qwen4/` | Swift Qwen4 layout, CPU reference, and DFlash2 reference. |
| `src/hip/` | Swift 2-GPU HIP engine and DFlash2 drafter. |
| `src/serve.py`, `src/chat_api.py`, `src/chat_model.py` | FastAPI OpenAI-compatible HTTP server, streaming SSE, and request validation. |
| `src/supervisor.py` | Portable ROCm worker supervisor with non-blocking thermal monitoring. |
| `benchmarks/` | HIP executables, offline test runner (`check.py`), and live service smoke suites. |
| `tests/` | Offline C++ and Python unit tests covering parsers, kernels, API, and supervisors. |
| `systemd/` | Example `systemd` user service units for continuous local serving. |
