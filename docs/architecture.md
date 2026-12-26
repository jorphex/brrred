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
- **Runtime GGUF v3 LoRA adapters.** Passing `--lora` loads `F16`/`F32` adapters directly into GPU memory (`src/models/nemochonk/hip/lora.hpp`) and applies exact FP32 `lora_a_q8` + `lora_b_add` updates to sharded projections with zero extra P2P traffic on TP=3 (supported on both TP=3 and PP=3).
- **VRAM anchor, checkpoints, and host-RAM LRU pool.** The active conversation keeps a 30.19 MiB SSM prompt anchor in VRAM for instant follow-ups. Periodic checkpoints (`--checkpoint-step 4096`) and inactive conversations (with their checkpoints) spill into a GiB-budgeted host-RAM LRU pool (`--cache-ram-gb 16`), so editing an earlier message in a backgrounded conversation restores from its checkpoint instead of replaying from token 0.

## Muse Glimmer 1.5 30B on one or two GPUs

Muse Glimmer fits on a single 32 GiB R9700 in INT4 Q4_K with a 262,144-token F16 KV cache, or scales across two GPUs with native TP=2 (`--gpus BDF0,BDF1`).
The engine lives in `src/models/glimmer/` (`device.cuh`, `tp_device.cuh`, `draft.cuh`, `flash.cuh`) and `benchmarks/glimmer-target.hip`.

- **1-GPU fused decode and 128-row FP16 WMMA prefill.** Fused `norm_pack_hidden`, `qk_norm_rope_store_kv`, `apply_gate_quantize`, `activate_quantize`, `ff_gate_up_dot`, and 128-row FP16 `Q/K/V/gate` + fused `activate_pack_half` push single-GPU throughput to 1,531 tok/s prefill and up to 143 tok/s sampled decode (`--sample-depth 7`).
- **2-GPU TP=2 with full-256K HIP-graphed P2P spin-barrier decode and TP=2 DFlash2.** Passing two PCI BDFs via `--gpus` automatically enables TP=2 (`tp_device.cuh`): 16/16 attention heads, 1/1 KV head, 9,984/9,984 FFN rows, sharded `output.weight` across both GPUs, fused 128-row FP16 WMMA prefill (`project_half_qkvg` + `project_half_pair` + WMMA `TpDraft::inject`) with 16-byte `uint4` direct-BAR Q8_0 all-reduce + norm + `pack_half`, and per-rank single-graph decode across the full 256K window (`flash_merge_long_tp_dyn` above 32K) with FP16 (`Half4`) direct-BAR partials and layer-boundary fused all-reduce + norm + pack. DFlash2's 5-layer FFN and 202K LM head are also TP=2 sharded and captured into 1 HIP graph per GPU with fused `draft_mix_quantize`, `draft_qk_norm_rope_store_dyn`, `draft_mix_add_norm`, and `draft_p2p_sum2_mix_add_norm`. Production serving also supports exact vocab-wide `logprobs`/`top_logprobs` and `continue_final_message`. This reaches 1,843 tok/s 13.5K prefill and 173 to 186 tok/s decode (`176 tok/s` at 67K) while leaving ~20+ GiB free per GPU.
- **DFlash2 speculative decoding.** The engine runs depth 7 in greedy mode and configurable depth 4 to 7 in sampled mode (`--sample-depth`), with GPU logit shortlisting to reduce CPU synchronization.
- **Continuous batching (`--max-concurrent 1..4`).** On TP=2, passing `--max-concurrent` allocates up to 4 independent 256K KV slots (`1.79 GiB/GPU` per slot) plus per-slot VRAM ring checkpoints, 2,048-token periodic checkpoints, sub-millisecond cross-slot GPU D2D prefix cloning (so new chats immediately share an active chat's system prompt and tools), and an 8-conversation host-RAM LRU spill pool. It keeps the full `DecodeGraph` + DFlash2 solo fast path (`175` to `186 tok/s`) when 1 request is active, runs HIP-graphed batched multi-slot DFlash2 (`project_dflash_batch`, verifying all active slots' draft tokens in one TP=2 forward pass with fused `qkvg_tp<8>` / `ff_gate_up_tp<8>`, reaching ~92 to 96 tok/s per stream / ~188 tok/s decode aggregate at `B=2` and ~192 tok/s decode aggregate at `B=4`) alongside `logprobs` fallback (`project_batch`), and interleaves 128-token prefill tiles with decode steps so long background prefills never head-of-line block interactive chats or classifiers.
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
