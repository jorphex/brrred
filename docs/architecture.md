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

- **Sharded weights across three GPUs.** Each GPU loads 8 of 24 SSM heads (with all 6 input projections fused into one `w_proj` matrix), 4,096 of 12,288 dense FFN rows, 171 or 170 of 512 MXFP4 routed experts, 3 or 2 of 8 attention layers (keeping GPU 1 VRAM lowest for shared workloads), and one third of the 262,144-row `output.weight`. Three host threads load all three partitions in parallel in about 13 seconds. Hosts without full 3-GPU P2P automatically fall back to 3-GPU pipeline parallelism (`NemoChonkEngine`, or force with `ENGINE_NEMOCHONK_PP=1`).
- **Single-graph P2P spin-barrier decode.** Each GPU captures all 40 layers into one HIP graph per batch size (`n=1..3`), synchronizing across GPUs with a wrap-safe monotonic coherent spin-barrier, fused direct-BAR-read kernels (`p2p_sum3_hc_write_mix`, `p2p_moe_sum_norm_pack`), 1-read `router_gemv_n`, unpack-once 64-bit `mxfp4_expert_dedup`, and per-rank `TpHead` HIP graphs with parallel pinned readback. This delivers 130 to 162 tok/s live over HTTP (`114 tok/s` at 245K).
- **Overlapped Q8_0 RS+AG and wide-tile WMMA prefill.** For prefill tiles (`tp_max_batch = 1024`), inter-GPU reductions use 2/3-packed Q8_0 reduce-scatter + all-gather and split-broadcast over a dedicated `copy_stream` overlapped with routed MoE (`z_split=4` `mxfp4_expert_wmma_up_q8` / `down_4t`, 4-tile weight reuse, 64-bit loads), 8-tile `q8_wmma_i8_8t` and fused `tp_q8_wmma_i8_8t_pack` (`latent_down`, `up_shexp`, `dense_up`), fused `tp_hc_read_norm_dual` / `tp_hc_write_mix_read_norm`, `float4` `tp_hc_write_mix_add2`, parallel-over-`t` `tp_gdp_conv_silu_prefill`, barrier-free `float4` `tp_gdp_recur`, and 4-tile grid-clamped `idx_scores_wmma_4t`. This reaches 3,838 to 4,005 tok/s live over HTTP (`4,757` to `4,912 tok/s` raw CLI, `3,255 tok/s` at 245K).
- **MTP-2 speculative decoding with 3-GPU sharded Q4_0 draft head.** The `blk.40` MTP head chains 2 draft tokens (`propose_tp`) using a ~1.5 MB `MtpScratch` on GPU 2 and a 3-GPU sharded Q4_0 copy of `output.weight` (~47 MB per GPU, quantized directly from each rank's `TpHead::output`), while target verification uses exact Q8_0 vocab-parallel `output.weight` with native `temperature`, `top_p`, `min_p`, and `top_k` sampling.
- **Runtime GGUF v3 LoRA adapters.** Passing `--lora` loads `F16`/`F32` adapters directly into GPU memory (`src/models/nemochonk/hip/lora.hpp`) and applies exact FP32 `lora_a_q8` + `lora_b_add` updates to sharded projections with zero extra P2P traffic on TP=3 (supported on both TP=3 and PP=3).
- **VRAM anchor, checkpoints, and host-RAM LRU pool.** The active conversation keeps a 30.19 MiB SSM prompt anchor in VRAM for instant follow-ups. Periodic checkpoints (`--checkpoint-step 4096`) and inactive conversations (with their checkpoints) spill into a GiB-budgeted host-RAM LRU pool (`--cache-ram-gb 16`), so editing an earlier message in a backgrounded conversation restores from its checkpoint instead of replaying from token 0.

## Muse Glimmer 1.5 30B on one or two GPUs

Muse Glimmer fits on a single 32 GiB R9700 in INT4 Q4_K with a 262,144-token F16 KV cache.
The engine lives in `src/models/glimmer/` and `benchmarks/glimmer-target.hip`.

- **128-row WMMA prefill.** Prompt ingestion uses wave matrix multiply-accumulate tiles to reach 977 to 1,448 tok/s on one GPU.
- **Optional `--mirror` prefill.** Passing a second GPU with `--mirror` replicates 26 layers on the peer card to double long-prompt prefill throughput to 1,709 to 2,364 tok/s while keeping single-GPU decode.
- **DFlash2 speculative decoding.** The engine runs depth 7 in greedy mode and depth 4 in sampled mode, with GPU logit shortlisting to reduce CPU synchronization.
- **Checkpoints and multi-slot cache.** Sliding-window attention state is checkpointed every 4,096 or 8,192 tokens so edits or multi-turn branches restore without replaying the full prompt.

## Swift Qwen4 35B A3B on two GPUs

Swift Qwen4 uses Q8_0 weights with 262K sparse indexed attention and large per-layer embedding (PLE) tables.
The engine lives in `src/hip/` and `benchmarks/swift-target.hip`.

- **Host-RAM PLE tables.** Keeping PLE tables in pinned host memory preserves GPU VRAM for Q8_0 weights and the 262K KV cache across two R9700 cards.
- **4-tile WMMA prefill and 1-read DFlash2 routing.** Prefill uses 4-tile (64-token) weight reuse in both `dense_wmma_i8` and `grouped_wide` MoE (up to 3,472 tok/s), while DFlash2 depth-6 decode reads the FP32 router matrix once across all 7 candidate tokens (`gates_n`).

## Portable supervisor compared with the legacy bringup guard

Early bringup used `src/hip/guard.py` and `src/glimmer_supervisor.py`, which enforced exclusive host-wide GPU ownership, polled `fuser` on `/dev/kfd`, watched `dmesg`, and waited 31 seconds before launch.
Those checks were useful during first-silicon debugging, but they broke GPU coexistence with embedding servers, tripped on unrelated kernel AppArmor messages, and added 45 seconds of restart overhead.

Production serving now defaults to `src/supervisor.py`.

- Auto-discovers GPUs and `hwmon` sensors from `/sys/bus/pci/devices` with no host-specific constants.
- Runs a background thread that checks GPU temperature every 250 ms without stalling inference. It logs a warning at 105 C and aborts the worker at 108 C.
- Allows shared GPU coexistence, such as running `Qwen3-Embedding-8B` on GPU 1 alongside 3-GPU NemoChonk.
- Keeps legacy `src/hip/guard.py` and `src/glimmer_supervisor.py` in the tree for hardware bringup probes and existing unit tests.

## Repository layout

Regenerate the top-level directory listing with `find src tests benchmarks systemd docs -maxdepth 2 -type d | sort`.

| Path | Role |
| --- | --- |
| `src/core/` | GGUF parser, CPU reference math, and standalone CPU generator (`engine-cpu`). |
| `src/kernels/` | Shared quantization and reference kernels (`IQ`, `Q4_K`, `Q8_0`). |
| `src/models/nemochonk/` | NemoChonk chat template, tool-call parser, CPU reference, and 3-GPU HIP engine (`hip/`). |
| `src/models/glimmer/` | Glimmer chat template, ATEM tool-call parser, channels, cache frames, and CPU reference. |
| `src/models/qwen4/` | Swift Qwen4 layout, CPU reference, and DFlash2 reference. |
| `src/models/deepseek/` | DeepSeek V4.1 offline CPU reference and virtual-GPU residency simulators. |
| `src/hip/` | Swift 2-GPU HIP engine, DFlash2 drafter, and legacy bringup guard (`guard.py`). |
| `src/serve.py`, `src/chat_api.py`, `src/chat_model.py` | FastAPI OpenAI-compatible HTTP server, streaming SSE, and request validation. |
| `src/supervisor.py` | Portable ROCm worker supervisor with non-blocking thermal monitoring. |
| `benchmarks/` | HIP executables, offline test runner (`check.py`), and live service smoke suites. |
| `tests/` | Offline C++ and Python unit tests covering parsers, kernels, API, and supervisors. |
| `systemd/` | Example `systemd` user service units for continuous local serving. |
