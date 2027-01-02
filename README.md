<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brrred-final-horizontal.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brrred-final-horizontal-light.svg">
    <img src="assets/brrred-final-horizontal-light.svg" alt="brrred" width="320">
  </picture>
  <p><strong>Making AMD GPUs go brrr.</strong> High-performance native HIP LLM inference for AMD RDNA4 (<code>gfx1201</code>) GPUs.</p>
</div>

`brrred` runs large language models and embedding models on AMD RDNA4 (`gfx1201`) GPUs with native HIP kernels and an OpenAI-compatible HTTP server.
It has zero runtime dependencies on GGML or `llama.cpp`.

*Independent project; not affiliated with or endorsed by AMD.*

## Supported models

All GPU chat models keep weights and a 262,144-token context window resident in VRAM (no CPU/RAM weight offload, except Swift's host-RAM PLE tables). Throughput numbers below were measured on Linux with ROCm on the same 3× AMD Radeon AI PRO R9700 host (32 GiB each, PCIe 4.0 x4) against upstream `llama.cpp` ROCm builds.

| Model | GPUs / VRAM | Quantization | `brrred` Prefill | `llama.cpp` Prefill | `brrred` Decode | `llama.cpp` Decode |
| --- | --- | --- | --- | --- | --- | --- |
| HY4.1 Flash (MXFP4) | 3 (~94 GiB across 3×32 GiB + pinned-host embed + NVMe BF16 Engram) | MXFP4 + MXFP8 + DFly 2.1 + DSA (262K paged pool) | 2,689 to 2,766 tok/s (2K–65K deterministic `kMaxTile=1024`, native `v_cvt_pk_f32_fp8`; chunked prefill `445 ms` max ITL) | 662 to 951 tok/s (IQ4_XS) | 112 to 140 tok/s solo (`137 tok/s` think, `116 tok/s` at 65K; **`173–174 tok/s` 2× / `222–223 tok/s` 4×** batched DFly+target) | 13 to 24 tok/s (IQ4_XS, no drafter) |
| Qwen3-Embedding-8B | 1 GPU (~9 GiB) or CPU (`--cpu`, AVX2/OpenMP) | Q8_0 | 22 ms short / 2,904 tok/s batch GPU; 324 ms short / 57 tok/s batch CPU (`1.5×`, cosine >= 0.9997) | — | Not applicable | Not applicable |

### Other supported models

Maintained and tested in CI, with no active optimization work planned.

| Model | GPUs / VRAM | Quantization | `brrred` Prefill | `llama.cpp` Prefill | `brrred` Decode | `llama.cpp` Decode |
| --- | --- | --- | --- | --- | --- | --- |
| Mistral NemoChonk 95B A7B | 3 (~63 GiB across 3×32 GiB) | MXFP4 + MTP `blk.40` | 3,890 to 4,082 tok/s live HTTP (3,255 at 245K; 4,757 to 4,912 raw CLI) | 904 to 981 tok/s (625 at 245K) | 160 to 197 tok/s (TP=3 MTP-2; 114 at 245K) | 33 to 35 tok/s (26.6 at 245K, MTP off) |
| Muse Glimmer 1.5 30B | 1 (1×32 GiB; or 2 with TP=2) | INT4 Q4_K + DFlash2 | 1,531 tok/s (1 GPU) / 1,800 to 1,843 tok/s (2× TP=2) | 1,176 to 1,245 tok/s (792 at 245K) | 98 to 143 tok/s (1 GPU) / 191 to 212 tok/s solo TP=2 (252 B=2, 209 B=4) | 52 to 98 tok/s (42 at 245K) |
| Swift Qwen4 35B A3B | 2 (2×32 GiB + host RAM PLE) | Q8_0 + DFlash2 | 2,864 to 3,472 tok/s | 4,347 tok/s (210K) | 121 to 534 tok/s | 81 to 128 tok/s |

Production features across chat models include OpenAI `/v1/chat/completions`, SSE streaming, `reasoning_content`, tool calls (NemoChonk, Glimmer, and HY4.1), `json_schema`, exact `logprobs`/`top_logprobs` and `continue_final_message`, native vision (OpenAI `image_url` on Glimmer TP=2 with `--mmproj` FP16 WMMA ViT and on HY4.1), multi-slot concurrency (`--max-concurrent 1..4` on Glimmer TP=2 and HY4.1), runtime GGUF v3 LoRA (`--lora` on NemoChonk with multi-LoRA stacking and on Glimmer TP=2), opt-in load-time biprojected abliteration (`--abliterate` on HY4.1), RAM LRU prefix cache with per-slot checkpoints (`--cache-ram-gb`), and automatic PP=3 fallback when P2P is unavailable. Embeddings serve OpenAI `/v1/embeddings` (4,096-dim L2-normalized vectors) on GPU or CPU (`--cpu`).

## Documentation

Each guide covers one topic.

- [Build and serve a model](docs/quickstart.md): Build the binaries, start the HTTP server, send a first request, and install a `systemd` user service.
- [HTTP API and CLI reference](docs/api-reference.md): Look up HTTP endpoints, request fields, streaming events, and `src.serve` flags.
- [Architecture and design decisions](docs/architecture.md): Read how the HIP engines, speculative drafters, cache pools, and supervisor work.
- [Testing and verification](docs/testing-and-benchmarks.md): Run the offline C++ and Python test suite, live GPU service checks, and hardware probes.

## Prerequisites

Install these packages before you build or serve models.

- AMD RDNA4 (`gfx1201`) GPU(s) on Linux with ROCm and `/opt/rocm/llvm/bin/clang++` (32 GiB cards for 262K chat models; 16+ GiB card for `Qwen3-Embedding-8B`).
- CMake, Ninja or Make, a C++20 compiler, and ICU development libraries (`libicu-dev`).
- Python 3.11 or newer (`pip install -e ".[dev]"`).
