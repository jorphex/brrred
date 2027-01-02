# HTTP API and CLI reference

This page lists the HTTP endpoints, chat completion fields, and `src.serve` command-line flags.

## Model identifiers

Each model family registers one default model ID in `src/chat_model.py`.

| Family argument | Default model ID |
| --- | --- |
| `hy41` | `hy41-flash-mxfp4` |
| `nemochonk` | `nemochonk-nano-95b-mxfp4` |
| `glimmer` | `muse-glimmer-1.5-30b-int4` |
| `swift` | `swift-qwen4-35b-q8` |

When you start the server with `--any-model`, `POST /v1/chat/completions` accepts an omitted `model` field or any string value.

## Authentication

By default, `src.serve` requires the `ENGINE_API_KEY` environment variable and validates `Authorization: Bearer <key>` on `/v1/*` routes.
Pass `--no-auth` to disable bearer checks on loopback.

## HTTP endpoints

The HTTP server exposes nine routes.

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/health` | HTTP 200 while the HTTP server process is alive. |
| `GET` | `/ready` | HTTP 200 with `{"ready":true}` when GPU weights are resident, or HTTP 503 while loading or stopped. |
| `GET` | `/metrics` | JSON object with last request throughput, cached token count, GPU temperature, free VRAM, and queue counts. |
| `GET` | `/v1/models` | OpenAI-compatible list containing the configured model ID. |
| `GET` | `/v1/models/{model_id}` | Single model metadata object, or HTTP 404 if the ID does not match. |
| `GET` | `/props` | `llama-server`-compatible metadata JSON including `default_generation_settings.n_ctx` (`262144`) and `model_alias`. |
| `POST` | `/tokenize` | Tokenizes raw text (`content` or `prompt`) or a chat request (`messages`, optional `tools`/`reasoning_effort`) and returns `{"tokens":[...],"count":N}` without touching the GPU. |
| `POST` | `/detokenize` | Decodes `{"tokens":[...]}` to `{"content":"..."}` without touching the GPU. |
| `POST` | `/v1/chat/completions` | Non-streaming JSON completion or `text/event-stream` Server-Sent Events when `stream` is `true`. |

## Chat completions request fields

`POST /v1/chat/completions` accepts these fields.

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `model` | string | Required unless `--any-model` | Must match the configured model ID unless `--any-model` is set. |
| `messages` | array | Required | Objects with `role` (`system`, `developer`, `user`, `assistant`, or `tool`) and `content`. Assistant messages also accept `reasoning_content` and `tool_calls`. When Glimmer is started with `--mmproj` or when serving HY4.1, `user` and `tool` messages also accept OpenAI multimodal content arrays with `image_url` / `image` / `input_image` parts (base64 data URLs or HTTP(S) URLs; local `file://` paths are rejected). |
| `max_completion_tokens` | integer | Server limit | Maximum generated tokens. `max_tokens` is accepted as an alias. |
| `temperature` | number | `1` | `0` for greedy decoding, or `0.01` to `2`. |
| `top_p` | number | `0.95` | Nucleus probability from `0.001` to `1`. |
| `top_k` | integer | `64` (NemoChonk), `20` (Glimmer/Swift) | `20` on Swift; `1` to `64` on Glimmer; `1` to `64` on NemoChonk (`0` or `-1` maps to `64`, higher values clamp to `64`). |
| `min_p` | number | `0` | Native min-P probability threshold (`0` to `1`) on NemoChonk production mode. |
| `seed` | integer | Random | Unsigned 32-bit integer (`0` to `4294967295` on Swift, `0` to `4294967294` on Glimmer and NemoChonk). |
| `presence_penalty` | number | `0` | Supported on Swift sampled decode (`0` to `2`). Ignored on NemoChonk; must be `0` on Glimmer. |
| `reasoning_effort` | string | Model default | `off`/`none`/`no_think`, `minimal`, `low`, `medium`, `high`, `xhigh`/`max`. On HY4.1, `off`/`none`/`no_think` disables `<think>` emission. On NemoChonk, native levels are `low`, `high`, and `max` (`none`/`off`/`minimal` map to `low`, `medium` to `high`, `xhigh` to `max`). Also accepts `reasoning.effort` and `chat_template_kwargs.reasoning_effort` as fallbacks. |
| `continue_final_message` | boolean | `false` | NemoChonk, Glimmer, and HY4.1 production modes: when the last message has `role: "assistant"`, omits the trailing turn-end token (and skips the reasoning block) so generation continues directly from the assistant prefix. |
| `logprobs` | boolean | `false` | NemoChonk, Glimmer, and HY4.1 production modes: returns exact vocab-wide log-probabilities (computed on unpenalized logits) in `choices[0].logprobs.content`. |
| `top_logprobs` | integer | Omitted | `0` to `20` (requires `logprobs: true`). Number of top alternative tokens and log-probabilities returned per generated content token. |
| `stream` | boolean | `false` | Streams OpenAI-compatible SSE chunks ending with `data: [DONE]`. |
| `stream_options` | object | Omitted | Set `{"include_usage": true}` to emit a final usage and timings chunk before `[DONE]`. |
| `stop` | string or array | Omitted | Up to 4 stop strings. |
| `tools` | array | Omitted | OpenAI function tool definitions (`type: "function"`). Supported on HY4.1, Glimmer, and NemoChonk. |
| `tool_choice` | string or object | `"auto"` | `"auto"` or `"none"` on Glimmer; NemoChonk also accepts `"required"` and named function objects. |
| `parallel_tool_calls` | boolean | `true` | Controls whether multiple tool calls are allowed in one turn. |
| `response_format` | object | `{"type": "text"}` | Supports `text`, `json_object`, and `json_schema` in production mode across all models. |

When `--any-model` is enabled, common client fields such as `cache_prompt`, `repeat_penalty`, `n: 1`, `user`, and `frequency_penalty: 0` are accepted without returning HTTP 400.

## Chat completions response fields

Each completion response includes standard OpenAI fields plus these details and extensions.

- `choices[0].message.reasoning_content`: Separate reasoning text when thinking is enabled. In streaming mode, reasoning arrives in `choices[0].delta.reasoning_content`.
- `choices[0].logprobs.content`: Exact token log-probabilities and `top_logprobs` when `logprobs: true` is requested on NemoChonk or Glimmer.
- `usage.prompt_tokens_details.cached_tokens`: Number of prompt tokens served from the KV and SSM prefix cache.
- `timings`: `llama.cpp`-compatible timing block with `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, and `cache_n`.

## Server CLI flags

Run `python3 -B -m src.serve <family> <model> [flags]`.

| Flag | Applies to | Description |
| --- | --- | --- |
| `family` | All | Positional argument: `hy41`, `nemochonk`, `glimmer`, or `swift`. |
| `model` | All | Positional path to the target model (safetensors directory for `hy41`, GGUF file for `nemochonk`/`glimmer`, first shard for `swift`). |
| `--binary PATH` | All | Path to the compiled native HIP executable. Defaults to `build-prod/engine-<family>-target` (`engine-glimmer-long` for Glimmer). |
| `--supervisor PATH` | All | Custom supervisor executable. Defaults to `src/supervisor.py`. |
| `--draft PATH` | All | Path to the matching MTP (`nemochonk`) or DFlash2 (`glimmer`, `swift`) GGUF file. |
| `--mmproj PATH` | Glimmer (TP=2) | Path to `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` for native HIP vision (`image_url`). Requires 2 `--gpus` and `--max-concurrent > 1`. |
| `--lora PATH` | NemoChonk, Glimmer (TP=2) | Path to a GGUF v3 LoRA adapter file (`F16` or `F32`, applied at runtime). NemoChonk also accepts comma-separated paths for multi-LoRA stacking. |
| `--lora-scale FLOAT` | NemoChonk, Glimmer (TP=2) | Multiplier applied on top of `adapter.lora.alpha / rank` (or comma-separated per-adapter scales on NemoChonk). Default is `1.0`. |
| `--abliterate PATH` | HY4.1 | Opt-in path to a refusal-direction `.npz` (`r_biproj`, `snr`) for load-time norm-preserving biprojected abliteration of `o_proj`, `sh_down`, and `r_up` weights (`0%` runtime overhead, `0` extra VRAM). |
| `--abliterate-strength FLOAT` | HY4.1 | Abliteration projection strength multiplier (`0.0` to `2.0`, default `1.0`). |
| `--serve-production` | All | Enables 262,144-token production serving. Enabled by default when `--supervisor` is omitted. |
| `--gpus BDF[,BDF...]` | All | Comma-separated PCI addresses, primary GPU first. Auto-discovered from `/sys/bus/pci/devices` when `--supervisor` is omitted. |
| `--host ADDR` | All | TCP bind address. Default is `127.0.0.1`. |
| `--port INT` | All | TCP listen port. Default is `8000`. |
| `--warm` | Production | Pre-loads GPU weights on startup so `/ready` returns HTTP 200 automatically. |
| `--queue-size INT` | All | Maximum queued requests beyond active slots. Default is `0`. |
| `--max-concurrent INT` | Glimmer (TP=2), HY4.1 | Maximum concurrent active requests (`1` to `4`, default `1`). Enables multi-slot KV pool and batched multi-slot decode + draft on Glimmer TP=2, and paged 262K MLA KV pool (`256 × 1024`-tok blocks) + batched multi-slot DFly/verify + chunked prefill interleaving on HY4.1. |
| `--max-output-tokens INT` | Production | Ceiling for generated tokens per request. Default is `16384`. |
| `--checkpoint-step INT` | Glimmer, NemoChonk | Prompt checkpoint interval in tokens (`4096` or `8192`). Default is `0` (last anchor only). |
| `--cache-slots INT` | Glimmer, NemoChonk | Number of cached conversation slots including the active slot. Default is `1`. |
| `--cache-ram-gb INT` | NemoChonk, Glimmer, HY4.1 | Host-RAM LRU prefix-cache pool budget in GiB (`0` to `64`). Overrides `--cache-slots`. |
| `--cache-generated` | Glimmer, NemoChonk | Retains generated-token state for reuse on the next turn. |
| `--no-auth` | All | Disables bearer token authentication on loopback. |
| `--any-model` | All | Accepts omitted or arbitrary `model` values and lenient client fields. |
| `--sample-depth INT` | Glimmer | DFlash2 proposals per sampled round. Default is `4`. |
| `--mirror` | Glimmer | Mirrors 26 layers on a second GPU for faster long prefill. |
| `--mirror-three` | Glimmer | Mirrors 18 layers per peer across two peer GPUs. |
| `--prefill-chunk INT` | Glimmer, Swift | Prefill tile size (`14` or `28` for Swift, `32` or `128` for Glimmer). |
| `--swift-context INT` | Swift | Non-production total context size (`4096`, `8192`, `16384`, or `32768`). |
| `--resident` | Glimmer | Legacy resident mode (requires a custom `--supervisor`). |
| `--reuse-prefix` | Glimmer | Reuses complete prompt blocks in legacy resident mode. |

## Embeddings server (`src.embed_serve`)

Run `python3 -B -m src.embed_serve <model> [flags]` to serve OpenAI-compatible 4,096-dimensional L2-normalized embeddings for `Qwen3-Embedding-8B-Q8_0.gguf`.

| Endpoint | Response |
| --- | --- |
| `GET /health` | HTTP 200 with `{"status":"ok"}`. |
| `GET /ready` | HTTP 200 with `{"ready":true}` once weights are loaded on the GPU. |
| `GET /v1/models` | Lists `qwen3-embedding-8b` first, then the loaded GGUF filename (e.g. `Qwen3-Embedding-8B-Q8_0.gguf`). Both IDs refer to the same model. |
| `POST /v1/embeddings` | Accepts `input` (a string or non-empty list of strings, up to 4,096 tokens each) and optional `model`. Packs batch items into one GPU forward pass and returns `data`, `model`, and `usage`. |

| Flag | Description |
| --- | --- |
| `model` | Positional path to `Qwen3-Embedding-8B-Q8_0.gguf`. |
| `--binary PATH` | Path to `engine-qwen3-embed`. Defaults to `build-prod/engine-qwen3-embed`. |
| `--gpu BDF` | Single GPU PCI address. Auto-discovered from `/sys/bus/pci/devices` if omitted. |
| `--host ADDR` | TCP bind address. Default is `127.0.0.1`. |
| `--port INT` | TCP listen port. Default is `8092`. |
| `--no-auth` | Disables bearer token authentication. |
