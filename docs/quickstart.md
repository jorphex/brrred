# Build and serve a model

Follow these steps to verify your toolchain, compile the HIP binaries, start the OpenAI-compatible HTTP server, and send a chat request.

## Run the offline test suite

Run the offline check script to confirm that C++ compilation and Python dependencies work before you touch a GPU.

```bash
python3 -B benchmarks/check.py
```

The command compiles the CPU library and test binaries, runs `ruff` and static invariants, and passes all 14 CTest suites.
You should see `100% tests passed, 0 tests failed out of 14` at the end of the output.

## Build the HIP production binaries

Configure CMake for `gfx1201` with `Release` optimization, then compile the four target binaries.

```bash
cmake -S . -B build-prod \
	-DCMAKE_BUILD_TYPE=Release \
	-DENGINE_BUILD_HIP=ON \
	-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
	-DCMAKE_HIP_ARCHITECTURES=gfx1201

cmake --build build-prod \
	--target engine-hy41-target engine-nemochonk-target engine-glimmer-long engine-swift-target engine-qwen3-embed engine-qwen3-embed-cpu \
	-j8
```

Check that the production binaries exist in `build-prod/`.

```bash
ls -lh build-prod/engine-hy41-target build-prod/engine-nemochonk-target build-prod/engine-glimmer-long build-prod/engine-swift-target build-prod/engine-qwen3-embed build-prod/engine-qwen3-embed-cpu
```

## Find your GPU PCI addresses

List the AMD GPU PCI addresses on your host so you can pass them to `--gpus`.

```bash
lspci -D -d 1002: | grep -E 'VGA|Display'
```

Each line starts with a PCI address such as `0000:01:00.0`.

## Start the HTTP server

When you omit `--supervisor`, `src.serve` runs in 262,144-token production mode with `src/supervisor.py`.
It automatically resolves `--binary` from `build-prod/` and discovers AMD GPUs from `/sys/bus/pci/devices`.
The supervisor checks GPU temperatures adaptively (0.5 s at `>= 90 C`, 1 s while active, 5 s / 30 s at idle), aborts the worker at 108 C, and allows other workloads to share the same GPU.

### Serve HY4.1 Flash on three GPUs

Pass the HY4.1 safetensors model directory (DFly 2.1 weights and ViT weights are auto-detected from the same directory).

```bash
python3 -B -m src.serve hy41 \
	/path/to/HY4.1-Flash-MXFP4 \
	--max-concurrent 4 \
	--cache-ram-gb 24 \
	--no-auth \
	--any-model \
	--queue-size 4 \
	--warm \
	--port 8091
```

### Serve Mistral NemoChonk 95B on three GPUs

Pass the target GGUF, the MTP draft GGUF, and your caching and server flags.

```bash
python3 -B -m src.serve nemochonk \
	/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
	--draft /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
	--checkpoint-step 4096 \
	--cache-ram-gb 16 \
	--cache-generated \
	--no-auth \
	--any-model \
	--queue-size 2 \
	--warm \
	--port 8091
```

Wait until `/ready` returns HTTP 200.
With `--warm`, cold weight loading across three GPUs finishes in about 13 seconds automatically on startup.
NemoChonk uses 3-GPU Tensor/Expert Parallelism when full P2P is available and automatically falls back to 3-GPU Pipeline Parallelism on non-P2P hosts (or when `ENGINE_NEMOCHONK_PP=1` is set).

To apply a GGUF v3 LoRA adapter (`F16` or `F32`) at runtime without modifying base weights, add `--lora` (and optional `--lora-scale`, default `1.0`):

```bash
python3 -B -m src.serve nemochonk \
	/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
	--draft /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
	--lora /path/to/adapter.gguf \
	--lora-scale 1.0 \
	--warm \
	--port 8091
```

### Serve Muse Glimmer 1.5 30B on one or two GPUs

Set `ENGINE_API_KEY` if you want bearer authentication on loopback.
Pass one GPU PCI address for 1-GPU mode, or two addresses with `--gpus` to enable 2-GPU TP=2 (add `--sample-depth 7` for full DFlash2 speed).

```bash
ENGINE_API_KEY=local-secret python3 -B -m src.serve glimmer \
	/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
	--draft /path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
	--gpus 0000:01:00.0,0000:02:00.0 \
	--sample-depth 7 \
	--checkpoint-step 4096 \
	--cache-slots 4 \
	--cache-generated \
	--warm \
	--port 8019
```

### Serve Swift Qwen4 35B A3B on two GPUs

Pass the first GGUF shard and the DFlash2 draft GGUF.

```bash
ENGINE_API_KEY=local-secret python3 -B -m src.serve swift \
	/path/to/Swift-Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
	--draft /path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf \
	--warm \
	--port 8020
```

### Serve Qwen3-Embedding-8B on one GPU

Start the OpenAI-compatible `/v1/embeddings` server with `src.embed_serve`.

```bash
python3 -B -m src.embed_serve \
	/path/to/Qwen3-Embedding-8B-Q8_0.gguf \
	--gpu 0000:01:00.0 \
	--no-auth \
	--port 8092
```

## Verify the running server

Check liveness and readiness on the port you chose.

```bash
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
```

`/health` returns `{"status":"ok"}` and `/ready` returns `{"ready":true}` once weights are resident on the GPUs.

Send a chat completion request.

```bash
curl -fsS http://127.0.0.1:8091/v1/chat/completions \
	-H "Content-Type: application/json" \
	-d '{
		"messages": [{"role": "user", "content": "Return the sum of 17 and 25."}],
		"temperature": 0,
		"reasoning_effort": "low",
		"max_completion_tokens": 64
	}'
```

The response includes `choices[0].message.content`, optional `choices[0].message.reasoning_content`, `usage`, and `timings`.
If you enabled bearer authentication, add `-H "Authorization: Bearer local-secret"` and set `"model"` to the model ID listed in [HTTP API and CLI reference](api-reference.md).

## Run as a systemd user service

Example unit files live in `systemd/localllm-engine-nemochonk.service`, `systemd/localllm-engine-glimmer.service`, and `systemd/localllm-engine-embed.service`.

1. Copy the unit file to `~/.config/systemd/user/` and update the model paths and `--gpus` list.
2. Reload the user daemon and start the service.

```bash
systemctl --user daemon-reload
systemctl --user enable --now localllm-engine-nemochonk.service
```

3. Confirm that the service is active and listening.

```bash
systemctl --user status localllm-engine-nemochonk.service
curl -fsS http://127.0.0.1:8091/ready
```
