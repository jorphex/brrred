# Testing and verification

Use these procedures to run offline unit tests, live GPU service checks, and hardware probes.

## Run offline checks

Run `benchmarks/check.py` after any code or documentation change.
This script does not require GPUs or model weight files.

```bash
python3 -B benchmarks/check.py
```

The script runs `ruff` on all Python sources, runs static HIP/hygiene invariants (`tests/test_hip_invariants.py`), builds the CPU CMake targets in a temporary directory, and executes all 14 CTest targets.

To run the Python unit test suite with `pytest`, run the following command.

```bash
pytest -q tests/
```

## Run the live NemoChonk smoke suite

Stop any running service that occupies the target GPUs, then run the 4-stage live verification module.

```bash
python3 -B -m benchmarks.nemochonk_service \
	--binary build-prod/engine-nemochonk-target \
	--gpus 0000:01:00.0,0000:02:00.0,0000:03:00.0
```

The module starts a temporary production server and checks four areas in sequence:

1. Health, readiness, metrics, and model listing endpoints.
2. Greedy and sampled text completions, streaming SSE, and `reasoning_content` separation.
3. Multi-turn prompt caching, generated-suffix reuse, checkpoint restoration, and conversation slot switching.
4. Tool-call parsing, parallel tool calls, cancellation, and `json_schema` structured outputs.

## Run the live Glimmer smoke suite

Pass the Glimmer binary and GPU PCI address to the Glimmer verification module.
Add `--soak` if you want to include six idle intervals totaling over 15 minutes.

```bash
python3 -B -m benchmarks.glimmer_service \
	--binary build-prod/engine-glimmer-long \
	--gpus 0000:01:00.0
```

The module verifies streaming completions, tool calls, prefix reuse, and checkpoint restoration against uncached output.

## Run CPU reference and model layout checks

Run individual CTest targets directly from a build directory when iterating on a single model family.

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j8
ctest --test-dir build-cpu --output-on-failure -R nemochonk-mxfp4
```

Replace `nemochonk-mxfp4` with any CTest name: `reference`, `glimmer-q4`, `glimmer-long`, `glimmer-frames`, `hy41-unit`, `q8-indexing`, `q8-verify`, `swift-moe`, `swift-index`, `swift-ple`, `swift-selection`, `probe-options`, or `native`.

## Inspect compiled GPU assembly without running on a GPU

Build the HIP target and disassemble the device code with `llvm-objdump` to check register pressure, spills, and WMMA instruction selection.

```bash
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1201 \
	build-prod/engine-nemochonk-target | grep -E 'v_wmma|scratch_' | head -n 40
```

## Run a supervised hardware probe

Build `engine-probe` when you want to verify ROCm device visibility, VRAM allocation, and PCIe P2P access on a new host.

```bash
cmake --build build-prod --target engine-probe -j8
./build-prod/engine-probe --help
```
