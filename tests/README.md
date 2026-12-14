# Tests

Two-stage test pipeline covering both the TRT and ORT backends.

## Prerequisites

```bash
uv sync --group dev   # installs pytest, onnx, torch, torchvision, numpy, pillow
```

Test models: YOLOX (Apache-2.0, pinned + sha256-verified download) and torchvision MobileNetV2 (BSD-3). Set `OAAX_CALIB_DIR` to a folder of `.jpg` images for realistic INT8 calibration (default: synthetic images).

Docker must be running. The TRT backend additionally requires `--gpus all` access.

| Backend | Docker image env var | Default image (`<VERSION>` = repo `VERSION` file) |
|---|---|---|
| TRT | `NVIDIA_TRT_TOOLCHAIN_IMAGE` | `oaax-nvidia-tensorrt-toolchain:<VERSION>` |
| ORT | `NVIDIA_ORT_TOOLCHAIN_IMAGE` | `oaax-nvidia-toolchain:<VERSION>` |

Override the image with the env var if you have a different version locally, e.g.:
```bash
export NVIDIA_ORT_TOOLCHAIN_IMAGE=oaax-nvidia-toolchain:1.3.0
```

---

## Stage 1 — Model conversion

Converts ONNX models via the Docker toolchain and caches results in `tests/compiled_models/<backend>/`.

```bash
# Both backends
uv run python -m tests.stage1

# One backend only
uv run python -m tests.stage1 --backend trt
uv run python -m tests.stage1 --backend ort

# Smoke test only (identity model, fast)
uv run python -m tests.stage1 --smoke-only
```

Converted models are cached — re-running stage1 skips models that already exist.

---

## Stage 2 — Benchmarking

Benchmarks compiled models using the OAAX v2 runtime library. Requires stage1 to have run first.

```bash
uv run python -m tests.stage2 --backend trt \
  --runtime-lib tensorrt/runtime-library/build/NVIDIA_TENSORRT/x86_64/Ubuntu/22.04/library-cuda_13/bin/libRuntimeLibrary.so

uv run python -m tests.stage2 --backend ort \
  --runtime-lib onnxruntime/runtime-library/build/bin/libRuntimeLibrary.so
```

The `inference_test` binary is built automatically on first run from `tests/runtime/`. Pass `--skip-build` to skip this if it is already built.

### Options

| Flag | Default | Description |
|---|---|---|
| `--backend trt\|ort` | `trt` | Which backend to benchmark |
| `--runtime-lib PATH` | auto-detected | Path to `libRuntimeLibrary.so` or its directory |
| `--runs N` | `100` | Number of benchmark iterations |
| `--warmup N` | `10` | Number of warmup iterations |
| `--models LIST` | all | Comma-separated subset of model names |
| `--csv PATH` | — | Write results to a CSV file |
| `--skip-build` | off | Skip rebuilding `inference_test` |
| `--log-level N` | `3` | Runtime log verbosity (0 = silent, 4 = trace) |

---

## Testing the ORT runtime on Windows

Everything below runs directly on a Windows machine with an NVIDIA GPU and a matching
CUDA Toolkit install — no Docker/Python required. Use an **x64 Native Tools Command
Prompt for VS** (the plain Developer Command Prompt defaults to x86 and produces a
32-bit exe that fails to load the DLL).

```bat
REM 1. Build the runtime DLLs (CUDA 11/12/13, all three by default)
cd onnxruntime\runtime-library
.\build-runtimes.bat
REM DLLs land in build\bin\Release\ (last CUDA version built) and artifacts\Windows\cuda_<N>\

REM 2. Run the no-GPU load/dependency diagnostic first
cd ..\..\tests\runtime
cl /W4 windows_load_test.c
.\windows_load_test.exe ..\..\onnxruntime\runtime-library\artifacts\Windows\cuda_12\RuntimeLibrary.dll --init --cuda-version 12
```

`windows_load_test.c` checks PE bitness, that bundled MSVC/ORT DLLs resolve from the
runtime's own folder, that the (unbundled) CUDA Toolkit DLLs resolve from PATH, CWD
writability, all nine OAAX v2 exports, and an init/cleanup round-trip — see the file
header for details.

Always pass a model path to `robustness_test` (Linux: built by `tests/runtime/build-tests.sh`): without one, `model_states`/`output_names`
stay empty for the whole run and its strongest check (load → cleanup → re-init → reload,
covering the `get_output_names()` ORT-allocator/`free()` mismatch that crashed
`mediaserver.exe`) never actually executes.

---

## Running pytest directly

```bash
# All tests, both backends
uv run pytest tests/

# One backend only
uv run pytest tests/ -k trt
uv run pytest tests/ -k ort

# Specific test class
uv run pytest tests/test_yolox.py::TestModelConversion -k ort
```

Tests that require a backend not available on the machine are automatically skipped.

`queue_test` (`tests/runtime/queue_test.cpp`) covers the runtime's queues and request validation (AIMP-1584): 64 live and 600 short-lived producer threads, malformed requests rejected at enqueue, dropping old results instead of blocking, a blocked `retrieve_output(-1)` waking on cleanup, enqueue racing a model reload, and (with a second model argument) a never-finishing request not wedging reload/cleanup. Run `./queue_test data/relu_1x4.onnx [data/loop_x.onnx]` (a 72-byte float `x[1,4]` → `y` ReLU model, in `tests/runtime/data/`).
