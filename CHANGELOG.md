# Changelog

All notable changes to this project are documented here. Versions are listed newest first.

---

## Unreleased

### Fixed
- ORT runtime: input and output queues are now bounded mutex queues instead of `moodycamel::ConcurrentQueue::try_enqueue`. That queue cannot allocate and pins one 32-slot block per producer thread; on aarch64 the pinned blocks of dead threads are never recycled, so after about 32 distinct producer threads every `runtime_enqueue_input` failed for good ("Failed to enqueue input tensors", zero throughput, idle GPU) (AIMP-1584)
- ORT runtime: `runtime_enqueue_input` validates the request (tensor count, name, data type, rank, shape, buffer size) against the model's inputs and rejects a bad one with `INVALID_TENSOR` / `TENSOR_SHAPE_MISMATCH` / `TENSOR_TYPE_MISMATCH`. Before, a bad request was accepted and lost, and null `shape` / `data` / `tensors` crashed the host
- ORT runtime: nothing blocks on a slow or absent consumer. When the output queue is full the oldest result is dropped (a warning is logged) instead of stalling the model's inference thread, so one model's backlog cannot starve another; a full input queue makes `runtime_enqueue_input` return an error that stays the caller's
- ORT runtime: one request that never finishes (a bad input, a hung kernel) can no longer hang `runtime_cleanup` / `runtime_load_models` and, with them, every model: stop sets ORT's terminate flag, waits up to 5 s, then abandons the stuck thread and keeps its session alive. While an abandoned inference still runs, `runtime_load_models` returns an error at once instead of blocking behind the busy device (on a GB10 a 40 s GPU job delayed the next session creation by about 45 s). Known limit: exiting the host process while an abandoned inference is still executing on the GPU can crash at exit, because CUDA/ORT are torn down under the running thread
- ORT runtime: `requests_in_flight` in `runtime_get_info` counts accepted and not yet retrieved requests; a blocked `runtime_retrieve_output(-1)` wakes on `runtime_cleanup`; `runtime_enqueue_input` no longer races `runtime_load_models` (use-after-free) and returns `MODEL_NOT_LOADED` while models reload; `runtime_get_error` no longer races on the error string; an output with an unmappable type no longer leaks

## 2.0.1 — 2026-11-22

### Fixed
- ORT runtime: ONNX Runtime logger lowered from WARNING to ERROR. Its default logger writes to stderr (syslog under the Nx Mediaserver) regardless of `log_level`, and `VerifyOutputSizes` warned on almost every frame for models with fewer detections than their declared maximum, filling the disk (AIMP-1596)

## 2.0.0 — 2026-10-30

### Changed
- Native TensorRT backend (`tensorrt/`): engines are compiled ahead of time by the conversion toolchain on the deployment GPU, and the runtime loads `.trt` files directly (no ONNX Runtime); adds DGX Spark / Grace (`AARCH64_SBSA`) support. The ONNX Runtime backend (`onnxruntime/`) remains alongside it
- Both runtimes implement the OAAX v2 C API (`runtime_init(Config)`, `runtime_load_models`, `runtime_enqueue_input`, `runtime_retrieve_output`, `runtime_cleanup`, `runtime_get_*`), including multi-model loading
- TRT runtime runs inference on a concurrent slot pool with configurable in-flight requests
- ORT runtime exports only the OAAX v2 API (linker version script / `.def` file); ORT-internal symbols no longer leak into the host process
- Test suite uses Apache-2.0 YOLOX models (`yolox_nano`, `yolox_tiny`, `yolox_s`) and MobileNetV2 instead of Ultralytics YOLOv8/YOLO11 (AGPL-3.0); INT8 calibration uses synthetic images unless `OAAX_CALIB_DIR` points to real ones
- Test toolchain image tags follow the repo `VERSION` file
- Release process: a release is uploaded to the bucket only when a `vX.Y.Z` tag (matching `VERSION`, on `main`) is pushed, and keys under `<VERSION>/` are written once and never overwritten. Pull requests still upload to `<branch>/` for testing; pushes to `main` upload nothing. Uploads moved out of the build jobs into `scripts/publish-artifacts.sh`, the Windows ORT runtime archives are handed to a Linux job as a GitHub artifact and uploaded with `s3cmd` instead of `s5cmd`

### Added
- TensorRT 11 support in the TRT conversion toolchain and runtime build matrix (TRT 10 and 11 packages)
- ORT runtime packages bundle cuDNN (CUDA 11/12/13, Linux and Windows); ORT `AARCH64_SBSA` (DGX Spark / Grace, CUDA 13) platform
- `perf_mode` and `log_stdout` runtime config keys; `optimization_level` and `avg_timing` toolchain config keys

### Documentation
- README for the ONNX Runtime runtime library

### Removed
- `system-scanner/` utility
- `ultralytics` dev dependency and the YOLOv8/YOLO11 test models

### Fixed
- ORT: `libonnxruntime_providers_cuda.so` RUNPATH rewritten to `$ORIGIN` so its cuDNN dependency resolves once deployed
- ORT: output names are freed with the CRT allocator (fixes a Windows host crash), dangling `Ort::TypeInfo` use-after-free in `runtime_load_models`, spdlog async thread pool joined on cleanup (DLL could not be unloaded on Windows)
- ORT runtime builds again on Linux and Windows: C++17 is now set explicitly, and hardware detection uses the CUDA driver API (`nvcuda.dll` / `libcuda.so.1`) loaded dynamically — no CUDA headers/libs needed at build time, no hard CUDA dependency at load time, no CUDA context created (and no GPU memory reserved) during `runtime_init`
- MSVC compile error on the OAAX API exports: functions are now exported via a `.def` file instead of `__declspec(dllexport)` (conflicted with the plain declarations in `interface.h`)
- Runtime no longer terminates the host process when the log file cannot be created (e.g. Windows services with an unwritable working directory); it falls back to console-only logging with an unconditional console notice
- On Windows the default log file is created in the temp directory with a per-process name instead of `runtime.log` in the working directory
- Crash of the host process at exit (static destruction of the ONNX Runtime environment, inference threads, and async logger); process-lifetime globals are now intentionally leaked and released only by `runtime_cleanup()`
- C++ exceptions can no longer escape the OAAX C API boundary or the inference thread (including non-numeric config values, which now return an error status)
- A failed `runtime_init` no longer leaks settings into the next attempt, and `runtime_cleanup` resets all state even if model teardown fails
- `build-runtimes.bat` now propagates build failures, so the Windows CI job fails at the compile step instead of at artifact upload

### Added
- `tests/runtime/robustness_test.cpp` covering the failure modes above

---

## 1.4.0 — 2026-05-14

### Added
- ONNX Runtime (ORT) backend alongside native TensorRT: conversion toolchain and runtime library for Linux and Windows x86_64
- Windows x86_64 CI build job for the ORT runtime
- MobileNetV2 model added to the test suite
- `uv` adopted for Python package management across the repo

### Changed
- Unified TRT and ORT test suites into a single parameterised suite (`tests/stage1.py`, `tests/stage2.py`, `tests/conftest.py`)
- S3 artifact path prefixes renamed to `NVIDIA_TRT` and `NVIDIA_ORT`

### Removed
- Bundled CUDA libraries from ORT runtime build deps (sourced from the system at build time)

---

## 1.2.0 — 2025-10-30

### Added
- Support for CUDA 13 on Linux and Windows
- Support for JetPack SDK 7.0

---

## 1.1.2 — 2025-10-14

### Fixed
- Removed executable flag from library ELFs to fix compatibility with Ubuntu 25
- Included `msvcp140_1.dll` in Windows artifacts to resolve runtime errors on some systems

---

## 1.1.1 — 2025-09-03

### Fixed
- Inference stopping after a few iterations for some models

---

## 1.1.0 — 2025-07-15

### Added
- Windows support

---

## 1.0.0 — 2025-06-10

Initial release.

- OAAX runtime and conversion toolchain for NVIDIA GPUs
- Linux x86_64 and aarch64 platforms
- CUDA 11 and 12 support
- Conversion toolchain runs on x86_64
