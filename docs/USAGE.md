# User guide

[Back to AI Benchmark Lab](../README.md)

Repeat the same protocol after installing the CUDA environment:

```powershell
.\run_windows.bat --workload attention --mode warm --dtype float16 --size 2048 --heads 8 --head-dim 64 --repeats 3 --iterations 10000 --warmups 3 --seed 1000 --interval 0.1 --cooldown 5
```

```bash
bash run_linux.sh --workload attention --mode warm --dtype float16 --size 2048 --heads 8 --head-dim 64 --repeats 3 --iterations 10000 --warmups 3 --seed 1000 --interval 0.1 --cooldown 5
```

## Install

Use a new folder for v0.2.0 if retaining an existing v0.1.0 installation. Do not copy/move a virtual environment between folders. Existing ComfyUI Python packages and nodes are not changed.

Windows (PowerShell):

```powershell
.\setup_windows.bat
nvidia-smi
.\install_cuda_windows.bat cu130
.\.venv\Scripts\python.exe -m benchmark_lab check
.\run_windows.bat --workload attention --mode warm --repeats 3
```

Linux:

```bash
bash setup_linux.sh
nvidia-smi
bash install_cuda_linux.sh cu130
.venv/bin/python -m benchmark_lab check
bash run_linux.sh --workload attention --mode warm --repeats 3
```

`cu130` is an example CUDA wheel index, **not a mandatory CUDA version**. Select a CUDA-enabled PyTorch build compatible with the installed NVIDIA driver, GPU architecture, OS and Python version from https://pytorch.org/get-started/locally/ or https://pytorch.org/get-started/previous-versions/. The installer installs into the Lab `.venv` only. If the wheel is not available for your Python version, create a new Lab virtual environment using a supported version, without touching ComfyUI. The full standalone PyTorch wheel and its runtime libraries can be large. A system CUDA toolkit is not normally needed for these prebuilt PyTorch operations. Do not install CPU-only PyTorch for native GPU benchmarking.

For explicit installation with a known wheel index, run `.venv` Python with `-m pip install torch --index-url https://download.pytorch.org/whl/<index>`. For reproducibility pin a verified torch version and use the exact same version across compared runs.

## Native tests

| Workload | Baseline | Candidate |
|---|---|---|
| `attention` | Explicit SDPA math backend | PyTorch SDPA automatic backend dispatch |
| `matmul` | float32 highest precision | float32 high precision policy |

These are real synthetic tensor workloads, **not** tests of the SOLRICKS GPU Optimizer node, MiniMax H3 or image generation. Automatic selection may choose the same backend. High precision policy may change numerical outputs or fall back depending on hardware. No speedup is assumed. The engine saves and compares actual paired outputs and input hashes. Failed tolerances are excluded from paired performance summaries. Tolerances are engineering screening thresholds, not universal equivalence guarantees.

Examples (Windows; replace `run_windows.bat` with `bash run_linux.sh` on Linux):

```powershell
.\run_windows.bat --workload attention --mode warm --size 2048 --repeats 3 --iterations 30
.\run_windows.bat --workload attention --mode cold --repeats 3 --iterations 1
.\run_windows.bat --workload matmul --size 2048 --iterations 100
.\run_windows.bat --workload attention --dtype bfloat16 --size 4096 --gpu-index 0
```

Warm = explicit untimed warmup operations in a fresh worker per arm. Cold = zero warmup operations in a fresh worker, with input allocation and CUDA initialization excluded; use one iteration to isolate the first operation. This is not a full application cold-start or model-load measurement. Each arm uses a fresh Python process, never an HTTP server. Fixed shapes are not automatically reduced on a smaller GPU: insufficient memory produces a failed trial and requires an explicitly different profile. Compare only matching profiles. Choose a longer operation block (more iterations) for energy sampling; short windows intentionally return null energy. Leave other GPU workloads idle. Multi-GPU systems require `--gpu-index` to identify the selected physical NVML device. `--gpu-index` is not a hardcoded model identifier.

## Results

`results/<run-id>/` holds environment and manifest, native spec, per-arm raw telemetry CSV, numeric output arrays and hashes, per-pair quality JSON, results JSON/CSV, summary JSON, Markdown REPORT and PNG charts. Device VRAM is sampled across the board; PyTorch allocated and reserved peaks are allocator counters, not full board peaks. Wall time and CUDA event stream time are separate. Sensor and energy estimates may be missing; no invented values. A failed/interrupted experiment is not a completed benchmark. No example fabricated measurements are bundled.

## Visual quality (standalone CPU analysis)

```powershell
.\.venv\Scripts\python.exe -m benchmark_lab quality --input path/to/video.mp4 --reference path/to/reference.mp4 --confirm-sdr --output quality.json
```

Supports SDR temporal diagnostics and aligned-reference SSIM/PSNR, without ComfyUI or CUDA. This is not HDR luminance validation or automatic facial-expression scoring.

## Technology-specific tests: optional legacy integration

The existing six technology profiles are retained. The standalone CUDA core is ready independently; **Video TAA + DLAA has an optional upstream standalone adapter** (below). The remaining five actual technologies need real model/node adapters, weights and their respective dependencies. No substitute tensor metric is labeled as a node or LoRA result. Existing ComfyUI API workflows can still be tested explicitly (`--backend comfy-api`). That mode launches an isolated local server, with browser auto-launch disabled; it is not the native mode. The Z-Image example has been included, but requires model path preparation and real GPU validation. The other five configs remain templates and need actual API workflows/assets. See [GPU Optimizer quickstart](../GPU_OPTIMIZER_QUICKSTART.md), [Legacy ComfyUI API](LEGACY_COMFY_API.md), and [Protocols](PROTOCOLS.md). No modifications to upstream node code or repository history.

### Actual TAA + DLAA without ComfyUI

Clone or provide a trusted local checkout of `SOLRICKS/comfyui-solricks` containing its `tests/taa_dlaa/benchmark_taadlaa.py`, `nodes/VideoTAADLAA.py` and matching weights in `nodes/taa_dlaa`. No ComfyUI installation is required. Install `safetensors` into the Lab `.venv` and use the upstream harness through the adapter:

```powershell
.\.venv\Scripts\python.exe -m pip install safetensors
.\.venv\Scripts\python.exe -m benchmark_lab taa --source-dir "D:\path\to\comfyui-solricks" --preset Balanced --size 256x256
```

Linux: use `.venv/bin/python` and the local source checkout path. The optional `--video` requires FFmpeg/ffprobe as documented by upstream. This adapter invokes the actual upstream code and preserves its JSON results, source and weight hashes, raw logs and aggregate NVML/RAM telemetry. Aggregate telemetry is not attributed to individual presets; no fabricated per-preset power figures. Source checkout and matching weights are external prerequisites, not bundled. The adapter command and validation were tested locally; actual CUDA execution is not yet verified here.

## Verify / develop

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m benchmark_lab --help
```

CPU tests can run without CUDA PyTorch. The optional CPU torch arithmetic test skips if torch is absent. Windows/Linux CI covers base software tests; CUDA hardware integration must be tested separately. The source distribution does not bundle model weights, a CUDA toolkit or a PyTorch wheel. Only trust locally reviewed workflows and custom code.
