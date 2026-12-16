# User guide

[Back to AI Benchmark Lab](../README.md)

The commands below retain the original workload settings. The v0.2.1 timing protocol moves backend setup and progress logging outside the measured block; results are not directly interchangeable with the [v0.2.0 measurement](../reports/cuda-attention-10000/README.md).

```powershell
.\run_windows.bat --workload attention --mode warm --dtype float16 --size 2048 --heads 8 --head-dim 64 --repeats 3 --iterations 10000 --warmups 3 --seed 1000 --interval 0.1 --cooldown 5
```

```bash
bash run_linux.sh --workload attention --mode warm --dtype float16 --size 2048 --heads 8 --head-dim 64 --repeats 3 --iterations 10000 --warmups 3 --seed 1000 --interval 0.1 --cooldown 5
```

## Install

Use a new folder if retaining an older installation. Do not copy/move a virtual environment between folders. Existing ComfyUI Python packages and nodes are not changed.

Windows (PowerShell):

```powershell
.\setup_windows.bat
nvidia-smi
.\install_cuda_windows.bat
.\.venv\Scripts\python.exe -m benchmark_lab check
.\run_windows.bat --workload attention --mode warm --repeats 3
```

Linux:

```bash
bash setup_linux.sh
nvidia-smi
bash install_cuda_linux.sh
.venv/bin/python -m benchmark_lab check
bash run_linux.sh --workload attention --mode warm --repeats 3
```

When prompted, select a CUDA-enabled PyTorch build compatible with the installed NVIDIA driver, GPU architecture, OS and Python version from https://pytorch.org/get-started/locally/ or https://pytorch.org/get-started/previous-versions/. The installer installs into the Lab `.venv` only. If the wheel is not available for your Python version, create a new Lab virtual environment using a supported version, without touching ComfyUI. The full standalone PyTorch wheel and its runtime libraries can be large. A system CUDA toolkit is not normally needed for these prebuilt PyTorch operations. Do not install CPU-only PyTorch for native GPU benchmarking.

For explicit installation with a known wheel index, run `.venv` Python with `-m pip install torch --index-url https://download.pytorch.org/whl/<index>`. For reproducibility pin a verified torch version and use the exact same version across compared runs.

## Native tests

| Workload | Baseline | Candidate |
|---|---|---|
| `attention` | Explicit SDPA math backend | PyTorch SDPA automatic backend dispatch |
| `matmul` | float32 highest precision | float32 high precision policy |

These CUDA tensor benchmarks are not end-to-end inference benchmarks. Automatic dispatch may choose the same backend, and the high precision policy may change outputs or fall back. The engine checks input hashes and compares saved A/B outputs. Only pairs within tolerance enter performance summaries; tolerances are screening thresholds, not proof of equivalence.

Examples (Windows; replace `run_windows.bat` with `bash run_linux.sh` on Linux):

```powershell
.\run_windows.bat --workload attention --mode warm --size 2048 --repeats 3 --iterations 30
.\run_windows.bat --workload attention --mode cold --repeats 3 --iterations 1
.\run_windows.bat --workload matmul --size 2048 --iterations 100
.\run_windows.bat --workload attention --dtype bfloat16 --size 4096 --gpu-index 0
```

Each arm runs in a fresh Python worker. Warm runs exclude warmup operations from timing; cold runs use zero warmups. Input allocation and CUDA initialization are excluded in both modes. Use one iteration for first-operation timing; multiple cold iterations measure a zero-warmup block, not repeated application cold starts.

Both attention arms use a conservative math-backend VRAM budget because auto dispatch may fall back to math. Workload shapes never shrink automatically. Reduce the size explicitly if the budget fails, and compare matching profiles. Use more iterations for energy sampling; short windows return null. Keep other GPU workloads idle and select the physical NVML device with `--gpu-index` on multi-GPU systems.

## Results

`results/<run-id>/` holds environment and manifest, native spec, per-arm raw telemetry CSV, numeric output arrays and hashes, per-pair quality JSON, results JSON/CSV, summary JSON, Markdown REPORT and PNG charts. Device VRAM is sampled across the board; PyTorch allocated and reserved peaks are allocator counters, not full board peaks. Wall time and CUDA event stream time are separate. The native manifest records the engine version, timing protocol and source hashes. Local environment and raw telemetry contain hardware identifiers; review before publishing. Missing sensor and energy values remain null. Review failed or interrupted trials before drawing conclusions.

## Custom workloads

See [Custom workloads](CUSTOM_WORKLOADS.md) for standalone hardware benchmarks, arbitrary external commands, Python callables and image comparisons. Bring your own workloads, models, workflows and assets.

## Visual quality (standalone CPU analysis)

```powershell
.\.venv\Scripts\python.exe -m benchmark_lab quality --input path/to/video.mp4 --reference path/to/reference.mp4 --confirm-sdr --output quality.json
```

Supports SDR temporal diagnostics for video and numerically ordered PNG frame directories, plus aligned-reference SSIM/PSNR. Use the `image` command for still images and optional LPIPS. SDR confirmation is required; color metadata may be incomplete. This is not HDR luminance validation or automatic facial-expression scoring.

## ComfyUI API backend

Compare any two distinct API workflows using `run --backend comfy-api` with your own experiment configuration. This mode launches an isolated local server for each trial, with browser auto-launch disabled. See the [ComfyUI API guide](LEGACY_COMFY_API.md) and [Protocols](PROTOCOLS.md).

## Verify / develop

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m benchmark_lab --help
```

CPU tests can run without CUDA PyTorch. The optional CPU torch arithmetic test skips if torch is absent. Windows/Linux CI covers base software tests; CUDA hardware integration must be tested separately. The source distribution does not bundle model weights, a CUDA toolkit or a PyTorch wheel. Only trust locally reviewed workflows and custom code.
