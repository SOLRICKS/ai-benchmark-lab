# AI Benchmark Lab

**Performance, Efficiency & Visual Quality Research**  
Developed by SOLRICKS · v0.1.0

A hardware-adaptive benchmarking framework for ComfyUI. The first release provides a paired experiment runner, NVIDIA NVML telemetry, SDR visual diagnostics, and evidence-backed reports. It does not modify ComfyUI or its custom nodes. No measured GPU results are bundled.

## Compatibility

- Windows 10/11 and Linux, Python 3.10+ for the lab (3.11/3.12 recommended).
- A separate, working ComfyUI Python environment with CUDA-enabled PyTorch, NVIDIA driver and accessible NVML for performance runs. The lab does not install or change PyTorch or ComfyUI. The chosen ComfyUI version must support `--cache-none` and the local prompt/history API.
- Any compatible NVIDIA CUDA GPU; no fixed model, memory capacity, or device-specific threshold. On multi-GPU systems use `--gpu-index` (NVML physical index). AMD/Intel GPU telemetry is not implemented. CPU-only reporting, diagnostics, and unit tests do not require CUDA.
- Windows and Linux are CI targets. Real GPU compatibility must be verified locally. Close other ComfyUI servers and GPU-intensive apps before running.

## Installation

Windows PowerShell (from this directory):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m benchmark_lab --help
```

Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/python -m benchmark_lab --help
```

`setup_windows.bat` and `setup_linux.sh` perform equivalent setup. On Linux, install the distribution's Python venv package if required. The Windows launcher requires Python 3.12; override the interpreter manually if necessary.

## Run your first paired experiment

1. In ComfyUI prepare a working baseline workflow. Export **API format**, not the normal UI graph (enable developer options if needed). Add a Save node that writes to the configured output directory. Use relative output filename prefixes; do not use nodes that write to absolute paths. Save as `workflows/gpu_optimizer/baseline.api.json`.
2. Duplicate it and enable only the intended optimization, keeping seed, prompts, dimensions, frames, model weights, sampler, steps, CFG, dtype and save settings the same. Export as `workflows/gpu_optimizer/candidate.api.json`.
3. Edit `configs/gpu_optimizer.json`: list actual model, LoRA and input file paths in `assets` (relative to config or absolute). Document actual settings in `controlled_variables`. Use `warmups: 0` for cold runs, or one or more warmups for a separate warm experiment. The template is not an executable workflow or a claim that assets are complete.
4. Validate and run. Example paths are placeholders; supply your actual ComfyUI and interpreter paths. For Windows portable ComfyUI use its embedded interpreter, not the lab interpreter.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m benchmark_lab validate --config configs/gpu_optimizer.json
.\.venv\Scripts\python.exe -m benchmark_lab run --backend comfy-api --config configs/gpu_optimizer.json --comfy-dir "D:\ComfyUI_windows_portable\ComfyUI" --comfy-python "D:\ComfyUI_windows_portable\python_embeded\python.exe" --comfy-arg=--windows-standalone-build
```

Linux:

```bash
.venv/bin/python -m benchmark_lab validate --config configs/gpu_optimizer.json
.venv/bin/python -m benchmark_lab run --backend comfy-api --config configs/gpu_optimizer.json --comfy-dir "$HOME/ComfyUI" --comfy-python "$HOME/ComfyUI/.venv/bin/python"
```

Use `--gpu-index 0` when explicitly selecting a GPU; add supported launch options individually with `--comfy-arg=--normalvram`, etc. Keep them identical for both variants. Each trial starts a dedicated local ComfyUI process and stops it afterward; no existing server is used. It loads existing custom nodes, so use trusted workflows and installations only. Custom nodes can have side effects (downloads, caches, etc.); the runner is not a security sandbox.

## Experiment profiles

| Config | Baseline vs candidate | Quality scope |
|---|---|---|
| `gpu_optimizer.json` | native vs one optimizer mode | output deviation; separate exact and approximate modes |
| `truehdr.json` | bypass vs TrueHDR | HDR metadata, PQ/luminance and HDR reference analysis: manual protocol |
| `video_taa_dlaa.json` | bypass vs one preset | motion-compensated SDR residual, static flicker proxy, aligned reference |
| `shot_repair.json` | damaged vs repaired | aligned clean source, affected/unaffected regions; manual detection scores |
| `natural_facial_motion.json` | H3 vs H3 + motion LoRA | blind facial motion review, temporal diagnostics |
| `silent_acting.json` | H3 vs H3 + silent acting LoRA | blind speech-like mouth motion review, motion preservation |

All six profiles support performance measurements once actual paired API workflows are supplied. Specialized quality validation (HDR, face landmark scoring, LPIPS, automatic shot detection metrics) is not implemented in this release. See [protocols](docs/PROTOCOLS.md). Use one seed per config for paired trials; repeat across several separately recorded seeds/prompts for generative models. Do not rank different hardware from runs with different settings.

## SDR quality diagnostics

```bash
python -m benchmark_lab quality --input candidate.mp4 --confirm-sdr --output candidate-quality.json
python -m benchmark_lab quality --input candidate.mp4 --reference clean_reference.mp4 --confirm-sdr --output candidate-reference.json
```

Use the lab interpreter/activated venv. Supports OpenCV-decodable SDR video or a folder of zero-padded PNG frames. Metrics: motion-compensated luma MAE, static-region luma MAE, valid/static pixel fraction, mean luma change and flow magnitude; aligned-reference MSE, PSNR and SSIM. An identical reference gives `psnr_db: null` with `identical: true`. Ensure matching FPS, timestamps, frame count, dimensions and color space yourself; no resampling or automatic alignment. Never use these 8-bit SDR metrics to judge HDR PQ video. Lower residual alone is not proof of higher visual quality.

For automatic per-trial SDR diagnostics, set `quality` in a config to `{"confirm_sdr": true, "media_glob": "*.mp4"}` (or a suitable relative glob such as `**/*.mp4`). Exactly one new output file must match. Optional `reference_asset` points to a named file in `assets` for truly aligned ground truth. Without this option, A/B output difference is not scored as ground truth. Quality work runs **after** the timed GPU trial and is excluded from telemetry. Quality failures are separate from performance failures.

## Output

Each run produces `environment.json` (actual GPU, software revisions), `manifest.json` (workflow and asset hashes), snapshots of both workflows, `results.json`, `results.csv`, `summary.json`, `REPORT.md`, `charts/`, and trial directories with commands, server logs, raw telemetry, media hashes, and output media. No hardcoded GPU names in charts. Missing measurements are null / N/A, never fabricated. Rebuild a report with `python -m benchmark_lab report results/<run-id>`.

## Publishing responsibly

Read [methodology](docs/METHODOLOGY.md) before publishing. Audit the environment, model manifests, workflow changes, failed trials, quality limitations and license/privacy of media. Raw results are ignored by Git; copy reviewed evidence into `reports/` if publishing. Review local paths, GPU UUIDs, prompts and logs for private data; redact a **copy** and document redactions. Preserve accurate hardware model and VRAM for reproducibility. Never substitute a different GPU identity. Existing node repository and its tests remain untouched.

MIT license.
