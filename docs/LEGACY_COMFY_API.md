# ComfyUI API backend

Compare user-supplied API workflows with paired timing, NVIDIA NVML telemetry, SDR visual diagnostics and evidence-backed reports. This backend does not modify ComfyUI or its custom nodes.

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

1. Create a local experiment directory, for example `experiments/comparison/`. In ComfyUI prepare a working baseline workflow and export it in **API format**, not the normal UI graph. Include a Save node with a relative output filename prefix. Save the export as `baseline.api.json` in the experiment directory.
2. Duplicate the workflow and change only the variable under test. Keep seed, prompts, dimensions, frames, model weights and other settings fixed unless one of them is the intended variable. Export the result as `candidate.api.json` in the same directory.
3. Create `experiment.json` alongside both workflows:

```json
{
  "technology": "workflow_comparison",
  "change_description": "Describe the single intended change",
  "workflows": {
    "baseline": "baseline.api.json",
    "candidate": "candidate.api.json"
  },
  "assets": {},
  "controlled_variables": {
    "seed": 1000
  },
  "repeats": 3,
  "warmups": 0,
  "order_seed": 2026,
  "sample_interval_s": 0.1,
  "cooldown_s": 10,
  "startup_timeout_s": 180,
  "timeout_s": 3600
}
```

Replace the description and controls with the actual experiment settings. List the actual local model, LoRA and input files in `assets`; all asset and workflow paths are relative to the configuration directory or absolute. An empty asset list is not a complete model manifest. Use `warmups: 0` for cold runs, or one or more warmups in a separate warm experiment.

4. Validate and run. Supply your actual ComfyUI and interpreter paths; for portable Windows ComfyUI use its embedded interpreter.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m benchmark_lab validate --config experiments/comparison/experiment.json
.\.venv\Scripts\python.exe -m benchmark_lab run --backend comfy-api --config experiments/comparison/experiment.json --comfy-dir "D:\ComfyUI_windows_portable\ComfyUI" --comfy-python "D:\ComfyUI_windows_portable\python_embeded\python.exe" --comfy-arg=--windows-standalone-build
```

Linux:

```bash
.venv/bin/python -m benchmark_lab validate --config experiments/comparison/experiment.json
.venv/bin/python -m benchmark_lab run --backend comfy-api --config experiments/comparison/experiment.json --comfy-dir "$HOME/ComfyUI" --comfy-python "$HOME/ComfyUI/.venv/bin/python"
```

Use `--gpu-index 0` when explicitly selecting a GPU; add supported launch options individually with `--comfy-arg=--normalvram`, etc. Keep them identical for both variants. Each trial starts a dedicated local ComfyUI process and stops it afterward; no existing server is intentionally reused. A local port is selected before launch; another process could claim it during startup. It loads existing custom nodes, so use trusted workflows and installations only. Custom nodes can have side effects (downloads, caches, etc.); the runner is not a security sandbox.

## Experiment design

Use a technology identifier that describes your workload. Keep all controls except the intended comparison variable fixed; repeat generative experiments across separately recorded seeds and prompts. Use the [experiment protocols](PROTOCOLS.md) to select suitable performance and quality measurements. Specialized HDR, face landmark and automatic shot detection scoring is not implemented. Do not rank hardware from runs with different workload settings.

## SDR quality diagnostics

```bash
python -m benchmark_lab quality --input candidate.mp4 --confirm-sdr --output candidate-quality.json
python -m benchmark_lab quality --input candidate.mp4 --reference clean_reference.mp4 --confirm-sdr --output candidate-reference.json
```

Use the lab interpreter/activated venv. Supports OpenCV-decodable SDR video or a folder of numerically ordered PNG frames. Metrics: motion-compensated luma MAE, static-region luma MAE, valid/static pixel fraction, mean luma change and flow magnitude; aligned-reference MSE, PSNR and SSIM. An identical reference gives `psnr_db: null` with `identical: true`. Ensure matching FPS, timestamps, frame count, dimensions and color space yourself; no resampling or automatic alignment. Never use these 8-bit SDR metrics to judge HDR PQ video. Lower residual alone is not proof of higher visual quality.

For automatic per-trial SDR diagnostics, set `quality` in a config to `{"confirm_sdr": true, "media_glob": "*.mp4"}` (or a suitable relative glob such as `**/*.mp4`). Exactly one new output file must match. Optional `reference_asset` points to a named file in `assets` for truly aligned ground truth. Without this option, A/B output difference is not scored as ground truth. Quality work runs **after** the timed GPU trial and is excluded from telemetry. For still images, an aligned reference is required. Quality failures remain separate from performance failures and make the command exit unsuccessful without discarding valid performance pairs.

## Output

Each run produces `environment.json` (actual GPU, software revisions), `manifest.json` (workflow and asset hashes), snapshots of both workflows, `results.json`, `results.csv`, `summary.json`, `REPORT.md`, `charts/`, and trial directories with commands, server logs, raw telemetry, media hashes, and output media. No hardcoded GPU names in charts. Missing measurements are null / N/A, never fabricated. Rebuild a report with `python -m benchmark_lab report results/<run-id>`.

## Publishing responsibly

Read [methodology](METHODOLOGY.md) before publishing. Audit the environment, model manifests, workflow changes, failed trials, quality limitations and license/privacy of media. Raw results are ignored by Git; copy reviewed evidence into `reports/` if publishing. Review local paths, GPU UUIDs, prompts and logs for private data; redact a **copy** and document redactions. Preserve accurate hardware model and VRAM for reproducibility. Never substitute a different GPU identity. Your ComfyUI installation and custom nodes remain untouched.

MIT license.
