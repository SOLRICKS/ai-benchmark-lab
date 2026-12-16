# GPU Optimizer — Z-Image Turbo

Extract into the existing AI Benchmark Lab root. Replaces only `configs/gpu_optimizer.json` and adds two API workflows plus this guide and the asset preparation helper. Close your normal ComfyUI server and other GPU workloads before running. The lab starts a separate ComfyUI process per trial.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe prepare_gpu_optimizer.py --comfy-dir "D:\ComfyUI_windows_portable\ComfyUI"
.\.venv\Scripts\python.exe -m benchmark_lab validate --config configs/gpu_optimizer.json
.\.venv\Scripts\python.exe -m benchmark_lab run --backend comfy-api --config configs/gpu_optimizer.json --comfy-dir "D:\ComfyUI_windows_portable\ComfyUI" --comfy-python "D:\ComfyUI_windows_portable\python_embeded\python.exe" --comfy-arg=--windows-standalone-build
```

Linux:

```bash
.venv/bin/python prepare_gpu_optimizer.py --comfy-dir "$HOME/ComfyUI"
.venv/bin/python -m benchmark_lab validate --config configs/gpu_optimizer.json
.venv/bin/python -m benchmark_lab run --backend comfy-api --config configs/gpu_optimizer.json --comfy-dir "$HOME/ComfyUI" --comfy-python "$HOME/ComfyUI/.venv/bin/python"
```

Override model paths with `--unet`, `--clip`, `--vae` if you use external folders or multiple files with the same name. The model path must match the one actually resolved by the ComfyUI loader. Both workflows require the current SOLRICKS Safety Checker; candidate requires GPUOptimizer v0.6.0 or a compatible version. A/B graph structure checked offline, actual model execution not tested. No GPU measurements included. Cold end-to-end trials include model loading, encoding and PNG saving; server startup excluded. Preserve launch flags used by your normal ComfyUI setup where appropriate, identically in both arms. Read each candidate `server.log` / `history.json` to verify optimization did not fall back. Do not claim speedups or equivalence before checking actual measurements and image outputs.
