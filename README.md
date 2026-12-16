# AI Benchmark Lab

**Performance, Efficiency & Visual Quality Research**

Independent, open-source PyTorch/CUDA benchmarking for Windows and Linux.

## CUDA Attention

[![CUDA Attention benchmark: 9.18× speedup, 97.49% allocated VRAM reduction, 3/3 pairs passed](docs/assets/cuda-attention.svg)](https://solricks.github.io/ai-benchmark-lab/)

[Interactive HTML report](https://solricks.github.io/ai-benchmark-lab/) · [Measurement evidence](reports/cuda-attention-10000/README.md)

## Features

- Standalone CUDA attention and matrix multiplication benchmarks; no ComfyUI required.
- VRAM, RAM, execution time, power and temperature telemetry.
- Paired numerical validation, SDR temporal and image quality analysis.
- JSON, CSV, charts and Markdown reports; Windows and Linux support.

## Quick start

**Windows**

```powershell
.\setup_windows.bat
.\install_cuda_windows.bat cu130
.\run_windows.bat
```

**Linux**

```bash
bash setup_linux.sh
bash install_cuda_linux.sh cu130
bash run_linux.sh
```

Select a [PyTorch CUDA build](https://pytorch.org/get-started/locally/) compatible with your GPU, driver and Python version (`cu130` is an example).

## Documentation

[User guide](docs/USAGE.md) · [Methodology](docs/METHODOLOGY.md) · [Protocols](docs/PROTOCOLS.md) · [Changelog](CHANGELOG.md)

MIT License · v0.2.0
