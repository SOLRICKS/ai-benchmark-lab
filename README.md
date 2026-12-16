# AI Benchmark Lab

**Performance, Efficiency & Visual Quality Research**

Independent, extensible, open-source benchmarking framework for AI inference, GPU performance, and visual quality evaluation on Windows and Linux. Native GPU benchmarks target PyTorch and CUDA.

## CUDA Attention

[![CUDA Attention benchmark: 9.18× speedup, 97.49% allocated VRAM reduction, 3/3 pairs passed](docs/assets/cuda-attention.svg?v=4)](https://solricks.github.io/ai-benchmark-lab/)

[Interactive HTML report](https://solricks.github.io/ai-benchmark-lab/) · [Measurement evidence (v0.2.0)](reports/cuda-attention-10000/README.md)

## Features

- Standalone CUDA attention and matrix multiplication benchmarks.
- VRAM, RAM, execution time, power and temperature telemetry.
- Paired numerical validation, SDR temporal and image quality analysis.
- JSON, CSV, charts and Markdown reports; Windows and Linux support.

## Quick start

**Windows**

```powershell
.\setup_windows.bat
.\install_cuda_windows.bat
.\run_windows.bat
```

**Linux**

```bash
bash setup_linux.sh
bash install_cuda_linux.sh
bash run_linux.sh
```

When prompted, select a [PyTorch CUDA build](https://pytorch.org/get-started/locally/) compatible with your GPU, driver, and Python version. The CUDA build can also be supplied as a command-line argument.

## Custom workloads

Use `benchmark-lab external --config experiment.json` to compare any executable, Python inference script, or custom algorithm. Commands are argument arrays, not shell strings. See [custom workload guide](docs/CUSTOM_WORKLOADS.md). Arbitrary ComfyUI API workflows can be compared using `run --backend comfy-api` with a user-defined technology identifier. Supply your own experiment configuration and API workflows; see the [ComfyUI API guide](docs/LEGACY_COMFY_API.md).

For aligned SDR images use `benchmark-lab image --input candidate.png --reference baseline.png --confirm-sdr --output image.json`. For videos use `quality`.

## Documentation

[User guide](docs/USAGE.md) · [Methodology](docs/METHODOLOGY.md) · [Protocols](docs/PROTOCOLS.md) · [Changelog](CHANGELOG.md)

MIT License · v0.2.1
