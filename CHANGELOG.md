# Changelog

## 0.2.0

- Default standalone PyTorch CUDA engine with attention and matrix multiplication A/B workloads.
- Fresh workers, controlled cold/warm blocks, CUDA events, allocator peaks, NVML and RAM sampling, numerical agreement and input hashes.
- Windows and Linux installation and launch scripts; no ComfyUI installation required for native mode.
- Retain optional legacy ComfyUI API backend; require explicit selection and disable browser auto-launch.
- Preserve six technology-specific configurations and independent SDR quality analysis.
- Optional real standalone TAA/DLAA upstream adapter; other actual node/LoRA adapters remain future work; no hardware measurements bundled.
