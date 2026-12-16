# Changelog

## 0.2.1

- Normalize Python source and test style across the lab; retain measurement and report formats.
- Organize tests by module and remove bundled technology-specific workflow/configuration examples and the node-specific benchmark adapter. User-supplied ComfyUI API workflows remain supported.
- Add SPDX MIT and SOLRICKS copyright headers to source, tests and launch scripts.
- Keep per-trial results synchronized with pair validation; reject unresolved worker GPU indices and mismatched CUDA device masks.
- Refactor the native CUDA core and NVML telemetry for readable, typed functions and explicit failure handling.
- Validate complete native specs, GPU indices and finite non-boolean timing parameters.
- Configure SDPA backend and MatMul precision once per trial; remove progress printing from measured blocks. Record the new timing protocol; v0.2.0 timing is not directly interchangeable.
- Preserve primary CUDA/ComfyUI errors when telemetry collection or persistence fails; record timed-out trials and continue remaining pairs.
- Retain zero-warmup cold semantics, with an explicit warning for multiple iterations.
- Harden standalone hardware, callable and external workloads: CUDA event blocks, explicit GPU selection, failure records, bounded energy windows and separate first-invocation metrics.
- Validate frame ordering, SDR inputs and experiment seeds; handle optional perceptual metrics.
- Use backend-specific attention memory estimates, cooldown between trials, SHA-256 media snapshots and deadline-aware history polling. Share trial cleanup and telemetry finalization across runners.
- Persist CSV and Markdown results atomically, retain interrupted trials, and stop remaining trials when process cleanup fails.
- Exclude unvalidated native pairs from performance summaries, compare outputs in bounded CPU-memory blocks, reject invalid telemetry, and hash hardware inputs without GPU-side layout copies.
- Preserve the original preliminary benchmark and its evidence. New CUDA hardware validation is required before publishing v0.2.1 performance results.

## 0.2.0

- Default standalone PyTorch CUDA engine with attention and matrix multiplication A/B workloads.
- Fresh workers, controlled cold/warm blocks, CUDA events, allocator peaks, NVML and RAM sampling, numerical agreement and input hashes.
- Windows and Linux installation and launch scripts; no ComfyUI installation required for native mode.
- Retain optional legacy ComfyUI API backend; require explicit selection and disable browser auto-launch.
- Preserve six technology-specific configurations and independent SDR quality analysis.
- Optional standalone node benchmark adapter; other node/LoRA adapters remained future work; no hardware measurements bundled.
