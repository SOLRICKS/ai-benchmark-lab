# Custom workloads

Save an experiment JSON file:

```json
{
  "commands": {
    "baseline": ["python", "baseline.py"],
    "candidate": ["python", "candidate.py"]
  },
  "repeats": 3,
  "order_seed": 2026,
  "timeout_s": 900
}
```

Run `benchmark-lab external --config experiment.json`. Use trusted commands only. The working directory defaults to the configuration directory; relative `cwd` is resolved against that directory. Argument paths are resolved by the executable. Set `gpu_index` to enable NVIDIA device telemetry; this does not change the GPU selected by the executable. Without it, CPU/RAM timing works without NVML. Each trial launches a fresh process; startup and exit observation overhead are included. Sampling begins after launch and can miss short-lived allocations. The tool does not validate external outputs or guarantee termination of detached child processes. A reported process cleanup failure stops subsequent trials. Use identical inputs and validate results separately.

For ComfyUI, supply any two distinct API workflow JSON files and a safe technology identifier (letters, digits, underscores, hyphens). See the [ComfyUI API guide](LEGACY_COMFY_API.md) for configuration fields and a generic experiment configuration. Set `media_range` to `hdr` for HDR experiments; SDR diagnostics must not be enabled for these. SDR confirmation is a user declaration, not a guarantee. The decoder rejects non-8-bit still images and, if ffprobe is available, video tagged PQ or HLG. Unlabelled HDR or missing metadata may not be detected.

Use native A/B tests for numerically validated CUDA comparisons, hardware tests for individual GPU workloads, and external or callable benchmarks for model inference and custom algorithms (including Triton kernels and memory optimizers).

## Python callables

```python
from benchmark_lab import Benchmark

bench = Benchmark("Custom algorithm", warmup=3, iterations=10, repeats=3)
result = bench.compare(baseline_function, candidate_function)
```

For asynchronous CUDA operations pass `synchronize=torch.cuda.synchronize`. Without synchronization the API measures individual synchronous calls. With synchronization it measures one operation block per trial, synchronizing at its boundaries; each `samples_ms` entry is the block's mean per operation and `sample_iterations` records the block size. Per-call median is null when only the block mean is measured. `first_call_ms` is reported only for the first observed invocation of each callable, not a fresh-process cold start. Callables must manage inputs, state, asynchronous output lifetimes and output validation. Use the external runner for process isolation and hardware telemetry.

## Standalone hardware and perceptual tests

```powershell
benchmark-lab hardware --workload bandwidth --output bandwidth.json
benchmark-lab hardware --workload matmul --dtype int8 --output int8.json
benchmark-lab hardware --workload attention --attention-backend flash --output flash.json
benchmark-lab image --input candidate.png --reference reference.png --confirm-sdr --lpips --output image.json
```

Hardware tests require CUDA PyTorch and NVML. Use `--gpu-index` on multi-GPU systems (physical NVML index). A fresh, UUID-pinned worker checks its VRAM budget, creates seeded CPU inputs, hashes them in a common logical layout and measures three warmed blocks. Throughput uses mean CUDA event time; wall time is also recorded. First-call timing excludes process initialization and input setup. Do not mix these results with native A/B timings or earlier per-call hardware measurements.

Bandwidth defaults to `--size 8192` (128 MiB per buffer in float16, 256 MiB combined). Smaller inputs can be cache-resident; reported GB/s is effective copy throughput, not physical DRAM bandwidth. Allocator peaks cover the measured blocks, including resident inputs and allocator caching. Matmul reports nominal operations/s (2 × size³ per operation). Copy output is checked exactly; other outputs are checked for finite values, not numerical equivalence. Compare identical profiles, inputs and software versions.

FlashAttention and SageAttention require their respective optional packages; SDPA uses automatic PyTorch dispatch. The free-memory estimate is quadratic for SDPA (math fallback) and linear for explicitly selected FlashAttention or SageAttention; backend-specific allocations can still exceed the estimate. FP8 and INT8 use version-dependent PyTorch operators; unsupported configurations are skipped or fail explicitly without an implicit dtype fallback. LPIPS requires the optional `lpips` package and may download pretrained AlexNet weights on first use. It measures aligned SDR image distance, not absolute quality.
