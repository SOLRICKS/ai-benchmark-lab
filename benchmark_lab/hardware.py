# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import hashlib
import json
import math
import statistics
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from .common import check_gpu_index, check_integer, cuda_env, git_state, sha256
from .native import _measure, runtime_info, torch_cuda
from .telemetry import GPU

DTYPES = ("float16", "bfloat16", "float32", "int8", "fp8")
DEFAULT_SIZES = {"bandwidth": 8192, "matmul": 1024, "attention": 1024}


def _spec(workload: str, dtype: str, size: int | None, iterations: int,
          gpu_index: int | None, backend: str) -> dict:
    if not isinstance(workload, str) or workload not in DEFAULT_SIZES:
        raise ValueError("Unknown workload")
    if dtype not in DTYPES:
        raise ValueError("Unknown dtype")
    if size is None:
        size = DEFAULT_SIZES[workload]
    check_integer("size", size, 16, 8192)
    check_integer("iterations", iterations, 1, 10000)
    check_gpu_index(gpu_index, "GPU index")
    if backend not in ("sdpa", "flash", "sage"):
        raise ValueError("Unknown attention backend")
    if dtype in ("int8", "fp8") and workload != "matmul":
        raise ValueError("INT8 and FP8 are supported only for matmul")
    if dtype in ("int8", "fp8") and size % 16:
        raise ValueError("INT8 and FP8 matmul require size divisible by 16")
    if workload == "attention" and backend != "sdpa" and dtype == "float32":
        raise ValueError("FlashAttention and SageAttention require float16 or bfloat16")
    return {
        "workload": workload, "dtype": dtype, "size": size,
        "iterations": iterations, "backend": backend,
    }


def _budget(spec: dict, free: int) -> int:
    size = spec["size"]
    if spec["workload"] == "attention":
        estimate = 8 * size * 64 * 4 * 8
        if spec["backend"] == "sdpa":
            estimate += 8 * size * size * 4 * 4
    elif spec["workload"] == "bandwidth":
        estimate = size * size * (4 if spec["dtype"] == "float32" else 2) * 3
    else:
        estimate = size * size * 4 * 8
    if estimate > free * 0.75:
        raise RuntimeError(f"Workload exceeds free VRAM budget ({estimate} bytes estimated); reduce --size.")
    return estimate


def _operation(torch, spec: dict, device):
    workload, dtype, size = (spec[k] for k in ("workload", "dtype", "size"))
    dt = getattr(torch, "float8_e4m3fn" if dtype == "fp8" else dtype)
    generator = torch.Generator(device="cpu").manual_seed(2026)

    def random_tensor(shape, data_type):
        return torch.randn(shape, generator=generator, dtype=data_type, device="cpu").to(device)

    def integer_tensor():
        return torch.randint(
            -8, 8, (size, size), generator=generator, device="cpu", dtype=dt,
        ).to(device)

    if dtype == "int8":
        a = integer_tensor()
        b = integer_tensor().t()
        return lambda: torch._int_mm(a, b), (a, b)
    if dtype == "fp8":
        a = random_tensor((size, size), torch.float16).to(dt)
        b = random_tensor((size, size), torch.float16).to(dt).t()
        scale = torch.ones(1, device=device, dtype=torch.float32)
        return lambda: torch._scaled_mm(
            a, b, scale_a=scale, scale_b=scale, out_dtype=torch.float16,
        ), (a, b)
    if workload == "matmul":
        a = random_tensor((size, size), dt)
        b = random_tensor((size, size), dt)
        return lambda: a @ b, (a, b)
    if workload == "bandwidth":
        a = random_tensor((size, size), dt)
        b = torch.empty_like(a)
        return lambda: b.copy_(a), (a,)
    q, k, v = [random_tensor((1, 8, size, 64), dt) for _ in range(3)]
    if spec["backend"] == "sdpa":
        return lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v), (q, k, v)
    if spec["backend"] == "flash":
        from flash_attn import flash_attn_func

        q, k, v = [x.transpose(1, 2).contiguous() for x in (q, k, v)]
        return lambda: flash_attn_func(q, k, v), (q, k, v)
    from sageattention import sageattn

    return lambda: sageattn(q, k, v, tensor_layout="HND"), (q, k, v)


def _input_hash(torch, inputs, *, flash_layout=False):
    digest = hashlib.sha256()
    for tensor in inputs:
        tensor = tensor.detach().cpu()
        if flash_layout:
            tensor = tensor.transpose(1, 2)
        digest.update(tensor.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def _measure_trials(torch, operation, iterations):
    rows = []
    first, initial = _measure(torch, operation, 1)
    del first
    for index in range(3):
        warm, _ = _measure(torch, operation, 3)
        del warm
        torch.cuda.reset_peak_memory_stats()
        output, row = _measure(torch, operation, iterations)
        event_ms = row["cuda_event_time_s"] * 1000 / iterations
        if not math.isfinite(event_ms) or event_ms <= 0:
            raise RuntimeError("Invalid CUDA event duration")
        row.update(
            first_call_ms=initial["mean_operation_ms"] if index == 0 else None,
            first_call_cuda_event_ms=initial["cuda_event_time_s"] * 1000 if index == 0 else None,
            mean_cuda_operation_ms=event_ms,
        )
        rows.append(row)
        if index < 2:
            del output
    return output, rows


def _worker(spec):
    torch = torch_cuda()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    device = torch.device("cuda:0")
    with torch.cuda.device(device), torch.inference_mode():
        runtime = runtime_info(torch)
        capability = tuple(runtime["compute_capability"])
        dtype, workload, size = (spec[k] for k in ("dtype", "workload", "size"))
        metadata = {
            "name": workload, "dtype": dtype, "size": size,
            "backend": spec["backend"] if workload == "attention" else None,
            "device": runtime["cuda_device"], "capability": list(capability),
            "torch": runtime["torch"], "runtime": runtime,
            "timing_protocol": "cuda_event_block_v1", "iterations": spec["iterations"],
            "warmups": 3, "repeats": 3, "seed": 2026,
            "float32_matmul_precision": "highest",
            "attention_shape": [1, 8, size, 64] if workload == "attention" else None,
        }
        if dtype == "bfloat16" and (capability < (8, 0) or not torch.cuda.is_bf16_supported()):
            return dict(metadata, status="skipped", reason="Native BF16 unsupported on this GPU")
        if dtype == "fp8" and capability < (8, 9):
            return dict(metadata, status="skipped", reason="FP8 requires compute capability 8.9 or newer")
        if dtype == "fp8" and not (hasattr(torch, "float8_e4m3fn") and hasattr(torch, "_scaled_mm")):
            return dict(metadata, status="skipped", reason="This PyTorch build lacks the FP8 matmul operator")
        if dtype == "int8" and not hasattr(torch, "_int_mm"):
            return dict(metadata, status="skipped", reason="This PyTorch build lacks the INT8 matmul operator")
        free, _ = torch.cuda.mem_get_info()
        metadata["estimated_vram_bytes"] = _budget(spec, free)
        torch.set_float32_matmul_precision("highest")
        operation, inputs = _operation(torch, spec, device)
        input_hash = _input_hash(
            torch, inputs, flash_layout=workload == "attention" and spec["backend"] == "flash",
        )
        torch.cuda.synchronize()
        output, rows = _measure_trials(torch, operation, spec["iterations"])
        allocated = max(row["peak_torch_allocated_bytes"] for row in rows)
        reserved = max(row["peak_torch_reserved_bytes"] for row in rows)
        if workload == "bandwidth":
            if not torch.equal(output, inputs[0]):
                raise RuntimeError("Copy output differs from input")
            validation = "exact_copy"
        else:
            if not torch.isfinite(output).all().item():
                raise RuntimeError("Non-finite output")
            validation = "finite_output_only"
        elapsed = statistics.fmean(row["mean_cuda_operation_ms"] for row in rows) / 1000
        result = dict(
            metadata, status="completed", trials=rows, output_validation=validation,
            input_sha256=input_hash, peak_allocated_bytes=allocated,
            peak_reserved_bytes=reserved, mean_cuda_operation_ms=elapsed * 1000,
        )
        if workload == "bandwidth":
            nbytes = inputs[0].numel() * inputs[0].element_size()
            props = torch.cuda.get_device_properties(device)
            cache = getattr(props, "L2_cache_size", None) or getattr(props, "l2_cache_size", None)
            result.update(
                buffer_bytes=nbytes, working_set_bytes=2 * nbytes,
                l2_cache_bytes=cache, effective_gb_s=2 * nbytes / elapsed / 1e9,
                cache_sensitive=(nbytes <= cache if cache else None),
                bandwidth_scope="Effective copy throughput, including possible cache reuse; not physical DRAM bandwidth.",
            )
        elif workload == "matmul":
            result["tera_operations_s"] = 2 * size ** 3 / elapsed / 1e12
        return result


def run_hardware(workload: str, dtype: str = "float16", size: int | None = None,
                 iterations: int = 10, gpu_index: int | None = None,
                 backend: str = "sdpa") -> dict:
    spec = _spec(workload, dtype, size, iterations, gpu_index, backend)
    with closing(GPU(gpu_index)) as gpu:
        info = gpu.info
        proc = None
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "benchmark_lab.hardware"],
                env=cuda_env(info), input=json.dumps(spec), capture_output=True,
                text=True, timeout=900, check=False,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip()
                                   else f"CUDA worker exit {proc.returncode}")
            result = json.loads(proc.stdout.rstrip().rpartition("\n")[2])
            if not isinstance(result, dict) or result.get("status") not in ("completed", "skipped"):
                raise ValueError("Invalid hardware worker result")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result = {
                "name": workload, "dtype": dtype, "size": spec["size"],
                "status": "failed", "reason": str(exc), "device": info["name"],
            }
            if proc is not None:
                result["worker_stderr"] = proc.stderr.strip()
    result.update(
        nvml=info, git=git_state(Path(__file__).resolve().parents[1]),
        source_sha256={
            "hardware.py": sha256(Path(__file__)),
            "native.py": sha256(Path(__file__).with_name("native.py")),
        },
    )
    return result


if __name__ == "__main__":
    print(json.dumps(_worker(json.load(sys.stdin)), allow_nan=False))
