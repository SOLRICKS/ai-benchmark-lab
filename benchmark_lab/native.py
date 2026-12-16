# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Standalone CUDA benchmark engine.

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import psutil

from . import __version__
from .common import (
    check_gpu_index,
    check_integer,
    check_seconds,
    cleanup_process,
    cuda_env,
    git_state,
    plan,
    read_json,
    record_failure,
    save_csv,
    sha256,
    utc,
    write_json,
)
from .telemetry import GPU, TrialTelemetry

DTYPES = ("float16", "bfloat16", "float32")
WORKLOADS = ("attention", "matmul")
VARIANTS = ("baseline", "candidate")
PROTOCOL = "native-timing-v2"
PROBE_MARKER = "__PROBE__"
INTEGER_LIMITS = {
    "repeats": (1, 100),
    "iterations": (1, 10000),
    "warmups": (0, 1000),
    "size": (64, 16384),
    "heads": (1, 64),
    "head_dim": (8, 256),
    "seed": (0, 2**32 - 1),
}
LABELS = {
    "attention": ("PyTorch SDPA math backend", "PyTorch SDPA automatic dispatch"),
    "matmul": ("Float32 matmul highest precision", "Float32 matmul high precision"),
}


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("Native spec must be a dictionary")
    required = set(INTEGER_LIMITS) | {
        "workload", "dtype", "mode", "interval", "cooldown", "timeout", "gpu_index",
    }
    missing = required - spec.keys()
    if missing:
        raise ValueError("Missing native spec fields: " + ", ".join(sorted(missing)))
    if (spec["workload"] not in WORKLOADS or spec["dtype"] not in DTYPES
            or spec["mode"] not in ("cold", "warm")):
        raise ValueError("Invalid native workload, dtype or mode")
    for key, (lower, upper) in INTEGER_LIMITS.items():
        check_integer(key, spec[key], lower, upper)
    check_gpu_index(spec["gpu_index"])
    if spec["mode"] == "cold" and spec["warmups"] != 0:
        raise ValueError("Cold mode requires zero warmups")
    if spec["mode"] == "warm" and spec["warmups"] < 1:
        raise ValueError("Warm mode requires at least one warmup")
    for key, minimum in (("interval", 0.05), ("cooldown", 0), ("timeout", 1)):
        check_seconds(key, spec[key], minimum)
    if spec["workload"] == "matmul" and spec["dtype"] != "float32":
        raise ValueError("Matmul precision experiment requires float32")
    return spec


def torch_cuda():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("CUDA PyTorch not installed; see README.") from exc
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback is disabled.")
    return torch


def runtime_info(torch):
    return {
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": True,
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_arch_list": torch.cuda.get_arch_list(),
        "python": sys.version,
    }


def _probe(env):
    result = subprocess.run(
        [sys.executable, "-m", "benchmark_lab.native", "probe"],
        env=env, capture_output=True, text=True, timeout=90, check=False,
    )
    if result.returncode:
        raise RuntimeError("CUDA preflight failed: " + result.stderr.strip())
    records = [
        line[len(PROBE_MARKER):]
        for line in result.stdout.splitlines() if line.startswith(PROBE_MARKER)
    ]
    if len(records) != 1:
        raise RuntimeError("CUDA preflight did not return exactly one probe record")
    try:
        runtime = json.loads(records[0])
    except json.JSONDecodeError as exc:
        raise RuntimeError("CUDA preflight did not return valid JSON") from exc
    if not isinstance(runtime, dict):
        raise RuntimeError("CUDA preflight did not return a JSON object")
    return runtime


def check(index: int | None = None):
    with closing(GPU(index)) as gpu:
        return {
            "runtime": _probe(cuda_env(gpu.info)),
            "nvml": gpu.info,
            "sensors": gpu.sample(),
            "cuda_smoke_test": "passed",
        }


def make_inputs(torch, spec, device="cpu"):
    generator = torch.Generator(device="cpu").manual_seed(spec["seed"])
    dtype = getattr(torch, spec["dtype"])
    size = spec["size"]
    if spec["workload"] == "attention":
        shape = (1, spec["heads"], size, spec["head_dim"])
        count = 3
    else:
        shape = (size, size)
        count = 2
    return tuple(
        torch.randn(shape, generator=generator, dtype=torch.float32)
        .to(dtype).contiguous().to(device)
        for _ in range(count)
    )


@contextmanager
def prepared_operation(torch, spec, variant: str, inputs):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if spec["workload"] == "attention":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        context = sdpa_kernel(SDPBackend.MATH) if variant == "baseline" else nullcontext()
        with context:
            def attention():
                return torch.nn.functional.scaled_dot_product_attention(
                    *inputs, dropout_p=0.0, is_causal=False,
                )

            yield attention
    elif spec["workload"] == "matmul":
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest" if variant == "baseline" else "high")

            def matmul():
                return inputs[0] @ inputs[1]

            yield matmul
        finally:
            torch.set_float32_matmul_precision(previous)
    else:
        raise ValueError(f"Unknown workload: {spec['workload']}")


def compare_outputs(
    baseline: np.ndarray, candidate: np.ndarray, dtype: str, workload: str,
) -> dict[str, float | bool]:
    if baseline.shape != candidate.shape or baseline.size == 0:
        raise ValueError("Output shape mismatch or non-finite values")

    max_abs = squared_error = squared_reference = 0.0
    identical = True
    with np.nditer(
        (baseline, candidate), flags=["external_loop", "buffered"],
        op_flags=[["readonly"], ["readonly"]], op_dtypes=[np.float64, np.float64],
        buffersize=262144, order="C",
    ) as chunks:
        for reference, actual in chunks:
            if not np.isfinite(reference).all() or not np.isfinite(actual).all():
                raise ValueError("Output shape mismatch or non-finite values")
            difference = actual - reference
            max_abs = max(max_abs, float(np.max(np.abs(difference))))
            squared_error += float(np.sum(difference * difference))
            squared_reference += float(np.sum(reference * reference))
            identical = identical and bool(np.array_equal(reference, actual))
    rmse = (squared_error / baseline.size) ** 0.5
    rms = (squared_reference / baseline.size) ** 0.5
    relative_rmse = rmse / max(rms, 1e-12)
    if dtype == "bfloat16":
        tolerance = 0.02
    elif dtype == "float16" or workload == "matmul":
        tolerance = 0.005
    else:
        tolerance = 0.0001
    return {
        "max_abs_error": max_abs, "rmse": rmse, "relative_rmse": relative_rmse,
        "relative_rmse_limit": tolerance, "within_tolerance": relative_rmse <= tolerance,
        "identical": identical,
    }


def _check_budget(torch, spec):
    size = spec["size"]
    if spec["workload"] == "attention":
        # Auto dispatch can fall back to math.
        estimate = spec["heads"] * size * size * 4 * 4 + (
            spec["heads"] * size * spec["head_dim"] * 4 * 8
        )
    else:
        estimate = size * size * 4 * 8
    free, _ = torch.cuda.mem_get_info()
    if estimate > free * 0.75:
        raise RuntimeError(
            f"Workload exceeds free VRAM budget ({estimate} bytes estimated); "
            "reduce --size."
        )


def _input_hash(torch, tensors) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.view(torch.uint8).numpy())
    return digest.hexdigest()


def _measure(torch, execute, iterations: int):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    begin.record()
    # Live outputs from earlier iterations would inflate peak VRAM.
    for index in range(iterations):
        output = execute()
        if index + 1 < iterations:
            del output
    end.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return output, {
        "wall_time_s": elapsed,
        "cuda_event_time_s": begin.elapsed_time(end) / 1000,
        "iterations": iterations,
        "mean_operation_ms": elapsed * 1000 / iterations,
        "peak_torch_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_torch_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _execute_trial(torch, spec, variant, gpu, trial, row, telemetry):
    with torch.inference_mode():
        cpu_inputs = make_inputs(torch, spec)
        row["input_sha256"] = _input_hash(torch, cpu_inputs)
        inputs = tuple(tensor.to("cuda") for tensor in cpu_inputs)
        del cpu_inputs
        torch.cuda.synchronize()
        with prepared_operation(torch, spec, variant, inputs) as execute:
            for _ in range(spec["warmups"]):
                output = execute()
                del output
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            row["initial_torch_allocated_bytes"] = int(torch.cuda.memory_allocated())
            row["initial_torch_reserved_bytes"] = int(torch.cuda.memory_reserved())
            print(f"  Measuring {spec['iterations']} CUDA operations ({spec['mode']})", flush=True)
            with telemetry.sample(gpu, os.getpid(), spec["interval"]):
                output, timings = _measure(torch, execute, spec["iterations"])
            row.update(timings)
        result = output.detach().float().cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite CUDA result")
        np.save(trial / "output.npy", result, allow_pickle=False)
        row["output_sha256"] = sha256(trial / "output.npy")
        row["status"] = "ok"


def work(spec_path: str | Path, trial_path: str | Path, variant: str) -> int:
    trial = Path(trial_path)
    trial.mkdir(parents=True, exist_ok=True)
    row = {"status": "failed"}
    telemetry = TrialTelemetry(row, trial, save_csv)
    gpu = None
    try:
        spec = validate_spec(read_json(spec_path))
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        if spec["gpu_index"] is None:
            raise ValueError("Worker requires a resolved gpu_index")
        gpu = GPU(spec["gpu_index"])
        if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu.info["uuid"]:
            raise RuntimeError("Worker CUDA_VISIBLE_DEVICES must match the selected GPU UUID")
        torch = torch_cuda()
        torch.cuda.set_device(0)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA device")
        if spec["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unsupported on selected device")
        write_json(trial / "runtime.json", runtime_info(torch))
        _check_budget(torch, spec)
        _execute_trial(torch, spec, variant, gpu, trial, row, telemetry)
    except KeyboardInterrupt:
        record_failure(trial, row, RuntimeError("Interrupted"))
        raise
    except Exception as exc:
        record_failure(trial, row, exc)
        print(f"  Failed: {exc}", flush=True)
    finally:
        telemetry.finish()
        if gpu is not None:
            try:
                gpu.close()
            except Exception as exc:
                row["gpu_cleanup_error"] = str(exc)
                row["status"] = "failed"
                row.setdefault("error", f"GPU cleanup failed: {exc}")
        write_json(trial / "result.json", row)
    return 0 if row["status"] == "ok" else 1


def _manifest(spec, spec_path: Path):
    baseline, candidate = LABELS[spec["workload"]]
    return {
        "config": {"technology": "cuda_" + spec["workload"], "controlled_variables": spec},
        "backend": "standalone_cuda",
        "lab_version": __version__,
        "timing_protocol": PROTOCOL,
        "measurement_scope": (
            "Fresh worker per arm; CUDA operation block only. Startup, input preparation, "
            "warmups, backend/precision setup and output serialization excluded. Cold means "
            "zero warmups, not process startup; later iterations may be warm. CUDA events measure stream time."
        ),
        "asset_manifest_complete": True,
        "baseline": baseline,
        "candidate": candidate,
        "native_source_sha256": sha256(Path(__file__)),
        "telemetry_source_sha256": sha256(Path(__file__).with_name("telemetry.py")),
        "spec_sha256": sha256(spec_path),
        "note": (
            "Tensor-level CUDA benchmark, not full model inference. Auto dispatch may select the same "
            "backend. Timing differs from v0.2.0."
        ),
    }


def _validate_pair(root: Path, baseline, candidate, spec):
    if baseline["input_sha256"] != candidate["input_sha256"]:
        raise ValueError("Different A/B input hashes")
    baseline_path = root / baseline["trial"] / "output.npy"
    candidate_path = root / candidate["trial"] / "output.npy"
    for row, path in ((baseline, baseline_path), (candidate, candidate_path)):
        if sha256(path) != row["output_sha256"]:
            raise ValueError(f"Output hash mismatch: {row['variant']}")
    comparison = compare_outputs(
        np.load(baseline_path, mmap_mode="r", allow_pickle=False),
        np.load(candidate_path, mmap_mode="r", allow_pickle=False),
        spec["dtype"], spec["workload"],
    )
    candidate.update({f"numerical_{key}": value for key, value in comparison.items()})
    write_json(root / f"pair-{candidate['pair']:03d}-quality.json", comparison)
    if not comparison["within_tolerance"]:
        raise ValueError("Numerical tolerance exceeded")


def _complete_pair(root, baseline, candidate, spec):
    try:
        _validate_pair(root, baseline, candidate, spec)
    except KeyboardInterrupt:
        record_failure(root / candidate["trial"], candidate, RuntimeError("Interrupted"))
        raise
    except (OSError, ValueError, KeyError, EOFError, TypeError) as exc:
        record_failure(root / candidate["trial"], candidate, exc)
        print(f"  Pair {candidate['pair']} validation failed: {exc}", flush=True)


def _run_trial(spec_path: Path, trial: Path, variant: str, spec, env):
    command = [
        sys.executable, "-m", "benchmark_lab.native", "worker",
        str(spec_path), str(trial), variant,
    ]
    result_path = trial / "result.json"
    timeout = spec["timeout"]
    process = None
    code = None
    interrupted = False
    row = {"status": "failed"}
    try:
        process = subprocess.Popen(command, env=env)
        code = process.wait(timeout=timeout)
    except KeyboardInterrupt:
        interrupted = True
        record_failure(trial, row, RuntimeError("Interrupted"))
    except subprocess.TimeoutExpired:
        record_failure(trial, row, TimeoutError(f"Worker timed out after {timeout} s"))
    except OSError as exc:
        stage = "launch" if process is None else "wait"
        record_failure(trial, row, RuntimeError(f"Worker {stage} failed: {exc}"))
    finally:
        if code is None:
            cleanup_process(process, trial, row)

    if code is not None:
        try:
            result = read_json(result_path)
            if not isinstance(result, dict) or result.get("status") not in ("ok", "failed"):
                raise ValueError("Invalid worker result status")
            row = result
        except (OSError, ValueError) as exc:
            record_failure(trial, row, RuntimeError(f"Worker exited {code}; invalid or missing result: {exc}"))
        else:
            if not code or row["status"] == "failed":
                return row
            record_failure(trial, row, RuntimeError(f"Worker exit {code}"))
    write_json(result_path, row)
    if interrupted:
        raise KeyboardInterrupt
    return row


def run_native(spec, out: str | Path) -> tuple[Path, bool]:
    spec = validate_spec(spec).copy()
    with closing(GPU(spec["gpu_index"])) as gpu:
        spec["gpu_index"] = gpu.info["index"]
        root = Path(out).resolve() / ("cuda_" + spec["workload"] + "-" + uuid.uuid4().hex[:12])
        root.mkdir(parents=True)
        print(f"Results: {root}", flush=True)
        spec_path = root / "native_spec.json"
        write_json(spec_path, spec)
        if spec["mode"] == "cold" and spec["iterations"] > 1:
            print(
                "Note: cold is a zero-warmup block; use --iterations 1 for the first operation.",
                flush=True,
            )
        env = cuda_env(gpu.info)
        runtime = _probe(env)
        write_json(root / "environment.json", {
            "timestamp_utc": utc(), "platform": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "ram_total_bytes": psutil.virtual_memory().total,
            "gpu": gpu.info, "runtime": runtime,
            "lab_git": git_state(Path(__file__).resolve().parents[1]),
        })
        write_json(root / "manifest.json", _manifest(spec, spec_path))
        order = plan(spec["repeats"], spec["seed"])
        rows = []
        pending = {}
        try:
            for index, (pair, variant) in enumerate(order, 1):
                if index > 1 and spec["cooldown"]:
                    time.sleep(spec["cooldown"])
                trial = root / f"{pair:03d}-{variant}"
                trial.mkdir()
                print(f"[{index}/{len(order)}] Pair {pair}: {variant}", flush=True)
                row = {"status": "failed"}
                try:
                    try:
                        row = _run_trial(spec_path, trial, variant, spec, env)
                    except KeyboardInterrupt:
                        result_path = trial / "result.json"
                        if result_path.is_file():
                            try:
                                result = read_json(result_path)
                                if isinstance(result, dict):
                                    row = result
                            except (OSError, ValueError):
                                pass
                        if row.get("error") != "Interrupted" or row.get("status") != "failed":
                            record_failure(trial, row, RuntimeError("Interrupted"))
                        raise
                    row.update(pair=pair, variant=variant, trial=trial.name)
                    partner = pending.pop(pair, None)
                    if partner is None:
                        pending[pair] = row
                    elif partner["status"] == row["status"] == "ok":
                        baseline, candidate = (partner, row) if variant == "candidate" else (row, partner)
                        try:
                            _complete_pair(root, baseline, candidate, spec)
                        finally:
                            if candidate is not row:
                                write_json(root / candidate["trial"] / "result.json", candidate)
                finally:
                    row.update(pair=pair, variant=variant, trial=trial.name)
                    write_json(trial / "result.json", row)
                    rows.append(row)
                    write_json(root / "results.json", rows)
                    save_csv(root / "results.csv", rows)
                print(f"  {row['status']} | {row.get('wall_time_s', 'N/A')} s", flush=True)
                if row.get("cleanup_error"):
                    break
        finally:
            if rows:
                from .report import report

                report(root)
        return root, len(rows) == len(order) and all(row["status"] == "ok" for row in rows)


def main() -> int:
    if sys.argv[1:] == ["probe"]:
        try:
            torch = torch_cuda()
            inputs = torch.ones((16, 16), device="cuda")
            output = inputs @ inputs
            torch.cuda.synchronize()
            if output[0, 0].item() != 16.0:
                raise RuntimeError("CUDA smoke test returned an unexpected result")
            print("\n" + PROBE_MARKER + json.dumps(runtime_info(torch)), flush=True)
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if len(sys.argv) == 5 and sys.argv[1] == "worker":
        return work(*sys.argv[2:])
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
