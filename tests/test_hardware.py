# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark_lab import hardware
from benchmark_lab.hardware import run_hardware


def test_invalid_hardware_size():
    with pytest.raises(ValueError, match="size"):
        run_hardware("matmul", size=1)


def test_invalid_hardware_workload():
    with pytest.raises(ValueError, match="workload"):
        run_hardware("unknown")


@pytest.mark.parametrize("kwargs", [
    {"gpu_index": -1}, {"gpu_index": True}, {"gpu_index": "0"},
    {"dtype": "double"}, {"dtype": "int8", "size": 17},
    {"iterations": 0}, {"iterations": True}, {"backend": "unknown"},
])
def test_invalid_hardware_spec(kwargs):
    with pytest.raises(ValueError):
        run_hardware("matmul", **kwargs)


@pytest.mark.parametrize("dtype, capability", [("fp8", [8, 6]), ("bfloat16", [7, 5])])
def test_hardware_unsupported_dtype(monkeypatch, dtype, capability):
    cuda = SimpleNamespace(device_count=lambda: 1, device=lambda device: nullcontext())
    torch = SimpleNamespace(cuda=cuda, device=str, inference_mode=nullcontext)
    monkeypatch.setattr(hardware, "torch_cuda", lambda: torch)
    monkeypatch.setattr(hardware, "runtime_info", lambda torch: {
        "compute_capability": capability, "torch": "test", "cuda_device": "test",
    })
    spec = hardware._spec("matmul", dtype, 16, 1, None, "sdpa")
    assert hardware._worker(spec)["status"] == "skipped"


def test_bandwidth_default_and_budget():
    spec = hardware._spec("bandwidth", "float16", None, 10, None, "sdpa")
    assert spec["size"] == 8192
    assert spec["size"] ** 2 * 2 == 128 * 1024**2
    assert hardware._budget(spec, 1024**3) == 384 * 1024**2
    with pytest.raises(RuntimeError, match="VRAM budget"):
        hardware._budget(spec, 256 * 1024**2)


@pytest.mark.parametrize("backend", ["flash", "sage"])
def test_fused_attention_budget_is_linear(backend):
    spec = hardware._spec("attention", "float16", 8192, 10, None, backend)
    estimate = hardware._budget(spec, 512 * 1024**2)
    smaller = dict(spec, size=4096)
    assert hardware._budget(smaller, 512 * 1024**2) * 2 == estimate
    with pytest.raises(RuntimeError, match="VRAM budget"):
        hardware._budget(spec, estimate)


def test_sdpa_budget_keeps_quadratic_fallback():
    spec = hardware._spec("attention", "float16", 8192, 10, None, "sdpa")
    with pytest.raises(RuntimeError, match="VRAM budget"):
        hardware._budget(spec, 512 * 1024**2)
    expected = 8 * 8192**2 * 16 + 8 * 8192 * 64 * 32
    assert hardware._budget(spec, 16 * 1024**3) == expected


def test_worker_gpu_selection(monkeypatch):
    closed = []
    gpu = SimpleNamespace(
        info={"uuid": "GPU-test", "index": 2, "name": "Test GPU"},
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(hardware, "GPU", lambda index: gpu if index == 2 else None)

    def run(command, **kwargs):
        assert command[-1] == "benchmark_lab.hardware"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"
        assert json.loads(kwargs["input"])["size"] == 8192
        return SimpleNamespace(
            returncode=0, stdout='{"status": "completed", "device": "Test GPU"}', stderr="",
        )

    monkeypatch.setattr(hardware.subprocess, "run", run)
    monkeypatch.setattr(hardware, "git_state", lambda path: {})
    result = run_hardware("bandwidth", gpu_index=2)
    assert closed == [True]
    assert result["nvml"]["index"] == 2


def test_event_blocks(monkeypatch):
    counts = []
    resets = []

    def measure(torch, operation, iterations):
        counts.append(iterations)
        for _ in range(iterations):
            output = operation()
        return output, {
            "cuda_event_time_s": iterations * 0.0001,
            "mean_operation_ms": 0.2,
        }

    monkeypatch.setattr(hardware, "_measure", measure)
    torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: resets.append(1)))
    output, rows = hardware._measure_trials(torch, lambda: 42, 10)
    assert output == 42
    assert counts == [1, 3, 10, 3, 10, 3, 10]
    assert len(resets) == 3
    assert rows[0]["first_call_ms"] == 0.2
    assert all(row["first_call_ms"] is None for row in rows[1:])
    assert all(row["mean_cuda_operation_ms"] == pytest.approx(0.1) for row in rows)


def test_hardware_input_hash_normalizes_flash_layout():
    torch = pytest.importorskip("torch")
    tensor = torch.arange(1 * 8 * 16 * 64, dtype=torch.float32).reshape(1, 8, 16, 64)
    flash = tensor.transpose(1, 2).contiguous()
    expected = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    assert hardware._input_hash(torch, (tensor,)) == expected
    assert hardware._input_hash(torch, (flash,), flash_layout=True) == expected
    matrix = tensor.reshape(128, 64).t()
    assert hardware._input_hash(torch, (matrix,)) == hashlib.sha256(matrix.contiguous().numpy().tobytes()).hexdigest()


def test_hardware_hash_transfers_before_making_contiguous():
    class Tensor:
        def __init__(self, array, cpu=False):
            self.array = array
            self.on_cpu = cpu

        def detach(self):
            return self

        def cpu(self):
            return Tensor(self.array, cpu=True)

        def transpose(self, a, b):
            assert self.on_cpu
            return Tensor(self.array.swapaxes(a, b), self.on_cpu)

        def contiguous(self):
            assert self.on_cpu
            return Tensor(np.ascontiguousarray(self.array), self.on_cpu)

        def view(self, dtype):
            return Tensor(self.array.view(dtype), self.on_cpu)

        def numpy(self):
            assert self.on_cpu
            return self.array

    torch = SimpleNamespace(uint8=np.uint8)
    data = np.arange(256, dtype=np.float32).reshape(1, 2, 16, 8)
    expected = hashlib.sha256(data.tobytes()).hexdigest()
    assert hardware._input_hash(torch, (Tensor(data),)) == expected
    flash = Tensor(np.ascontiguousarray(data.swapaxes(1, 2)))
    assert hardware._input_hash(torch, (flash,), flash_layout=True) == expected
