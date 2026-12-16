# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import csv
import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark_lab import native
from benchmark_lab.common import read_json, sha256, write_json
from benchmark_lab.native import (
    compare_outputs,
    make_inputs,
    prepared_operation,
    torch_cuda,
    validate_spec,
)


@pytest.fixture
def spec(native_spec):
    return dict(native_spec, repeats=2, iterations=3, cooldown=0, timeout=60)


def test_spec(native_spec):
    assert validate_spec(native_spec) == native_spec


@pytest.mark.parametrize(
    "change",
    [
        {"size": 0},
        {"mode": "cold"},
        {"workload": "bad"},
        {"interval": 0.01},
        {"warmups": 0},
        {"workload": "matmul", "dtype": "float16"}
    ]
)
def test_invalid_spec(native_spec, change):
    with pytest.raises(ValueError):
        validate_spec(dict(native_spec, **change))


@pytest.mark.parametrize("field,value", [
    ("gpu_index", True), ("gpu_index", -1), ("gpu_index", 0.5),
    ("gpu_index", "0"), ("interval", True), ("cooldown", False),
    ("timeout", True), ("timeout", float("inf")), ("interval", float("nan")),
    ("iterations", True), ("cooldown", "0"),
])
def test_invalid_native_parameters(spec, field, value):
    spec[field] = value
    with pytest.raises(ValueError, match=field):
        native.validate_spec(spec)


def test_missing_gpu_index(spec):
    del spec["gpu_index"]
    with pytest.raises(ValueError, match="gpu_index"):
        native.validate_spec(spec)


def test_zero_warmup_block_remains_supported(spec):
    spec.update(mode="cold", warmups=0, iterations=10)
    assert native.validate_spec(spec)["iterations"] == 10


def test_no_cpu_fallback(monkeypatch):
    torch = pytest.importorskip("torch")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        torch_cuda()


def test_probe_with_extra_output(monkeypatch):
    runtime = {"cuda_available": True, "cuda_device": "test"}
    stdout = "Starting CUDA\r\n" + native.PROBE_MARKER + json.dumps(runtime) + "\r\nFinal message\r\n"

    def run(command, **kwargs):
        assert command[-2:] == ["benchmark_lab.native", "probe"]
        assert kwargs["capture_output"] and kwargs["text"]
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="warning")

    monkeypatch.setattr(native, "subprocess", SimpleNamespace(run=run))
    assert native._probe({}) == runtime


@pytest.mark.parametrize("stdout, message", [
    ('{"cuda_available": true}', "exactly one probe record"),
    (native.PROBE_MARKER + '{}\n' + native.PROBE_MARKER + '{}', "exactly one probe record"),
    (native.PROBE_MARKER + '{', "valid JSON"),
    (native.PROBE_MARKER + '[]', "JSON object"),
])
def test_probe_rejects_invalid_output(monkeypatch, stdout, message):
    result = SimpleNamespace(returncode=0, stdout=stdout, stderr="")
    monkeypatch.setattr(native, "subprocess", SimpleNamespace(run=lambda *args, **kwargs: result))
    with pytest.raises(RuntimeError, match=message):
        native._probe({})


def test_probe_failure_reports_stderr(monkeypatch):
    result = SimpleNamespace(returncode=1, stdout="", stderr="CUDA unavailable\n")
    monkeypatch.setattr(native, "subprocess", SimpleNamespace(run=lambda *args, **kwargs: result))
    with pytest.raises(RuntimeError, match="CUDA preflight failed: CUDA unavailable"):
        native._probe({})


def test_probe_worker_output(monkeypatch, capsys):
    runtime = {"cuda_available": True}
    torch = SimpleNamespace(
        ones=lambda shape, device: np.ones(shape),
        cuda=SimpleNamespace(synchronize=lambda: None),
    )

    def load_torch():
        print("Starting CUDA", end="")
        return torch

    monkeypatch.setattr(native, "sys", SimpleNamespace(argv=["native", "probe"]))
    monkeypatch.setattr(native, "torch_cuda", load_torch)
    monkeypatch.setattr(native, "runtime_info", lambda torch: runtime)
    assert native.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "Starting CUDA", native.PROBE_MARKER + json.dumps(runtime),
    ]


def test_attention_budget_keeps_math_fallback(spec):
    estimate = spec["heads"] * spec["size"] ** 2 * 16
    estimate += spec["heads"] * spec["size"] * spec["head_dim"] * 32
    torch = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda: (estimate, estimate)))
    with pytest.raises(RuntimeError, match="free VRAM budget"):
        native._check_budget(torch, spec)
    torch.cuda.mem_get_info = lambda: (estimate * 2, estimate * 2)
    native._check_budget(torch, spec)


def test_compare():
    a = np.ones((4, 4))
    result = compare_outputs(a, a, "float32", "attention")
    assert result["identical"] and result["within_tolerance"]
    assert not compare_outputs(a, a * 2, "float32", "attention")["within_tolerance"]
    with pytest.raises(ValueError):
        compare_outputs(a, a[:1], "float32", "attention")
    with pytest.raises(ValueError):
        compare_outputs(a, a * np.nan, "float32", "attention")


def test_empty_output_rejected():
    with pytest.raises(ValueError, match="Output shape"):
        native.compare_outputs(np.array([]), np.array([]), "float32", "attention")


def test_native_comparison_streams_large_noncontiguous_arrays(tmp_path):
    baseline = np.linspace(-1, 1, 600000, dtype=np.float32).reshape(1000, 600).T
    candidate = baseline.copy()
    candidate[-1, -1] += 0.125
    np.save(tmp_path / "base.npy", baseline)
    mapped = np.load(tmp_path / "base.npy", mmap_mode="r", allow_pickle=False)
    result = native.compare_outputs(mapped, candidate, "float32", "attention")
    expected = candidate.astype(np.float64) - baseline.astype(np.float64)
    assert result["rmse"] == pytest.approx(np.sqrt(np.mean(expected**2)))
    assert result["relative_rmse"] == pytest.approx(
        np.sqrt(np.mean(expected**2)) / np.sqrt(np.mean(baseline.astype(np.float64)**2)),
    )
    assert result["max_abs_error"] == 0.125
    assert not result["identical"]
    candidate[-1, -1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        native.compare_outputs(mapped, candidate, "float32", "attention")
    del mapped


def test_attention_cpu_arithmetic(native_spec):
    torch = pytest.importorskip("torch")
    baseline_inputs = make_inputs(torch, native_spec)
    candidate_inputs = make_inputs(torch, native_spec)
    assert all(torch.equal(a, b) for a, b in zip(baseline_inputs, candidate_inputs, strict=True))
    with prepared_operation(torch, native_spec, "baseline", baseline_inputs) as execute:
        baseline = execute()
    with prepared_operation(torch, native_spec, "candidate", candidate_inputs) as execute:
        candidate = execute()
    comparison = compare_outputs(baseline.numpy(), candidate.numpy(), "float32", "attention")
    assert comparison["within_tolerance"]


def test_attention_backend_scoped_to_trial(spec, monkeypatch):
    torch = pytest.importorskip("torch")

    from torch.nn import attention

    calls = []
    original = attention.sdpa_kernel

    @contextmanager
    def tracked(backend):
        calls.append("enter")
        with original(backend):
            yield
        calls.append("exit")

    monkeypatch.setattr(attention, "sdpa_kernel", tracked)
    inputs = native.make_inputs(torch, spec)
    with native.prepared_operation(torch, spec, "baseline", inputs) as execute:
        for _ in range(3):
            assert execute().shape == inputs[0].shape
        assert calls == ["enter"]
    assert calls == ["enter", "exit"]
    with native.prepared_operation(torch, spec, "candidate", inputs) as execute:
        execute()
    assert calls == ["enter", "exit"]


@pytest.mark.parametrize("variant,precision", [("baseline", "highest"), ("candidate", "high")])
def test_matmul_policy_set_once_and_restored(spec, variant, precision):
    spec.update(workload="matmul")
    calls = []
    torch = SimpleNamespace(
        get_float32_matmul_precision=lambda: "medium",
        set_float32_matmul_precision=calls.append,
    )
    matrix = np.eye(2)
    with native.prepared_operation(torch, spec, variant, (matrix, matrix)) as execute:
        for _ in range(10):
            np.testing.assert_array_equal(execute(), matrix)
        assert calls == [precision]
    assert calls == [precision, "medium"]


def test_matmul_policy_restored_after_error(spec):
    spec.update(workload="matmul")
    calls = []
    torch = SimpleNamespace(
        get_float32_matmul_precision=lambda: "medium",
        set_float32_matmul_precision=calls.append,
    )
    with (
        pytest.raises(RuntimeError, match="operation failed"),
        native.prepared_operation(torch, spec, "candidate", (None, None)),
    ):
        raise RuntimeError("operation failed")
    assert calls == ["high", "medium"]


def test_measure_event_order_and_last_output():
    calls = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            calls.append("record")

        def elapsed_time(self, other):
            return 15.0

    cuda = SimpleNamespace(
        Event=Event,
        synchronize=lambda: calls.append("sync"),
        max_memory_allocated=lambda: 128,
        max_memory_reserved=lambda: 256,
    )
    torch = SimpleNamespace(cuda=cuda)

    def execute():
        calls.append("op")
        return calls.count("op")

    output, metrics = native._measure(torch, execute, 3)
    assert calls == ["record", "op", "op", "op", "record", "sync"]
    assert output == 3
    assert metrics["cuda_event_time_s"] == pytest.approx(0.015)
    assert metrics["peak_torch_allocated_bytes"] == 128
    assert metrics["peak_torch_reserved_bytes"] == 256


def test_pair_verifies_output_hashes(tmp_path, spec):
    rows = []
    for variant in ("baseline", "candidate"):
        folder = tmp_path / variant
        folder.mkdir()
        path = folder / "output.npy"
        np.save(path, np.ones((2, 2)), allow_pickle=False)
        rows.append({
            "pair": 1, "trial": variant, "variant": variant,
            "input_sha256": "input", "output_sha256": sha256(path),
        })
    native._validate_pair(tmp_path, *rows, spec)
    assert rows[1]["numerical_within_tolerance"] is True
    np.save(tmp_path / "candidate" / "output.npy", np.zeros((2, 2)), allow_pickle=False)
    with pytest.raises(ValueError, match="Output hash mismatch"):
        native._validate_pair(tmp_path, *rows, spec)


def test_worker_timeout_is_persisted(tmp_path, spec, monkeypatch):
    class Process:
        killed = False

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("worker", timeout)
            assert timeout == 5
            return -9

        def poll(self):
            return -9 if self.killed else None

        def kill(self):
            self.killed = True

    process = Process()
    monkeypatch.setattr(native.subprocess, "Popen", lambda *a, **kw: process)
    row = native._run_trial(tmp_path / "spec.json", tmp_path, "baseline", spec, {})
    assert process.killed
    assert row["status"] == "failed"
    assert "timed out" in row["error"]
    assert json.loads((tmp_path / "result.json").read_text()) == row


def test_invalid_worker_result(tmp_path, spec, monkeypatch):
    (tmp_path / "result.json").write_text("not json")
    monkeypatch.setattr(native.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(wait=lambda **kw: 0))
    row = native._run_trial(tmp_path / "spec.json", tmp_path, "candidate", spec, {})
    assert row["status"] == "failed"
    assert "invalid or missing result" in row["error"]


def test_invalid_worker_result_type_is_recorded(tmp_path, spec, monkeypatch):
    write_json(tmp_path / "result.json", [])
    monkeypatch.setattr(native.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(wait=lambda **kw: 0))
    row = native._run_trial(tmp_path / "spec.json", tmp_path, "candidate", spec, {})
    assert row["status"] == "failed"
    assert "Invalid worker result status" in row["error"]
    assert (tmp_path / "error.txt").is_file()


def test_worker_validation_failure_is_persisted(tmp_path, spec):
    spec["gpu_index"] = True
    path = tmp_path / "spec.json"
    write_json(path, spec)
    assert native.work(path, tmp_path / "trial", "baseline") == 1
    row = json.loads((tmp_path / "trial" / "result.json").read_text())
    assert row["status"] == "failed"
    assert "gpu_index" in row["error"]


@pytest.mark.parametrize("gpu_index,mask,message", [
    (None, None, "resolved gpu_index"),
    (0, None, "CUDA_VISIBLE_DEVICES"),
    (0, "0", "CUDA_VISIBLE_DEVICES"),
    (0, "GPU-other", "CUDA_VISIBLE_DEVICES"),
])
def test_worker_rejects_unbound_device(tmp_path, spec, monkeypatch, gpu_index, mask, message):
    spec["gpu_index"] = gpu_index
    path = tmp_path / "spec.json"
    write_json(path, spec)
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    closed = []
    device = SimpleNamespace(info={"uuid": "GPU-selected"}, close=lambda: closed.append(True))
    monkeypatch.setattr(native, "GPU", lambda index: device)
    monkeypatch.setattr(native, "torch_cuda", lambda: pytest.fail("CUDA initialized before device check"))
    trial = tmp_path / "trial"
    assert native.work(path, trial, "baseline") == 1
    row = json.loads((trial / "result.json").read_text())
    assert row["status"] == "failed"
    assert message in row["error"]
    assert closed == ([] if gpu_index is None else [True])


def test_worker_accepts_matching_device_mask(tmp_path, spec, monkeypatch):
    spec["gpu_index"] = 0
    path = tmp_path / "spec.json"
    write_json(path, spec)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-selected")
    device = SimpleNamespace(info={"uuid": "GPU-selected"}, close=lambda: None)
    monkeypatch.setattr(native, "GPU", lambda index: device)

    def stop_after_binding():
        raise RuntimeError("CUDA initialization reached")

    monkeypatch.setattr(native, "torch_cuda", stop_after_binding)
    trial = tmp_path / "trial"
    assert native.work(path, trial, "candidate") == 1
    assert json.loads((trial / "result.json").read_text())["error"] == "CUDA initialization reached"


def test_worker_keeps_original_error_when_log_is_unwritable(tmp_path, spec):
    trial = tmp_path / "trial"
    (trial / "error.txt").mkdir(parents=True)
    spec["gpu_index"] = -1
    path = tmp_path / "spec.json"
    write_json(path, spec)
    assert native.work(path, trial, "baseline") == 1
    result = json.loads((trial / "result.json").read_text())
    assert "gpu_index" in result["error"]
    assert result["error_log_error"]


def test_interrupted_worker_is_reaped(tmp_path, spec, monkeypatch):
    events = []

    def wait(timeout=None):
        if not events:
            raise KeyboardInterrupt
        assert timeout == 5
        events.append("wait")
        return -9

    process = SimpleNamespace(wait=wait, kill=lambda: events.append("kill"), poll=lambda: None)
    monkeypatch.setattr(native.subprocess, "Popen", lambda *args, **kwargs: process)
    with pytest.raises(KeyboardInterrupt):
        native._run_trial(tmp_path / "spec.json", tmp_path, "baseline", spec, {})
    assert events == ["kill", "wait"]


def test_controller_keeps_failed_pair_and_continues(tmp_path, spec, monkeypatch):
    class Device:
        def __init__(self):
            self.info = {"index": 0, "uuid": "test-uuid"}
            self.closed = False

        def close(self):
            self.closed = True

    device = Device()
    monkeypatch.setattr(native, "GPU", lambda index: device)
    monkeypatch.setattr(native, "_probe", lambda env: {"cuda_available": True})
    seen = []
    sequence = []
    spec["cooldown"] = 4
    monkeypatch.setattr(native, "time", SimpleNamespace(sleep=lambda seconds: sequence.append(seconds)))

    def run_trial(spec_path, trial, variant, spec, env):
        assert env["CUDA_VISIBLE_DEVICES"] == "test-uuid"
        seen.append(trial.name)
        sequence.append(trial.name)
        if trial.name == "001-candidate":
            return {"status": "failed", "error": "Worker timed out"}
        path = trial / "output.npy"
        np.save(path, np.ones((2, 2)), allow_pickle=False)
        return {
            "status": "ok", "input_sha256": "input", "output_sha256": sha256(path),
            "wall_time_s": 1.0, "peak_torch_allocated_bytes": 128,
        }

    monkeypatch.setattr(native, "_run_trial", run_trial)
    root, ok = native.run_native(spec, tmp_path)
    assert not ok
    assert len(seen) == 4
    assert sequence == [seen[0], 4, seen[1], 4, seen[2], 4, seen[3]]
    assert device.closed
    rows = json.loads((root / "results.json").read_text())
    assert sum(row["status"] == "failed" for row in rows) == 1
    summary = json.loads((root / "summary.json").read_text())
    assert summary["wall_time_s"]["pairs"] == 1
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["timing_protocol"] == native.PROTOCOL
    assert manifest["lab_version"] == "0.2.1"
    assert native.PROTOCOL in (root / "REPORT.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("order", [("baseline", "candidate"), ("candidate", "baseline")])
@pytest.mark.parametrize("failure", [None, "tolerance", "input_hash", "output_hash"])
def test_pair_result_files_match_summary(tmp_path, spec, monkeypatch, order, failure):
    spec["repeats"] = 1
    device = SimpleNamespace(info={"index": 0, "uuid": "GPU-selected"}, close=lambda: None)
    monkeypatch.setattr(native, "GPU", lambda index: device)
    monkeypatch.setattr(native, "_probe", lambda env: {"cuda_available": True})
    monkeypatch.setattr(native, "plan", lambda repeats, seed: [(1, variant) for variant in order])

    def run_trial(spec_path, trial, variant, spec, env):
        candidate = variant == "candidate"
        output = trial / "output.npy"
        np.save(output, np.full((2, 2), 2.0 if candidate and failure == "tolerance" else 1.0))
        row = {
            "status": "ok",
            "input_sha256": "different" if candidate and failure == "input_hash" else "input",
            "output_sha256": "wrong" if candidate and failure == "output_hash" else sha256(output),
            "wall_time_s": 1.0,
        }
        write_json(trial / "result.json", row)
        return row

    monkeypatch.setattr(native, "_run_trial", run_trial)
    root, ok = native.run_native(spec, tmp_path)
    assert ok == (failure is None)
    rows = json.loads((root / "results.json").read_text())
    with (root / "results.csv").open(newline="", encoding="utf-8") as file:
        csv_rows = {row["variant"]: row for row in csv.DictReader(file)}
    for row in rows:
        assert json.loads((root / row["trial"] / "result.json").read_text()) == row
        assert csv_rows[row["variant"]]["status"] == row["status"]
    candidate = next(row for row in rows if row["variant"] == "candidate")
    assert candidate["status"] == ("ok" if failure is None else "failed")
    if failure in (None, "tolerance"):
        assert candidate["numerical_within_tolerance"] == (failure is None)
    if failure:
        assert csv_rows["candidate"]["error"] == candidate["error"]


@pytest.mark.parametrize("interrupt_at", ["worker", "validation"])
def test_interrupted_native_run_persists_partial_report(tmp_path, spec, monkeypatch, interrupt_at):
    spec["repeats"] = 1
    device = SimpleNamespace(info={"index": 0, "uuid": "GPU-selected"}, close=lambda: None)
    monkeypatch.setattr(native, "GPU", lambda index: device)
    monkeypatch.setattr(native, "_probe", lambda env: {"cuda_available": True})
    monkeypatch.setattr(native, "plan", lambda *args: [(1, "candidate"), (1, "baseline")])

    def run_trial(spec_path, trial, variant, spec, env):
        if interrupt_at == "worker" and variant == "candidate":
            write_json(trial / "result.json", {
                "status": "failed", "error": "Interrupted", "cleanup_error": "cleanup timed out",
            })
            raise KeyboardInterrupt
        output = trial / "output.npy"
        np.save(output, np.ones((2, 2)))
        return {
            "status": "ok", "input_sha256": "input", "output_sha256": sha256(output),
            "wall_time_s": 1.0,
        }

    def validate_pair(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(native, "_run_trial", run_trial)
    monkeypatch.setattr(native, "_validate_pair", validate_pair)
    with pytest.raises(KeyboardInterrupt):
        native.run_native(spec, tmp_path)
    root = next(tmp_path.iterdir())
    rows = read_json(root / "results.json")
    assert len(rows) == (1 if interrupt_at == "worker" else 2)
    assert rows[0]["variant"] == "candidate"
    assert rows[0]["status"] == "failed"
    assert rows[0]["error"] == "Interrupted"
    if interrupt_at == "worker":
        assert rows[0]["cleanup_error"] == "cleanup timed out"
    for row in rows:
        assert read_json(root / row["trial"] / "result.json") == row
    assert (root / "REPORT.md").is_file()
    assert read_json(root / "summary.json") == {}
