# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

from types import SimpleNamespace

import pytest

from benchmark_lab.common import save_csv, write_json
from benchmark_lab.telemetry import (
    GPU,
    Sampler,
    TrialTelemetry,
    finalize_telemetry,
    summarize,
)


@pytest.mark.parametrize("value", [True, -1, "0", 0.5])
def test_gpu_index_rejected_before_nvml(value):
    with pytest.raises(ValueError, match="GPU index"):
        GPU(value)


def test_telemetry():
    rows = [{"t_s": i * 0.1, "gpu_power_w": 100.0, "device_vram_used_bytes": i * 1024} for i in range(11)]
    summary = summarize(rows, 0.1)
    assert summary["gpu_energy_estimate_j"] == pytest.approx(100)
    assert summary["peak_device_vram_bytes"] == 10240
    assert summary["peak_gpu_temp_c"] is None


def test_telemetry_gap():
    summary = summarize([{"t_s": 0, "gpu_power_w": 100}, {"t_s": 2, "gpu_power_w": 100}], 0.1)
    assert summary["gpu_energy_estimate_j"] is None


def test_missing_telemetry():
    summary = summarize([], 0.1)
    assert summary["peak_device_vram_bytes"] is None and summary["gpu_energy_estimate_j"] is None


def test_short_energy_window(tmp_path):
    row = {"status": "ok"}
    sampler = SimpleNamespace(
        rows=[{"t_s": 0, "gpu_power_w": 100}, {"t_s": 0.1, "gpu_power_w": 100}],
        error=None, interval=0.1,
    )
    finalize_telemetry(row, sampler, tmp_path / "telemetry.csv", save_csv,
                       minimum_energy_window=0.5)
    assert row["status"] == "ok"
    assert row["gpu_energy_estimate_j"] is None


def test_trial_telemetry_uses_common_energy_window(tmp_path):
    saved = []
    row = {"status": "ok"}
    telemetry = TrialTelemetry(row, tmp_path, lambda path, rows: saved.append(path))
    telemetry.sampler = SimpleNamespace(
        rows=[{"t_s": 0, "gpu_power_w": 100}, {"t_s": 0.4, "gpu_power_w": 100}],
        interval=0.2, error=None,
    )
    telemetry.finish()
    assert saved == [tmp_path / "telemetry.csv"]
    assert row["status"] == "ok"
    assert row["gpu_energy_estimate_j"] is None


@pytest.mark.parametrize("samples", [
    [{"t_s": 0.1}, {"t_s": 0.0}],
    [{"t_s": 0}, {"t_s": float("inf")}],
    [{"t_s": 0, "gpu_power_w": float("nan")}, {"t_s": 1, "gpu_power_w": 40}],
    [{"t_s": 0, "device_vram_used_bytes": float("inf")}, {"t_s": 1}],
])
def test_invalid_samples_remain_diagnostic(tmp_path, samples):
    row = {"status": "ok"}
    sampler = SimpleNamespace(rows=samples, error=None, interval=0.1)
    finalize_telemetry(row, sampler, tmp_path / "telemetry.csv", save_csv)
    assert row["status"] == "failed"
    assert "Telemetry summary failed" in row["telemetry_error"]
    assert row["gpu_energy_estimate_j"] is None
    assert (tmp_path / "telemetry.csv").exists()
    write_json(tmp_path / "result.json", row)


def test_telemetry_preserves_primary_error(tmp_path):
    row = {"status": "failed", "error": "CUDA out of memory"}
    sampler = SimpleNamespace(rows=[], error="NVML failure", interval=0.1)
    finalize_telemetry(row, sampler, tmp_path / "telemetry.csv", save_csv)
    assert row["error"] == "CUDA out of memory"
    assert "NVML failure" in row["telemetry_error"]
    assert row["gpu_energy_estimate_j"] is None


def test_telemetry_write_error_marks_trial_failed(tmp_path):
    row = {"status": "ok"}
    sampler = SimpleNamespace(rows=[{"t_s": 0}, {"t_s": 1}], error=None, interval=0.1)

    def broken_save(*args):
        raise OSError("disk full")

    finalize_telemetry(row, sampler, tmp_path / "telemetry.csv", broken_save)
    assert row["status"] == "failed"
    assert row["error"] == "Incomplete telemetry"
    assert "disk full" in row["telemetry_error"]


def test_trial_telemetry_persists_initial_sample_failure(tmp_path):
    def fail_sample():
        raise RuntimeError("sensor unavailable")

    row = {"status": "failed", "error": "original failure"}
    trial = TrialTelemetry(row, tmp_path, lambda *args: None)
    gpu = SimpleNamespace(sample=fail_sample)
    with pytest.raises(RuntimeError, match="sensor unavailable"), trial.sample(gpu, 1, 0.1):
        pytest.fail("Initial sample failed")
    trial.finish()
    assert row["status"] == "failed"
    assert row["error"] == "original failure"
    assert "sensor unavailable" in row["telemetry_error"]
    assert (tmp_path / "error.txt").is_file()


def test_sampler_preserves_compute_failure_on_last_read(tmp_path):
    def sample():
        if readings:
            return readings.pop()
        raise RuntimeError("sensor lost")

    readings = [{"gpu_power_w": 100}]
    sampler = Sampler(SimpleNamespace(sample=sample), 1, interval=30)
    with pytest.raises(RuntimeError, match="compute failed"), sampler:
        raise RuntimeError("compute failed")

    row = {"status": "failed", "error": "compute failed"}
    finalize_telemetry(row, sampler, tmp_path / "telemetry.csv", save_csv)
    assert row["error"] == "compute failed"
    assert "sensor lost" in row["telemetry_error"]
    assert not sampler.thread.is_alive()
