# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import pytest

from benchmark_lab.common import read_json, save_csv, write_json
from benchmark_lab.report import report


def test_report(tmp_path):
    rows = [
        {"pair": 1, "variant": "baseline", "status": "ok", "wall_time_s": 10},
        {"pair": 1, "variant": "candidate", "status": "ok", "wall_time_s": 8},
        {"pair": 2, "variant": "baseline", "status": "ok", "wall_time_s": 100},
        {"pair": 2, "variant": "candidate", "status": "failed"}
    ]
    write_json(tmp_path / "results.json", rows)
    save_csv(tmp_path / "results.csv", rows)
    write_json(tmp_path / "environment.json", {})
    write_json(
        tmp_path / "manifest.json",
        {"config": {"technology": "workflow_comparison"}, "measurement_scope": "test fixture"}
    )
    report(tmp_path)
    summary = read_json(tmp_path / "summary.json")["wall_time_s"]
    assert summary["pairs"] == 1 and summary["paired_reduction_pct_median"] == 20
    assert (tmp_path / "charts/wall_time_s.png").is_file()
    assert "Failed trials: 1 / 4" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def test_report_revision_and_telemetry_failure(tmp_path):
    write_json(tmp_path / "environment.json", {"lab_git": {"commit": "test-commit", "dirty": True}})
    write_json(tmp_path / "manifest.json", {
        "backend": "external", "config": {"technology": "external", "repeats": 1},
        "measurement_scope": "test",
    })
    write_json(tmp_path / "results.json", [
        {"pair": 1, "variant": "baseline", "status": "ok", "wall_time_s": 1},
        {"pair": 1, "variant": "candidate", "status": "failed", "wall_time_s": 0.5,
         "error": "sensor\nfailure", "telemetry_error": "sensor failure",
         "cleanup_error": "cleanup failed"},
    ])
    report(tmp_path)
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "`test-commit` (dirty)" in text
    assert "sensor failure" in text
    assert "- Pair 1, candidate: sensor failure; cleanup failed" in text.splitlines()
    assert "upper bound on unique resident pages" in text
    assert read_json(tmp_path / "summary.json") == {}


def test_report_preserves_metrics_and_temperature_units(tmp_path):
    write_json(tmp_path / "environment.json", {})
    write_json(tmp_path / "manifest.json", {
        "backend": "external", "config": {"technology": "external", "repeats": 1},
        "measurement_scope": "test",
    })
    write_json(tmp_path / "results.json", [
        {"pair": 1, "variant": "baseline", "status": "ok", "wall_time_s": 4, "peak_gpu_temp_c": 60},
        {"pair": 1, "variant": "candidate", "status": "ok", "wall_time_s": 2, "peak_gpu_temp_c": 50},
    ])
    report(tmp_path)
    metrics = read_json(tmp_path / "summary.json")
    assert metrics["wall_time_s"]["paired_reduction_pct_median"] == 50
    assert metrics["peak_gpu_temp_c"]["paired_reduction_pct_median"] is None


def test_quality_failure_keeps_valid_performance_pair(tmp_path):
    write_json(tmp_path / "environment.json", {})
    write_json(tmp_path / "manifest.json", {
        "config": {"technology": "video_processing", "quality": {"confirm_sdr": True}},
        "measurement_scope": "test",
    })
    rows = []
    for pair in (1, 2):
        for variant in ("candidate", "baseline"):
            rows.append({
                "pair": pair, "variant": variant, "status": "ok", "wall_time_s": pair,
                "quality_status": "failed" if pair == 1 and variant == "baseline" else "ok",
                "reference_ssim": 0.95 if pair == 2 else 0.2,
            })
    write_json(tmp_path / "results.json", rows)
    report(tmp_path)
    summary = read_json(tmp_path / "summary.json")
    assert summary["wall_time_s"]["pairs"] == 2
    assert summary["reference_ssim"] == {
        "pairs": 1, "baseline_median": 0.95, "candidate_median": 0.95,
    }


def test_native_report(tmp_path, native_spec):
    write_json(tmp_path / "environment.json", {})
    write_json(
        tmp_path / "manifest.json",
        {
            "backend": "standalone_cuda",
            "config": {"technology": "cuda_attention", "controlled_variables": native_spec},
            "measurement_scope": "test fixture",
            "baseline": "math",
            "candidate": "auto",
            "note": "Synthetic workload"
        }
    )
    write_json(
        tmp_path / "results.json",
        [
            {
                "pair": 1,
                "variant": "baseline",
                "status": "ok",
                "wall_time_s": 2,
                "peak_torch_allocated_bytes": 1024
            },
            {
                "pair": 1,
                "variant": "candidate",
                "status": "ok",
                "wall_time_s": 1,
                "peak_torch_allocated_bytes": 512,
                "numerical_relative_rmse": 1e-05,
                "numerical_relative_rmse_limit": 0.0001,
                "numerical_within_tolerance": True
            }
        ]
    )
    report(tmp_path)
    text = (tmp_path / "REPORT.md").read_text()
    assert "Synthetic workload" in text and "2 / 6" in text and ("Numerical comparison" in text)
    assert read_json(tmp_path / "summary.json")["peak_torch_allocated_bytes"]["paired_reduction_pct_median"] == 50


def test_report_excludes_unvalidated_native_pair(tmp_path, monkeypatch):
    monkeypatch.setattr("benchmark_lab.report._chart", lambda *args: None)
    write_json(tmp_path / "environment.json", {})
    write_json(tmp_path / "manifest.json", {
        "backend": "standalone_cuda", "config": {
            "technology": "cuda_attention", "controlled_variables": {"repeats": 2},
        },
        "measurement_scope": "test", "baseline": "math", "candidate": "auto", "note": "test",
    })
    rows = [
        {"pair": 1, "variant": "baseline", "status": "ok", "wall_time_s": 4},
        {"pair": 1, "variant": "candidate", "status": "ok", "wall_time_s": 2,
         "numerical_within_tolerance": True},
        {"pair": 2, "variant": "baseline", "status": "ok", "wall_time_s": 100},
        {"pair": 2, "variant": "candidate", "status": "ok", "wall_time_s": 1},
    ]
    write_json(tmp_path / "results.json", rows)
    report(tmp_path)
    summary = read_json(tmp_path / "summary.json")
    assert summary["wall_time_s"]["pairs"] == 1
    assert summary["wall_time_s"]["paired_reduction_pct_median"] == 50
    assert "Validated pairs within tolerance: 1 / 2" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def test_duplicate_report_trial_is_rejected(tmp_path):
    write_json(tmp_path / "environment.json", {})
    write_json(tmp_path / "manifest.json", {"config": {"technology": "test"}})
    row = {"pair": 1, "variant": "candidate", "status": "ok"}
    write_json(tmp_path / "results.json", [row, row])
    with pytest.raises(ValueError, match="Duplicate trial"):
        report(tmp_path)
