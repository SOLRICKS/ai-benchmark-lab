# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import json
import sys

import pytest

from benchmark_lab import external
from benchmark_lab.common import read_json, write_json
from benchmark_lab.external import run_external


def config_file(tmp_path, cmd, candidate=None, **kwargs):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "commands": {"baseline": cmd, "candidate": candidate if candidate is not None else cmd},
        "repeats": 1, **kwargs,
    }), encoding="utf-8")
    return config


def test_external(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(0.15)"]
    root, ok = run_external(config_file(tmp_path, cmd), tmp_path / "results")
    assert ok
    assert (root / "REPORT.md").exists()
    rows = read_json(root / "results.json")
    assert len(rows) == 2
    assert all(row["gpu_energy_estimate_j"] is None for row in rows)
    assert all(row["wall_time_s"] >= 0.1 for row in rows)


def test_external_nonzero_exit(tmp_path):
    good = [sys.executable, "-c", "pass"]
    bad = [sys.executable, "-c", "raise SystemExit(7)"]
    root, ok = run_external(config_file(tmp_path, good, bad), tmp_path / "results")
    assert not ok
    row = next(row for row in read_json(root / "results.json") if row["variant"] == "candidate")
    assert row["exit_code"] == 7 and row["status"] == "failed"
    assert "Exit code 7" in (root / row["trial"] / "error.txt").read_text()
    assert "Exit code 7" in (root / "REPORT.md").read_text()


def test_external_timeout(tmp_path):
    good = [sys.executable, "-c", "pass"]
    slow = [sys.executable, "-c", "import time; time.sleep(30)"]
    root, ok = run_external(config_file(tmp_path, good, slow, timeout_s=1), tmp_path / "results")
    assert not ok
    row = next(row for row in read_json(root / "results.json") if row["variant"] == "candidate")
    assert row["status"] == "failed"
    assert row["wall_time_s"] < 15
    assert (root / row["trial"] / "error.txt").exists()


@pytest.mark.parametrize("kwargs", [
    {"order_seed": -1}, {"order_seed": True}, {"timeout_s": 0}, {"gpu_index": -1},
    {"sample_interval_s": 0.01}, {"cwd": "missing"},
    {"repeats": 0}, {"repeats": True},
])
def test_invalid_config_creates_no_result(tmp_path, kwargs):
    cmd = [sys.executable, "-c", "pass"]
    output = tmp_path / "results"
    with pytest.raises(ValueError):
        run_external(config_file(tmp_path, cmd, **kwargs), output)
    assert not output.exists()


def test_external_stops_after_cleanup_failure(tmp_path, monkeypatch):
    spec = tmp_path / "config.json"
    command = [sys.executable, "-c", "pass"]
    write_json(spec, {"commands": {"baseline": command, "candidate": command}, "repeats": 2})

    def trial(gpu, command, cwd, path, row, interval, timeout):
        row.update(status="failed", cleanup_error="cannot terminate worker")

    monkeypatch.setattr(external, "_trial", trial)
    root, ok = external.run_external(spec, tmp_path)
    assert not ok
    assert len(read_json(root / "results.json")) == 1
    assert "cannot terminate worker" in (root / "REPORT.md").read_text(encoding="utf-8")
