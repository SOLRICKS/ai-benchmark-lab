# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import json

import pytest

from benchmark_lab import hardware, native
from benchmark_lab.cli import main


def test_native_rejects_comfy_options(capsys):
    assert main(["run", "--config", "whatever.json"]) == 1
    assert "explicit --backend comfy-api" in capsys.readouterr().err


@pytest.mark.parametrize("args, dtype, warmups", [
    ([], "float16", 3),
    (["--workload", "matmul", "--mode", "cold"], "float32", 0),
    (["--dtype", "bfloat16", "--warmups", "7"], "bfloat16", 7),
])
def test_run_defaults(args, dtype, warmups, tmp_path, monkeypatch):
    seen = {}

    def capture(spec, out):
        seen.update(native.validate_spec(spec))
        return tmp_path, True

    monkeypatch.setattr(native, "run_native", capture)
    assert main(["run", *args]) == 0
    assert seen["dtype"] == dtype
    assert seen["warmups"] == warmups
    assert "config" not in seen and "backend" not in seen


def test_hardware_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "run_hardware", lambda *args: {"device": "test"})
    output = tmp_path / "result.json"
    assert main(["hardware", "--workload", "bandwidth", "--output", str(output)]) == 0
    assert "test" in output.read_text()


def test_hardware_skip_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hardware, "run_hardware", lambda *args: {
        "status": "skipped", "reason": "unsupported", "device": "test",
    })
    output = tmp_path / "skip.json"
    assert main(["hardware", "--workload", "matmul", "--dtype", "fp8", "--output", str(output)]) == 0
    assert "[SKIPPED]" in capsys.readouterr().out
    assert "unsupported" in output.read_text()


def test_hardware_failure_report(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "run_hardware", lambda *args: {
        "status": "failed", "reason": "worker failed", "device": "test",
    })
    output = tmp_path / "failure.json"
    assert main(["hardware", "--workload", "matmul", "--output", str(output)]) == 1
    assert json.loads(output.read_text())["status"] == "failed"
