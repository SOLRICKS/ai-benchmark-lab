# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import hashlib
import json
import platform
import subprocess
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path

import psutil

from .common import (
    check_gpu_index,
    check_seconds,
    cleanup_process,
    git_state,
    plan,
    record_failure,
    save_csv,
    utc,
    write_json,
)
from .report import report
from .telemetry import GPU, TrialTelemetry


class NoGPU:
    def sample(self):
        return {}

    def close(self) -> None:
        pass


def _read_spec(config: Path):
    raw = config.read_bytes()
    spec = json.loads(raw)
    if not isinstance(spec, dict):
        raise ValueError("Expected an experiment object")
    commands = spec.get("commands")
    if not isinstance(commands, dict) or set(commands) != {"baseline", "candidate"} or any(
        not isinstance(cmd, list) or not cmd
        or any(not isinstance(arg, str) or "\0" in arg for arg in cmd)
        or not cmd[0]
        for cmd in commands.values()
    ):
        raise ValueError("Expected baseline and candidate argv arrays")
    check_seconds("timeout_s", spec.get("timeout_s", 900), 1)
    check_seconds("sample_interval_s", spec.get("sample_interval_s", 0.1), 0.05)
    if not isinstance(spec.get("cwd", "."), str):
        raise ValueError("cwd must be a directory path")
    cwd = (config.parent / spec.get("cwd", ".")).resolve()
    if not cwd.is_dir():
        raise ValueError("Working directory does not exist")
    check_gpu_index(spec.get("gpu_index"))
    return spec, cwd, hashlib.sha256(raw).hexdigest()


def _trial(gpu, cmd, cwd, trial, row, interval, timeout):
    telemetry = TrialTelemetry(row, trial, save_csv)
    process = None
    start = None
    try:
        with (trial / "stdout.log").open("wb") as stdout, (trial / "stderr.log").open("wb") as stderr:
            start = time.perf_counter()
            process = subprocess.Popen(cmd, cwd=cwd, stdout=stdout, stderr=stderr)
            with telemetry.sample(gpu, process.pid, interval):
                remaining = max(0, timeout - (time.perf_counter() - start))
                code = process.wait(timeout=remaining)
                row["wall_time_s"] = time.perf_counter() - start
            row["exit_code"] = code
            if code:
                raise RuntimeError(f"Exit code {code}")
            row["status"] = "ok"
    except KeyboardInterrupt:
        record_failure(trial, row, RuntimeError("Interrupted"))
        raise
    except Exception as exc:
        record_failure(trial, row, exc)
    finally:
        if start is not None:
            row.setdefault("wall_time_s", time.perf_counter() - start)
        cleanup_process(process, trial, row, descendants=True)
        telemetry.finish()


def run_external(config: str | Path, output: str | Path) -> tuple[Path, bool]:
    config = Path(config).resolve()
    spec, cwd, config_hash = _read_spec(config)
    order = plan(spec.get("repeats", 3), spec.get("order_seed", 2026))
    interval = spec.get("sample_interval_s", 0.1)
    timeout = spec.get("timeout_s", 900)
    gpu_index = spec.get("gpu_index")
    with closing(GPU(gpu_index) if gpu_index is not None else NoGPU()) as gpu:
        root = Path(output).resolve() / ("external-" + uuid.uuid4().hex[:12])
        root.mkdir(parents=True)
        write_json(root / "environment.json", {
            "timestamp_utc": utc(),
            "platform": platform.platform(),
            "python": sys.version,
            "logical_cpus": psutil.cpu_count(),
            "ram_total_bytes": psutil.virtual_memory().total,
            "gpu": getattr(gpu, "info", None),
            "lab_git": git_state(Path(__file__).resolve().parents[1]),
            "workload_git": git_state(cwd),
        })
        write_json(root / "manifest.json", {
            "backend": "external",
            "config": {**spec, "technology": "external"},
            "config_sha256": config_hash,
            "cwd": str(cwd),
            "measurement_scope": (
                "Process launch to observed root exit. Process-tree RSS and optional board "
                "telemetry sampled after launch; output correctness not validated."
            ),
        })
        rows = []
        try:
            for pair, variant in order:
                trial = root / f"{pair:03d}-{variant}"
                trial.mkdir()
                row = {"pair": pair, "variant": variant, "status": "failed", "trial": trial.name}
                try:
                    _trial(gpu, spec["commands"][variant], cwd, trial, row, interval, timeout)
                finally:
                    rows.append(row)
                    write_json(root / "results.json", rows)
                    save_csv(root / "results.csv", rows)
                if row.get("cleanup_error"):
                    break
        finally:
            if rows:
                report(root)
        return root, len(rows) == len(order) and all(row["status"] == "ok" for row in rows)
