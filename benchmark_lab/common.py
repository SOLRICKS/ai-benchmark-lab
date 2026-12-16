# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Shared I/O and experiment utilities.

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path

import psutil


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _atomic_output(path: str | Path, *, newline=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline=newline, dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temp = Path(file.name)
            yield file
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_text(path: str | Path, text: str) -> None:
    with _atomic_output(path) as file:
        file.write(text)


def write_json(path: str | Path, value) -> None:
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_csv(path: str | Path, rows) -> None:
    if not rows:
        return
    keys = dict.fromkeys(key for row in rows for key in row)
    with _atomic_output(path, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def record_failure(trial: Path, row, error: Exception):
    row.update(status="failed", error=str(error))
    try:
        (trial / "error.txt").write_text("".join(traceback.format_exception(error)), encoding="utf-8")
    except OSError as log_error:
        row["error_log_error"] = str(log_error)


def cleanup_process(process, trial: Path, row, *, descendants=False, graceful=False):
    if process is None:
        return
    children = []
    errors = []
    try:
        if process.poll() is not None:
            return
    except OSError as exc:
        errors.append(str(exc))
    if descendants:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            errors.append(str(exc))
    for child in children:
        try:
            if graceful:
                child.terminate()
            else:
                child.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            errors.append(str(exc))
    try:
        if process.poll() is None:
            if graceful:
                process.terminate()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=10)
            if process.poll() is None:
                process.kill()
        process.wait(timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(str(exc))
    if children:
        try:
            _, alive = psutil.wait_procs(children, timeout=5)
            if graceful:
                for child in alive:
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
                _, alive = psutil.wait_procs(alive, timeout=5)
            if alive:
                errors.append("Child processes still running: " + ", ".join(str(p.pid) for p in alive))
        except psutil.Error as exc:
            errors.append(str(exc))
    if errors:
        row["cleanup_error"] = "; ".join(errors)
        row["status"] = "failed"
        if "error" not in row:
            record_failure(trial, row, RuntimeError(row["cleanup_error"]))


def check_integer(name: str, value, minimum: int, maximum: int | None = None) -> None:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ValueError(f"{name} must be an integer {bounds}")


def check_gpu_index(index: int | None, name: str = "gpu_index") -> None:
    if index is not None and (type(index) is not int or index < 0):
        raise ValueError(f"{name} must be None or a non-negative integer")


def validate_order_seed(seed: int) -> None:
    check_integer("order_seed", seed, 0, 2**32 - 1)


def plan(repeats: int, seed: int) -> list[tuple[int, str]]:
    validate_order_seed(seed)
    check_integer("repeats", repeats, 1)
    rng = random.Random(seed)
    order = []
    for pair in range(1, repeats + 1):
        variants = ["baseline", "candidate"]
        rng.shuffle(variants)
        order.extend((pair, variant) for variant in variants)
    return order


def check_seconds(name: str, value, minimum: float):
    if type(value) not in (int, float) or not minimum <= value <= sys.float_info.max:
        raise ValueError(f"Invalid {name}: expected a finite number >= {minimum}")


def git_state(path: str | Path):
    def run(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(path), *args], stderr=subprocess.DEVNULL,
                text=True, timeout=15,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    revision = run("rev-parse", "HEAD")
    status = run("status", "--porcelain") if revision else None
    return {
        "commit": revision,
        "dirty": bool(status) if status is not None else None,
        "status": status,
    }


def cuda_env(gpu) -> dict[str, str]:
    return dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], PYTHONUNBUFFERED="1")


_COMFY_PROBE = """
import json
import sys
import torch

cuda = torch.cuda.is_available()
print(json.dumps({
    "python": sys.version,
    "torch": torch.__version__,
    "cuda_build": torch.version.cuda,
    "cuda_available": cuda,
    "gpu": torch.cuda.get_device_name(0) if cuda else None,
    "compute_capability": torch.cuda.get_device_capability(0) if cuda else None,
}))
"""


def environment(comfy: str | Path, python: str | Path, gpu):
    packages = {}
    for name in ("numpy", "opencv-python-headless", "psutil", "nvidia-ml-py",
                 "matplotlib", "requests"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    try:
        output = subprocess.check_output(
            [str(python), "-c", _COMFY_PROBE], env=cuda_env(gpu), cwd=comfy, text=True,
            stderr=subprocess.STDOUT, timeout=90,
        )
        runtime = json.loads(output.rstrip().rpartition("\n")[2])
    except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
        runtime = {"error": str(exc)}

    nodes = Path(comfy) / "custom_nodes"
    return {
        "timestamp_utc": utc(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": psutil.cpu_count(),
        "ram_total_bytes": psutil.virtual_memory().total,
        "runner_python": sys.version,
        "packages": packages,
        "gpu": gpu,
        "comfy_runtime": runtime,
        "comfy_git": git_state(comfy),
        "custom_nodes_git": {p.name: git_state(p) for p in sorted(nodes.iterdir())
                             if p.is_dir() and (p / ".git").exists()} if nodes.is_dir() else {},
        "lab_git": git_state(Path(__file__).resolve().parents[1]),
    }
