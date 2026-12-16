# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU and process telemetry.

import csv
import math
import statistics
import threading
import time
from itertools import pairwise
from pathlib import Path

import psutil

from .common import check_gpu_index, check_seconds


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class GPU:
    def __init__(self, index: int | None = None) -> None:
        check_gpu_index(index, "GPU index")
        try:
            import pynvml as nvml
        except ImportError as exc:
            raise RuntimeError("NVIDIA NVML Python bindings missing. Install nvidia-ml-py.") from exc
        try:
            nvml.nvmlInit()
        except (nvml.NVMLError, OSError) as exc:
            raise RuntimeError(f"NVIDIA NVML unavailable: {exc}") from exc
        self.nvml = nvml
        self._closed = False
        try:
            count = nvml.nvmlDeviceGetCount()
            if index is None:
                if count != 1:
                    raise ValueError(f"{count} GPUs found; select --gpu-index explicitly")
                index = 0
            if not 0 <= index < count:
                raise ValueError("GPU index out of range")
            self.handle = nvml.nvmlDeviceGetHandleByIndex(index)
            self.info = {
                "index": index,
                "name": _text(nvml.nvmlDeviceGetName(self.handle)),
                "uuid": _text(nvml.nvmlDeviceGetUUID(self.handle)),
                "vram_total_bytes": nvml.nvmlDeviceGetMemoryInfo(self.handle).total,
                "driver": _text(nvml.nvmlSystemGetDriverVersion()),
            }
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if not self._closed:
            self.nvml.nvmlShutdown()
            self._closed = True

    def _read(self, sensor, *args):
        try:
            return sensor(self.handle, *args)
        except self.nvml.NVMLError:
            return None

    def sample(self):
        nvml = self.nvml
        memory = self._read(nvml.nvmlDeviceGetMemoryInfo)
        power = self._read(nvml.nvmlDeviceGetPowerUsage)
        utilization = self._read(nvml.nvmlDeviceGetUtilizationRates)
        return {
            "device_vram_used_bytes": memory.used if memory else None,
            "gpu_power_w": power / 1000 if power is not None else None,
            "gpu_temp_c": self._read(nvml.nvmlDeviceGetTemperature, nvml.NVML_TEMPERATURE_GPU),
            "gpu_util_pct": utilization.gpu if utilization else None,
        }


def process_rss(pid: int) -> int | None:
    # Shared pages may be counted twice.
    try:
        process = psutil.Process(pid)
        processes = [process, *process.children(recursive=True)]
        return sum(item.memory_info().rss for item in processes)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


class Sampler:
    def __init__(self, gpu: GPU, pid: int, interval: float) -> None:
        check_seconds("sampling interval", interval, 0.05)
        self.gpu = gpu
        self.pid = pid
        self.interval = interval
        self.rows = []
        self.stop_event = threading.Event()
        self.error: str | None = None

    def _record_error(self, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"
        self.error = f"{self.error}; {message}" if self.error else message

    def _sample(self):
        try:
            ram = psutil.virtual_memory()
            self.rows.append({
                "t_s": time.perf_counter() - self.start,
                **self.gpu.sample(),
                "system_ram_used_bytes": ram.total - ram.available,
                "process_tree_rss_bytes": process_rss(self.pid),
            })
        except Exception as exc:
            self._record_error(exc)
            self.stop_event.set()
            if not self.rows:
                raise

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.start = time.perf_counter()
        self._sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        try:
            self.thread.start()
        except RuntimeError as exc:
            self._record_error(exc)
            self.stop_event.set()
            raise
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join()
        self._sample()


def summarize(rows, interval: float):
    previous = 0.0
    for row in rows:
        timestamp = row["t_s"]
        if not math.isfinite(timestamp) or timestamp < previous:
            raise ValueError("Invalid telemetry timestamp")
        previous = timestamp
        for key, value in row.items():
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Non-finite telemetry value: {key}")

    def peak(key):
        return max((row[key] for row in rows if row.get(key) is not None), default=None)

    watts = [row["gpu_power_w"] for row in rows if row.get("gpu_power_w") is not None]
    # Energy is undefined across missing samples or long gaps.
    energy = covered = 0.0
    for first, second in pairwise(rows):
        delta = second["t_s"] - first["t_s"]
        power_a, power_b = first.get("gpu_power_w"), second.get("gpu_power_w")
        if power_a is not None and power_b is not None and 0 < delta <= 3 * interval:
            energy += (power_a + power_b) * delta / 2
            covered += delta
    duration = rows[-1]["t_s"] - rows[0]["t_s"] if len(rows) > 1 else 0
    coverage = min(1.0, covered / duration) if duration > 0 else 0.0
    return {
        "samples": len(rows),
        "sample_interval_s": interval,
        "peak_device_vram_bytes": peak("device_vram_used_bytes"),
        "peak_system_ram_bytes": peak("system_ram_used_bytes"),
        "peak_process_tree_rss_bytes": peak("process_tree_rss_bytes"),
        "peak_gpu_temp_c": peak("gpu_temp_c"),
        "peak_gpu_power_w": peak("gpu_power_w"),
        "sample_mean_gpu_power_w": statistics.fmean(watts) if watts else None,
        "gpu_energy_estimate_j": energy if coverage >= 0.95 else None,
        "power_time_coverage": coverage,
        "sampling_window_s": duration,
        "initial_device_vram_bytes": rows[0].get("device_vram_used_bytes") if rows else None,
        "initial_gpu_temp_c": rows[0].get("gpu_temp_c") if rows else None,
    }


def finalize_telemetry(
    row, sampler: Sampler, csv_path: Path, save_csv, *, minimum_energy_window: float = 0.0,
) -> None:
    errors = []
    if sampler.error:
        errors.append(sampler.error)
    try:
        save_csv(csv_path, sampler.rows)
    except (csv.Error, OSError, TypeError, ValueError) as exc:
        errors.append(f"CSV persistence failed: {exc}")
    try:
        summary = summarize(sampler.rows, sampler.interval)
        if any(value is not None and not math.isfinite(value) for value in summary.values()):
            raise ValueError("Non-finite telemetry summary")
        row.update(summary)
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        errors.append(f"Telemetry summary failed: {exc}")
    if len(sampler.rows) < 2:
        errors.append("Fewer than two telemetry samples")
    if errors or row.get("sampling_window_s", 0) < minimum_energy_window:
        row["gpu_energy_estimate_j"] = None
    row["telemetry_error"] = "; ".join(errors) if errors else None
    if errors:
        row["status"] = "failed"
        row.setdefault("error", "Incomplete telemetry")
        error_path = csv_path.with_name("error.txt")
        if not error_path.exists():
            try:
                error_path.write_text(row["telemetry_error"] + "\n", encoding="utf-8")
            except OSError as exc:
                row["error_log_error"] = str(exc)


class TrialTelemetry:
    def __init__(self, row, trial: Path, save_csv) -> None:
        self.row = row
        self.path = trial / "telemetry.csv"
        self.save_csv = save_csv
        self.sampler: Sampler | None = None

    def sample(self, gpu, pid: int, interval: float) -> Sampler:
        self.sampler = Sampler(gpu, pid, interval)
        return self.sampler

    def finish(self) -> None:
        if self.sampler is not None:
            finalize_telemetry(
                self.row, self.sampler, self.path, self.save_csv,
                minimum_energy_window=max(0.5, 3 * self.sampler.interval),
            )
