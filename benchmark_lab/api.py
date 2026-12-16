# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import statistics
import time
from collections.abc import Callable

from .common import check_integer, plan


class Benchmark:
    def __init__(self, name: str, warmup: int = 3, iterations: int = 10, repeats: int = 3,
                 synchronize: Callable[[], None] | None = None) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Benchmark name must be a non-empty string")
        check_integer("warmup", warmup, 0)
        check_integer("iterations", iterations, 1)
        check_integer("repeats", repeats, 1)
        if synchronize is not None and not callable(synchronize):
            raise ValueError("synchronize must be callable")
        self.name = name
        self.warmup = warmup
        self.iterations = iterations
        self.repeats = repeats
        self.synchronize = synchronize

    def _measure(self, operation: Callable, count: int) -> float:
        if self.synchronize is not None:
            self.synchronize()
        start = time.perf_counter()
        for _ in range(count):
            operation()
        if self.synchronize is not None:
            self.synchronize()
        return (time.perf_counter() - start) * 1000 / count

    def _trial(self, operation: Callable, first: bool) -> dict:
        first_call = self._measure(operation, 1) if first else None
        if self.warmup:
            self._measure(operation, self.warmup)
        count = self.iterations if self.synchronize is not None else 1
        times = [self._measure(operation, count) for _ in range(self.iterations // count)]
        return {
            "first_call_ms": first_call,
            "mean_operation_ms": statistics.fmean(times),
            "median_operation_ms": statistics.median(times) if count == 1 else None,
            "sample_iterations": count,
            "samples_ms": times,
        }

    def _result(self) -> dict:
        return {
            "name": self.name,
            "timing_protocol": "synchronized_wall_block" if self.synchronize is not None else "call_wall_latency",
            "warmup": self.warmup,
            "iterations": self.iterations,
            "repeats": self.repeats,
        }

    def run(self, operation: Callable) -> dict:
        if not callable(operation):
            raise ValueError("operation must be callable")
        return {
            **self._result(),
            "trials": [self._trial(operation, index == 0) for index in range(self.repeats)],
        }

    def compare(self, baseline: Callable, candidate: Callable, order_seed: int = 2026) -> dict:
        if not callable(baseline) or not callable(candidate):
            raise ValueError("baseline and candidate must be callable")
        operations = {"baseline": baseline, "candidate": candidate}
        rows = [
            {"pair": pair, "variant": variant, **self._trial(operations[variant], pair == 1)}
            for pair, variant in plan(self.repeats, order_seed)
        ]
        return {**self._result(), "order_seed": order_seed, "trials": rows}
