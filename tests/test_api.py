# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import pytest

from benchmark_lab import Benchmark


def test_custom_callable():
    calls = []
    sync = []
    bench = Benchmark("custom", warmup=2, iterations=3, repeats=2,
                      synchronize=lambda: sync.append(1))
    result = bench.run(lambda: calls.append(1))
    assert len(calls) == 11
    assert len(sync) == 10
    assert len(result["trials"]) == 2
    assert result["timing_protocol"] == "synchronized_wall_block"
    assert result["trials"][0]["first_call_ms"] >= 0
    assert result["trials"][1]["first_call_ms"] is None
    assert all(len(row["samples_ms"]) == 1 and row["sample_iterations"] == 3
               and row["median_operation_ms"] is None for row in result["trials"])


def test_comparison():
    bench = Benchmark("compare", warmup=0, iterations=3, repeats=2)
    result = bench.compare(lambda: 1, lambda: 2)
    assert len(result["trials"]) == 4
    assert {row["variant"] for row in result["trials"]} == {"baseline", "candidate"}
    assert sum(row["first_call_ms"] is not None for row in result["trials"]) == 2
    assert all(len(row["samples_ms"]) == 3 for row in result["trials"])
    with pytest.raises(ValueError):
        Benchmark("invalid", iterations=0)


@pytest.mark.parametrize("seed", [-1, 2**32, True, "2026"])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="order_seed"):
        Benchmark("compare").compare(lambda: 1, lambda: 2, seed)


@pytest.mark.parametrize("kwargs", [{"warmup": True}, {"repeats": 0}, {"synchronize": 1}])
def test_invalid_constructor(kwargs):
    with pytest.raises(ValueError):
        Benchmark("invalid", **kwargs)


def test_invalid_operations():
    bench = Benchmark("custom")
    with pytest.raises(ValueError, match="callable"):
        bench.run(None)
    with pytest.raises(ValueError, match="callable"):
        bench.compare(lambda: 1, None)
