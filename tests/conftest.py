# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import pytest


@pytest.fixture
def native_spec():
    return {
        "workload": "attention",
        "dtype": "float32",
        "mode": "warm",
        "repeats": 3,
        "iterations": 2,
        "warmups": 1,
        "size": 64,
        "heads": 2,
        "head_dim": 16,
        "seed": 1000,
        "interval": 0.1,
        "cooldown": 0.0,
        "timeout": 60.0,
        "gpu_index": None
    }
