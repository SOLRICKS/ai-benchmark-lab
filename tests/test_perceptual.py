# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark_lab import perceptual


def test_lpips_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "lpips", None)
    with pytest.raises(RuntimeError, match="optional"):
        perceptual.lpips_score("a.png", "b.png")


@pytest.mark.parametrize("score", [0.125, float("nan")])
def test_lpips_finite_output(monkeypatch, score):
    class Tensor:
        def to(self, **kwargs):
            return self

        def permute(self, *args):
            return self

        def unsqueeze(self, *args):
            return self

        def __truediv__(self, value):
            return self

        def __sub__(self, value):
            return self

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, x, y):
            return SimpleNamespace(item=lambda: score)

    torch = SimpleNamespace(
        inference_mode=nullcontext, from_numpy=lambda image: Tensor(), float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "lpips", SimpleNamespace(LPIPS=lambda net: Model()))
    monkeypatch.setattr(perceptual, "frames", lambda path: iter([np.zeros((64, 64, 3), np.uint8)]))
    if np.isfinite(score):
        assert perceptual.lpips_score("a.png", "b.png")["mean_lpips"] == score
    else:
        with pytest.raises(RuntimeError, match="Non-finite"):
            perceptual.lpips_score("a.png", "b.png")
