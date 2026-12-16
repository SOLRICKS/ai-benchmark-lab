# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import math
from importlib.metadata import PackageNotFoundError, version
from itertools import zip_longest
from pathlib import Path
from statistics import fmean

from .quality import frames


def lpips_score(reference: str | Path, candidate: str | Path, device: str = "cpu") -> dict:
    try:
        import lpips
        import torch
    except ImportError as exc:
        raise RuntimeError("LPIPS requires the optional lpips and PyTorch packages") from exc

    if not isinstance(device, str) or not device:
        raise ValueError("Invalid LPIPS device")
    model = lpips.LPIPS(net="alex").to(device).eval()
    scores = []
    with torch.inference_mode():
        for a, b in zip_longest(frames(reference), frames(candidate)):
            if a is None or b is None or a.shape != b.shape:
                raise ValueError("Reference/candidate frame count or dimensions differ")
            if min(a.shape[:2]) < 64:
                raise ValueError("LPIPS requires dimensions >= 64")
            x, y = [
                torch.from_numpy(im.copy()).to(device=device, dtype=torch.float32)
                .permute(2, 0, 1).unsqueeze(0) / 127.5 - 1
                for im in (a, b)
            ]
            score = float(model(x, y).item())
            if not math.isfinite(score):
                raise RuntimeError("Non-finite LPIPS score")
            scores.append(score)
    if not scores:
        raise ValueError("No paired frames")
    try:
        lpips_version = version("lpips")
    except PackageNotFoundError:
        lpips_version = None
    return {
        "network": "alex",
        "lpips_package_version": lpips_version,
        "torch": getattr(torch, "__version__", None),
        "device": str(device),
        "frames": len(scores),
        "mean_lpips": fmean(scores),
        "per_frame": scores,
    }
