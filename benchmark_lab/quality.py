# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# SDR image and temporal quality metrics.

import json
import math
import re
import shutil
import subprocess
from collections.abc import Iterator
from itertools import pairwise, zip_longest
from pathlib import Path

import cv2
import numpy as np

FARNEBACK = {
    "pyr_scale": 0.5, "levels": 3, "winsize": 15, "iterations": 3,
    "poly_n": 5, "poly_sigma": 1.2, "flags": 0,
}


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _frame_key(path: Path):
    key = tuple(int(part) if part.isascii() and part.isdigit() else part.casefold()
                for part in re.split(r"([0-9]+)", path.name))
    return key, path.name


def _image(path: Path):
    if not path.is_file():
        raise ValueError(f"Cannot decode {path}")
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"SDR metrics require 8-bit image data: {path}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _check_video_range(path: Path):
    probe = shutil.which("ffprobe")
    if probe is None:
        return
    try:
        result = subprocess.run(
            [probe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=color_transfer", "-of", "json", str(path.resolve())],
            capture_output=True, text=True, timeout=15, check=True,
        )
        streams = json.loads(result.stdout).get("streams", [])
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    if any(stream.get("color_transfer") in ("smpte2084", "arib-std-b67") for stream in streams):
        raise ValueError(f"SDR metrics do not support HDR video: {path}")


def frames(path: str | Path) -> Iterator[np.ndarray]:
    path = Path(path)
    if path.is_dir():
        files = sorted(
            (file for file in path.iterdir() if file.is_file() and file.suffix.lower() == ".png"),
            key=_frame_key,
        )
        if not files:
            raise ValueError(f"No PNG frames in {path}")
        for file in files:
            yield _image(file)
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        yield _image(path)
    else:
        if not path.is_file():
            raise ValueError(f"Cannot decode {path}")
        _check_video_range(path)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot decode {path}")
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def motion_pair(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    if a.shape != b.shape:
        raise ValueError("Frame dimensions changed")
    height, width = a.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)

    prev = (a * 255).astype(np.uint8)
    curr = (b * 255).astype(np.uint8)
    backward = cv2.calcOpticalFlowFarneback(curr, prev, None, **FARNEBACK)
    forward = cv2.calcOpticalFlowFarneback(prev, curr, None, **FARNEBACK)
    mx = xx + backward[..., 0]
    my = yy + backward[..., 1]

    def warp(image):
        return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    residual = np.abs(b - warp(a))
    cycle = np.linalg.norm(backward + warp(forward), axis=2)
    valid = (mx >= 0) & (mx < width - 1) & (my >= 0) & (my < height - 1) & (cycle <= 1.0)
    motion = np.linalg.norm(backward, axis=2)
    static = valid & (motion < 0.5)
    return {
        "motion_compensated_luma_mae": float(residual[valid].mean()) if valid.any() else None,
        "static_region_luma_mae": float(residual[static].mean()) if static.any() else None,
        "valid_fraction": float(valid.mean()),
        "static_fraction": float(static.mean()),
        "mean_luma_delta": float(abs(b.mean() - a.mean())),
        "mean_flow_px": float(motion.mean()),
    }


def temporal(path: str | Path):
    luma = (gray(image) for image in frames(path))
    pairs = [
        {"frame": index, **motion_pair(previous, current)}
        for index, (previous, current) in enumerate(pairwise(luma), start=1)
    ]
    if not pairs:
        raise ValueError("Temporal metric requires at least two frames")

    summary = {}
    for key in pairs[0]:
        if key == "frame":
            continue
        values = [pair[key] for pair in pairs if pair[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
    return {
        "frames": len(pairs) + 1,
        "summary": summary,
        "pairs": pairs,
        "method": ("Farneback bidirectional consistency; 8-bit SDR decoded luma; "
                   "motion residual is not a quality score"),
    }


def paired(reference: str | Path, candidate: str | Path):
    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    rows = []
    for index, (a, b) in enumerate(zip_longest(frames(reference), frames(candidate))):
        if a is None or b is None or a.shape != b.shape:
            raise ValueError("Reference/candidate frame count or dimensions differ")
        x = a.astype(np.float64) / 255.0
        y = b.astype(np.float64) / 255.0
        mse = float(np.mean((x - y) ** 2))
        if min(x.shape[:2]) < 11:
            raise ValueError("SSIM requires dimensions >= 11")

        ux, uy = blur(x), blur(y)
        vx = np.maximum(0, blur(x * x) - ux * ux)
        vy = np.maximum(0, blur(y * y) - uy * uy)
        covariance = blur(x * y) - ux * uy
        ssim = ((2 * ux * uy + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
                / ((ux * ux + uy * uy + 0.01 ** 2) * (vx + vy + 0.03 ** 2)))
        interior_ssim = ssim[5:-5, 5:-5]
        rows.append({
            "frame": index,
            "mse": mse,
            "psnr_db": -10 * math.log10(mse) if mse else None,
            "ssim": float(interior_ssim.mean()),
        })
    if not rows:
        raise ValueError("No paired frames")
    mse = float(np.mean([row["mse"] for row in rows]))
    return {
        "frames": len(rows),
        "mse": mse,
        "psnr_db": -10 * math.log10(mse) if mse else None,
        "identical": mse == 0,
        "ssim": float(np.mean([row["ssim"] for row in rows])),
        "per_frame": rows,
    }


def analyze(path: str | Path, reference: str | Path | None = None):
    result = {"temporal": temporal(path)}
    if reference:
        result["paired_reference"] = paired(reference, path)
    return result
