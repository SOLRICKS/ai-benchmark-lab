# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from benchmark_lab import quality
from benchmark_lab.quality import frames, paired, temporal


def test_frame_order_and_image(tmp_path):
    for i in (1, 10, 2):
        cv2.imwrite(str(tmp_path / f"frame_{i}.png"), np.full((16, 16, 3), i, np.uint8))
    assert [int(x[0, 0, 0]) for x in frames(tmp_path)] == [1, 2, 10]
    assert paired(tmp_path / "frame_1.png", tmp_path / "frame_1.png")["identical"]


def test_unicode_image_and_tie_breaking(tmp_path):
    for name, value in (("frame_2.png", 2), ("frame_02.png", 3), ("frame_10.PNG", 10)):
        path = tmp_path / name
        ok, encoded = cv2.imencode(".png", np.full((16, 16, 3), value, np.uint8))
        assert ok
        encoded.tofile(path)
    assert [int(image[0, 0, 0]) for image in quality.frames(tmp_path)] == [3, 2, 10]
    path = tmp_path / "görüntü.png"
    cv2.imencode(".png", np.zeros((16, 16, 3), np.uint8))[1].tofile(path)
    assert quality.paired(path, path)["identical"]


def test_high_bit_depth_image_rejected(tmp_path):
    path = tmp_path / "high.png"
    cv2.imwrite(str(path), np.full((16, 16, 3), 500, np.uint16))
    with pytest.raises(ValueError, match="8-bit"):
        list(frames(path))


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
def test_hdr_video_metadata(tmp_path, monkeypatch, transfer):
    source = tmp_path / "video.mp4"
    source.touch()
    monkeypatch.setattr(quality.shutil, "which", lambda name: "ffprobe")
    monkeypatch.setattr(quality.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout='{"streams": [{"color_transfer": "' + transfer + '"}]}',
    ))
    with pytest.raises(ValueError, match="HDR video"):
        list(quality.frames(source))


def test_quality(tmp_path):
    reference = tmp_path / "a"
    reference.mkdir()
    image = np.full((24, 24, 3), 80, np.uint8)
    for i in range(3):
        assert cv2.imwrite(str(reference / f'{i:03}.png'), image)
    diagnostics = temporal(reference)
    assert diagnostics["summary"]["motion_compensated_luma_mae"] == pytest.approx(0)
    assert diagnostics["frames"] == 3
    result = paired(reference, reference)
    assert result["identical"] and result["ssim"] == pytest.approx(1)
    assert result["psnr_db"] is None
    candidate = tmp_path / "b"
    candidate.mkdir()
    assert cv2.imwrite(str(candidate / "000.png"), image)
    with pytest.raises(ValueError):
        paired(reference, candidate)
