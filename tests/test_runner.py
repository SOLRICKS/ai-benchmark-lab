# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from benchmark_lab import runner
from benchmark_lab.common import read_json, sha256, write_json
from benchmark_lab.runner import _quality_metrics, load_config, validate_workflow


@pytest.fixture
def config(tmp_path):
    for variant in ("baseline", "candidate"):
        write_json(
            tmp_path / f'{variant}.json',
            {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": variant}}}
        )
    path = tmp_path / "config.json"
    write_json(
        path,
        {
            "technology": "workflow_comparison",
            "workflows": {"baseline": "baseline.json", "candidate": "candidate.json"},
            "controlled_variables": {"seed": 42},
            "change_description": "test only"
        }
    )
    return path


def test_workflow():
    assert validate_workflow({"1": {"class_type": "SaveImage", "inputs": {}}})
    with pytest.raises(ValueError):
        validate_workflow({"nodes": []})


def test_config(config):
    settings, workflows, assets = load_config(config)
    assert settings["technology"] == "workflow_comparison"
    assert workflows["baseline"].exists()
    assert not assets


def test_identical(config):
    folder = config.parent
    (folder / "candidate.json").write_bytes((folder / "baseline.json").read_bytes())
    with pytest.raises(ValueError, match="identical"):
        load_config(config)


def test_reformatted_workflow_is_still_identical(config):
    baseline = read_json(config.parent / "baseline.json")
    (config.parent / "candidate.json").write_text(json.dumps(baseline, sort_keys=True))
    with pytest.raises(ValueError, match="identical"):
        load_config(config)


@pytest.mark.parametrize("value", [-1, 0, float("inf")])
def test_bad_timeout(config, value):
    settings = read_json(config)
    settings["timeout_s"] = value
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        load_config(config)


@pytest.mark.parametrize("field", ["sample_interval_s", "timeout_s", "cooldown_s", "startup_timeout_s"])
def test_comfy_rejects_boolean_durations(config, field):
    settings = read_json(config)
    settings[field] = True
    write_json(config, settings)
    with pytest.raises(ValueError, match=field):
        load_config(config)


@pytest.mark.parametrize("seed", [-1, 2**32, True, "2026"])
def test_order_seed_validation(config, seed):
    settings = read_json(config)
    settings["order_seed"] = seed
    write_json(config, settings)
    with pytest.raises(ValueError, match="order_seed"):
        load_config(config)


def test_hdr_rejects_sdr(config):
    settings = read_json(config)
    settings.update(technology="arbitrary_hdr", media_range="hdr", quality={"confirm_sdr": True, "media_glob": "*.mp4"})
    write_json(config, settings)
    with pytest.raises(ValueError):
        load_config(config)


def test_media_snapshot_detects_changed_content_with_identical_metadata(tmp_path, monkeypatch):
    path = tmp_path / "output.png"
    path.write_bytes(b"old")
    info = path.stat()
    original_stat = Path.stat

    def fixed_stat(self, *args, **kwargs):
        if self == path:
            return info
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fixed_stat)
    before = runner._media_snapshot(tmp_path)
    assert runner._media_snapshot(tmp_path) == before
    path.write_bytes(b"new")
    after = runner._media_snapshot(tmp_path)
    assert before["output.png"]["bytes"] == after["output.png"]["bytes"] == 3
    assert before["output.png"]["mtime_ns"] == after["output.png"]["mtime_ns"]
    assert before["output.png"]["sha256"] != after["output.png"]["sha256"]
    assert before != after


def test_image_quality_in_comfy(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    path = media / "image.png"
    cv2.imwrite(str(path), np.zeros((16, 16, 3), np.uint8))
    metrics = _quality_metrics(
        tmp_path, [{"path": "image.png"}],
        {"media_glob": "*.png", "reference_asset": "clean"}, {"clean": path},
    )
    assert metrics["reference_identical"]
    assert "temporal" not in read_json(tmp_path / "quality.json")


def test_warmup_files_and_overwritten_output(config, monkeypatch):
    root = config.parent
    (root / "main.py").touch()
    settings = read_json(config)
    settings.update(repeats=1, warmups=1, cooldown_s=3)
    write_json(config, settings)
    gpu = SimpleNamespace(info={}, sample=dict, close=lambda: None)
    runtime = {"cuda_available": True, "compute_capability": [8, 6]}
    monkeypatch.setattr(runner, "GPU", lambda index: gpu)
    source = root / "candidate.json"
    original_hash = sha256(source)

    def initialize(*args):
        source.write_text("{}")
        return {"comfy_runtime": runtime}

    monkeypatch.setattr(runner, "environment", initialize)
    sequence = []
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=lambda seconds: sequence.append(seconds)))

    @contextmanager
    def server(comfy, python, info, trial, extra_args, startup):
        sequence.append(trial.name)
        media = trial / "media"
        media.mkdir()
        output = media / "result.mp4"

        def execute(workflow, timeout):
            assert workflow["1"]["class_type"] == "SaveImage"
            if output.exists():
                original = output.stat()
                output.write_bytes(b"measured")
                os.utime(output, ns=(original.st_atime_ns, original.st_mtime_ns))
                return {"wall_time_s": 2.5}
            (media / "unused.mp4").write_bytes(b"warmup")
            output.write_bytes(b"warmup00")
            return {"wall_time_s": 100}

        yield SimpleNamespace(
            command=[], stats=dict, execute=execute, proc=SimpleNamespace(pid=os.getpid()),
        )

    monkeypatch.setattr(runner, "Server", server)
    run_dir, ok = runner.run(config, root, sys.executable, root)
    assert ok
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["workflows"]["candidate"]["source_sha256"] == original_hash
    assert sha256(run_dir / "candidate.api.json") == original_hash
    rows = read_json(run_dir / "results.json")
    assert len(rows) == 2
    assert sequence == [rows[0]["trial"], 3, rows[1]["trial"]]
    for row in rows:
        assert row["wall_time_s"] == 2.5
        trial = run_dir / row["trial"]
        assert read_json(trial / "media_manifest.json") == [{
            "path": "result.mp4", "bytes": 8, "sha256": sha256(trial / "media" / "result.mp4"),
        }]


@pytest.mark.parametrize("failure", ["cleanup", "quality_interrupt"])
def test_runner_persists_trial_before_stopping(config, monkeypatch, failure):
    root = config.parent
    (root / "main.py").touch()
    settings = read_json(config)
    settings.update(repeats=2, cooldown_s=0, quality={
        "confirm_sdr": True, "media_glob": "*.png",
    })
    write_json(config, settings)
    gpu = SimpleNamespace(info={}, close=lambda: None)
    monkeypatch.setattr(runner, "GPU", lambda index: gpu)
    monkeypatch.setattr(runner, "environment", lambda *args: {
        "comfy_runtime": {"cuda_available": True, "compute_capability": [8, 6]},
    })

    class Server:
        cleanup_error = None

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            if failure == "cleanup":
                self.cleanup_error = "cannot terminate server"
                raise RuntimeError(self.cleanup_error)

    def quality(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "Server", Server)
    monkeypatch.setattr(runner, "_measure_workflow", lambda *args: ({"wall_time_s": 1.0}, []))
    monkeypatch.setattr(runner, "_quality_metrics", quality)
    if failure == "cleanup":
        run_dir, ok = runner.run(config, root, sys.executable, root)
        assert not ok
    else:
        with pytest.raises(KeyboardInterrupt):
            runner.run(config, root, sys.executable, root)
        run_dir = next(root.glob("workflow_comparison-*"))
    rows = read_json(run_dir / "results.json")
    assert len(rows) == 1
    if failure == "cleanup":
        assert rows[0]["status"] == "failed"
        assert "cannot terminate server" in rows[0]["cleanup_error"]
    else:
        assert rows[0]["status"] == "ok"
        assert rows[0]["quality_status"] == "failed"
        assert rows[0]["quality_error"] == "Interrupted"
    assert (run_dir / "REPORT.md").is_file()
