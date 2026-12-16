# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# ComfyUI benchmark orchestration.

import hashlib
import json
import re
import time
import uuid
from collections.abc import Sequence
from contextlib import closing
from fnmatch import fnmatchcase
from pathlib import Path

from .comfy import Server
from .common import (
    check_integer,
    check_seconds,
    environment,
    plan,
    read_json,
    record_failure,
    save_csv,
    sha256,
    utc,
    validate_order_seed,
    write_json,
)
from .telemetry import GPU, TrialTelemetry


def validate_workflow(workflow):
    if not isinstance(workflow, dict) or not workflow or any(
        not isinstance(node, dict)
        or not isinstance(node.get("class_type"), str)
        or not isinstance(node.get("inputs"), dict)
        for node in workflow.values()
    ):
        raise ValueError("Use ComfyUI API format (not UI workflow JSON)")
    return workflow


def resolve(base: Path, path: str | Path) -> Path:
    if not isinstance(path, (str, Path)) or not path:
        raise ValueError("A workflow or asset path is missing")
    return (base / path).resolve()


def _read_experiment(path):
    path = Path(path).resolve()
    settings = read_json(path)
    base = path.parent
    if not isinstance(settings, dict):
        raise ValueError("Expected a JSON object for the experiment configuration")
    if (not isinstance(settings.get("technology"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", settings["technology"])):
        raise ValueError("Unknown technology")
    sources = settings.get("workflows")
    if not isinstance(sources, dict) or set(sources) != {"baseline", "candidate"}:
        raise ValueError("Exactly baseline and candidate workflows required")
    # The hash and parsed workflow must refer to the same bytes.
    workflows = {}
    for variant, filename in sources.items():
        source = resolve(base, filename)
        raw = source.read_bytes()
        workflows[variant] = {
            "path": source,
            "nodes": validate_workflow(json.loads(raw)),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
        }
    if workflows["baseline"]["source_sha256"] == workflows["candidate"]["source_sha256"]:
        raise ValueError("Workflows are byte-identical")
    if workflows["baseline"]["nodes"] == workflows["candidate"]["nodes"]:
        raise ValueError("Workflows are semantically identical")

    for key, default, minimum in (("repeats", 3, 1), ("warmups", 0, 0)):
        check_integer(key, settings.get(key, default), minimum)
    for key, default, minimum in (
        ("sample_interval_s", 0.1, 0.05),
        ("cooldown_s", 10, 0),
        ("startup_timeout_s", 180, 1),
        ("timeout_s", 3600, 1),
    ):
        check_seconds(key, settings.get(key, default), minimum)

    validate_order_seed(settings.get("order_seed", 2026))
    asset_paths = settings.get("assets", {})
    if not isinstance(asset_paths, dict):
        raise ValueError("Expected asset names and file paths")
    assets = {}
    for name, filename in asset_paths.items():
        asset = resolve(base, filename)
        if not asset.is_file():
            raise ValueError(f"Missing asset: {asset}")
        assets[name] = asset
    if not settings.get("controlled_variables") or not settings.get("change_description"):
        raise ValueError("Missing controlled variables or change description")
    if settings.get("media_range") not in (None, "sdr", "hdr"):
        raise ValueError("media_range must be sdr or hdr")
    quality = settings.get("quality")
    if quality is not None:
        if (settings.get("media_range") == "hdr" or not isinstance(quality, dict)
                or quality.get("confirm_sdr") is not True
                or not isinstance(quality.get("media_glob"), str)
                or not quality["media_glob"]):
            raise ValueError("Quality requires SDR confirmation and media_glob; HDR excluded")
        reference = quality.get("reference_asset")
        if reference is not None and (not isinstance(reference, str) or reference not in assets):
            raise ValueError("Unknown quality reference asset")
    return settings, workflows, assets


def load_config(path: str | Path):
    settings, workflows, assets = _read_experiment(path)
    paths = {name: workflow["path"] for name, workflow in workflows.items()}
    return settings, paths, assets


def _media_snapshot(directory: Path):
    files = {}
    for path in directory.rglob("*"):
        if path.is_file():
            info = path.stat()
            files[path.relative_to(directory).as_posix()] = {
                "bytes": info.st_size,
                "mtime_ns": info.st_mtime_ns,
                "ctime_ns": info.st_ctime_ns,
                "identity": (info.st_dev, info.st_ino),
                "sha256": sha256(path),
            }
    return files


def _quality_metrics(trial, files, quality, assets):
    from .quality import IMAGE_SUFFIXES, analyze, paired

    pattern = quality["media_glob"]
    patterns = (pattern, pattern[3:]) if pattern.startswith("**/") else (pattern,)
    matches = [
        file["path"] for file in files
        if any(fnmatchcase(file["path"], glob) for glob in patterns)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one new media match, got {len(matches)}")

    reference = assets.get(quality.get("reference_asset"))
    media = trial / "media" / matches[0]
    if media.suffix.lower() in IMAGE_SUFFIXES:
        if reference is None:
            raise ValueError("Image quality requires an aligned reference asset")
        result = {"paired_reference": paired(reference, media)}
    else:
        result = analyze(media, reference)
    write_json(trial / "quality.json", result)
    metrics = {
        f"quality_{key}": value
        for key, value in result.get("temporal", {}).get("summary", {}).items()
    }
    if "paired_reference" in result:
        for key in ("mse", "ssim", "psnr_db", "identical"):
            metrics[f"reference_{key}"] = result["paired_reference"][key]
    return metrics


def _measure_workflow(server, gpu, trial, workflow, settings, telemetry):
    write_json(trial / "server_stats.json", server.stats())
    write_json(trial / "command.json", server.command)
    timeout = settings.get("timeout_s", 3600)
    for _ in range(settings.get("warmups", 0)):
        server.execute(workflow, timeout)

    media = trial / "media"
    before = _media_snapshot(media)
    with telemetry.sample(gpu, server.proc.pid, settings.get("sample_interval_s", 0.1)):
        result = server.execute(workflow, timeout)
    write_json(trial / "history.json", result)

    files = [
        {"path": name, "bytes": stats["bytes"], "sha256": stats["sha256"]}
        for name, stats in sorted(_media_snapshot(media).items())
        if before.get(name) != stats
    ]
    write_json(trial / "media_manifest.json", files)
    if not files:
        raise RuntimeError("No new output files; check the Save node")
    return result, files


def _write_manifest(root, settings, workflows, assets, extra_args):
    manifest = {
        "config": settings,
        "created_utc": utc(),
        "workflows": {},
        "assets": {
            name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
            for name, path in assets.items()
        },
        "extra_comfy_args": list(extra_args),
        "measurement_scope": (
            "HTTP submit to completed history, including output encoding. Fresh ComfyUI "
            "process per trial; startup and warmups excluded."
        ),
        "asset_manifest_complete": False
    }
    for variant, workflow in workflows.items():
        target = root / f"{variant}.api.json"
        write_json(target, workflow["nodes"])
        manifest["workflows"][variant] = {
            "source_sha256": workflow["source_sha256"],
            "snapshot_sha256": sha256(target),
        }
    write_json(root / "manifest.json", manifest)


def run(config: str | Path, comfy: str | Path, python: str | Path,
        out: str | Path, gpu_index: int | None = None,
        extra_args: Sequence[str] = ()) -> tuple[Path, bool]:
    settings, workflows, assets = _read_experiment(config)
    comfy = Path(comfy).resolve()
    python = Path(python).expanduser().absolute()
    if not (comfy / "main.py").is_file() or not python.is_file():
        raise ValueError("Invalid ComfyUI directory or Python executable")
    forbidden = (
        "--listen",
        "--port",
        "--cache",
        "--cuda-device",
        "--output-directory",
        "--cpu",
        "--directml",
        "--device",
        "--auto-launch"
    )
    if any(str(arg).startswith(forbidden) for arg in extra_args):
        raise ValueError("Do not override isolation/device/cache/output flags")
    with closing(GPU(gpu_index)) as gpu:
        root = Path(out).resolve() / (settings["technology"] + "-" + uuid.uuid4().hex[:12])
        root.mkdir(parents=True)
        print(f'Results: {root}', flush=True)
        env = environment(comfy, python, gpu.info)
        write_json(root / "environment.json", env)
        if not env["comfy_runtime"].get("cuda_available"):
            raise RuntimeError("ComfyUI CUDA unavailable; see environment.json")
        if not env["comfy_runtime"].get("compute_capability"):
            raise RuntimeError("CUDA capability unavailable")
        _write_manifest(root, settings, workflows, assets, extra_args)
        rows = []
        order = plan(settings.get("repeats", 3), settings.get("order_seed", 2026))
        cooldown = settings.get("cooldown_s", 10)
        startup = settings.get("startup_timeout_s", 180)
        quality = settings.get("quality")
        try:
            for index, (pair, variant) in enumerate(order):
                trial = root / f'{pair:03d}-{variant}'
                trial.mkdir()
                row = {"pair": pair, "variant": variant, "status": "failed", "trial": trial.name}
                telemetry = TrialTelemetry(row, trial, save_csv)
                files = []
                server = None
                print(f'Pair {pair}: {variant}', flush=True)
                try:
                    if index and cooldown:
                        time.sleep(cooldown)
                    server = Server(comfy, python, gpu.info, trial, extra_args, startup)
                    with server as active:
                        result, files = _measure_workflow(
                            active, gpu, trial, workflows[variant]["nodes"], settings, telemetry,
                        )
                        row.update(wall_time_s=result["wall_time_s"], status="ok", output_files=len(files))
                except KeyboardInterrupt:
                    record_failure(trial, row, RuntimeError("Interrupted"))
                    raise
                except Exception as exc:
                    record_failure(trial, row, exc)
                finally:
                    if getattr(server, "cleanup_error", None):
                        row.update(status="failed", cleanup_error=server.cleanup_error)
                    telemetry.finish()
                    try:
                        if quality and row["status"] == "ok":
                            row.update(_quality_metrics(trial, files, quality, assets))
                            row["quality_status"] = "ok"
                    except KeyboardInterrupt:
                        row.update(quality_status="failed", quality_error="Interrupted")
                        raise
                    except Exception as exc:
                        row.update(quality_status="failed", quality_error=str(exc))
                    finally:
                        rows.append(row)
                        write_json(root / "results.json", rows)
                        save_csv(root / "results.csv", rows)
                if row.get("cleanup_error"):
                    break
        finally:
            if rows:
                from .report import report

                report(root)
        return root, len(rows) == len(order) and all(
            row["status"] == "ok" and (not quality or row.get("quality_status") == "ok")
            for row in rows
        )
