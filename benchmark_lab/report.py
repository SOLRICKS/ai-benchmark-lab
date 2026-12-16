# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Paired benchmark statistics and reports.

from pathlib import Path
from statistics import median

from .common import read_json, write_json, write_text

GIB = 2 ** 30
METRICS = {
    "wall_time_s": ("End-to-end duration", "s", 1),
    "peak_device_vram_bytes": ("Sampled device VRAM peak", "GiB", GIB),
    "peak_process_tree_rss_bytes": ("Sampled process-tree RSS peak", "GiB", GIB),
    "peak_system_ram_bytes": ("Sampled system RAM peak", "GiB", GIB),
    "peak_gpu_temp_c": ("Sampled GPU temperature peak", "°C", 1),
    "peak_gpu_power_w": ("Sampled GPU power peak", "W", 1),
    "gpu_energy_estimate_j": ("Estimated GPU board energy", "J", 1),
    "sample_mean_gpu_power_w": ("Sample mean GPU power", "W", 1),
    "cuda_event_time_s": ("CUDA event duration", "s", 1),
    "mean_operation_ms": ("Mean operation wall time", "ms", 1),
    "peak_torch_allocated_bytes": ("PyTorch peak allocated VRAM", "GiB", GIB),
    "peak_torch_reserved_bytes": ("PyTorch peak reserved VRAM", "GiB", GIB),
}

DIAGNOSTICS = {
    "quality_motion_compensated_luma_mae": "Motion-compensated luma MAE",
    "quality_static_region_luma_mae": "Static-region luma MAE",
    "quality_valid_fraction": "Valid fraction",
    "quality_static_fraction": "Static fraction",
    "quality_mean_luma_delta": "Mean luma change",
    "quality_mean_flow_px": "Mean flow (px)",
    "reference_ssim": "Aligned-reference SSIM",
    "reference_psnr_db": "Aligned-reference PSNR (dB)",
    "reference_mse": "Aligned-reference MSE",
}


def _chart(path, label, unit, values, baseline, candidate):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.bar(["Baseline", "Candidate"], [baseline, candidate], color=["#64748b", "#16836d"], alpha=0.85)
    for pair in values:
        ax.plot([0, 1], pair, color="#27364a", alpha=0.4, marker="o", linewidth=0.8)
    ax.set_ylabel(unit)
    ax.set_title(label)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def _trial_pairs(rows):
    trials = {}
    for row in rows:
        trial = trials.setdefault(row["pair"], {})
        if row["variant"] in trial:
            raise ValueError(f"Duplicate trial: pair {row['pair']}, {row['variant']}")
        trial[row["variant"]] = row
    return [
        (trial["baseline"], trial["candidate"])
        for _, trial in sorted(trials.items())
        if "baseline" in trial and "candidate" in trial
    ]


def _paired_values(pairs, key, status="status"):
    return [
        (base[key], cand[key]) for base, cand in pairs
        if base.get("status") == cand.get("status") == "ok"
        and base.get(status) == cand.get(status) == "ok"
        and base.get(key) is not None and cand.get(key) is not None
    ]


def _performance_table(root, pairs, native):
    lines = [
        "",
        "## Paired performance comparison",
        "",
        "| Metric | Baseline median | Candidate median | Paired reduction median | Pairs |",
        "|---|---:|---:|---:|---:|",
    ]
    charts = root / "charts"
    charts.mkdir(exist_ok=True)
    summaries = {}
    for key, (label, unit, scale) in METRICS.items():
        if native and key == "wall_time_s":
            label = "CUDA operation block wall time"
        values = [(a / scale, b / scale) for a, b in _paired_values(pairs, key)]
        if not values:
            continue
        baseline, candidate = zip(*values, strict=True)
        base_median = median(baseline)
        cand_median = median(candidate)
        reduction = None
        if key != "peak_gpu_temp_c":
            deltas = [100 * (a - b) / a for a, b in values if a > 0]
            if deltas:
                reduction = median(deltas)
        summaries[key] = {
            "unit": unit,
            "pairs": len(values),
            "baseline_median": base_median,
            "candidate_median": cand_median,
            "baseline_min": min(baseline),
            "baseline_max": max(baseline),
            "candidate_min": min(candidate),
            "candidate_max": max(candidate),
            "paired_reduction_pct_median": reduction,
        }
        change = f"{reduction:.2f}%" if reduction is not None else "N/A"
        lines.append(
            f"| {label} | {base_median:.3f} {unit} | {cand_median:.3f} {unit} "
            f"| {change} | {len(values)} |"
        )
        _chart(charts / f"{key}.png", label, unit, values, base_median, cand_median)

    return lines, summaries


def _quality_table(rows, pairs):
    summaries = {}
    failures = sum(row.get("quality_status") == "failed" for row in rows)
    lines = [
        "",
        "## SDR visual diagnostics",
        "",
        f"Quality failures: {failures}",
        "",
        "| Diagnostic | Baseline median | Candidate median | Complete pairs |",
        "|---|---:|---:|---:|",
    ]
    for key, label in DIAGNOSTICS.items():
        values = _paired_values(pairs, key, "quality_status")
        if not values:
            continue
        baseline, candidate = zip(*values, strict=True)
        base_median = median(baseline)
        cand_median = median(candidate)
        lines.append(f"| {label} | {base_median:.6g} | {cand_median:.6g} | {len(values)} |")
        summaries[key] = {
            "pairs": len(values),
            "baseline_median": base_median,
            "candidate_median": cand_median,
        }
    lines += [
        "",
        (
            "Check flow coverage, motion preservation and reference alignment; "
            "these diagnostics are not a perceptual ranking."
        ),
    ]
    return lines, summaries


def report(root: str | Path) -> None:
    root = Path(root)
    rows = read_json(root / "results.json")
    manifest = read_json(root / "manifest.json")
    environment = read_json(root / "environment.json")
    config = manifest["config"]
    native = manifest.get("backend") == "standalone_cuda"

    pairs = _trial_pairs(rows)
    if native:
        pairs = [(base, cand) for base, cand in pairs
                 if base.get("status") == cand.get("status") == "ok"
                 and cand.get("numerical_within_tolerance") is True]

    failed = sum(row["status"] != "ok" for row in rows)
    external = manifest.get("backend") == "external"
    controls = "Experiment controls and hashes" if native or external else "Workflow hashes and controls"
    git = environment.get("lab_git") or {}
    dirty = git.get("dirty")
    revision = git.get("commit") or "unknown"
    state = "unknown" if dirty is None else ("dirty" if dirty else "clean")
    lines = [
        "# AI Benchmark Lab — " + config["technology"].replace("_", " ").title(),
        "",
        "**Measured results — local run**",
        "",
        f"- Run: `{root.name}`",
        f"- Lab commit: `{revision}` ({state})",
        "- Hardware and software fingerprint: `environment.json`",
        f"- {controls}: `manifest.json`",
        "- Raw data: `results.json`, `results.csv`, per-trial `telemetry.csv`",
        "- Scope: " + manifest["measurement_scope"],
        f"- Failed trials: {failed} / {len(rows)}",
    ]
    if native:
        requested = 2 * config["controlled_variables"]["repeats"]
        lines += ["- Input hashes are checked per completed A/B pair.", "", "## Experiment", ""]
        if manifest.get("timing_protocol"):
            lines += [
                f"- Lab version: {manifest.get('lab_version', 'unknown')}",
                f"- Timing protocol: {manifest['timing_protocol']}",
            ]
        lines += [
            "- Baseline: " + manifest["baseline"],
            "- Candidate: " + manifest["candidate"],
            "- " + manifest["note"],
            f"- Recorded requested trials: {len(rows)} / {requested}",
            f"- Validated pairs within tolerance: {len(pairs)} / {requested // 2}",
        ]
    else:
        requested = 2 * config.get("repeats", 3)
        lines.append(f"- Recorded requested trials: {len(rows)} / {requested}")
        if not external:
            lines.append("- Model/input manifest completeness is not independently verified.")

    if failed or any(row.get("quality_status") == "failed" for row in rows):
        lines += ["", "## Failed trials", ""]
        for row in rows:
            if row["status"] != "ok" or row.get("quality_status") == "failed":
                messages = []
                for key in ("error", "telemetry_error", "quality_error", "cleanup_error"):
                    if row.get(key):
                        message = str(row[key]).replace("\n", " ").replace("\r", " ")
                        if message not in messages:
                            messages.append(message)
                reason = "; ".join(messages) or "See trial logs"
                lines.append(f"- Pair {row['pair']}, {row['variant']}: {reason}")

    performance, summaries = _performance_table(root, pairs, native)
    lines += performance
    if config.get("quality"):
        diagnostics, quality_summary = _quality_table(rows, pairs)
        lines += diagnostics
        summaries.update(quality_summary)
    if native:
        lines += [
            "",
            "## Numerical comparison",
            "",
            "| Pair | Relative RMSE | Limit | Within tolerance |",
            "|---:|---:|---:|---|",
        ]
        for row in rows:
            if "numerical_relative_rmse" in row:
                lines.append(
                    f"| {row['pair']} | {row['numerical_relative_rmse']:.6g} "
                    f"| {row['numerical_relative_rmse_limit']:.6g} | {row['numerical_within_tolerance']} |"
                )
        lines += [
            "",
            "Only pairs within numerical tolerance enter performance summaries.",
        ]

    lines += ["", "## Charts", ""]
    for key in summaries:
        if key in METRICS:
            label = "CUDA operation block wall time" if native and key == "wall_time_s" else METRICS[key][0]
            lines.append(f"![{label}](charts/{key}.png)")
    lines += [
        "",
        "## Limitations",
        "",
        "- Device VRAM is board-wide and may include other processes.",
        "- Sampling can miss short-lived peaks.",
        (
            "- Process-tree RSS can double-count shared pages: an upper bound on unique resident pages "
            "at each sample."
        ),
        (
            "- Board energy is estimated from sampled GPU power (trapezoidal rule), not system energy. "
            "Missing or insufficient measurements are null."
        ),
    ]
    if native:
        lines += [
            "- CUDA event time is stream time, not the sum of kernel durations.",
            "- Verify an idle GPU and identical workload controls.",
            "- Tensor benchmarks do not measure image/video quality.",
        ]
    elif external:
        lines += [
            "- Timing includes startup; external inputs and outputs are not independently validated.",
            "- GPU telemetry does not select the workload GPU.",
            "- Detached child processes may escape tracking and cleanup.",
        ]
    else:
        lines += [
            "- Wall time includes cold model loading, polling and encoding; it is not kernel time.",
            "- Verify an idle GPU, matching assets/output settings and only the intended workflow change.",
            "- Assess visual quality separately using SDR diagnostics and the applicable protocol.",
        ]
    lines += [
        "- Small samples describe these runs, not statistical significance or hardware rankings.",
        "",
    ]
    write_json(root / "summary.json", summaries)
    write_text(root / "REPORT.md", "\n".join(lines))
