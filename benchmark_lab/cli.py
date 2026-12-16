# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Command-line interface.

import argparse
import json
import sys
import traceback

from . import __version__
from .common import write_json


def _run(args):
    if args.backend == "comfy-api":
        if not all((args.config, args.comfy_dir, args.comfy_python)):
            raise ValueError("Comfy API mode requires --config, --comfy-dir and --comfy-python")
        from .runner import run

        return run(
            args.config, args.comfy_dir, args.comfy_python,
            args.output, args.gpu_index, args.comfy_arg,
        )

    if args.config or args.comfy_dir or args.comfy_python or args.comfy_arg:
        raise ValueError("ComfyUI options require explicit --backend comfy-api.")
    from .native import run_native

    fields = (
        "workload", "mode", "size", "heads", "head_dim", "repeats",
        "iterations", "seed", "interval", "cooldown", "timeout", "gpu_index",
    )
    spec = {name: getattr(args, name) for name in fields}
    spec["dtype"] = args.dtype or ("float32" if args.workload == "matmul" else "float16")
    spec["warmups"] = args.warmups
    if args.warmups is None:
        spec["warmups"] = 0 if args.mode == "cold" else 3
    return run_native(spec, args.output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmark-lab")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run",
        help="Run standalone CUDA A/B benchmark (default), or optional ComfyUI API workflows"
    )
    run.add_argument("--backend", choices=["native", "comfy-api"], default="native")
    run.add_argument("--config")
    run.add_argument("--comfy-dir")
    run.add_argument("--comfy-python")
    run.add_argument("--output", default="results")
    run.add_argument("--gpu-index", type=int)
    run.add_argument("--comfy-arg", action="append", default=[])
    run.add_argument("--workload", choices=["attention", "matmul"], default="attention")
    run.add_argument("--mode", choices=["cold", "warm"], default="warm")
    run.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    run.add_argument("--size", type=int, default=2048)
    run.add_argument("--heads", type=int, default=8)
    run.add_argument("--head-dim", type=int, default=64)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--iterations", type=int, default=30)
    run.add_argument("--warmups", type=int)
    run.add_argument("--seed", type=int, default=1000)
    run.add_argument("--interval", type=float, default=0.1)
    run.add_argument("--cooldown", type=float, default=5)
    run.add_argument("--timeout", type=float, default=900)

    check_cmd = commands.add_parser("check", help="Verify standalone PyTorch CUDA and NVML")
    check_cmd.add_argument("--gpu-index", type=int)

    validate = commands.add_parser("validate")
    validate.add_argument("--config", required=True)

    quality = commands.add_parser(
        "quality",
        help="SDR temporal diagnostics; optional aligned reference"
    )
    quality.add_argument("--input", required=True)
    quality.add_argument("--reference")
    quality.add_argument("--output", required=True)
    quality.add_argument("--confirm-sdr", action="store_true", required=True)

    external = commands.add_parser("external", help="Compare arbitrary executable commands")
    external.add_argument("--config", required=True)
    external.add_argument("--output", default="results")

    image = commands.add_parser("image", help="Compare aligned SDR images")
    image.add_argument("--input", required=True)
    image.add_argument("--reference", required=True)
    image.add_argument("--output", required=True)
    image.add_argument("--confirm-sdr", action="store_true", required=True)
    image.add_argument("--lpips", action="store_true")
    image.add_argument("--device", default="cpu")

    hardware = commands.add_parser("hardware")
    hardware.add_argument("--workload", choices=["bandwidth", "matmul", "attention"], required=True)
    hardware.add_argument("--dtype", choices=["float16", "bfloat16", "float32", "int8", "fp8"], default="float16")
    hardware.add_argument("--size", type=int, help="Matrix/sequence size (bandwidth: 8192; others: 1024)")
    hardware.add_argument("--iterations", type=int, default=10)
    hardware.add_argument("--gpu-index", type=int)
    hardware.add_argument("--attention-backend", choices=["sdpa", "flash", "sage"], default="sdpa")
    hardware.add_argument("--output", required=True)

    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("run_directory")

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            root, ok = _run(args)
            print(root / "REPORT.md")
            return 0 if ok else 1

        if args.command == "check":
            from .native import check

            print(json.dumps(check(args.gpu_index), indent=2))

        elif args.command == "validate":
            from .runner import load_config

            load_config(args.config)
            print("Config and API workflow structure validated. Model compatibility is not verified.")

        elif args.command == "quality":
            from .quality import analyze

            write_json(args.output, analyze(args.input, args.reference))
            print(args.output)

        elif args.command == "external":
            from .external import run_external

            root, ok = run_external(args.config, args.output)
            print(root / "REPORT.md")
            return 0 if ok else 1

        elif args.command == "image":
            from .quality import paired

            result = paired(args.reference, args.input)
            if args.lpips:
                from .perceptual import lpips_score

                result["lpips"] = lpips_score(args.reference, args.input, args.device)
            write_json(args.output, result)
            print(args.output)

        elif args.command == "hardware":
            from .hardware import run_hardware

            result = run_hardware(args.workload, args.dtype, args.size,
                                  args.iterations, args.gpu_index, args.attention_backend)
            write_json(args.output, result)
            print(f"[{result.get('status', 'completed').upper()}] {args.workload} ({args.dtype})")
            print(f"Device: {result.get('device', 'unknown')}")
            if result.get('reason'):
                print(f"Reason: {result['reason']}")
            for key, unit in (("effective_gb_s", "GB/s"), ("tera_operations_s", "tera operations/s")):
                if key in result:
                    print(f"{result[key]:.2f} {unit}")
            print(f"Report: {args.output}")
            if result.get("status") == "failed":
                if args.verbose and result.get("worker_stderr"):
                    print(result["worker_stderr"], file=sys.stderr)
                return 1

        elif args.command == "report":
            from .report import report

            report(args.run_directory)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Completed trials remain in results.", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.verbose:
            traceback.print_exc()
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
