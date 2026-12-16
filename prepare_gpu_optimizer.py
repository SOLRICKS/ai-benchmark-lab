"""Resolve actual weight files before the experiment. No installation changes."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "gpu_optimizer.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy-dir", required=True, type=Path)
    p.add_argument("--unet", type=Path, help="Override with the actual diffusion model file")
    p.add_argument("--clip", type=Path, help="Override with the actual text encoder file")
    p.add_argument("--vae", type=Path, help="Override with the actual VAE file")
    args = p.parse_args()
    root = args.comfy_dir.resolve()
    if not (root / "main.py").is_file():
        p.error("Invalid ComfyUI folder (main.py not found)")
    c = json.loads(CONFIG.read_text(encoding="utf-8"))
    specs = [("diffusion_model", "model", args.unet, "unet"),
             ("text_encoder", "text_encoder", args.clip, "clip"),
             ("vae", "vae", args.vae, "vae")]
    assets = {}
    for key, name_key, override, flag in specs:
        name = c["controlled_variables"][name_key]
        if override is not None:
            matches = [override.resolve()] if override.is_file() and override.name == name else []
        else:
            matches = sorted({f.resolve() for f in (root / "models").rglob(name) if f.is_file()})
        if len(matches) != 1:
            p.error(f"Expected one file named {name}; found {len(matches)}. Specify --{flag} with the exact file path (including external model directories).")
        assets[key] = str(matches[0])
    c["assets"] = assets
    CONFIG.write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key, value in assets.items():
        print(f"{key}: {value}")
    print("Asset paths resolved. Confirm they match ComfyUI's actual model search paths. The benchmark runner hashes these files at run time.")


if __name__ == "__main__":
    main()
