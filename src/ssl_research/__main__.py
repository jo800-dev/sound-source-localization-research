"""Run via python -m ssl_research from the project folder."""

import argparse
import json
import os
from pathlib import Path

from .config import DEVICES, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ssl_research", description="Sound source localization utilities"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Report environment and probe a PyTorch device")
    smoke = sub.add_parser("smoke", help="Run the small end-to-end diagnostic")
    for cmd in (doctor, smoke):
        cmd.add_argument("--device", choices=DEVICES, help="Override device selection")
    smoke.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    smoke.add_argument("--output", type=Path, default=Path("runs/diagnostics"))
    check = sub.add_parser("check-manifest", help="Validate a complete dataset or a partial one")
    check.add_argument("manifest", type=Path)
    check.add_argument("--partial", action="store_true", help="Allow missing splits")
    args = parser.parse_args()

    try:
        if args.command == "check-manifest":
            from .data import read_manifest

            rows = read_manifest(args.manifest, require_complete=not args.partial)
            print(f"Metadata checks passed for {len(rows)} recordings.")
        elif args.command == "doctor":
            from .runtime import environment, select_device

            print(json.dumps(environment(select_device(args.device or "auto")), indent=2))
        else:
            os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
            from .diagnostics import smoke as run_smoke

            config = load_config(args.config, device=args.device)
            run = run_smoke(config, args.output)
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            print(
                f"PASS on {summary['device']} · {summary['pairs']} microphone pairs · "
                f"max delay error {summary['max_abs_error_samples']:.3f} sample"
            )
            print(f"Diagnostic only, no training. Files: {run.resolve()}")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
