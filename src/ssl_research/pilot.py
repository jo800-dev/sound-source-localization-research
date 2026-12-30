"""Plan, generate, resume, verify and summarize the independent ESC-50 pilot."""

import argparse
import csv
import fcntl
import json
import os
import platform
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import batched, islice
from pathlib import Path
from time import perf_counter

from .data import Recording, validate_manifest
from .design import FOLDS, assign_blocks, nested_scene_order, plan_scenes, room_registry, settings
from .esc50 import REVISION, _check_blob, _expected
from .generation import folder, generate_bundle, jobs, peak_mib, read_bundle
from .runs import sha256, write_json
from .sources import scan_esc50

RAW = Path("data/raw/ESC-50")
DEFAULT = Path("runs/pilot/esc50-v1")
CONFIG = Path("configs/pilot.toml")


def _runtime():
    modules = ("acoustics", "design", "generation", "spatial", "rooms", "sources", "pilot", "data")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {k: version(k) for k in ("numpy", "scipy", "pyroomacoustics", "soundfile")},
        "module_sha256": {m: sha256(Path(__file__).with_name(m + ".py")) for m in modules},
    }


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save_lines(path, records, *, check=False):
    def lines():
        for row in records:
            yield json.dumps(row, sort_keys=True, allow_nan=False) + "\n"

    if check:
        with path.open(encoding="utf-8") as handle:
            if any(a != b for a, b in zip(lines(), handle, strict=True)):
                raise ValueError(f"Index no longer matches recordings: {path}")
    else:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.writelines(lines())
        tmp.replace(path)


def initialize(output: Path, raw: Path, config_path: Path):
    start = perf_counter()
    config = settings(config_path)
    if output.exists():
        raise FileExistsError("Run directory exists. Use --resume or choose a new --output.")
    verification = _load(raw.parent / "ESC-50-verification.json")
    if (
        verification["revision"] != REVISION
        or sha256(raw / "meta/esc50.csv") != verification["metadata_sha256"]
        or sha256(raw / "LICENSE") != verification["license_sha256"]
    ):
        raise ValueError("Verify ESC-50 against GitHub with python -m ssl_research.esc50")
    print("Assessing all ESC-50 excerpts before splitting...", flush=True)
    sources = scan_esc50(raw, config["sample_rate_hz"])
    if len(sources) != 2000:
        raise ValueError("Incomplete ESC-50 inventory")
    credits = (raw / "LICENSE").read_text(encoding="utf-8")
    blobs = _expected(raw.parent / "ESC-50-tree.json")
    for source in sources:
        name = "audio/" + source["filename"]
        _check_blob(name, (raw / name).read_bytes(), blobs[name])
        if source["attribution_key"] not in credits:
            raise ValueError(f"Missing attribution for {name}")
    scenes = plan_scenes(sources, config)
    print(f"{len(scenes)} source scenes. Calibrating rooms...", flush=True)
    rooms = room_registry(config)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, output / "config.toml")
    shutil.copyfile(raw / "LICENSE", output / "ESC-LICENSE.txt")
    with (output / "sources.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "block", *sources[0]])
        writer.writeheader()
        writer.writerows({"split": FOLDS[row["block"]], **row} for row in assign_blocks(sources))
    plan = {
        "dataset": "ESC-50 pilot",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_verification": verification,
        "runtime": _runtime(),
        "config": config,
        "inputs": {
            name: sha256(output / name)
            for name in ("config.toml", "sources.csv", "ESC-LICENSE.txt")
        },
        "rooms": rooms,
        "scenes": scenes,
        "training_scene_order": nested_scene_order(scenes, config["seed"]),
        "planning_seconds": perf_counter() - start,
    }
    write_json(output / "plan.json", plan)
    (output / "plan.sha256").write_text(sha256(output / "plan.json") + "\n")


def load_plan(output: Path):
    if sha256(output / "plan.json") != (output / "plan.sha256").read_text().strip():
        raise ValueError("Run plan has changed")
    plan = _load(output / "plan.json")
    for name, digest in plan["inputs"].items():
        if sha256(output / name) != digest:
            raise ValueError(f"Run input changed: {name}")
    return plan


def _index(rows, output, *, check=False):
    records = [
        Recording(
            row["recording_id"],
            row["audio_path"],
            row["source_clip_id"],
            row["room_id"],
            row["array_id"],
            row["sample_rate_hz"],
            *row["source_xyz_m"][:2],
            row["split"],
            row["source_xyz_m"][2],
        )
        for row in rows
    ]
    validate_manifest(records)
    train_rooms = {r.room_id for r in records if r.split == "train"}
    if any(r.room_id not in train_rooms for r in records if r.split == "test"):
        raise ValueError("A familiar room is missing from training")
    if len({tuple(r["source_xyz_m"]) for r in rows}) != len(rows):
        raise ValueError("A position was reused")
    if sum(r.split == "train" for r in records) * 5 != len(records) * 3:
        raise ValueError("Expected a 60:40 train/test split")
    # Deliberately separate labels and diagnostic reference delays from model features.
    fields = ("recording_id", "audio_path", "sample_rate_hz", "tdoas_s")
    _save_lines(output / "manifest.jsonl", (asdict(r) for r in records), check=check)
    for pool in ("train", "test"):
        _save_lines(
            output / f"{pool}_manifest.jsonl",
            (asdict(r) for r, row in zip(records, rows, strict=True) if row["pool"] == pool),
            check=check,
        )
    _save_lines(output / "features.jsonl", ({k: r[k] for k in fields} for r in rows), check=check)
    _save_lines(output / "measurements.jsonl", rows, check=check)


def verify(output: Path, *, publish=False) -> list[dict]:
    """Recheck all digests, waveform content, metadata, geometry and split invariants."""
    plan = load_plan(output)
    rows = []
    for job in jobs(plan):
        rows.extend(read_bundle(output, job, plan["config"], deep=True))
    _index(rows, output, check=not publish)
    print(f"Verified {len(rows)} multichannel recordings and 60:40 partition.", flush=True)
    return rows


def _pending(output, plan):
    for job in jobs(plan):
        if (output / folder(job)).exists():
            read_bundle(output, job, plan["config"])
        else:
            yield job


def run(output: Path, raw: Path, workers: int, limit: int | None = None):
    """Bound the number of submitted jobs. Completed directories are checkpoints."""
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Workers and optional bundle limit must be positive")
    plan = load_plan(output)
    if _runtime() != plan["runtime"]:
        raise ValueError("Generation code or environment changed. Start a new output directory.")
    with (output / "plan.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = perf_counter()
        pending = list(_pending(output, plan))
        total = len(plan["scenes"])
        done = total - len(pending)
        status = output / "progress.json"
        history = _load(status)["sessions"] if status.exists() else []
        if not pending and history and history[-1]["state"] == "complete":
            verify(output)
            return
        session = {
            "started_utc": datetime.now(UTC).isoformat(),
            "workers": workers,
            "start": done,
            "peak_worker_mib": 0.0,
            "resume_check_seconds": perf_counter() - start,
        }
        history.append(session)
        clock = perf_counter()

        def progress(state):
            session.update(
                state=state,
                completed=done,
                seconds=perf_counter() - clock,
                peak_parent_mib=peak_mib(),
            )
            write_json(status, {"bundle_count": total, "sessions": history})

        progress("running")
        try:
            if pending:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for batch in batched(islice(pending, limit), 4 * workers):
                        futures = [
                            pool.submit(generate_bundle, raw, output, job, plan["config"])
                            for job in batch
                        ]
                        for future in futures:
                            session["peak_worker_mib"] = max(
                                session["peak_worker_mib"], future.result()
                            )
                            done += 1
                        progress("running")
                        print(f"{done}/{total} source-room bundles committed", flush=True)
            session["render_seconds"] = perf_counter() - clock
            if done < total:
                progress("paused")
                print("Batch limit reached. Run generate --resume for remaining bundles.")
                return
            verify(output, publish=True)
            progress("complete")
        except BaseException:
            progress("interrupted")
            raise


def main():
    parser = argparse.ArgumentParser(prog="python -m ssl_research.pilot", description=__doc__)
    parser.add_argument("command", choices=("generate", "verify", "report"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--config", type=Path, help="New runs only. Default configs/pilot.toml")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Stop after this many new source-room bundles")
    parser.add_argument("--resume", action="store_true", help="Use the saved plan and checkpoints")
    args = parser.parse_args()
    output = args.output
    if args.command == "generate":
        if args.workers <= 0 or (args.limit is not None and args.limit <= 0):
            parser.error("Workers and limit must be positive integers")
        if args.resume and args.config:
            parser.error("Resumed runs always use their saved config")
        if not args.resume:
            initialize(output, args.raw, args.config or CONFIG)
        run(output, args.raw, args.workers, args.limit)
    elif args.command == "verify":
        verify(output)
    else:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
        from .analysis import report

        report(verify(output), output)


if __name__ == "__main__":
    main()
