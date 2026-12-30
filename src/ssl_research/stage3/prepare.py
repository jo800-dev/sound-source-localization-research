"""Create a compact, immutable development cache from allowlisted observations only."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from ..data import read_manifest
from ..runs import sha256, write_json
from . import signals
from .audit import ROOT, WORK, records, require

CACHE = WORK / "development"


def prepare(output=CACHE, workers=3):
    start = perf_counter()
    report = json.loads((WORK / "audit.json").read_text())
    require(
        report["features_sha256"] == sha256(ROOT / "features.jsonl")
        and report["training_sha256"] == sha256(ROOT / "train_manifest.jsonl")
        and report["plan_sha256"] == sha256(ROOT / "plan.json"),
        "Rerun audit after a dataset change",
    )
    dev = read_manifest(ROOT / "train_manifest.jsonl")
    ids = [r.recording_id for r in dev]
    eligible = set(ids)
    require(len(ids) == 1200 and all(r.split == "train" for r in dev), "Training rows only")
    inputs = {}
    for r in records(ROOT / "features.jsonl"):
        if r["recording_id"] in eligible:
            require(
                set(r) == {"recording_id", "audio_path", "tdoas_s", "sample_rate_hz"},
                "Forbidden field",
            )
            inputs[r["recording_id"]] = r
    with (ROOT / "results/train_ground_truth.csv").open() as file:
        block = {r["recording_id"]: int(r["block"]) for r in csv.DictReader(file)}
    require(
        set(block) == set(ids) == set(inputs) and set(block.values()) == {1, 2, 3}, "Split mismatch"
    )
    jobs = []
    for rec in dev:
        row = inputs[rec.recording_id]
        path = (ROOT / rec.audio_path).resolve(strict=True)
        require(
            path.is_relative_to(ROOT.resolve()) and row["audio_path"] == rec.audio_path,
            "Audio path mismatch",
        )
        jobs.append((path, row["tdoas_s"]))
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = []
        for result in pool.map(signals.measure, jobs, chunksize=4):
            data.append(result)
            if len(data) % 100 == 0:
                print(f"Prepared {len(data)}/{len(ids)} development recordings", flush=True)
    frames, energy, drr, quality = (
        np.asarray(x, dtype=np.float32) for x in zip(*data, strict=True)
    )
    delays = np.asarray([j[1] for j in jobs], dtype=np.float32)
    require(
        all(np.isfinite(a).all() for a in (frames, delays, energy, drr, quality)),
        "Nonfinite features",
    )
    np.savez(
        output / "observations.npz",
        frames=frames,
        delays=delays,
        energy=energy,
        drr=drr,
        quality=quality,
    )
    np.save(output / "labels.npy", np.array([(r.x_m, r.y_m, r.z_m) for r in dev], dtype=np.float32))
    write_json(
        output / "index.json",
        {
            "rows": [
                dict(
                    id=r.recording_id,
                    block=block[r.recording_id],
                    upload=r.source_clip_id,
                    room=r.room_id,
                )
                for r in dev
            ]
        },
    )
    meta = {
        "audit": report,
        "signal_code": sha256(Path(signals.__file__)),
        "inputs": {
            name: sha256(output / name) for name in ("index.json", "observations.npz", "labels.npy")
        },
        "seconds": perf_counter() - start,
    }
    write_json(output / "cache.json", meta)
    print(f"Saved {output} in {meta['seconds']:.1f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare(args.output, args.workers)
