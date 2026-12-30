"""Dataset integrity and assignment checks. Never import simulator answers into model inputs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..data import read_manifest
from ..pilot import DEFAULT, load_plan
from ..rooms import MAX_RADIUS_M, MAX_Z_M, MICROPHONES_M, MIN_RADIUS_M, MIN_Z_M, SPEED_M_S
from ..runs import sha256, write_json

ROOT = Path("runs/expanded/esc50-once")
WORK = Path("runs/stage3")
BLOCKS = {1: "train", 2: "train", 3: "train", 4: "test", 5: "unseen_test"}
PAIRS = np.triu_indices(8, 1)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root=ROOT, pilot=DEFAULT):
    plan = load_plan(root)
    index = read_manifest(root / "manifest.jsonl")
    rows = list(records(root / "measurements.jsonl"))
    features = list(records(root / "features.jsonl"))
    with (root / "sources.csv").open() as stream:
        catalog = {r["filename"]: r for r in csv.DictReader(stream)}
    with (root / "results/ground_truth.csv").open() as stream:
        truth = list(csv.DictReader(stream))
    require(len(index) == len(catalog) == len(rows) == len(truth) == 2000, "Inventory size")
    require(Counter(r["filename"] for r in rows) == Counter(catalog.keys()), "Expected one per WAV")
    require(np.allclose(MICROPHONES_M.mean(0), [0, 0, 1.5]), "Incorrect cube centre")
    require(
        len(np.unique(MICROPHONES_M, axis=0)) == 8
        and np.allclose(abs(MICROPHONES_M - [0, 0, 1.5]), 0.4),
        "Incorrect cube axes",
    )
    i, j = PAIRS
    bounds = np.linalg.norm(MICROPHONES_M[j] - MICROPHONES_M[i], axis=1) / SPEED_M_S
    owners = {}
    seen = set()
    checksums = set()
    count = Counter()
    rooms = {s: set() for s in BLOCKS.values()}
    conditions = Counter()
    for rec, r, f, label, scene in zip(index, rows, features, truth, plan["scenes"], strict=True):
        name = rec.recording_id
        source = catalog[r["filename"]]
        require(all(r[k] == v for k, v in scene.items()), f"Scene mismatch {name}")
        require(name == r["recording_id"] == f["recording_id"] == label["recording_id"], name)
        require(rec.audio_path == r["audio_path"] == f["audio_path"], name)
        require(
            set(f) == {"recording_id", "audio_path", "sample_rate_hz", "tdoas_s"},
            "Feature allowlist",
        )
        require(f["sample_rate_hz"] == rec.sample_rate_hz == r["sample_rate_hz"] == 16000, name)
        require(
            r["frames"] == 91199
            and np.array_equal(r["microphones_m"], MICROPHONES_M)
            and r["speed_m_s"] == SPEED_M_S,
            f"Acoustic convention {name}",
        )
        require(rec.split == BLOCKS[r["block"]] == r["split"] == label["split"], name)
        require(rec.source_clip_id == r["source_clip_id"] == label["source_clip_id"], name)
        require(
            all(
                source[k] == str(r[k])
                for k in ("block", "split", "category", "sha256", "source_clip_id")
            ),
            name,
        )
        require(label["filename"] == r["filename"] and int(label["block"]) == r["block"], name)
        for key in ("source_clip_id", "sha256", "filename"):
            require(owners.setdefault((key, r[key]), r["block"]) == r["block"], f"Leakage {key}")
        require(r["audio_sha256"] not in checksums, f"Duplicate recording {name}")
        checksums.add(r["audio_sha256"])
        xyz = (rec.x_m, rec.y_m, rec.z_m)
        require(
            xyz
            == tuple(r["source_xyz_m"])
            == tuple(map(float, (label["x_m"], label["y_m"], label["z_m"]))),
            name,
        )
        require(
            MIN_RADIUS_M <= np.hypot(*xyz[:2]) <= MAX_RADIUS_M
            and MIN_Z_M <= xyz[2] <= MAX_Z_M
            and xyz not in seen,
            name,
        )
        seen.add(xyz)
        delay = np.array(f["tdoas_s"], float)
        require(
            delay.shape == (28,)
            and np.all(np.abs(delay) <= bounds + 1e-10)
            and f["tdoas_s"] == r["tdoas_s"],
            f"Invalid GCC delays {name}",
        )
        require(rec.room_id == r["room_id"], name)
        rooms[rec.split].add(tuple(r["dimensions_m"]))
        count[r["block"]] += 1
        conditions[(r["category"], r["block"])] += 1
    require(count == {b: 400 for b in BLOCKS}, "Block sizes")
    require(len(conditions) == 250 and set(conditions.values()) == {8}, "Unbalanced classes")
    require(
        rooms["train"] == rooms["test"] and not rooms["train"] & rooms["unseen_test"],
        "Room overlap",
    )
    for pool in ("train", "test"):
        subset = read_manifest(root / f"{pool}_manifest.jsonl")
        require(
            subset == tuple(r for r in index if (r.split == "train") == (pool == "train")),
            "Split file mismatch",
        )
        with (root / f"results/{pool}_ground_truth.csv").open() as stream:
            require(
                list(csv.DictReader(stream)) == [r for r in truth if r["pool"] == pool],
                "Label export mismatch",
            )
    old = list(records(pilot / "measurements.jsonl"))
    old_uploads = {r["source_clip_id"] for r in old}
    old_audio = {r["audio_sha256"] for r in old}
    old_rooms = {tuple(r["dimensions_m"]) for r in old}
    stats = {}
    for s in rooms:
        pool = [r for r in rows if r["split"] == s]
        ids = {r["source_clip_id"] for r in pool}
        stats[s] = dict(
            count=len(pool),
            uploads=len(ids),
            pilot_audio=sum(r["audio_sha256"] in old_audio for r in pool),
            pilot_uploads=len(ids & old_uploads),
            rows_from_pilot_uploads=sum(r["source_clip_id"] in old_uploads for r in pool),
            uninspected_uploads=len(ids - old_uploads),
            uninspected_rows=sum(r["source_clip_id"] not in old_uploads for r in pool),
            geometries=len(rooms[s]),
            new_geometries=len(rooms[s] - old_rooms),
        )
    return dict(
        splits=stats,
        blocks=dict(count),
        unique_xyz=len(seen),
        unique_audio_hashes=len(checksums),
        plan_sha256=sha256(root / "plan.json"),
        features_sha256=sha256(root / "features.jsonl"),
        training_sha256=sha256(root / "train_manifest.jsonl"),
        pilot_sha256=sha256(pilot / "plan.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORK / "audit.json")
    args = parser.parse_args()
    result = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result, indent=2))
