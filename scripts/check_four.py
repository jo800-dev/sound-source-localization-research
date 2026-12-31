"""Audit the development dataset independently of the CNN. Never import a trainer."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from ssl_research.four.catalog import CATALOG, SHAPES
from ssl_research.four.data import Development, Labeled, Unlabeled, Validation
from ssl_research.four.plan import BLOCKS, NAMES, SIZES, check
from ssl_research.four.render import AUDIT, directory, features, read, verified
from ssl_research.layout_preview import inventory
from ssl_research.runs import sha256
from ssl_research.stage3.audit import require


def audit_plan():
    path = AUDIT / "simulation.json"
    plan = read(path)
    jobs, source = inventory()
    require(plan["source_truth"] == source, "Earlier ground truth changed")
    rows = plan["rows"]
    check(rows)
    by_clip = defaultdict(dict)
    for row in rows:
        if row["pool"] == "labeled":
            by_clip[row["clip"]][row["placement"]] = row
    for job in jobs:
        group = by_clip[job["parent"]]
        require(set(group) == {1, 2, 3, 4}, "Incorrect placement numbers")
        require(
            group[1]["xyz"] == job["original_xyz"] and group[2]["xyz"] == job["xyz"],
            "Earlier position changed",
        )
        require(len({r["room"] for r in group.values()}) == 1, "Layout changed within a clip")
        require(
            all(
                r["snr"] == job["snr_db"]
                and r["rt"] == job["room_spec"]["target_rt60_s"]
                and r["block"] == job["block"]
                and r["upload"] == job["upload"]
                for r in group.values()
            ),
            "Condition or ownership changed",
        )
    print(
        "Verified 1,200 clips, 2,400 retained coordinates and 12,300 unique positions.", flush=True
    )
    return rows, sha256(path)


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit_pool(pool, rows, signature, hashes):
    root = CATALOG / pool
    records = table(root / "index.csv")
    require(len(records) == SIZES[pool], "Missing recordings")
    arrays = {k: np.load(root / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in SHAPES}
    if pool == "unlabeled":
        require(
            not (root / "ground_truth.csv").exists() and not (root / "labels.npy").exists(),
            "Labels found in auxiliary pool",
        )
    else:
        truth = table(root / "ground_truth.csv")
        xyz = np.load(root / "labels.npy", allow_pickle=False)
        require(len(truth) == len(records) == len(xyz), "Missing targets")
    replayed = set()
    for i, record in enumerate(records):
        require(
            set(record)
            == {
                "id",
                "index",
                "clip",
                "upload",
                "block",
                "audio_path",
                "audio_sha256",
                "features_sha256",
            },
            "Unexpected index field",
        )
        r = rows[record["id"]]
        folder = directory(r)
        require(
            r["pool"] == pool
            and int(record["index"]) == i
            and all(record[k] == str(r[k]) for k in ("block", "clip", "upload"))
            and Path(record["audio_path"]) == folder / "audio.flac",
            "Index mismatch",
        )
        info = verified(folder, r["id"], signature)
        require(
            info["files"]
            == {"audio.flac": record["audio_sha256"], "features.npz": record["features_sha256"]},
            "Checksum mismatch",
        )
        hashes.add(record["audio_sha256"])
        if pool == "labeled":
            t = truth[i]
            require(
                all(
                    t[k] == record[k]
                    for k in ("index", "id", "block", "clip", "upload", "audio_path")
                )
                and t["room"] == r["room"]
                and int(t["placement"]) == r["placement"]
                and [float(t[k]) for k in ("x_m", "y_m", "z_m")] == r["xyz"]
                and np.array_equal(xyz[i], np.float32(r["xyz"])),
                "Label mismatch",
            )
        if r["room"] not in replayed:
            audio, rate = sf.read(folder / "audio.flac", always_2d=True)
            require(rate == 16000, "Invalid rate")
            recovered = features(np.ascontiguousarray(audio.T))
            require(
                all(np.array_equal(arrays[k][i], recovered[k]) for k in SHAPES),
                "Decoded features do not match the catalog",
            )
            replayed.add(r["room"])
    require(replayed == set(NAMES), "Missing layout")
    print(pool, "verified", len(records), "recordings and replayed all five layouts.", flush=True)


def audit_folds(rows):
    for fold in BLOCKS:
        roles = read(CATALOG / f"fold{fold}.json")
        fitting = {
            rows[key]["upload"] for key, role in roles.items() if role in ("fit", "unlabeled")
        }
        held = {rows[key]["upload"] for key, role in roles.items() if role == "validation"}
        require(held.isdisjoint(fitting), "Validation upload in fitting data")
        require(
            Counter(roles.values()) == dict(fit=3200, validation=1600, unlabeled=5000),
            "Incorrect fold counts",
        )
        for budget in (120, 4800):
            data = Development(fold, seed=19, budget=budget)
            for role, kind in (
                ("fit", Labeled),
                ("validation", Validation),
                ("unlabeled", Unlabeled),
            ):
                batch = data.batch(role, [0, data.counts[role] - 1])
                require(
                    type(batch) is kind and hasattr(batch, "xyz") == (kind is not Unlabeled),
                    "Unexpected access to targets",
                )
        print("Fold", fold, data.counts, "shared validation uploads", len(held & fitting))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    plan, signature = audit_plan()
    if args.plan_only:
        return
    summary = json.loads((CATALOG / "verified.json").read_text())
    require(summary["plan"] == signature, "Wrong dataset")
    rows = {r["id"]: r for r in plan}
    hashes = set()
    for pool in SIZES:
        audit_pool(pool, rows, signature, hashes)
    require(len(hashes) == 12300, "Duplicate FLAC")
    audit_folds(rows)


if __name__ == "__main__":
    main()
