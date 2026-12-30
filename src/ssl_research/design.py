"""Deterministic plans. All assignments happen before waveform simulation."""

import hashlib
import json
import math
import tomllib
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random

from .rooms import sample_position, sample_room

# ESC-50 has eight excerpts in each category and official fold.
FOLDS = {1: "train", 2: "train", 3: "train", 4: "test", 5: "unseen_test"}
RANGES = ("length_m", "width_m", "height_m")


def settings(path: Path) -> dict:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    keys = {
        "seed",
        "sample_rate_hz",
        "scenes_per_category_fold",
        "familiar_shapes",
        "unseen_shapes",
        *RANGES,
        "rt60_s",
        "snr_db",
        "interpolation",
        "noise_kind",
    }
    if keys != config.keys():
        raise ValueError(f"Check missing or unexpected fields: {keys ^ config.keys()}")
    for key in (
        "seed",
        "sample_rate_hz",
        "scenes_per_category_fold",
        "familiar_shapes",
        "unseen_shapes",
        "interpolation",
    ):
        if type(config[key]) is not int or config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid integer for {key}")
    if config["noise_kind"] != "white" or not 1 <= config["interpolation"] <= 32:
        raise ValueError("Pilot requires white noise and interpolation from 1 to 32")
    if not 8000 <= config["sample_rate_hz"] <= 48000:
        raise ValueError("Pilot sample rate must be between 8000 and 48000 Hz")
    targets = config["rt60_s"]
    levels = config["snr_db"]
    if not levels or levels[0] != "clean" or not targets:
        raise ValueError("Provide at least one RT and start snr_db with 'clean'")
    for items, lower, upper in [(targets, 0.2, 0.65), (levels[1:], -20, 60)]:
        if len(set(items)) != len(items) or any(
            type(v) not in (int, float) or not lower <= v <= upper for v in items
        ):
            raise ValueError("Invalid or duplicate RT60 or SNR")
    config["snr_db"] = [None, *levels[1:]]
    for key, lower in zip(RANGES, [5.2, 5.2, 2.6], strict=True):
        low, high = config[key]
        if not lower <= low <= high or not math.isfinite(high):
            raise ValueError(f"Invalid room bounds for {key}")
    return config


def seed_for(master: int, *parts) -> int:
    """Independent, deterministic streams without a mutable global RNG."""
    key = json.dumps([master, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def assign_blocks(sources):
    """Group repeated uploads within train or test, preserving the exact category counts.

    Four ESC-50 uploads straddle adjacent folds. Move all their excerpts to
    the lowest original fold, swapping unrelated singleton excerpts of the
    same category back to preserve balance. Never cross the outer split.
    """
    rows = [dict(r, block=r["fold"]) for r in sorted(sources, key=lambda x: x["filename"])]
    uploads = defaultdict(list)
    for row in rows:
        uploads[row["source_clip_id"]].append(row)
    for group in uploads.values():
        target = min(r["fold"] for r in group)
        for row in group:
            if row["fold"] == target:
                continue
            if (target <= 3) != (row["fold"] <= 3):
                raise ValueError("Source leakage across train and test")
            swap = next(
                (
                    r
                    for r in rows
                    if r["category"] == row["category"]
                    and r["block"] == target
                    and len(uploads[r["source_clip_id"]]) == 1
                ),
                None,
            )
            if swap is None:
                raise ValueError("No singleton available to rebalance this group")
            row["block"], swap["block"] = target, row["fold"]
    return rows


def plan_scenes(sources: list[dict], config: dict) -> list[dict]:
    """Disjoint source folds, balanced categories and randomized shape allocation."""
    groups = defaultdict(list)
    assignments = {}
    for row in assign_blocks(sources):
        fold = row["block"]
        split = FOLDS[fold]
        for key in ("source_clip_id", "sha256"):
            if assignments.setdefault((key, row[key]), fold) != fold:
                raise ValueError(f"Source leakage across splits for {row['filename']}")
        if row["eligible"]:
            groups[fold, row["category"]].append(row)
    cats = sorted({row["category"] for row in sources})
    seed = config["seed"]
    scenes = []
    for fold, split in FOLDS.items():
        pool = "unseen" if split == "unseen_test" else "familiar"
        n_shapes = config[f"{pool}_shapes"]
        categories = cats.copy()
        Random(seed_for(seed, "categories", fold)).shuffle(categories)
        choices = {}
        for category in categories:
            rows = sorted(groups[fold, category], key=lambda r: r["filename"])
            if not rows:
                raise ValueError(f"No eligible source for fold {fold}, {category}")
            Random(seed_for(seed, "files", fold, category)).shuffle(rows)
            choices[category] = rows
        for repeat in range(config["scenes_per_category_fold"]):
            for index, cat in enumerate(categories):
                clips = choices[cat]
                clip = clips[(repeat // 2) % len(clips)]
                # Shuffle a full factorial in blocks within each split.
                ncond = len(config["rt60_s"]) * len(config["snr_db"])
                count = repeat * len(categories) + index
                conditions = list(range(ncond))
                Random(seed_for(seed, "acoustics", fold, count // ncond)).shuffle(conditions)
                rt, noise = divmod(conditions[count % ncond], len(config["snr_db"]))
                scene = f"s{len(scenes):07d}"
                shape = (index + repeat) % n_shapes
                position_seed = seed_for(seed, "position", scene)
                scenes.append(
                    {
                        "scene_id": scene,
                        "block": fold,
                        "rt_index": rt,
                        "noise_index": noise,
                        "pool": "train" if fold <= 3 else "test",
                        "shape_id": f"{pool}-{shape:03d}",
                        "split": split,
                        "position_seed": position_seed,
                        "noise_seed": seed_for(seed, "noise", scene),
                        "source_xyz_m": list(sample_position(position_seed)),
                        **{
                            key: clip[key]
                            for key in (
                                "filename",
                                "source_clip_id",
                                "category",
                                "fold",
                                "sha256",
                                "attribution_key",
                            )
                        },
                    }
                )
    train_shapes = {s["shape_id"] for s in scenes if s["split"] == "train"}
    if not train_shapes or not all(
        s["shape_id"] in train_shapes for s in scenes if s["split"] in ("validation", "test")
    ):
        raise ValueError("Some familiar rooms are missing from training")
    if (
        len(train_shapes) != config["familiar_shapes"]
        or len({s["shape_id"] for s in scenes if s["split"] == "unseen_test"})
        != config["unseen_shapes"]
    ):
        raise ValueError("Too many room shapes for available scenes")
    return scenes


def room_registry(config: dict) -> dict:
    """Use the same geometry across RT targets within a room family."""
    bounds = {k: config[k] for k in RANGES}
    registry = {}
    seen = set()
    for pool in ("familiar", "unseen"):
        for index in range(config[f"{pool}_shapes"]):
            shape = f"{pool}-{index:03d}"
            seed = seed_for(config["seed"], "dimensions", shape)
            for r, target in enumerate(config["rt60_s"]):
                room = sample_room(seed, target, **bounds)
                if r == 0:
                    if room.dimensions_m in seen:
                        raise ValueError("Duplicated dimensions across room families")
                    seen.add(room.dimensions_m)
                registry[f"{shape}-r{r}"] = {"room_seed": seed, **asdict(room)}
    return registry


def nested_scene_order(scenes: list[dict], seed: int) -> list[str]:
    """Prefix order for paired conditions, covering each training shape first."""
    train = [s for s in scenes if s["split"] == "train"]
    Random(seed_for(seed, "order")).shuffle(train)
    seen, first, rest = set(), [], []
    for scene in train:
        (rest if scene["shape_id"] in seen else first).append(scene["scene_id"])
        seen.add(scene["shape_id"])
    return first + rest
