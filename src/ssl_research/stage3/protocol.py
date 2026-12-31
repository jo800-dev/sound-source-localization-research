"""Frozen options, identity-based allocation and data isolation."""

import hashlib
import json
import math
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random

import numpy as np
import torch

from ..design import seed_for
from ..runs import sha256
from . import signals
from .audit import require
from .prepare import CACHE

DEFAULT = Path("configs/stage3.toml")
BUDGETS = (60, 120, 240, 480, 720, 960, 1200)
PAIRED_BUDGETS = tuple(2 * n for n in BUDGETS)
PAIRED_CACHE = CACHE.parent / "two-positions" / "development"
FOLDS = (1, 2, 3)
ARMS = ("C", "E1", "E2", "E3", "E4")


def digest(data):
    encoded = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Settings:
    epochs: int
    min_epochs: int
    patience: int
    min_delta_m: float
    batch_size: int
    learning_rate: float
    final_lr_fraction: float
    weight_decay: float
    gradient_clip: float
    threads: int

    def __post_init__(self):
        for key in ("epochs", "min_epochs", "patience", "batch_size", "threads"):
            x = getattr(self, key)
            require(type(x) is int and x > 0, key)
        require(self.min_epochs <= self.epochs, "min_epochs exceeds limit")
        require(
            0 < self.final_lr_fraction <= 1
            and self.gradient_clip > 0
            and self.learning_rate > 0
            and self.weight_decay >= 0
            and self.min_delta_m >= 0,
            "Optimizer settings",
        )
        require(all(math.isfinite(x) for x in asdict(self).values()), "Nonfinite setting")


def read_config(path=DEFAULT):
    config = tomllib.loads(path.read_text())
    require(set(config) == {"training", "physics", "design"}, "Unexpected section")
    Settings(**config["training"])
    weights = config["physics"]
    require(
        set(weights) == {"energy", "drr", "rotation"}
        and all(math.isfinite(v) and v >= 0 for v in weights.values()),
        "Invalid physics coefficients",
    )
    design = config["design"]
    require(tuple(design["budgets"]) in (BUDGETS, PAIRED_BUDGETS), "Unknown label schedule")
    seeds = design["formal_seeds"]
    require(
        len(seeds) == len(set(seeds)) == 5 and design["pilot_seed"] not in seeds,
        "Distinct seeds required",
    )
    require(0 < design["margin_m"] < design["threshold_m"] < math.inf, "Check margin and threshold")
    return config


def cache_for(config):
    return PAIRED_CACHE if tuple(config["design"]["budgets"]) == PAIRED_BUDGETS else CACHE


def budgets_for(rows):
    return PAIRED_BUDGETS if len(rows) == 2400 else BUDGETS


def block_order(rows, seed, block):
    """First take one upload per acoustic room, then round-robin over uploads."""
    distinct = defaultdict(list)
    room_names = set()
    for i, r in enumerate(rows):
        if r["block"] == block:
            distinct[r["upload"]].append(i)
            room_names.add(r["room"])
    rng = Random(seed_for(seed, "sample", block))
    order = []
    names = sorted(distinct)
    rng.shuffle(names)
    for src in names:
        rng.shuffle(distinct[src])
    for j in range(max(map(len, distinct.values()))):
        order.extend(distinct[s][j] for s in names if j < len(distinct[s]))
    chosen = []
    taken = set()
    for i in order:
        r = rows[i]
        if r["room"] in room_names and r["upload"] not in taken:
            chosen.append(i)
            room_names.remove(r["room"])
            taken.add(r["upload"])
    require(not room_names, "Room coverage impossible")
    return chosen + [i for i in order if i not in chosen]


def check_index(rows):
    if len(rows) == 2400:
        # Adjacent rows are exactly the original and its re-simulated placement.
        check_index(rows[::2])
        require(len({r["id"] for r in rows}) == 2400, "Duplicate placement")
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            require(
                b["id"] == a["id"] + "-p2"
                and a["clip"] == b["clip"] == a["id"]
                and all(a[k] == b[k] for k in ("upload", "block", "room")),
                "Inconsistent placement pair",
            )
        return
    require(
        Counter(r["block"] for r in rows) == {1: 400, 2: 400, 3: 400},
        "Expected three development blocks",
    )
    require(len({r["id"] for r in rows}) == 1200, "Duplicate recording")
    owner = {}
    for r in rows:
        require(
            owner.setdefault(r["upload"], r["block"]) == r["block"],
            "Upload crosses development blocks",
        )


@dataclass(frozen=True)
class Split:
    seed: int
    budget: int
    fold: int
    fit: tuple[int, ...]
    valid: tuple[int, ...]

    def rng(self, name):
        return seed_for(self.seed, self.budget, self.fold, name) % (2**32)


def split_for(rows, seed, budget, fold):
    check_index(rows)
    extra = (
        len(rows) == 2400
        and fold in FOLDS
        and (budget in range(540, 960, 60) or budget in (30, 60, 90, 180, 360, 1200))
    )
    require(
        (budget in budgets_for(rows) or extra) and fold in (*FOLDS, 0), "Invalid budget or fold"
    )
    # Draw clips first, expanding each into all placements before the epoch sampler.
    copies = len(rows) // 1200
    selected = {
        b: [
            copies * i + j
            for i in block_order(rows[::copies], seed, b)[: budget // (3 * copies)]
            for j in range(copies)
        ]
        for b in FOLDS
    }
    fit = tuple(i for b in FOLDS if b != fold for i in selected[b])
    valid = tuple(selected.get(fold, ()))
    require(len(fit) + len(valid) == budget and not set(fit) & set(valid), "Invalid allocation")
    require(
        not {rows[i]["upload"] for i in fit}.intersection(rows[i]["upload"] for i in valid),
        "Training and validation share an upload",
    )
    require({rows[i]["room"] for i in fit} == {r["room"] for r in rows}, "Missing room")
    return Split(seed, budget, fold, fit, valid)


@dataclass
class Samples:
    rows: list
    frames: torch.Tensor
    delays: torch.Tensor
    labels: torch.Tensor
    energy: torch.Tensor
    drr: torch.Tensor
    quality: torch.Tensor
    fingerprint: str = field(default="synthetic")

    def batch(self, index):
        return tuple(
            x.index_select(0, index)
            for x in (self.frames, self.delays, self.labels, self.energy, self.drr, self.quality)
        )


def load_samples(path=CACHE):
    meta = json.loads((path / "cache.json").read_text())
    require(
        set(meta["inputs"]) == {"index.json", "observations.npz", "labels.npy"},
        "Unexpected cache files",
    )
    for name, h in meta["inputs"].items():
        require(sha256(path / name) == h, "Cache contents changed")
    require(
        sha256(Path(signals.__file__)) == meta["signal_code"], "Signal preprocessing has changed"
    )
    rows = json.loads((path / "index.json").read_text())["rows"]
    check_index(rows)
    if path == PAIRED_CACHE:
        require(len(rows) == 2400, "Missing second placements")
    with np.load(path / "observations.npz", allow_pickle=False) as f:
        require(
            set(f.files) == {"frames", "delays", "energy", "drr", "quality"},
            "Unexpected observation field",
        )
        arrays = [
            f["frames"],
            f["delays"],
            np.load(path / "labels.npy", allow_pickle=False),
            f["energy"],
            f["drr"],
            f["quality"],
        ]
    for a, dims in zip(arrays, [(8, 160), (28,), (3,), (8,), (8,), ()], strict=True):
        require(
            a.shape == (len(rows), *dims) and a.dtype == np.float32 and np.isfinite(a).all(),
            "Invalid input tensor",
        )
    require(
        (arrays[0] >= 0).all() and ((0 <= arrays[-1]) & (arrays[-1] <= 1)).all(),
        "Invalid amplitude or quality",
    )
    if len(rows) == 2400:
        require(len(np.unique(arrays[2], axis=0)) == 2400, "Duplicate development coordinates")
    return Samples(rows, *(torch.from_numpy(a) for a in arrays), fingerprint=digest(meta["inputs"]))
