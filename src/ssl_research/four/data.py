"""Development-only reader. The simulator's audit plan is never loaded here."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..design import seed_for
from ..runs import sha256
from ..stage3.audit import require
from .plan import BLOCKS, ROOT, SIZES


@dataclass(frozen=True)
class Signals:
    frames: torch.Tensor
    delays: torch.Tensor
    windows: torch.Tensor
    window_delays: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True)
class Labeled:
    signals: Signals
    xyz: torch.Tensor


@dataclass(frozen=True)
class Validation:
    signals: Signals
    xyz: torch.Tensor


@dataclass(frozen=True)
class Unlabeled(Signals):
    """Only fitting-block signals explicitly allocated to the auxiliary pool."""


def grouped_prefix(rows, seed, budget):
    """Return selected labeled recording IDs. No tuning or fitting here."""
    require(
        type(budget) is int and 12 <= budget <= 4800 and budget % 12 == 0,
        "Use a multiple of 12 for four placements in each of three blocks",
    )
    chosen = set()
    for block in BLOCKS:
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if int(r["block"]) == block:
                groups[r["upload"]][r["clip"]].append(r["id"])
        # First sample one clip per upload, then its other excerpts.
        order = []
        for upload, clips in groups.items():
            for rank, clip in enumerate(
                sorted(clips, key=lambda c: seed_for(seed, "clip", block, c))
            ):
                require(len(clips[clip]) == 4, "Incomplete clip")
                order.append((rank, seed_for(seed, "upload", block, upload), clips[clip]))
        for _, _, ids in sorted(order)[: budget // 12]:
            chosen.update(ids)
    require(len(chosen) == budget, "Invalid label prefix")
    return chosen


class Pool:
    def __init__(self, folder, records):
        require(
            all(sha256(folder / k) == v for k, v in records["files"].items()), "Catalog changed"
        )
        with (folder / "index.csv").open() as stream:
            self.rows = list(csv.DictReader(stream))
        require(
            [int(r["index"]) for r in self.rows] == list(range(records["count"])), "Index order"
        )
        self.signals = {
            k: np.load(folder / f"{k}.npy", mmap_mode="r", allow_pickle=False)
            for k in Signals.__dataclass_fields__
        }
        require(all(len(v) == len(self.rows) for v in self.signals.values()), "Invalid cache")

    def get(self, ids, kind=Signals):
        return kind(**{k: torch.from_numpy(v[ids]) for k, v in self.signals.items()})


class Development:
    """Expose batches by role only. No path to the hidden simulator coordinates."""

    def __init__(self, fold, *, seed, budget=4800, catalog=ROOT / "catalog"):
        require(type(fold) is int and fold in BLOCKS, "Choose development fold 1, 2 or 3")
        catalog = Path(catalog)
        summary = json.loads((catalog / "verified.json").read_text())
        path = catalog / f"fold{fold}.json"
        require(sha256(path) == summary["folds"][str(fold)]["sha256"], "Fold changed")
        roles = json.loads(path.read_text())
        self._pools = {name: Pool(catalog / name, summary["pools"][name]) for name in SIZES}
        self._labels = np.load(
            catalog / "labeled" / "labels.npy", mmap_mode="r", allow_pickle=False
        )
        require(self._labels.shape == (4800, 3), "Missing labeled targets")
        labeled = self._pools["labeled"].rows
        chosen = grouped_prefix(labeled, seed, budget)
        held = {r["upload"] for r in labeled if int(r["block"]) == fold}
        slots = defaultdict(list)
        for name, pool in self._pools.items():
            for i, r in enumerate(pool.rows):
                if int(r["block"]) == fold:
                    role = "validation" if name == "labeled" else None
                else:
                    require(r["upload"] not in held, "Held upload")
                    role = "fit" if name == "labeled" else "unlabeled"
                require(roles.get(r["id"]) == role, "Wrong assignment")
                if role == "unlabeled" or (role and r["id"] in chosen):
                    slots[role].append(i)
        self._slots = {k: np.array(v) for k, v in slots.items()}
        self.counts = {k: len(v) for k, v in self._slots.items()}
        require(
            self.counts == dict(fit=budget * 2 // 3, validation=budget // 3, unlabeled=5000),
            "Incorrect role counts",
        )

    def recording_ids(self, role):
        """Ordered IDs for split and sampler audits only. Never passed to the network."""
        require(role in self._slots, "Unknown role")
        rows = self._pools["unlabeled" if role == "unlabeled" else "labeled"].rows
        return [rows[i]["id"] for i in self._slots[role]]

    def batch(self, role, indices):
        require(role in self._slots, "Unknown role")
        idx = np.asarray(indices)
        require(
            idx.ndim == 1
            and idx.size
            and idx.dtype.kind in "iu"
            and idx.min() >= 0
            and idx.max() < self.counts[role],
            "Indices outside this role",
        )
        rows = self._slots[role][idx]
        if role == "unlabeled":
            return self._pools["unlabeled"].get(rows, Unlabeled)
        kind = Labeled if role == "fit" else Validation
        return kind(self._pools["labeled"].get(rows), torch.from_numpy(self._labels[rows]))
