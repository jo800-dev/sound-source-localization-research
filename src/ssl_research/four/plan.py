"""Fixed blocks, fresh positions and controlled room allocation. Development only."""

from collections import Counter
from itertools import product
from pathlib import Path

from ..design import seed_for
from ..layout_preview import RAW, inventory
from ..room_layouts import DESIGNS, TARGETS
from ..rooms import sample_position
from ..runs import sha256
from ..stage3.audit import require

ROOT = Path("runs/four-positions-v1")
MASTER = 2026123004
BLOCKS = (1, 2, 3)
NAMES = tuple(d.name for d in DESIGNS)
LEVELS = (None, 20, 5)
SIZES = {"labeled": 4800, "unlabeled": 7500}


def order(items, *key):
    return sorted(items, key=lambda i: seed_for(MASTER, *key, i))


def assign(jobs):
    """A clip keeps the same room, noise level and RT for all four labeled positions."""
    rows = []
    for block in BLOCKS:
        local = {j["parent"]: j for j in jobs if j["block"] == block}
        require(len(local) == 400, "Need exactly 400 development clips per block")
        by_cell = []
        for rt, snr in product(TARGETS, LEVELS):
            group = [
                k
                for k, j in local.items()
                if j["room_spec"]["target_rt60_s"] == rt and j["snr_db"] == snr
            ]
            by_cell.extend(order(group, "label", block, rt, snr))
        names = order(NAMES, "rooms", block)
        for i, key in enumerate(by_cell):
            j = local[key]
            for placement in range(1, 5):
                xyz = (j["original_xyz"], j["xyz"])[placement - 1] if placement <= 2 else None
                rows.append(
                    example(
                        "labeled",
                        j,
                        placement,
                        names[i % 5],
                        j["room_spec"]["target_rt60_s"],
                        j["snr_db"],
                        xyz,
                    )
                )
        # Six or seven extra observations per clip, never shared across original blocks.
        # Rotate geometries within clips and balance RT/SNR within each geometry.
        keys = order(local, "extra", block)
        cells = order(list(product(TARGETS, LEVELS)), "cells", block)
        for i in range(2500):
            cycle, k = divmod(i, 400)
            j = local[keys[k]]
            name = names[(k + cycle) % 5]
            rt, snr = cells[(i // 5) % 9]
            rows.append(example("unlabeled", j, cycle + 1, name, rt, snr, None))
    check(rows)
    return sorted(rows, key=lambda r: (r["pool"], r["block"], r["clip"], r["placement"]))


def example(pool, j, placement, room, rt, snr, xyz):
    token = seed_for(MASTER, "recording", pool, j["parent"], placement)
    if xyz is None:
        xyz = list(sample_position(seed_for(MASTER, "xyz", token)))
    return dict(
        id=f"{token:016x}",
        pool=pool,
        clip=j["parent"],
        upload=j["upload"],
        block=j["block"],
        placement=placement,
        room=room,
        rt=rt,
        snr=snr,
        xyz=xyz,
        noise_seed=seed_for(MASTER, "noise", token),
    )


def check(rows):
    require(Counter(r["pool"] for r in rows) == SIZES, "Incorrect sample counts")
    for field in ("id", "noise_seed"):
        require(len({r[field] for r in rows}) == len(rows), "Repeated ID or seed")
    require(len({tuple(r["xyz"]) for r in rows}) == len(rows), "Repeated XYZ")
    owners = {}
    clips = {}
    layouts = {d.name: d for d in DESIGNS}
    for r in rows:
        b = r["block"]
        require(b in BLOCKS and owners.setdefault(r["upload"], b) == b, "Upload crosses blocks")
        require(clips.setdefault(r["clip"], (r["upload"], b)) == (r["upload"], b), "Clip changed")
        layouts[r["room"]].check_position(r["xyz"])
    require(len(clips) == 1200, "Clip count")
    for pool, size in SIZES.items():
        data = [r for r in rows if r["pool"] == pool]
        counts = Counter(r["clip"] for r in data)
        require(
            len(counts) == 1200 and set(counts.values()) == ({4} if pool == "labeled" else {6, 7}),
            "Unbalanced placements",
        )
        require(
            Counter((r["block"], r["room"]) for r in data)
            == dict.fromkeys(product(BLOCKS, NAMES), size // 15),
            "Layout imbalance",
        )


def build():
    jobs, truth = inventory()
    sources = {}
    for j in jobs:
        path = RAW / j["filename"]
        require(path.parent == RAW and sha256(path) == j["source_hash"], "Changed source")
        sources[j["parent"]] = dict(filename=j["filename"], sha256=j["source_hash"])
    return dict(source_truth=truth, sources=sources, rows=assign(jobs))
