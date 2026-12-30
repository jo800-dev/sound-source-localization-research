"""Freeze and audit the matched development runs. No final refits or test data."""

import json
from collections import Counter
from pathlib import Path

import torch

from ..runs import sha256, write_json
from .accounting import label_counts
from .audit import require
from .protocol import (
    ARMS,
    PAIRED_BUDGETS,
    PAIRED_CACHE,
    Settings,
    digest,
    load_samples,
    read_config,
    split_for,
)
from .runner import matrix
from .train import engine, fresh, state_hash, table

CONFIG = Path("configs/stage3-paired.toml")
ROOT = PAIRED_CACHE.parent
STUDY = ROOT / "formal"


def read(path):
    return json.loads(path.read_text())


def freeze():
    torch.set_num_threads(1)
    cfg = read_config(CONFIG)
    jobs = matrix(cfg, "formal")
    require(
        len(jobs) == len(set(jobs)) == 525 and tuple(cfg["design"]["budgets"]) == PAIRED_BUDGETS,
        "Unexpected formal grid",
    )
    data = load_samples(PAIRED_CACHE)
    meta = read(PAIRED_CACHE / "cache.json")
    require(
        meta["truth"] == sha256(PAIRED_CACHE / "ground_truth.csv")
        and meta["plan"] == sha256(ROOT / "plan.json"),
        "Cache provenance mismatch",
    )
    rows = data.rows
    seeds = cfg["design"]["formal_seeds"]
    counts = label_counts(rows, seeds, {r["clip"] for r in rows})
    cells = {}
    for s, n, f, g, shuffle in jobs:
        require(g in ARMS and not shuffle, "Invalid group or shuffled labels")
        key = f"{s}-{n}-{f}"
        if key in cells:
            continue
        split = split_for(rows, s, n, f)
        fit, valid = split.fit, split.valid
        require(
            {rows[i]["block"] for i in valid} == {f}
            and {rows[i]["block"] for i in fit} == {1, 2, 3} - {f},
            "Block leakage",
        )
        for side in (fit, valid):
            require(set(Counter(rows[i]["clip"] for i in side).values()) == {2}, "Split pair")
        require(
            not {rows[i]["upload"] for i in fit} & {rows[i]["upload"] for i in valid},
            "Upload leakage",
        )
        model, opt, _ = fresh(split.rng("initial"), Settings(**cfg["training"]))
        require(not opt.state and all(p.grad is None for p in model.parameters()), "Unclean state")
        cells[key] = dict(
            initial_sha256=state_hash(model),
            fit=digest([rows[i]["id"] for i in fit]),
            valid=digest([rows[i]["id"] for i in valid]),
            n_fit=len(fit),
            n_valid=len(valid),
        )
    require(
        len(cells) == len({c["initial_sha256"] for c in cells.values()}) == 105,
        "Repeated or missing initializations",
    )
    folder = Path(__file__).parent
    files = [
        "runner.py",
        "paired_cache.py",
        "second_position.py",
        "paired_checks.py",
        "accounting.py",
        "evaluation.py",
        "confirmation.py",
    ]
    frozen = dict(
        design=digest(jobs),
        config=cfg,
        cache=data.fingerprint,
        engine=engine(),
        cells=cells,
        scripts={f: sha256(folder / f) for f in files},
        plan=meta["plan"],
        ground_truth=meta["truth"],
        source_uploads=len({r["upload"] for r in rows}),
        labels=counts,
    )
    path = ROOT / "allocation.json"
    if path.exists():
        require(read(path) == frozen, "Existing allocation differs")
    else:
        write_json(path, frozen)
    table(ROOT / "planned_labels.csv", counts)
    print(
        f"Verified 105 independent initial states, 525 jobs, {frozen['source_uploads']} uploads. Allocation {digest(frozen)}",
        flush=True,
    )
    return frozen


def check_completed(runs):
    frozen = read(ROOT / "allocation.json")
    require(
        len(runs) == runs.id.nunique() == runs.final_sha256.nunique() == 525,
        "Missing or repeated trials",
    )
    require(runs.groupby("group").size().to_dict() == dict.fromkeys(ARMS, 105), "Incomplete groups")
    for r in runs.itertuples():
        cell = frozen["cells"][f"{r.seed}-{r.budget}-{r.fold}"]
        folder = Path(r.path)
        spec = read(folder / "spec.json")
        require(
            spec["initial_sha256"] == r.initial_sha256 == cell["initial_sha256"]
            and spec["cache"] == frozen["cache"]
            and spec["engine"] == frozen["engine"]
            and spec["config"] == frozen["config"]
            and not spec["shuffle"]
            and digest(spec["fit_ids"]) == cell["fit"]
            and digest(spec["valid_ids"]) == cell["valid"]
            and spec["parameters"] == 8675,
            "Unmatched run",
        )
        require(not (folder / "errors.log").exists(), "Review trial error log")


if __name__ == "__main__":
    freeze()
