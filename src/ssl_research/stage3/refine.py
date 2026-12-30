"""Development-only sensitivity analysis, preserving the original 525 trials."""

import argparse
from pathlib import Path

from ..runs import sha256
from . import runner
from .audit import require
from .paired_checks import CONFIG, ROOT, STUDY, read
from .protocol import (
    ARMS,
    FOLDS,
    PAIRED_BUDGETS,
    PAIRED_CACHE,
    digest,
    load_samples,
    read_config,
    split_for,
)
from .train import engine

EXTRA = ("E12", "E13", "E23")


def design(step, original_only):
    require(step in (60, 120), "Unknown step")
    groups = ARMS if original_only else (*ARMS, *EXTRA)
    grid = tuple(range(480, 961, step))
    cfg = read_config(CONFIG)
    cfg["design"]["budgets"] = list(grid)
    cfg["design"]["groups"] = list(groups)
    folder = ROOT / f"proposed-{step}-{len(groups)}"
    jobs = [
        (s, n, f, g, False)
        for s in cfg["design"]["formal_seeds"]
        for n in grid
        for f in FOLDS
        for g in groups
        if not (n in PAIRED_BUDGETS and g in ARMS)
    ]
    return folder, cfg, jobs


def preflight(cfg, jobs):
    data = load_samples(PAIRED_CACHE)
    old = read(STUDY / "study.json")
    require(
        old["cache"] == data.fingerprint and old["settings"] == read_config(CONFIG),
        "Base study changed",
    )
    actual = engine()
    for k, v in old["engine"].items():
        if k != "sources":
            require(actual[k] == v, "Platform mismatch")
        else:
            require(
                {name for name, h in v.items() if actual[k][name] != h}
                == {"physics.py", "protocol.py"},
                "Training implementation changed",
            )
    for s in cfg["design"]["formal_seeds"]:
        for fold in FOLDS:
            previous = set()
            for n in cfg["design"]["budgets"]:
                split = split_for(data.rows, s, n, fold)
                selected = set(split.fit + split.valid)
                require(
                    previous < selected
                    and len(selected) == n
                    and all((i ^ 1) in selected for i in selected),
                    "Broken paired prefix",
                )
                previous = selected
                if n in PAIRED_BUDGETS:
                    for g in ARMS:
                        base = runner.job_path(STUDY, (s, n, fold, g, False))
                        spec = read(base / "spec.json")
                        require(
                            spec["fit_ids"] == [data.rows[i]["id"] for i in split.fit]
                            and spec["valid_ids"] == [data.rows[i]["id"] for i in split.valid]
                            and spec["initial_seed"] == split.rng("initial"),
                            "Anchor mismatch",
                        )
    require(len(jobs) == len(set(jobs)), "Duplicate jobs")
    return dict(
        settings=cfg,
        engine=actual,
        cache=data.fingerprint,
        jobs=digest(jobs),
        script=sha256(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=120, choices=[60, 120])
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    folder, cfg, jobs = design(args.step, args.original_only)
    print(folder, len(jobs), "new fits", cfg["design"], flush=True)
    print(preflight(cfg, jobs)["jobs"], "design only, training disabled")
