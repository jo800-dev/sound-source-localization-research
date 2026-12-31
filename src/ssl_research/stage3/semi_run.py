"""Independent CPU development comparison with label masking. No test or refit mode."""

import argparse
import fcntl
import multiprocessing as mp
import shutil
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import torch

from ..runs import sha256, write_json
from . import runner, semiloss
from .audit import WORK, require
from .paired_checks import CONFIG, STUDY, read
from .protocol import (
    FOLDS,
    PAIRED_BUDGETS,
    PAIRED_CACHE,
    Settings,
    digest,
    load_samples,
    read_config,
    split_for,
)
from .train import engine, fresh, state_hash

ROOT = WORK / "semisupervised-v1"
SETTINGS = Path("configs/semisupervised.toml")


def settings():
    cfg = read_config(CONFIG)
    require(cfg == read(STUDY / "study.json")["settings"], "Base settings changed")
    semi = tomllib.loads(SETTINGS.read_text())
    budgets = semi.pop("budgets")
    require(
        budgets == sorted(set(budgets)) and set(PAIRED_BUDGETS) <= set(budgets), "Non-nested grid"
    )
    require(
        0 < semi["transition_m"]
        and 0 <= semi["frame_mask"] < 1
        and all(v >= 0 for v in semi.values()),
        "Invalid settings",
    )
    cfg["design"]["budgets"] = budgets
    cfg["semi"] = semi
    return cfg


def anchor(n, g):
    return n in PAIRED_BUDGETS and g == "C"


def jobs(cfg):
    return [
        (s, n, f, g, False)
        for s in cfg["design"]["formal_seeds"]
        for n in cfg["design"]["budgets"]
        for f in FOLDS
        for g in semiloss.ARMS
        if n != 2400 or g in ("C", "T")
    ]


def preflight(cfg):
    torch.set_num_threads(1)
    data = load_samples(PAIRED_CACHE)
    base = read(STUDY / "study.json")
    require(data.fingerprint == base["cache"], "Different data")
    rows = data.rows
    cells = {}
    for s in cfg["design"]["formal_seeds"]:
        previous = set()
        for n in cfg["design"]["budgets"]:
            valid = set()
            for f in FOLDS:
                split = split_for(rows, s, n, f)
                unseen = semiloss.pool(rows, split)
                fit, v = split.fit, split.valid
                require(
                    len(fit) == 2 * n // 3 and len(v) == n // 3 and not valid.intersection(v),
                    "Fold mismatch",
                )
                require(
                    all(rows[i]["block"] == f for i in v)
                    and all(rows[i]["block"] != f for i in fit),
                    "Wrong blocks",
                )
                require(all(i ^ 1 in set_v for set_v in [set(v)] for i in v), "Split clip")
                if f == 1:
                    chosen = set(fit + v)
                require(chosen == set(fit + v), "Unmatched label draw")
                valid.update(v)
                net, opt, _ = fresh(split.rng("initial"), Settings(**cfg["training"]))
                require(
                    not opt.state and all(p.grad is None for p in net.parameters()),
                    "Unexpected training state",
                )
                cell = dict(
                    initial=state_hash(net),
                    fit=digest([rows[i]["id"] for i in fit]),
                    validation=digest([rows[i]["id"] for i in v]),
                    pool=digest([rows[i]["id"] for i in unseen]),
                    n_unlabeled=len(unseen),
                )
                if anchor(n, "C"):
                    folder = runner.job_path(STUDY, (s, n, f, "C", False))
                    spec = read(folder / "spec.json")
                    result = read(folder / "result.json")
                    require(
                        spec["initial_sha256"] == cell["initial"]
                        and digest(spec["fit_ids"]) == cell["fit"]
                        and digest(spec["valid_ids"]) == cell["validation"]
                        and spec["cache"] == data.fingerprint
                        and spec["config"] == base["settings"]
                        and result["id"] == spec["id"]
                        and all(sha256(folder / k) == h for k, h in result["files"].items()),
                        "Incompatible original control",
                    )
                    cell["anchor"] = result["id"]
                cells[f"{s}-{n}-{f}"] = cell
            require(valid == chosen and previous < valid and len(valid) == n, "Invalid prefix")
            previous = valid
    require(len(set(c["initial"] for c in cells.values())) == len(cells), "Seed collision")
    return dict(
        settings=cfg,
        engine=engine(),
        cache=data.fingerprint,
        cells=cells,
        job_digest=digest(jobs(cfg)),
        runner=sha256(Path(__file__)),
        scheduler=sha256(Path(runner.__file__)),
    )


def execute(cfg, spec, tasks, workers):
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "study.json"
        if path.exists():
            require(read(path) == spec, "Run identity changed")
        else:
            archive = ROOT / "code"
            archive.mkdir(exist_ok=True)
            for name in [*spec["engine"]["sources"], "semi_run.py", "runner.py"]:
                source = Path(__file__).parent / name
                if not source.exists():
                    source = source.parent.parent / name
                shutil.copyfile(source, archive / name)
            write_json(path, spec)
        start = perf_counter()
        cached = {
            read(p)["id"] for j in tasks if (p := runner.job_path(ROOT, j) / "result.json").exists()
        }
        if (
            len(cached) == len(tasks)
            and (ROOT / "training.json").exists()
            and read(ROOT / "training.json")["finished"]
        ):
            print("Complete. Use semi_report for the audit.")
            return
        results = []

        def progress():
            runner.store_progress(
                ROOT,
                "training",
                results,
                start,
                workers,
                len(tasks),
                len(results) == len(tasks),
                cached,
                tasks,
            )

        progress()
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=runner.worker_setup,
            initargs=(PAIRED_CACHE,),
        ) as pool:
            pending = [pool.submit(runner.one, ROOT, cfg, j) for j in tasks]
            try:
                for task in as_completed(pending):
                    results.append(task.result())
                    progress()
            except BaseException:
                for task in pending:
                    task.cancel()
                raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cfg = settings()
    tasks = [j for j in jobs(cfg) if not anchor(j[1], j[3])]
    print(
        len(tasks),
        "fresh CPU fits,",
        len(jobs(cfg)) - len(tasks),
        "historical control scores",
        flush=True,
    )
    spec = preflight(cfg)
    print("Verified", len(spec["cells"]), "matched cells", digest(spec), flush=True)
    if args.execute:
        execute(cfg, spec, tasks, args.workers)
