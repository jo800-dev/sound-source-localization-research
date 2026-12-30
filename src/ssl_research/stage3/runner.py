"""Stage 3 pilot and reviewed CV matrix. No test labels or test predictions."""

import argparse
import fcntl
import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import torch

from ..runs import write_json
from .audit import WORK, require
from .protocol import ARMS, BUDGETS, DEFAULT, FOLDS, cache_for, digest, load_samples, read_config
from .train import engine, table, trial

_DATA = None


def worker_setup(cache):
    global _DATA
    torch.set_num_threads(1)
    _DATA = load_samples(cache)


def job_path(parent, job):
    seed, budget, fold, arm, shuffle = job
    # The duration study ran the endpoint first. Reuse only its exact finished trials.
    if budget == 1200 and not shuffle:
        candidate = parent / f"{arm}-fold{fold}"
        spec = candidate / "spec.json"
        if spec.exists() and json.loads(spec.read_text())["seed"] == seed:
            return candidate
    return parent / f"s{seed}-n{budget:04d}-f{fold}-{arm}{'-shuffled' if shuffle else ''}"


def one(parent, config, job):
    seed, budget, fold, arm, shuffle = job
    return trial(_DATA, job_path(parent, job), config, seed, budget, fold, arm, shuffle=shuffle)


def matrix(config, phase):
    design = config["design"]
    seeds = [design["pilot_seed"]]
    arms = ARMS
    budgets = tuple(design["budgets"])
    require(phase == "formal" or budgets == BUDGETS, "Pilot phases use the original design")
    folds = FOLDS
    if phase == "formal":
        seeds = design["formal_seeds"]
    elif phase == "diagnostic":
        seeds = [2653]
        folds = [1]
        budgets = [60]
    elif phase == "control":
        arms = ["C"]
    elif phase == "comparison":
        arms = ARMS[1:]
    elif phase == "augmentation":
        arms = ["A"]
    elif phase == "shuffled":
        arms = ["C"]
        budgets = [60, 1200]
    else:
        raise ValueError("Unknown phase")
    return [
        (s, n, f, a, phase == "shuffled")
        for s in seeds
        for n in budgets
        for f in folds
        for a in arms
    ]


def store_progress(parent, phase, results, start, workers, total, finished, cached, jobs):
    seconds = perf_counter() - start
    remaining = sum(job[1] for job in jobs) - sum(r["budget"] for r in results)
    processed = sum(r["budget"] for r in results if r["id"] not in cached)
    eta = seconds * remaining / max(processed, 1) if processed else None
    status = dict(
        phase=phase,
        finished=finished,
        workers=workers,
        total=total,
        completed=len(results),
        wall_seconds=seconds,
        updated=datetime.now(UTC).isoformat(),
        cached=len(cached),
        eta_seconds=0.0 if finished else eta,
    )
    write_json(parent / f"{phase}.json", status)
    if results:
        table(
            parent / f"{phase}.csv", [{k: v for k, v in r.items() if k != "files"} for r in results]
        )
        r = results[-1]
        print(
            f"{len(results)}/{total} {phase} {r['group']} {r['budget']} fold {r['fold']} "
            f"{r['mean_m']:.4f} m, {r['seconds']:.1f} s, ETA {round(status['eta_seconds']) if status['eta_seconds'] is not None else 'pending'} s",
            flush=True,
        )


def run_phase(parent, config, phase, workers):
    jobs = matrix(config, phase)
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / "matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = parent / "study.json"
        cache = cache_for(config)
        identity = {
            "settings": config,
            "engine": engine(),
            "cache": load_samples(cache).fingerprint,
        }
        if tuple(config["design"]["budgets"]) != BUDGETS:
            frozen_plan = json.loads((cache.parent / "allocation.json").read_text())
            require(
                frozen_plan["design"] == digest(jobs)
                and frozen_plan["config"] == config
                and frozen_plan["cache"] == identity["cache"]
                and frozen_plan["engine"] == identity["engine"],
                "Paired training differs from its frozen allocation",
            )
        if frozen.exists():
            require(
                json.loads(frozen.read_text()) == identity,
                "Study configuration, input or code changed",
            )
        else:
            write_json(frozen, identity)
            archive = parent / "code"
            archive.mkdir(exist_ok=True)
            for name in identity["engine"]["sources"]:
                src = Path(__file__).parent / name
                if not src.exists():
                    src = src.parent.parent / name
                shutil.copyfile(src, archive / name)
        if phase in ("comparison", "augmentation"):
            baseline = matrix(config, "control")
            require(
                all((job_path(parent, j) / "result.json").is_file() for j in baseline),
                "Run and validate the control first",
            )
        cached = {
            json.loads(p.read_text())["id"]
            for job in jobs
            if (p := job_path(parent, job) / "result.json").is_file()
        }
        if (
            len(cached) == len(jobs)
            and (parent / f"{phase}.json").exists()
            and json.loads((parent / f"{phase}.json").read_text())["finished"]
        ):
            worker_setup(cache)
            for j in jobs:
                one(parent, config, j)
            print("Verified all existing runs. No retraining.")
            return
        start = perf_counter()
        results = []
        store_progress(parent, phase, results, start, workers, len(jobs), False, cached, jobs)

        def record(result):
            results.append(result)
            store_progress(
                parent,
                phase,
                results,
                start,
                workers,
                len(jobs),
                len(results) == len(jobs),
                cached,
                jobs,
            )

        try:
            if workers == 1:
                worker_setup(cache)
                for j in jobs:
                    record(one(parent, config, j))
            else:
                with ProcessPoolExecutor(
                    workers,
                    mp_context=mp.get_context("spawn"),
                    initializer=worker_setup,
                    initargs=(cache,),
                ) as pool:
                    tasks = [pool.submit(one, parent, config, j) for j in jobs]
                    try:
                        for future in as_completed(tasks):
                            record(future.result())
                    except BaseException:
                        for future in tasks:
                            future.cancel()
                        raise
        except BaseException as exc:
            write_json(
                parent / f"{phase}-interruption.json", dict(error=repr(exc), completed=len(results))
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=["diagnostic", "control", "comparison", "augmentation", "shuffled", "formal"],
    )
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--execute-reviewed",
        action="store_true",
        help="Only after researcher approval of the formal protocol",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = read_config(args.config)
    jobs = matrix(config, args.phase)
    print(f"{args.phase}: {len(jobs)} independent runs, design {digest(jobs)[:14]}", flush=True)
    if args.dry_run or (args.phase == "formal" and not args.execute_reviewed):
        print("Design check only. No models fitted.")
        return
    require(args.workers >= 1, "Choose a positive worker count")
    default = WORK / ("formal" if args.phase == "formal" else "pilot")
    if tuple(config["design"]["budgets"]) != BUDGETS:
        default = cache_for(config).parent / "formal"
    target = args.output or default
    run_phase(target, config, args.phase, args.workers)


if __name__ == "__main__":
    main()
