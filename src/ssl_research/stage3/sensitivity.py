"""Post-pilot diagnostic of the epoch cap. Does not alter the original comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from .audit import WORK
from .protocol import ARMS, FOLDS, load_samples, read_config
from .train import table, trial


def run(job):
    fold, arm, extended = job
    config = read_config()
    config["training"]["epochs"] = 240
    target = WORK / "duration" / f"control-fold{fold}"
    if extended:
        config["training"].update(min_epochs=120, patience=60)
        target = WORK / "patience" / f"{arm}-fold{fold}"
    return trial(load_samples(), target, config, config["design"]["pilot_seed"], 1200, fold, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longer-patience", action="store_true")
    extended = parser.parse_args().longer_patience
    groups = (*ARMS, "A") if extended else ("C",)
    directory = WORK / ("patience" if extended else "duration")
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        results = []
        for r in pool.map(run, [(f, a, extended) for a in groups for f in FOLDS]):
            results.append(r)
            table(
                directory / "summary.csv",
                [{k: v for k, v in x.items() if k != "files"} for x in results],
            )
            print(r["group"], r["fold"], r["best_epoch"], r["mean_m"], flush=True)
