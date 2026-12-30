"""Aggregate and audit the pilot. No model training or access to final test predictions."""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from ..runs import write_json
from .audit import WORK, require
from .evaluation import ALL, collect, pilot_metrics, read, select
from .protocol import load_samples


def report(root=WORK / "pilot", out=WORK / "report"):
    torch.set_num_threads(1)
    cfg = read(root / "study.json")["settings"]
    seed = cfg["design"]["pilot_seed"]
    threshold = cfg["design"]["threshold_m"]
    data = load_samples()
    runs, pred, hist = collect(root, data, [seed])
    metrics = pilot_metrics(pred)
    out.mkdir(exist_ok=True, parents=True)
    runs["gap_m"] = runs.mean_m - runs.train_m
    runs["seconds_per_step"] = runs.seconds / runs.steps
    for name, df in (
        ("runs", runs),
        ("predictions", pred),
        ("history", hist),
        ("validation", metrics),
    ):
        df.to_csv(out / (name + ".csv"), index=False)
    crossing = pd.DataFrame(select(metrics, threshold, ALL))
    crossing.to_csv(out / "label_efficiency.csv", index=False)
    tail = pred.groupby(["group", "budget"]).error_m.agg(
        n="size",
        q90_m=lambda x: x.quantile(0.90),
        q95_m=lambda x: x.quantile(0.95),
        q99_m=lambda x: x.quantile(0.99),
        over_one_m=lambda x: (x > 1.0).sum(),
    )
    tail.to_csv(out / "large_errors.csv")
    summary = runs.groupby("group").agg(
        mean_run_s=("seconds", "mean"),
        total_worker_s=("seconds", "sum"),
        mean_steps=("steps", "mean"),
        mean_epochs=("epochs", "mean"),
        peak_mib=("peak_mib", "max"),
        bytes=("bytes", "sum"),
    )
    summary["relative_time"] = summary.total_worker_s / summary.loc["C", "total_worker_s"]
    summary.to_csv(out / "computing.csv")
    times = runs.groupby(["group", "budget"])[
        ["seconds", "steps", "best_epoch", "epochs", "train_m", "mean_m", "gap_m"]
    ].mean()
    times.to_csv(out / "by_budget.csv")
    primary = runs[runs.group != "A"]
    phases = [read(root / f"{s}.json") for s in ("control", "comparison")]
    require(all(p["finished"] for p in phases), "Incomplete pilot")
    # A resumed phase's wall clock excludes earlier sessions. Never extrapolate it as complete.
    resumed = any(p.get("cached", 0) > 0 for p in phases)
    seconds = None if resumed else sum(p["wall_seconds"] for p in phases)
    factors = len(cfg["design"]["formal_seeds"])
    costs = dict(
        worker_seconds=float(primary.seconds.sum()),
        measured_wall_s=seconds,
        workers=[p["workers"] for p in phases],
        five_seed_wall_s=None if resumed else seconds * factors,
        ideal_three_worker_s=float(primary.seconds.sum()) * factors / 3,
        extrapolation="worker time only" if resumed else "complete wall clock",
        five_seed_worker_s=float(primary.seconds.sum()) * factors,
        max_process_mib=float(primary.peak_mib.max()),
        primary_bytes=int(primary.bytes.sum()),
        five_seed_bytes=int(primary.bytes.sum()) * factors,
        pilot_trials=len(primary),
        matched_checks=len(runs),
        matched_cells=len(runs) // len(ALL),
        unique_development_labels=int(pred.recording_id.nunique()),
        benchmark_config={"seed": seed, "threshold_m": threshold, "coefficients": cfg["physics"]},
    )
    write_json(out / "summary.json", costs)
    probes = pd.read_csv(root / "probes.csv").groupby("group").mean(numeric_only=True)
    probes.to_csv(out / "memorization.csv")
    shuffled = pd.read_csv(root / "shuffled.csv").groupby("budget").mean_m.mean()
    shuffled.to_csv(out / "shuffled.csv")
    transfer = pd.read_csv(WORK / "transfer/summary.csv")
    require(
        len(transfer) == 30 and transfer.groupby("fold").initial.nunique().max() == 1,
        "Room swap is incomplete or unmatched",
    )
    transfer.groupby("group")[["familiar_m", "unseen_m"]].mean().to_csv(out / "transfer.csv")
    # A difference in paired validation loss does not constitute label reduction.
    pair = pred.pivot(
        index=["budget", "recording_id", "upload", "fold"], columns="group", values="error_m"
    )
    contrasts = pd.DataFrame(
        {
            "E4_minus_E3": pair.E4 - pair.E3,
            "E3_minus_A": pair.E3 - pair.A,
            "E1_minus_C": pair.E1 - pair.C,
            "E2_minus_C": pair.E2 - pair.C,
            "E3_minus_C": pair.E3 - pair.C,
            "E4_minus_C": pair.E4 - pair.C,
        }
    )
    contrasts.groupby(level="budget").mean().to_csv(out / "contrasts.csv")
    print(metrics.pivot(index="budget", columns="group", values="mean_m").round(5).to_string())
    print(costs)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    from .plots import figures

    figures(
        out, metrics, hist, pred, runs, transfer, summary, probes, threshold, shuffled, crossing
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORK / "pilot")
    parser.add_argument("--output", type=Path, default=WORK / "report")
    args = parser.parse_args()
    report(args.root, args.output)
