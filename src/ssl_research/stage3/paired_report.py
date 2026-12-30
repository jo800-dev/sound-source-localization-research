"""Summarize saved development predictions. No training, refitting or test-set access."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..runs import write_json
from .audit import require
from .confirmation import select_formal
from .evaluation import collect
from .paired_checks import ROOT, STUDY, check_completed, read
from .protocol import ARMS, PAIRED_CACHE, digest, load_samples
from .train import stats


def audit_comparisons(runs, data):
    """Report separation from actual trial IDs, after collect verified every epoch's order."""
    indexed = {r["id"]: r for r in data.rows}
    ledger = []
    for (seed, n, fold), trials in runs.groupby(["seed", "budget", "fold"]):
        specs = [read(Path(p) / "spec.json") for p in trials.path]
        require(len(specs) == 5 and set(trials.group) == set(ARMS), "Incomplete comparison")
        for field in ("fit_ids", "valid_ids", "initial_sha256", "initial_seed"):
            require(all(s[field] == specs[0][field] for s in specs), f"Unmatched {field}")
        fit = {name: indexed[name] for name in specs[0]["fit_ids"]}
        valid = {name: indexed[name] for name in specs[0]["valid_ids"]}
        row = dict(
            seed=seed,
            budget=n,
            fold=fold,
            models=len(specs),
            fit_positions=len(fit),
            validation_positions=len(valid),
            shared_positions=len(fit.keys() & valid.keys()),
            distinct_starting_states=trials.initial_sha256.nunique(),
            distinct_fitted_states=trials.final_sha256.nunique(),
            matched_epochs=trials.epochs.min(),
        )
        for field in ("clip", "upload"):
            a, b = ({r[field] for r in part.values()} for part in (fit, valid))
            row["fit_" + field + "s"] = len(a)
            row["validation_" + field + "s"] = len(b)
            row["shared_" + field + "s"] = len(a & b)
        require(
            len(fit) == 2 * n // 3 == 2 * row["fit_clips"]
            and len(valid) == n // 3 == 2 * row["validation_clips"]
            and not any((row["shared_positions"], row["shared_clips"], row["shared_uploads"])),
            "Overlapping validation data or incomplete pair",
        )
        ledger.append(row)
    require(len(ledger) == 105, "Invalid comparison count")
    return pd.DataFrame(ledger)


def motion(rows, data):
    """Compare the two validation predictions for each held-out development sound."""
    lookup = {r["id"]: r["clip"] for r in data.rows}
    work = rows.assign(clip=rows.recording_id.map(lookup))
    require(work["clip"].notna().all(), "Unknown clip")
    first = work[work["clip"] == work.recording_id]
    second = work[work["clip"] != work.recording_id]
    keys = ["seed", "budget", "fold", "group", "upload", "clip"]
    pairs = first.merge(second, on=keys, validate="one_to_one", suffixes=("_a", "_b"))
    require(len(pairs) * 2 == len(rows), "Unpaired validation prediction")

    def points(prefix, suffix):
        return pairs[[prefix + a + suffix for a in "xyz"]].to_numpy()

    a, b = points("", "_a"), points("", "_b")
    p, q = points("p", "_a"), points("p", "_b")

    def norm(x):
        return np.linalg.norm(x, axis=1)

    return pairs[keys].assign(
        distance_m=norm(b - a),
        predicted_distance_m=norm(q - p),
        displacement_error_m=norm((q - p) - (b - a)),
        second_position_error_m=norm(q - b),
        reused_first_prediction_error_m=norm(p - b),
    )


def summarize(out, runs, pred, data, decision):
    counts = pred.groupby(["group", "seed", "budget"]).size().reset_index(name="count")
    require(
        (counts.budget == counts["count"]).all() and len(counts) == 175, "Incomplete validation"
    )
    require(len(pred) == 189000, "Unexpected prediction count")
    audit_comparisons(runs, data).to_csv(out / "fairness.csv", index=False)
    pred.to_csv(out / "predictions.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)
    moves = motion(pred, data)
    moves.groupby(["group", "budget"]).mean(numeric_only=True).drop(
        columns=["seed", "fold"]
    ).to_csv(out / "motion.csv")
    seeds = pd.read_csv(STUDY / "seed_means.csv")
    by_seed = seeds.pivot(index=["seed", "budget"], columns="group", values="mean_m")
    differences = by_seed.sub(by_seed["C"], axis=0)
    differences["E4_minus_E3"] = by_seed["E4"] - by_seed["E3"]
    differences.to_csv(out / "paired_differences_m.csv")
    metrics = []
    for (group, n), v in pred.groupby(["group", "budget"]):
        trials = runs[(runs.group == group) & (runs.budget == n)]
        require(len(trials) == 15, "Expected 15 runs per group and budget")
        error = v.error_m
        cell = by_seed.xs(n, level="budget")[group]
        paired = differences.xs(n, level="budget")[group]
        require(np.isclose(error.mean(), cell.mean()), "Unexpected seed weighting")
        metrics.append(
            dict(
                group=group,
                budget=n,
                clips=n // 2,
                **stats(error),
                seed_sd_m=cell.std(),
                seed_min_m=cell.min(),
                seed_max_m=cell.max(),
                delta_to_C_m=paired.mean(),
                seeds_better_than_C=int((paired < 0).sum()),
                q90_m=error.quantile(0.90),
                q95_m=error.quantile(0.95),
                q99_m=error.quantile(0.99),
                over_one_m=int((error > 1.0).sum()),
                fit_m=trials.train_m.mean(),
                gap_m=trials.mean_m.mean() - trials.train_m.mean(),
                mean_epochs=trials.epochs.mean(),
                total_worker_s=trials.seconds.sum(),
            )
        )
    frame = pd.DataFrame(metrics)
    frame.to_csv(out / "validation.csv", index=False)
    pd.DataFrame(decision["selection"]).to_csv(out / "label_efficiency.csv", index=False)
    summary = dict(
        selection_sha256=digest(decision),
        completed=len(runs),
        comparisons=runs.initial_sha256.nunique(),
        validation_predictions=len(pred),
        unique_recordings=pred.recording_id.nunique(),
        uploads=pred.upload.nunique(),
        distinct_clips=moves["clip"].nunique(),
        worker_hours=runs.seconds.sum() / 3600,
        peak_worker_mib=float(runs.peak_mib.max()),
        optimizer_steps=int(runs.steps.sum()),
        test_recordings_used=0,
        refits=0,
    )
    write_json(out / "summary.json", summary)
    print(frame.pivot(index="budget", columns="group", values="mean_m").round(5).to_string())
    print(summary)
    return frame


def main():
    torch.set_num_threads(1)
    state = read(STUDY / "formal.json")
    require(state["finished"] and state["completed"] == 525, "Incomplete study")
    data = load_samples(PAIRED_CACHE)
    cfg = read(STUDY / "study.json")["settings"]
    runs, pred, hist = collect(STUDY, data, cfg["design"]["formal_seeds"], ARMS)
    check_completed(runs)
    # Preserve and inspect an existing decision even after a version change.
    if (STUDY / "selection.json").exists():
        decision = read(STUDY / "selection.json")
        require(
            decision["validated_runs"] == sorted(runs.id.tolist())
            and decision["input_sha256"] == data.fingerprint
            and decision["config"] == cfg,
            "Different frozen study",
        )
        summary = ROOT / "validation" / "summary.json"
        if summary.exists():
            require(read(summary)["selection_sha256"] == digest(decision), "Decision changed")
    else:
        decision = select_formal(STUDY)
    out = ROOT / "validation"
    out.mkdir(exist_ok=True)
    frame = summarize(out, runs, pred, data, decision)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    from .paired_plots import plots

    plots(out, frame, hist, cfg["design"]["threshold_m"])


if __name__ == "__main__":
    main()
