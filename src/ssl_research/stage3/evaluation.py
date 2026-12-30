"""Paired, source-clustered summaries. No test-set access and no automatic choice of target."""

import json

import numpy as np
import pandas as pd

from ..runs import sha256
from .audit import require
from .protocol import ARMS, BUDGETS, FOLDS, budgets_for, digest, split_for
from .runner import job_path
from .train import epoch_order, stats

ALL = (*ARMS, "A")


def read(path):
    return json.loads(path.read_text())


def collect(root, data, seeds, groups=ALL):
    """Check every matched ID, prefix of batch orders, checkpoint and score before pooling."""
    study = read(root / "study.json")
    require(study["cache"] == data.fingerprint, "Wrong cache")
    budgets = budgets_for(data.rows)
    require(tuple(study["settings"]["design"]["budgets"]) == budgets, "Budget / cache mismatch")
    summaries = []
    predictions = []
    histories = []
    for seed in seeds:
        last = set()
        for budget in budgets:
            valid_ids = set()
            for fold in FOLDS:
                split = split_for(data.rows, seed, budget, fold)
                fit = [data.rows[i]["id"] for i in split.fit]
                valid = [data.rows[i]["id"] for i in split.valid]
                require(not valid_ids.intersection(valid), "Validation IDs overlap")
                valid_ids.update(valid)
                initial = set()
                orders = [
                    digest(epoch_order(split, e).tolist())
                    for e in range(1, study["settings"]["training"]["epochs"] + 1)
                ]
                for arm in groups:
                    run = job_path(root, (seed, budget, fold, arm, False))
                    spec = read(run / "spec.json")
                    r = read(run / "result.json")
                    key = spec.pop("id")
                    require(
                        key == digest(spec) == r["id"]
                        and spec["engine"] == study["engine"]
                        and spec["config"] == study["settings"]
                        and spec["cache"] == study["cache"],
                        f"Invalid trial identity {run}",
                    )
                    for k, v in dict(
                        seed=seed, budget=budget, fold=fold, group=arm, shuffle=False
                    ).items():
                        require(r[k] == spec[k] == v, f"Trial mismatch {run}")
                    require(spec["fit_ids"] == fit and spec["valid_ids"] == valid, "Unmatched IDs")
                    require(
                        set(r["files"]) == {"predictions.csv", "history.csv", "epoch.pt"}
                        and all(sha256(run / k) == v for k, v in r["files"].items()),
                        "Changed result",
                    )
                    initial.add(spec["initial_sha256"])
                    require(
                        spec["initial_sha256"] == r["initial_sha256"]
                        and spec["initial_seed"] == split.rng("initial")
                        and spec["refit_epochs"] is None
                        and spec["directory"] == str(run.resolve()),
                        "Checkpoint or initialization mismatch",
                    )
                    h = pd.read_csv(run / "history.csv")
                    require(h.order.tolist() == orders[: r["epochs"]], "Unmatched batch order")
                    require(
                        np.isclose(h.val_m.iloc[r["best_epoch"] - 1], r["mean_m"], atol=1e-6),
                        "Wrong best epoch",
                    )
                    pred = pd.read_csv(run / "predictions.csv")
                    require(
                        pred.recording_id.tolist() == valid
                        and pred.upload.tolist() == [data.rows[i]["upload"] for i in split.valid],
                        "Wrong predictions",
                    )
                    true = pred[["x", "y", "z"]].to_numpy()
                    require(
                        np.allclose(true, data.labels[list(split.valid)].numpy()),
                        "Reference changed",
                    )
                    errors = np.linalg.norm(pred[["px", "py", "pz"]].to_numpy() - true, axis=1)
                    require(
                        np.allclose(errors, pred.error_m, atol=1e-6)
                        and np.isclose(errors.mean(), r["mean_m"]),
                        "Inconsistent errors",
                    )
                    fields = dict(seed=seed, budget=budget, fold=fold, group=arm)
                    predictions.append(pred.assign(**fields))
                    histories.append(h.assign(**fields))
                    summaries.append(
                        {
                            **{k: v for k, v in r.items() if k != "files"},
                            "path": str(run),
                            "n_fit": len(fit),
                            "n_fit_uploads": len({data.rows[i]["upload"] for i in split.fit}),
                            "bytes": sum(p.stat().st_size for p in run.iterdir() if p.is_file()),
                        }
                    )
                require(len(initial) == 1, "Unmatched initial weights")
            require(last < valid_ids and len(valid_ids) == budget, "Broken nesting")
            last = valid_ids
    return (
        pd.DataFrame(summaries),
        pd.concat(predictions, ignore_index=True),
        pd.concat(histories, ignore_index=True),
    )


def cluster_means(values, clusters, strata, rng, repetitions):
    """Resample whole uploads within each fixed block, jointly for all paired columns."""
    values = np.asarray(values, dtype=float)
    total = np.zeros((repetitions, values.shape[1]))
    counts = np.zeros((repetitions, 1))
    require(
        len(values) == len(clusters) == len(strata) and np.isfinite(values).all(), "Invalid scores"
    )
    for s in np.unique(strata):
        keep = np.asarray(strata) == s
        _, idx = np.unique(np.asarray(clusters)[keep], return_inverse=True)
        n = idx.max() + 1
        sums = np.zeros((n, values.shape[1]))
        np.add.at(sums, idx, values[keep])
        sizes = np.bincount(idx)
        for start in range(0, repetitions, 128):
            end = min(start + 128, repetitions)
            draws = rng.integers(0, n, size=(end - start, n))
            total[start:end] += sums[draws].sum(axis=1)
            counts[start:end, 0] += sizes[draws].sum(axis=1)
    return total / counts


def pilot_metrics(predictions, groups=ALL, repetitions=3000):
    """Conditional intervals with one seed. Never treat fold means or microphone pairs as iid."""
    require(predictions.seed.nunique() == 1, "Only single-seed pilot intervals here")
    rng = np.random.default_rng(6207)
    results = []
    for budget, part in predictions.groupby("budget"):
        wide = part.pivot(
            index=["fold", "recording_id", "upload"], columns="group", values="error_m"
        )[list(groups)]
        require(len(wide) == budget and not wide.isna().any().any(), "Missing pairs")
        sims = cluster_means(
            wide.to_numpy(),
            wide.index.get_level_values("upload"),
            wide.index.get_level_values("fold"),
            rng,
            repetitions,
        )
        for k, g in enumerate(groups):
            diff = wide[g] - wide.C
            low, high = np.quantile(sims[:, k], [0.025, 0.975])
            paired = sims[:, k] - sims[:, groups.index("C")]
            lo, hi = np.quantile(paired, [0.025, 0.975])
            results.append(
                dict(
                    group=g,
                    budget=budget,
                    **stats(wide[g]),
                    low=low,
                    high=high,
                    delta_m=diff.mean(),
                    delta_low=lo,
                    delta_high=hi,
                    uploads=wide.index.get_level_values("upload").nunique(),
                )
            )
    return pd.DataFrame(results)


def select(metrics, threshold, groups=ARMS, *, budgets=BUDGETS):
    """A validation grid crossing alone never establishes savings."""
    rows = []
    for arm in groups:
        part = metrics.loc[metrics.group == arm].sort_values("budget")
        require(tuple(part.budget) == tuple(budgets), "Incomplete grid")
        eligible = part.loc[part.mean_m <= threshold]
        rows.append(
            dict(
                group=arm,
                threshold_m=threshold,
                min_budget=int(eligible.budget.iloc[0]) if len(eligible) else None,
                status="validation crossing only" if len(eligible) else "not reached",
                confirmed_reduction_pct=None,
            )
        )
    return rows


def confirm_pair(
    control_budget,
    arm_budget,
    control_upper,
    arm_upper,
    diff_ci,
    threshold,
    margin,
    *,
    budgets=BUDGETS,
):
    """Use only on a locked independent confirmation with simultaneous bounds."""
    if control_budget is None or arm_budget is None:
        return "no validation crossing", None
    lo, hi = diff_ci
    require(
        control_budget in budgets
        and arm_budget in budgets
        and 0 < margin < threshold
        and min(control_upper, arm_upper) >= 0
        and np.isfinite([lo, hi, control_upper, arm_upper]).all()
        and lo <= hi,
        "Invalid confirmation",
    )
    if max(control_upper, arm_upper) > threshold:
        return "target unconfirmed", None
    if lo <= -margin or hi >= margin:
        return "equivalence unconfirmed", None
    return "confirmed", 100 * (control_budget - arm_budget) / control_budget
