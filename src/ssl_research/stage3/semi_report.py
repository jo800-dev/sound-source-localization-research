"""Audit existing development predictions only. Never fit a model or access test data."""

import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..runs import sha256, write_json
from . import runner, semiloss
from .audit import require
from .paired_checks import STUDY, read
from .protocol import PAIRED_CACHE, digest, load_samples, split_for
from .semi_run import ROOT, anchor, jobs, preflight, settings
from .train import epoch_order, table

OUT = ROOT / "validation"


def confidence_summary(transition):
    """One count per physical pair per recording, independent of the training sampler."""
    with np.load(PAIRED_CACHE / "observations.npz", allow_pickle=False) as source:
        d = source["delays"] * semiloss.SPEED_M_S
    b = semiloss.INCIDENCE.numpy()
    residual = d - (d @ b / 8) @ b.T
    weight = 1 / (1 + (residual / transition) ** 2)
    return dict(
        pairs=int(weight.size),
        median_weight=float(np.median(weight)),
        pairs_below_half=int((weight < 0.5).sum()),
        pairs_below_tenth=int((weight < 0.1).sum()),
        recordings_with_any_below_half=int((weight.min(axis=1) < 0.5).sum()),
    )


def records(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def verify_trial(job, study, cell, orders, data, split):
    seed, n, fold, arm, _ = job
    folder = runner.job_path(STUDY if anchor(n, arm) else ROOT, job)
    require(not (folder / "errors.log").exists(), f"Review error log at {folder}")
    spec = read(folder / "spec.json")
    result = read(folder / "result.json")
    identity = spec.pop("id")
    require(identity == digest(spec) == result["id"], f"Identity mismatch at {folder}")
    if anchor(n, arm):
        require(identity == cell["anchor"], "Wrong historical control")
    for row in (spec, result):
        require(
            tuple(row[k] for k in ("seed", "budget", "fold", "group", "shuffle")) == job
            and row["initial_sha256"] == cell["initial"],
            "Unmatched trial",
        )
    require(
        spec["config"] == study["settings"]
        and spec["engine"] == study["engine"]
        and spec["cache"] == study["cache"]
        and spec["refit_epochs"] is None,
        "Training conditions changed",
    )
    masked = arm in ("U", "ST")
    require(
        digest(spec["fit_ids"]) == cell["fit"]
        and digest(spec["valid_ids"]) == cell["validation"]
        and digest(spec.get("unlabeled_ids", [])) == (cell["pool"] if masked else digest([])),
        "Incorrect recordings",
    )
    require(
        set(result["files"]) == {"epoch.pt", "predictions.csv", "history.csv"}
        and all(sha256(folder / name) == value for name, value in result["files"].items()),
        f"Artifact mismatch at {folder}",
    )
    history = records(folder / "history.csv")
    require(len(history) == result["epochs"] and len(history) <= len(orders), "Missing epochs")
    if masked:
        require(len(history) * len(split.fit) >= cell["n_unlabeled"], "Partial pool exposure")
    opt = spec["config"]["training"]
    best, best_value = 0, float("inf")
    for e, h in enumerate(history, 1):
        a, b = orders[e - 1]
        require(
            int(h["epoch"]) == e
            and h["order"] == a
            and h.get("unlabeled_order") == (b if masked else None),
            "Sampling drift",
        )
        value = float(h["val_m"])
        if value < best_value - opt["min_delta_m"]:
            best, best_value = e, value
        stop = e == opt["epochs"] or (e >= opt["min_epochs"] and e - best >= opt["patience"])
        require(stop == (e == len(history)), "Inconsistent stopping")
    require(result["best_epoch"] == best, "Wrong checkpoint")
    pred = records(folder / "predictions.csv")
    require(
        [r["recording_id"] for r in pred] == spec["valid_ids"]
        and len(pred) == result["n"] == len(split.valid)
        and [r["upload"] for r in pred] == [str(data.rows[i]["upload"]) for i in split.valid],
        "Validation set mismatch",
    )
    points = np.array([[float(row[k]) for k in ("x", "y", "z", "px", "py", "pz")] for row in pred])
    require(np.array_equal(points[:, :3], data.labels[list(split.valid)].numpy()), "Wrong labels")
    distances = np.linalg.norm(points[:, :3] - points[:, 3:], axis=1)
    require(
        np.isfinite(distances).all()
        and np.allclose(distances, [float(r["error_m"]) for r in pred], rtol=1e-6, atol=1e-7)
        and abs(distances.mean() - result["mean_m"]) < 1e-6
        and abs(best_value - result["mean_m"]) < 1e-6,
        "Incorrect distances",
    )
    return result, distances


def sampling(split, cell, epochs):
    size = cell["n_unlabeled"]
    return [
        (
            digest(epoch_order(split, e).tolist()),
            digest(semiloss.stream(split, size, e).tolist()) if size else None,
        )
        for e in range(1, epochs + 1)
    ]


def audit(cfg, frozen):
    prior = read(STUDY / "study.json")
    data = load_samples(PAIRED_CACHE)
    unique = defaultdict(set)
    errors = defaultdict(list)
    runs = []
    panel = {}
    previous = None
    for job in jobs(cfg):
        s, n, f, g, _ = job
        cell = frozen["cells"][f"{s}-{n}-{f}"]
        if previous != job[:3]:
            previous = job[:3]
            split = split_for(data.rows, s, n, f)
            if n == 480:
                panel[s, f] = split.valid
            if n >= 480:
                require(split.valid[:160] == panel[s, f], "Validation prefix changed")
            orders = sampling(split, cell, cfg["training"]["epochs"])
            unique[n].update(split.valid)
        source = prior if anchor(n, g) else frozen
        result, distances = verify_trial(job, source, cell, orders, data, split)
        errors[s, n, g].extend(distances)
        runs.append(
            dict(
                seed=s,
                budget=n,
                fold=f,
                group=g,
                historical=anchor(n, g),
                fit=len(split.fit),
                validation=len(split.valid),
                masked=cell["n_unlabeled"] if g in ("ST", "U") else 0,
                **{
                    k: result[k]
                    for k in (
                        "id",
                        "initial_sha256",
                        "final_sha256",
                        "epochs",
                        "best_epoch",
                        "steps",
                        "train_m",
                        "mean_m",
                        "seconds",
                    )
                },
            )
        )
    require(len({r["final_sha256"] for r in runs}) == len(runs), "Duplicate fitted weights")
    require(all(len(v) == n for (_, n, _), v in errors.items()), "Incomplete validation coverage")
    return runs, unique, errors


def summarize(cfg, unique, errors):
    design = cfg["design"]
    seeds = design["formal_seeds"]
    target = design["threshold_m"]
    means = {k: float(np.mean(v)) for k, v in errors.items()}
    per_seed = [
        dict(seed=s, budget=n, group=g, mean_m=v, meets_target=v <= target)
        for (s, n, g), v in means.items()
    ]
    summary, differences, common = [], [], []
    for n in design["budgets"]:
        by_arm = {}
        for g in semiloss.ARMS:
            if (seeds[0], n, g) not in means:
                continue
            values = np.array([means[s, n, g] for s in seeds])
            by_arm[g] = values
            pooled = np.concatenate([errors[s, n, g] for s in seeds])
            if n >= 480:
                # The first 160 positions in each of the three nested validation
                # lists are exactly the same at all budgets from 480 onward.
                fixed = np.array(
                    [np.reshape(errors[s, n, g], (3, -1))[:, :160].mean() for s in seeds]
                )
                common.append(
                    dict(
                        budget=n,
                        group=g,
                        common_positions_per_seed=480,
                        mean_m=fixed.mean(),
                        seed_sd_m=fixed.std(ddof=1),
                    )
                )
            summary.append(
                dict(
                    budget=n,
                    group=g,
                    clips=n // 2,
                    fit=2 * n // 3,
                    validation=n // 3,
                    masked=1600 - 2 * n // 3 if g in ("ST", "U") else 0,
                    distinct_labels_across_seeds=len(unique[n]),
                    mean_m=values.mean(),
                    seed_sd_m=values.std(ddof=1),
                    seeds_at_target=int((values <= target).sum()),
                    median_m=np.median(pooled),
                    p95_m=np.quantile(pooled, 0.95),
                    fraction_within_target=np.mean(pooled <= target),
                )
            )
        for g, comparator in (("T", "C"), ("U", "C"), ("ST", "C"), ("ST", "U"), ("ST", "T")):
            if g in by_arm:
                delta = by_arm[g] - by_arm[comparator]
                differences.append(
                    dict(
                        budget=n,
                        group=g,
                        reference=comparator,
                        mean_difference_m=delta.mean(),
                        seed_wins=int((delta < 0).sum()),
                        **{f"seed_{s}_m": v for s, v in zip(seeds, delta, strict=True)},
                    )
                )
    crossings = []
    for g in semiloss.ARMS:
        for s in ["mean", *seeds]:
            source = summary if s == "mean" else per_seed
            candidates = [r for r in source if r["group"] == g and r.get("seed", "mean") == s]
            hits = [r for r in candidates if r["mean_m"] <= target]
            first = min(hits, key=lambda r: r["budget"]) if hits else None
            crossings.append(
                dict(
                    group=g,
                    seed=s,
                    first_budget=first["budget"] if first else "unreached",
                    mean_m=first["mean_m"] if first else None,
                    largest_eligible_budget=max(r["budget"] for r in candidates),
                )
            )
    return {
        "validation": summary,
        "seed_means": per_seed,
        "paired": differences,
        "crossings": crossings,
        "common_480": common,
    }


def plot(summary, target, out):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1.18, 1]})
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.74, wspace=0.23)
    fig.text(0.07, 0.93, "How many labels reach 20 cm mean error?", fontsize=18, weight="bold")
    styles = {
        "C": ("Supervised", "#2b4365", "o"),
        "T": ("Labeled TDOA", "#cb5712", "s"),
        "U": ("Semi-supervised control", "#864896", "^"),
        "ST": ("Semi-supervised TDOA", "#007867", "D"),
    }
    for g, (name, color, marker) in styles.items():
        rows = [r for r in summary if r["group"] == g]
        for ax in axes:
            ax.plot(
                [r["budget"] for r in rows],
                [100 * r["mean_m"] for r in rows],
                color=color,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
                label=f"{g}   {name}",
            )
    for ax, title in zip(axes, ["All measured budgets", "Detail near the target"], strict=True):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.axhline(100 * target, ls="--", color="#52606b", lw=1.1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_xlabel("Labeled positions including validation", labelpad=8)
    axes[0].set_ylabel("Mean 3D validation error (cm)    ·    lower is better")
    axes[0].set_xticks([30, 480, 960, 1440, 1920, 2400])
    axes[1].set_xlim(450, 1240)
    axes[1].set_xticks([480, 600, 720, 840, 960, 1200])
    visible = [100 * r["mean_m"] for r in summary if 480 <= r["budget"] <= 1200] + [100 * target]
    axes[1].set_ylim(min(visible) - 0.35, max(visible) + 0.35)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.06, 0.90),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.07,
        0.044,
        "Development only   /   Five seeds × three grouped folds. Dashed line at 20 cm. No unlabeled pool at 2,400 labels.",
        fontsize=10,
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"learning_curves.{ext}", dpi=175)
    plt.close(fig)


def main():
    status = read(ROOT / "training.json")
    require(
        status["finished"] and status["completed"] == status["total"] == 885, "Training incomplete"
    )
    cfg = settings()
    frozen = read(ROOT / "study.json")
    require(preflight(cfg) == frozen, "Study has changed")
    runs, unique, errors = audit(cfg, frozen)
    results = summarize(cfg, unique, errors)
    OUT.mkdir(exist_ok=True)
    for name, rows in {"audit": runs, **results}.items():
        table(OUT / f"{name}.csv", rows)
    plot(results["validation"], cfg["design"]["threshold_m"], OUT)
    report = dict(
        confidence=confidence_summary(cfg["semi"]["transition_m"]),
        verified=len(runs),
        historical=sum(r["historical"] for r in runs),
        validation_distances=sum(map(len, errors.values())),
        study=digest(frozen),
        first_crossings=[r for r in results["crossings"] if r["seed"] == "mean"],
    )
    write_json(OUT / "verified.json", report)
    print(report)


if __name__ == "__main__":
    main()
