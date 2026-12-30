"""Prospective, post-review analysis. No execution on the pilot or automatic test loading."""

import numpy as np
import pandas as pd

from ..runs import write_json
from .audit import require
from .evaluation import collect, confirm_pair, read, select
from .protocol import ARMS, BUDGETS, cache_for, digest, load_samples, split_for
from .train import engine, trial


def select_formal(root):
    """Freeze all 525 validation outcomes before any refit or independent test access."""
    study = read(root / "study.json")
    require(study["engine"] == engine(), "Formal training code or environment changed")
    config = study["settings"]
    seeds = config["design"]["formal_seeds"]
    budgets = tuple(config["design"]["budgets"])
    data = load_samples() if budgets == BUDGETS else load_samples(cache_for(config))
    runs, pred, _ = collect(root, data, seeds, ARMS)
    require(len(runs) == 525 and len(seeds) == 5, "Incomplete formal comparison")
    # Average per seed first. Validation fractions within each budget are identical.
    cells = pred.groupby(["group", "seed", "budget"], as_index=False).agg(
        mean_m=("error_m", "mean")
    )
    grid = cells.groupby(["group", "budget"], as_index=False).agg(
        mean_m=("mean_m", "mean"), seed_sd_m=("mean_m", "std")
    )
    selected = select(grid, config["design"]["threshold_m"], budgets=budgets)
    refits = []
    for row in selected:
        group = row["group"]
        budget = row["min_budget"]
        # In addition, reserve the same maximum budget for room transfer comparisons.
        for n in sorted({budgets[-1], budget} - {None}):
            for seed in seeds:
                splits = runs[(runs.group == group) & (runs.budget == n) & (runs.seed == seed)]
                split = split_for(data.rows, seed, n, 0)
                refits.append(
                    dict(
                        group=group,
                        budget=n,
                        seed=seed,
                        epochs=int(splits.best_epoch.median()),
                        ids=[data.rows[i]["id"] for i in split.fit],
                    )
                )
    decision = dict(
        config=config,
        validated_runs=sorted(runs.id.tolist()),
        selection=selected,
        refits=refits,
        input_sha256=data.fingerprint,
    )
    path = root / "selection.json"
    if path.exists():
        require(read(path) == decision, "A different selection is already locked")
    else:
        write_json(path, decision)
    cells.to_csv(root / "seed_means.csv", index=False)
    per_seed = [
        dict(seed=s, **row)
        for s in seeds
        for row in select(
            cells.loc[cells.seed == s], config["design"]["threshold_m"], budgets=budgets
        )
    ]
    pd.DataFrame(per_seed).to_csv(root / "seed_crossings.csv", index=False)
    grid.to_csv(root / "validation_grid.csv", index=False)
    return decision


def refit_selected(root, selection_hash):
    """Explicit use after review only. No checkpoint from cross-validation can initialize a refit."""
    decision = select_formal(root)
    require(digest(decision) == selection_hash, "Expected a frozen selection digest")
    data = load_samples(cache_for(decision["config"]))
    for spec in decision["refits"]:
        g, n, s = spec["group"], spec["budget"], spec["seed"]
        folder = root / "refits" / f"{g}-{n}-{s}"
        trial(data, folder, decision["config"], s, n, 0, g, refit_epochs=spec["epochs"])


def paired_bounds(errors, uploads, *, repetitions=10000, seed=563):
    """Resample crossed seeds and source uploads together, conditions fixed.

    errors[seed,recording,arm] contains matched, finite, nonnegative test distances.
    For the primary endpoint all arms share the same independent familiar-room bank.
    """
    errors = np.asarray(errors, dtype=float)
    require(
        errors.ndim == 3
        and errors.shape[0] >= 2
        and errors.shape[1] == len(uploads)
        and errors.shape[2] >= 1
        and np.isfinite(errors).all()
        and errors.min() >= 0,
        "Unmatched or invalid test errors",
    )
    rng = np.random.default_rng(seed)
    nseeds, _, narm = errors.shape
    ids, inv = np.unique(uploads, return_inverse=True)
    require(len(ids) > 1, "At least two independent uploads required")
    totals = np.zeros((nseeds, len(ids), narm))
    for i, block in enumerate(errors):
        np.add.at(totals[i], inv, block)
    size = np.bincount(inv)
    draws = np.empty((repetitions, narm))
    for start in range(0, repetitions, 64):
        b = min(repetitions - start, 64)
        init = rng.integers(0, nseeds, size=(b, nseeds))
        files = rng.integers(0, len(ids), size=(b, len(ids)))
        by_file = totals[init].mean(axis=1)
        draws[start : start + b] = (
            by_file[np.arange(b)[:, None], files].sum(1) / size[files].sum(1)[:, None]
        )
    return draws


def score_locked(decision, errors, *, expected_uploads, repetitions=10000):
    """Accept a table for the preselected budgets from an independently sealed corpus.

    expected_uploads maps every sealed recording ID to its original upload ID.
    Eligibility and the independence of the new room bank must be audited externally.
    The simultaneous family reserves five target bounds and four equivalence tests.
    """
    cfg = decision["config"]["design"]
    budgets = {r["group"]: r["min_budget"] for r in decision["selection"]}
    require(
        len(decision["selection"]) == len(ARMS)
        and set(budgets) == set(ARMS)
        and all(b is None or b in cfg["budgets"] for b in budgets.values()),
        "Expected the five locked groups and valid budgets",
    )
    result = {
        g: {
            "validation_budget": budgets[g],
            "status": "no validation crossing",
            "reduction_pct": None,
        }
        for g in ARMS
    }
    eligible = [g for g in ARMS if budgets[g] is not None]
    if not eligible:
        return result
    require(
        not errors[["group", "seed", "recording_id", "upload", "budget", "error_m"]]
        .isna()
        .any()
        .any(),
        "Missing test values",
    )
    require(
        set(errors.group) == set(eligible)
        and set(errors.seed) == set(cfg["formal_seeds"])
        and errors.split.eq("test").all(),
        "Expected the matched primary test bank",
    )
    require(errors.groupby("recording_id").upload.nunique().eq(1).all(), "Upload ID changed")
    require(
        dict(zip(errors.recording_id, errors.upload, strict=True)) == expected_uploads,
        "Test IDs differ from the sealed manifest",
    )
    require(
        all(budgets[g] == b for g, b in zip(errors.group, errors.budget, strict=True)),
        "Budget was not locked",
    )
    wide = errors.pivot(
        index=["seed", "recording_id", "upload"], columns="group", values="error_m"
    )[eligible]
    require(not wide.isna().any().any(), "Missing paired test prediction")
    blocks = [g.droplevel("seed") for _, g in wide.groupby(level="seed")]
    require(all(b.index.equals(blocks[0].index) for b in blocks), "Test IDs differ by seed")
    tensor = np.stack([b.to_numpy() for b in blocks])
    draws = paired_bounds(
        tensor, blocks[0].index.get_level_values("upload"), repetitions=repetitions
    )
    # Bonferroni allocation across five single-sided tests and four two-one-sided tests.
    alpha = 0.05 / 9
    upper = np.quantile(draws, 1 - alpha, axis=0)
    for k, g in enumerate(eligible):
        result[g].update(
            mean_m=float(tensor[:, :, k].mean()),
            upper_m=float(upper[k]),
            status="target confirmed" if upper[k] <= cfg["threshold_m"] else "target unconfirmed",
        )
        if g == "C":
            continue
        if "C" not in eligible:
            result[g]["status"] = "control did not cross on validation"
            continue
        ci = np.quantile(draws[:, k] - draws[:, 0], [alpha, 1 - alpha])
        state, reduction = confirm_pair(
            budgets["C"],
            budgets[g],
            upper[0],
            upper[k],
            ci,
            cfg["threshold_m"],
            cfg["margin_m"],
            budgets=cfg["budgets"],
        )
        result[g].update(status=state, reduction_pct=reduction, difference_ci_m=ci.tolist())
    return result


def export_confirmation(root, errors, *, selection_hash, expected_uploads, manifest_hash):
    """Export only a reviewed, complete comparison against a predeclared primary manifest."""
    decision = read(root / "selection.json")
    require(digest(decision) == selection_hash, "Selection digest changed")
    require(digest(expected_uploads) == manifest_hash, "Test manifest digest changed")
    results = score_locked(decision, errors, expected_uploads=expected_uploads)
    out = root / "confirmation"
    out.mkdir(exist_ok=False)
    write_json(
        out / "results.json",
        dict(selection_hash=selection_hash, manifest_hash=manifest_hash, results=results),
    )
    pd.DataFrame.from_dict(results, orient="index").to_csv(out / "results.csv", index_label="group")
    from .plots import confirmation_figure

    confirmation_figure(out, results)
