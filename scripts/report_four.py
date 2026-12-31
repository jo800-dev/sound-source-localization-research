"""Recompute pilot development errors and verify pairing before plotting."""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ssl_research.four.data import Development
from ssl_research.four.groups import TERMS, ViewCNN
from ssl_research.four.pilot import OUT, config, digest, identity, jobs, read, result, validate
from ssl_research.four.plan import ROOT
from ssl_research.four_recovery import DRAW, FIRST_OVERFLOW, RECOVERY, provenance
from ssl_research.runs import sha256, write_json
from ssl_research.stage3.audit import require
from ssl_research.stage3.train import checkpoint, state_hash, table


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def collect(spec):
    run = read(OUT / "pilot.json")
    require(run == identity(spec), "Engine or catalog changed")
    catalog = ROOT / "catalog"
    labels = catalog / "labeled/ground_truth.csv"
    require(
        sha256(labels) == read(catalog / "verified.json")["pools"]["labeled"]["files"][labels.name],
        "Ground truth changed",
    )
    truth = {
        r["id"]: np.array([float(r[k]) for k in ("x_m", "y_m", "z_m")], dtype=np.float32)
        for r in rows(labels)
    }
    roles = {f: read(catalog / f"fold{f}.json") for f in (1, 2, 3)}
    pairs = {}
    targets = defaultdict(set)
    scores = defaultdict(list)
    states = set()
    stability = []
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    current = None
    net = ViewCNN()
    for draw, group in jobs(spec):
        recovered = draw == DRAW and group in FIRST_OVERFLOW
        folder = RECOVERY / group if recovered else draw.folder(group)
        setup = read(folder / "setup.json")
        if recovered:
            require(setup == provenance(group), "Recovery input or code mismatch")
        key = digest(setup)
        r = result(folder, key)
        require(
            setup["run"] == digest(run)
            and setup["group"] == group
            and all(setup[k] == r[k] == v for k, v in vars(draw).items()),
            "Unexpected trial",
        )
        require(r["final"] not in states and r["final"] != r["initial"], "Duplicate trained state")
        states.add(r["final"])
        ids = setup["ids"]
        if current != draw:
            data = Development(draw.fold, seed=draw.seed, budget=draw.budget)
            expected_ids = {name: data.recording_ids(name) for name in data.counts}
            held = data.batch("validation", np.arange(data.counts["validation"]))
            current = draw
        require(ids == expected_ids, "Different development draw")
        for role, expected in (
            ("fit", 2 * draw.budget // 3),
            ("validation", draw.budget // 3),
            ("unlabeled", 5000),
        ):
            require(
                len(ids[role]) == len(set(ids[role])) == expected
                and all(roles[draw.fold][k] == role for k in ids[role]),
                "Wrong data allocation",
            )
        chosen = set(ids["fit"] + ids["validation"])
        selection = targets[draw.budget, draw.seed]
        require(not selection or selection == chosen, "Fold-dependent label selection")
        selection.update(chosen)
        hist = rows(folder / "history.csv")
        require(len(hist) == spec["training"]["epochs"], "Incomplete history")
        best = float("inf")
        selected = None
        for i, entry in enumerate(hist, 1):
            require(int(entry["epoch"]) == i, "Epoch order")
            expected = float(entry["position"]) + sum(
                spec["weights"][k] * float(entry[k]) for k in ("conventional", *TERMS[group])
            )
            require(np.isclose(expected, float(entry["total"]), rtol=1e-6), "Wrong objective")
            err = float(entry["val_m"])
            if err < best - spec["training"]["min_delta_m"]:
                best, selected = err, i
        require(selected == r["best_epoch"] and best == r["mean_m"], "Checkpoint selection")
        final = float(hist[-1]["val_m"])
        require(np.isfinite(final), "Nonfinite last epoch")
        stability.append(
            dict(
                **vars(draw),
                group=group,
                best_epoch=selected,
                selected_m=best,
                final_m=final,
                final_above_10m=final > 10,
                overflow_epoch=r.get("first_overflow", ""),
                overflow_steps=r.get("fallbacks", 0),
                original_selection_unchanged=r.get("selection_unchanged", ""),
            )
        )
        paired = digest(
            [setup["initial"], ids, [(h["order"], h["perturb_state"], h["lr"]) for h in hist]]
        )
        require(pairs.setdefault(draw, paired) == paired, "Unmatched training conditions")
        pred = rows(folder / "validation.csv")
        require([p["id"] for p in pred] == ids["validation"], "Validation order")
        estimates = np.array([[float(p[k]) for k in ("px", "py", "pz")] for p in pred])
        saved = checkpoint(folder / "epoch.pt", key)
        require(saved["best_epoch"] == selected, "Unexpected saved epoch")
        net.load_state_dict(saved["best"])
        require(state_hash(net) == r["final"], "Unexpected selected weights")
        replay, _ = validate(net, held)
        np.testing.assert_array_equal(replay.numpy(), estimates)
        if recovered:
            before = checkpoint(draw.folder(group) / "epoch.pt", setup["recovery"]["source_setup"])
            equal = all(torch.equal(v, before["best"][k]) for k, v in saved["best"].items())
            require(equal == r["selection_unchanged"], "Check recovery effect")
        errors = np.linalg.norm(estimates - [truth[p["id"]] for p in pred], axis=1)
        np.testing.assert_allclose(errors, [float(p["error_m"]) for p in pred], atol=1e-6, rtol=0)
        require(abs(errors.mean() - best) < 1e-6, "Validation mean mismatch")
        scores[draw.budget, draw.seed, group].extend(float(p["error_m"]) for p in pred)
    for seed in spec["seeds"]:
        previous = set()
        for n in spec["budgets"]:
            require(previous < targets[n, seed], "Budgets are not nested")
            previous = targets[n, seed]
    return scores, targets, len(states), stability


def report():
    spec = config()
    scores, targets, fits, stability = collect(spec)
    seeds = spec["seeds"]
    summary = []
    per_seed = []
    fig, (ax, note) = plt.subplots(2, 1, figsize=(8, 6), height_ratios=[8, 1], layout="constrained")
    note.axis("off")
    styles = [
        ("Control", "#344257", "o"),
        ("Temporal", "#007f75", "s"),
        ("Seven microphones", "#bd5c02", "^"),
        ("Both", "#814db4", "D"),
    ]
    for group, (name, color, marker) in zip(TERMS, styles, strict=True):
        means = []
        for n in spec["budgets"]:
            values = []
            for seed in seeds:
                errors = scores[n, seed, group]
                require(len(errors) == n, "Wrong out-of-fold count")
                values.append(float(np.mean(errors)))
                per_seed.append(dict(group=group, labels=n, seed=seed, mean_m=values[-1]))
            avg = float(np.mean(values))
            means.append(100 * avg)
            summary.append(
                dict(
                    group=group,
                    labels=n,
                    mean_m=avg,
                    seed_sd_m=float(np.std(values, ddof=1)),
                    distinct_labels=len(set.union(*(targets[n, s] for s in seeds))),
                    at_target=avg <= spec["threshold_m"],
                )
            )
        ax.plot(spec["budgets"], means, marker=marker, color=color, label=f"{group}   {name}", lw=2)
    ax.axhline(spec["threshold_m"] * 100, color="#697784", ls="--", lw=1, label="20 cm target")
    ax.set(
        xticks=spec["budgets"],
        xlabel="Labeled positions per draw (including validation)",
        ylabel="Mean 3D validation error (cm)",
    )
    ax.set_title(
        "Four-position pilot  ·  Selected validation checkpoints", loc="left", weight="bold", pad=12
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    failures = {g: sum(x["final_above_10m"] for x in stability if x["group"] == g) for g in TERMS}
    note.text(
        0,
        0.6,
        "Training instability   |   Fits ending above 10 m out of 18 per group",
        color="#832f20",
        weight="bold",
        transform=note.transAxes,
    )
    note.text(
        0,
        0.1,
        "      ".join(f"{g}   {n}" for g, n in failures.items())
        + "      ·      Two seeds, three folds. No independent testing.",
        transform=note.transAxes,
    )
    out = OUT / "validation"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "curves.png", dpi=180)
    plt.close(fig)
    table(out / "summary.csv", summary)
    table(out / "seeds.csv", per_seed)
    table(out / "stability.csv", stability)
    checks = dict(
        fits=fits,
        matched_sets=fits // 4,
        replayed_checkpoints=fits,
        errors=sum(map(len, scores.values())),
        distinct_labels=len(set.union(*targets.values())),
        final_above_10m=failures,
        recovered=sum(bool(x["overflow_steps"]) for x in stability),
        unchanged_selections=sum(x["original_selection_unchanged"] is True for x in stability),
        files={
            p: sha256(out / p) for p in ("summary.csv", "seeds.csv", "stability.csv", "curves.png")
        },
    )
    write_json(out / "verified.json", checks)
    print(checks)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    report()
