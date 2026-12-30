"""Count unique development labels for the proposed splits without fitting a model."""

import argparse
from pathlib import Path

from .audit import require
from .protocol import FOLDS, budgets_for, cache_for, load_samples, read_config, split_for
from .train import table


def label_counts(rows, seeds, tuning_ids):
    """A rotating fold reuses the same N labels. Different seeds can select different IDs."""
    available = {r["id"] for r in rows}
    tuning = set(tuning_ids)
    require(tuning <= available, "Unexpected tuning labels")
    require(seeds and len(set(seeds)) == len(seeds), "Need distinct seeds")
    previous = {s: set() for s in seeds}
    result = []
    for n in budgets_for(rows):
        for s in seeds:
            seen = set()
            for f in FOLDS:
                split = split_for(rows, s, n, f)
                fit = {rows[i]["id"] for i in split.fit}
                valid = {rows[i]["id"] for i in split.valid}
                require(
                    len(fit) == 2 * n // 3
                    and len(valid) == n // 3
                    and not (fit & valid or seen & valid),
                    "Unmatched validation fold",
                )
                if f == 1:
                    chosen = fit | valid
                require(chosen == fit | valid, "Fold changed label pool")
                seen.update(valid)
            require(seen == chosen and previous[s] < seen, "Invalid nested label pool")
            previous[s] = seen
        union = set.union(*previous.values())
        result.append(
            dict(
                budget=n,
                fit_per_fold=2 * n // 3,
                validation_per_fold=n // 3,
                seeds=len(seeds),
                distinct_across_seeds=len(union),
                distinct_uploads_across_seeds=len({r["upload"] for r in rows if r["id"] in union}),
                distinct_including_development_tuning=len(union | tuning),
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stage3-extended.toml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_config(args.config)
    cache = cache_for(config)
    rows = load_samples(cache).rows
    seeds = config["design"]["formal_seeds"]
    # Only original placements were available during the single-position pilot.
    counts = label_counts(rows, seeds, {r.get("clip", r["id"]) for r in rows})
    output = args.output or cache.parent / "planned_labels.csv"
    table(output, counts)
    print(output.read_text())
