"""Audit finer development allocations against the frozen four-position pilot."""

import argparse
import csv
from collections import Counter
from itertools import product

from .four import pilot as p
from .four.data import grouped_prefix
from .stage3.audit import require


def grid(step=96):
    require(type(step) is int and step in (48, 96), "Use a 48- or 96-label step")
    return list(range(480, 961, step))


def schedule(step=96):
    spec = p.config()
    budgets = grid(step)
    return [
        dict(
            labels=n,
            clips=n // 4,
            fit=n * 2 // 3,
            validation=n // 3,
            unlabeled=5000,
            batches_per_epoch=(n * 2 // 3) // spec["training"]["batch_size"],
            new_fits=0
            if n in spec["budgets"]
            else len(spec["seeds"]) * len(p.BLOCKS) * len(p.TERMS),
        )
        for n in budgets
    ]


def pending_trials(plan):
    """Expand the audited allocations into a list of new fits only."""
    budgets = {r["labels"] for r in plan["schedule"] if r["new_fits"]}
    tasks = [
        dict(**allocation, group=group)
        for allocation in plan["allocations"]
        if allocation["budget"] in budgets
        for group in p.TERMS
    ]
    keys = {(row["budget"], row["seed"], row["fold"], row["group"]) for row in tasks}
    require(len(keys) == len(tasks) == plan["new_fits"], "Duplicate or missing fit")
    return sorted(tasks, key=lambda row: (row["budget"], row["seed"], row["fold"], row["group"]))


def records(pool):
    path = p.VERIFIED.parent / pool / "index.csv"
    expected = p.read(p.VERIFIED)["pools"][pool]["files"]["index.csv"]
    require(p.sha256(path) == expected, "Catalog index changed")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def audit(step=96):
    spec = p.config()
    pilot = p.read(p.OUT / "pilot.json")
    require(p.identity(spec) == pilot, "Different pilot code, settings or recordings")
    labeled = records("labeled")
    extra = records("unlabeled")
    uploads = {r["id"]: r["upload"] for r in labeled + extra}
    require(len(uploads) == 12300, "Duplicate positions")
    sets = {}
    for seed in spec["seeds"]:
        previous = set()
        for n in grid(step):
            chosen = grouped_prefix(labeled, seed, n)
            clips = Counter(r["clip"] for r in labeled if r["id"] in chosen)
            require(
                previous < chosen and len(clips) == n // 4 and set(clips.values()) == {4},
                "Expect nested whole clips",
            )
            previous = chosen
            sets[seed, n] = chosen
    rows = schedule(step)
    for row in rows:
        n = row["labels"]
        require(row["fit"] % spec["training"]["batch_size"] == 0, "Partial batch")
        row["distinct_across_seeds"] = len(set.union(*(sets[s, n] for s in spec["seeds"])))
    allocations = []
    for seed, fold in product(spec["seeds"], p.BLOCKS):
        aux = [r["id"] for r in extra if int(r["block"]) != fold]
        held = {r["upload"] for r in labeled if int(r["block"]) == fold}
        require(len(aux) == 5000 and held.isdisjoint(uploads[k] for k in aux), "Auxiliary leak")
        for row in rows:
            n = row["labels"]
            draw = p.Draw(seed, n, fold)
            ids = dict(fit=[], validation=[], unlabeled=aux)
            for r in labeled:
                if r["id"] in sets[seed, n]:
                    role = "validation" if int(r["block"]) == fold else "fit"
                    ids[role].append(r["id"])
            require(
                all(len(v) == row[k] for k, v in ids.items())
                and held.isdisjoint(uploads[k] for k in ids["fit"]),
                "Wrong fold",
            )
            if not row["new_fits"]:
                for g in p.TERMS:
                    folder = draw.folder(g)
                    setup = p.read(folder / "setup.json")
                    require(
                        setup["ids"] == ids and setup["run"] == p.digest(pilot),
                        "Original pilot allocation changed",
                    )
                    p.result(folder, p.digest(setup))
            allocations.append(dict(**vars(draw), ids_sha256=p.digest(ids)))
    return dict(
        schedule=rows,
        allocations=allocations,
        new_fits=sum(r["new_fits"] for r in rows),
        source_pilot=p.digest(pilot),
        step=step,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=[48, 96], default=96)
    step = parser.parse_args().step
    plan = audit(step)
    folder = p.ROOT / f"grid-{step}-v1"
    folder.mkdir(exist_ok=True)
    p.bind(folder / "allocation.json", plan)
    p.table(folder / "schedule.csv", plan["schedule"])
    p.table(folder / "planned_fits.csv", pending_trials(plan))
    print((folder / "schedule.csv").read_text())
    print(plan["new_fits"], "planned development fits. No training started.")
