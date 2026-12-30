"""Build a paired label-budget schedule. Never instantiate or train a network."""

from collections import defaultdict
from random import Random

from .design import seed_for

ARMS = {
    "control": [],
    "travel_time": ["travel_time"],
    "spreading": ["spreading"],
    "combined": ["travel_time", "spreading"],
}


def paired_schedule(rows, budgets=(30, 60, 120, 180, 240, 300), seeds=(7, 19, 43)):
    """Nested group-balanced budgets. Each label is counted once, including validation."""
    groups = defaultdict(lambda: defaultdict(list))
    owner = {}
    train_rooms = {}
    required = set()
    for row in rows:
        block = row["block"]
        source = row["source_clip_id"]
        if owner.setdefault(source, block) != block:
            raise ValueError("A source crosses validation or test blocks")
        if (block in (1, 2, 3)) != (row["split"] == "train"):
            raise ValueError("Training and test assignment disagree")
        if row["split"] == "train":
            groups[block][source].append(row)
            train_rooms[row["recording_id"]] = row.get("room_id")
        elif row["split"] == "test" and "room_id" in row:
            required.add(row["room_id"])
    runs = []
    for repeat in seeds:
        orders = {}
        for block in (1, 2, 3):
            names = sorted(groups[block])
            Random(seed_for(repeat, "group", block)).shuffle(names)
            # Round-robin over original uploads to avoid oversampling any one sound.
            orders[block] = [
                item["recording_id"]
                for i in range(max(map(len, groups[block].values())))
                for name in names
                if i < len(groups[block][name])
                for item in [groups[block][name][i]]
            ]
        for budget in budgets:
            if budget <= 0 or budget % 3 or any(len(x) < budget // 3 for x in orders.values()):
                raise ValueError("Use a positive label budget divisible by three within capacity")
            selected = {b: order[: budget // 3] for b, order in orders.items()}
            for holdout in (1, 2, 3):
                fit = [name for b, ids in selected.items() if b != holdout for name in ids]
                missing = required - {train_rooms[key] for key in fit}
                runs.append(
                    {
                        "repeat": repeat,
                        "unique_label_budget": budget,
                        "validation_block": holdout,
                        "fit_ids": fit,
                        "validation_ids": selected[holdout],
                        "missing_familiar_rooms": sorted(missing),
                        "initialization_seed": seed_for(repeat, holdout, "initialization")
                        % (2**32),
                        "batch_order_seed": seed_for(repeat, holdout, "batches") % (2**32),
                        "arms": list(ARMS),
                    }
                )
    return {"status": "design only", "candidate_arms": ARMS, "matched_trials": runs}
