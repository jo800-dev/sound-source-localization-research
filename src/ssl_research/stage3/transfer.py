"""Supplementary development-only room swap. No held-out room selects an epoch."""

import fcntl
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from ..design import seed_for
from ..generation import peak_mib
from ..runs import sha256, write_json
from .audit import WORK, require
from .model import distances
from .physics import YAW, objective
from .protocol import ARMS, FOLDS, Settings, Split, digest, load_samples, read_config
from .train import checkpoint, engine, epoch_order, fresh, save, state_hash, table


def shape(row):
    return row["room"].rsplit("-r", 1)[0]


def transfer_split(rows, fold, room, seed):
    # Within each development block, hold 40 recordings per geometry for prediction.
    # Pick at most one per original upload. Both fitted models see identical assessment IDs.
    shapes = sorted({shape(r) for r in rows})
    require(len(shapes) == 2 and room in shapes, "Need exactly two development room shapes")

    def choose(block, which, n, used):
        ids = [i for i, r in enumerate(rows) if r["block"] == block and shape(r) == which]
        Random(seed_for(seed, block, which, "transfer")).shuffle(ids)
        chosen = []
        for i in ids:
            name = rows[i]["upload"]
            if name not in used:
                used.add(name)
                chosen.append(i)
                if len(chosen) == n:
                    return chosen
        raise ValueError("Insufficient independent sources")

    used = set()
    valid = tuple(i for s in shapes for i in choose(fold, s, 40, used))
    fit = tuple(i for b in FOLDS if b != fold for i in choose(b, room, 80, used))
    require(len(used) == 240 and all(shape(rows[i]) == room for i in fit), "Room or upload leakage")
    return Split(seed, 240, fold, fit, valid)


def fit_one(data, split, group, room, config, parent):
    folder = parent / f"fold{split.fold}-{room}-{group}"
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    truth = data.rows
    settings = Settings(**config["training"])
    model, opt, scheduler = fresh(split.rng("initial"), settings)
    spec = dict(
        seed=split.seed,
        budget=240,
        fold=split.fold,
        group=group,
        room=room,
        config=config,
        initial=state_hash(model),
        fit=[truth[i]["id"] for i in split.fit],
        assessment=[truth[i]["id"] for i in split.valid],
        engine=engine(),
        supplement=sha256(Path(__file__)),
        cache=data.fingerprint,
        directory=str(folder.resolve()),
    )
    identity = digest(spec)
    result = folder / "result.json"
    path = folder / "epoch.pt"
    if result.exists():
        existing = json.loads(result.read_text())
        require(
            existing["id"] == identity and sha256(path) == existing["sha256"],
            "Changed transfer run",
        )
        return existing
    write_json(folder / "spec.json", spec)
    fit = data.batch(torch.tensor(split.fit))
    held = data.batch(torch.tensor(split.valid))
    history = []
    elapsed = 0.0
    if path.exists():
        last = checkpoint(path, identity)
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        history = last["history"]
        elapsed = last["elapsed"]
    for epoch in range(len(history) + 1, settings.epochs + 1):
        model.train()
        order = epoch_order(split, epoch)
        rng = torch.Generator().manual_seed(split.rng(f"rotations/{epoch}"))
        total = 0.0
        for ix in order.split(settings.batch_size):
            batch = tuple(t.index_select(0, ix) for t in fit)
            rotation = YAW[int(torch.randint(len(YAW), (1,), generator=rng))]
            opt.zero_grad(set_to_none=True)
            loss, _ = objective(model, batch, group, config["physics"], rotation)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings.gradient_clip, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(ix) / len(order)
        scheduler.step()
        history.append(dict(epoch=epoch, loss=total, order=digest(order.tolist())))
        save(
            path,
            dict(
                identity=identity,
                history=history,
                elapsed=elapsed + perf_counter() - start,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
            ),
        )
    model.eval()
    with torch.no_grad():
        err = distances(model.from_frames(*held[:2]), held[2]).numpy()
    mask = np.array([shape(truth[i]) == room for i in split.valid])
    require(mask.sum() == 40 and np.isfinite(err).all(), "Invalid room swap scores")
    table(
        folder / "predictions.csv",
        [
            dict(id=truth[i]["id"], room=shape(truth[i]), familiar=bool(m), error_m=float(e))
            for i, m, e in zip(split.valid, mask, err, strict=True)
        ],
    )
    table(folder / "history.csv", history)
    info = dict(
        id=identity,
        fold=split.fold,
        group=group,
        room=room,
        initial=spec["initial"],
        familiar_m=float(err[mask].mean()),
        unseen_m=float(err[~mask].mean()),
        seconds=elapsed + perf_counter() - start,
        peak_mib=peak_mib(),
        sha256=sha256(path),
    )
    write_json(result, info)
    return info


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_samples()
    config = read_config()
    parent = WORK / "transfer"
    parent.mkdir(exist_ok=True)
    rows = []
    with (parent / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for fold in FOLDS:
            for room in sorted({shape(r) for r in data.rows}):
                split = transfer_split(data.rows, fold, room, 8128)
                for arm in ARMS:
                    row = fit_one(data, split, arm, room, config, parent)
                    rows.append(row)
                    table(parent / "summary.csv", rows)
                    print(
                        len(rows),
                        fold,
                        room,
                        arm,
                        round(row["familiar_m"], 4),
                        round(row["unseen_m"], 4),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
