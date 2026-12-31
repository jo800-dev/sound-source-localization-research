"""One isolated CPU trial, with atomic, identity-bound epoch checkpoints."""

import csv
import fcntl
import hashlib
import json
import platform
import time
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from ..generation import peak_mib
from ..runs import sha256, write_json
from . import semiloss
from .audit import require
from .model import CubeCNN, distances, position_loss
from .physics import GROUPS, YAW, objective
from .protocol import Settings, digest, split_for


def engine():
    folder = Path(__file__).parent
    sources = [
        folder / (name + ".py")
        for name in (
            "train",
            "model",
            "physics",
            "protocol",
            "signals",
            "audit",
            "prepare",
            "semiloss",
        )
    ]
    sources.extend(folder.parent / (name + ".py") for name in ("learning", "design", "rooms"))
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "device": "cpu",
        "sources": {f.name: sha256(f) for f in sources},
    }


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fresh(seed, settings):
    # Recreate the identical untrained state in each worker without sharing any storage.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = CubeCNN()
    opt = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=settings.epochs, eta_min=settings.learning_rate * settings.final_lr_fraction
    )
    return model, opt, schedule


def epoch_order(split, epoch):
    g = torch.Generator().manual_seed(split.rng(f"batches/{epoch}"))
    return torch.randperm(len(split.fit), generator=g)


def stats(errors):
    v = np.asarray(errors, dtype=float)
    return dict(
        mean_m=float(v.mean()),
        median_m=float(np.median(v)),
        rmse_m=float(np.sqrt(np.mean(v**2))),
        sd_m=float(v.std(ddof=1)),
        n=len(v),
    )


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@torch.no_grad()
def predict(model, batch):
    model.eval()
    frames, delays, y = batch[:3]
    pred = torch.cat(
        [model.from_frames(f, d) for f, d in zip(frames.split(128), delays.split(128), strict=True)]
    )
    return pred, distances(pred, y), float(position_loss(pred, y))


def save(path, state):
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(path)


def checkpoint(path, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["identity"] == identity, "Checkpoint belongs to another experiment")
    return state


def trial(
    data, folder, config, seed, budget, fold, group, *, shuffle=False, pause=None, refit_epochs=None
):
    """Repeated calls skip completed jobs and resume only the same run in the same folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return _trial(
                data, folder, config, seed, budget, fold, group, shuffle, pause, refit_epochs
            )
        except BaseException:
            with (folder / "errors.log").open("a") as stream:
                stream.write(traceback.format_exc())
            raise


def _trial(data, folder, config, seed, budget, fold, group, shuffle, pause, refit_epochs):
    options = Settings(**config["training"])
    semi = config.get("semi")
    require(group in (semiloss.ARMS if semi else GROUPS), "Unknown arm")
    if semi:
        require(
            not shuffle and fold in (1, 2, 3) and budget in config["design"]["budgets"],
            "Development only",
        )
    require((fold == 0) == (refit_epochs is not None), "Refits need a fixed epoch count")
    if not fold:
        require(0 < refit_epochs <= options.epochs and not shuffle, "Invalid refit")
    torch.set_num_threads(options.threads)
    torch.use_deterministic_algorithms(True)
    split = split_for(data.rows, seed, budget, fold)
    start = time.perf_counter()
    model, opt, scheduler = fresh(split.rng("initial"), options)
    setup = dict(
        group=group,
        seed=seed,
        budget=budget,
        fold=fold,
        shuffle=shuffle,
        refit_epochs=refit_epochs,
        config=config,
        engine=engine(),
        cache=data.fingerprint,
        initial_sha256=state_hash(model),
        initial_seed=split.rng("initial"),
        fit_ids=[data.rows[i]["id"] for i in split.fit],
        valid_ids=[data.rows[i]["id"] for i in split.valid],
        directory=str(folder.resolve()),
        active={} if semi else {k: config["physics"][k] for k in GROUPS[group]},
        checkpoint="epoch.pt",
        parameters=sum(p.numel() for p in model.parameters()),
    )
    unlab = None
    if semi:
        ids = semiloss.pool(data.rows, split) if group in ("U", "ST") else ()
        if group in ("U", "ST"):
            require(len(ids) > 0, "No unlabeled examples left")
            unlab = semiloss.observations(data, ids)
        setup["unlabeled_ids"] = [data.rows[i]["id"] for i in ids]
        if group in ("T", "ST"):
            setup["active"]["tdoa"] = semi["tdoa_weight"]
        if ids:
            setup["active"]["unlabeled"] = semi["unlabeled_weight"]
    identity = digest(setup)
    setup["id"] = identity
    spec = folder / "spec.json"
    done = folder / "result.json"
    path = folder / "epoch.pt"
    if spec.exists():
        require(json.loads(spec.read_text()) == setup, "Run identity changed. Use a new directory.")
        if done.exists():
            result = json.loads(done.read_text())
            require(
                result["id"] == identity
                and all(sha256(folder / k) == v for k, v in result["files"].items()),
                "Completed artifacts changed",
            )
            return result
    else:
        require(not path.exists() and not done.exists(), "Orphan checkpoint")
        write_json(spec, setup)
    fit = data.batch(torch.tensor(split.fit))
    if shuffle:
        g = torch.Generator().manual_seed(split.rng("shuffle"))
        order = torch.randperm(len(split.fit), generator=g)
        # A derangement leaves no original target attached to its example.
        perm = torch.empty_like(order)
        perm[order] = order.roll(1)
        fit = (*fit[:2], fit[2][perm], *fit[3:])
    valid = data.batch(torch.tensor(split.valid)) if fold else None
    history = []
    best = None
    best_value = float("inf")
    best_epoch = 0
    spent = 0.0
    if path.exists():
        prev = checkpoint(path, identity)
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        scheduler.load_state_dict(prev["scheduler"])
        best, best_epoch, best_value = prev["best"], prev["best_epoch"], prev["best_value"]
        history = prev["history"]
        spent = prev["elapsed"]
    limit = refit_epochs or options.epochs

    def stopped():
        return (
            fold
            and len(history) >= options.min_epochs
            and len(history) - best_epoch >= options.patience
        )

    for epoch in range(len(history) + 1, limit + 1):
        if stopped():
            break
        model.train()
        order = epoch_order(split, epoch)
        rot_rng = torch.Generator().manual_seed(split.rng(f"rotations/{epoch}"))
        info = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], order=digest(order.tolist()))
        sums = {}
        if unlab is not None:
            draws = semiloss.stream(split, len(ids), epoch)
            info["unlabeled_order"] = digest(draws.tolist())
            perturb = torch.Generator().manual_seed(split.rng(f"jitter/{epoch}"))
        for step, sub in enumerate(order.split(options.batch_size)):
            subset = tuple(t.index_select(0, sub) for t in fit)
            rotation = YAW[int(torch.randint(len(YAW), (1,), generator=rot_rng))]
            opt.zero_grad(set_to_none=True)
            if semi:
                extra = None
                if unlab is not None:
                    ix = draws.narrow(0, step * options.batch_size, len(sub))
                    extra = tuple(t.index_select(0, ix) for t in unlab)
                total, components = semiloss.objective(
                    model, subset, group, semi, extra, perturb if extra else None
                )
            else:
                total, components = objective(model, subset, group, config["physics"], rotation)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), options.gradient_clip, error_if_nonfinite=True
            )
            opt.step()
            for key, value in {"total": total, **components}.items():
                sums[key] = sums.get(key, 0.0) + value.detach().item() * len(sub) / len(order)
        scheduler.step()
        _, train_err, fit_loss = predict(model, fit)
        info.update(sums, train_m=float(train_err.mean()), train_loss=fit_loss)
        if fold:
            _, error, val_loss = predict(model, valid)
            value = float(error.mean())
            info.update(val_m=value, val_loss=val_loss)
        else:
            value = info["train_m"]
        require(np.isfinite(value), "Nonfinite evaluation")
        if not fold or value < best_value - options.min_delta_m:
            best = deepcopy(model.state_dict())
            best_epoch, best_value = epoch, value
        history.append(info)
        save(
            path,
            dict(
                identity=identity,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                history=history,
                best=best,
                best_epoch=best_epoch,
                best_value=best_value,
                elapsed=spent + time.perf_counter() - start,
            ),
        )
        if pause == epoch:
            return None
    model.load_state_dict(best)
    table(folder / "history.csv", history)
    files = ["history.csv", "epoch.pt"]
    result = dict(
        id=identity,
        group=group,
        seed=seed,
        budget=budget,
        fold=fold,
        shuffle=shuffle,
        epochs=len(history),
        best_epoch=best_epoch,
        train_m=history[best_epoch - 1]["train_m"],
        initial_sha256=setup["initial_sha256"],
        final_sha256=state_hash(model),
    )
    if fold:
        preds, errors, _ = predict(model, valid)
        result.update(stats(errors.numpy()))
        table(
            folder / "predictions.csv",
            [
                dict(
                    recording_id=data.rows[idx]["id"],
                    upload=data.rows[idx]["upload"],
                    error_m=float(errors[i]),
                    **{
                        k: float(v)
                        for k, v in zip(
                            ("x", "y", "z", "px", "py", "pz"),
                            (*valid[2][i], *preds[i]),
                            strict=True,
                        )
                    },
                )
                for i, idx in enumerate(split.valid)
            ],
        )
        files.append("predictions.csv")
    result.update(
        seconds=spent + time.perf_counter() - start,
        peak_mib=peak_mib(),
        steps=len(history) * ((len(split.fit) + options.batch_size - 1) // options.batch_size),
        files={k: sha256(folder / k) for k in files},
    )
    write_json(done, result)
    return result
