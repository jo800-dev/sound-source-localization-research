"""Run the matched CPU development pilot. There is no refit or test mode."""

import argparse
import fcntl
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..design import seed_for
from ..runs import sha256, write_json
from ..stage3.audit import require
from ..stage3.model import distances
from ..stage3.protocol import Settings, digest, read_config
from ..stage3.semiloss import stream
from ..stage3.train import checkpoint, engine, save, state_hash, table
from .data import Development, Validation
from .groups import TERMS, ViewCNN, Weights, objective
from .plan import BLOCKS, ROOT

OUT = ROOT / "pilot-v1"
VERIFIED = ROOT / "catalog/verified.json"
CONFIG = Path("configs/four-pilot.toml")


def read(path):
    return json.loads(path.read_text())


def config():
    spec = tomllib.loads(CONFIG.read_text())
    paired = read_config(Path("configs/stage3-paired.toml"))
    spec["training"] = paired["training"]
    require(spec["threshold_m"] == paired["design"]["threshold_m"], "Existing target required")
    require(
        spec["budgets"] == [480, 960, 1440] and spec["seeds"] == [32029, 32031],
        "Outside pilot scope",
    )
    Weights(**spec["weights"])
    return spec


@dataclass(frozen=True)
class Draw:
    seed: int
    budget: int
    fold: int

    @property
    def fit(self):
        # The shared stream utility uses only the length of this range.
        return range(2 * self.budget // 3)

    def rng(self, key):
        return seed_for(self.seed, "four-pilot", self.budget, self.fold, key)

    def generator(self, key):
        return torch.Generator().manual_seed(self.rng(key))

    def orders(self, epoch, n):
        fit = torch.randperm(len(self.fit), generator=self.generator(f"fit/{epoch}"))
        return fit, stream(self, n, epoch)

    def folder(self, group):
        return OUT / f"n{self.budget}-s{self.seed}-f{self.fold}" / group


def identity(spec):
    require(VERIFIED.is_file(), "Complete the development catalog before training")
    summary = read(VERIFIED)
    require(
        summary["recordings"] == 12300 and set(summary["folds"]) == {"1", "2", "3"},
        "Invalid development catalog",
    )
    folder = Path(__file__).parent
    sources = {p.name: sha256(p) for p in folder.glob("*.py")}
    return dict(
        config=spec,
        device="cpu",
        code=sources,
        dependencies=engine(),
        catalog_sha256=sha256(VERIFIED),
        plan=summary["plan"],
    )


def bind(path, obj):
    if path.exists():
        require(read(path) == obj, f"Different identity at {path}. Keep runs separate.")
    else:
        write_json(path, obj)


def fresh(draw, options):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(draw.rng("initial"))
        net = ViewCNN()
    opt = torch.optim.AdamW(
        net.parameters(), lr=options.learning_rate, weight_decay=options.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=options.epochs, eta_min=options.learning_rate * options.final_lr_fraction
    )
    return net, opt, scheduler


@torch.no_grad()
def validate(net, held):
    require(isinstance(held, Validation), "Only held development examples allowed")
    net.eval()
    predictions = net.from_frames(held.signals.frames, held.signals.delays)
    errors = distances(predictions, held.xyz)
    require(torch.isfinite(errors).all(), "Nonfinite validation error")
    return predictions, errors


def train_epoch(net, opt, data, draw, group, weights, options, epoch):
    fit, extra = draw.orders(epoch, data.counts["unlabeled"])
    rng = draw.generator(f"perturb/{epoch}")
    net.train()
    log = dict(
        epoch=epoch, lr=opt.param_groups[0]["lr"], order=digest([fit.tolist(), extra.tolist()])
    )
    for i, j in zip(fit.split(options.batch_size), extra.split(options.batch_size), strict=True):
        opt.zero_grad(set_to_none=True)
        loss, terms = objective(
            net,
            group,
            data.batch("fit", i.numpy()),
            data.batch("unlabeled", j.numpy()),
            weights,
            rng=rng,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), options.gradient_clip, error_if_nonfinite=True
        )
        opt.step()
        for name, value in {"total": loss.detach(), **terms}.items():
            log[name] = log.get(name, 0.0) + value.item() * len(i) / len(fit)
    log["perturb_state"] = digest(rng.get_state().tolist())
    return log


def result(folder, key):
    record = read(folder / "result.json")
    require(
        record["id"] == key and all(sha256(folder / k) == v for k, v in record["files"].items()),
        "Altered pilot result",
    )
    return record


def trial(run, draw, group):
    require(draw.fold in BLOCKS and group in TERMS, "Development only")
    spec = run["config"]
    require(draw.seed in spec["seeds"] and draw.budget in spec["budgets"], "Outside pilot")
    options = Settings(**spec["training"])
    weights = Weights(**spec["weights"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = draw.folder(group)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(run == identity(config()), "Inputs or code changed")
        data = Development(draw.fold, seed=draw.seed, budget=draw.budget)
        net, opt, scheduler = fresh(draw, options)
        setup = dict(
            run=digest(run),
            group=group,
            seed=draw.seed,
            budget=draw.budget,
            fold=draw.fold,
            initial=state_hash(net),
            ids={role: data.recording_ids(role) for role in data.counts},
        )
        key = digest(setup)
        bind(folder / "setup.json", setup)
        if (folder / "result.json").exists():
            return result(folder, key)
        held = data.batch("validation", np.arange(data.counts["validation"]))
        path = folder / "epoch.pt"
        history = []
        best = None
        best_value = float("inf")
        best_epoch = 0
        elapsed = 0.0
        if path.exists():
            prev = checkpoint(path, key)
            net.load_state_dict(prev["model"])
            opt.load_state_dict(prev["optimizer"])
            scheduler.load_state_dict(prev["scheduler"])
            best, best_epoch, best_value = prev["best"], prev["best_epoch"], prev["best_value"]
            history, elapsed = prev["history"], prev["elapsed"]
        start = perf_counter()
        for epoch in range(len(history) + 1, options.epochs + 1):
            row = train_epoch(net, opt, data, draw, group, weights, options, epoch)
            scheduler.step()
            _, errors = validate(net, held)
            row["val_m"] = float(errors.double().mean())
            if row["val_m"] < best_value - options.min_delta_m:
                best, best_epoch, best_value = deepcopy(net.state_dict()), epoch, row["val_m"]
            history.append(row)
            if epoch % 10 == 0 or epoch == options.epochs:
                save(
                    path,
                    dict(
                        identity=key,
                        model=net.state_dict(),
                        optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(),
                        history=history,
                        best=best,
                        best_epoch=best_epoch,
                        best_value=best_value,
                        elapsed=elapsed + perf_counter() - start,
                    ),
                )
        net.load_state_dict(best)
        pred, errors = validate(net, held)
        require(float(errors.double().mean()) == best_value, "Checkpoint mismatch")
        table(folder / "history.csv", history)
        table(
            folder / "validation.csv",
            [
                dict(id=k, px=float(p[0]), py=float(p[1]), pz=float(p[2]), error_m=float(e))
                for k, p, e in zip(setup["ids"]["validation"], pred, errors, strict=True)
            ],
        )
        files = ("epoch.pt", "history.csv", "validation.csv", "setup.json")
        record = dict(
            id=key,
            seed=draw.seed,
            budget=draw.budget,
            fold=draw.fold,
            group=group,
            initial=setup["initial"],
            final=state_hash(net),
            epochs=len(history),
            best_epoch=best_epoch,
            mean_m=best_value,
            seconds=elapsed + perf_counter() - start,
            files={k: sha256(folder / k) for k in files},
        )
        require(record["initial"] != record["final"], "Weights did not change")
        write_json(folder / "result.json", record)
        return record


def jobs(spec):
    return [
        (Draw(s, n, f), g) for n, s, f, g in product(spec["budgets"], spec["seeds"], BLOCKS, TERMS)
    ]


def run_pilot(workers):
    require(1 <= workers <= 8, "Use one to eight CPU workers")
    spec = config()
    run = identity(spec)
    OUT.mkdir(exist_ok=True)
    with (OUT / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(OUT / "pilot.json", run)
        start = perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(trial, run, draw, group) for draw, group in jobs(spec)]
            try:
                for i, task in enumerate(as_completed(tasks), 1):
                    r = task.result()
                    write_json(
                        OUT / "progress.json",
                        dict(checked=i, total=len(tasks), elapsed_s=perf_counter() - start),
                    )
                    print(
                        i,
                        len(tasks),
                        r["budget"],
                        r["seed"],
                        r["fold"],
                        r["group"],
                        round(r["seconds"], 1),
                        "s",
                        flush=True,
                    )
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.execute:
        run_pilot(args.workers)
    else:
        print(len(jobs(config())), "planned development fits. No training started.")
