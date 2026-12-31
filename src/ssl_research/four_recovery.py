"""Finish only the two interrupted trials. Preserve the original checkpoints and run hash."""

import argparse
import fcntl
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .four import pilot as p
from .stage3.audit import require

DRAW = p.Draw(32031, 1440, 3)
FIRST_OVERFLOW = {"C": 135, "E1": 138}
RECOVERY = p.ROOT / "pilot-v1-norm-recovery"


@torch.no_grad()
def clip(parameters, limit):
    """Standard clipping unless computing the norm overflows. Always reject nonfinite inputs."""
    parameters = list(parameters)
    try:
        torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
        return None
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
        grads = [x.grad for x in parameters if x.grad is not None]
        norm = torch.stack([torch.linalg.vector_norm(g.double()) for g in grads]).norm()
        if not torch.isfinite(norm) or norm < np.sqrt(np.finfo(np.float32).max) * 0.999:
            raise
        factor = (limit / (norm + 1e-6)).clamp(max=1)
        for g in grads:
            g.mul_(factor.to(g))
        actual = torch.stack([g.double().norm() for g in grads]).norm()
        require(abs(actual.item() - limit) < limit * 1e-5, "Incorrect clip magnitude")
        return norm.item()


def provenance(group):
    require(group in FIRST_OVERFLOW, "Only interrupted fits")
    source = DRAW.folder(group)
    run = p.read(p.OUT / "pilot.json")
    require(run == p.identity(p.config()), "Original implementation or data changed")
    base = p.read(source / "setup.json")
    require(
        base["group"] == group
        and base["run"] == p.digest(run)
        and all(base[k] == v for k, v in vars(DRAW).items()),
        "Wrong source",
    )
    return dict(
        **base,
        recovery=dict(
            source_setup=p.digest(base),
            source_checkpoint=p.sha256(source / "epoch.pt"),
            implementation=p.sha256(Path(__file__)),
            original_epochs=130,
            fallback="FP64 norm only after a finite gradient overflows FP32 norm",
        ),
    )


def advance(net, opt, data, group, weights, options, epoch):
    fit, extra = DRAW.orders(epoch, data.counts["unlabeled"])
    rng = DRAW.generator(f"perturb/{epoch}")
    net.train()
    log = dict(
        epoch=epoch, lr=opt.param_groups[0]["lr"], order=p.digest([fit.tolist(), extra.tolist()])
    )
    fallback = []
    for i, j in zip(fit.split(options.batch_size), extra.split(options.batch_size), strict=True):
        opt.zero_grad(set_to_none=True)
        loss, terms = p.objective(
            net,
            group,
            data.batch("fit", i.numpy()),
            data.batch("unlabeled", j.numpy()),
            weights,
            rng=rng,
        )
        require(torch.isfinite(loss), "Nonfinite loss")
        loss.backward()
        norm = clip(net.parameters(), options.gradient_clip)
        if norm is not None:
            fallback.append(norm)
        opt.step()
        for name, value in {"total": loss.detach(), **terms}.items():
            log[name] = log.get(name, 0.0) + value.item() * len(i) / len(fit)
    log.update(
        perturb_state=p.digest(rng.get_state().tolist()),
        norm_fallbacks=len(fallback),
        max_fallback_norm=max(fallback, default=0),
    )
    return log


def resume(group, folder):
    setup = provenance(group)
    p.bind(folder / "setup.json", setup)
    key = p.digest(setup)
    if (folder / "result.json").exists():
        return p.result(folder, key)
    spec = p.config()
    opts = p.Settings(**spec["training"])
    weights = p.Weights(**spec["weights"])
    data = p.Development(DRAW.fold, seed=DRAW.seed, budget=DRAW.budget)
    require(setup["ids"] == {k: data.recording_ids(k) for k in data.counts}, "Split mismatch")
    net, opt, scheduler = p.fresh(DRAW, opts)
    require(p.state_hash(net) == setup["initial"], "Initialization mismatch")
    original = p.checkpoint(DRAW.folder(group) / "epoch.pt", setup["recovery"]["source_setup"])
    require(len(original["history"]) == 130, "Unexpected source epoch")
    path = folder / "epoch.pt"
    prev = p.checkpoint(path, key) if path.exists() else original
    net.load_state_dict(prev["model"])
    opt.load_state_dict(prev["optimizer"])
    scheduler.load_state_dict(prev["scheduler"])
    held = data.batch("validation", np.arange(data.counts["validation"]))
    history = prev["history"]
    best, chosen, value = prev["best"], prev["best_epoch"], prev["best_value"]
    start = perf_counter()
    for epoch in range(len(history) + 1, opts.epochs + 1):
        row = advance(net, opt, data, group, weights, opts, epoch)
        scheduler.step()
        _, err = p.validate(net, held)
        row["val_m"] = float(err.double().mean())
        if row["val_m"] < value - opts.min_delta_m:
            best, chosen, value = deepcopy(net.state_dict()), epoch, row["val_m"]
        history.append(row)
        if epoch % 10 == 0:
            p.save(
                path,
                dict(
                    identity=key,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(),
                    history=history,
                    best=best,
                    best_epoch=chosen,
                    best_value=value,
                    elapsed=prev["elapsed"] + perf_counter() - start,
                ),
            )
            print(group, epoch, "of", opts.epochs, flush=True)
    events = [h for h in history if h.get("norm_fallbacks")]
    require(events and events[0]["epoch"] == FIRST_OVERFLOW[group], "Different overflow point")
    net.load_state_dict(best)
    pred, err = p.validate(net, held)
    require(float(err.double().mean()) == value, "Validation mismatch")
    p.table(folder / "history.csv", history)
    p.table(
        folder / "validation.csv",
        [
            dict(id=k, px=float(x), py=float(y), pz=float(z), error_m=float(e))
            for k, (x, y, z), e in zip(setup["ids"]["validation"], pred, err, strict=True)
        ],
    )
    files = ("epoch.pt", "history.csv", "validation.csv", "setup.json")
    result = dict(
        id=key,
        **vars(DRAW),
        group=group,
        initial=setup["initial"],
        final=p.state_hash(net),
        epochs=len(history),
        best_epoch=chosen,
        mean_m=value,
        seconds=prev["elapsed"] + perf_counter() - start,
        files={k: p.sha256(folder / k) for k in files},
        first_overflow=events[0]["epoch"],
        fallbacks=sum(h["norm_fallbacks"] for h in events),
        selection_unchanged=chosen == original["best_epoch"]
        and all(torch.equal(v, original["best"][k]) for k, v in best.items()),
    )
    p.write_json(folder / "result.json", result)
    return result


def recover(group):
    require(group in FIRST_OVERFLOW, "Outside recovery scope")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = RECOVERY / group
    folder.mkdir(parents=True, exist_ok=True)
    with (p.OUT / "pilot.lock").open() as original_lock, (folder / "lock").open("a") as lock:
        fcntl.flock(original_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return resume(group, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", choices=list(FIRST_OVERFLOW), required=True)
    print(recover(parser.parse_args().resume))
