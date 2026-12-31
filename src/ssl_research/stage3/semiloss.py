"""Only observed envelopes and GCC delays are allowed into the unlabeled loss."""

import torch
import torch.nn.functional as F

from ..rooms import MICROPHONES_M, SPEED_M_S
from .audit import require
from .model import position_loss
from .protocol import FOLDS

LEFT, RIGHT = torch.triu_indices(8, 8, 1)
INCIDENCE = torch.eye(8)[RIGHT] - torch.eye(8)[LEFT]
MICS = torch.tensor(MICROPHONES_M.copy(), dtype=torch.float32)
ARMS = ("C", "T", "U", "ST")


def range_loss(xyz, measured_s, transition):
    """Robust path-difference mismatch in metres. Project onto cycle-consistent lags for weights only."""
    lengths = torch.linalg.vector_norm(xyz[:, None, :] - MICS.to(xyz), dim=-1)
    observed = measured_s * SPEED_M_S
    incidence = INCIDENCE.to(observed)
    projected = (observed @ incidence / 8) @ incidence.T
    reliability = (1 + ((observed - projected) / transition).square()).reciprocal()
    loss = F.smooth_l1_loss(
        lengths[:, RIGHT] - lengths[:, LEFT], observed, beta=transition, reduction="none"
    )
    return (reliability * loss).mean()


def pool(rows, split):
    require(split.fold in FOLDS, "Only grouped development folds")
    fit = set(split.fit)
    ids = tuple(i for i, r in enumerate(rows) if r["block"] != split.fold and i not in fit)
    require(
        len(ids) + len(fit) == 1600 and not set(ids).intersection(split.valid),
        "Invalid unlabeled pool",
    )
    held = {r["upload"] for r in rows if r["block"] == split.fold}
    require(all(rows[i]["upload"] not in held for i in ids), "Held-out source")
    unlab = set(ids)
    require(all((i ^ 1) in unlab for i in ids), "Unpaired pool")
    return ids


def stream(split, n, epoch):
    """One unlabeled draw per labeled draw, cycling through independent permutations."""
    size = len(split.fit)
    offset = (epoch - 1) * size
    first, skip = divmod(offset, n)
    last = (offset + size - 1) // n
    order = torch.cat(
        [
            torch.randperm(n, generator=torch.Generator().manual_seed(split.rng(f"pool/{k}")))
            for k in range(first, last + 1)
        ]
    )
    return order[skip : skip + size]


def observations(data, ids):
    index = torch.tensor(ids, dtype=torch.long)
    return data.frames.index_select(0, index), data.delays.index_select(0, index)


def objective(net, batch, group, settings, extra, rng):
    frames, delays, y = batch[:3]
    pred = net.from_frames(frames, delays)
    pos = position_loss(pred, y)
    losses = {"position": pos}
    total = pos
    if group in ("T", "ST"):
        labeled = range_loss(pred, delays, settings["transition_m"])
        losses["tdoa"] = labeled
        total = total + settings["tdoa_weight"] * labeled
    if group in ("ST", "U"):
        x, d = extra
        if group == "ST":
            penalty = range_loss(net.from_frames(x, d), d, settings["transition_m"])
        else:
            # Consistency under small, non-geometric perturbations of the same example.
            with torch.no_grad():
                target = net.from_frames(x, d)
            mask = torch.rand((len(x), 1, x.shape[-1]), generator=rng) >= settings["frame_mask"]
            noisy = d + settings["jitter_s"] * torch.randn(d.shape, generator=rng)
            penalty = position_loss(net.from_frames(x * mask, noisy), target)
        losses["unlabeled"] = penalty
        total = total + settings["unlabeled_weight"] * penalty
    return total, losses
