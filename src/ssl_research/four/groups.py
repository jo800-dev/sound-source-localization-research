"""Four matched objectives for a future pilot. No optimizer, updates or trainer."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from ..rooms import SPEED_M_S
from ..stage3.audit import require
from ..stage3.model import CubeCNN, position_loss
from .data import Labeled, Unlabeled

# Names are local to this study. Never use the earlier Stage 3 loss registry.
TERMS = {"C": (), "E1": ("temporal",), "E2": ("subset",), "E3": ("temporal", "subset")}


@dataclass(frozen=True)
class Weights:
    """Explicit coefficients. Establish values before a pilot, not from validation scores."""

    conventional: float
    temporal: float
    subset: float

    def __post_init__(self):
        require(
            all(
                math.isfinite(x) and x > 0 for x in (self.conventional, self.temporal, self.subset)
            ),
            "All coefficients must be finite and positive",
        )


class ViewCNN(CubeCNN):
    """Shared envelope encoder and 3D head with an explicit 8-bit presence mask."""

    def __init__(self):
        super().__init__()
        self.head[0] = nn.Linear(16 + 28 + 8, 64)
        left, right = torch.triu_indices(8, 8, 1)
        self.register_buffer("left", left)
        self.register_buffer("right", right)

    def from_frames(self, frames, tdoas_s, present=None):
        n = len(frames)
        require(
            n > 0
            and frames.ndim == 3
            and frames.shape[1] == 8
            and frames.shape[2] in (28, 160)
            and tdoas_s.shape == (n, 28),
            "Invalid view",
        )
        if present is None:
            present = torch.ones((n, 8), dtype=torch.bool, device=frames.device)
        require(
            present.shape == (n, 8)
            and present.dtype == torch.bool
            and torch.all(present.sum(1) >= 7),
            "Expected seven or eight microphones",
        )
        # Recompute common scale using retained channels only. Drop every incident pair.
        x = frames.masked_fill(~present[:, :, None], 0)
        power = x.square().sum((1, 2)) / (present.sum(1) * x.shape[2])
        x = x / power.clamp_min(1e-20).sqrt()[:, None, None]
        both = present[:, self.left] & present[:, self.right]
        delays = tdoas_s.masked_fill(~both, 0) * (SPEED_M_S / 0.8)
        encoded = self.encoder(torch.log1p(x))
        return self.origin + self.head(torch.cat([encoded, delays, present.to(x)], dim=1))


@dataclass(frozen=True)
class Views:
    full: torch.Tensor
    windows: torch.Tensor
    subsets: torch.Tensor
    valid: torch.Tensor


def predict_views(net, signals, *, perturb=None):
    """Use one full view, five 1 s windows and all eight leave-one-out subsets."""
    n = len(signals.frames)
    device = signals.frames.device
    require(signals.valid.shape == (n, 5) and signals.valid.dtype == torch.bool, "Window mask")
    keep = ~torch.eye(8, dtype=torch.bool, device=device)
    masks = keep.repeat(n, 1)

    def predict(x, d, m=None):
        if perturb is not None:
            # Fixed, group-independent perturbations, following the previous U control.
            time = torch.rand((len(x), 1, x.shape[-1]), generator=perturb, device=device) >= 0.1
            d = d + torch.randn(d.shape, generator=perturb, device=device, dtype=d.dtype) * (
                0.5 / 16000
            )
            x = x * time
        return net.from_frames(x, d, m)

    full = predict(signals.frames, signals.delays)
    windows = predict(signals.windows.flatten(0, 1), signals.window_delays.flatten(0, 1)).reshape(
        n, 5, 3
    )
    subsets = predict(
        signals.frames.repeat_interleave(8, 0), signals.delays.repeat_interleave(8, 0), masks
    ).reshape(n, 8, 3)
    return Views(full, windows, subsets, signals.valid)


def temporal_loss(windows, valid):
    """Mean squared 3D spread within each recording that has >=2 reliable windows."""
    count = valid.sum(1)
    mask = valid[:, :, None]
    selected = windows.masked_fill(~mask, 0)
    mean = selected.sum(1) / count.clamp_min(1)[:, None]
    err = (selected - mean[:, None, :]).masked_fill(~mask, 0)
    spread = err.square().sum((1, 2)) / count.clamp_min(1)
    eligible = count >= 2
    return spread.masked_fill(~eligible, 0).sum() / eligible.sum().clamp_min(1)


def subset_loss(full, subsets):
    return (subsets - full[:, None, :]).square().sum(-1).mean()


def consistency(clean, noisy):
    """Same perturbation task in every arm. Never compare two different views here."""

    def squared(a, b):
        return (a.detach() - b).square().sum(-1)

    windows = squared(clean.windows, noisy.windows).masked_fill(~clean.valid, 0)
    total = (
        squared(clean.full, noisy.full)
        + squared(clean.subsets, noisy.subsets).sum(1)
        + windows.sum(1)
    )
    return (total / (1 + clean.subsets.shape[1] + clean.valid.sum(1))).mean()


def objective(net, group, labeled, unlabeled, weights, *, rng):
    """Return a scalar and detached component diagnostics, without taking a training step.

    Every group has exactly the same prediction passes. Additional constraints operate
    on the unlabeled pool. The supervised anchor uses full labeled recordings.
    """
    require(group in TERMS and isinstance(weights, Weights), "Unknown group or weights")
    require(isinstance(labeled, Labeled) and isinstance(unlabeled, Unlabeled), "Wrong data roles")
    require(isinstance(rng, torch.Generator), "Pass an independent matched generator")
    pred = net.from_frames(labeled.signals.frames, labeled.signals.delays)
    clean = predict_views(net, unlabeled)
    noisy = predict_views(net, unlabeled, perturb=rng)
    values = dict(
        position=position_loss(pred, labeled.xyz),
        conventional=consistency(clean, noisy),
        temporal=temporal_loss(clean.windows, clean.valid),
        subset=subset_loss(clean.full, clean.subsets),
    )
    total = values["position"] + weights.conventional * values["conventional"]
    for name in TERMS[group]:
        total = total + getattr(weights, name) * values[name]
    return total, {k: v.detach() for k, v in values.items()}
