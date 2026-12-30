"""Differentiable penalties and proper rotations of the calibrated microphone cube."""

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
import torch
from torch import nn

from ..learning import combined_loss
from ..rooms import MICROPHONES_M
from .audit import PAIRS
from .model import position_loss

GROUPS = {
    "C": (),
    "E1": ("energy",),
    "E2": ("drr",),
    "E3": ("rotation",),
    "E4": ("energy", "drr", "rotation"),
    "E12": ("energy", "drr"),
    "E13": ("energy", "rotation"),
    "E23": ("drr", "rotation"),
    "A": (),
}


@dataclass(frozen=True)
class Rotation:
    matrix: torch.Tensor
    channels: torch.Tensor
    pairs: torch.Tensor
    signs: torch.Tensor

    def xyz(self, positions):
        center = positions.new_tensor([0, 0, 1.5])
        return (positions - center) @ self.matrix.to(positions).T + center

    def inputs(self, signals, delays):
        return (
            signals.index_select(1, self.channels.to(signals.device)),
            delays.index_select(1, self.pairs.to(delays.device)) * self.signs.to(delays),
        )


def make_rotation(matrix):
    r = np.asarray(matrix)
    if (
        r.shape != (3, 3)
        or not np.array_equal(r.T @ r, np.eye(3))
        or not np.isclose(np.linalg.det(r), 1)
    ):
        raise ValueError("Expected a proper cube rotation")
    cube = MICROPHONES_M - MICROPHONES_M.mean(axis=0)
    # A sensor at site i after an active rotation reads the old site R^-1 m_i.
    old = np.argmin(np.linalg.norm((cube @ r)[:, None, :] - cube, axis=-1), axis=1)
    if not np.allclose(cube[old], cube @ r):
        raise ValueError("Rotation does not permute the cube")
    left, right = PAIRS
    lookup = np.zeros((8, 8), dtype=int)
    lookup[left, right] = lookup[right, left] = np.arange(28)
    i, j = old[left], old[right]
    return Rotation(
        torch.tensor(r),
        torch.tensor(old),
        torch.tensor(lookup[i, j]),
        torch.tensor(np.where(i < j, 1, -1)),
    )


def cube_rotations():
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            r = np.eye(3, dtype=int)[list(order)] * np.array(signs)[:, None]
            if np.linalg.det(r) > 0:
                yield make_rotation(r)


# Preserve floor-relative heights and the allowed source annulus. Exclude the identity.
YAW = tuple(
    r for r in cube_rotations() if r.matrix[2, 2] == 1 and not torch.equal(r.matrix, torch.eye(3))
)


def squared_ranges(pred):
    delta = pred[:, None, :] - pred.new_tensor(MICROPHONES_M)[None, :, :]
    return delta.square().sum(-1).clamp_min(0.05**2)


def pair_values(levels):
    i, j = PAIRS
    return levels[:, i] - levels[:, j]


def observed_energy_db(pred, energy_db):
    """Profile out a common diffuse floor in measured powers, without using true distances."""
    inv = squared_ranges(pred).reciprocal()
    contrast = inv / inv.mean(1, keepdim=True) - 1
    obs = torch.pow(10.0, energy_db / 10)
    relative = obs / obs.mean(1, keepdim=True) - 1
    # y = 1 + alpha (u-1), alpha the array-wide direct fraction in [0,1].
    fraction = (
        (relative * contrast).sum(1, keepdim=True)
        / contrast.square().sum(1, keepdim=True).clamp_min(1e-6)
    ).clamp(0, 1)
    return 10 * torch.log10((1 + fraction * contrast).clamp_min(1e-6))


def robust_db(expected, observed):
    residual = pair_values(expected - observed) / 3.0
    return nn.functional.smooth_l1_loss(
        residual, torch.zeros_like(residual), reduction="none"
    ).mean(1)


def energy_loss(pred, energy_db):
    return robust_db(observed_energy_db(pred, energy_db), energy_db).mean()


def drr_loss(pred, drr_db, quality):
    """Only differences are identifiable. Suppress unreliable coherence estimates."""
    geometric = -10 * torch.log10(squared_ranges(pred))
    return (quality.square() * robust_db(geometric, drr_db)).mean()


def rotation_loss(rotated_prediction, pred, rotation):
    return torch.linalg.vector_norm(rotated_prediction - rotation.xyz(pred), dim=-1).mean()


def objective(net, batch, group, weights, rotation):
    """All terms use the original fit batch. A is a separate supervised augmentation control."""
    frames, delays, truth, energy, drr, quality = batch
    pred = net.from_frames(frames, delays)
    position = position_loss(pred, truth)
    active = {k: weights[k] for k in GROUPS[group] if weights[k] != 0}
    penalties = {}
    if "energy" in active:
        penalties["energy"] = energy_loss(pred, energy)
    if "drr" in active:
        penalties["drr"] = drr_loss(pred, drr, quality)
    if "rotation" in active or group == "A":
        transformed = net.from_frames(*rotation.inputs(frames, delays))
        if group == "A":
            position = (position + position_loss(transformed, rotation.xyz(truth))) / 2
        else:
            penalties["rotation"] = rotation_loss(transformed, pred, rotation)
    total = combined_loss(position, {k: (active[k], v) for k, v in penalties.items()})
    return total, {"position": position, **penalties}
