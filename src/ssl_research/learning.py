"""Small PyTorch checks and reusable loss/metric functions for 2-D localization."""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn


class DiagnosticCNN(nn.Module):
    """Exercise both input paths. The experiment architecture is still open."""

    def __init__(self, n_mics: int) -> None:
        super().__init__()
        if n_mics < 2:
            raise ValueError("TDOA requires at least two microphones")
        self.n_mics = n_mics
        self.n_pairs = n_mics * (n_mics - 1) // 2
        self.encoder = nn.Sequential(
            nn.Conv1d(n_mics, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(8 + self.n_pairs, 2)

    def forward(self, signals: Tensor, tdoas_s: Tensor) -> Tensor:
        """Fuse waveforms and all i<j delays in seconds to give [batch, 2]."""
        if signals.ndim != 3 or signals.shape[1] != self.n_mics or not signals.numel():
            raise ValueError(f"Expected nonempty signals [batch, {self.n_mics}, samples]")
        if tdoas_s.shape != (signals.shape[0], self.n_pairs):
            raise ValueError(f"Expected matching delays [batch, {self.n_pairs}]")
        features = torch.cat((self.encoder(signals), tdoas_s), dim=1)
        return self.head(features)


def mean_position_error_m(predicted_m: Tensor, target_m: Tensor) -> Tensor:
    """Mean of per-recording Euclidean distances in metres, with no broadcasting."""
    if (
        predicted_m.shape != target_m.shape
        or predicted_m.ndim != 2
        or predicted_m.shape[1] != 2
        or not predicted_m.numel()
    ):
        raise ValueError("Coordinates must have matching nonempty shapes [batch, 2]")
    for xy in (predicted_m, target_m):
        if not xy.is_floating_point() or not torch.isfinite(xy).all():
            raise ValueError("Coordinates must be finite floating-point values")
    return torch.linalg.vector_norm(predicted_m - target_m, dim=1).mean()


def _check_loss(name: str, value: Tensor) -> None:
    if not isinstance(value, Tensor) or value.ndim != 0 or not value.is_floating_point():
        raise ValueError(f"{name} loss must be a scalar floating-point tensor")
    if not torch.isfinite(value):
        raise ValueError(f"{name} loss must be finite")


def combined_loss(
    position_loss: Tensor,
    constraints: Mapping[str, tuple[float, Tensor]] | None = None,
) -> Tensor:
    """Add named (weight, penalty) terms to an arbitrary scalar position loss.

    Omit constraints for the control. Zero weights skip their terms entirely
    so a disabled term cannot change the result or its gradients.
    """
    _check_loss("position", position_loss)
    total = position_loss
    for name, (weight, penalty) in (constraints or {}).items():
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{name} weight must be finite and nonnegative")
        if weight == 0:
            continue
        _check_loss(name, penalty)
        if penalty.device != position_loss.device:
            raise ValueError(f"{name} penalty and position loss must share a device")
        total = total + weight * penalty
    if total is not position_loss:
        _check_loss("combined", total)
    return total
