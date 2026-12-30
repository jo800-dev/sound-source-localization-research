"""One shared regressor. Public forward accepts full eight-channel sound in channel order."""

import torch
from torch import nn

from ..rooms import MICROPHONES_M, SPEED_M_S
from .signals import FRAME, N_FRAMES


class CubeCNN(nn.Module):
    """Log RMS envelopes from all microphones and measured j-i delays in seconds."""

    def __init__(self):
        super().__init__()
        self.register_buffer("origin", torch.tensor(MICROPHONES_M.mean(0), dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv1d(8, 16, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(44, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3)
        )

    def forward(self, signals, tdoas_s):
        if signals.ndim != 3 or signals.shape[1:] != (8, 91199):
            raise ValueError("Expected [batch,8,91199] full recordings")
        x = nn.functional.pad(signals, (0, 1)).reshape(-1, 8, N_FRAMES, FRAME)
        power = x.square().mean(-1)
        rms = (power / power.mean((1, 2), keepdim=True).clamp_min(1e-20)).sqrt()
        return self.from_frames(rms, tdoas_s)

    def from_frames(self, frames, tdoas_s):
        """Same computation with the fixed, parameter-free front end cached."""
        if frames.ndim != 3 or frames.shape[1:] != (8, N_FRAMES) or not frames.shape[0]:
            raise ValueError("Expected [batch,8,160] envelope frames")
        if tdoas_s.shape != (frames.shape[0], 28):
            raise ValueError("Expected [batch,28] GCC delays")
        embedding = self.encoder(torch.log1p(frames))
        # Nondimensionalize by a cube edge travel time, not statistics learned on validation.
        relative = self.head(torch.cat((embedding, tdoas_s * (SPEED_M_S / 0.8)), dim=1))
        return self.origin + relative


def distances(predicted, truth):
    if (
        predicted.ndim != 2
        or predicted.shape[1] != 3
        or predicted.shape != truth.shape
        or not len(truth)
    ):
        raise ValueError("Expected matching XYZ arrays [batch,3]")
    return torch.linalg.vector_norm(predicted - truth, dim=1)


def position_loss(predicted, truth):
    """Huber on radial error in metres. Linear beyond 8 cm."""
    r = distances(predicted, truth)
    return nn.functional.smooth_l1_loss(r, torch.zeros_like(r), beta=0.08)
