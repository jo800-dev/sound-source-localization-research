"""Device selection, random seeds and runtime information shared across runs."""

import math
import platform
import random
import sys
import warnings
from importlib.metadata import version

import numpy as np
import torch

from .config import DEVICES

PACKAGES = (
    "ssl-research",
    "torch",
    "numpy",
    "scipy",
    "pyroomacoustics",
    "soundfile",
    "pandas",
    "matplotlib",
)


def seed_everything(seed: int) -> None:
    """Seed the main process. Pass the seed explicitly to new NumPy generators."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected an integer seed in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def availability() -> dict[str, bool]:
    return {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }


def _probe(device: str) -> None:
    """Require a working convolution and gradient, not just a driver flag."""
    x = torch.ones(1, 2, 32, device=device, requires_grad=True)
    kernel = torch.ones(2, 2, 3, device=device)
    result = torch.nn.functional.conv1d(x, kernel).mean()
    result.backward()
    # A float32 Metal reduction can differ by a few units in the last place.
    if not math.isclose(result.item(), 6.0, rel_tol=1e-6):
        raise RuntimeError(f"Convolution check failed: expected 6, got {result.item()}")
    expected = torch.tensor([1, 2] + [3] * 28 + [2, 1]) / 30
    if x.grad is None or not torch.allclose(x.grad.cpu(), expected, rtol=1e-5):
        raise RuntimeError("Convolution gradient check failed")


def select_device(requested: str = "auto") -> torch.device:
    """Prefer a usable accelerator. Explicit device choices must work or fail."""
    if requested not in DEVICES:
        raise ValueError(f"Unknown device {requested!r}")
    for name, available in availability().items():
        if not available or requested not in ("auto", name):
            continue
        try:
            _probe(name)
        except (RuntimeError, NotImplementedError) as exc:
            if requested != "auto" or name == "cpu":
                raise
            warnings.warn(f"{name} probe failed, trying another device: {exc}", stacklevel=2)
        else:
            return torch.device(name)
    raise RuntimeError(f"Requested device {requested!r} unavailable. Try --device cpu.")


def environment(device: torch.device) -> dict:
    return {
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in PACKAGES},
        "available": availability(),
        "device": str(device),
        "torch_cpu_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
