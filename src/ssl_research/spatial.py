"""Near-field 3D estimators. Only the array, common search volume and audio are inputs."""

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from .acoustics import _pick_tdoas, gcc_curves
from .rooms import MAX_RADIUS_M, MAX_Z_M, MICROPHONES_M, MIN_RADIUS_M, MIN_Z_M, SPEED_M_S

LEFT, RIGHT = np.triu_indices(8, 1)


def cartesian(polar):
    r, theta, z = np.asarray(polar).T
    return np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=-1)


def differences(polar):
    distances = np.linalg.norm(cartesian(polar)[..., None, :] - MICROPHONES_M, axis=-1)
    return distances[..., RIGHT] - distances[..., LEFT]


def _grid(r, theta, z):
    return np.stack(np.meshgrid(r, theta, z, indexing="ij"), axis=-1).reshape(-1, 3)


@lru_cache(maxsize=1)
def coarse():
    """Common grid of possible points, generated without trial-level labels."""
    points = _grid(
        np.linspace(MIN_RADIUS_M, MAX_RADIUS_M, 14),
        np.deg2rad(np.arange(360)),
        np.linspace(MIN_Z_M, MAX_Z_M, 29),
    )
    return points, np.ascontiguousarray(differences(points).T)


def _best(points, values):
    if not np.isfinite(values).all():
        raise ValueError("Invalid spatial score")
    i = int(np.argmax(values))
    ties = np.flatnonzero(np.abs(values - values[i]) <= 1e-12)
    if (
        len(ties) > 1
        and np.max(np.linalg.norm(cartesian(points[ties]) - cartesian(points[i]), axis=1)) > 0.1
    ):
        raise ValueError("Ambiguous spatial estimates")
    return points[i]


def multilaterate(tdoas_s):
    """Fit spherical range differences in metres within the source volume."""
    observed = np.asarray(tdoas_s) * SPEED_M_S
    if observed.shape != (28,) or not np.isfinite(observed).all():
        raise ValueError("Expected 28 finite delays")
    candidates, deltas = coarse()
    costs = sum((d - v) ** 2 for d, v in zip(deltas, observed, strict=True))
    initial = _best(candidates, -costs)
    fit = least_squares(
        lambda p: differences(p) - observed,
        initial,
        bounds=([MIN_RADIUS_M, -np.inf, MIN_Z_M], [MAX_RADIUS_M, np.inf, MAX_Z_M]),
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("3D fit did not converge")
    return cartesian(fit.x).tolist()


def srp(lags, curves):
    """Sum signed GCC-PHAT values at candidate spherical-wave delays."""

    def search(points, deltas):
        score = sum(
            np.interp(d, lags * SPEED_M_S, curve) for d, curve in zip(deltas, curves, strict=True)
        )
        return _best(points, score)

    center = search(*coarse())
    width = np.array([0.1, np.deg2rad(1), 0.05])
    for _ in range(3):
        r, a, z = center[:, None] + width[:, None] * np.linspace(-1, 1, 9)
        points = _grid(
            np.unique(np.clip(r, MIN_RADIUS_M, MAX_RADIUS_M)),
            a,
            np.unique(np.clip(z, MIN_Z_M, MAX_Z_M)),
        )
        center = search(points, differences(points).T)
        width /= 4
    return cartesian(center).tolist()


def localize(signals, sample_rate_hz, microphones_m=MICROPHONES_M, *, interpolation=4):
    if not np.array_equal(microphones_m, MICROPHONES_M):
        raise ValueError("This baseline requires the fixed cube and channel order")
    failures = {}
    row = {"failures": failures, "tdoas_s": None, "multilateration_xyz_m": None, "srp_xyz_m": None}
    try:
        pairs, lags, curves = gcc_curves(
            signals,
            sample_rate_hz,
            MICROPHONES_M,
            interpolation=interpolation,
            sound_speed_m_s=SPEED_M_S,
        )
        if lags[-1] < np.sqrt(3) * 0.8 / SPEED_M_S:
            raise ValueError("Audio too short to cover the cube")
    except (ValueError, FloatingPointError) as exc:
        failures.update(gcc=str(exc), multilateration="GCC unavailable", srp="GCC unavailable")
        return row
    try:
        delays = _pick_tdoas(pairs, lags, curves, MICROPHONES_M, SPEED_M_S)
        row["tdoas_s"] = delays.tolist()
        row["multilateration_xyz_m"] = multilaterate(delays)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        if row["tdoas_s"] is None:
            failures["gcc"] = str(exc)
        failures["multilateration"] = str(exc)
    try:
        row["srp_xyz_m"] = srp(lags, curves)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        failures["srp"] = str(exc)
    return row
