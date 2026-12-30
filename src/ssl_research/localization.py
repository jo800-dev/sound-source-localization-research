"""Pilot near-field localization at the common source and array height.

Only the waveforms, rate, array and common search region enter the estimators.
No simulation labels, room identities or reference TDOAs are inputs.
"""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from .acoustics import _geometry, _pick_tdoas, gcc_curves

SPEED_M_S = 343.0
MIN_RADIUS_M, MAX_RADIUS_M = 0.8, 2.1
_I, _J = np.triu_indices(4, k=1)


def _positions(radii, angles):
    radius, angle = np.meshgrid(radii, angles, indexing="ij")
    xy = np.column_stack(((radius * np.cos(angle)).ravel(), (radius * np.sin(angle)).ravel()))
    return xy


def _range_differences(xy, mics):
    """Predicted ranges j − i at each trial point. Last axis indexes pairs."""
    distances = np.linalg.norm(xy[..., None, :] - mics, axis=-1)
    return distances[..., _J] - distances[..., _I]


@lru_cache(maxsize=4)
def _grid(flat_mics):
    """Reuse the same polar grid between clips with identical array geometry."""
    mics = np.asarray(flat_mics).reshape(4, 2)
    xy = _positions(np.linspace(MIN_RADIUS_M, MAX_RADIUS_M, 27), np.deg2rad(np.arange(0, 360, 0.5)))
    return xy, _range_differences(xy, mics)


def _best_index(scores, grid):
    if not np.all(np.isfinite(scores)):
        raise ValueError("Nonfinite localization score")
    best = np.argmax(scores)
    # Do not let row order silently resolve an exact spatial ambiguity.
    ties = np.isclose(scores, scores[best], rtol=0, atol=1e-12)
    if np.any(np.linalg.norm(grid[ties] - grid[best], axis=1) > 0.10):
        raise ValueError("Ambiguous maxima at widely separated positions")
    return best


def _multilaterate(tdoas_s, mics):
    """Fit all six range differences, starting at the best global grid point."""
    measured = SPEED_M_S * tdoas_s
    grid, candidates = _grid(tuple(mics.ravel()))
    scores = -np.sum((candidates - measured) ** 2, axis=1)
    x, y = grid[_best_index(scores, grid)]

    def point(polar):
        r, theta = polar
        return r * np.array([np.cos(theta), np.sin(theta)])

    fit = least_squares(
        lambda polar: _range_differences(point(polar), mics) - measured,
        [np.clip(np.hypot(x, y), MIN_RADIUS_M, MAX_RADIUS_M), np.arctan2(y, x)],
        bounds=([MIN_RADIUS_M, -np.inf], [MAX_RADIUS_M, np.inf]),
    )
    if not fit.success:
        raise ValueError(f"Range fit did not converge: {fit.message}")
    return point(fit.x)


def _srp_phat(lags_s, curves, mics):
    """Evaluate full signed GCCs at spherical wavefront delays on two grids."""

    def score(differences):
        delays = differences.T / SPEED_M_S
        return sum(np.interp(tau, lags_s, curve) for tau, curve in zip(delays, curves, strict=True))

    grid, candidates = _grid(tuple(mics.ravel()))
    x, y = grid[_best_index(score(candidates), grid)]
    radii = np.hypot(x, y) + np.linspace(-0.05, 0.05, 41)
    angles = np.arctan2(y, x) + np.deg2rad(np.linspace(-0.5, 0.5, 41))
    fine = _positions(np.unique(np.clip(radii, MIN_RADIUS_M, MAX_RADIUS_M)), angles)
    return fine[_best_index(score(_range_differences(fine, mics)), fine)]


def _valid_xy(xy):
    if not np.isfinite(xy).all() or not (
        MIN_RADIUS_M - 1e-10 <= np.linalg.norm(xy) <= MAX_RADIUS_M + 1e-10
    ):
        raise ValueError("Invalid coordinates outside the allowed annulus")
    return xy.tolist()


def localize(
    signals: ArrayLike,
    sample_rate_hz: int,
    microphones_m: ArrayLike,
    *,
    interpolation: int = 8,
) -> dict:
    """Return six waveform delays, two XY estimates and any failures as JSON-ready data.

    Microphone rows must be centred horizontally at the origin with common
    height. Pair order is (01, 02, 03, 12, 13, 23). Delays are in seconds.
    The two estimates are independent after the shared GCC-PHAT computation.
    """
    failures = {}
    result = {"tdoas_s": None, "multilateration_xy_m": None, "srp_xy_m": None, "failures": failures}
    try:
        mics = _geometry(microphones_m, sample_rate_hz)
        if len(mics) != 4 or (mics.shape[1] == 3 and np.ptp(mics[:, 2]) > 1e-8):
            raise ValueError("Expected four microphones at a common height")
        xy = mics[:, :2]
        if not np.allclose(xy.mean(axis=0), 0, atol=1e-8) or np.linalg.matrix_rank(xy) != 2:
            raise ValueError("Expected a centred non-collinear array")
        pairs, lags, curves = gcc_curves(
            signals, sample_rate_hz, mics, sound_speed_m_s=SPEED_M_S, interpolation=interpolation
        )
        if lags[-1] < np.linalg.norm(xy[_J] - xy[_I], axis=1).max() / SPEED_M_S:
            raise ValueError("Recording too short for full array delay range")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        failures.update(gcc=str(exc), multilateration="GCC unavailable", srp="GCC unavailable")
        return result

    try:
        measured = _pick_tdoas(pairs, lags, curves, mics, SPEED_M_S)
        result["tdoas_s"] = measured.tolist()
        result["multilateration_xy_m"] = _valid_xy(_multilaterate(measured, xy))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        if result["tdoas_s"] is None:
            failures["gcc"] = str(exc)
        failures["multilateration"] = str(exc)

    try:
        result["srp_xy_m"] = _valid_xy(_srp_phat(lags, curves, xy))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        failures["srp"] = str(exc)
    return result
