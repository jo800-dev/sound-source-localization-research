"""Small acoustic fixtures without access to the development cache or any CNN."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from ssl_research import constraint_checks as cc
from ssl_research.constraint_measure import window_delays
from ssl_research.generation import reference_delays

CFG = dict(
    activity_relative_power=0.01,
    cycle_tolerance_m=0.02,
    min_good_pairs=24,
    offsets_m=[0.05, 0.1, 0.2, 0.4],
)
POINTS = np.array([[1.1, 0.4, 1.9], [-1.2, -0.5, 1.0]])


def test_projection_sign_and_curvature_ambiguity():
    delays = cc.expected(POINTS)
    np.testing.assert_allclose(delays[0], reference_delays(POINTS[0]) * 343, atol=1e-12)
    np.testing.assert_allclose(cc.BASELINES.T @ cc.CURVATURE, 0, atol=1e-12)
    assert np.linalg.matrix_rank(cc.CURVATURE) == 4
    axial = cc.expected(np.array([[1.0, 0.0, 1.5], [1.4, 0.0, 1.5]]))
    np.testing.assert_allclose(axial @ cc.CURVATURE, 0, atol=1e-12)
    assert np.linalg.norm(delays @ cc.CURVATURE) > 0.01
    assert cc.reliable(delays, CFG).all()
    delays[:, 1] += 1.0
    assert not cc.reliable(delays, CFG).any()


def test_range_gradient_correction_and_derivative():
    paths = cc.expected(POINTS)
    for d in [-0.2, 0.2]:
        p, valid = cc.offsets(POINTS, "range", d)
        assert valid.all()

        def value(e, p=p):
            x = cc.offsets(p, "range", e)[0]
            return np.mean(((cc.expected(x) - paths) @ cc.CURVATURE) ** 2, axis=1)

        slope = cc.range_slope(p, paths)
        np.testing.assert_allclose(slope, (value(1e-6) - value(-1e-6)) / 2e-6, atol=1e-10)
        assert (slope * d > 0).all()


def test_all_masks_and_displacements():
    for k in (6, 7):
        masks = list(combinations(range(8), k))
        assert len(masks) == (28 if k == 6 else 8)
        for m in masks:
            assert cc.pairs(m).sum() == k * (k - 1) // 2
            assert np.linalg.matrix_rank(cc.BASELINES[cc.pairs(m)]) == 3
    assert set(cc.TETRA[0]).isdisjoint(cc.TETRA[1])
    with pytest.raises(ValueError, match="Coplanar"):
        cc.bearing(cc.expected(POINTS), (0, 1, 2, 3))
    for axis in ("range", "azimuth", "height"):
        for d in CFG["offsets_m"]:
            p, _ = cc.offsets(POINTS, axis, d)
            np.testing.assert_allclose(np.linalg.norm(p - POINTS, axis=1), d)
    assert not cc.offsets(POINTS, "height", 0.4)[1][0]


def test_time_windows_are_independent_and_ignore_silence():
    audio = np.zeros((8, 91199))
    for i in range(8):
        audio[i, 100 + i] = 1
        audio[i, 16100 - i] = 1
        audio[i, -1] = 100
    power, t = window_delays(audio)
    np.testing.assert_array_equal(power, [1, 1, 0, 0, 0])
    assert t[0, 0] == pytest.approx(1 / 16000)
    assert t[1, 0] == pytest.approx(-1 / 16000)
    assert np.isnan(t[2:]).all()


def test_stationary_views_and_wrong_position_control():
    frame = pd.DataFrame(
        dict(group=["fixture"] * 2, room=["A"] * 2, clip=["a"] * 2, rt=[0.2] * 2, position=[1, 2])
    )
    full = cc.expected(POINTS)
    windows = np.repeat(full[:, None, :], 5, axis=1)
    power = np.ones((2, 5))
    active, quality = cc.diagnostics(frame, POINTS, full, power, windows, CFG)
    assert (frame.time_stable == 1).all() and (frame.time_swapped == 0).all()
    scores = cc.compare(POINTS, full, windows, active, quality, CFG)
    assert (scores.curvature_win == 1).all() and (scores.tdoa_win == 1).all()
    # If two views agree on a wrong direction, stability alone still gives full credit.
    windows = windows[::-1].copy()
    power[1, 1:] = 0
    cc.diagnostics(frame, POINTS, full, power, windows, CFG)
    assert frame.time_good[0] == 0 and frame.time_stable[0] == 1
    assert np.isnan(frame.time_stable[1])
