"""No external recordings, fit labels or pilot artifacts are needed."""

import json

import numpy as np
import pytest

from ssl_research import localization
from ssl_research.acoustics import estimate_tdoas, simulate_direct_path
from ssl_research.localization import gcc_curves, localize

MICS = np.array([[-0.4, -0.4, 1.5], [0.4, -0.4, 1.5], [0.4, 0.4, 1.5], [-0.4, 0.4, 1.5]])
FS = 16_000
PAIRS = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def direct(point):
    # The simulator uses room coordinates. Estimation uses centred coordinates.
    center = np.array([3.0, 2.5])
    return simulate_direct_path(MICS[:, :2] + center, point + center, FS, seed=27)


def reference(point):
    times = np.linalg.norm(MICS - [*point, 1.5], axis=1) / 343.0
    return times[PAIRS[:, 1]] - times[PAIRS[:, 0]]


@pytest.mark.parametrize(
    "point",
    [[0.65, 0.65], [-1.2, 1.5], [-0.9, -1.4], [1.8, -0.45], [0.8, 0], [0, -2.1]],
)
def test_direct_path_blind_localization(point):
    audio = direct(point)
    out = localize(audio, FS, MICS)
    json.dumps(out, allow_nan=False)
    assert not out["failures"]
    np.testing.assert_allclose(out["tdoas_s"], reference(point), rtol=0, atol=0.1 / FS)
    i, j = PAIRS.T
    assert np.all(np.abs(out["tdoas_s"]) <= np.linalg.norm(MICS[j] - MICS[i], axis=1) / 343)
    for method in ("multilateration", "srp"):
        pred = np.array(out[f"{method}_xy_m"])
        assert 0.8 - 1e-10 <= np.linalg.norm(pred) <= 2.1 + 1e-10
        assert np.linalg.norm(pred - point) < 0.05


def test_interpolation_preserves_signed_integer_lags_and_amplitudes():
    # Unequal channel gains and one reversed polarity. Each impulse is broadband.
    signals = np.zeros((4, 256))
    arrivals = np.array([90, 80, 100, 81])
    signals[np.arange(4), arrivals] = [2, 1, -0.5, 4]
    pairs, lags, curves = gcc_curves(signals, FS, MICS, interpolation=8)
    np.testing.assert_array_equal(pairs, PAIRS)
    expected = arrivals[pairs[:, 1]] - arrivals[pairs[:, 0]]
    peaks = np.argmax(np.abs(curves), axis=1)
    np.testing.assert_allclose(lags[peaks] * FS, expected)
    np.testing.assert_allclose(curves[np.arange(6), peaks], [1, -1, 1, -1, 1, -1])
    _, raw_lags, raw_curves = gcc_curves(signals, FS, MICS, interpolation=1)
    # The interpolated and raw windows can have different outermost lags.
    integer = np.isclose(lags * FS, np.round(lags * FS))
    locations = np.searchsorted(raw_lags, lags[integer])
    np.testing.assert_allclose(curves[:, integer], raw_curves[:, locations], atol=1e-12)


def test_fractional_delay_and_shared_features():
    audio = direct([-1.2, 1.5])
    pairs, fine = estimate_tdoas(audio, FS, MICS, interpolation=8)
    _, coarse = estimate_tdoas(audio, FS, MICS)
    expected = reference([-1.2, 1.5])
    np.testing.assert_array_equal(pairs, PAIRS)
    np.testing.assert_array_equal(fine, localize(audio, FS, MICS)["tdoas_s"])
    assert np.mean(abs(fine - expected)) < np.mean(abs(coarse - expected))


def test_srp_combines_secondary_peaks_without_committing_to_pair_maxima():
    # Spherical-wave delays correspond to one point. Stronger but mutually
    # inconsistent competing peaks are added independently on the six pairs.
    point = [1.2, -1.1]
    lags = np.arange(-430, 431) / (8 * FS)
    curves = np.exp(-0.5 * ((lags - reference(point)[:, None]) * FS / 0.4) ** 2)
    curves[np.arange(6), 430 + np.array([100, 220, -50, 115, -70, -125])] = 1.2
    assert np.all(curves.max(axis=1) > 1.0)
    pred = localization._srp_phat(lags, curves, MICS[:, :2])
    assert np.linalg.norm(pred - point) < 0.03


def test_ties_are_not_silently_broken_by_grid_order():
    identical = np.tile(np.arange(128.0), (4, 1))
    out = localize(identical, FS, MICS)
    assert out["tdoas_s"] == [0.0] * 6
    assert out["srp_xy_m"] is None and out["multilateration_xy_m"] is None
    assert set(out["failures"]) == {"srp", "multilateration"}


@pytest.mark.parametrize(
    "bad", [np.zeros((4, 100)), np.full((4, 100), np.nan), np.ones((2, 128)), np.eye(4)]
)
def test_failed_record_never_gets_placeholder_features(bad):
    out = localize(bad, FS, MICS)
    json.dumps(out, allow_nan=False)
    assert out["tdoas_s"] is None
    assert out["multilateration_xy_m"] is None and out["srp_xy_m"] is None
    assert set(out["failures"]) == {"gcc", "multilateration", "srp"}


@pytest.mark.parametrize("factor", [False, 0, 2.5, 33])
def test_invalid_interpolation(factor):
    with pytest.raises(ValueError, match="interpolation"):
        gcc_curves(np.eye(4), FS, MICS, interpolation=factor)


def test_independent_failures(monkeypatch):
    monkeypatch.setattr(localization, "_multilaterate", lambda *_: np.array([np.nan, 1]))
    out = localize(direct([0.8, 0.9]), FS, MICS)
    assert out["multilateration_xy_m"] is None
    assert set(out["failures"]) == {"multilateration"}
    assert out["srp_xy_m"] is not None and out["tdoas_s"] is not None
