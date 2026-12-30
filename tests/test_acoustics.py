import numpy as np
import pytest

from ssl_research.acoustics import estimate_tdoas, simulate_direct_path


def test_gcc_sign_order_gain_and_wraparound():
    # Impulses span more than half the window, so an unpadded FFT wraps.
    signals = np.zeros((3, 32))
    signals[[0, 1, 2], [3, 26, 1]] = [1.0, 0.5, 4.0]
    pairs, seconds = estimate_tdoas(signals, 16_000, [[0, 0], [1, 0], [0, 1]])
    np.testing.assert_array_equal(pairs, [[0, 1], [0, 2], [1, 2]])
    np.testing.assert_allclose(seconds * 16_000, [23, -2, -25])


def test_gcc_restricts_peak_search_to_geometry():
    signals = np.zeros((2, 64))
    signals[0, 5] = 1.0
    signals[1, 7] = 0.6
    signals[1, 19] = 1.0  # Stronger echo outside the allowed lag.
    _, seconds = estimate_tdoas(signals, 10_000, [[0, 0], [0.1, 0]], sound_speed_m_s=320)
    np.testing.assert_allclose(seconds * 10_000, [2.0])


def test_gcc_outer_bin_obeys_physical_limit():
    signals = np.zeros((2, 32))
    signals[[0, 1], [4, 7]] = 1.0
    _, seconds = estimate_tdoas(signals, 10_000, [[0, 0], [0.1, 0]])
    np.testing.assert_allclose(seconds, [0.1 / 343.0])


def test_gcc_does_not_report_roundoff_as_a_peak():
    signals = np.zeros((2, 64))
    signals[[0, 1], [3, 40]] = 1.0
    with pytest.raises(ValueError, match="No measurable peak"):
        estimate_tdoas(signals, 16_000, [[0, 0], [0.1, 0]])


def test_direct_path_matches_geometry_and_replays():
    mics = np.array([[2.9, 2.4], [3.1, 2.4], [3.1, 2.6], [2.9, 2.6]])
    source = [1.2, 3.5]
    fs = 16_000
    signals = simulate_direct_path(mics, source, fs, seed=7)
    assert signals.shape[0] == 4 and signals.dtype == np.float64
    np.testing.assert_array_equal(signals, simulate_direct_path(mics, source, fs, seed=7))
    assert not np.array_equal(signals, simulate_direct_path(mics, source, fs, seed=8))
    pairs, seconds = estimate_tdoas(signals, fs, mics)
    arrivals = np.linalg.norm(mics - source, axis=1) / 343.0
    expected = arrivals[pairs[:, 1]] - arrivals[pairs[:, 0]]
    np.testing.assert_allclose(seconds, expected, rtol=0, atol=1 / fs)


@pytest.mark.parametrize(
    "signals, fs, mics, speed",
    [
        ([[0, 0], [1, 2]], 16_000, [[0, 0], [1, 0]], 343),
        ([[1, 2], [1, np.nan]], 16_000, [[0, 0], [1, 0]], 343),
        ([[1, 2]], 16_000, [[0, 0], [1, 0]], 343),
        ([[1, 2], [1, 2]], 0, [[0, 0], [1, 0]], 343),
        ([[1, 2], [1, 2]], 16_000, [[0, 0], [0, 0]], 343),
        ([[1, 2], [1, 2]], 16_000, [[0, 0], [1, 0]], np.inf),
    ],
)
def test_gcc_rejects_invalid_inputs(signals, fs, mics, speed):
    with pytest.raises(ValueError):
        estimate_tdoas(signals, fs, mics, sound_speed_m_s=speed)


@pytest.mark.parametrize("source", [[1, 1], [1, 5], [1, 1, 1]])
def test_direct_path_checks_geometry(source):
    with pytest.raises(ValueError):
        simulate_direct_path([[1, 1], [2, 1]], source, 16_000, seed=7)
