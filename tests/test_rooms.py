"""Physical, numerical and replay checks for the Stage 2 pilot."""

import json
from dataclasses import asdict

import numpy as np
import pyroomacoustics as pra
import pytest

from ssl_research.rooms import (
    MICROPHONES_M,
    RoomSpec,
    _t20,
    add_noise,
    render,
    sample_position,
    sample_room,
    simulate_rirs,
)


def test_square_and_uniform_area():
    expected = [[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]]
    np.testing.assert_array_equal(MICROPHONES_M[:, :2], expected * 2)
    np.testing.assert_array_equal(MICROPHONES_M[:, 2], [1.1] * 4 + [1.9] * 4)
    assert sample_position(7) == sample_position(7)
    points = np.array([sample_position(seed) for seed in range(4000)])
    assert np.all((points[:, 2] >= 0.7) & (points[:, 2] <= 2.1))
    r2 = (points[:, :2] ** 2).sum(axis=1)
    assert (0.8**2 <= r2).all() and (r2 <= 2.1**2).all()
    # Uniform in area gives uniform r², unlike drawing radius uniformly.
    assert r2.mean() == pytest.approx((0.8**2 + 2.1**2) / 2, abs=0.06)
    angles = np.arctan2(points[:, 1], points[:, 0])
    bins, _ = np.histogram(angles, bins=8, range=(-np.pi, np.pi))
    assert np.all(np.abs(bins - 500) < 90)


def test_room_calibration_alignment_and_replay():
    before = pra.constants.get("num_threads")
    room = sample_room(2026, 0.2)
    assert room == RoomSpec(**json.loads(json.dumps(asdict(room))))
    assert 0 < room.absorption < 1
    assert min(room.dimensions_m[:2]) / 2 - 2.1 >= 0.5
    assert room.dimensions_m[2] - 1.5 >= 0.5
    xy = sample_position(43)
    h, decay = simulate_rirs(room, xy)
    replay, _ = simulate_rirs(room, xy)
    assert pra.constants.get("num_threads") == before
    np.testing.assert_array_equal(h, replay)
    assert h.shape == (8, 11200)
    assert np.median([d for d in decay if d]) == pytest.approx(room.target_rt60_s, rel=0.15)
    # Arrival times include a common fractional-delay filter offset.
    distance = np.linalg.norm(MICROPHONES_M - xy, axis=1)
    common_delay = pra.constants.get("frac_delay_length") // 2
    np.testing.assert_allclose(
        np.argmax(abs(h), axis=1), distance / 343 * 16000 + common_delay, atol=0.55
    )


def test_per_channel_short_decay_rejected():
    near = (0.8 / np.sqrt(2),) * 2 + (1.1,)
    _, values = simulate_rirs(sample_room(2026, 0.2), near)
    assert values[2] is None  # Too close to M3 for a full 20 dB fit.
    assert sum(v is not None for v in values) >= 6


def test_known_exponential_rt60():
    t = np.arange(16000) / 16000
    pressure = 10 ** (-3 * t / 0.48)
    assert _t20(pressure, 16000) == pytest.approx(0.48, abs=1e-4)
    assert _t20(np.zeros(100), 16000) is None
    assert _t20(np.array([0.0, 1.0, 0.0]), 16000) is None


def test_convolution_preserves_channel_gain_and_delay():
    mono = np.array([0.1, 0.8, -0.3, 0.2])
    rir = np.diag([1, 2, 3, 4])
    result = render(mono, rir)
    expected = [np.convolve(mono, h) for h in rir]
    np.testing.assert_allclose(result, expected, atol=1e-12)
    assert result.shape == (4, 7)


def test_array_wide_snr_and_noise_replay():
    clean = np.arange(1, 5)[:, None] * np.ones((1, 5000))
    unmodified, snr = add_noise(clean, None, 99)
    np.testing.assert_array_equal(unmodified, clean)
    assert snr is None
    for db in (-5, 0, 5, 20):
        noisy, snr = add_noise(clean, db, 99)
        assert snr == pytest.approx(db)
        np.testing.assert_array_equal(noisy, add_noise(clean, db, 99)[0])
        assert not np.array_equal(noisy, add_noise(clean, db, 98)[0])
        residual = noisy - clean
        power = np.mean(residual**2, axis=1)
        assert power.max() / power.min() < 1.2
        assert np.max(abs(np.corrcoef(residual) - np.eye(4))) < 0.08

    # Identical seed pairs the same standardized noise across the pilot levels.
    low = add_noise(clean, 5, 99)[0] - clean
    high = add_noise(clean, 20, 99)[0] - clean
    np.testing.assert_allclose(low, high * 10 ** (15 / 20), atol=1e-14)

    def shared_noise(rng, shape):
        return np.tile(rng.normal(size=shape[1]), (shape[0], 1))

    mixed, _ = add_noise(clean, 10, 99, kind=shared_noise)
    np.testing.assert_allclose((mixed - clean)[0], (mixed - clean)[3], atol=1e-14)


def test_room_and_source_validation():
    for ranges in ({"length_m": (4, 6)}, {"width_m": (9, 7)}, {"height_m": (1.6, 3)}):
        with pytest.raises(ValueError):
            sample_room(14, 0.2, **ranges)
    with pytest.raises(ValueError):
        sample_room(22, 0.9)
    with pytest.raises(ValueError):
        sample_position(-42)
    room = sample_room(2026, 0.2)
    for xy in ((2.11, 0, 1), (0.79, 0, 1), (1, 0, 3), (1, np.nan, 1), (1, 0)):
        with pytest.raises(ValueError):
            simulate_rirs(room, xy)


def test_reject_invalid_noise_inputs():
    audio = np.ones((4, 10))
    with pytest.raises(ValueError):
        add_noise(audio, np.nan, 99)
    with pytest.raises(ValueError):
        add_noise(audio, 0, 99, kind="unknown")
    with pytest.raises(ValueError):
        add_noise(audio, 0, 99, kind=lambda rng, shape: np.zeros(shape))
    with pytest.raises(ValueError):
        add_noise(audio * 0, 5, 99)
