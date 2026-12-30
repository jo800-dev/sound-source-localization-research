"""Three-dimensional pilot rooms, fixed array, and controlled sensor noise."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from threading import Lock

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from .acoustics import _real_array

SPEED_M_S = 343.0
MIN_Z_M, MAX_Z_M = 0.7, 2.1
MIN_RADIUS_M, MAX_RADIUS_M = 0.8, 2.1
MICROPHONES_M = np.array(
    [(x, y, z) for z in (1.1, 1.9) for x, y in ((-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4))]
)
MICROPHONES_M.setflags(write=False)
RIR_DURATION_S = 0.70
_MIN_DIMENSIONS = (2 * (MAX_RADIUS_M + 0.5), 2 * (MAX_RADIUS_M + 0.5), MAX_Z_M + 0.5)
_PRA_LOCK = Lock()
Samples = NDArray[np.float64]
NoiseGenerator = Callable[[np.random.Generator, tuple[int, int]], ArrayLike]


def _rng(seed: int) -> np.random.Generator:
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("A nonnegative integer seed is required")
    return np.random.default_rng(seed)


@dataclass(frozen=True, slots=True)
class RoomSpec:
    """One physical room. All six surfaces use the same energy absorption."""

    dimensions_m: tuple[float, float, float]
    target_rt60_s: float
    absorption: float
    max_order: int

    def __post_init__(self):
        dims = _real_array(self.dimensions_m, "dimensions_m")
        # Require at least 0.5 m clearance everywhere on the source annulus.
        if dims.shape != (3,) or np.any(dims < _MIN_DIMENSIONS):
            raise ValueError("Room dimensions do not allow the required boundary clearance")
        object.__setattr__(self, "dimensions_m", tuple(map(float, dims)))
        if not 0 < self.absorption < 1:
            raise ValueError("Energy absorption must lie strictly between zero and one")
        if not 0 < self.target_rt60_s < RIR_DURATION_S:
            raise ValueError("Target RT60 must fit within the common RIR window")
        if type(self.max_order) is not int or not 1 <= self.max_order <= 150:
            raise ValueError("Expected a positive pilot reflection order up to 150")


def sample_position(seed: int) -> tuple[float, float, float]:
    """Uniform volume in the specified cylindrical shell. Height is from the floor."""
    rng = _rng(seed)
    radius = math.sqrt(rng.uniform(MIN_RADIUS_M**2, MAX_RADIUS_M**2))
    angle = rng.uniform(0, 2 * math.pi)
    return radius * math.cos(angle), radius * math.sin(angle), float(rng.uniform(MIN_Z_M, MAX_Z_M))


def sample_room(
    seed: int,
    target_rt60_s: float,
    *,
    length_m=(5.5, 8.0),
    width_m=(5.5, 7.0),
    height_m=(2.7, 3.6),
) -> RoomSpec:
    """Sample dimensions and calibrate uniform absorption once per physical room."""
    rng = _rng(seed)
    bounds = _real_array([length_m, width_m, height_m], "room ranges")
    if bounds.shape != (3, 2) or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Each room range must be a (minimum, maximum) pair")
    if np.any(bounds[:, 0] < _MIN_DIMENSIONS):
        raise ValueError("Room range cannot guarantee boundary clearance")
    if isinstance(target_rt60_s, bool) or not 0 < target_rt60_s < RIR_DURATION_S:
        raise ValueError("Target RT60 must fit within the common RIR window")
    dims = rng.uniform(bounds[:, 0], bounds[:, 1])
    return _calibrate(tuple(map(float, dims)), float(target_rt60_s))


@lru_cache(maxsize=128)
def _calibrate(dims, target):
    # Eyring initial estimate of the logarithmic energy loss per reflection.
    inverse = 1.0 / np.array(dims)
    loss = 12 * math.log(10) / (SPEED_M_S * inverse.sum() * target)
    # Cauchy-Schwarz bound on wall crossings along rays up to c*target.
    order = math.ceil(SPEED_M_S * target * np.linalg.norm(inverse) + 3)
    room = RoomSpec(dims, target, -math.expm1(-loss), order)

    # A fixed calibration source avoids tuning individual labeled examples.
    _, measured = simulate_rirs(room, (1.4, 0.6, 1.5))
    valid = [value for value in measured if value is not None]
    if len(valid) < 6:
        raise ValueError("Insufficient measurable RIR decays for room calibration")
    correction = float(np.median(valid)) / target
    return replace(room, absorption=-math.expm1(-loss * correction))


def _t20(h: Samples, fs: int) -> float | None:
    """Broadband RT60 in seconds extrapolated from the -5 to -25 dB fit."""
    energy = np.cumsum(h[::-1] ** 2, dtype=np.float64)[::-1]
    if energy[0] <= 0:
        return None
    db = 10 * np.log10(np.maximum(energy / energy[0], 1e-30))
    indices = np.flatnonzero((db <= -5) & (db >= -25))
    # A strong direct path can skip a large part of this interval in one sample.
    if len(indices) < 3 or db[-1] > -25 or np.ptp(db[indices]) < 17:
        return None
    time = (indices - indices.mean()) / fs
    slope = np.dot(time, db[indices]) / np.dot(time, time)
    return float(-60 / slope) if slope < 0 else None


def simulate_rirs(
    room: RoomSpec, source_xyz_m: ArrayLike, sample_rate_hz: int = 16000
) -> tuple[Samples, tuple[float | None, ...]]:
    """Return eight time-aligned RIRs and channelwise T20 estimates in seconds."""
    import pyroomacoustics as pra

    xyz = _real_array(source_xyz_m, "source_xyz_m")
    if (
        xyz.shape != (3,)
        or not MIN_Z_M <= xyz[2] <= MAX_Z_M
        or not MIN_RADIUS_M - 1e-12 <= np.linalg.norm(xyz[:2]) <= MAX_RADIUS_M + 1e-12
    ):
        raise ValueError("Expected a point inside the source volume")
    if type(sample_rate_hz) is not int or not 8000 <= sample_rate_hz <= 192000:
        raise ValueError("Sample rate must be an integer from 8000 to 192000 Hz")
    center = np.array([room.dimensions_m[0] / 2, room.dimensions_m[1] / 2, 0.0])
    box = pra.ShoeBox(
        room.dimensions_m,
        fs=sample_rate_hz,
        max_order=room.max_order,
        materials=pra.Material(energy_absorption=room.absorption),
    )
    box.set_sound_speed(SPEED_M_S)
    box.add_microphone_array((MICROPHONES_M + center).T)
    box.add_source(center + xyz)
    # The reduction order in Pyroomacoustics changes float32 rounding.
    # Use a single RIR worker and parallelize over rooms in separate processes.
    with _PRA_LOCK:
        old_threads = pra.constants.get("num_threads")
        try:
            pra.constants.set("num_threads", 1)
            box.compute_rir()
        finally:
            pra.constants.set("num_threads", old_threads)

    # Never align or trim individual arrivals. Keep a common duration across rooms.
    n = round(RIR_DURATION_S * sample_rate_hz)
    result = np.zeros((len(MICROPHONES_M), n))
    for row, (impulse,) in zip(result, box.rir, strict=True):
        retained = min(n, len(impulse))
        row[:retained] = impulse[:retained]
    if not np.isfinite(result).all() or not np.any(result, axis=1).all():
        raise RuntimeError("Invalid room impulse response")
    return result, tuple(_t20(h, sample_rate_hz) for h in result)


def _channels(values: ArrayLike, name: str) -> Samples:
    signals = _real_array(values, name)
    if signals.ndim != 2 or len(signals) < 2 or not signals.size:
        raise ValueError(f"Expected {name} with shape [channels, samples]")
    return signals


def render(mono: ArrayLike, rir: ArrayLike) -> Samples:
    """Apply the RIRs to one stationary mono source by linear convolution."""
    source = _real_array(mono, "mono")
    if source.ndim != 1 or not source.size or not np.any(source):
        raise ValueError("A non-silent mono waveform is required")
    return fftconvolve(_channels(rir, "rir"), source[None, :], mode="full", axes=-1)


def add_noise(
    clean: ArrayLike, snr_db: float | None, seed: int, *, kind: str | NoiseGenerator = "white"
) -> tuple[Samples, float | None]:
    """Scale noise with one array-wide gain. A custom kind receives (rng, shape)."""
    signals = _channels(clean, "clean")
    if not callable(kind) and kind != "white":
        raise ValueError(f"Unknown noise kind {kind!r}")
    if snr_db is None:
        return signals.copy(), None
    if isinstance(snr_db, bool) or not math.isfinite(snr_db):
        raise ValueError("SNR must be finite or None")
    power = float(np.mean(signals**2))
    if power == 0:
        raise ValueError("Cannot define SNR for silent audio")
    rng = _rng(seed)
    noise = (
        _real_array(kind(rng, signals.shape), "noise")
        if callable(kind)
        else rng.standard_normal(signals.shape)
    )
    if noise.shape != signals.shape or not np.any(noise):
        raise ValueError("Expected non-silent noise with the same dimensions as the signals")
    try:
        scale = math.sqrt(power / float(np.mean(noise**2))) * 10 ** (-float(snr_db) / 20)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Noise scaling exceeds numerical precision") from exc
    noisy = signals + scale * noise
    residual_power = float(np.mean((noisy - signals) ** 2))
    if not 0 < residual_power < math.inf:
        raise ValueError("Noise power exceeds numerical precision")
    achieved = 10 * math.log10(power / residual_power)
    return noisy, achieved
