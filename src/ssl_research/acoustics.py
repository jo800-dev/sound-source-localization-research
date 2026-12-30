"""Direct-path test fixture and pairwise GCC-PHAT measurements in SI units."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import irfft, next_fast_len, rfft


def _real_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    data = np.asarray(values)
    if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return data.astype(np.float64, copy=False)


def _geometry(microphones_m: ArrayLike, sample_rate_hz: int) -> NDArray[np.float64]:
    if (
        isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, (int, np.integer))
        or sample_rate_hz <= 0
    ):
        raise ValueError("sample_rate_hz must be a positive integer")
    mics = _real_array(microphones_m, "microphones_m")
    if mics.ndim != 2 or mics.shape[0] < 2 or mics.shape[1] not in (2, 3):
        raise ValueError("Expected at least two microphone positions, one row per channel")
    if len(np.unique(mics, axis=0)) != len(mics):
        raise ValueError("Microphone positions must be distinct")
    return mics


def simulate_direct_path(
    microphones_m: ArrayLike, source_m: ArrayLike, sample_rate_hz: int, *, seed: int
) -> NDArray[np.float64]:
    """Return [channels, samples] for a short, seeded diagnostic without echoes.

    Input positions are (x, y) in metres. All devices share height 1.5 m in a
    6 × 5 × 3 m room. These fixture values are for checking the pipeline only.
    """
    import pyroomacoustics as pra

    mics = _geometry(microphones_m, sample_rate_hz)
    source = _real_array(source_m, "source_m")
    if source.shape != (2,) or mics.shape[1] != 2:
        raise ValueError("Direct-path diagnostic expects (x, y) positions")
    positions = np.vstack((mics, source))
    if np.any(positions <= 0) or np.any(positions >= [6.0, 5.0]):
        raise ValueError("All positions must be strictly inside the diagnostic room")
    if np.any(np.all(mics == source, axis=1)):
        raise ValueError("The source cannot coincide with a microphone")

    room = pra.ShoeBox([6.0, 5.0, 3.0], fs=int(sample_rate_hz), max_order=0)
    room.set_sound_speed(343.0)
    room.add_microphone_array(np.vstack((mics.T, np.full(len(mics), 1.5))))
    excitation = np.random.default_rng(seed).standard_normal(1024)
    room.add_source([*source, 1.5], signal=excitation)
    room.simulate()
    return np.asarray(room.mic_array.signals, dtype=np.float64)


def gcc_curves(
    signals: ArrayLike,
    sample_rate_hz: int,
    microphones_m: ArrayLike,
    *,
    sound_speed_m_s: float = 343.0,
    interpolation: int = 8,
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    """Return pair indices, common lags in seconds and signed GCC-PHAT curves.

    For i < j the lag is arrival_j − arrival_i. All curves cover the largest
    array delay. Peak selection below enforces the individual pair limits.
    """
    mics = _geometry(microphones_m, sample_rate_hz)
    if not np.isfinite(sound_speed_m_s) or sound_speed_m_s <= 0:
        raise ValueError("sound_speed_m_s must be positive and finite")
    if type(interpolation) is not int or not 1 <= interpolation <= 32:
        raise ValueError("interpolation must be an integer between 1 and 32")
    samples = _real_array(signals, "signals")
    if samples.ndim != 2 or len(samples) != len(mics) or samples.shape[1] < 2:
        raise ValueError("Expected [channels, samples] matching the microphone array")
    if np.any(np.ptp(samples, axis=1) == 0):
        raise ValueError("A silent or constant channel has no measurable delay")

    # Zero-pad to prevent circular wraparound. Reuse one FFT per channel.
    n_samples = samples.shape[1]
    n_fft = next_fast_len(2 * n_samples - 1, real=True)
    spectra = rfft(samples, n=n_fft, axis=1)
    pairs = np.column_stack(np.triu_indices(len(mics), k=1))
    spacing = np.linalg.norm(mics[pairs[:, 1]] - mics[pairs[:, 0]], axis=1)
    rate = sample_rate_hz * interpolation
    limit = min(
        int(np.ceil(spacing.max() / sound_speed_m_s * rate)), (n_samples - 1) * interpolation
    )
    lags = np.arange(-limit, limit + 1)
    curves = np.empty((len(pairs), len(lags)))
    for index, (i, j) in enumerate(pairs):
        cross = spectra[j] * spectra[i].conj()
        magnitude = np.abs(cross)
        valid = magnitude > np.finfo(float).eps * magnitude.max()
        if not np.any(valid):
            raise ValueError(f"No common signal energy for microphones {i} and {j}")
        cross[~valid] = 0
        cross[valid] /= magnitude[valid]
        # Fourier interpolation. The old Nyquist bin becomes a conjugate pair.
        if interpolation > 1 and n_fft % 2 == 0:
            cross[-1] *= 0.5
        correlation = irfft(cross, n=n_fft * interpolation)
        curves[index] = correlation[lags] * interpolation
    if not np.isfinite(curves).all():
        raise ValueError("Nonfinite GCC-PHAT curve")
    return pairs, lags / rate, curves


def _pick_tdoas(pairs, lags_s, curves, mics, sound_speed_m_s):
    seconds = np.empty(len(pairs))
    center = len(lags_s) // 2
    for index, (i, j) in enumerate(pairs):
        bound_s = np.linalg.norm(mics[j] - mics[i]) / sound_speed_m_s
        limit = min(int(np.ceil(bound_s / lags_s[center + 1])), center)
        window = slice(center - limit, center + limit + 1)
        scores = np.abs(curves[index, window])
        # A peak entirely outside this window can leave just FFT roundoff.
        if scores.max() <= 1e-12:
            raise ValueError(f"No measurable peak within the delay bound for {i} and {j}")
        peak = lags_s[window][np.argmax(scores)]
        seconds[index] = np.clip(peak, -bound_s, bound_s)
    return seconds


def estimate_tdoas(
    signals: ArrayLike,
    sample_rate_hz: int,
    microphones_m: ArrayLike,
    *,
    sound_speed_m_s: float = 343.0,
    interpolation: int = 1,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """GCC-PHAT from [channels, samples]. Return i < j and arrival_j − arrival_i in s.

    Microphone rows are (x, y) or (x, y, z) in metres. The default grid is
    one sample. Clip the outermost bin to the physical separation / speed.
    """
    pairs, lags, curves = gcc_curves(
        signals,
        sample_rate_hz,
        microphones_m,
        sound_speed_m_s=sound_speed_m_s,
        interpolation=interpolation,
    )
    seconds = _pick_tdoas(
        pairs, lags, curves, np.asarray(microphones_m, dtype=float), sound_speed_m_s
    )
    return pairs, seconds
