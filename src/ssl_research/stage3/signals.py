"""Fixed recording-local measurements. This module never receives a room or a label."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d

RATE = 16000
FRAME = 570
N_FRAMES = 160
LEFT, RIGHT = np.triu_indices(8, 1)
DESIGN = np.eye(8)[LEFT] + np.eye(8)[RIGHT]


def envelope(audio):
    """Full-recording temporal RMS, 8 x 160. One common gain retains channel ratios."""
    if audio.shape != (8, 91199) or not np.isfinite(audio).all():
        raise ValueError("Expected a finite 8 by 91199 waveform at 16 kHz")
    power = np.pad(audio, ((0, 0), (0, 1))).reshape(8, N_FRAMES, FRAME)
    power = np.square(power).mean(axis=-1)
    if power.mean() <= 0:
        raise ValueError("Silent recording")
    return np.sqrt(power / power.mean()).astype(np.float32)


def arrival_offsets(delays):
    """Robust, zero-mean arrival times from measured j-i lags, using two-edge paths."""
    delta = np.zeros((8, 8))
    delta[LEFT, RIGHT] = delays
    delta -= delta.T
    # median over intermediates m of (t_m-t_i)+(t_j-t_m)
    repaired = np.median(delta[:, :, None] + delta[None, :, :], axis=1)
    return repaired.mean(0)


def direct_fraction(cov):
    """Fit off-diagonal Cij ≈ ai aj to a noise-corrected, delay-aligned covariance."""
    total = np.diag(cov).clip(min=1e-10)
    pairs = cov[LEFT, RIGHT] / np.sqrt(total[LEFT] * total[RIGHT])
    target = np.log(pairs.clip(0.005, 0.999))
    weights = np.clip(pairs / 0.06, 0, 1)
    # Log-amplitude model with a small ridge at log(0.5) for disconnected channels.
    base = weights.copy()
    for _ in range(4):
        a = DESIGN.T * weights
        log_amp = np.linalg.solve(a @ DESIGN + 0.01 * np.eye(8), a @ target + 0.01 * np.log(0.5))
        residual = DESIGN @ log_amp - target
        weights = base / np.maximum(1, abs(residual) / 0.2)
    ratio = np.exp(2 * log_amp).clip(0.01, 0.97)
    consistency = np.mean(weights) * np.mean((log_amp < 0) & (log_amp > -2.3))
    return ratio, consistency


def acoustic_levels(audio, delays, rate=RATE):
    """Compute per-mic dB levels and a blind coherent-to-residual DRR proxy.

    The last 100 ms of the common decay tail estimates additive stationary noise.
    Only a shared spectral filter is used. No transfer function or true geometry enters.
    """
    audio = np.asarray(audio, dtype=np.float64)
    delays = np.asarray(delays, dtype=np.float64)
    if (
        rate != RATE
        or audio.ndim != 2
        or audio.shape[0] != 8
        or audio.shape[1] < rate
        or delays.shape != (28,)
        or not np.isfinite(delays).all()
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Malformed multichannel observation")
    audio = audio - audio.mean(1, keepdims=True)
    power = np.mean(audio**2, axis=1)
    if power.min() <= 0:
        raise ValueError("Unusable channel")
    noise = np.mean(audio[:, -rate // 10 :] ** 2, axis=1)
    corrected = (power - noise).clip(min=0.02 * power)
    energy_db = 10 * np.log10(corrected / corrected.mean())
    n = audio.shape[1]
    size = next_fast_len(n + 256, real=True)
    offsets = arrival_offsets(delays)
    x = rfft(audio, n=size, axis=-1)
    freq = np.fft.rfftfreq(size, 1 / rate)
    avg = np.mean(abs(x) ** 2, axis=0) / n
    smooth = uniform_filter1d(avg, size=round(100 * size / rate))
    # Reduce tonal dominance and reject bins dominated by the white sensor floor.
    floor = max(float(noise.mean()), float(avg.mean()) * 1e-5)
    weights = np.clip(1 - floor / np.maximum(smooth, floor), 0, 1) ** 2 / np.maximum(
        smooth, max(floor, float(avg.mean()) * 0.015)
    )
    weights[(freq < 500) | (freq > 6500)] = 0
    if weights.sum() <= 0:
        return energy_db, np.zeros(8), 0.0
    weights /= weights.mean()
    x *= np.sqrt(weights)[None, :] * np.exp((2j * np.pi * offsets[:, None]) * freq[None, :])
    aligned = irfft(x, n=size, axis=-1)
    cov = (aligned @ aligned.T) / n
    variances = np.diag(cov).copy()
    residual = np.maximum(variances - noise * weights.sum() * 2 / size, 0.02 * variances)
    np.fill_diagonal(cov, residual)
    cov /= max(float(residual.mean()), 1e-30)
    frac, confidence = direct_fraction(cov)
    drr_db = 10 * np.log10(frac / (1 - frac))
    # Effective bandwidth (Hz) and fraction of reliable measured lags.
    spectrum = weights * (smooth - noise.mean()).clip(min=0)
    bandwidth = spectrum.sum() ** 2 / max(np.sum(spectrum**2), 1e-30) * rate / size
    consistent = np.mean(abs(delays - (offsets[RIGHT] - offsets[LEFT])) < 1.5 / rate)
    quality = confidence * consistent * min(1, bandwidth / 1500)
    return energy_db, drr_db, float(quality)


def measure(arg):
    path, delays = arg
    audio, rate = sf.read(Path(path), dtype="float64", always_2d=True)
    if rate != RATE:
        raise ValueError("Wrong sample rate")
    audio = np.ascontiguousarray(audio.T)
    return envelope(audio), *acoustic_levels(audio, delays)
