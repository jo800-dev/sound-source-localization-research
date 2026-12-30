"""Prepare mono excitations and index ESC-50 without altering the raw dataset."""

import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.fft import rfft, rfftfreq
from scipy.signal import resample_poly

from .runs import sha256

_SILENCE = 1e-10


def _read_mono(path: Path, fs: int) -> tuple[NDArray[np.float64], int, NDArray[np.float64]]:
    """Read original samples and make a separate zero-mean, band-limited copy."""
    if type(fs) is not int or not 1000 <= fs <= 192000:
        raise ValueError("Output rate must be an integer between 1000 and 192000 Hz")
    raw, rate = sf.read(path, dtype="float64")
    if raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite, nonempty mono audio in {path}")
    signal = raw - raw.mean()
    if rate != fs:
        divisor = math.gcd(fs, rate)
        signal = resample_poly(signal, fs // divisor, rate // divisor)
        signal -= signal.mean()
    return raw, rate, signal


def prepare_audio(path: Path, fs: int = 16000) -> NDArray[np.float64]:
    """Return a full-length mono excitation. Apply one gain before room simulation."""
    _, _, signal = _read_mono(path, fs)
    peak = float(np.max(np.abs(signal)))
    if peak <= _SILENCE:
        raise ValueError(f"Silent or constant source: {path}")
    return signal * (0.9 / peak)


def assess_source(path: Path, fs: int = 16000) -> dict:
    """Measure one source. Contrast and persistence are review cues, not SNR or RT60."""
    raw, rate, x = _read_mono(path, fs)
    peak = float(np.max(np.abs(x)))
    row = {
        "sha256": sha256(path),
        "original_rate_hz": rate,
        "duration_s": len(raw) / rate,
        "prepared_rate_hz": fs,
        "prepared_samples": len(x),
        "raw_peak": float(np.max(np.abs(raw))),
        "near_full_scale_fraction": float(np.mean(np.abs(raw) >= 0.999)),
        "eligible": peak > _SILENCE,
        "flags": "",
        "gain": None,
        "frame_contrast_db": None,
        "post_peak_db": None,
        "bandwidth_90_hz": None,
    }
    if not row["eligible"]:
        row["flags"] = "silent_or_constant"
        return row
    row["gain"] = 0.9 / peak
    x *= row["gain"]

    # Equal 20 ms frames for ESC clips. Count the actual samples in a partial frame.
    starts = np.arange(0, len(x), round(fs * 0.02))
    power = np.add.reduceat(x * x, starts) / np.diff(np.append(starts, len(x)))
    relative = power / power.max()
    db = 10 * np.log10(np.maximum(relative, 1e-12))
    low, high = np.percentile(db, [10, 90])
    row["frame_contrast_db"] = float(high - low)
    index = int(np.argmax(relative))
    if index + 15 <= len(relative):
        post = relative[index + 5 : index + 15].mean()
        row["post_peak_db"] = 10 * math.log10(max(float(post), 1e-12))

    cumulative = np.cumsum(np.abs(rfft(x)) ** 2)
    lower, upper = np.searchsorted(cumulative, cumulative[-1] * np.array([0.05, 0.95]))
    frequencies = rfftfreq(len(x), 1 / fs)
    row["bandwidth_90_hz"] = float(frequencies[upper] - frequencies[lower])
    flags = []
    if row["near_full_scale_fraction"] >= 0.001:
        flags.append("check_clipping")
    if row["frame_contrast_db"] < 8:
        flags.append("low_contrast")
    if row["post_peak_db"] is None:
        flags.append("short_after_peak")
    elif row["post_peak_db"] > -15:
        flags.append("persistent_energy")
    if row["bandwidth_90_hz"] < 500:
        flags.append("narrow_band")
    row["flags"] = ",".join(flags)
    return row


def scan_esc50(root: Path, fs: int = 16000, *, subset: bool = False) -> list[dict]:
    """Read ESC-50, optionally filtering the ESC-10 flag. Keep all takes under one Freesound ID."""
    root = Path(root).resolve(strict=True)
    records = []
    filenames = set()
    source_folds = {}
    with (root / "meta/esc50.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"filename", "fold", "target", "category", "esc10", "src_file", "take"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing required ESC-50 metadata columns")
        for row in reader:
            if subset and row["esc10"] == "False":
                continue
            if row["esc10"] not in ("True", "False") or not all(row[key] for key in required):
                raise ValueError(f"Invalid ESC-50 metadata at line {reader.line_num}")
            name, source, take = row["filename"], row["src_file"], row["take"]
            fold, target = int(row["fold"]), int(row["target"])
            if (
                not source.isdecimal()
                or not take.isalpha()
                or not 1 <= fold <= 5
                or not 0 <= target < 50
                or name != f"{fold}-{source}-{take}-{target}.wav"
                or name in filenames
            ):
                raise ValueError(f"Invalid or duplicate ESC filename: {name}")
            filenames.add(name)
            if subset and source_folds.setdefault(source, fold) != fold:
                raise ValueError(f"Freesound source crosses folds: {source}")
            path = (root / "audio" / name).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"ESC audio outside dataset root: {name}")
            records.append(
                {
                    "filename": name,
                    "category": row["category"],
                    "target": target,
                    "fold": fold,
                    "src_file": source,
                    "take": take,
                    "source_clip_id": f"freesound-{source}",
                    # This upstream credit has an extra "d" in the legacy OGG name.
                    "attribution_key": (
                        "5-141683-Ad.ogg"
                        if name == "5-141683-A-35.wav"
                        else f"{fold}-{source}-{take}.ogg"
                    ),
                    **assess_source(path, fs),
                }
            )
    if not records:
        raise ValueError("No ESC recordings found")
    return sorted(records, key=lambda row: row["filename"])


def scan_esc10(root: Path, fs: int = 16000) -> list[dict]:
    return scan_esc50(root, fs, subset=True)
