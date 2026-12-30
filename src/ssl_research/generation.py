"""Render one source and room at a time, committing each vector atomically."""

import json
import math
import resource
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .rooms import (
    MICROPHONES_M,
    RIR_DURATION_S,
    SPEED_M_S,
    RoomSpec,
    add_noise,
    render,
    simulate_rirs,
)
from .runs import sha256, write_json
from .sources import prepare_audio
from .spatial import localize

PAIRS = np.triu_indices(8, 1)
ARRAY_ID = "cube-080m-z150-m12345678"


def peak_mib() -> float:
    """Process high-water mark. macOS reports bytes, Linux reports KiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def jobs(plan: dict):
    for scene in plan["scenes"]:
        rt = scene["rt_index"]
        room = f"{scene['shape_id']}-r{rt}"
        yield {**scene, **plan["rooms"][room], "room_id": room}


def folder(job: dict) -> Path:
    return Path("samples") / job["scene_id"] / f"r{job['rt_index']}"


def reference_delays(xyz) -> np.ndarray:
    """For scoring only. The estimators do not receive xyz."""
    times = np.linalg.norm(MICROPHONES_M - xyz, axis=1) / SPEED_M_S
    i, j = PAIRS
    return times[j] - times[i]


def score(predictions: dict, xyz) -> dict:
    ref = reference_delays(xyz)
    result = {"reference_s": ref.tolist()}
    for method in ("multilateration", "srp"):
        p = predictions[f"{method}_xyz_m"]
        result[f"{method}_error_m"] = (
            None if p is None else float(np.linalg.norm(np.subtract(p, xyz)))
        )
    return result


def _snr(clean, noisy):
    return float(10 * np.log10(np.mean(clean**2) / np.mean((noisy - clean) ** 2)))


def _paths(job, i):
    return {
        "recording_id": f"{job['scene_id']}-r{job['rt_index']}-n{i}",
        "audio_path": str(folder(job) / f"n{i}.flac"),
        "rir_path": str(folder(job) / "rir.npy"),
    }


def generate_bundle(raw: Path, output: Path, job: dict, config: dict) -> float:
    """Generate one independently positioned example. Return worker peak memory in MiB."""
    fs = config["sample_rate_hz"]
    clip = raw / "audio" / job["filename"]
    if sha256(clip) != job["sha256"]:
        raise ValueError(f"Source changed after planning: {clip}")
    signal = prepare_audio(clip, fs)
    if len(signal) != 5 * fs:
        raise ValueError("ESC pilot expects full five-second sources")
    room = RoomSpec(**{k: job[k] for k in RoomSpec.__dataclass_fields__})
    impulse, channels = simulate_rirs(room, job["source_xyz_m"], fs)
    good = [t for t in channels if t is not None]
    clean = render(signal, impulse)
    level = config["snr_db"][job["noise_index"]]
    audio, _ = add_noise(clean, level, job["noise_seed"], kind=config["noise_kind"])
    gain = min(1.0, 0.95 / float(np.abs(audio).max()))
    group = output / folder(job)
    group.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=group.parent, prefix=".pending-") as tmp:
        staging = Path(tmp)
        np.save(staging / "rir.npy", impulse.astype("<f4"), allow_pickle=False)
        metadata = {
            **job,
            "microphones_m": MICROPHONES_M.tolist(),
            "array_id": ARRAY_ID,
            "speed_m_s": SPEED_M_S,
            "sample_rate_hz": fs,
            "frames": clean.shape[1],
            "duration_s": clean.shape[1] / fs,
            "rt60_channels_s": channels,
            "measured_rt60_s": float(np.median(good)) if good else None,
            "rir_sha256": sha256(staging / "rir.npy"),
            "gain": gain,
            "interpolation": config["interpolation"],
            "noise_kind": config["noise_kind"],
        }
        rows = []
        i = job["noise_index"]
        path = staging / f"n{i}.flac"
        sf.write(path, audio.T * gain, fs, subtype="PCM_24")
        decoded, rate = sf.read(path, dtype="float64")
        decoded = np.ascontiguousarray(decoded.T)
        if rate != fs or np.max(np.abs(decoded - audio * gain)) > 2**-22:
            raise ValueError("FLAC round trip outside 24-bit tolerance")
        original = clean * gain
        achieved = None if level is None else _snr(original, decoded)
        if level is not None and abs(achieved - level) > 0.01:
            raise ValueError(f"SNR mismatch after encoding: {achieved} dB")
        estimates = localize(decoded, fs, MICROPHONES_M, interpolation=config["interpolation"])
        rows.append(
            {
                **metadata,
                **_paths(job, i),
                "snr_db": level,
                "achieved_snr_db": achieved,
                "audio_sha256": sha256(path),
                **estimates,
                **score(estimates, job["source_xyz_m"]),
            }
        )
        write_json(staging / "records.json", {"rows": rows})
        (staging / "complete.sha256").write_text(sha256(staging / "records.json") + "\n")
        staging.rename(group)
    return peak_mib()


def read_bundle(output: Path, job: dict, config: dict, *, deep: bool = False) -> list[dict]:
    """Check record integrity on resume and optionally decode each audio file."""
    group = output / folder(job)
    if sha256(group / "records.json") != (group / "complete.sha256").read_text().strip():
        raise ValueError(f"Damaged checkpoint: {group}")
    rows = json.loads((group / "records.json").read_text())["rows"]
    fs = config["sample_rate_hz"]
    n = round(RIR_DURATION_S * fs)
    if len(rows) != 1:
        raise ValueError(f"Incomplete bundle: {group}")
    rir_path = group / "rir.npy"
    rir_hash = sha256(rir_path)
    if deep:
        impulse = np.load(rir_path, allow_pickle=False)
        if impulse.shape != (8, n) or not np.isfinite(impulse).all():
            raise ValueError(f"Invalid RIR: {group}")
        # Reflections can be stronger than the direct wave. Check the first arrival locally.
        import pyroomacoustics as pra

        distance = np.linalg.norm(MICROPHONES_M - job["source_xyz_m"], axis=1)
        arrivals = fs * distance / SPEED_M_S + pra.constants.get("frac_delay_length") // 2
        for h, t in zip(impulse, arrivals, strict=True):
            a = max(0, round(t) - 10)
            peak = a + np.argmax(np.abs(h[a : round(t) + 11]))
            if abs(peak - t) > 1.0 or abs(h[peak]) < 0.1 / distance.max():
                raise ValueError(f"RIR arrival inconsistency: {group}")
    for row in rows:
        i = job["noise_index"]
        level = config["snr_db"][i]
        expected = {
            **job,
            **_paths(job, i),
            "snr_db": level,
            "rir_sha256": rir_hash,
            "sample_rate_hz": fs,
            "frames": 5 * fs + n - 1,
            "array_id": ARRAY_ID,
            "microphones_m": MICROPHONES_M.tolist(),
            "interpolation": config["interpolation"],
        }
        if any(row[key] != v for key, v in expected.items()):
            raise ValueError(f"Checkpoint differs from plan: {group}")
        path = output / row["audio_path"]
        if sha256(path) != row["audio_sha256"]:
            raise ValueError(f"Corrupted recording: {path}")
        if not deep:
            continue
        audio, rate = sf.read(path, dtype="float64")
        if (
            rate != fs
            or audio.shape != (row["frames"], 8)
            or not np.isfinite(audio).all()
            or np.abs(audio).max() >= 1
            or np.any(np.ptp(audio, axis=0) == 0)
        ):
            raise ValueError(f"Invalid audio: {path}")
        if level is not None and not math.isclose(row["achieved_snr_db"], level, abs_tol=0.01):
            raise ValueError(f"Incorrect achieved SNR: {path}")
        if row["tdoas_s"] is not None:
            i1, i2 = PAIRS
            limit = np.linalg.norm(MICROPHONES_M[i1] - MICROPHONES_M[i2], axis=1) / SPEED_M_S
            delays = np.asarray(row["tdoas_s"])
            if delays.shape != (28,) or not np.all(np.abs(delays) <= limit + 1e-12):
                raise ValueError(f"Impossible measured delay: {path}")
        for key, value in score(row, job["source_xyz_m"]).items():
            if row[key] != value:
                raise ValueError(f"Invalid baseline score: {path}")
    return rows
