"""Resumable fixed-array dataset generation. No model or learning code."""

import argparse
import fcntl
import io
import json
import os
import platform
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pyroomacoustics as pra
import scipy
import soundfile as sf

from ..acoustics import estimate_tdoas
from ..constraint_measure import window_delays
from ..layout_preview import RAW
from ..room_layouts import DESIGNS, RATE, calibrate, direct_peak_errors
from ..rooms import MICROPHONES_M, SPEED_M_S, add_noise, render
from ..runs import sha256, write_json
from ..sources import prepare_audio
from ..stage3.audit import require
from ..stage3.signals import envelope
from .plan import ROOT, SIZES, build

LAYOUTS = {d.name: d for d in DESIGNS}
LEFT, RIGHT = np.triu_indices(8, 1)
INCIDENCE = np.eye(8)[RIGHT] - np.eye(8)[LEFT]
AUDIT = ROOT / "audit"


def read(path):
    return json.loads(path.read_text())


def identity():
    base = Path(__file__).resolve().parents[1]
    files = (
        "four/render",
        "four/plan",
        "acoustics",
        "constraint_measure",
        "design",
        "room_layouts",
        "rooms",
        "layout_preview",
        "sources",
        "stage3/signals",
        "runs",
    )
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pra=pra.__version__,
        soundfile=sf.__version__,
        libsndfile=sf.__libsndfile_version__,
        microphones_m=MICROPHONES_M.tolist(),
        speed_m_s=SPEED_M_S,
        rate=RATE,
        code={name: sha256(base / (name + ".py")) for name in files},
    )


def freeze():
    """Bind every artifact to one allocation and one generator."""
    plan = build()
    plan["identity"] = identity()
    AUDIT.mkdir(exist_ok=True)
    path = AUDIT / "simulation.json"
    if path.exists():
        require(
            plan == read(path),
            "Different allocation, code, library or input. Keep this run separate.",
        )
    else:
        require(not (ROOT / "recordings").exists(), "Missing run identity")
        write_json(path, plan)
    return plan, sha256(path)


@lru_cache(maxsize=8)
def mono(filename, checksum):
    src = RAW / filename
    require(src.parent == RAW and sha256(src) == checksum, "Changed input")
    signal = prepare_audio(src, RATE)
    require(signal.shape == (80000,), "Expected 5 s mono source")
    return signal


def features(x):
    """Signal-only full recording and one-second views. No coordinates or ID inputs."""
    _, d = estimate_tdoas(x, RATE, MICROPHONES_M, interpolation=4)
    power, windows = window_delays(x)
    paths = windows * SPEED_M_S
    consistent = (abs(paths - (paths @ INCIDENCE / 8) @ INCIDENCE.T) <= 0.02).sum(axis=1) >= 24
    valid = (power >= 0.01) & consistent & np.isfinite(windows).all(axis=1)
    # Equal-duration RMS bins of about 35.7 ms, matching the full envelope's resolution.
    clips = x[:, :80000].reshape(8, 5, RATE).transpose(1, 0, 2)
    edges = np.linspace(0, RATE, 29, dtype=int)
    bins = np.add.reduceat(clips**2, edges[:-1], axis=2) / np.diff(edges)
    rms = np.sqrt(bins / np.maximum(bins.mean(axis=(1, 2), keepdims=True), 1e-20))
    values = dict(
        frames=envelope(x),
        delays=d.astype("<f4"),
        windows=rms.astype("<f4"),
        window_delays=np.nan_to_num(windows, nan=0.0).astype("<f4"),
        valid=valid,
    )
    require(all(np.isfinite(a).all() for a in values.values()), "Invalid features")
    return values


def encode(clean, snr, seed):
    audio, _ = add_noise(clean, snr, seed)
    gain = min(1.0, 0.95 / np.max(np.abs(audio)))
    buf = io.BytesIO()
    sf.write(buf, audio.T * gain, RATE, format="FLAC", subtype="PCM_24")
    buf.seek(0)
    readback, rate = sf.read(buf, always_2d=True)
    decoded = np.ascontiguousarray(readback.T)
    require(
        rate == RATE
        and decoded.shape == (8, 91199)
        and np.max(abs(decoded - audio * gain)) <= 2**-22,
        "Encoding mismatch",
    )
    actual = None
    if snr is not None:
        signal = clean * gain
        actual = float(10 * np.log10(np.mean(signal**2) / np.mean((decoded - signal) ** 2)))
        require(abs(actual - snr) < 0.01, "Encoded SNR outside tolerance")
    return buf.getvalue(), decoded, float(gain), actual


def directory(row):
    key = row["id"]
    return ROOT / "recordings" / row["pool"] / key[:2] / key


def verified(folder, key, signature):
    path = folder / "record.json"
    require(sha256(path) == (folder / "complete.sha256").read_text().strip(), "Record changed")
    info = read(path)
    require(
        info["id"] == key
        and info["plan"] == signature
        and all(sha256(folder / k) == v for k, v in info["files"].items())
        and set(info["files"]) == {"audio.flac", "features.npz"},
        "Unmatched artifacts",
    )
    return info


def make(row, source, signature):
    key = row["id"]
    folder = directory(row)
    if folder.exists():
        verified(folder, key, signature)
        return True
    folder.parent.mkdir(parents=True, exist_ok=True)
    signal = mono(source["filename"], source["sha256"])
    room = calibrate(LAYOUTS[row["room"]], row["rt"])
    rir, decays = room.simulate_rirs(row["xyz"])
    flac, x, gain, actual = encode(render(signal, rir), row["snr"], row["noise_seed"])
    obs = features(x)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".render-") as name:
        tmp = Path(name)
        (tmp / "audio.flac").write_bytes(flac)
        np.savez(tmp / "features.npz", **obs)
        info = dict(
            id=key,
            plan=signature,
            gain=gain,
            achieved_snr_db=actual,
            peak_error_samples=float(abs(direct_peak_errors(rir, row["xyz"])).max()),
            calibration_s=room.calibration_rt60_s,
            absorption_scale=room.scale,
            rt60_channels_s=decays,
            valid_windows=int(obs["valid"].sum()),
            files={k: sha256(tmp / k) for k in ("audio.flac", "features.npz")},
        )
        write_json(tmp / "record.json", info)
        (tmp / "complete.sha256").write_text(sha256(tmp / "record.json") + "\n")
        tmp.rename(folder)
    return False


def execute(workers):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, signature = freeze()
        rows = plan["rows"]
        total = len(rows)
        cached = sum(directory(r).exists() for r in rows)
        require(
            shutil.disk_usage(ROOT).free > (total - cached) * 2_400_000 + 3_000_000_000,
            "Low disk space",
        )
        start = perf_counter()
        counts = dict.fromkeys(SIZES, 0)
        generated = 0

        def status():
            elapsed = perf_counter() - start
            n = sum(counts.values())
            eta = elapsed * max(total - cached - generated, 0) / generated if generated else None
            write_json(
                ROOT / "render.json",
                dict(
                    finished=n == total,
                    plan=signature,
                    workers=workers,
                    checked=counts,
                    total=total,
                    elapsed_s=elapsed,
                    eta_s=eta,
                    existing=cached,
                    updated=datetime.now(UTC).isoformat(),
                ),
            )
            if n % 100 == 0 or n in (1, 10, 30):
                print(
                    n, total, round(elapsed), "seconds, ETA", round(eta) if eta else "-", flush=True
                )

        status()
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for pool in SIZES:
                tasks = {
                    executor.submit(make, r, plan["sources"][r["clip"]], signature): r["id"]
                    for r in rows
                    if r["pool"] == pool
                }
                try:
                    for f in as_completed(tasks):
                        if not f.result():
                            generated += 1
                        counts[pool] += 1
                        n = sum(counts.values())
                        if n % 10 == 0 or n == 1:
                            status()
                except BaseException:
                    print("Check run before resuming", flush=True)
                    for f in tasks:
                        f.cancel()
                    raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        require(1 <= args.workers <= (os.cpu_count() or 1), "Invalid worker count")
        execute(args.workers)
    else:
        print("Verified allocation", len(build()["rows"]), SIZES)
