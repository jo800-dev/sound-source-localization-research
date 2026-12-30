"""Render only the second position of each development clip. No model or test data."""

import argparse
import fcntl
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from ..acoustics import estimate_tdoas
from ..design import seed_for
from ..rooms import MICROPHONES_M, RoomSpec, add_noise, render, sample_position, simulate_rirs
from ..runs import sha256, write_json
from ..sources import prepare_audio
from .audit import ROOT, WORK, records, require

OUT = WORK / "two-positions"
MASTER = 20261229
RATE = 16000
RAW = Path("data/raw/ESC-50/audio")


def read(path):
    return json.loads(path.read_text())


def plan():
    manifest = ROOT / "train_manifest.jsonl"
    require(
        sha256(manifest) == read(WORK / "audit.json")["training_sha256"],
        "Development manifest changed",
    )
    inputs = list(records(manifest))
    require(len(inputs) == 1200 and all(r["split"] == "train" for r in inputs), "Development only")
    jobs = []
    for row in inputs:
        path = ROOT / row["audio_path"]
        src = path.parent
        require(
            sha256(src / "records.json") == (src / "complete.sha256").read_text().strip(),
            "Changed metadata",
        )
        (old,) = read(src / "records.json")["rows"]
        require(
            old["split"] == "train"
            and old["block"] in (1, 2, 3)
            and all(
                old[k] == row[k]
                for k in ("recording_id", "room_id", "source_clip_id", "audio_path")
            )
            and old["source_xyz_m"] == [row[k] for k in ("x_m", "y_m", "z_m")]
            and old["microphones_m"] == MICROPHONES_M.tolist()
            and old["sample_rate_hz"] == RATE
            and old["interpolation"] == 4
            and old["noise_kind"] == "white"
            and old["speed_m_s"] == 343,
            "Unexpected source",
        )
        key = old["recording_id"]
        pos_seed = seed_for(MASTER, "position-2", key)
        jobs.append(
            dict(
                parent=key,
                id=key + "-p2",
                block=old["block"],
                upload=row["source_clip_id"],
                filename=old["filename"],
                source_hash=old["sha256"],
                room=old["room_id"],
                room_spec={k: old[k] for k in RoomSpec.__dataclass_fields__},
                original_audio=str(path),
                original_hash=old["audio_sha256"],
                original_rir=str(ROOT / old["rir_path"]),
                original_rir_hash=old["rir_sha256"],
                original_xyz=old["source_xyz_m"],
                original_delays=old["tdoas_s"],
                xyz=list(sample_position(pos_seed)),
                position_seed=pos_seed,
                snr_db=old["snr_db"],
                noise_seed=seed_for(MASTER, "noise-2", key),
            )
        )
    for k in ("parent", "filename", "source_hash"):
        require(len({j[k] for j in jobs}) == 1200, f"Duplicate {k}")
    require(
        len({tuple(j[k]) for j in jobs for k in ("original_xyz", "xyz")}) == 2400, "Duplicate XYZ"
    )
    owners = {}
    for j in jobs:
        require(owners.setdefault(j["upload"], j["block"]) == j["block"], "Upload crosses blocks")
    return jobs


def make(job):
    folder = OUT / "samples" / job["id"]
    clip = RAW / job["filename"]
    require(
        sha256(clip) == job["source_hash"]
        and sha256(Path(job["original_audio"])) == job["original_hash"]
        and sha256(Path(job["original_rir"])) == job["original_rir_hash"],
        "Original changed",
    )
    if folder.exists():
        metadata = read(folder / "record.json")
        require(
            metadata["job"] == job
            and sha256(folder / "audio.flac") == metadata["audio_sha256"]
            and sha256(folder / "rir.npy") == metadata["rir_sha256"]
            and sha256(folder / "record.json") == (folder / "complete.sha256").read_text().strip(),
            "Existing placement changed",
        )
        return
    mono = prepare_audio(clip, RATE)
    rir, rt = simulate_rirs(RoomSpec(**job["room_spec"]), job["xyz"], RATE)
    clean = render(mono, rir)
    audio, _ = add_noise(clean, job["snr_db"], job["noise_seed"])
    gain = min(1.0, 0.95 / float(np.abs(audio).max()))
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".pending-") as tmp:
        staging = Path(tmp)
        np.save(staging / "rir.npy", rir.astype("<f4"), allow_pickle=False)
        path = staging / "audio.flac"
        sf.write(path, audio.T * gain, RATE, subtype="PCM_24")
        decoded, rate = sf.read(path, dtype="float64")
        decoded = np.ascontiguousarray(decoded.T)
        require(
            rate == RATE
            and decoded.shape == (8, 91199)
            and np.max(np.abs(decoded - audio * gain)) <= 2**-22,
            "Encoding failed",
        )
        achieved = None
        if job["snr_db"] is not None:
            achieved = float(
                10 * np.log10(np.mean((clean * gain) ** 2) / np.mean((decoded - clean * gain) ** 2))
            )
            require(abs(achieved - job["snr_db"]) < 0.01, "Incorrect SNR")
        _, delays = estimate_tdoas(decoded, rate, MICROPHONES_M, interpolation=4)
        require(np.isfinite(delays).all() and delays.shape == (28,), "Invalid measured delays")
        write_json(
            staging / "record.json",
            dict(
                job=job,
                rt60_channels_s=rt,
                gain=gain,
                achieved_snr_db=achieved,
                audio_sha256=sha256(path),
                rir_sha256=sha256(staging / "rir.npy"),
                tdoas_s=delays.tolist(),
            ),
        )
        (staging / "complete.sha256").write_text(sha256(staging / "record.json") + "\n")
        staging.rename(folder)


def run(workers):
    (OUT / "samples").mkdir(exist_ok=True, parents=True)
    with (OUT / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = plan()
        frozen = OUT / "plan.json"
        proposal = dict(jobs=jobs, code=sha256(Path(__file__)), master=MASTER)
        if frozen.exists():
            require(read(frozen) == proposal, "Placement plan changed")
        else:
            write_json(frozen, proposal)
        print("Verified development manifest and 1,200 pairs of coordinates", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, _ in enumerate(pool.map(make, jobs), 1):
                if n % 25 == 0 or n == 1:
                    write_json(
                        OUT / "render.json", dict(completed=n, total=len(jobs), plan=sha256(frozen))
                    )
                    print(f"Verified pairs {n}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
