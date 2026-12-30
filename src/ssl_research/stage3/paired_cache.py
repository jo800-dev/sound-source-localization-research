"""Assemble an immutable 2,400-row development cache, with separate labels and observations."""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from ..rooms import MICROPHONES_M, SPEED_M_S
from ..runs import sha256, write_json
from . import signals
from .audit import require
from .prepare import CACHE
from .protocol import PAIRED_CACHE, check_index, load_samples
from .second_position import OUT, RATE, read
from .train import table


def new_observation(job):
    folder = OUT / "samples" / job["id"]
    meta = read(folder / "record.json")
    require(
        meta["job"] == job
        and sha256(folder / "record.json") == (folder / "complete.sha256").read_text().strip(),
        "Second recording differs from planned position",
    )
    audio = folder / "audio.flac"
    rir = folder / "rir.npy"
    require(
        sha256(audio) == meta["audio_sha256"] and sha256(rir) == meta["rir_sha256"], "File changed"
    )
    require(sha256(Path(job["original_audio"])) == job["original_hash"], "First placement changed")
    info = sf.info(audio)
    require(
        info.samplerate == RATE and info.channels == 8 and info.frames == 91199, "Recording shape"
    )
    h = np.load(rir, allow_pickle=False)
    require(
        h.shape == (8, 11200) and np.isfinite(h).all() and np.any(h, axis=1).all(),
        "Invalid impulse responses",
    )
    i, j = np.triu_indices(8, 1)
    bound = np.linalg.norm(MICROPHONES_M[i] - MICROPHONES_M[j], axis=1) / SPEED_M_S
    require(np.all(np.abs(meta["tdoas_s"]) <= bound + 1e-12), "Invalid measured lag")
    frames, energy, drr, quality = signals.measure((audio, meta["tdoas_s"]))
    return (frames, meta["tdoas_s"], job["xyz"], energy, drr, quality)


def index_and_truth(jobs):
    rows = []
    truth = []
    for j in jobs:
        folder = OUT / "samples" / j["id"]
        for p in (1, 2):
            original = p == 1
            rid = j["parent"] if original else j["id"]
            rows.append(
                dict(id=rid, clip=j["parent"], block=j["block"], upload=j["upload"], room=j["room"])
            )
            x, y, z = j["original_xyz"] if original else j["xyz"]
            truth.append(
                dict(
                    recording_id=rid,
                    filename=j["filename"],
                    position=p,
                    source_clip_id=j["upload"],
                    block=j["block"],
                    room_id=j["room"],
                    snr_db=j["snr_db"],
                    x_m=x,
                    y_m=y,
                    z_m=z,
                    audio_path=j["original_audio"] if original else str(folder / "audio.flac"),
                    rir_path=j["original_rir"] if original else str(folder / "rir.npy"),
                )
            )
    check_index(rows)
    return rows, truth


def assemble(workers):
    if PAIRED_CACHE.exists():
        raise FileExistsError("Existing cache is immutable")
    status = read(OUT / "render.json")
    require(
        status["completed"] == 1200 and status["plan"] == sha256(OUT / "plan.json"),
        "Render incomplete",
    )
    jobs = read(OUT / "plan.json")["jobs"]
    original = load_samples(CACHE)
    rows, truth = index_and_truth(jobs)
    require(
        len(rows) == 2400
        and all(
            r == dict(old, clip=old["id"]) for r, old in zip(rows[::2], original.rows, strict=True)
        ),
        "Wrong base IDs",
    )
    for name, tensor in (("original_xyz", original.labels), ("original_delays", original.delays)):
        require(
            np.array_equal(tensor.numpy(), np.asarray([j[name] for j in jobs], dtype=np.float32)),
            "Wrong original data",
        )
    audio_hashes = {j["original_hash"] for j in jobs}
    audio_hashes.update(
        read(OUT / "samples" / j["id"] / "record.json")["audio_sha256"] for j in jobs
    )
    require(len(audio_hashes) == 2400, "Duplicate audio")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        added = []
        for i, row in enumerate(pool.map(new_observation, jobs, chunksize=4), 1):
            added.append(row)
            if i % 200 == 0:
                print(f"Verified and measured {i} new placements", flush=True)
    observations = {}
    names = ("frames", "delays", "labels", "energy", "drr", "quality")
    for field, new in zip(names, zip(*added, strict=True), strict=True):
        base = getattr(original, field).numpy()
        new = np.asarray(new, dtype=np.float32)
        require(base.shape == new.shape and np.isfinite(new).all(), "Observation mismatch")
        observations[field] = np.stack([base, new], axis=1).reshape((2400, *base.shape[1:]))
    labels = observations.pop("labels")
    require(len(np.unique(labels, axis=0)) == 2400, "Duplicate coordinate")
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".preparing-") as t:
        dest = Path(t)
        table(dest / "ground_truth.csv", truth)
        np.save(dest / "labels.npy", labels, allow_pickle=False)
        np.savez(dest / "observations.npz", **observations)
        write_json(dest / "index.json", dict(rows=rows))
        write_json(
            dest / "cache.json",
            dict(
                original=original.fingerprint,
                plan=status["plan"],
                truth=sha256(dest / "ground_truth.csv"),
                signal_code=sha256(Path(signals.__file__)),
                assembly_code=sha256(Path(__file__)),
                inputs={
                    n: sha256(dest / n) for n in ("index.json", "observations.npz", "labels.npy")
                },
            ),
        )
        data = load_samples(dest)
        dest.rename(PAIRED_CACHE)
        print("Verified paired development data", data.fingerprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    assemble(parser.parse_args().workers)
