"""Measure independent one-second GCC windows. Only the verified development pool is eligible."""

import io
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

from .acoustics import estimate_tdoas
from .design import seed_for
from .layout_preview import DEFAULT_CLIP, OUTPUT, PAIRED, inventory, load_clip
from .room_layouts import DESIGNS, RATE, TARGETS, calibrate
from .rooms import MICROPHONES_M
from .runs import sha256, start_run, write_json
from .stage3.audit import require

PREVIEW = OUTPUT / "20261230T053125Z-5ee7515658"
ROOT = Path("runs/constraint-validation")
SEED = 20261231


def read(path):
    return json.loads(path.read_text())


def window_delays(audio):
    """Five nonoverlapping windows, excluding the final reverberation tail."""
    require(audio.shape == (8, 91199) and np.isfinite(audio).all(), "Unexpected waveform")
    windows = audio[:, : 5 * RATE].reshape(8, 5, RATE).transpose(1, 0, 2)
    power = np.mean(windows**2, axis=(1, 2))
    require(power.max() > 0, "Silent recording")
    delays = np.full((5, 28), np.nan)
    for i, window in enumerate(windows):
        if np.all(np.ptp(window, axis=1) > 0):
            delays[i] = estimate_tdoas(window, RATE, MICROPHONES_M, interpolation=4)[1]
    return power / power.max(), delays


def measure(row, audio, full):
    power, windows = window_delays(audio)
    full = np.asarray(full, dtype=float)
    require(full.shape == (28,) and np.isfinite(full).all(), "Bad full delays")
    return row, full, power, windows


def saved(task):
    row, path, checksum, full = task
    require(sha256(path) == checksum, "Changed development audio")
    x, rate = sf.read(path, always_2d=True)
    require(rate == RATE, "Unexpected recording rate")
    return measure(row, x.T, full)


def row_for(j, second, group, room):
    return dict(
        group=group,
        room=room,
        clip=j["parent"],
        upload=j["upload"],
        block=j["block"],
        position=2 if second else 1,
        xyz=j["xyz" if second else "original_xyz"],
        rt=j["room_spec"]["target_rt60_s"],
        snr=j["snr_db"],
    )


def development(jobs):
    for j in jobs:
        yield (
            row_for(j, False, "development", j["room"]),
            Path(j["original_audio"]),
            j["original_hash"],
            j["original_delays"],
        )
        folder = PAIRED / "samples" / j["id"]
        path = folder / "record.json"
        require(
            sha256(path) == (folder / "complete.sha256").read_text().strip(),
            "Changed second record",
        )
        metadata = read(path)
        require(metadata["job"] == j, "Wrong placement")
        yield (
            row_for(j, True, "development", j["room"]),
            folder / "audio.flac",
            metadata["audio_sha256"],
            metadata["tdoas_s"],
        )


def previews(jobs):
    j = next(j for j in jobs if j["parent"] == DEFAULT_CLIP)
    for layout, rt, pos in product(DESIGNS, TARGETS, (1, 2)):
        folder = PREVIEW / f"{layout.name}-{rt:g}s-p{pos}"
        meta = read(folder / "record.json")
        row = row_for(j, pos == 2, "preview", layout.name)
        row["rt"] = rt
        require(
            meta["source_xyz_m"] == row["xyz"]
            and meta["microphones_m"] == MICROPHONES_M.tolist()
            and meta["room"]["target_rt60_s"] == rt
            and meta["room"]["layout"]["name"] == layout.name
            and meta["snr_db"] == row["snr"],
            "Unmatched preview",
        )
        yield row, folder / "audio.flac", meta["audio_sha256"], meta["tdoas_s"]


def sample(jobs):
    """Two distinct uploads per RT/SNR cell. Keep the existing preview separate."""
    used = {j["upload"] for j in jobs if j["parent"] == DEFAULT_CLIP}
    ordered = sorted(jobs, key=lambda j: seed_for(SEED, j["parent"]))
    selected = []
    for rt, snr in product(TARGETS, (None, 20, 5)):
        for _ in range(2):
            j = next(
                j
                for j in ordered
                if j["room_spec"]["target_rt60_s"] == rt
                and j["snr_db"] == snr
                and j["upload"] not in used
            )
            used.add(j["upload"])
            selected.append(j)
    return selected


def pilot(task):
    layout, rt, subset = task
    room = calibrate(layout, rt)
    results = []
    for j in subset:
        mono, _, seed = load_clip(subset, j["parent"])
        for second in (False, True):
            row = row_for(j, second, "pilot", layout.name)
            audio, _, _ = room.simulate(
                mono, row["xyz"], row["snr"], j["noise_seed"] if second else seed
            )
            gain = min(1.0, 0.95 / np.max(abs(audio)))
            # Use the same codec as the original data without saving extra recordings.
            buf = io.BytesIO()
            sf.write(buf, audio.T * gain, RATE, format="FLAC", subtype="PCM_24")
            buf.seek(0)
            decoded, rate = sf.read(buf, always_2d=True)
            require(
                rate == RATE and np.max(abs(decoded.T - audio * gain)) <= 2**-22, "FLAC mismatch"
            )
            full = estimate_tdoas(decoded.T, RATE, MICROPHONES_M, interpolation=4)[1]
            results.append(measure(row, decoded.T, full))
    return results


def main():
    jobs, truth = inventory()
    selected = sample(jobs)
    config = dict(
        truth=truth,
        seed=SEED,
        clips=[j["parent"] for j in selected],
        windows_s=1,
        interpolation=4,
        offsets_m=[0.05, 0.10, 0.20, 0.40],
        activity_relative_power=0.01,
        cycle_tolerance_m=0.02,
        min_good_pairs=24,
    )
    runtime = dict(numpy=np.__version__, pyroomacoustics=pra.__version__, soundfile=sf.__version__)
    with start_run(ROOT, config=config, runtime=runtime) as run:
        print(run, flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            results = []
            for i, r in enumerate(
                pool.map(saved, [*development(jobs), *previews(jobs)], chunksize=6), 1
            ):
                results.append(r)
                if i % 300 == 0:
                    print(i, "recordings measured", flush=True)
            tasks = [
                (layout, rt, [j for j in selected if j["room_spec"]["target_rt60_s"] == rt])
                for layout, rt in product(DESIGNS, TARGETS)
            ]
            for task, batch in zip(tasks, pool.map(pilot, tasks), strict=True):
                print(task[0].name, task[1], len(batch), flush=True)
                results.extend(batch)
        require(len(results) == 2610, "Missing observations")
        rows, full, power, windows = zip(*results, strict=True)
        write_json(run / "rows.json", rows)
        np.savez(run / "measurements.npz", full=full, power=power, windows=windows)
        write_json(
            run / "hashes.json", {k: sha256(run / k) for k in ("measurements.npz", "rows.json")}
        )
        print("Saved", run, flush=True)


if __name__ == "__main__":
    main()
