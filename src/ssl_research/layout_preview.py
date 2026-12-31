"""Matched room previews using only the existing paired development inventory."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

from . import room_layouts as rooms
from .acoustics import estimate_tdoas
from .design import seed_for
from .rooms import MICROPHONES_M, SPEED_M_S, render
from .runs import sha256, start_run, write_json
from .sources import prepare_audio
from .stage3.audit import WORK, require

PAIRED = WORK / "two-positions"
RAW = Path("data/raw/ESC-50/audio")
OUTPUT = Path("runs/layout-previews")
DEFAULT_CLIP = "s0000002-r1-n1"


def inventory():
    """Verify both source placements and every floor plan before opening any audio."""
    dev = PAIRED / "development"
    cache = json.loads((dev / "cache.json").read_text())
    truth = dev / "ground_truth.csv"
    plan = PAIRED / "plan.json"
    require(
        sha256(truth) == cache["truth"] and sha256(plan) == cache["plan"],
        "Development truth or plan changed",
    )
    with truth.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    jobs = json.loads(plan.read_text())["jobs"]
    require(len(rows) == 2400 and len(jobs) == 1200, "Incomplete paired development data")
    index = {r["recording_id"]: r for r in rows}
    require(len(index) == len(rows), "Duplicate recording ID")
    owners = {}
    seen = set()
    for job in jobs:
        block = job["block"]
        require(
            block in (1, 2, 3) and owners.setdefault(job["upload"], block) == block,
            "Unexpected block or shared upload",
        )
        for pos, (key, xyz) in enumerate(
            ((job["parent"], job["original_xyz"]), (job["id"], job["xyz"])), 1
        ):
            require(key in index and key not in seen, "Unexpected recording ID")
            seen.add(key)
            row = index[key]
            require(
                row["filename"] == job["filename"]
                and row["source_clip_id"] == job["upload"]
                and int(row["block"]) == block
                and int(row["position"]) == pos
                and [float(row[k]) for k in ("x_m", "y_m", "z_m")] == xyz,
                "Placement does not match the original ground truth",
            )
            for layout in rooms.DESIGNS:
                layout.check_position(xyz)
    return jobs, cache["truth"]


def load_clip(jobs, clip):
    job = next((j for j in jobs if j["parent"] == clip), None)
    require(job is not None, "Choose a first-position development recording ID")
    path = RAW / job["filename"]
    require(path.parent == RAW and sha256(path) == job["source_hash"], "Source mismatch")
    folder = Path(job["original_audio"]).parent
    meta = folder / "records.json"
    require(sha256(meta) == (folder / "complete.sha256").read_text().strip(), "Metadata changed")
    (old,) = json.loads(meta.read_text())["rows"]
    require(
        old["recording_id"] == clip
        and old["split"] == "train"
        and old["microphones_m"] == MICROPHONES_M.tolist()
        and old["source_xyz_m"] == job["original_xyz"]
        and old["snr_db"] == job["snr_db"]
        and old["target_rt60_s"] == job["room_spec"]["target_rt60_s"],
        "Unmatched original recording",
    )
    mono = prepare_audio(path, rooms.RATE)
    require(len(mono) == 5 * rooms.RATE, "Expected a five-second ESC-50 clip")
    return mono, job, old["noise_seed"]


def render_example(folder, room, mono, recording_id, xyz, snr, seed):
    """Write a fresh acoustic observation with an explicit link to the unchanged XYZ."""
    folder.mkdir()
    audio, h, decays = room.simulate(mono, xyz, snr, seed)
    gain = min(1.0, 0.95 / float(np.max(abs(audio))))
    wav = folder / "audio.flac"
    impulse = folder / "rir.npy"
    np.save(impulse, h.astype("<f4"), allow_pickle=False)
    sf.write(wav, gain * audio.T, rooms.RATE, subtype="PCM_24")
    data, fs = sf.read(wav, always_2d=True)
    data = np.ascontiguousarray(data.T)
    require(
        fs == rooms.RATE
        and data.shape == (8, len(mono) + h.shape[1] - 1)
        and np.max(abs(data - audio * gain)) <= 2**-22,
        "FLAC verification failed",
    )
    achieved = None
    if snr is not None:
        clean = render(mono, h) * gain
        achieved = float(10 * np.log10(np.mean(clean**2) / np.mean((data - clean) ** 2)))
        require(abs(achieved - snr) < 0.01, "Incorrect SNR after encoding")
    _, delays = estimate_tdoas(data, fs, MICROPHONES_M, interpolation=4)
    require(delays.shape == (28,) and np.isfinite(delays).all(), "Bad measured delays")
    info = dict(
        preview_id=f"{room.layout.name}-{room.target_rt60_s:g}s-{recording_id}",
        parent_recording_id=recording_id,
        source_xyz_m=xyz,
        microphones_m=MICROPHONES_M.tolist(),
        room=asdict(room),
        sample_rate_hz=fs,
        speed_m_s=SPEED_M_S,
        frames=data.shape[1],
        absorption_by_profile={k: rooms.absorption(k, room.scale) for k in rooms.PROFILES},
        rir_seed=seed_for(rooms.MASTER_SEED, room.layout.name, list(map(float, xyz))),
        rt60_channels_s=decays,
        measured_rt60_s=rooms.median_rt(decays),
        max_direct_offset_samples=float(np.max(abs(rooms.direct_peak_errors(h, xyz)))),
        gain=gain,
        snr_db=snr,
        achieved_snr_db=achieved,
        noise_seed=seed,
        tdoas_s=delays.tolist(),
        audio_sha256=sha256(wav),
        rir_sha256=sha256(impulse),
    )
    write_json(folder / "record.json", info)
    return info


def preview(clip, all_decays):
    jobs, truth_hash = inventory()
    mono, job, first_seed = load_clip(jobs, clip)
    targets = rooms.TARGETS if all_decays else [job["room_spec"]["target_rt60_s"]]
    config = dict(
        mode="development-preview",
        clip=clip,
        filename=job["filename"],
        block=job["block"],
        source_sha256=job["source_hash"],
        ground_truth_sha256=truth_hash,
        layouts=[asdict(d) for d in rooms.DESIGNS],
        targets_s=targets,
        order=rooms.ORDER,
        rays=rooms.RAYS,
        receiver_radius_m=rooms.RECEIVER_M,
        bands_hz=rooms.BANDS_HZ,
        scattering=rooms.SCATTERING,
    )
    env = dict(pyroomacoustics=pra.__version__, numpy=np.__version__, soundfile=sf.__version__)
    with start_run(OUTPUT, config=config, runtime=env) as run:
        summary = []
        for layout in rooms.DESIGNS:
            for target in targets:
                room = rooms.calibrate(layout, target)
                for pos, (key, xyz, seed) in enumerate(
                    (
                        (job["parent"], job["original_xyz"], first_seed),
                        (job["id"], job["xyz"], job["noise_seed"]),
                    ),
                    1,
                ):
                    folder = run / f"{layout.name}-{target:g}s-p{pos}"
                    info = render_example(folder, room, mono, key, xyz, job["snr_db"], seed)
                    summary.append(
                        dict(
                            folder=folder.name,
                            parent=key,
                            calibration_s=room.calibration_rt60_s,
                            measured_s=info["measured_rt60_s"],
                            peak_offset_samples=info["max_direct_offset_samples"],
                            rir_sha256=info["rir_sha256"],
                            audio_sha256=info["audio_sha256"],
                        )
                    )
        for k in ("rir_sha256", "audio_sha256"):
            require(len({r[k] for r in summary}) == len(summary), f"Duplicate {k}")
        write_json(run / "summary.json", dict(checked_positions=2 * len(jobs), examples=summary))
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default=DEFAULT_CLIP, help="First-position development ID")
    parser.add_argument("--all-decays", action="store_true", help="Preview all three decay targets")
    parser.add_argument(
        "--check-only", action="store_true", help="Check geometry without rendering"
    )
    args = parser.parse_args()
    if args.check_only:
        jobs, digest = inventory()
        print(
            f"{len(jobs) * 2} positions fit all {len(rooms.DESIGNS)} layouts. Truth SHA256 {digest}"
        )
    else:
        print(preview(args.clip, args.all_decays).resolve())


if __name__ == "__main__":
    main()
