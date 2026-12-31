"""Verify recordings and publish separate indexed observation and label files."""

import argparse
import csv
import fcntl
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import sleep

import numpy as np
import soundfile as sf

from ..rooms import MICROPHONES_M, SPEED_M_S
from ..runs import sha256, write_json
from ..stage3.audit import require
from .plan import BLOCKS, ROOT, SIZES, check
from .render import AUDIT, INCIDENCE, directory, identity, read, verified

SHAPES = {
    "frames": (8, 160),
    "delays": (28,),
    "windows": (5, 8, 28),
    "window_delays": (5, 28),
    "valid": (5,),
}
BOUNDS = np.linalg.norm(INCIDENCE @ MICROPHONES_M, axis=1) / SPEED_M_S
CATALOG = ROOT / "catalog"


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect(row, signature):
    folder = directory(row)
    info = verified(folder, row["id"], signature)
    audio = folder / "audio.flac"
    hdr = sf.info(audio)
    require(
        (hdr.frames, hdr.samplerate, hdr.channels, hdr.subtype) == (91199, 16000, 8, "PCM_24"),
        "Unexpected signal format",
    )
    require(
        info["peak_error_samples"] <= 1 and abs(info["calibration_s"] / row["rt"] - 1) <= 0.05,
        "Invalid direct arrival or calibration",
    )
    snr = info["achieved_snr_db"]
    require(
        (snr is None and row["snr"] is None)
        or (snr is not None and row["snr"] is not None and abs(snr - row["snr"]) < 0.01),
        "Invalid SNR",
    )
    with np.load(folder / "features.npz", allow_pickle=False) as f:
        require(set(f.files) == set(SHAPES), "Unexpected data in predictor file")
        obs = {k: f[k] for k in SHAPES}
    for key, shape in SHAPES.items():
        a = obs[key]
        require(
            a.shape == shape
            and a.dtype == (np.bool_ if key == "valid" else np.float32)
            and np.isfinite(a).all(),
            "Invalid feature tensor",
        )
    require(
        all((abs(obs[k]) <= BOUNDS + 1e-9).all() for k in ("delays", "window_delays"))
        and obs["valid"].sum() == info["valid_windows"]
        and np.min(obs["frames"]) >= 0
        and np.min(obs["windows"]) >= 0,
        "Invalid delay, power or mask",
    )
    return obs, info


def verify_catalog(folder, signature):
    record = read(folder / "complete.json")
    require(
        record["plan"] == signature
        and all(sha256(folder / name) == digest for name, digest in record["files"].items()),
        "Catalog mismatch",
    )
    return record


def publish_pool(pool, rows, signature):
    out = CATALOG / pool
    if out.exists():
        return verify_catalog(out, signature)
    data = [r for r in rows if r["pool"] == pool]
    require(len(data) == SIZES[pool], "Wrong pool")
    obs = {
        k: np.empty((len(data), *shape), dtype=np.bool_ if k == "valid" else np.float32)
        for k, shape in SHAPES.items()
    }
    index = []
    labels = []
    peak = 0.0
    by_layout = Counter()
    rt60 = defaultdict(list)
    for i, row in enumerate(data):
        features, info = inspect(row, signature)
        for k, array in features.items():
            obs[k][i] = array
        peak = max(peak, info["peak_error_samples"])
        by_layout[row["room"]] += 1
        decays = [t for t in info["rt60_channels_s"] if t is not None]
        if decays:
            rt60[row["rt"]].append(float(np.median(decays)))
        index.append(
            dict(
                index=i,
                id=row["id"],
                block=row["block"],
                clip=row["clip"],
                upload=row["upload"],
                audio_path=str(directory(row) / "audio.flac"),
                audio_sha256=info["files"]["audio.flac"],
                features_sha256=info["files"]["features.npz"],
            )
        )
        if pool == "labeled":
            x, y, z = row["xyz"]
            labels.append(
                dict(
                    index=i,
                    id=row["id"],
                    clip=row["clip"],
                    upload=row["upload"],
                    placement=row["placement"],
                    block=row["block"],
                    room=row["room"],
                    target_rt_s=row["rt"],
                    snr_db=row["snr"],
                    x_m=x,
                    y_m=y,
                    z_m=z,
                    audio_path=index[-1]["audio_path"],
                )
            )
        if (i + 1) % 1000 == 0:
            print(pool, "verified", i + 1, flush=True)
    require(len({r["audio_sha256"] for r in index}) == len(index), "Duplicate audio")
    with tempfile.TemporaryDirectory(dir=CATALOG, prefix=".verify-") as tmp:
        stage = Path(tmp)
        table(stage / "index.csv", index)
        if labels:
            table(stage / "ground_truth.csv", labels)
            np.save(
                stage / "labels.npy",
                np.array([r["xyz"] for r in data], dtype="<f4"),
                allow_pickle=False,
            )
        for k, array in obs.items():
            np.save(stage / f"{k}.npy", array, allow_pickle=False)
        result = dict(
            plan=signature,
            count=len(data),
            layout_counts=dict(by_layout),
            temporal_eligible=int(np.sum(obs["valid"].sum(1) >= 2)),
            max_peak_error_samples=peak,
            median_decay_s={str(k): float(np.median(v)) for k, v in rt60.items()},
            files={path.name: sha256(path) for path in stage.iterdir()},
        )
        write_json(stage / "complete.json", result)
        stage.rename(out)
    return result


def partition(rows, fold):
    require(fold in BLOCKS, "Development folds 1-3 only")
    valid = {r["upload"] for r in rows if r["block"] == fold}
    roles = {}
    for row in rows:
        if row["block"] == fold:
            if row["pool"] == "labeled":
                roles[row["id"]] = "validation"
        else:
            require(row["upload"] not in valid, "Held upload exposed")
            roles[row["id"]] = "fit" if row["pool"] == "labeled" else "unlabeled"
    return roles


def wait_for(pool, signature):
    while True:
        state = read(ROOT / "render.json")
        require(state["plan"] == signature, "Renderer changed")
        if state["checked"][pool] == SIZES[pool]:
            return
        with (ROOT / "render.lock").open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                require(
                    read(ROOT / "render.json")["checked"][pool] == SIZES[pool],
                    "Render interrupted. Resume same plan first.",
                )
                return
        sleep(20)


def publish(wait):
    plan_path = AUDIT / "simulation.json"
    plan = read(plan_path)
    signature = sha256(plan_path)
    require(plan["identity"] == identity(), "Source or library mismatch")
    rows = plan["rows"]
    check(rows)
    CATALOG.mkdir(exist_ok=True)
    with (CATALOG / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = {}
        for pool in SIZES:
            if wait:
                wait_for(pool, signature)
            state = read(ROOT / "render.json")
            require(
                state["plan"] == signature and state["checked"][pool] == SIZES[pool],
                "Rendering incomplete",
            )
            summary[pool] = publish_pool(pool, rows, signature)
        require(state["finished"], "Incomplete")
        hashes = set()
        for pool in SIZES:
            with (CATALOG / pool / "index.csv").open() as stream:
                hashes.update(row["audio_sha256"] for row in csv.DictReader(stream))
        require(len(hashes) == len(rows), "Duplicate waveforms across pools")
        folds = {}
        for fold in BLOCKS:
            roles = partition(rows, fold)
            counts = dict(Counter(roles.values()))
            require(counts == dict(fit=3200, validation=1600, unlabeled=5000), "Wrong fold counts")
            path = CATALOG / f"fold{fold}.json"
            if path.exists():
                require(read(path) == roles, "Conflicting fold assignment")
            else:
                write_json(path, roles)
            folds[fold] = dict(counts=counts, sha256=sha256(path))
        write_json(
            CATALOG / "verified.json",
            dict(
                plan=signature,
                folds=folds,
                pools=summary,
                recordings=len(hashes),
                uploads=len({r["upload"] for r in rows}),
            ),
        )
        print("Verified", CATALOG / "verified.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--wait",
        action="store_true",
        help="Monitor the active renderer and verify each finished pool",
    )
    publish(p.parse_args().wait)
