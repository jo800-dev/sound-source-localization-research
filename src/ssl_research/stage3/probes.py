"""Frozen-model checks for spatial cues and identity shortcuts, on development data only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..pilot import DEFAULT
from .audit import WORK, records, require
from .evaluation import read
from .model import CubeCNN, distances
from .physics import YAW
from .protocol import ARMS, FOLDS, load_samples, split_for
from .runner import job_path
from .signals import measure
from .train import checkpoint, state_hash


def frozen(run):
    result = read(run / "result.json")
    model = CubeCNN()
    model.load_state_dict(checkpoint(run / "epoch.pt", result["id"])["best"])
    require(state_hash(model) == result["final_sha256"], "State mismatch")
    return model.eval()


def alternate():
    # These 150 clips were played twice in Stage 2. Only the first was kept in the expansion.
    by_file = {}
    for row in records(DEFAULT / "measurements.jsonl"):
        if row["pool"] == "train":
            by_file.setdefault(row["filename"], []).append(row)
    result = {}
    for first, second in by_file.values():
        require(
            first["source_clip_id"] == second["source_clip_id"]
            and first["source_xyz_m"] != second["source_xyz_m"],
            "Repeated placement mismatch",
        )
        env = measure((DEFAULT / second["audio_path"], second["tdoas_s"]))[0]
        result[first["recording_id"]] = (
            env,
            second["tdoas_s"],
            second["source_xyz_m"],
            first["source_clip_id"],
        )
    return result


@torch.no_grad()
def probes(parent):
    torch.set_num_threads(1)
    data = load_samples()
    seed = read(parent / "study.json")["settings"]["design"]["pilot_seed"]
    alt = alternate()
    rows = []
    for fold in FOLDS:
        split = split_for(data.rows, seed, 1200, fold)
        indices = torch.tensor(split.valid)
        frames, delays, xyz, *_ = data.batch(indices)
        holdout = [i for i, index in enumerate(split.valid) if data.rows[index]["id"] in alt]
        entries = [alt[data.rows[split.valid[i]]["id"]] for i in holdout]
        require(
            len(entries) == 50
            and not {a[3] for a in entries} & {data.rows[i]["upload"] for i in split.fit},
            "Out-of-fold alternate positions required",
        )
        f2, t2, y2 = (
            torch.from_numpy(np.asarray(col, dtype=np.float32))
            for col in list(zip(*entries, strict=True))[:3]
        )
        ix = torch.tensor(holdout)
        for group in ARMS:
            net = frozen(job_path(parent, (seed, 1200, fold, group, False)))
            pred = net.from_frames(frames, delays)
            pred2 = net.from_frames(f2, t2)
            alt_y = xyz[ix]
            diag = dict(
                group=group,
                fold=fold,
                validation_n=len(xyz),
                alternate_n=len(holdout),
                original_m=float(distances(pred, xyz).mean()),
                alternative_m=float(distances(pred2, y2).mean()),
                repeat_first_guess_m=float(distances(pred[ix], y2).mean()),
                true_displacement_m=float(distances(alt_y, y2).mean()),
                predicted_displacement_m=float(distances(pred[ix], pred2).mean()),
                displacement_error_m=float(distances(pred2 - pred[ix], y2 - alt_y).mean()),
            )
            # Roll within the validation block. This deliberately breaks cue alignment.
            for name, f, t in (
                ("wrong_delays", frames, delays.roll(37, 0)),
                ("wrong_envelopes", frames.roll(37, 0), delays),
                ("zero_delays", frames, delays * 0),
                ("zero_envelopes", frames * 0, delays),
            ):
                diag[name + "_m"] = float(distances(net.from_frames(f, t), xyz).mean())
            gaps = []
            for rot in YAW:
                rotated = net.from_frames(*rot.inputs(frames, delays))
                gaps.append(float(distances(rotated, rot.xyz(pred)).mean()))
            diag["yaw_inconsistency_m"] = float(np.mean(gaps))
            rows.append(diag)
    p = pd.DataFrame(rows)
    p.to_csv(parent / "probes.csv", index=False)
    print(p.groupby("group").mean().round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "pilot")
    probes(parser.parse_args().output)
