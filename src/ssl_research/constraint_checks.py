"""Diagnostics for stationary views, sensor masks and wavefront curvature.

No localization benchmark, CNN, optimizer or test data. All delays are in seconds
on disk and converted to metres here. XYZ enters only the scoring functions.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .constraint_measure import ROOT, read
from .rooms import (
    MAX_RADIUS_M,
    MAX_Z_M,
    MICROPHONES_M,
    MIN_RADIUS_M,
    MIN_Z_M,
    SPEED_M_S,
)
from .runs import sha256, write_json
from .stage3.audit import require

LEFT, RIGHT = np.triu_indices(8, 1)
B = np.eye(8)[RIGHT] - np.eye(8)[LEFT]
CENTER = MICROPHONES_M.mean(axis=0)
M = MICROPHONES_M - CENTER
BASELINES = B @ M
# B.T @ B = 8 I on zero-mean arrivals. Remove the common time and all plane slopes.
X = np.column_stack((np.ones(8), M))
CURVATURE = B / 8 @ (np.eye(8) - X @ np.linalg.pinv(X))
TETRA = ((0, 2, 5, 7), (1, 3, 4, 6))
ANGULAR_LIMIT = 10.0
STABILITY_LIMIT = 5.0


def unit(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(lengths > 1e-12, lengths, np.nan)


def angle(u, v):
    return np.rad2deg(np.arccos(np.clip((u * v).sum(axis=-1), -1, 1)))


def pairs(subset):
    return np.isin(LEFT, subset) & np.isin(RIGHT, subset)


def bearing(paths, subset=tuple(range(8))):
    """An approximate plane-wave bearing, used only to probe directional stability."""
    mask = pairs(subset)
    require(np.linalg.matrix_rank(BASELINES[mask]) == 3, "Coplanar subset")
    return unit(-paths[..., mask] @ np.linalg.pinv(BASELINES[mask]).T)


def expected(xyz):
    lengths = np.linalg.norm(xyz[..., None, :] - MICROPHONES_M, axis=-1)
    return lengths @ B.T


def offsets(xyz, axis, d):
    """Displace by a signed chord, height or distance along the same 3D ray."""
    p = xyz.copy()
    if axis == "range":
        p += d * unit(xyz - CENTER)
    elif axis == "height":
        p[:, 2] += d
    elif axis == "azimuth":
        a = 2 * np.arcsin(d / (2 * np.linalg.norm(xyz[:, :2], axis=1)))
        p[:, 0] = np.cos(a) * xyz[:, 0] - np.sin(a) * xyz[:, 1]
        p[:, 1] = np.sin(a) * xyz[:, 0] + np.cos(a) * xyz[:, 1]
    else:
        raise ValueError("Unknown axis")
    r = np.linalg.norm(p[:, :2], axis=1)
    valid = (r >= MIN_RADIUS_M) & (r <= MAX_RADIUS_M) & (p[:, 2] >= MIN_Z_M) & (p[:, 2] <= MAX_Z_M)
    return p, valid


def reliable(paths, config):
    residual = paths - (paths @ B / 8) @ B.T
    return (abs(residual) <= config["cycle_tolerance_m"]).sum(axis=-1) >= config["min_good_pairs"]


def diagnostics(frame, xyz, full, power, windows, cfg):
    truth = unit(xyz - CENTER)
    direct = bearing(full)
    frame["full_deg"] = angle(direct, truth)
    ideal = expected(xyz)
    ideal_bearing = bearing(ideal)
    frame["ideal_plane_deg"] = angle(ideal_bearing, truth)
    frame["full_reliable"] = reliable(full, cfg)
    estimates = bearing(windows)
    # Every original sound has a second position in that room and condition.
    groups = frame.groupby(["group", "room", "rt", "clip"], sort=False)
    require((groups.size() == 2).all() and (groups.position.nunique() == 2).all(), "Missing pair")
    other = (groups["position"].transform(lambda v: sum(v.index)) - frame.index).to_numpy()
    require(
        np.all(other[other] == np.arange(len(frame))) and np.all(other != np.arange(len(frame))),
        "Invalid pair map",
    )
    active = (power >= cfg["activity_relative_power"]) & np.isfinite(windows).all(axis=-1)
    quality = active & reliable(windows, cfg)
    for label, keep in (("time", active), ("filtered", quality)):
        frame[label + "_views"] = keep.sum(axis=1)
        usable = keep.sum(axis=1) >= 2
        errors = angle(estimates, truth[:, None, :])
        frame[label + "_good"] = np.where(
            usable, ((errors <= ANGULAR_LIMIT) & keep).sum(1) / np.maximum(1, keep.sum(1)), np.nan
        )
        i, j = np.triu_indices(5, 1)
        both = keep[:, i] & keep[:, j]
        delta = angle(estimates[:, i], estimates[:, j])
        frame[label + "_stable"] = np.where(
            usable, ((delta <= STABILITY_LIMIT) & both).sum(1) / np.maximum(1, both.sum(1)), np.nan
        )
        common = keep & keep[other]
        swapped = angle(estimates, estimates[other])
        paired = usable & usable[other] & common.any(1)
        frame[label + "_swapped"] = np.where(
            paired,
            ((swapped <= STABILITY_LIMIT) & common).sum(1) / np.maximum(1, common.sum(1)),
            np.nan,
        )
        frame[label + "_paired_stable"] = frame[label + "_stable"].where(paired)
        frame[label + "_all_good"] = np.where(
            usable, ((errors <= ANGULAR_LIMIT) | ~keep).all(1), np.nan
        )
    for k, masks in (
        ("six", list(combinations(range(8), 6))),
        ("seven", list(combinations(range(8), 7))),
        ("disjoint", TETRA),
    ):
        views = np.stack([bearing(full, m) for m in masks], axis=1)
        control = np.stack([bearing(ideal, m) for m in masks], axis=1)
        ideal_gap = (
            angle(control[:, 0], control[:, 1])[:, None]
            if k == "disjoint"
            else angle(control, ideal_bearing[:, None, :])
        )
        frame[k + "_ideal_stable"] = (ideal_gap <= STABILITY_LIMIT).mean(1)
        errors = angle(views, truth[:, None, :])
        frame[k + "_good"] = (errors <= ANGULAR_LIMIT).mean(1)
        frame[k + "_all_good"] = (errors <= ANGULAR_LIMIT).all(1)
        if k == "disjoint":
            frame[k + "_stable"] = angle(views[:, 0], views[:, 1]) <= STABILITY_LIMIT
        else:
            stable = angle(views, direct[:, None, :]) <= STABILITY_LIMIT
            frame[k + "_stable"] = stable.mean(1)
            frame[k + "_agree_wrong"] = (stable & (errors > ANGULAR_LIMIT)).mean(1)
    frame["time_stable_on_retained"] = frame.time_stable.where(frame.filtered_views >= 2)
    return active, quality


def measures(xyz, full, windows, active, quality):
    """Timing evidence for local discrimination, not a direct consistency loss."""
    ideal = expected(xyz)
    residual = full - ideal
    cycle = full - (full @ B / 8) @ B.T
    weights = 1 / (1 + (cycle / 0.02) ** 2)
    a = abs(residual)
    loss = np.where(a < 0.02, 0.5 * a**2 / 0.02, a - 0.01)
    scores = {
        "curvature": np.linalg.norm(residual @ CURVATURE, axis=1)[:, None] / np.sqrt(8),
        "tdoa": (weights * loss).mean(1, keepdims=True),
        "eight": a.mean(1, keepdims=True),
    }
    for label, masks in (
        ("six", combinations(range(8), 6)),
        ("seven", combinations(range(8), 7)),
        ("disjoint", TETRA),
    ):
        keep = np.array([pairs(m) for m in masks], float)
        scores[label] = a @ (keep / keep.sum(1, keepdims=True)).T
    for label, mask in (("time", active), ("filtered", quality)):
        mask = mask & (mask.sum(1, keepdims=True) >= 2)
        scores[label] = np.where(mask, abs(windows - ideal[:, None, :]).mean(2), np.nan)
    return scores


def range_slope(point, paths):
    """Derivative of the squared curvature residual along the outward 3D ray."""
    ray = unit(point - CENTER)
    delta = point[:, None, :] - MICROPHONES_M
    jacobian = (unit(delta) * ray[:, None, :]).sum(-1) @ B.T
    residual = (expected(point) - paths) @ CURVATURE
    return 2 * (residual * (jacobian @ CURVATURE)).mean(1)


def compare(xyz, full, windows, active, quality, cfg):
    truth = measures(xyz, full, windows, active, quality)
    results = []
    for distance in cfg["offsets_m"]:
        for axis in ("range", "azimuth", "height"):
            for direction in (-1, 1):
                alt, valid = offsets(xyz, axis, direction * distance)
                shifted = measures(alt, full, windows, active, quality)
                rows = {
                    "index": np.flatnonzero(valid),
                    "axis": axis,
                    "cm": round(distance * 100),
                    "sign": direction,
                }
                for key, score in truth.items():
                    margin = (shifted[key] - score)[valid]
                    count = np.isfinite(margin).sum(1)
                    for suffix, flag in (("_win", margin > 1e-10), ("_tie", abs(margin) <= 1e-10)):
                        rows[key + suffix] = flag.sum(1) / np.where(count > 0, count, np.nan)
                if axis == "range":
                    # Gradient descent should move an outward error inward and vice versa.
                    rows["corrective"] = (direction * range_slope(alt, full)[valid] > 1e-12).astype(
                        float
                    )
                    rows["rescue"] = (
                        (rows["tdoa_win"] == 0) & (rows["curvature_win"] == 1)
                    ).astype(float)
                    rows["lost"] = ((rows["tdoa_win"] == 1) & (rows["curvature_win"] == 0)).astype(
                        float
                    )
                results.append(pd.DataFrame(rows))
    return pd.concat(results, ignore_index=True)


def run(folder):
    study = read(folder / "run.json")
    require(study["status"] == "completed", "Incomplete measurement run")
    cfg = study["config"]
    for filename in ("rows.json", "measurements.npz"):
        require(
            sha256(folder / filename) == read(folder / "hashes.json")[filename],
            "Measurement changed",
        )
    rows = read(folder / "rows.json")
    frame = pd.DataFrame(rows)
    require(
        frame.groupby("group").size().to_dict()
        == {"development": 2400, "preview": 30, "pilot": 180}
        and frame.block.isin([1, 2, 3]).all(),
        "Development only",
    )
    frame["snr"] = frame.snr.fillna("clean")
    xyz = np.array(frame.pop("xyz").tolist())
    with np.load(folder / "measurements.npz", allow_pickle=False) as f:
        full, windows, power = f["full"] * SPEED_M_S, f["windows"] * SPEED_M_S, f["power"]
    require(
        full.shape == (len(frame), 28)
        and windows.shape == (len(frame), 5, 28)
        and power.shape == (len(frame), 5),
        "Shape mismatch",
    )
    require(np.isfinite(full).all() and np.isfinite(power).all(), "Invalid measurements")
    active, quality = diagnostics(frame, xyz, full, power, windows, cfg)
    by_record = compare(xyz, full, windows, active, quality, cfg)
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    frame.to_csv(out / "views.csv", index_label="index", float_format="%.9g")
    by_record.to_csv(out / "offsets.csv.gz", index=False, float_format="%.9g")
    # Average +/- within recording, then average recordings. Never count masks as independent trials.
    averaged = by_record.drop(columns="sign").groupby(["index", "axis", "cm"]).mean().reset_index()
    data = averaged.join(frame, on="index")
    metrics = [k for k in data if k.endswith(("_win", "_tie"))] + ["corrective", "rescue", "lost"]
    keys = ["group", "axis", "cm"]
    summary = data.groupby(keys)[metrics].mean()
    summary["n"] = data.groupby(keys).size()
    summary["time_n"] = data.groupby(keys).time_win.count()
    summary["filtered_n"] = data.groupby(keys).filtered_win.count()
    summary.to_csv(out / "ranking.csv")
    # Reuse each pilot clip's original two placements as a matched check.
    matched = data[(data.group == "development") & data["clip"].isin(cfg["clips"])].copy()
    matched["group"] = "matched"
    extended = pd.concat([data, matched], ignore_index=True)
    # Include recordings even when both signed range perturbations leave the volume.
    originals = frame[(frame.group == "development") & frame["clip"].isin(cfg["clips"])]
    detail = pd.concat([frame, originals.assign(group="matched")], ignore_index=True)
    require(
        detail.groupby("group").size().to_dict()
        == {"development": 2400, "matched": 36, "pilot": 180, "preview": 30},
        "Missing matched recordings",
    )
    detail["time_coverage"] = detail.time_views >= 2
    detail["filtered_coverage"] = detail.filtered_views >= 2
    detail["full_good"] = detail.full_deg <= ANGULAR_LIMIT
    view_metrics = [
        k
        for k in detail
        if k.startswith(("time_", "filtered_", "six_", "seven_", "disjoint_", "full_"))
        and k not in metrics
    ]
    for col in (None, "room", "rt", "snr", "full_reliable"):
        split = ["group", col] if col else ["group"]
        axes = extended[extended.cm == 20].groupby([*split, "axis"])
        views = detail.groupby(split)
        means = views[view_metrics].mean()
        means["n"] = views.size()
        means["paired_n"] = views.filtered_swapped.count()
        name = f"by_{col}" if col else "summary"
        means.to_csv(out / f"view_{name}.csv")
        scored = axes[metrics].mean()
        scored["n"] = axes.size()
        scored["time_n"] = axes.time_win.count()
        scored["filtered_n"] = axes.filtered_win.count()
        scored.to_csv(out / f"offset_{name}.csv")
    write_json(
        out / "settings.json",
        dict(
            code=sha256(Path(__file__)),
            config=cfg,
            direction_deg=ANGULAR_LIMIT,
            agreement_deg=STABILITY_LIMIT,
        ),
    )
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help=f"Completed measurement directory under {ROOT}")
    args = parser.parse_args()
    require(args.run.resolve().parent == ROOT.resolve(), "Expected constraint diagnostics")
    run(args.run)
