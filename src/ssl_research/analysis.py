"""Describe the acoustics and classical baselines. Never tune using pilot results."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .comparison import paired_schedule
from .figures import plot_comparison, plot_heights, plot_pilot
from .generation import PAIRS
from .rooms import MICROPHONES_M, SPEED_M_S
from .runs import write_json


def _metrics(frame):
    both = frame.dropna(subset=["multilateration_error_m", "srp_error_m"])
    out = {
        "recordings": len(frame),
        "originals": frame.source_clip_id.nunique(),
        "clips": frame.filename.nunique(),
        "gcc_failures": int(frame.mae_us.isna().sum()),
        "delay_mae_us": frame.mae_us.mean(),
        "common_valid": len(both),
    }
    for method in ("multilateration", "srp"):
        key = f"{method}_error_m"
        v = frame[key].dropna()
        out.update(
            {
                f"{method}_mean_m": v.mean(),
                f"{method}_median_m": v.median(),
                f"{method}_p95_m": v.quantile(0.95),
                f"{method}_failures": len(frame) - len(v),
                f"{method}_common_mean_m": both[key].mean(),
            }
        )
    return out


def paired_intervals(frame, seed=71, draws=2000):
    """Paired upload bootstrap, conditional on the finite set of simulated rooms."""
    keys = ["multilateration_error_m", "srp_error_m"]
    valid = frame.dropna(subset=keys)
    if valid.empty:
        return {}
    grouped = valid.groupby("source_clip_id")
    sums = grouped[keys].sum().to_numpy()
    counts = grouped.size().to_numpy()
    rng = np.random.default_rng(seed)
    # Limit temporary arrays for larger runs.
    estimates = []
    for first in range(0, draws, 100):
        index = rng.integers(len(sums), size=(min(draws - first, 100), len(sums)))
        estimates.append(sums[index].sum(axis=1) / counts[index].sum(axis=1, keepdims=True))
    a, b = np.concatenate(estimates).T
    return {
        "uploads": len(counts),
        "repetitions": draws,
        "seed": seed,
        "percentile_95_m": {
            key: np.quantile(v, [0.025, 0.975]).tolist()
            for key, v in zip([*keys, "multilateration_minus_srp"], (a, b, a - b), strict=True)
        },
    }


def measures(rows, output):
    table = []
    delays = []
    for row in rows:
        x, y, z = row["source_xyz_m"]
        radius = np.hypot(x, y)
        angle = np.degrees(np.arctan2(y, x)) % 360
        t = np.array(row["reference_s"])
        errors = (
            np.full(28, np.nan) if row["tdoas_s"] is None else 1e6 * (np.array(row["tdoas_s"]) - t)
        )
        delays.append(errors)
        summary = {
            k: row[k]
            for k in (
                "recording_id",
                "scene_id",
                "source_clip_id",
                "filename",
                "category",
                "split",
                "pool",
                "block",
                "room_id",
                "target_rt60_s",
                "measured_rt60_s",
                "achieved_snr_db",
                "multilateration_error_m",
                "srp_error_m",
            )
        }
        summary.update(
            x_m=x,
            y_m=y,
            z_m=z,
            radius_m=radius,
            azimuth_deg=angle,
            sector_deg=int(angle // 45) * 45,
            radial_bin="near" if radius < 1.25 else "middle" if radius < 1.7 else "far",
            height_bin="low" if z < 1.1 else "high" if z > 1.9 else "middle",
            noise="no added noise" if row["snr_db"] is None else str(row["snr_db"]) + " dB",
            mae_us=np.abs(errors).mean(),
            missing_decays=row["rt60_channels_s"].count(None),
        )
        for method in ("multilateration", "srp"):
            prediction = row[method + "_xyz_m"]
            for axis, value in zip("xyz", prediction if prediction else [None] * 3, strict=True):
                summary[method + "_" + axis + "_m"] = value
        rir = np.load(output / row["rir_path"], allow_pickle=False).astype(float)
        rate = row["sample_rate_hz"]
        # Shared filter delay is 40 samples for the pinned simulator.
        arrivals = np.linalg.norm(MICROPHONES_M - row["source_xyz_m"], axis=1) / SPEED_M_S
        offsets = np.rint(rate * (arrivals + 0.05) + 40).astype(int)
        summary["late_energy_fraction"] = np.mean(
            [np.sum(h[k:] ** 2) / np.sum(h**2) for h, k in zip(rir, offsets, strict=True)]
        )
        audio, _ = sf.read(output / row["audio_path"])
        summary["rms_before_storage_gain"] = np.sqrt(np.mean(audio**2)) / row["gain"]
        table.append(summary)
    return pd.DataFrame(table), np.array(delays)


def _bench(output, n):
    plan = json.loads((output / "plan.json").read_text())
    sessions = json.loads((output / "progress.json").read_text())["sessions"]
    seconds = sum(s["seconds"] + s["resume_check_seconds"] for s in sessions)
    size = sum(
        f.stat().st_size
        for f in output.rglob("*")
        if f.is_file() and f.relative_to(output).parts[0] not in ("figures", "results")
    )
    summary = {
        "planning_s": plan["planning_seconds"],
        "generation_verification_s": seconds,
        "recordings_per_s": n / seconds,
        "dataset_bytes": size,
        "max_worker_rss_mib": max(s["peak_worker_mib"] for s in sessions),
        "max_parent_rss_mib": max(s["peak_parent_mib"] for s in sessions),
        "workers": max(s["workers"] for s in sessions),
    }
    pd.DataFrame(
        [
            {
                "recordings": count,
                "projected_minutes": (plan["planning_seconds"] + seconds * count / n) / 60,
                "projected_GiB": size * count / n / 2**30,
            }
            for count in (1000, 5000, 10000, 50000)
        ]
    ).to_csv(output / "results/estimates.csv", index=False)
    return summary


def report(rows: list[dict], output: Path):
    dest = output / "results"
    dest.mkdir(exist_ok=True)
    frame, errors = measures(rows, output)
    if (output / "sources.csv").is_file():
        inventory = pd.read_csv(output / "sources.csv", keep_default_na=False)
        flags = inventory["flags"].str.get_dummies(sep=",")
        flags["selected"] = inventory["filename"].isin(frame.filename)
        flags["category"] = inventory["category"]
        flags.groupby("category").sum().to_csv(dest / "source_review_by_category.csv")
        selected = inventory[inventory.filename.isin(frame.filename)]
        selected.to_csv(dest / "selected_sources.csv", index=False)
    frame.to_csv(dest / "recordings.csv", index=False)
    frame[
        [
            "recording_id",
            "source_clip_id",
            "filename",
            "pool",
            "split",
            "block",
            "x_m",
            "y_m",
            "z_m",
        ]
    ].to_csv(dest / "ground_truth.csv", index=False)
    columns = [f"M{i + 1}_M{j + 1}" for i, j in zip(*PAIRS, strict=True)]
    residual = pd.DataFrame(errors, columns=columns, index=frame.recording_id)
    residual.to_csv(dest / "signed_delay_errors_us.csv")
    residual.abs().mean().to_csv(dest / "pair_mae_us.csv")
    for keys in (
        ["pool"],
        ["split"],
        ["category"],
        ["radial_bin"],
        ["sector_deg"],
        ["height_bin"],
        ["target_rt60_s"],
        ["noise"],
        ["target_rt60_s", "noise"],
        ["room_id"],
    ):
        groups = []
        for values, part in frame.groupby(keys, sort=True):
            groups.append({**dict(zip(keys, values, strict=True)), **_metrics(part)})
        pd.DataFrame(groups).to_csv(dest / ("by_" + "_".join(keys) + ".csv"), index=False)
    acoustic = frame.groupby("target_rt60_s").agg(
        measured_median_s=("measured_rt60_s", "median"),
        measured_min_s=("measured_rt60_s", "min"),
        measured_max_s=("measured_rt60_s", "max"),
        missing_channels=("missing_decays", "sum"),
        median_late_energy_fraction=("late_energy_fraction", "median"),
        median_rms=("rms_before_storage_gain", "median"),
    )
    acoustic.to_csv(dest / "acoustics.csv")
    write_json(
        dest / "failures.json", {r["recording_id"]: r["failures"] for r in rows if r["failures"]}
    )
    bench = _bench(output, len(rows))
    snr_errors = [abs(r["achieved_snr_db"] - r["snr_db"]) for r in rows if r["snr_db"] is not None]
    summary = {
        "all": _metrics(frame),
        "test": _metrics(frame[frame.pool == "test"]),
        "test_bootstrap": paired_intervals(frame[frame.pool == "test"]),
        "max_snr_deviation_db": max(snr_errors, default=None),
        "resources": bench,
    }
    summary = json.loads(json.dumps(summary, default=float), parse_constant=lambda _: None)
    write_json(dest / "summary.json", summary)
    # Illustrative future paired comparisons. No optimization or model fitting.
    capacity = min(sum(r["block"] == b for r in rows) for b in (1, 2, 3)) * 3
    budgets = sorted({n for n in (30, 60, 120, 180, 240, 300, capacity) if n <= capacity})
    schedule = paired_schedule(rows, budgets)
    write_json(dest / "comparison.json", schedule)
    plot_pilot(rows, output)
    plot_heights(frame, output)
    plot_comparison(schedule, output)
    print(json.dumps(summary, indent=2))
