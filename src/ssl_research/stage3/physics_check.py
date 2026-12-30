"""Development-only diagnostics. Impulse response measurements stay outside training."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..rooms import MICROPHONES_M
from ..runs import write_json
from .audit import PAIRS, ROOT, WORK, records, require
from .prepare import CACHE


def rir_levels(rir, half_window=40):
    """Energy in ±2.5 ms around the direct peak vs remainder (16 kHz)."""
    time = np.arange(rir.shape[1])
    peak = np.argmax(abs(rir), axis=1)
    mask = abs(time[None, :] - peak[:, None]) <= half_window
    direct = np.sum(rir**2 * mask, axis=1)
    late = np.sum(rir**2 * ~mask, axis=1)
    return 10 * np.log10(direct.clip(min=1e-20) / late.clip(min=1e-20))


def pairs(a):
    return a[:, PAIRS[0]] - a[:, PAIRS[1]]


def statistics(target, estimate):
    y = target.ravel()
    x = estimate.ravel()
    return {
        "mae_db": float(np.mean(abs(y - x))),
        "null_db": float(np.mean(abs(y))),
        "rho": float(np.corrcoef(y, x)[0, 1]),
        "slope": float(np.sum(x * y) / np.sum(y * y)),
        "sign": float(np.mean(np.sign(y) == np.sign(x))),
    }


def diagnose(cache=CACHE, out=WORK / "physics"):
    frame = json.loads((cache / "index.json").read_text())["rows"]
    with np.load(cache / "observations.npz") as data:
        power, proxy, quality = data["energy"], data["drr"], data["quality"]
    xyz = np.load(cache / "labels.npy")
    distance = np.linalg.norm(xyz[:, None, :] - MICROPHONES_M[None, :, :], axis=-1)
    ideal = pairs(-20 * np.log10(distance))
    inventory = {
        r["recording_id"]: r for r in records(ROOT / "measurements.jsonl") if r["split"] == "train"
    }
    require(set(inventory) == {r["id"] for r in frame}, "Diagnostic restricted to development")
    rows = [inventory[t["id"]] for t in frame]
    reference = []
    tight = []
    for r in rows:
        h = np.load(ROOT / r["rir_path"]).astype(float)
        reference.append(rir_levels(h))
        tight.append(rir_levels(h, 16))
    reference = np.asarray(reference)
    energy = pairs(power)
    estimate = pairs(proxy)
    ref = pairs(reference)
    rt = np.array([r["target_rt60_s"] for r in rows])
    noise = np.array([str(r["snr_db"]) if r["snr_db"] is not None else "clean" for r in rows])
    out.mkdir(parents=True, exist_ok=False)
    output = []
    masks = {"all": rt > 0, "higher confidence": quality >= 0.6, "lower confidence": quality < 0.6}
    for t in sorted(set(rt)):
        masks[f"rt={t}"] = rt == t
        for n in sorted(set(noise)):
            masks[f"rt={t} noise={n}"] = (rt == t) & (noise == n)
    for n in sorted(set(noise)):
        masks[f"noise={n}"] = noise == n
    for name, mask in masks.items():
        if not mask.any():
            continue
        for metric, expected, measured in (
            ("energy vs geometry", ideal, energy),
            ("DRR proxy vs geometry", ideal, estimate),
            ("DRR proxy vs RIR", ref, estimate),
            ("RIR vs geometry", ideal, ref),
            ("energy vs DRR proxy", energy, estimate),
            ("RIR 1ms vs 2.5ms", ref, pairs(np.array(tight))),
        ):
            output.append(
                dict(
                    condition=name,
                    comparison=metric,
                    n=int(mask.sum()),
                    mean_confidence=float(quality[mask].mean()),
                    **statistics(expected[mask], measured[mask]),
                )
            )
    table = pd.DataFrame(output)
    table.to_csv(out / "validation.csv", index=False)
    print(
        table[table.condition.isin(["all", "higher confidence", "lower confidence"])]
        .round(3)
        .to_string(index=False)
    )
    per_row = pd.DataFrame(
        {
            "recording_id": [r["id"] for r in frame],
            "rt_s": rt,
            "snr": noise,
            "quality": quality,
            "energy_mae_db": abs(energy - ideal).mean(1),
            "drr_mae_db": abs(estimate - ideal).mean(1),
            "proxy_reference_mae_db": abs(estimate - ref).mean(1),
            "zero_mae_db": abs(ideal).mean(1),
            "reference_zero_mae_db": abs(ref).mean(1),
            "reference_mae_db": abs(ref - ideal).mean(1),
        }
    )
    per_row.to_csv(out / "by_recording.csv", index=False)
    write_json(
        out / "summary.json",
        {
            "n": len(rows),
            "reference_window_ms": 2.5,
            "channel_drr_mae_db": float(np.mean(abs(reference - proxy))),
            "channel_drr_bias_db": float(np.mean(proxy - reference)),
            "channel_drr_r": float(np.corrcoef(reference.ravel(), proxy.ravel())[0, 1]),
            "residual_correlation": float(
                np.corrcoef((energy - ideal).ravel(), (estimate - ideal).ravel())[0, 1]
            ),
            "quality_quantiles": np.quantile(quality, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=WORK / "physics")
    args = parser.parse_args()
    diagnose(args.cache, args.out)
