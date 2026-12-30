"""Independent development checks, deliberately outside optimizer and selection paths."""

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ..acoustics import estimate_tdoas
from ..audio import load_audio
from ..data import read_manifest
from ..rooms import MICROPHONES_M
from ..runs import write_json
from .audit import ROOT, WORK, records, require
from .model import CubeCNN, position_loss
from .physics import YAW, drr_loss, energy_loss, observed_energy_db, pair_values, rotation_loss
from .protocol import Settings, load_samples, read_config, split_for
from .train import checkpoint, fresh, state_hash, trial


def checks(*, benchmark=False):
    torch.set_num_threads(1)
    data = load_samples()
    if benchmark:
        # Reproduce the two preliminary controls with their original pre-calibration settings.
        config = read_config()
        config["training"]["epochs"] = 90
        config["physics"].update(energy=0.05, rotation=0.10)
        for n in (60, 1200):
            trial(data, WORK / "bench" / f"c-{n}", config, 2653, n, 1, "C")
    out = WORK / "checks"
    out.mkdir(parents=True, exist_ok=True)
    rows = {
        r["recording_id"]: r for r in records(ROOT / "measurements.jsonl") if r["split"] == "train"
    }
    ids = {r["id"]: i for i, r in enumerate(data.rows)}
    grouped = defaultdict(list)
    for r in read_manifest(ROOT / "train_manifest.jsonl"):
        row = rows[r.recording_id]
        grouped[row["block"], row["rt_index"], row["noise_index"]].append(r)
    require(len(grouped) == 27, "Missing condition")
    torch.random.default_generator.manual_seed(77)
    net = CubeCNN().eval()
    diffs = []
    for group in grouped.values():
        rec = sorted(group, key=lambda r: r.recording_id)[0]
        x = load_audio(rec, ROOT, channels=8)
        i = ids[rec.recording_id]
        _, delays = estimate_tdoas(x, 16000, MICROPHONES_M, interpolation=4)
        delay_delta = float(np.max(np.abs(delays - data.delays[i].numpy())))
        with torch.no_grad():
            raw = net(torch.from_numpy(x)[None], data.delays[i : i + 1])
            cached = net.from_frames(data.frames[i : i + 1], data.delays[i : i + 1])
        diffs.append((delay_delta, float((raw - cached).abs().max())))
    require(
        max(d[0] for d in diffs) < 1e-9 and max(d[1] for d in diffs) < 1e-5, "Front-end mismatch"
    )
    write_json(
        out / "front_end.json",
        dict(
            n=len(diffs),
            max_delay_difference_s=max(d[0] for d in diffs),
            max_difference_m=max(d[1] for d in diffs),
        ),
    )
    results = []
    for n in (60, 1200):
        folder = WORK / "bench" / f"c-{n}"
        spec = json.loads((folder / "spec.json").read_text())
        split = split_for(data.rows, spec["seed"], n, 1)
        settings = Settings(**spec["config"]["training"])
        model, _, _ = fresh(split.rng("initial"), settings)
        require(state_hash(model) == spec["initial_sha256"], "Benchmark initialization mismatch")
        x, t, y, e, d, q = data.batch(torch.tensor(split.fit))
        for stage in ("initial", "fitted"):
            if stage == "fitted":
                model.load_state_dict(checkpoint(folder / "epoch.pt", spec["id"])["best"])
            z = model.from_frames(x, t)
            losses = {
                "position": position_loss(z, y),
                "energy": energy_loss(z, e),
                "drr": drr_loss(z, d, q),
                "rotation": rotation_loss(model.from_frames(*YAW[0].inputs(x, t)), z, YAW[0]),
            }
            for name, loss in losses.items():
                grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
                norm = float(torch.cat([v.ravel() for v in grads]).norm())
                require(np.isfinite(norm) and norm > 0, "Invalid physics gradient")
                results.append(
                    dict(
                        budget=n,
                        stage=stage,
                        term=name,
                        loss=float(loss.detach()),
                        gradient_norm=norm,
                    )
                )
    pd.DataFrame(results).to_csv(out / "gradients.csv", index=False)
    y, e, d, q = data.labels, data.energy, data.drr, data.quality
    metrics = pd.DataFrame(
        [
            {
                "recording_id": row["id"],
                "rt": rows[row["id"]]["target_rt60_s"],
                "noise": str(rows[row["id"]]["snr_db"] or "clean"),
                "block": row["block"],
            }
            for row in data.rows
        ]
    )
    metrics["quality"] = q.numpy()
    metrics["equal_energy_db"] = pair_values(e).abs().mean(1).numpy()
    for name, pos in (("truth", y), ("mismatch", y.roll(100, 0))):
        metrics[f"energy_{name}_db"] = (
            pair_values(observed_energy_db(pos, e) - e).abs().mean(1).numpy()
        )
        metrics[f"drr_{name}_db"] = (
            pair_values(
                -10 * torch.log10((pos[:, None] - torch.tensor(MICROPHONES_M)).square().sum(-1)) - d
            )
            .abs()
            .mean(1)
            .numpy()
        )
    metrics.to_csv(out / "physics_by_row.csv", index=False)
    summary = metrics.groupby(["rt", "noise"]).mean(numeric_only=True)
    summary.to_csv(out / "physics_by_condition.csv")
    print(summary.round(3).to_string())
    print(metrics.mean(numeric_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", action="store_true", help="Create or verify both preliminary controls"
    )
    checks(benchmark=parser.parse_args().benchmark)
