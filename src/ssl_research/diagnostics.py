"""Exercise the research pipeline on a short synthetic recording without training."""

import hashlib
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .acoustics import estimate_tdoas, simulate_direct_path
from .audio import load_audio
from .config import DiagnosticConfig
from .data import Recording, read_manifest, training_subset, write_manifest
from .learning import DiagnosticCNN, combined_loss, mean_position_error_m
from .runs import sha256, start_run, write_json
from .runtime import environment, seed_everything, select_device


def _recording(config: DiagnosticConfig, run: Path) -> np.ndarray:
    fs = config.sample_rate_hz
    generated = simulate_direct_path(config.microphones_m, config.source_m, fs, seed=config.seed)
    # Float WAV preserves the simulator's dynamic range without PCM clipping.
    sf.write(run / "diagnostic.wav", generated.T, fs, subtype="FLOAT")
    row = Recording(
        "check-1",
        "diagnostic.wav",
        f"noise-{config.seed}",
        "direct-path",
        "diagnostic-array",
        fs,
        *config.source_m,
        "train",
    )
    manifest = run / "manifest.jsonl"
    write_manifest(manifest, [row])
    (selected,) = training_subset(read_manifest(manifest), 1, seed=config.seed)
    samples = load_audio(selected, run, channels=len(config.microphones_m))
    if not np.array_equal(samples, generated.astype(np.float32)):
        raise RuntimeError("WAV round-trip altered the audio")
    return samples


def _delays(config: DiagnosticConfig, samples: np.ndarray, run: Path) -> pd.DataFrame:
    fs = config.sample_rate_hz
    mics = np.asarray(config.microphones_m)
    pairs, measured = estimate_tdoas(samples, fs, mics, sound_speed_m_s=343.0)
    # Only the diagnostic reference uses the known source coordinates.
    arrivals = np.linalg.norm(mics - config.source_m, axis=1) / 343.0
    i, j = pairs.T
    expected = arrivals[j] - arrivals[i]
    table = pd.DataFrame(
        {
            "mic_i": i,
            "mic_j": j,
            "expected_s": expected,
            "measured_s": measured,
            "error_samples": fs * (measured - expected),
        }
    )
    table.to_csv(run / "delays.csv", index=False)
    return table


def _plot(config: DiagnosticConfig, table: pd.DataFrame, run: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 3.9), layout="constrained")
    FigureCanvasAgg(figure)
    room, delays = figure.subplots(1, 2)
    room.scatter(*config.source_m, color="#bf5327", marker="*", s=130, label="Source")
    room.scatter(*np.asarray(config.microphones_m).T, color="#165572", s=18, label="Mics")
    room.set(
        xlim=(0, 6),
        ylim=(0, 5),
        xlabel="x (m)",
        ylabel="y (m)",
        aspect="equal",
        title="Direct path · simulated room",
    )
    room.legend(loc="lower left", frameon=False)
    labels = [f"{r.mic_i}–{r.mic_j}" for r in table.itertuples()]
    x = np.arange(len(table))
    delays.axhline(0, lw=0.7, color="#88949b")
    delays.scatter(
        x,
        config.sample_rate_hz * table.expected_s,
        color="#bf5327",
        marker="o",
        facecolors="none",
        s=72,
        label="From distances",
    )
    delays.scatter(
        x, config.sample_rate_hz * table.measured_s, color="#165572", marker="x", label="GCC-PHAT"
    )
    step = max(1, int(np.ceil(len(x) / 8)))
    delays.set_xticks(x[::step], labels[::step])
    delays.set(
        xlabel="Microphone pair (i, j)",
        ylabel="Arrival j − arrival i (samples)",
        title="Delay check · no model training",
    )
    delays.legend(loc="best", frameon=False)
    figure.savefig(run / "diagnostic.png", dpi=150)


def _network_check(
    config: DiagnosticConfig, device: torch.device, samples: np.ndarray, delays_s: np.ndarray
) -> None:
    """Verify a matched start and gradient flow. There is no optimizer or weight update."""
    control = DiagnosticCNN(len(samples)).to(device)
    experimental = deepcopy(control)
    signals = torch.tensor(samples[None], device=device)
    delays = torch.tensor(delays_s[None], dtype=torch.float32, device=device)
    source = torch.tensor([config.source_m], dtype=torch.float32, device=device)
    with torch.no_grad():
        reference = control(signals, delays)
    prediction = experimental(signals, delays)
    if not torch.allclose(prediction, reference):
        raise RuntimeError("The two models disagree at initialization")
    combined_loss(mean_position_error_m(prediction, source)).backward()
    for param in experimental.parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise RuntimeError("Missing or non-finite network gradient")
    if any(p.grad is not None for p in control.parameters()):
        raise RuntimeError("The two models share gradients")


def smoke(config: DiagnosticConfig, output: Path) -> Path:
    """Return a new run directory with evidence of each diagnostic step."""
    device = select_device(config.device)
    seed_everything(config.seed)
    with start_run(output, config=asdict(config), runtime=environment(device)) as run:
        samples = _recording(config, run)
        table = _delays(config, samples, run)
        _plot(config, table, run)
        error = table.error_samples.abs()
        if not np.isfinite(error).all() or error.max() > 1:
            raise RuntimeError(f"Delay error exceeded one sample. Inspect {run / 'delays.csv'}")
        _network_check(config, device, samples, table.measured_s.to_numpy())
        write_json(
            run / "summary.json",
            {
                "diagnostic_only": True,
                "device": str(device),
                "audio_shape": list(samples.shape),
                # WAV headers can contain timestamps. Hash decoded samples separately.
                "wav_file_sha256": sha256(run / "diagnostic.wav"),
                "samples_sha256": hashlib.sha256(samples.astype("<f4", copy=False)).hexdigest(),
                "pairs": len(table),
                "max_abs_error_samples": float(error.max()),
                "mean_abs_error_samples": float(error.mean()),
                "matched_forward_and_backward_check": "passed",
                "optimizer_steps": 0,
            },
        )
    return run
