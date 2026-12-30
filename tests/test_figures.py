"""Synthetic regeneration of the pilot panels without a dataset or display."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ssl_research.figures import plot_pilot
from ssl_research.rooms import MICROPHONES_M, sample_position
from ssl_research.spatial import localize


def synthetic_rows(root):
    fs = 16000
    rng = np.random.default_rng(973)
    coords = [sample_position(j) for j in range(50)]
    distances = np.linalg.norm(MICROPHONES_M - coords[0], axis=1)
    delays = distances / 343
    i, j = np.triu_indices(8, 1)
    reference = delays[j] - delays[i]
    rir = np.zeros((8, int(fs * 0.7)))
    for channel, arrival in enumerate(np.rint(fs * delays).astype(int)):
        rir[channel, arrival] = 0.7
        t = np.arange(rir.shape[1] - arrival - 60) / fs
        rir[channel, arrival + 60 :] = 0.03 * np.exp(-17 * t) * rng.standard_normal(len(t))
    np.save(root / "response.npy", rir.astype("float32"))
    source = rng.standard_normal(fs) * np.hanning(fs)
    audio = np.stack([np.convolve(source, curve[:300]) for curve in rir])
    audio /= np.max(abs(audio))
    sf.write(root / "demo.flac", audio.T, fs, subtype="PCM_24")
    result = localize(audio, fs, MICROPHONES_M)
    rows = []
    for scene, xy in enumerate(coords):
        split = ["train", "train", "validation", "test", "unseen_test"][scene // 10]
        shape = scene % 2 + 2 * (split == "unseen_test")
        for rt in (0.2, 0.4, 0.6):
            achieved = rt + rng.normal(0, 0.02)
            for snr in (None, 20, 5):
                row = dict(
                    recording_id=f"s{scene:07d}-r{rt}-n{snr}",
                    audio_path="demo.flac",
                    rir_path="response.npy",
                    sample_rate_hz=fs,
                    split=split,
                    category="rain",
                    room_id=f"room-{shape}-{rt}",
                    shape_id=f"room-{shape}",
                    interpolation=8,
                    dimensions_m=[5.8 + shape * 0.3, 6.2 + 0.11 * shape, 3 + 0.1 * shape],
                    source_xyz_m=list(xy),
                    target_rt60_s=rt,
                    measured_rt60_s=achieved,
                    snr_db=snr,
                    achieved_snr_db=snr,
                    scene_id=f"scene-{scene}",
                    reference_s=reference.tolist(),
                    tdoas_s=result["tdoas_s"]
                    if scene == 0
                    else (reference + rng.normal(0, 1e-5, 28)).tolist(),
                    multilateration_error_m=None if scene == 0 else rng.uniform(0, rt),
                    srp_error_m=rng.uniform(0, rt * 0.75),
                )
                rows.append(row)
    return rows


def test_render_all_pilot_panels(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache/matplotlib")
    )
    rows = synthetic_rows(tmp_path)
    paths = plot_pilot(rows, tmp_path)
    assert {p.stem for p in paths} == {
        "geometry",
        "design",
        "waveforms",
        "gcc",
        "conditions",
        "errors",
    }
    for path in paths:
        assert path.parent == tmp_path / "figures"
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert rows[0]["multilateration_error_m"] is None


def test_empty_pilot(tmp_path):
    with pytest.raises(ValueError, match="No pilot"):
        plot_pilot([], tmp_path)
