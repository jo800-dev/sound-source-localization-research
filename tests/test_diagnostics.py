import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ssl_research.__main__ import main
from ssl_research.config import load_config
from ssl_research.diagnostics import smoke
from ssl_research.runs import sha256

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_smoke_and_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    config = load_config(ROOT / "configs/smoke.toml", device="cpu")
    first = smoke(config, tmp_path)
    second = smoke(config, tmp_path)
    assert first != second
    metadata = json.loads((first / "run.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["config"]["seed"] == config.seed
    assert metadata["environment"]["device"] == "cpu"
    assert (first / "diagnostic.png").read_bytes().startswith(b"\x89PNG")
    a, b = [json.loads((run / "summary.json").read_text()) for run in (first, second)]
    assert a["diagnostic_only"] and a["optimizer_steps"] == 0
    assert a["audio_shape"][0] == 4 and a["pairs"] == 6
    assert a["wav_file_sha256"] == sha256(first / "diagnostic.wav")
    assert a["samples_sha256"] == b["samples_sha256"]
    assert sha256(first / "delays.csv") == sha256(second / "delays.csv")
    table = pd.read_csv(first / "delays.csv")
    error = np.abs(table.measured_s - table.expected_s) * config.sample_rate_hz
    descriptive = stats.describe(error)
    assert descriptive.nobs == 6
    assert descriptive.minmax[1] == pytest.approx(a["max_abs_error_samples"])
    assert descriptive.mean == pytest.approx(a["mean_abs_error_samples"])
    assert descriptive.minmax[1] <= 1

    argv = ["ssl_research", "check-manifest", str(first / "manifest.jsonl")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1  # The diagnostic manifest is deliberately incomplete.
    monkeypatch.setattr(sys, "argv", [*argv, "--partial"])
    main()
