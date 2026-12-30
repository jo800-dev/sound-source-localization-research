import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from ssl_research import runtime
from ssl_research.config import load_config
from ssl_research.runs import start_run

CONFIG = Path(__file__).resolve().parents[1] / "configs/smoke.toml"


def test_load_defaults_and_override():
    config = load_config(CONFIG)
    assert config.device == "auto"
    assert load_config(CONFIG, device="cpu").device == "cpu"
    assert len(config.microphones_m) == 4
    assert config.source_m == (1.2, 3.5)


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("seed", "typo = 17"),
        ("seed", "seed = -17"),
        ("seed", "seed = true"),
        ("device", 'device = "metal"'),
        ("sample_rate_hz", "sample_rate_hz = 16000.5"),
        ("sample_rate_hz", "sample_rate_hz = 999999999"),
        ("source_m", "source_m = [1.0]"),
        ("source_m", "source_m = [1.0, nan]"),
        ("microphones_m", "microphones_m = [[1, 2]]"),
    ],
)
def test_config_rejects_invalid_values(field, replacement, tmp_path):
    path = tmp_path / "bad.toml"
    raw = CONFIG.read_text(encoding="utf-8")
    invalid = re.sub(rf"^{field} = .*", replacement, raw, flags=re.MULTILINE)
    path.write_text(invalid, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_seeding_replays_all_three_libraries():
    def draw():
        runtime.seed_everything(8)
        return random.random(), np.random.random(), torch.rand(2).tolist()

    assert draw() == draw()
    with pytest.raises(ValueError):
        runtime.seed_everything(-1)


def test_cpu_probe_and_unknown_device():
    assert runtime.select_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        runtime.select_device("unknown")


def test_probe_fallback_and_explicit_failure(monkeypatch):
    def probe(name):
        if name == "mps":
            raise RuntimeError("test failure")

    monkeypatch.setattr(runtime, "availability", lambda: {"cuda": False, "mps": True, "cpu": True})
    monkeypatch.setattr(runtime, "_probe", probe)
    with pytest.warns(UserWarning, match="mps probe failed"):
        assert runtime.select_device().type == "cpu"
    with pytest.raises(RuntimeError, match="test failure"):
        runtime.select_device("mps")
    with pytest.raises(RuntimeError, match="unavailable"):
        runtime.select_device("cuda")


def test_status_and_failure_retained(tmp_path):
    with pytest.raises(RuntimeError, match="simulated error"):
        with start_run(tmp_path, config={"seed": 2}, runtime={}) as run:
            path = run / "run.json"
            assert json.loads(path.read_text())["status"] == "running"
            raise RuntimeError("simulated error")
    report = json.loads(path.read_text())
    assert report["status"] == "failed" and "simulated error" in report["error"]
    assert report["config"]["seed"] == 2
    assert "src/ssl_research/runs.py" in report["code"]["file_sha256"]
