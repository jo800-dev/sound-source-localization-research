import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ssl_research.stage3 import confirmation
from ssl_research.stage3.confirmation import export_confirmation, paired_bounds, score_locked
from ssl_research.stage3.evaluation import cluster_means, confirm_pair, select
from ssl_research.stage3.protocol import ARMS, BUDGETS, digest, read_config
from ssl_research.stage3.runner import matrix
from ssl_research.stage3.transfer import shape, transfer_split


def test_selection_is_first_observed_and_wont_report_unconfirmed():
    grid = pd.DataFrame(
        [
            dict(budget=n, group=g, mean_m=e)
            for g in ARMS
            for n, e in zip(BUDGETS, [0.4, 0.35, 0.21, 0.19, 0.22, 0.19, 0.18], strict=True)
        ]
    )
    grid.loc[grid.group == "E1", "mean_m"] = 0.25
    out = select(grid, 0.2)
    assert out[0]["min_budget"] == 480 and out[1]["min_budget"] is None
    assert all(o["confirmed_reduction_pct"] is None for o in out)
    with pytest.raises(ValueError):
        select(grid.iloc[:-1], 0.2)
    assert confirm_pair(480, None, 0.15, 0.18, [-0.005, 0.005], 0.2, 0.02)[1] is None
    assert confirm_pair(480, 240, 0.15, 0.205, [-0.005, 0.005], 0.2, 0.02)[1] is None
    assert confirm_pair(480, 240, 0.15, 0.18, [-0.020, 0.005], 0.2, 0.02)[1] is None
    assert confirm_pair(480, 240, 0.15, 0.18, [-0.01, 0.015], 0.2, 0.02)[1] == 50
    assert confirm_pair(240, 480, 0.15, 0.18, [-0.01, 0.015], 0.2, 0.02)[1] == -100


def test_bootstrap_preserves_pairing_and_uploads():
    # Two dependent excerpts add up to one unit of resampling.
    x = np.array([[0.05, 0.15], [0.15, 0.25], [0.1, 0.2], [0.9, 1.0]])
    b = cluster_means(x, ["a", "a", "b", "c"], [1, 1, 1, 2], np.random.default_rng(1), 1000)
    np.testing.assert_allclose(b[:, 1] - b[:, 0], 0.10)
    assert len(np.unique(np.round(b[:, 0], 6))) == 3
    two = np.stack([x, x + 0.01])
    d = paired_bounds(two, ["a", "a", "b", "c"], repetitions=1000)
    np.testing.assert_allclose(d[:, 1] - d[:, 0], 0.10)


def test_formal_selection_on_synthetic_summary_only(tmp_path, monkeypatch):
    config = read_config()
    study = dict(settings=config, engine=confirmation.engine())
    (tmp_path / "study.json").write_text(json.dumps(study))
    rows = [
        dict(id=str(i), block=i // 400 + 1, room=str(i % 6), upload=str(i)) for i in range(1200)
    ]
    monkeypatch.setattr(
        confirmation, "load_samples", lambda: SimpleNamespace(rows=rows, fingerprint="fake")
    )
    synthetic = pd.DataFrame(
        [
            dict(
                id=str(j),
                group=g,
                budget=n,
                seed=s,
                best_epoch=78 + f,
                error_m=0.18 if n >= 720 and g != "E2" else 0.23,
            )
            for j, (s, n, f, g, _) in enumerate(matrix(config, "formal"))
        ]
    )
    monkeypatch.setattr(confirmation, "collect", lambda *args: (synthetic, synthetic, None))
    decision = confirmation.select_formal(tmp_path)
    assert len(decision["refits"]) == 45
    assert all(r["epochs"] == 80 and len(r["ids"]) == r["budget"] for r in decision["refits"])
    assert len(pd.read_csv(tmp_path / "seed_crossings.csv")) == 25
    assert len(pd.read_csv(tmp_path / "validation_grid.csv")) == 35
    assert decision == confirmation.select_formal(tmp_path)
    synthetic.loc[synthetic.group == "E2", "error_m"] = 0.17
    with pytest.raises(ValueError, match="already locked"):
        confirmation.select_formal(tmp_path)
    synthetic.drop(index=0, inplace=True)
    with pytest.raises(ValueError, match="Incomplete"):
        confirmation.select_formal(tmp_path)


def test_locked_confirmation_synthetic_only(tmp_path, monkeypatch):
    cfg = read_config()
    groups = dict(zip(ARMS, [960, 720, None, 960, 480], strict=True))
    plan = dict(config=cfg, selection=[dict(group=g, min_budget=n) for g, n in groups.items()])
    errors = pd.DataFrame(
        [
            dict(
                seed=s,
                budget=n,
                group=g,
                split="test",
                recording_id=str(i),
                upload=str(i // 2),
                error_m=0.14 + 0.001 * i + (0.035 if g == "E4" else 0),
            )
            for g, n in groups.items()
            if n
            for s in cfg["design"]["formal_seeds"]
            for i in range(10)
        ]
    )
    manifest = {str(i): str(i // 2) for i in range(10)}
    score = score_locked(plan, errors, expected_uploads=manifest, repetitions=1000)
    assert score["E1"]["reduction_pct"] == 25
    assert score["E3"]["reduction_pct"] == 0
    assert score["E2"]["reduction_pct"] is None
    assert score["E4"]["status"] == "equivalence unconfirmed"
    with pytest.raises(ValueError, match="Missing paired"):
        score_locked(plan, errors.iloc[1:], expected_uploads=manifest, repetitions=100)
    with pytest.raises(ValueError, match="sealed manifest"):
        score_locked(plan, errors.loc[errors.recording_id != "0"], expected_uploads=manifest)
    monkeypatch.setenv(
        "MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache/matplotlib")
    )
    (tmp_path / "selection.json").write_text(json.dumps(plan))
    args = dict(
        selection_hash=digest(plan), expected_uploads=manifest, manifest_hash=digest(manifest)
    )
    export_confirmation(tmp_path, errors, **args)
    for file in ["results.json", "results.csv", "label_reduction.pdf", "label_reduction.png"]:
        assert (tmp_path / "confirmation" / file).stat().st_size > 0
    args["manifest_hash"] = "changed"
    with pytest.raises(ValueError, match="manifest digest"):
        export_confirmation(tmp_path, errors, **args)
    errors.loc[0, "budget"] = 720
    with pytest.raises(ValueError, match="Budget"):
        score_locked(plan, errors, expected_uploads=manifest, repetitions=100)


def test_room_swap_matched_evaluation():
    rows = [
        dict(upload=f"u{i}", room=f"shape{i % 2}-r{i % 3}", block=i // 400 + 1) for i in range(1200)
    ]
    first, second = (transfer_split(rows, 1, r, 384) for r in ("shape0", "shape1"))
    assert first.valid == second.valid and len(first.valid) == 80
    assert len(first.fit) == len(second.fit) == 160
    for split in (first, second):
        assert not set(split.fit) & set(split.valid)
        assert len({shape(rows[i]) for i in split.fit}) == 1
        assert len({shape(rows[i]) for i in split.valid}) == 2
