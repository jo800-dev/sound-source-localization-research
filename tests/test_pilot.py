"""Offline tests for the frozen plan, leakage guard, publishing and recovery."""

import json
from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from ssl_research import pilot
from ssl_research.design import FOLDS, nested_scene_order, plan_scenes, room_registry, settings
from ssl_research.esc50 import _check_blob, _expected
from ssl_research.generation import folder, generate_bundle, jobs, read_bundle
from ssl_research.runs import sha256, write_json


def _catalog(categories=10, takes=1):
    return [
        {
            "filename": f"{f}-{c}-{k}.wav",
            "fold": f,
            "source_clip_id": f"src-{f}-{c}",
            "sha256": f"digest-{f}-{c}-{k}",
            "category": str(c),
            "eligible": True,
            "attribution_key": "example",
        }
        for f in FOLDS
        for c in range(categories)
        for k in range(takes)
    ]


def test_stable_design_and_room_coverage():
    c = settings(pilot.CONFIG)
    clips = _catalog(takes=2)
    scenes = plan_scenes(clips, c)
    assert scenes == plan_scenes(clips[::-1], c)
    assert len(scenes) == 100 and len({s["noise_seed"] for s in scenes}) == 100
    assert Counter(s["split"] for s in scenes) == {
        "train": 60,
        "test": 20,
        "unseen_test": 20,
    }
    assert set(Counter(s["category"] for s in scenes).values()) == {10}
    order = nested_scene_order(scenes, c["seed"])
    assert len(order) == len(set(order)) == 60
    assert {s["shape_id"] for s in scenes if s["scene_id"] in order[:2]} == {
        "familiar-000",
        "familiar-001",
    }
    assert not {s["scene_id"] for s in scenes if s["split"] != "train"} & set(order)
    c["scenes_per_category_fold"] = 1000
    expanded = plan_scenes(clips, c)
    assert len(expanded) == 50000
    assert len({s["position_seed"] for s in expanded}) == 50000


@pytest.mark.parametrize("field", ["source_clip_id", "sha256"])
def test_no_leakage(field):
    clips = _catalog()
    clips[-1][field] = clips[0][field]
    with pytest.raises(ValueError, match="leakage"):
        plan_scenes(clips, settings(pilot.CONFIG))


def test_pinned_esc_tree_and_files(tmp_path):
    path = tmp_path / "tree.json"
    path.write_text('{"tree":[],"truncated":true}')
    with pytest.raises(ValueError, match="GitHub"):
        _expected(path)
    # Standard Git object ID for the empty file.
    _check_blob("test", b"", "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
    with pytest.raises(ValueError, match="differs"):
        _check_blob("test", b"another", "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")


@pytest.mark.parametrize(
    "name,value",
    [
        ("snr_db", "[20]"),
        ("rt60_s", "[0.8]"),
        ("length_m", "[4,8]"),
        ("seed", "true"),
        ("interpolation", "0"),
        ("noise_kind", '"mistyped"'),
    ],
)
def test_bad_settings(name, value, tmp_path):
    path = tmp_path / "config.toml"
    lines = pilot.CONFIG.read_text().splitlines()
    path.write_text(
        "\n".join(f"{name} = {value}" if ln.startswith(name + " =") else ln for ln in lines)
    )
    with pytest.raises(ValueError):
        settings(path)


def test_generate_resume_verify_and_corruption(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "audio").mkdir(parents=True)
    output = tmp_path / "pilot"
    output.mkdir()
    c = settings(pilot.CONFIG)
    c.update(
        rt60_s=[0.2],
        snr_db=[None, 5],
        sample_rate_hz=8000,
        familiar_shapes=1,
        unseen_shapes=1,
        interpolation=2,
    )
    clips = _catalog(categories=1)
    for i, clip in enumerate(clips):
        path = raw / "audio" / clip["filename"]
        sf.write(path, np.random.default_rng(i).uniform(-0.5, 0.5, 40000), 8000)
        clip["sha256"] = sha256(path)
    plan = {
        "scenes": plan_scenes(clips, c),
        "config": c,
        "rooms": room_registry(c),
        "runtime": pilot._runtime(),
        "inputs": {},
        "planning_seconds": 0.0,
    }
    write_json(output / "plan.json", plan)
    (output / "plan.sha256").write_text(sha256(output / "plan.json"))
    pilot.run(output, raw, 1, limit=1)
    assert not (output / "manifest.jsonl").exists()
    job = next(jobs(pilot.load_plan(output)))
    one = output / folder(job) / f"n{job['noise_index']}.flac"
    mtime = one.stat().st_mtime_ns
    # Emulate an interrupted write. Only committed folders may be reused.
    (one.parent.parent / ".pending-aborted").mkdir()
    pilot.run(output, raw, 2)
    assert mtime == one.stat().st_mtime_ns
    rows = pilot.verify(output)
    assert len(rows) == 10
    assert all(r["tdoas_s"] and r["measured_rt60_s"] for r in rows)
    features = json.loads((output / "features.jsonl").read_text().splitlines()[0])
    assert set(features) == {"recording_id", "audio_path", "sample_rate_hz", "tdoas_s"}
    from ssl_research import analysis

    monkeypatch.setattr(analysis, "plot_pilot", lambda *_: None)
    monkeypatch.setattr(analysis, "plot_comparison", lambda *_: None)
    monkeypatch.setattr(analysis, "plot_heights", lambda *_: None)
    analysis.report(rows, output)
    summary = json.loads((output / "results/summary.json").read_text())
    assert summary["test"]["recordings"] == 4
    assert len((output / "train_manifest.jsonl").read_text().splitlines()) == 6
    assert len((output / "test_manifest.jsonl").read_text().splitlines()) == 4
    assert len(features["tdoas_s"]) == 28
    assert all(len(r["source_xyz_m"]) == 3 for r in rows)
    assert len(set(tuple(r["source_xyz_m"]) for r in rows)) == 10
    generate_bundle(raw, tmp_path / "replay", job, c)
    replay = read_bundle(tmp_path / "replay", job, c, deep=True)
    assert replay == rows[:1]
    one.write_bytes(b"corruption")
    with pytest.raises(ValueError, match="Corrupted"):
        pilot.run(output, raw, 1)
    (output / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="plan has changed"):
        pilot.load_plan(output)
