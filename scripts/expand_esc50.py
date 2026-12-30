"""Render every ESC-50 file once, keeping the first pilot placement per file."""

import csv
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from sys import argv
from time import perf_counter

from ssl_research.design import plan_scenes, seed_for, settings
from ssl_research.generation import folder
from ssl_research.pilot import DEFAULT, RAW, load_plan, run
from ssl_research.rooms import sample_position
from ssl_research.runs import sha256, write_json


def extend(output: Path, config_path: Path):
    start = perf_counter()
    pilot = load_plan(DEFAULT)
    config = settings(config_path)
    count = config["scenes_per_category_fold"]
    if count != 8 or config != {**pilot["config"], "scenes_per_category_fold": count}:
        raise ValueError("Only the number of scenes can change")
    with (DEFAULT / "sources.csv").open() as handle:
        sources = [
            dict(row, fold=int(row["fold"]), eligible=row["eligible"] == "True")
            for row in csv.DictReader(handle)
        ]
    scenes = pilot["scenes"].copy()
    existing = {s["filename"] for s in scenes}
    for scene in plan_scenes(sources, config):
        if scene["filename"] in existing:
            continue
        name = f"s{len(scenes):07d}"
        seed = seed_for(config["seed"], "position", name)
        scene.update(
            scene_id=name,
            position_seed=seed,
            noise_seed=seed_for(config["seed"], "noise", name),
            source_xyz_m=list(sample_position(seed)),
        )
        scenes.append(scene)
    # Keep the same category, source block, geometry and noise for each replacement.
    remaining = {}
    selected = {s["filename"] for s in scenes}
    for source in sources:
        if source["filename"] not in selected:
            remaining.setdefault((int(source["block"]), source["category"]), []).append(source)
    seen = set()
    reuse = []
    for scene in scenes:
        if scene["filename"] not in seen:
            seen.add(scene["filename"])
            reuse.append(scene)
            continue
        clip = remaining[scene["block"], scene["category"]].pop()
        for key in ("filename", "source_clip_id", "fold", "sha256", "attribution_key"):
            scene[key] = clip[key]
        scene["scene_id"] = "full-" + scene["scene_id"]
    if len(scenes) != 2000 or Counter(s["filename"] for s in scenes) != Counter(
        s["filename"] for s in sources
    ):
        raise ValueError("Expected each original exactly once")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, output / "config.toml")
    for name in ("sources.csv", "ESC-LICENSE.txt"):
        shutil.copyfile(DEFAULT / name, output / name)
    cache = Path("runs/expanded/esc50-v1")
    for scene in reuse:
        path = folder(scene)
        root = DEFAULT if (DEFAULT / path).exists() else cache
        if (root / path / "complete.sha256").exists():
            shutil.copytree(root / path, output / path)
    plan = {
        "dataset": "ESC-50 expanded",
        "placements_per_file": 1,
        "expansion_sha256": sha256(Path(__file__)),
        "created_utc": datetime.now(UTC).isoformat(),
        "pilot_sha256": sha256(DEFAULT / "plan.json"),
        "inputs": {name: sha256(output / name) for name in pilot["inputs"]},
        "config": config,
        "scenes": scenes,
        "planning_seconds": perf_counter() - start,
        **{key: pilot[key] for key in ("source_verification", "runtime", "rooms")},
    }
    write_json(output / "plan.json", plan)
    (output / "plan.sha256").write_text(sha256(output / "plan.json") + "\n")


if __name__ == "__main__":
    target = Path(argv[1])
    extend(target, Path(argv[2]))
    run(target, RAW, workers=6)
