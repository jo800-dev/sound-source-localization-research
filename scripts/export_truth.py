"""Export verified recording coordinates without running the comparison report."""

import csv
import json
from pathlib import Path
from sys import argv

FIELDS = "recording_id source_clip_id filename pool split block x_m y_m z_m".split()


def export(root: Path):
    with (root / "measurements.jsonl").open() as handle:
        rows = [json.loads(line) for line in handle]
    result = root / "results"
    result.mkdir(exist_ok=True)
    for pool in ("", "train", "test"):
        selected = [row for row in rows if not pool or row["pool"] == pool]
        path = result / ((pool + "_" if pool else "") + "ground_truth.csv")
        with path.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            for row in selected:
                writer.writerow([*(row[key] for key in FIELDS[:6]), *row["source_xyz_m"]])
        print(path, len(selected))


if __name__ == "__main__":
    export(Path(argv[1]))
