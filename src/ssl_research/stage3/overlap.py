"""Conservative screen for duplicated active segments in the original ESC-50 WAVs."""

import csv
from collections import defaultdict
from hashlib import sha256

import numpy as np
import soundfile as sf

from ..runs import write_json
from .audit import ROOT, WORK, require


def scan():
    seen = defaultdict(set)
    compared = 0
    with (ROOT / "sources.csv").open() as file:
        sources = list(csv.DictReader(file))
    for r in sources:
        x, rate = sf.read("data/raw/ESC-50/audio/" + r["filename"], dtype="int16")
        require(x.shape == (5 * 44100,) and rate == 44100, "Unexpected raw WAV")
        # Half-second windows, 100 ms spacing. Ignore silence and near-constant padding.
        windows = np.lib.stride_tricks.sliding_window_view(x, rate // 2)[:: rate // 10]
        for k, segment in enumerate(windows):
            if np.ptp(segment.astype("int32")) < 64:
                continue
            key = sha256(segment.tobytes()).digest()
            seen[key].add((r["block"], r["source_clip_id"], r["filename"], k))
            compared += 1
    collisions = [sorted(s) for s in seen.values() if len({row[0] for row in s}) > 1]
    report = dict(
        wav_count=len(sources),
        checked_active_windows=compared,
        window_s=0.5,
        hop_s=0.1,
        duplicated_across_blocks=len(collisions),
        collisions=collisions,
    )
    write_json(WORK / "overlap.json", report)
    print(len(sources), compared, len(collisions))
    require(not collisions, "Duplicated active segments require review")


if __name__ == "__main__":
    scan()
