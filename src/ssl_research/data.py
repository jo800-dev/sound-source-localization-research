"""Portable metadata for a cohort of simulated multichannel recordings.

Use a stable source_clip_id for all derivatives of one original clip, a room_id
for each room, and an array_id identifying geometry **and channel order**.
Validation checks metadata, not audio content, symlinks or the IDs' provenance.
"""

import json
import math
import random
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, get_args

Split = Literal["train", "validation", "test", "unseen_test"]


@dataclass(frozen=True, slots=True)
class Recording:
    """One labeled example. audio_path is relative to the dataset root."""

    recording_id: str
    audio_path: str
    source_clip_id: str
    room_id: str
    array_id: str
    sample_rate_hz: int
    x_m: float
    y_m: float
    split: Split
    z_m: float | None = None

    def __post_init__(self) -> None:
        for name in ("recording_id", "audio_path", "source_clip_id", "room_id", "array_id"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or not value
                or not value.isprintable()
                or value != value.strip()
            ):
                raise ValueError(f"Invalid {name}")
        path = PurePosixPath(self.audio_path)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != self.audio_path
            or "\\" in self.audio_path
            or ":" in self.audio_path
        ):
            raise ValueError("audio_path must be a canonical relative POSIX path")
        if self.split not in get_args(Split):
            raise ValueError(f"Unknown split: {self.split!r}")
        if type(self.sample_rate_hz) is not int or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be a positive integer")
        for value in (self.x_m, self.y_m) if self.z_m is None else (self.x_m, self.y_m, self.z_m):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Coordinates must be finite numbers in metres")


def validate_manifest(
    records: Iterable[Recording], *, require_complete: bool = False
) -> tuple[Recording, ...]:
    """Check one fixed-array, fixed-rate cohort and return its rows.

    Partial manifests are useful for diagnostics. For a complete experiment
    also require all splits and familiar rooms for the regular test set.
    """
    rows = tuple(records)
    if not rows:
        raise ValueError("Empty manifest")
    ids: set[str] = set()
    paths: set[str] = set()
    sources: dict[str, Split] = {}
    rooms: dict[Split, set[str]] = {split: set() for split in get_args(Split)}
    for row in rows:
        if not isinstance(row, Recording):
            raise ValueError("Expected Recording rows")
        if (row.z_m is None) != (rows[0].z_m is None):
            raise ValueError("Mixed dimensions")
        if row.array_id != rows[0].array_id or row.sample_rate_hz != rows[0].sample_rate_hz:
            raise ValueError("Expected a single array_id and sample_rate_hz")
        if row.recording_id in ids:
            raise ValueError(f"Duplicate recording_id: {row.recording_id}")
        ids.add(row.recording_id)
        # Prevent two names for one file on case-insensitive macOS volumes.
        key = unicodedata.normalize("NFC", row.audio_path).casefold()
        if key in paths:
            raise ValueError(f"Duplicate audio_path: {row.audio_path}")
        paths.add(key)
        if sources.setdefault(row.source_clip_id, row.split) != row.split:
            raise ValueError(f"source_clip_id crosses splits: {row.source_clip_id}")
        rooms[row.split].add(row.room_id)
    familiar = rooms["train"] | rooms["validation"] | rooms["test"]
    if overlap := familiar & rooms["unseen_test"]:
        raise ValueError(f"Room also used outside unseen_test: {min(overlap)}")
    if require_complete:
        if not all(rooms.values()):
            raise ValueError("All four splits are required")
        if not rooms["test"] <= rooms["train"]:
            raise ValueError("Regular test rooms must occur in training")
    return rows


def write_manifest(path: str | Path, records: Iterable[Recording]) -> None:
    """Write a new UTF-8 JSON Lines file without overwriting existing records."""
    rows = validate_manifest(records)
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(asdict(row), allow_nan=False) + "\n")


def read_manifest(path: str | Path, *, require_complete: bool = False) -> tuple[Recording, ...]:
    """Read JSON Lines and check the entire cohort before returning any rows."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                rows.append(Recording(**json.loads(line)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
    return validate_manifest(rows, require_complete=require_complete)


def training_subset(
    records: Iterable[Recording], count: int, *, seed: int, require_complete: bool = False
) -> tuple[Recording, ...]:
    """Return a reproducible prefix for both groups, independent of row order.

    Keeping seed and cohort fixed gives nested subsets across label budgets.
    Save selected IDs with each run to preserve exact membership. This is
    unstratified. Use require_complete=True with a full manifest to check
    familiar-room coverage at the requested label budget.
    """
    rows = validate_manifest(records)
    train = [row for row in rows if row.split == "train"]
    if type(count) is not int or not 1 <= count <= len(train):
        raise ValueError(f"Invalid count for {len(train)} training recordings")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    train.sort(key=lambda row: row.recording_id)
    random.Random(seed).shuffle(train)
    selected = tuple(train[:count])
    if require_complete:
        held_out = [row for row in rows if row.split != "train"]
        validate_manifest([*selected, *held_out], require_complete=True)
    return selected
