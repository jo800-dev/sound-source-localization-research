"""Strict, versionable inputs for the short diagnostic."""

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

DEVICES = ("auto", "cpu", "mps", "cuda")
Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class DiagnosticConfig:
    seed: int
    device: str
    sample_rate_hz: int
    microphones_m: tuple[Point, ...]
    source_m: Point


def _point(value: object) -> Point:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(type(n) in (int, float) and math.isfinite(n) for n in value)
    ):
        raise ValueError("Positions must be finite [x, y] pairs in metres")
    return float(value[0]), float(value[1])


def load_config(path: Path, *, device: str | None = None) -> DiagnosticConfig:
    """Read all settings and reject typos rather than silently using defaults."""
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    expected = {item.name for item in fields(DiagnosticConfig)}
    if changed := expected.symmetric_difference(raw):
        raise ValueError(f"Missing or unknown config keys: {sorted(changed)}")
    seed, rate = raw["seed"], raw["sample_rate_hz"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if raw["device"] not in DEVICES or (device is not None and device not in DEVICES):
        raise ValueError(f"device must be one of {DEVICES}")
    # Guard against accidental large allocations in this tiny diagnostic.
    if type(rate) is not int or not 8000 <= rate <= 192000:
        raise ValueError("Diagnostic sample_rate_hz must be an integer from 8000 to 192000")
    mics = raw["microphones_m"]
    if not isinstance(mics, list) or not 2 <= len(mics) <= 16:
        raise ValueError("Diagnostic microphones_m must have 2 to 16 rows")
    return DiagnosticConfig(
        seed, device or raw["device"], rate, tuple(map(_point, mics)), _point(raw["source_m"])
    )
