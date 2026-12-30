import random
from dataclasses import replace

import pytest

from ssl_research.data import (
    Recording,
    read_manifest,
    training_subset,
    validate_manifest,
    write_manifest,
)


def example(i, split="train", room="room-a"):
    return Recording(
        f"rec-{i}", f"audio/{i}.wav", f"clip-{i}", room, "array-a", 16000, 1.5, 2.0, split
    )


COHORT = (
    example(1),
    example(2),
    example(3),
    example(4, "validation"),
    example(5, "test"),
    example(6, "unseen_test", "room-b"),
)


def test_manifest_round_trip_and_no_overwrite(tmp_path):
    path = tmp_path / "manifest.jsonl"
    write_manifest(path, iter(COHORT))
    assert read_manifest(path, require_complete=True) == COHORT
    with pytest.raises(FileExistsError):
        write_manifest(path, [example(7)])
    assert read_manifest(path) == COHORT


def test_invalid_file_reports_line_number(tmp_path):
    path = tmp_path / "broken.jsonl"
    write_manifest(path, [example(1)])
    with path.open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="line 2"):
        read_manifest(path)


@pytest.mark.parametrize(
    "path", ["", ".", "/abs.wav", "../a.wav", "a/../b", "a//b", "a/./b", r"C:\a", "D:/b"]
)
def test_audio_paths_are_portable_and_relative(path):
    with pytest.raises(ValueError, match="audio_path"):
        replace(example(1), audio_path=path)


@pytest.mark.parametrize(
    "changes",
    [
        {"sample_rate_hz": True},
        {"sample_rate_hz": -1},
        {"x_m": float("inf")},
        {"y_m": float("nan")},
        {"x_m": "1"},
        {"room_id": " "},
        {"source_clip_id": None},
        {"split": "tset"},
    ],
)
def test_malformed_metadata(changes):
    with pytest.raises(ValueError):
        replace(example(1), **changes)


@pytest.mark.parametrize(
    "changes,problem",
    [
        ({"recording_id": "rec-1"}, "recording_id"),
        ({"audio_path": "Audio/1.wav"}, "audio_path"),
        ({"source_clip_id": "clip-1"}, "source_clip_id"),
        ({"array_id": "array-b"}, "array_id"),
        ({"sample_rate_hz": 48000}, "sample_rate_hz"),
        ({"room_id": "room-b"}, "unseen_test"),
    ],
)
def test_cohort_leakage_and_mismatches(changes, problem):
    with pytest.raises(ValueError, match=problem):
        validate_manifest([*COHORT, replace(example(7, "validation"), **changes)])


def test_complete_manifest_and_partial_diagnostics():
    assert validate_manifest([example(1)]) == (example(1),)
    with pytest.raises(ValueError, match="four splits"):
        validate_manifest(COHORT[:-1], require_complete=True)
    with pytest.raises(ValueError, match="Regular test"):
        validate_manifest([*COHORT, example(7, "test", "room-c")], require_complete=True)
    with pytest.raises(ValueError, match="Empty"):
        validate_manifest([])


def test_training_selection_is_matched_nested_and_local():
    state = random.getstate()
    train = training_subset(COHORT, 3, seed=7)
    assert set(train) == set(COHORT[:3])
    assert training_subset(reversed(COHORT), 2, seed=7) == train[:2]
    assert random.getstate() == state
    with pytest.raises(ValueError, match="count"):
        training_subset(COHORT, 4, seed=7)
    with pytest.raises(ValueError, match="seed"):
        training_subset(COHORT, 1, seed=None)


def test_familiar_rooms_checked_at_each_budget():
    rows = (*COHORT, example(7, "train", "room-c"), example(8, "test", "room-c"))
    assert len(training_subset(rows, 4, seed=1, require_complete=True)) == 4
    with pytest.raises(ValueError, match="Regular test"):
        training_subset(rows, 1, seed=1, require_complete=True)
