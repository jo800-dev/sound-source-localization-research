"""Small synthetic tests for the source loader. No ESC audio is required."""

import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from ssl_research.sources import assess_source, prepare_audio, scan_esc10


def test_resampling_dc_level_and_alias_rejection(tmp_path):
    path = tmp_path / "tone.wav"
    t = np.arange(44_100) / 44_100
    samples = 0.1 + 0.3 * np.cos(2 * np.pi * 800 * t) + 0.4 * np.cos(2 * np.pi * 13_000 * t)
    sf.write(path, samples, 44_100, subtype="FLOAT")
    resampled = prepare_audio(path)
    assert resampled.dtype == np.float64 and resampled.shape == (16_000,)
    assert resampled.mean() == pytest.approx(0, abs=1e-14)
    assert np.max(np.abs(resampled)) == pytest.approx(0.9)
    spectrum = np.abs(np.fft.rfft(resampled))
    assert np.argmax(spectrum) == 800
    assert spectrum[3000] < 0.005 * spectrum[800]  # 13 kHz would alias to 3 kHz.
    qa = assess_source(path)
    assert qa["prepared_samples"] == 16_000 and qa["eligible"]
    assert qa["duration_s"] == 1.0
    # Filter boundary effects can put the strongest frame at either edge.
    assert {"narrow_band", "low_contrast"} <= set(qa["flags"].split(","))
    json.dumps(qa, allow_nan=False)


def test_contrast_and_post_peak_cues(tmp_path):
    # Equal frame shape lets us predict the RMS ratio exactly.
    path = tmp_path / "step.wav"
    frame = np.tile([-0.25, 0.25], 160)
    audio = np.concatenate([np.tile(frame, 10), np.tile(frame * 0.01, 40)])
    sf.write(path, audio, 16_000, subtype="FLOAT")
    qa = assess_source(path)
    assert qa["frame_contrast_db"] == pytest.approx(40)
    assert qa["post_peak_db"] == pytest.approx(10 * np.log10((1 + 1e-4) / 2))
    assert "persistent_energy" in qa["flags"]
    sf.write(path, audio[::-1], 16_000, subtype="FLOAT")
    qa = assess_source(path)
    assert qa["post_peak_db"] is None
    assert "short_after_peak" in qa["flags"]


def test_quality_silent_and_clipped(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(500), 44_100)
    with pytest.raises(ValueError, match="Silent"):
        prepare_audio(path)
    qa = assess_source(path)
    assert not qa["eligible"] and qa["gain"] is None
    json.dumps(qa, allow_nan=False)
    sf.write(path, np.tile([-1.0, 1.0], 100), 16_000)
    qa = assess_source(path)
    assert qa["eligible"] and "check_clipping" in qa["flags"]


def test_known_tails_and_background_are_ranked_as_review_cues(tmp_path):
    path = tmp_path / "event.wav"
    fs = 16_000
    time = np.arange(fs) / fs
    rng = np.random.default_rng(38)
    event = rng.standard_normal(fs)
    background = rng.standard_normal(fs)

    def assess(decay_s, noise):
        amplitude = np.exp(-np.log(1000) * time / decay_s)
        clip = 0.1 * (event * amplitude + noise * background)
        sf.write(path, clip, fs, subtype="FLOAT")
        return assess_source(path)

    short_tail = assess(0.3, 0.0001)
    long_tail = assess(0.9, 0.0001)
    noisy = assess(0.3, 0.2)
    assert short_tail["post_peak_db"] < long_tail["post_peak_db"]
    assert short_tail["frame_contrast_db"] > noisy["frame_contrast_db"]
    assert "low_contrast" in noisy["flags"]


@pytest.mark.parametrize("bad", [np.ones((40, 2)), np.array([0.0, np.nan])])
def test_reject_wrong_channel_count_and_nonfinite(tmp_path, bad):
    path = tmp_path / "bad.wav"
    sf.write(path, bad, 16_000, subtype="FLOAT")
    with pytest.raises(ValueError, match="mono"):
        prepare_audio(path)


@pytest.fixture
def esc(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "audio").mkdir()
    (tmp_path / "meta/esc50.csv").write_text(
        "filename,fold,target,category,esc10,src_file,take\n"
        "1-23-B-0.wav,1,0,dog,True,23,B\n"
        "2-90-A-1.wav,2,1,rooster,False,90,A\n"
        "1-23-A-0.wav,1,0,dog,True,23,A\n"
    )
    # Omit the nonmember's audio and ensure the scan does not try to open it.
    rng = np.random.default_rng(4)
    for take in "AB":
        sf.write(tmp_path / f"audio/1-23-{take}-0.wav", rng.normal(0, 0.1, 8000), 8000)
    return tmp_path


def test_esc10_identity_filter_and_fingerprint(esc):
    a, b = scan_esc10(esc)
    assert a["take"] == "A" and b["take"] == "B"
    assert a["category"] == "dog" and a["fold"] == 1
    assert a["source_clip_id"] == b["source_clip_id"] == "freesound-23"
    assert a["attribution_key"] == "1-23-A.ogg"
    assert a["sha256"] == hashlib.sha256((esc / "audio" / a["filename"]).read_bytes()).hexdigest()
    assert a["sha256"] != b["sha256"]
    assert a["prepared_samples"] == 16_000
    assert a["bandwidth_90_hz"] > 2500
    json.dumps([a, b], allow_nan=False)


@pytest.mark.parametrize(
    "extra",
    [
        "1-23-A-0.wav,1,0,dog,True,23,A",
        "2-23-C-0.wav,2,0,dog,True,23,C",
        "../other.wav,1,0,dog,True,23,C",
        "1-23-C-0.wav,1,0,dog,Unknown,23,C",
    ],
)
def test_reject_inconsistent_metadata(esc, extra):
    with (esc / "meta/esc50.csv").open("a") as handle:
        handle.write(extra + "\n")
    with pytest.raises(ValueError):
        scan_esc10(esc)
