from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from ssl_research.audio import load_audio
from ssl_research.data import Recording

ROW = Recording("rec", "pair.wav", "clip", "room", "pair", 16_000, 1, 3, "test")


def test_preserve_channels_and_float_range(tmp_path):
    audio = np.array([[0, 3.5], [1.25, 0], [0.5, -2]], dtype=np.float32)
    sf.write(tmp_path / ROW.audio_path, audio, ROW.sample_rate_hz, subtype="FLOAT")
    samples = load_audio(ROW, tmp_path, channels=2)
    assert samples.dtype == np.float32 and samples.flags.c_contiguous
    np.testing.assert_array_equal(samples, audio.T)
    with pytest.raises(ValueError, match="channel"):
        load_audio(ROW, tmp_path, channels=1)
    with pytest.raises(ValueError, match="sample rate"):
        load_audio(replace(ROW, sample_rate_hz=8_000), tmp_path, channels=2)


def test_nonfinite_audio(tmp_path):
    sf.write(tmp_path / ROW.audio_path, [[0.1, np.nan]], ROW.sample_rate_hz, subtype="FLOAT")
    with pytest.raises(ValueError, match="nonfinite"):
        load_audio(ROW, tmp_path, channels=2)


def test_reject_symlink_escape(tmp_path):
    root = tmp_path / "audio"
    root.mkdir()
    outside = tmp_path / "other"
    outside.touch()
    (root / ROW.audio_path).symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        load_audio(ROW, root, channels=2)
