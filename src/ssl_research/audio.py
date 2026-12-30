"""Read multichannel recordings on demand, with the recorded channel order."""

from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from .data import Recording


def load_audio(record: Recording, root: Path, *, channels: int) -> NDArray[np.float32]:
    """Load [channels, samples] float32. Never resample, mix or reorder implicitly."""
    root = root.resolve(strict=True)
    path = (root / record.audio_path).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Audio path escapes the dataset root")
    with sf.SoundFile(path) as stream:
        if stream.samplerate != record.sample_rate_hz or stream.channels != channels:
            raise ValueError(f"Unexpected sample rate or channel count for {record.recording_id}")
        data = stream.read(dtype="float32", always_2d=True)
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"Empty or nonfinite audio for {record.recording_id}")
    return np.ascontiguousarray(data.T)
