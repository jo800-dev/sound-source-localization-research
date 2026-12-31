"""New-room checks using synthetic signals only, without the study cache."""

import json
from dataclasses import asdict, replace

import numpy as np
import pyroomacoustics as pra
import pytest
import soundfile as sf

from ssl_research import room_layouts as rooms
from ssl_research.layout_preview import load_clip, render_example
from ssl_research.rooms import MICROPHONES_M

XYZ = (1.3, -0.7, 1.75)


@pytest.mark.parametrize("layout", rooms.DESIGNS, ids=lambda d: d.name)
def test_fixed_cube_and_coverage(layout):
    restored = rooms.Layout(**json.loads(json.dumps(asdict(layout))))
    assert restored == layout and hash(restored) == hash(layout)
    assert layout.clearance >= 0.5
    room = rooms._build_room(layout, 0.4)
    xy = [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)]
    expected = [(x, y, z) for z in (1.1, 1.9) for x, y in xy]
    np.testing.assert_array_equal(room.mic_array.R.T, expected)
    assert room.fs == 16000 and room.c == 343
    assert len(room.walls) == len(layout.corners) + 2
    assert len({tuple(w.absorption) for w in room.walls}) >= 4
    for w in room.walls:
        assert np.ptp(w.absorption) > 0 and np.all((w.absorption > 0) & (w.absorption < 1))
    for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        for z in (0.7, 2.1):
            point = layout.check_position([2.1 * np.cos(angle), 2.1 * np.sin(angle), z])
            assert room.is_inside(point)


@pytest.mark.parametrize("layout", rooms.DESIGNS, ids=lambda d: d.name)
def test_calibrate_render_replay(layout):
    threads = pra.constants.get("num_threads")
    r = rooms.calibrate(layout, 0.4)
    assert r.calibration_rt60_s == pytest.approx(0.4, rel=0.05)
    impulse = np.array([1.0, 0.0])
    audio, h, rt = r.simulate(impulse, XYZ, None, 23)
    assert audio.shape == (8, 11201) and h.shape == (8, 11200)
    np.testing.assert_allclose(audio[:, :-1], h, atol=1e-12)
    assert np.max(abs(rooms.direct_peak_errors(h, XYZ))) < 1
    assert rooms.median_rt(rt) == pytest.approx(0.4, rel=0.2)
    replay, _ = r.simulate_rirs(XYZ)
    np.testing.assert_array_equal(h, replay)
    assert pra.constants.get("num_threads") == threads


def test_room_rejects_invalid_inputs():
    d = rooms.DESIGNS[0]
    with pytest.raises(ValueError, match="counterclockwise"):
        replace(d, corners=d.corners[::-1])
    with pytest.raises(ValueError, match="clearance"):
        replace(d, corners=((-2, -3), (3, -3), (3, 3), (-2, 3)))
    with pytest.raises(ValueError, match="clearance"):
        replace(d, height=2.3)
    with pytest.raises(ValueError, match="material"):
        replace(d, walls=d.walls[:-1])
    with pytest.raises(ValueError, match="target"):
        rooms.calibrate(d, 0.8)
    for point in ((1, 2, 1), (0.5, 0, 1), (1, 0, 2.2), (0, 1, np.nan), (1, 1)):
        with pytest.raises(ValueError):
            d.check_position(point)
    with pytest.raises(ValueError, match="six"):
        rooms.median_rt([None] * 3 + [0.4] * 5)
    with pytest.raises(ValueError, match="development"):
        load_clip([], "unknown")


def test_preview_preserves_source_and_remeasures(tmp_path):
    mono = np.random.default_rng(12).standard_normal(16000)
    room = rooms.calibrate(rooms.DESIGNS[-1], 0.4)
    dest = tmp_path / "preview"
    info = render_example(dest, room, mono, "fixture", XYZ, 20, 7)
    meta = json.loads((dest / "record.json").read_text())
    assert meta["source_xyz_m"] == list(XYZ)
    assert meta["microphones_m"] == MICROPHONES_M.tolist()
    assert meta["parent_recording_id"] == "fixture" and meta["preview_id"] != "fixture"
    assert meta["achieved_snr_db"] == pytest.approx(20, abs=0.01)
    assert len(info["tdoas_s"]) == 28
    assert sf.info(dest / "audio.flac").channels == 8
    assert np.load(dest / "rir.npy", allow_pickle=False).shape == (8, 11200)
    with pytest.raises(FileExistsError):
        render_example(dest, room, mono, "fixture", XYZ, 20, 7)
