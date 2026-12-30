"""Off-grid 3D checks. No measured delays are synthesized from labels in the pipeline."""

import numpy as np
import pyroomacoustics as pra
import pytest

from ssl_research.generation import reference_delays, score
from ssl_research.rooms import MICROPHONES_M
from ssl_research.spatial import localize, multilaterate


@pytest.mark.parametrize(
    "xyz",
    [
        [0.91, 0.52, 0.72],
        [-1.21, 0.94, 1.38],
        [-0.96, -1.67, 1.83],
        [1.47, -0.62, 2.06],
    ],
)
def test_known_position_3d(xyz):
    # Build a separate reflection-free test room with a corner origin.
    room = pra.ShoeBox([6, 6, 3], fs=16000, max_order=0)
    room.set_sound_speed(343.0)
    center = np.array([3.0, 3.0, 0.0])
    room.add_source(center + xyz, signal=np.random.default_rng(71).normal(size=4000))
    room.add_microphone_array((MICROPHONES_M + center).T)
    room.simulate()
    out = localize(room.mic_array.signals, 16000)
    assert out["failures"] == {}
    assert len(out["tdoas_s"]) == 28
    ref = reference_delays(xyz)
    np.testing.assert_allclose(out["tdoas_s"], ref, atol=0.2 / 16000)
    np.testing.assert_allclose(multilaterate(ref), xyz, atol=0.0001)
    metrics = score(out, xyz)
    assert metrics["multilateration_error_m"] < 0.04
    assert metrics["srp_error_m"] < 0.08


def test_z_resolves_mirror_source():
    bottom, top = reference_delays([1, 0, 1.1]), reference_delays([1, 0, 1.9])
    # pair 0-4 is vertically aligned
    assert bottom[3] > 0 and top[3] < 0
    assert np.allclose(multilaterate(top), [1, 0, 1.9], atol=0.0001)


def test_failure_not_reported_as_a_valid_coordinate():
    out = localize(np.zeros((8, 500)), 16000)
    assert set(out["failures"]) == {"gcc", "multilateration", "srp"}
    assert out["srp_xyz_m"] is None
    with pytest.raises(ValueError, match="cube"):
        localize(np.zeros((8, 500)), 16000, MICROPHONES_M[::-1])
