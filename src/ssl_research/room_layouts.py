"""Alternative 3D room designs. The original rooms module stays frozen for study replay."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyroomacoustics as pra

from .acoustics import _real_array
from .design import seed_for
from .rooms import (
    _PRA_LOCK,
    MAX_RADIUS_M,
    MAX_Z_M,
    MICROPHONES_M,
    MIN_RADIUS_M,
    MIN_Z_M,
    RIR_DURATION_S,
    SPEED_M_S,
    _t20,
    add_noise,
    render,
)

RATE = 16_000
ORDER = 3
RAYS = 6000
RECEIVER_M = 0.25
SCATTERING = 0.08
MASTER_SEED = 20261230
TARGETS = (0.2, 0.4, 0.6)
CALIBRATION_XYZ = (1.4, 0.6, 1.5)
BANDS_HZ = (125, 250, 500, 1000, 2000, 4000, 8000)
# Synthetic relative energy-loss spectra, not measured material coefficients.
PROFILES = {
    "hard": (0.74, 0.70, 0.68, 0.68, 0.70, 0.72, 0.76),
    "plaster": (0.89, 0.92, 0.96, 1.00, 1.03, 1.05, 1.05),
    "curtain": (0.80, 0.97, 1.25, 1.46, 1.55, 1.60, 1.57),
    "floor": (0.70, 0.78, 0.90, 1.00, 1.15, 1.28, 1.33),
    "ceiling": (1.14, 1.31, 1.39, 1.44, 1.43, 1.39, 1.35),
}


@dataclass(frozen=True)
class Layout:
    """Counterclockwise wall starts in metres relative to the array's floor projection."""

    name: str
    corners: tuple[tuple[float, float], ...]
    walls: tuple[str, ...]
    height: float = 3.2

    def __post_init__(self):
        p = _real_array(self.corners, "corners")
        if p.shape != (len(self.walls), 2) or len(p) < 3 or not set(self.walls) <= PROFILES.keys():
            raise ValueError("Specify a material for every wall")
        # Keep layouts immutable and hashable even when read from JSON.
        object.__setattr__(self, "corners", tuple(tuple(map(float, row)) for row in p))
        object.__setattr__(self, "walls", tuple(self.walls))
        # Positive angular steps totalling exactly one turn guarantee a simple
        # polygon around the origin, including the recessed corner in the L.
        q = np.roll(p, -1, axis=0)
        steps = np.arctan2(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0], (p * q).sum(axis=1))
        if np.any(steps <= 0) or np.any(steps >= math.pi) or not math.isclose(sum(steps), math.tau):
            raise ValueError("Expected one counterclockwise circuit around the array")
        if not math.isfinite(self.height) or self.clearance < 0.5 - 1e-10:
            raise ValueError("Insufficient clearance for the full source volume")

    @property
    def clearance(self):
        """Minimum distance to any surface over the complete allowed source volume."""
        p = np.asarray(self.corners)
        edges = np.roll(p, -1, axis=0) - p
        u = np.clip(-(p * edges).sum(axis=1) / (edges**2).sum(axis=1), 0, 1)
        nearest = np.linalg.norm(p + u[:, None] * edges, axis=1).min()
        return float(min(nearest - MAX_RADIUS_M, MIN_Z_M, self.height - MAX_Z_M))

    @property
    def area(self):
        x, y = np.asarray(self.corners).T
        return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2

    def check_position(self, xyz):
        # Both the source and all microphones are inside a convex cylinder
        # contained in the room. Every direct segment therefore remains inside.
        p = _real_array(xyz, "xyz")
        if (
            p.shape != (3,)
            or not MIN_Z_M <= p[2] <= MAX_Z_M
            or not MIN_RADIUS_M - 1e-12 <= np.linalg.norm(p[:2]) <= MAX_RADIUS_M + 1e-12
        ):
            raise ValueError("Position outside the original source volume")
        return p


DESIGNS = (
    Layout(
        "offset",
        ((-2.8, -3.6), (4.6, -3.6), (4.6, 3.0), (-2.8, 3.0)),
        ("hard", "plaster", "curtain", "plaster"),
    ),
    Layout(
        "trapezoid",
        ((-4.0, -3.2), (4.0, -3.2), (2.8, 3.2), (-3.0, 3.2)),
        ("hard", "plaster", "curtain", "plaster"),
    ),
    Layout(
        "cut-corner",
        ((-3.5, -3.2), (3.7, -3.2), (3.7, 1.0), (1.2, 3.5), (-3.5, 3.5)),
        ("hard", "plaster", "hard", "curtain", "plaster"),
    ),
    Layout(
        "hexagon",
        ((-3.9, -1.7), (-1.8, -3.5), (2.7, -3.0), (4.1, 0.6), (1.9, 3.7), (-2.9, 3.0)),
        ("hard", "plaster", "hard", "curtain", "plaster", "curtain"),
    ),
    Layout(
        "ell",
        ((-3.0, -3.0), (4.8, -3.0), (4.8, 1.8), (2.2, 1.8), (2.2, 4.6), (-3.0, 4.6)),
        ("hard", "plaster", "curtain", "hard", "curtain", "plaster"),
    ),
)


def absorption(profile, scale):
    """Energy absorption at each nominal octave centre, in BANDS_HZ order."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected positive finite absorption scale")
    coeff = -np.expm1(-scale * np.array(PROFILES[profile]))
    if not np.all((0 < coeff) & (coeff < 1)):
        raise ValueError("Absorption outside the open unit interval")
    return coeff.tolist()


def _material(profile, scale):
    return pra.Material(
        dict(center_freqs=list(BANDS_HZ), coeffs=absorption(profile, scale)),
        scattering=SCATTERING,
    )


def _build_room(layout, scale):
    """Build the polygon around the fixed array. No translation, jitter or rotation."""
    room = pra.Room.from_corners(
        np.array(layout.corners).T,
        fs=RATE,
        max_order=ORDER,
        materials=[_material(k, scale) for k in layout.walls],
    )
    room.extrude(layout.height, materials={k: _material(k, scale) for k in ("floor", "ceiling")})
    if not math.isclose(room.get_volume(), layout.area * layout.height, rel_tol=1e-5):
        raise RuntimeError("Simulator volume differs from floor plan")
    room.set_sound_speed(SPEED_M_S)
    room.set_ray_tracing(n_rays=RAYS, receiver_radius=RECEIVER_M, time_thres=RIR_DURATION_S)
    room.add_microphone_array(MICROPHONES_M.T.copy())
    if not np.array_equal(room.mic_array.R.T, MICROPHONES_M):
        raise RuntimeError("Microphone positions or channel order changed")
    return room


def direct_peak_errors(rir, xyz):
    """Diagnostic only. Signed sample offsets at the direct arrival on each channel."""
    expected = np.linalg.norm(MICROPHONES_M - xyz, axis=1) * RATE / SPEED_M_S
    expected += pra.constants.get("frac_delay_length") // 2
    window = np.rint(expected).astype(int)[:, None] + np.arange(-10, 11)
    local = np.take_along_axis(rir, window, axis=1)
    peak = np.argmax(abs(local), axis=1)
    return window[np.arange(len(peak)), peak] - expected


def _impulses(layout, xyz, scale):
    # Seed both native and Python parts. Use a process per concurrent renderer.
    with _PRA_LOCK:
        threads = pra.constants.get("num_threads")
        try:
            pra.constants.set("num_threads", 1)
            pra.random.seed(seed_for(MASTER_SEED, layout.name, xyz.tolist()))
            room = _build_room(layout, scale)
            room.add_source(xyz)
            room.compute_rir()
        finally:
            pra.constants.set("num_threads", threads)
    h = np.zeros((8, round(RIR_DURATION_S * RATE)))
    for row, (impulse,) in zip(h, room.rir, strict=True):
        n = min(len(row), len(impulse))
        row[:n] = impulse[:n]
    if not np.all(np.isfinite(h)) or not np.any(h, axis=1).all():
        raise RuntimeError("Invalid impulse responses")
    if np.max(abs(direct_peak_errors(h, xyz))) > 1:
        raise RuntimeError("Direct-path timing error exceeds one sample")
    return h, tuple(_t20(row, RATE) for row in h)


def median_rt(decays):
    valid = [v for v in decays if v is not None and math.isfinite(v) and v > 0]
    if len(valid) < 6:
        raise ValueError("Fewer than six measurable decays")
    return float(np.median(valid))


@dataclass(frozen=True)
class CalibratedRoom:
    layout: Layout
    target_rt60_s: float
    scale: float
    calibration_rt60_s: float

    def simulate_rirs(self, xyz):
        return _impulses(self.layout, self.layout.check_position(xyz), self.scale)

    def simulate(self, mono, xyz, snr_db, noise_seed):
        """Return unnormalized eight-channel audio, impulse responses and decay estimates."""
        rir, decays = self.simulate_rirs(xyz)
        audio, _ = add_noise(render(mono, rir), snr_db, noise_seed)
        return audio, rir, decays


@lru_cache(maxsize=32)
def calibrate(layout, target_rt60_s):
    """Calibrate at a fixed reference position, never at the example being labeled."""
    if target_rt60_s not in TARGETS:
        raise ValueError("Choose a target of 0.2, 0.4 or 0.6 seconds")
    p = np.asarray(layout.corners)
    perimeter = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).sum()
    surface = 2 * layout.area + perimeter * layout.height
    scale = 24 * math.log(10) * layout.area * layout.height / (SPEED_M_S * surface * target_rt60_s)
    for _ in range(5):
        _, decays = _impulses(layout, layout.check_position(CALIBRATION_XYZ), float(scale))
        measured = median_rt(decays)
        if abs(measured / target_rt60_s - 1) <= 0.05:
            return CalibratedRoom(layout, target_rt60_s, float(scale), measured)
        scale *= measured / target_rt60_s
    raise RuntimeError(f"Calibration failed for {layout.name} at {target_rt60_s} s")
