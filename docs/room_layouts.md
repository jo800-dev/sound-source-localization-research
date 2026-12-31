# Five 3D room designs with a fixed array

![Top views of all five rooms with microphone pairs and allowed source positions](room_layouts.png)

The eight microphones stay at the original coordinates in the original order. The cube is 0.8 m on each side and its centre is (0, 0, 1.5) m. Each dot in the diagram represents two microphones at the same horizontal coordinates, one at 1.1 m and one at 1.9 m. The simulator changes the walls around this cube. It never moves, rotates or jitters the array.

| Layout ID | Floor plan | Area | What changes |
|---|---|---:|---|
| `offset` | Rectangle | 48.84 m² | The four walls sit at unequal distances from the array |
| `trapezoid` | Trapezoid | 44.16 m² | Two side walls slope inward |
| `cut-corner` | Pentagon | 45.12 m² | A diagonal surface replaces one right angle |
| `hexagon` | Irregular hexagon | 43.23 m² | Six wall orientations surround the array |
| `ell` | L shape | 52.00 m² | A recessed corner changes the reflection paths |

All ceilings are 3.2 m high. The allowed source radius is 0.8 to 2.1 m and height is 0.7 to 2.1 m. Each polygon surrounds the whole permitted source cylinder with at least half a metre of clearance. The cylinder also contains all eight microphones. This keeps every direct sound path inside the room, including in the L shape. Hidden sources would require a different experiment.

## Run from the project root

The commands use only the paired development inventory. The first checks all 2,400 source positions without rendering. The second creates ten recordings of one original clip at two existing positions across five layouts, using that clip's existing noise and decay targets. The third creates 30 recordings across all three decay targets.

```sh
.venv/bin/python -m ssl_research.layout_preview --check-only
.venv/bin/python -m ssl_research.layout_preview
.venv/bin/python -m ssl_research.layout_preview --all-decays
```

To choose another clip, append `--clip s0000000-r0-n0` or another first-position recording ID from [development ground truth](../runs/stage3/two-positions/development/ground_truth.csv). The default is `s0000002-r1-n1`, at 20 dB signal-to-noise ratio and a 0.4 s decay target. The original five-second mono ESC-50 clip is the excitation in each simulation. Its previously reverberant recordings are never used as the new excitation. All layouts reuse the same noise seed for a given placement.

The program prints a fresh folder in `runs/layout-previews/`. Each example contains an eight-channel 16 kHz FLAC, a 0.70 s impulse response array and a JSON record with the parent ID, unchanged coordinates, new layout, measured decay, 28 GCC-PHAT delays measured from the new audio, seeds and checksums. Each recording has 91,199 samples per channel including the tail. The run's metadata and summary identify the source, settings and file hashes.

**Ground truth.** The 2,400 original XYZ labels still apply. The earlier table links to specific original rooms and recordings, so it stays unchanged. Each preview has its own ID and refers back to its original placement. Do not count these repeated room renderings as extra source positions or append them to the original dataset. Any future training corpus will need a separate manifest linking its newly rendered recordings and room IDs to the original coordinates and upload groups.

## Acoustics and limitations

[The simulator](../src/ssl_research/room_layouts.py) builds polygons with Pyroomacoustics and extrudes them in 3D. It uses third-order image sources plus 6,000 rays, a 0.25 m ray receiver radius, scattering coefficient 0.08 and speed 343 m/s. Randomness in the reverberant tail is seeded independently of the noise. Pyroomacoustics uses process-wide random state, so use separate processes for concurrent renders.

The material names describe synthetic frequency-dependent absorption profiles. They are not measurements of real materials. A common absorption scale is calibrated per layout and target at the fixed reference point (1.4, 0.6, 1.5) m. The median across at least six usable channel decay estimates must be within 5% of the target at that reference. Each estimate extrapolates the decay from -5 to -25 dB. Different source locations can have different measured decay times. The simulator retains those measurements without retuning each source.

These rooms change the reflection model and surface properties as well as the floor plan compared with the [original rooms](room_model.md). Comparing them with the original simulator would measure their combined effect. No training or test assignments have been made for these layouts.

## Verification on 30 December 2026

[Local preview summary](../runs/layout-previews/20261230T053125Z-5ee7515658/summary.json) from two positions of one development clip. Each row includes five reference calibrations and ten preview recordings.

| Target decay | Reference range | Preview range |
|---|---:|---:|
| 0.2 s | 0.197–0.206 s | 0.196–0.214 s |
| 0.4 s | 0.385–0.418 s | 0.392–0.435 s |
| 0.6 s | 0.588–0.619 s | 0.585–0.642 s |

All 240 direct arrivals were within 0.458 sample of the geometric prediction after accounting for the shared fractional-delay filter. A fresh process reproduced one recording per layout at 0.4 s with identical audio and impulse-response hashes. These timing checks do not measure CNN localization accuracy. Regenerate the plan diagram with `.venv/bin/python scripts/plot_room_layouts.py`.
