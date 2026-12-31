# Which physical constraints are worth trying?

**Recommendation.** Try consistency between reliable time windows first, keeping the supervised XYZ loss. Reserve seven-microphone consistency for a separate comparison. Defer the standalone curvature penalty. These are acoustic feasibility checks. They cannot establish whether a CNN learns with fewer labels.

![Directional and range checks](constraint_checks.png)

## Scope

We used the existing 2,400 development recordings from 1,200 ESC-50 clips and 919 uploads. The five new rooms also received a matched pilot. Two clips from different uploads were selected in each of nine combinations of target reverberation time (0.2, 0.4 or 0.6 s) and noise level (clean, 20 or 5 dB SNR). All 18 uploads were distinct. Both original XYZ positions were reused across the five layouts with fixed microphones and matched noise seeds. This produced 180 in-memory recordings of 36 source positions. The earlier 30 previews of a single other sound were analyzed separately. No test clips, CNN predictions, training, SRP-PHAT or multilateration were used.

Ground truth is used only for scoring and constructing deliberate position errors. The quality filter uses measured timing alone. Comparing known coordinates with nearby alternatives is easier than finding a position from scratch. All results below are descriptive. Repeated placements, windows, masks and new-room recordings are correlated. Thresholds of 5° and 10° are diagnostic choices. They do not replace the study's 20 cm mean-error criterion.

## 1. Temporal consistency

For a stationary sound, different active windows should give the same position. We recomputed 28 GCC-PHAT delays for each of five disjoint one-second windows at 16 kHz with fourfold interpolation. The final reverberant tail is excluded. A window must have measurable delays and at least 1% of the strongest window's power. To filter unreliable windows, fit eight arrival times to the 28 signed differences. Require at least 24 pair residuals to be within 2 cm of sound travel. Keep the temporal check only when at least two windows qualify.

We fit a plane-wave direction to the delay measurements separately for every view. This is a rough bearing estimate with no distance output. Agreement means two estimates differ by at most 5°. We averaged the fractions of agreeing pairs within each recording, then across eligible recordings.

| Recordings | Active coverage | Active agreement | Filtered coverage | Filtered agreement |
|---|---:|---:|---:|---:|
| Original development | 2,286 / 2,400 | 75.26% | 1,761 / 2,400 | 99.28% |
| Original positions used in the pilot | 34 / 36 | 72.06% | 27 / 36 | 100% |
| Same positions across five new rooms | 170 / 180 | 72.35% | 132 / 180 | 100% |

On the same 1,761 retained development recordings, agreement increased from 89.13% before window filtering to 99.28% after filtering. In a negative control using 788 clips with eligible windows in both placements, the same-position pairs agreed 99.62% of the time. Matching the same time window across the two different positions gave only 0.13% agreement. For the full development set, coverage fell from 90.13% at 0.2 s reverberation to 56.63% at 0.6 s. A future model should keep the supervised signal on difficult recordings and skip only the unreliable temporal term.

## 2. Microphone subset consistency

We assessed every subset of six or seven microphones by retaining only the corresponding measured pairs. All masks span three dimensions. Re-extracting nine sample masks directly from the original audio reproduced the retained delays. We compared each subset bearing with the full array and the actual source bearing.

| View | Agreement with all eight within 5° | Within 10° of actual direction | Within 10° in the five-room pilot |
|---|---:|---:|---:|
| Six microphones, 28 masks | 85.05% | 94.72% | 97.14% |
| Seven microphones, 8 masks | 95.66% | 96.56% | 98.61% |
| Eight microphones | Reference | 97.50% | 98.89% |

Agreement alone can mislead. In 236 of 19,200 seven-microphone comparisons the subset agreed with the full array but missed the true direction by more than 10°. Overlapping subsets share measurements. As a separate check, the two disjoint tetrahedra (1, 3, 6, 8) and (2, 4, 5, 7) agreed only 10.17% of the time. Even ideal spherical delays gave just 10.96% agreement. Fitting a plane to a curved wavefront biases these two subsets differently. That result cannot establish that four microphones are physically inadequate.

A constant prediction gives zero consistency loss across both time and microphone views even if the position is wrong. Keep a supervised position anchor. Any future subset comparison needs explicit missing-channel masks and equal exposure to masked examples in the control.

## 3. Wavefront curvature

We removed a common arrival time and three plane-wave slopes from the eight fitted arrival distances. The remaining four dimensions represent deviations from a plane. We compared the measured residual against the curvature predicted at the true XYZ and at an alternative position. The comparison uses root mean squared mismatch across microphones. The reference is the existing robust, cycle-weighted TDOA loss on all pairs. Both use the same measured delays.

| Range displacement | Eligible originals | Curvature favors truth | Existing TDOA favors truth | Curvature favors truth in pilot | TDOA favors truth in pilot |
|---|---:|---:|---:|---:|---:|
| 5 cm | 2,397 | 81.91% | 94.08% | 87.22% | 91.67% |
| 10 cm | 2,393 | 86.34% | 97.18% | 92.78% | 98.06% |
| 20 cm | 2,368 | 87.46% | 98.75% | 91.67% | 100% |
| 40 cm | 2,280 | 88.53% | 99.43% | 94.44% | 100% |

A range offset moves along the 3D ray from the array centre. We also checked azimuth using equal-length horizontal chords and height using vertical shifts. At 20 cm, curvature favored truth in 94.50% of azimuth comparisons and 96.23% of height comparisons. The existing TDOA term gave 99.85% and 99.92%. Alternatives outside the allowed cylinder were excluded. Both valid signs were averaged within each recording before averaging across recordings. Ties within 1e-10 m count separately.

At 20 cm range error the curvature gradient pointed in the corrective radial direction 89.53% of the time. Curvature rescued just 0.23% of comparisons where TDOA failed, while losing 11.53% that TDOA got right, expressed as shares of all eligible comparisons. Along a cube axis, two different ranges can give exactly zero curvature after removing the plane. This cue is unreliable as a general distance constraint. Whether a reweighted combination would improve learning remains unknown.

## Interpretation and reproducibility

The small pilot repeats the same 18 sounds. It cannot establish generalization to other rooms. Its original 36 matching recordings also showed strong timing cues. The single-clip previews gave perfect 20 cm range discrimination for both curvature and TDOA, illustrating why one clip alone is insufficient.

For one next experiment, compare the same position-supervised model with and without filtered temporal consistency. Match recordings, time windows, labels, architecture, starting weights and training budgets. Keep both testing partitions closed until separately authorized.

[Per-recording checks](../runs/constraint-validation/20261230T053754Z-3622b9692f/analysis/views.csv) · [Offset results](../runs/constraint-validation/20261230T053754Z-3622b9692f/analysis/ranking.csv) · [Room breakdown](../runs/constraint-validation/20261230T053754Z-3622b9692f/analysis/view_by_room.csv) · [Matched 20 cm comparisons](../runs/constraint-validation/20261230T053754Z-3622b9692f/analysis/offset_summary.csv)

To recompute the tables and figure from the saved measurements without rendering audio, run from the project root

```sh
R=runs/constraint-validation/20261230T053754Z-3622b9692f
.venv/bin/python -m ssl_research.constraint_checks "$R"
MPLCONFIGDIR="$PWD/.cache/matplotlib" .venv/bin/python scripts/plot_constraint_checks.py "$R/analysis"
```

To regenerate measurements in a separate run, use `.venv/bin/python -m ssl_research.constraint_measure`. This requires the original development recordings, the paired plan and the archived five-room previews. It uses four CPU workers and took about eight minutes on the research Mac. The raw signal diagnostics are stored locally under `runs/`.
