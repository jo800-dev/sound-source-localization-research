# Stage 2 · Eight-channel 3D sound localization

**Research objective.** Find out whether physical penalties let a CNN achieve the same 3D localization accuracy with fewer labeled examples. Stage 2 tests the data and classical references. No CNN was trained. A classical baseline establishes a point of comparison. The correct answer is the simulated XYZ coordinate in metres.

## Dataset and sound identities

The complete [ESC-50 collection](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) is local. All 2,000 original five-second WAVs and four support files matched the GitHub object list. The [license](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) for the full collection is CC BY-NC 3.0. Keep the original credits and describe processing when sharing permitted derivatives. See [source handling](sources.md).

The grouped 60:40 split has 1,200 original clips for development and 800 for testing. It preserves 24 and 16 per category. The clips come from 919 and 605 distinct Freesound uploads respectively. The same upload never occurs in both pools. Development uses internal grouped validation. The paper specifications were preserved, with the researcher's explicit 3D and split revisions recorded in the [pilot protocol](pilot.md).

For an affordable first check, select 250 different clips from 250 uploads spanning all 50 classes and simulate each at two new vectors. The **500 labeled examples** include 300 training-pool examples, 100 tests with familiar rooms and 100 tests with unseen rooms. There are 500 distinct positions. The second position is a separate label but retains its original sound identity for splitting and uncertainty analysis.

The number 1,200 is the available development inventory, not the number rendered in this pilot. The pilot deliberately used a smaller 250-upload subset. Its `ground_truth.csv` contains 500 data rows plus one header row, so a spreadsheet may display 501 lines. It has nine columns because each row stores identifiers, split metadata and the three true coordinates (`x_m`, `y_m`, `z_m`). It does not contain 1,200 source rows because most of the development inventory was reserved for a later, larger simulation campaign.

All source clips passed format and non-silence checks. Among the 250 chosen clips, 185 had persistent post-peak energy, 54 low contrast, 26 possible clipping, 22 narrow bandwidth and 10 too little sound after the maximum to assess persistence. Flags overlap. The 42 with no flag are not guaranteed anechoic. These descriptors cannot identify original noise or reverberation separately. For example, a sustained engine and a strong acoustic tail can both produce persistent energy. The target is the location of the stationary simulated emitter playing each recording.

## Measurement setup

Eight omnidirectional microphones occupy the corners of a 0.8 m cube. Both layers have x and y values ±0.4 m. The two heights are 1.1 and 1.9 m from the floor. Every simulated source is drawn uniformly by volume over the 0.8–2.1 m horizontal annulus with heights of 0.7–2.1 m. Four randomized room shapes × three target decay times give 12 conditions. Two entire shapes are unseen. These engineering choices are provisional. See the [room model](room_model.md).

All 28 GCC-PHAT estimates use audio only. The analytical delay for each pair is calculated separately for scoring. Multilateration minimizes residuals of measured range differences. Near-field SRP-PHAT searches for a 3D point supported by the full signed correlations. Both methods know the allowed volume, including height. See [algorithm details](localization.md).

## Classical baseline results

The primary descriptive metric is **mean 3D Euclidean distance**. All 500 multichannel recordings returned finite predictions from both methods. The training pool here is a partition name only. No estimator was trained.

These errors came from an executed classical-baseline experiment. For every rendered recording, the simulator saved the exact source vector as the reference answer. GCC-PHAT was computed from the eight recorded waveforms, then multilateration and SRP-PHAT independently estimated a vector using those waveforms and the known microphone geometry. The error for one row is the Euclidean distance between the estimated vector and the saved simulator vector. The reported mean is the average of those 200 test-row distances. This is a baseline measurement, not a CNN result and not evidence of label savings.

| Partition | Examples | Mean absolute delay error | Multilateration mean | SRP-PHAT mean |
| --- | ---: | ---: | ---: | ---: |
| Training pool | 300 | 37.14 µs | 9.37 cm | 1.20 cm |
| Familiar-room test | 100 | 22.41 µs | 5.84 cm | 1.39 cm |
| Unseen-room test | 100 | 41.00 µs | 8.35 cm | 2.05 cm |
| **Combined test** | **200** | **31.70 µs** | **7.09 cm** | **1.72 cm** |
| Full pilot | 500 | 34.96 µs | 8.46 cm | 1.41 cm |

**Why do the means differ?** Multilateration actually had a slightly lower median test error (0.51 cm vs 0.61 cm). Large misses changed the mean. Its 95th-percentile test error was 46.60 cm, compared with 4.80 cm for SRP-PHAT. Of 200 tests, 23 multilateration errors and 4 SRP errors exceeded 10 cm. This is a retrospective description, not the eventual CNN success threshold. A distant thunderstorm example at 0.6 s target RT and 20 dB added SNR produced the largest error for both methods, 1.35 m and 0.52 m respectively. Keeping multiple correlation peaks for a joint search appears helpful when individual pair estimates disagree. This observation alone does not establish the underlying cause.

A paired, 2,000-resample bootstrap over 100 test uploads gave exploratory 95% percentile intervals of 4.34–10.36 cm for multilateration and 1.09–2.60 cm for SRP-PHAT. The mean difference (multilateration minus SRP) was 5.37 cm, interval 2.89–8.22 cm. These intervals condition on the sampled room shapes. Familiar and unseen tests use different sounds and positions, so the observed gap cannot be attributed to room novelty alone.

## Acoustics and failure modes

The following comparisons pool all 500 examples. They show patterns worth testing in a larger controlled study. Each position is unique, so conditions do not form matched perturbations.

| Target RT60 | Median measured decay | Median late RIR energy | Delay MAE | Multilateration mean | SRP-PHAT mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 s | 0.199 s | 1.34% | 5.24 µs | 0.79 cm | 0.91 cm |
| 0.40 s | 0.400 s | 10.29% | 21.35 µs | 5.83 cm | 1.29 cm |
| 0.60 s | 0.605 s | 21.83% | 77.35 µs | 18.53 cm | 2.00 cm |

Late energy is the within-recording average fraction of RIR energy remaining 50 ms after direct arrival, summarized by its median across recordings. Of 4,000 channel decays, 42 lacked an adequate T20 fit. Those channel estimates were marked missing. All recordings were retained. No added-noise SNR missed its target by more than 0.000001 dB after encoding.

| Added noise | Delay MAE | Multilateration mean | SRP-PHAT mean |
| --- | ---: | ---: | ---: |
| None | 12.96 µs | 4.98 cm | 0.80 cm |
| 20 dB SNR | 20.35 µs | 7.00 cm | 1.34 cm |
| 5 dB SNR | 71.14 µs | 13.34 cm | 2.07 cm |

- At horizontal radius below 1.25 m the mean errors were 0.49 cm and 0.64 cm. At or above 1.7 m they were 16.91 cm and 2.32 cm. Curvature provides less range information with increasing distance.
- For sources between the microphone layers the means were 5.00 cm and 1.14 cm. Above or below the layers, mean errors increased for both methods.
- Across 45° sectors, delay MAE ranged from 13.75 to 58.93 µs. Thunderstorm, wind and crickets had the largest category means for SRP-PHAT. Each category includes only five original sounds, so avoid ranking categories or sectors as inherently difficult.
- These small simulated errors depend on single stationary point emitters, known array geometry, perfectly synchronized channels, constrained search volume, idealized shoebox reflections and long integration. No claim of equivalent real-room performance is justified.

## Runtime and storage

Four CPU workers on the Intel Mac completed planning and calibration in 35.9 s, followed by 241.9 s of generation, localization and validation including a deliberate checkpoint pause and restart (idle time excluded). The measured generation rate was 2.07 examples/s. The generated dataset occupied 0.95 GiB before plots and derived reports. The largest worker and parent peak RSS measurements were 1.53 GiB and 0.97 GiB respectively. Those are individual high-water marks.

| Simulated recordings | Projected wall time | Projected storage |
| ---: | ---: | ---: |
| 1,000 | 8.7 min | 1.90 GiB |
| 5,000 | 40.9 min | 9.48 GiB |
| 10,000 | 81.2 min | 18.96 GiB |
| 50,000 | 6.73 h | 94.81 GiB |

These are linear projections at the same settings. Sustained thermal load, file overhead, audio compressibility, room count, and execution hardware affect results. The 50,000-example planning test only allocated assignments. **No large-scale audio generation was performed.**

## Where to inspect the evidence

- [Ground-truth vectors](../runs/pilot/esc50-v1/results/ground_truth.csv), [per-recording estimates and errors](../runs/pilot/esc50-v1/results/recordings.csv), [aggregate results](../runs/pilot/esc50-v1/results/summary.json)
- [Room geometry](../runs/pilot/esc50-v1/figures/geometry.png), [3D positions and height estimates](../runs/pilot/esc50-v1/figures/heights.png), [condition distributions](../runs/pilot/esc50-v1/figures/design.png)
- [Microphone waveforms and RIRs](../runs/pilot/esc50-v1/figures/waveforms.png), [28 GCC-PHAT curves](../runs/pilot/esc50-v1/figures/gcc.png), [error distributions](../runs/pilot/esc50-v1/figures/errors.png), [acoustic conditions](../runs/pilot/esc50-v1/figures/conditions.png)
- [Parallel comparison design](../runs/pilot/esc50-v1/figures/comparison.png), [matched IDs and seeds](../runs/pilot/esc50-v1/results/comparison.json), [research papers and sample counts](related_work.md)

The linked run artifacts are local. They can be recreated using [the protocol](pilot.md).

## Recommendation for Stage 3

First agree on a useful accuracy target in metres, an acceptable difference for non-inferiority and which labels count toward the budget. Verify candidate physical residuals for bias across rooms, especially the free-field amplitude assumption. Keep an independent confirmatory test bank. Then, with separate authorization, use the [paired design](comparison.md) to compare fresh models at equal label budgets and determine the smallest budget reaching the target. The current results establish two classical baselines. They do not demonstrate savings in CNN labels.
