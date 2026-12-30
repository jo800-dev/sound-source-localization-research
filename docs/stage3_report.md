# Stage 3 research report · 29 December 2026

## Did physics reduce the number of labels?

**No saving was demonstrated in these pilots.** With the longer training schedule, all five groups first reached the proposed 20 cm target at **960 labels**. That means 640 recordings to fit each model and 320 to choose its checkpoint. At that budget, adding rotation consistency improved the average by 4.3 mm. It did not move the model down to the next tested budget of 720 labels. With the original schedule, all five groups missed the target even at 1,200.

The clearest lead was a separate control that also trained on rotated examples with their labels rotated accordingly. It crossed at 720 in the longer pilot. This control uses a different training signal from the rotation penalty. Keep the distinction in the study.

**Confirmed percentage reduction remains unknown.** Each schedule used the same single random seed, and neither schedule has an independent test result. No formal five-seed comparison, final refitting or test-set CNN scoring has taken place. The [protocol for review](stage3_protocol.md) explains what must happen before calculating a percentage.

[Initial figures](../runs/stage3/report/pilot_figures.pdf) · [Longer schedule figures](../runs/stage3/extended-report/pilot_figures.pdf) · [Methods and literature](stage3_methods.md) · [Reproduction commands](stage3_protocol.md#reproduce-the-development-work)

## What the experiment measures

For each microphone recording the simulator provides one true position. The network predicts three coordinates in metres. We measure the straight-line distance between the two points, then average the distances. Any microphone pair, sound window or rotated copy stays part of the same labeled example. An error of 20 cm is a target for the **mean**. Individual misses can be much larger.

The shared 8,675-parameter CNN learns from eight synchronized channels, summarized as 160 loudness frames per microphone, and 28 measured GCC-PHAT delays. Two temporal convolutions produce 16 features. The network adds the 28 delays and passes these 44 numbers through two 64-unit layers to predict XYZ. Every group has the same inputs and architecture. The geometry bound already used by GCC-PHAT is shared. The experiment isolates the extra training losses on top of that common physics knowledge.

| Group | What tells the network it made a mistake |
|---|---|
| C | The position differs from the label. |
| E1 | C plus disagreement between measured energy ratios and inverse-square propagation with a fitted diffuse background. |
| E2 | C plus disagreement between predicted distance ratios and a confidence-weighted estimate of direct versus reverberant sound. |
| E3 | C plus disagreement between a rotated prediction and the prediction from rotated inputs. |
| E4 | C plus all three penalties with the same weights as the individual groups. |
| A, supplementary | Average supervised loss for the original and a rotated example with the known label transformed. No consistency penalty. |

For each comparison, the models began with identical untrained weights, used the same training and validation recordings, and saw the same minibatches through the last common epoch. Each model had private training state. Validation rotated over the three development blocks so that each of the N selected labels contributed one out-of-fold prediction per group. Because validation also selects the epoch, these are exploratory estimates.

## The two learning curves

All entries below are **mean validation errors in centimetres**, rounded after pooling individual distances. Lower is better. The CSVs and learning-curve figures use metres. The provisional 0.20 m target was kept fixed across both schedules.

### Original pilot

[Initial validation CSV](../runs/stage3/report/validation.csv) · [Training histories](../runs/stage3/report/history.csv) · [First crossings](../runs/stage3/report/label_efficiency.csv)

| Labels | C | E1 | E2 | E3 | E4 | A |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 34.62 | 34.40 | 34.37 | 34.16 | 33.46 | 32.03 |
| 120 | 31.93 | 31.80 | 31.84 | 31.78 | 31.67 | 31.12 |
| 240 | 27.91 | 27.92 | 27.86 | 27.90 | 27.61 | 27.74 |
| 480 | 24.63 | 24.63 | 24.64 | 24.31 | 24.34 | 22.58 |
| 720 | 23.37 | 23.35 | 23.33 | 23.07 | 23.19 | 21.33 |
| 960 | 22.30 | 22.20 | 22.25 | 21.99 | 22.12 | 21.39 |
| 1,200 | 21.11 | 21.13 | 21.14 | 20.96 | 20.89 | **19.33** |
| First at or below 20 cm | Missed | Missed | Missed | Missed | Missed | 1,200 |

**Why try a longer schedule?** At the largest budget C selected epochs 117, 111 and 115 out of 120. A [separate check](../runs/stage3/duration/summary.csv) increased the cosine horizon to 240 while retaining the original stopping rule. One fold reached 15.39 cm at epoch 240. The other two selected epochs 35 and 47 with much larger errors of 23.51 and 24.14 cm. That suggested the short patience could end training too early. The next comparison changed the epoch cap, minimum training duration and patience together. It cannot separate their effects.

### Longer schedule sensitivity analysis

This follow-up was chosen **after inspecting development results**. It restarts from the matched untrained state with the same seed, examples and physics coefficients. It is neither an independent replication nor a second seed.

![Mean 3D errors and changes relative to C for the longer development pilot](../runs/stage3/extended-report/figures/learning_curves.png)

[Validation statistics](../runs/stage3/extended-report/validation.csv) · [Paired differences](../runs/stage3/extended-report/contrasts.csv) · [Predictions](../runs/stage3/extended-report/predictions.csv) · [First crossings](../runs/stage3/extended-report/label_efficiency.csv)

| Labels | C | E1 | E2 | E3 | E4 | A |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 32.44 | 32.20 | 32.44 | 31.10 | 30.70 | 28.34 |
| 120 | 28.59 | 28.43 | 28.40 | 28.13 | 28.01 | 26.05 |
| 240 | 26.46 | 26.62 | 26.57 | 26.19 | 26.30 | 23.88 |
| 480 | 23.59 | 23.56 | 23.50 | 23.18 | 23.13 | 20.15 |
| 720 | 21.80 | 21.79 | 21.86 | 21.47 | 21.34 | **18.01** |
| 960 | **19.31** | **19.29** | **19.20** | **18.88** | **19.25** | 15.91 |
| 1,200 | 16.63 | 16.62 | 16.52 | 16.45 | 16.54 | 14.42 |
| First at or below 20 cm | 960 | 960 | 960 | 960 | 960 | 720 |

**Which penalty helped?** E3 had the lowest mean of the three individual constraints at all seven budgets in the longer run. E1 and E2 had small and occasionally adverse effects. At 60 labels E4 improved on C by 1.75 cm, with a descriptive interval from 3.92 cm better to 0.23 cm worse. E4 beat E3 at four budgets and trailed it at three. At 960 E4's mean was 3.7 mm worse than E3's. The combined penalty has no consistent advantage here. The grid cannot resolve changes between its tested budgets.

**How uncertain are these numbers?** At 960 the conditional 95% intervals were 17.93–20.67 cm for C and 17.50–20.24 cm for E3. The paired difference E3 minus C was −4.30 mm with an interval of −6.25 to −2.32 mm. Pairing helps because the same sounds are difficult for both models. Each interval uses 3,000 resamples of whole uploads within development blocks. They describe variation across sounds for these particular fitted models. They omit variation from new training draws, checkpoint selection, setting choices and new rooms. Do not treat them as formal tests across budgets.

**Is 1,200 enough?** It spans the proposed target under the longer schedule, so it is a useful maximum for this comparison. Learning still improved between 960 and 1,200. There is no demonstrated plateau. At 1,200 C's fitting error was 9.52 cm against 16.63 cm on validation. The validation median was 10.07 cm, standard deviation 23.64 cm and root mean square 28.89 cm. Despite the improved mean, **28 of 1,200** validation errors exceeded a metre in the longer run, up from **13** in the initial run. Keep large misses visible alongside the mean. See [initial large errors](../runs/stage3/report/large_errors.csv), [longer-run large errors](../runs/stage3/extended-report/large_errors.csv) and [training curves](../runs/stage3/extended-report/figures/training.png).

## Checks on the data and the physics

The full dataset passed the Stage 2 verifier and [Stage 3 audit](../runs/stage3/audit.json). All 2,000 WAVs and XYZ positions were unique. Recorded geometry, label files, sampling rate, 91,199 samples per channel and the ordering and bounds of 28 measured delays agreed with the study design. The cube has 0.8 m sides and centre (0, 0, 1.5) m. No original upload crossed blocks. A [duplicate check](../runs/stage3/overlap.json) found no identical active half-second excerpt across blocks in 83,005 windows at a 0.1 s hop. This screen cannot rule out edited copies.

| Partition | Rows | Distinct uploads | Rows sharing a Stage 2 pilot upload | Rows from other uploads |
|---|---:|---:|---:|---:|
| Development, blocks 1–3 | 1,200 | 919 | 261 | 939 |
| Familiar test, block 4 | 400 | 294 | 93 | 307 |
| Unseen test, block 5 | 400 | 311 | 93 | 307 |

The earlier pilot included 50 identical examples in **each** test block. Excluding their entire uploads removes 93 rows per block. The remaining 307 rows represent 244 and 261 uploads respectively. Both room families appeared in the earlier pilot. The Stage 3 audit inspected data integrity and assignments across all partitions. Only development blocks entered training and CNN evaluation. See the [confirmation proposal](stage3_protocol.md#independent-confirmation).

- **Inputs.** Recomputed GCC-PHAT on 27 recordings covering every development block, noise level and target decay time. The largest difference from cached delays was 1.27 × 10⁻¹⁰ s. The largest raw-versus-cached prediction difference was 1.12 × 10⁻⁸ m in the [front-end check](../runs/stage3/checks/front_end.json). No test features were cached for learning.
- **E1.** The free-field approximation alone overpredicted level contrasts. The fitted diffuse-background model gave a mean absolute pair discrepancy of 0.72 dB at correct positions versus 1.52 dB at deliberately mismatched positions. The fitted background can also absorb distance information. Sensor gain calibration and stationary noise remain assumptions.
- **E2.** Relative to a simulator impulse-response reference reserved for diagnostics, the recording-only DRR estimate had 1.22 dB mean absolute pair error and correlation 0.849. Error rose from 0.85 dB in clean recordings to 1.79 dB at 5 dB SNR. In 124 low-quality recordings it was 3.29 dB, worse than always predicting a zero contrast (2.54 dB). Weighting by squared recording quality limits this contribution. Retain E2 only as an explicitly approximate constraint under review. Do not substitute simulator DRR.
- **Redundancy.** E1 and E2 share a distance prediction. Raw observed pair contrasts correlated at 0.673. Their residual correlation relative to ideal geometry was 0.064. There is room for distinct information, but these measurements do not establish independent effects.
- **E3.** All 24 proper cube rotations passed coordinate round trips, delay sign, sensor and pair checks including fresh GCC-PHAT extraction. Training used the three nonidentity horizontal rotations that preserve height. At 1,200 labels the average yaw inconsistency fell from 12.89 cm for C to 11.99 cm for E3 in the longer run. A rotated recording turns the reflections along with the source.
- **Optimization.** Finite and nonzero gradients were measured both initially and after fitting the preliminary controls. Numerical derivative checks and exact zero-weight comparisons passed. With all physics weights zero, the control loss, gradients and updated parameters matched. See [gradient data](../runs/stage3/checks/gradients.csv), [nine acoustic conditions](../runs/stage3/checks/physics_by_condition.csv) and [DRR validation](../runs/stage3/physics/validation.csv).

## Could the CNN be memorizing sounds?

With the longer schedule at 1,200 labels, C's validation error rose from 0.166 m to 1.533 m after deliberately scrambling the training labels. Reassigning measured delays at evaluation raised it to 2.170 m and reassigning the envelopes raised it to 0.236 m. This points to a strong dependence on spatial timing, with a smaller contribution from the audio branch.

For a second check, 150 sounds in the held-out development folds had another placement in the old pilot. Their uploads were excluded from the respective fitting subsets. C's new predictions missed those second positions by 0.181 m on average. Repeating its first predictions would have missed by 1.886 m. The original schedule gave 0.224 m and 1.884 m respectively. The acoustics also varied between placements. The results argue against simply assigning a fixed location to each sound. They cannot rule out every shortcut. [Shuffled controls](../runs/stage3/extended-report/shuffled.csv) · [Cue and position probes](../runs/stage3/extended-report/memorization.csv)

## Transfer between rooms

A separate 30-run diagnostic used only development recordings. Models trained in one room geometry on 160 examples for 120 fixed epochs. Each evaluation used 40 familiar and 40 held-out geometry examples from a different block. The two geometries then exchanged roles, keeping assessment IDs fixed. This ran in three folds across five groups. Both figure collections include the same [room study](../runs/stage3/transfer/summary.csv).

| Mean error in cm | C | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|---:|
| Familiar geometry | 26.39 | 26.52 | 26.44 | 26.14 | 26.21 |
| Held-out geometry | 25.09 | 24.96 | 24.97 | 24.71 | 24.71 |

The apparent advantage of the held-out geometry reverses direction depending on which room supplied the training data. Two shapes and one seed cannot establish a reliable generalization effect. The two 400-row test partitions remain outside this analysis.

## Work completed and computational cost

There are 304 completed diagnostic and pilot fits. These include two preliminary controls, five small group checks, three duration checks, 30 room fits and two sets of 132 runs. Each set comprises 105 main trials, 21 augmentation controls and six shuffled controls. The original and longer comparisons each passed matching checks for 126 trials across 21 combinations of budget and fold, including initial weights, sample IDs, common epoch batch order, file digests and recomputed prediction errors. Each report contains 22,680 prediction rows because many labels recur across groups and budgets.

Before the main pilot, the two preliminary controls on fold 1 with seed 2653 averaged 31.12 cm at 60 labels and 20.43 cm at 1,200 labels. These used a 90-epoch limit and informed the gradient checks. The initial three-fold control curve was completed before comparing the main physics groups.

The first 105 main fits took 283 seconds elapsed. The longer 105 took 2,019 summed worker-seconds. Interruptions and recovery make a complete elapsed time unavailable for that schedule. For the longer schedule, E1 used about 10% more worker time than C, E2 6%, E3 47% and E4 82%. A used 36% more. These measurements include different stopping times and system load.

The proposed 525 fits extrapolate to **2.80 worker-hours** on this Intel Mac, or 56 minutes with ideal three-worker sharing. Allow **60–90 minutes** for planning, plus supplementary controls, refits and evaluation. Peak measured memory for a main worker was 360 MiB. Estimated trial files total 149 MiB before reports and additional runs. The implementation uses one CPU thread per process. No new hardware, library upgrade or dataset download was needed. [Run ledger](../runs/stage3/extended-report/runs.csv) · [Costs by group](../runs/stage3/extended-report/computing.csv) · [Extrapolation](../runs/stage3/extended-report/summary.json)

## What a label costs

At a budget of 960, each draw selects 960 unique positions including validation. The [planned five-seed audit](../runs/stage3/planned_labels.csv) finds 1,169 distinct positions across those five draws. Moreover, all **1,200** development labels already contributed to designing and checking the procedure. The 150 alternative positions were used only for a separate diagnostic. Rotations add no measured labels. Any future percentage must specify whether it describes one application of the fixed procedure or the cost of developing it. This study so far has no evidence that collecting fewer total labels would reproduce the result from scratch.

**Recommended decision.** Review the [proposed formal protocol](stage3_protocol.md), especially the accuracy tolerance, accounting for tuning and eligibility for independent confirmation. Retain both pilot schedules and the augmentation control. The formal study is paused for that review.
