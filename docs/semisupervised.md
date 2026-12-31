# How many position labels does microphone timing save?

**Completed on 30 December 2026.** The semi-supervised physics CNN gave the smallest mean error at all 16 budgets where an unlabeled pool was available. **The supervised baseline and both timing methods first met 20 cm at 900 labels.** This finer grid supplies no evidence of an earlier crossing for physics under the primary criterion. The previous grid went straight from 480 to 960, so the new result also refines the baseline.

[Learning curves PDF](../runs/stage3/semisupervised-v1/validation/learning_curves.pdf) · [Values in metres](../runs/stage3/semisupervised-v1/validation/validation.csv) · [Seed crossings](../runs/stage3/semisupervised-v1/validation/crossings.csv) · [Matched differences](../runs/stage3/semisupervised-v1/validation/paired.csv) · [Verification](../runs/stage3/semisupervised-v1/validation/verified.json)

| Mean validation error in cm | C supervised | T labeled timing | U semi-supervised control | ST semi-supervised timing |
|---:|---:|---:|---:|---:|
| 30 labels | 34.204 | 33.414 | 34.494 | 32.078 |
| 480 | 23.682 | 23.583 | 24.007 | 23.277 |
| 720 | 21.830 | 21.616 | 22.655 | 21.287 |
| 840 | 20.417 | 20.361 | 21.465 | 20.007 |
| 900 | 19.954 | 19.830 | 20.719 | 19.539 |
| 960 | 19.689 | 19.465 | 20.495 | 19.071 |
| 1,200 | 17.781 | 17.692 | 18.868 | 17.354 |

![Development curves for all four groups](../runs/stage3/semisupervised-v1/validation/learning_curves.png)

At 840 labels, ST averaged 20.0067 cm, just over the cutoff. The difference from 20 cm is tiny compared with its 0.78 cm standard deviation across seeds. The cutoff was applied before rounding. At 900 labels, ST improved on C in all five seeds, by 4.15 mm on average. Three ST seeds met 20 cm at 900 versus two C seeds. Across the individual seed curves ST first crossed earlier than C in one seed and tied in four. U first met the mean target at 1,200. The seed draws are dependent.

At 900 labels each draw has 450 original clips. Each fit uses 600 labeled positions and 300 for validation, plus 1,000 masked positions for U and ST. The five draws together include 2,014 distinct labeled positions at this budget. The secondary fixed-subset check places C at 20.057 cm at 900 and 19.613 cm at 960, while ST averages 19.626 cm at 900. This sensitivity to the evaluated sounds is a reason for caution. Keep the original full-validation criterion.

The audit verified 990 trial records and recomputed 226,800 distances from saved development predictions. No new testing or refitting took place. The earlier Stage 2 pilot inspected uploads associated with 93 examples in each reserved test block. That exposure must be disclosed in future independent evaluation.

## Study design

This exploratory follow-up reuses the paired development recordings. The primary measure is the mean 3D distance from the prediction to the simulated position, with a target of **20 cm or less**. For each method, report the smallest measured label budget that reaches this target. Compare the values before rounding. Show missed crossings and variability across seeds. No interpolation, test scoring, new claim of equivalence or percentage saving is part of this study.

## Four comparisons

All four CNNs receive the same eight microphone envelopes and 28 measured GCC-PHAT time differences. Even the control uses the existing geometry bound on delay searches. The experiment studies the additional effect of the **training loss**.

| Group | Labeled fitting examples | Extra recordings with hidden coordinates |
|---|---|---|
| C | Position error | None |
| T | Position error + timing geometry | None |
| U | Position error | Stability under mild signal perturbations |
| ST | Position error + timing geometry | Timing geometry |

Compare T with C to isolate the labeled timing penalty. Compare ST with T to measure the change when more recordings contribute timing information. Compare ST with U to check whether the physics approach beats a generic semi-supervised alternative given equal access to recordings. ST and U also differ on the labeled penalty, so this comparison cannot isolate the unlabeled loss alone. The number of examples and arithmetic operations differs between supervised and semi-supervised training. The same stopping rule can lead to different numbers of updates.

### Why timing can supply information without an XYZ label

If a prediction puts the sound closer to one microphone, the sound should usually arrive there earlier. For microphones i and j, use the predicted position p and known microphone coordinates to calculate

```text
path residual = distance(p, mic j) − distance(p, mic i) − 343 × measured delay(j − i)
```

All distances are in metres, delays in seconds. The 28 measured delays come from the recordings. True source positions, simulator arrival times, room responses, file names and room IDs are excluded from the prediction inputs. The geometric loss is the mean over pairs and recordings of a weighted smooth L1 penalty on the residual. Its transition is 2 cm, approximately the distance sound travels in one sample at 16 kHz. A pair gets less weight when its measured path difference disagrees with the other microphones.

For reproducibility, let B be the 28 × 8 matrix with −1 at i and +1 at j. Write d for the vector of observed path differences. The orthogonal projection onto consistent pair differences is B Bᵀ d / 8 for this complete graph. With e equal to d minus this projection, each pair has weight 1 / (1 + (e / 0.02)²). The original measurements remain the targets. A reflection can produce mutually consistent delays, so this weighting cannot guarantee a direct path.

In the development cache, 5,982 of 67,200 measured pair delays received less than half weight. At least one such pair occurred in 470 of 2,400 recordings. These figures measure inconsistency, not the true rate of bad measurements.

All groups retain the original smooth L1 loss on radial position error with an 8 cm transition. Each added term has coefficient 0.5. U matches a detached clean prediction to the prediction after masking 10% of frames in expectation across all channels together and adding independent delay jitter with a standard deviation of half a sample. These are fixed exploratory choices. See [configuration](../configs/semisupervised.toml), [loss code](../src/ssl_research/stage3/semiloss.py) and [base settings](../configs/stage3-paired.toml).

## What one label buys

The budget is the number of labeled positions available **per draw, including validation**. Each ESC-50 clip has two independently simulated 3D placements and contributes two labels when selected. The 1,200 clips represent 919 uploads. Every excerpt and both placements of an upload stay in the same development block. The two fitting blocks supply all fitting and masked recordings. The entire third block is excluded from both, even its unused examples. Other excerpts of an upload within fitting blocks may have a different label status.

For example, at 720 labels the draw contains 360 clips. A model fits 480 labeled positions and validates on 240. U and ST can also see the acoustic measurements of 1,120 additional positions in the two fitting blocks. Their coordinates are masked. The experiment simulates limited annotation using existing data. It does not measure how many clips were collected or the total cost of the entire research program.

- Use nested budgets of 30, 60, 90, 120, 180, 240, 360, 480, 600, 720, 840, 900, 960, 1,200, 1,440, 1,920 and 2,400 positions. The fine spacing focuses on low-data behavior and the previous crossing between 480 and 960.
- Rotate all three development blocks for each of five seeds. Each seed contributes one validation prediction per selected position. Average the distances within seed, then average all five means. The primary criterion is a mean of at most 0.20 m. Report the individual seed crossings as a sensitivity check. The repeated draws overlap and do not supply five independent datasets.
- In each fold, U and ST use one additional observation per labeled training observation, cycling through random permutations of the same masked pool. All eligible observations are seen at least once. At 2,400 labels no masked examples remain, so only C and T apply.
- Reinitialize weights, gradients, optimizer and scheduler for each fresh fit. Methods within a seed, budget and fold have the same untrained weights, labeled examples, batch order and schedule. No transfer across budgets. AdamW runs for 120 to 240 epochs with patience 60 and an improvement criterion of 0.5 mm. Validation chooses checkpoints.
- The grid has 990 entries including 105 original C fits at the seven previously measured budgets. Verify the historical identifiers, data, weights, batch order and artifacts. Reuse **scores only**. Keep the original [five-group results](paired_results.md) and selection unchanged.

## Interpretation and reproduction

The full search and earlier development already used all 2,400 labels. The extra budgets were chosen after seeing the earlier curves. Both the validation recordings and checkpoint choices can change with the budget. A first crossing is a descriptive result on this grid. Independent confirmation remains necessary for the research hypothesis. No final refit or testing is included.

As a secondary check, [common_480.csv](../runs/stage3/semisupervised-v1/validation/common_480.csv) restricts the saved predictions at budgets of 480 or more to exactly the same 160 validation positions per fold within each seed. This helps assess how much differences in the mix of sounds affect the curves. The primary criterion still uses every validation prediction at each budget. This check uses the same fitted models and cannot provide independent confirmation.

Run these commands from the project root. The first checks the design without training. The second audits a **completed** study and rebuilds its report from saved development predictions.

```sh
.venv/bin/python -m ssl_research.stage3.semi_run
.venv/bin/python -m ssl_research.stage3.semi_report
```

The [progress file](../runs/stage3/semisupervised-v1/training.json) counts only new fits. The [study record](../runs/stage3/semisupervised-v1/study.json) freezes the inputs, options, source hashes and allocations. The engine refuses an incompatible restart. Training requires separate explicit authorization. Keep the original cache and historical results alongside the new run directory.
