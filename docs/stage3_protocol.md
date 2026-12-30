# Stage 3 · proposed formal protocol for review

**Status on 29 December 2026.** Diagnostic and pilot training is complete. The formal matrix, final refits and independent testing await review. Read the [pilot results](stage3_report.md) and [methods](stage3_methods.md) before approving this proposal. The original [methodology](../SSL_Methodology.md) and [experimental design](../SSL_Experimental_Design.md) are preserved. The Stage 3 brief specifies the current 3D design.

## Decisions to approve before starting

1. **Meaning of a saving.** Compare the minimum labeled budget per application of a fixed training procedure. Include validation. Also report the union of labels across repeated draws, tuning and all budgets. The pilot already used 1,200 development labels. A separate prospective study with tuning confined to each budget would be needed to demonstrate end-to-end savings for a new project.
2. **Accuracy and equivalence.** Propose a mean 3D error at most **0.20 m** and a symmetric acceptable difference strictly inside **±0.02 m** relative to C. These engineering tolerances are a quarter of the cube side and a tenth of the target, respectively. They were in the pilot design before the matched comparison. They need a use-case rationale from the researcher. They are neither a physical resolution limit nor a published universal criterion. Do not adjust them to produce a different winning budget. A materially better model outside the band would be reported separately as a possible improvement and would fail this strict equivalence definition.
3. **Training.** Use the [longer schedule](../configs/stage3-extended.toml) consistently. Keep E1 as the modified inverse-square model and E2 as a quality-weighted recording-only approximation. Approve their assumptions or defer any unsupported arm before the formal run. Retain the rotated-supervision comparison A as a supplement outside the 525. A has no role in selecting the winning main arm.
4. **Independent testing.** Predefine eligibility, sample size, room population, maximum tolerable uncertainty and provenance for an independent familiar-room bank and a separate unseen-room bank. Decide whether to commission new data. The current tests have prior exposure. The recommendation below avoids a claim of fresh confirmation on those data.

Record the dated approved version, hashes of inputs, environment, analysis code and decision rules before training. If changes are needed after seeing formal results, preserve the original analysis and identify the change as exploratory. Never optimize using final test scores.

## Question and endpoint

Does adding a physical penalty reduce the number of labeled sound positions required for equivalent independently confirmed accuracy? For each recording compute the 3D Euclidean distance in metres between predicted and true XYZ. The primary error is the arithmetic mean of those distances. Lower is better. The primary endpoint is the percentage difference in selected label requirements, subject to independent confirmation. Accuracy at equal budgets, unusual failures and room transfer are secondary.

Only one recording per ESC-50 clip from `runs/expanded/esc50-once` enters the primary development pool. Blocks 1–3 contain 400 recordings each. Original upload IDs stay within one block. Test blocks 4 and 5 have no role in training, stopping, hyperparameter choice or budget selection.

## Nested design and label accounting

The proposed seeds are 331, 733, 1123, 1877 and 2659. They exclude pilot seed 32029 and diagnostic seeds 2653 and 8128. For each seed, order uploads within each block and shuffle clips within uploads. Ensure one representative per acoustic room condition, then favor distinct uploads before additional excerpts. Keep the first N/3 recordings in each block. Hold out one block in turn. The union across folds is N. A different seed can select a different subset. The [allocation audit](../runs/stage3/planned_labels.csv) evaluates the proposed IDs without fitting a network.

| Budget per draw | Share | Fit per fold | Validate per fold | Distinct rows across five draws | With pilot tuning |
|---:|---:|---:|---:|---:|---:|
| 60 | 5% | 40 | 20 | 268 | 1,200 |
| 120 | 10% | 80 | 40 | 480 | 1,200 |
| 240 | 20% | 160 | 80 | 771 | 1,200 |
| 480 | 40% | 320 | 160 | 1,021 | 1,200 |
| 720 | 60% | 480 | 240 | 1,118 | 1,200 |
| 960 | 80% | 640 | 320 | 1,169 | 1,200 |
| 1,200 | 100% | 800 | 400 | 1,200 | 1,200 |

Each physical recording counts once in a union. Multiple channels, windows, pairs, rotations or reuse across groups do not increase that count. Every distinct source placement counts separately. The 150 extra placements assessed for memorization are a separate diagnostic cost, excluded from fitting and selection. Together with the 1,200 development placements they account for 1,350 unique development-side labeled positions examined in Stage 3. Count test labels separately as evaluation resources.

The complete search uses all 1,200 development labels. Even when the selected N is smaller, choosing settings on that pool consumes more labels than N. If the aim is to reduce total collection costs, predefine all settings outside a fresh comparison pool or nest any tuning strictly inside the N labels, including all internal validation. Budget search itself must also be accounted for, for example by evaluating a locked budget chosen from independent prior work. A change of random seed cannot make old recordings independent.

## Matched training

The main matrix contains 5 groups × 7 budgets × 3 folds × 5 seeds = **525 fits**. The optional five-seed A supplement adds 105. Pilot fits contribute no trained weights, optimizer state or observations to the formal results.

- Use the same eight-channel front end and measured GCC-PHAT delays, 8,675 trainable parameters, order of sensors, signed lag convention, architecture and loss scaling in every main arm. Every input transformation operates per recording with fixed constants. If any population estimate is added later, fit it solely on that fold's fitting subset.
- Initialize a fresh model using the seed, budget and fold. Match that untrained state, training and validation IDs, sampler sequence and stopping policy across arms. Give each run its own optimizer, scheduler, gradients, random generators, logs and checkpoint. Match batch order over all shared epochs. Early stopping may yield unequal lengths.
- Optimize radial smooth L1 with transition 0.08 m using AdamW, batch size 32, weight decay 0.001, global gradient norm clipping at 3 and cosine decay from 0.003 to 0.00024 over 240 epochs. Check validation mean every epoch. Update the saved best when it improves by more than 0.0005 m. Permit stopping after at least 120 epochs and 60 epochs without a qualifying improvement. The selected checkpoint may be earlier than epoch 120.
- C uses only position loss. E1 adds the robust energy loss with weight 0.20 m. E2 adds the robust DRR loss with weight 0.05 m. Both use pair contrasts standardized by 3 dB. E3 adds yaw disagreement in metres with dimensionless weight 0.03. E4 adds all three unchanged. A averages original and yaw-rotated supervised losses. Sampling one nonidentity yaw per batch gives A and E3 the same number of forward passes.
- Settings are based on development gradient scale, physics diagnostics and observed sensitivity to the original schedule. Retain the exact [initial configuration](../configs/stage3.toml) as historical evidence. Report the direction and size of changes for each arm, including increases in error. Compare E4 against individual arms and E3 against A. Avoid inferring all pairwise interactions from this design.

## Select budgets once

1. Require a complete matched matrix with hashes, selected IDs, batch orders and predictions verified. Inspect failures and recover only identical interrupted trials. Do not omit inconvenient seeds or replace a failed run with a different draw.
2. For each group, seed and budget, pool out-of-fold distances so every selected recording is counted once. Average the resulting five seed means equally. Report all seven observed means, their spread across seeds, and per-seed crossings. Record per-recording median, RMSE, sample standard deviation, 90th, 95th and 99th percentiles, counts above 1 m, train–validation gap, time and memory. Compare arms on matched observations. Folds share training observations, so avoid treating the fold scores as independent replicates. See [Bengio and Grandvalet on cross-validation variance](https://jmlr.org/papers/v5/grandvalet04a.html).
3. Pick the **smallest tested budget** with five-seed mean at or below 0.20 m. No interpolation, smoothing or rounding before selection. Record any later reversals. If there is no crossing, record “not reached”. If C fails, no reduction is estimable. A lower error at the same N does not suffice.
4. Freeze the decisions, IDs, epochs and hashes before independent testing. For each eligible group and seed, start over using its full selected N, including former validation rows. Use the median selected epoch of its three folds for that seed, group and budget. Keep the original cosine horizon. Use a fresh refit seed derived from fold 0. No test-based early stopping. Independently refit every group at 1,200 labels for the secondary equal-budget comparison, reusing only the identical 1,200-label refit if already selected. This yields 25–50 refits.

## Independent confirmation

**Prior exposure matters.** Blocks 4 and 5 are disjoint from development by upload. The Stage 2 pilot nevertheless used 50 identical examples and touched uploads covering 93 of the 400 rows in each block. Both room families have been studied. Reserve the 307 rows per block from uploads outside that pilot for a separately labeled sensitivity analysis, with the previously exposed rows reported separately if used. Even the filtered sets should be described with their room and inspection history.

**Preferred design.** Before examining new errors, register fresh source identities, check uploads and waveform overlap against all earlier data, and seal manifests and labels. Use familiar geometries with fresh source placements and simulation draws for the primary endpoint. Use multiple genuinely new geometries for transfer. Match source and condition distributions across evaluation banks while keeping upload identities separate. Verify that every selected arm and seed scores the entire same bank. Document exclusions before prediction. Use pilot error variability to assess power for the planned thresholds, upload clustering and rare large errors before committing to a bank size. If fresh data are unavailable, limit claims to the exploratory design.

Use paired familiar-room errors from independent refits. Draw 10,000 bootstrap replicates by resampling seeds and source uploads independently, carrying all recordings from a sampled upload and preserving arm pairing. Calculate means per recording and equal seed weight. This targets the specified room mix conditional on the development pool. Five seeds give limited information about training variation. Quantile bounds are approximations. Validate coverage and power under plausible simulated effects before confirmation. If inference over a population of rooms is required, sample enough rooms and include room clustering in the predeclared analysis.

Propose a conservative family allocation of 0.05/9 per claim for five target checks and four equivalence comparisons. Use the two one-sided tests principle for equivalence as explained by [Lakens](https://journals.sagepub.com/doi/full/10.1177/1948550617697177).

- Both models' one-sided upper error bounds, at quantile 1 − 0.05/9, must be at most 0.20 m.
- For the paired difference in mean error, physics minus C, both ends of the interval from quantile 0.05/9 to 1 − 0.05/9 must lie strictly inside ±0.02 m. This is an approximately 98.89% two-sided interval. A nonsignificant difference alone cannot establish equivalence.
- Only after both conditions pass report **100 × (N_control − N_physics) / N_control** for the fixed procedure. A confirmed tie is zero. A negative value means more labels. Missing crossings, failure of either accuracy bound and inconclusive equivalence remain explicit with no percentage. Do not try a second budget on the same test data.
- Evaluate familiar and unfamiliar rooms separately at the shared 1,200-label budget. Report paired comparisons within each bank, per-room results and uncertainty. Keep these secondary results separate from the primary decision.

The prospective functions in [confirmation.py](../src/ssl_research/stage3/confirmation.py) lock a complete validation selection, save per-seed means and crossings, require a selection digest for refits and score a supplied table of paired errors. Before testing, independently preserve digests for the selection and the sealed mapping of recording IDs to upload IDs. The export checks both digests, requires exact coverage of that mapping, and generates JSON, CSV and a reduction figure in PDF and PNG. The researcher must still verify the bank's eligibility and independent custody. Only synthetic data have exercised the confirmation statistics. No final bank has been imported or scored.

## Reproduce the development work

Run from the project root with the existing Intel Mac environment. Local recordings and run artifacts are excluded from Git. Preserve both `runs/pilot/esc50-v1` and `runs/expanded/esc50-once`. On this computer the pilot outputs already exist.

**Safe checks and reports.** These commands do not fit models. The last two rebuild summaries and figures from the saved development runs.

```sh
.venv/bin/python -m pytest -q -W error
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/python -m ssl_research.pilot verify --output runs/expanded/esc50-once
.venv/bin/python -m ssl_research.stage3.audit
.venv/bin/python -m ssl_research.stage3.overlap
.venv/bin/python -m ssl_research.stage3.accounting
.venv/bin/python -m ssl_research.stage3.runner formal --dry-run --config configs/stage3-extended.toml
.venv/bin/python -m ssl_research.stage3.report
.venv/bin/python -m ssl_research.stage3.report --root runs/stage3/patience --output runs/stage3/extended-report
```

**Reconstruction on a fresh project copy.** After the dataset verification, audit and overlap checks, create the development cache and physics diagnostics once. The first two commands reject occupied destinations. The third creates or verifies the two 90-epoch-cap preliminary controls. Run the label audit after preparing the cache.

```sh
.venv/bin/python -m ssl_research.stage3.prepare
.venv/bin/python -m ssl_research.stage3.physics_check
.venv/bin/python -m ssl_research.stage3.checks --benchmark
.venv/bin/python -m ssl_research.stage3.accounting
```

**Pilot fitting only.** Inspect the conventional curve after each control phase. The first duration probe changes the epoch cap alone. The second evaluates the longer stopping rule at the maximum budget. Its matching endpoint trials are verified and counted once when the complete longer pilot is assembled.

```sh
.venv/bin/python -m ssl_research.stage3.runner diagnostic
.venv/bin/python -m ssl_research.stage3.runner control --workers 3
.venv/bin/python -m ssl_research.stage3.runner comparison --workers 3
.venv/bin/python -m ssl_research.stage3.runner augmentation --workers 3
.venv/bin/python -m ssl_research.stage3.runner shuffled --workers 3
.venv/bin/python -m ssl_research.stage3.probes
.venv/bin/python -m ssl_research.stage3.transfer
.venv/bin/python -m ssl_research.stage3.report
.venv/bin/python -m ssl_research.stage3.sensitivity
.venv/bin/python -m ssl_research.stage3.sensitivity --longer-patience
for phase in control comparison augmentation shuffled
do
  .venv/bin/python -m ssl_research.stage3.runner "$phase" --config configs/stage3-extended.toml --output runs/stage3/patience --workers 3 || break
done
.venv/bin/python -m ssl_research.stage3.probes --output runs/stage3/patience
.venv/bin/python -m ssl_research.stage3.report --root runs/stage3/patience --output runs/stage3/extended-report
```

For sequential execution use `--workers 1`. To resume, rerun the identical phase with its original configuration and directory. The manager checks completed files, restores the last saved epoch of an interrupted run and refuses changed identities. A worker may finish its current job when interrupted. Progress, elapsed time and estimated time remaining appear in phase JSON. The CSV lists completed runs. Trial folders contain `spec.json`, `epoch.pt`, `history.csv`, `predictions.csv` and `result.json`, with error logs if needed. Use a new output directory for a changed training study. The formal command defaults to checking the design. Execution requires separate explicit authorization after review.
