# Development training with two positions per sound

## Scope agreed on 29 December 2026

The researcher authorized the 525 fits and explicitly chose two placements of **each of the 1,200 development clips** per seed at the largest budget. Each placement is a separate label. This amendment doubles the seven pilot budgets. It leaves the [historical pilot](stage3_report.md) and its [protocol](stage3_protocol.md) intact. The authorization covers development fitting and its internal validation. It excludes final refits and testing. Neither of the 400-recording test blocks enters this workflow.

## Design fixed before training

| Labels in each draw | Distinct clips | Fitting rows per fold | Validation rows per fold |
|---:|---:|---:|---:|
| 120 | 60 | 80 | 40 |
| 240 | 120 | 160 | 80 |
| 480 | 240 | 320 | 160 |
| 960 | 480 | 640 | 320 |
| 1,440 | 720 | 960 | 480 |
| 1,920 | 960 | 1,280 | 640 |
| 2,400 | 1,200 | 1,600 | 800 |

Each budget has 15 matched comparisons from five seeds and three folds. Each comparison has five fresh models, giving 525 fits altogether and 105 per group. C uses supervised position loss alone. E1 adds inverse-square energy with a fitted diffuse component, E2 adds estimated DRR differences, E3 adds yaw consistency, E4 uses all three. The supplementary supervised augmentation arm from the pilot is outside this request.

### Source preservation and placement

1. Use only the verified development manifest in `runs/expanded/esc50-once` and its individual development bundles. Keep the original 1,200 multichannel recordings unchanged. Use their measured delays and cached recording-local features. Require a matching original recording ID, upload ID, file checksum, room, block, coordinate and measured delay.
2. Use the same original five-second ESC-50 WAV as the excitation at a fresh XYZ point. Derive reproducible position and noise streams from 20261229, the original recording ID and distinct stream names. Draw uniformly by volume in the original cylindrical shell with horizontal radius 0.8–2.1 m and height 0.7–2.1 m. Require all 2,400 positions to be distinct. Preserve the original room dimensions, absorption, reflection order, target decay time, SNR and array. Use an independent noise realization for noisy clips.
3. Recompute the eight impulse responses in Pyroomacoustics and convolve the recording, then save 24-bit FLAC with a shared gain. Read the actual encoded audio to extract the 28 GCC-PHAT delays at fourfold interpolation. Use the same RMS frames, energy and recording-only DRR procedure as before. Never use reference delays, room parameters, impulse responses or source identity as predictors. See [the model and loss definitions](stage3_methods.md).
4. Make one fixed bank of pairs and reuse it across models and seeds. Every group sees identical examples in a matched comparison. Redrawing positions for different models would confound acoustic changes with loss changes. The second placement is a new room simulation, separate from the yaw transformation inside E3 and E4.

### Isolation and fairness

All clips and derivatives of an original upload share one development block. For each seed (331, 733, 1123, 1877, 2659), sample the same nested prefixes of original clips as in the planned single-position comparison. Expand each selected clip into both placements. Each of the three blocks serves as validation once. An upload can appear in a different role in another fold because that fold trains a new network from scratch. Validation examples never supply optimizer gradients. They do influence stopping and checkpoint selection and count toward the label budget.

Each seed, budget and fold gets a distinct initial state. Within that comparison all five groups recreate the identical untrained weights. Every trial owns its parameters, gradients, optimizer, scheduler, sampling streams, training history and checkpoint. Match the batch sequence for every common epoch. Only a checkpoint identifying the exact interrupted job can be resumed. The [preflight](../src/ssl_research/stage3/paired_checks.py) freezes initial weight and recording list hashes before fitting.

The [settings](../configs/stage3-paired.toml) retain the longer pilot schedule. Use the shared 8,675-parameter CNN, 32 recordings per batch, AdamW with weight decay 0.001, gradient norm limit 3 and cosine learning rate from 0.003 to 0.00024 over 240 epochs. Permit early stopping after at least 120 epochs and 60 epochs without an improvement exceeding 0.0005 m. Select by validation mean 3D distance. Use weights of 0.20 m for energy, 0.05 m for DRR and 0.03 for yaw consistency. The same schedule in epochs gives more optimizer steps at higher budgets. All groups at a given budget have equal opportunities.

### Development analysis

Calculate mean per-recording Euclidean error in metres. For each seed, aggregate out-of-fold predictions at a budget, then give the five seed means equal weight. Report the first tested budget with a mean no greater than 0.20 m and all non-crossings. Report the variation across seeds descriptively. Overlapping folds, repeated clips and shared uploads do not provide independent replications. Compare the two predictions for each sound with its actual displacement as a check on whether predictions follow position changes. Use only the saved validation predictions. Record extreme misses as well as typical errors.

A lower mean or earlier validation crossing cannot establish a confirmed label saving. The proposed ±0.02 m equivalence margin applies to a future independent confirmation only. No percentage reduction is estimated here. Counts per draw include fitting and validation. Also track distinct labels across the five draws, the 1,200 original labels used during pilot development, and the full 2,400-label search. The older 150 alternate pilot placements remain outside the training pool. The single- and two-position curves have different numbers of unique sounds for a given label count. Comparing the curves cannot isolate the causal effect of repeating a sound.

## Files and recovery

From the project root, the first two commands below create the paired recordings and learning cache. Only use them for reconstruction. The second refuses to overwrite an existing cache. The next two verify the allocations and enumerate the matrix.

```sh
.venv/bin/python -m ssl_research.stage3.second_position --workers 7
.venv/bin/python -m ssl_research.stage3.paired_cache --workers 6
.venv/bin/python -m ssl_research.stage3.paired_checks
.venv/bin/python -m ssl_research.stage3.runner formal --dry-run --config configs/stage3-paired.toml
```

The exact training command for this study follows. A rerun verifies completed trials and restores any identical interrupted trial. Check `formal/formal.json` for progress. It covers the current invocation, including already cached jobs.

```sh
.venv/bin/python -m ssl_research.stage3.runner formal --execute-reviewed --workers 8 --config configs/stage3-paired.toml
```

All new local artifacts are under `runs/stage3/two-positions/`. The [ground truth table](../runs/stage3/two-positions/development/ground_truth.csv) links both positions to their actual recordings. The [label accounting](../runs/stage3/two-positions/planned_labels.csv) records overlap across draws. The [allocation file](../runs/stage3/two-positions/allocation.json) stores the pre-training checks. The model files and histories are under `formal/`. These local files are excluded from Git. Preserve the run directory and original development recordings together.
