# Four-position development study

## Finer label schedule between 480 and 960

The [schedule](../runs/four-positions-v1/grid-96-v1/schedule.csv) divides the interval into five equal steps of 96 positions. Each step adds 24 clips, eight in each development block, with four positions per clip. In each fold this adds two batches of 32 fitting examples and 32 validation examples. The existing 480 and 960 results anchor the comparison. The intermediate rows are planned allocations and have no measured errors yet.

| Labeled positions | Clips | Fit per fold | Validate per fold | New fits |
|---:|---:|---:|---:|---:|
| 480 | 120 | 320 | 160 | 0 |
| 576 | 144 | 384 | 192 | 24 |
| 672 | 168 | 448 | 224 | 24 |
| 768 | 192 | 512 | 256 | 24 |
| 864 | 216 | 576 | 288 | 24 |
| 960 | 240 | 640 | 320 | 0 |

Run `.venv/bin/python -m ssl_research.four_grid` to check the allocations without training. The [allocation audit](../runs/four-positions-v1/grid-96-v1/allocation.json) records a checksum of the ordered fitting, validation and auxiliary IDs for each seed, budget and fold. Each draw uses a subset of its 960-label selection. All groups have the same 5,000 eligible unlabeled recordings per fold. No new simulations are needed.

Any additional results would be exploratory because the pilot informed the interval choice. Compare the first measured budget reaching 20 cm using unrounded mean validation errors. Retain the instability checks and report every group, including missed crossings. Do not estimate a crossing by interpolating between measurements.

## Results from 31 December 2026

**All 72 CPU fits completed.** Each group first met the 20 cm criterion at 960 labels in both seeds. At that budget, each fit used 640 labeled positions for learning and 320 for validation. At 480 labels every group missed the target. These three budgets show no earlier crossing for a physics-informed group. No intermediate values were measured. No final refit or independent testing took place.

Mean 3D validation error in centimetres at the selected checkpoints, averaged over two seeds. Lower is better.

| Group | 480 labels | 960 labels | 1,440 labels | Fits ending above 10 m |
|---|---:|---:|---:|---:|
| C · Conventional semi-supervised control | 23.53 | 16.77 | 16.97 | 15 / 18 |
| E1 · Temporal consistency | 23.26 | 15.72 | 16.41 | 13 / 18 |
| E2 · Seven-microphone consistency | 23.53 | 17.47 | 14.64 | 0 / 18 |
| E3 · Both constraints | 23.35 | 17.23 | 14.43 | 0 / 18 |

[Validation curves](../runs/four-positions-v1/pilot-v1/validation/curves.png) · [Means](../runs/four-positions-v1/pilot-v1/validation/summary.csv) · [Seed results](../runs/four-positions-v1/pilot-v1/validation/seeds.csv) · [Checkpoint and stability audit](../runs/four-positions-v1/pilot-v1/validation/stability.csv) · [Completion record](../runs/four-positions-v1/pilot-v1/validation/verified.json)

**Training instability limits interpretation.** The table uses the predeclared validation selection rule. In 28 fits, predictions deteriorated severely after the chosen checkpoint. The last column flags final-epoch mean error above 10 m as a retrospective diagnostic. It did not change selection and no fits were excluded. Both groups with seven-microphone consistency avoided these extreme failures. Their advantage at 1,440 labels could reflect greater stability. The pilot cannot isolate the reason. Before a larger comparison, investigate stability of the common perturbation loss and verify a stable control under matched conditions. Keep the test sets closed.

The report checked all 18 matched sets and replayed all 72 selected checkpoints exactly against the saved development predictions. It verified 23,040 distances including repeated evaluations across groups, draws and budgets. Across both draws, the union covered 876, 1,692 and 2,420 distinct labels respectively. The smaller selections are nested, so the pilot used 2,420 distinct labeled positions overall.

### Numerical recovery

At 1,440 labels, seed 32031, fold 3, the norm calculation overflowed in C at epoch 135 and E1 at 138. The gradients themselves were finite. [Recovery code](../src/ssl_research/four_recovery.py) continued those two fits from their own epoch 130 checkpoints under `pilot-v1-norm-recovery/`. When the ordinary gradient norm overflowed, it computed the norm in double precision, checked finiteness and used the same clipping limit of 3. The other 70 fits stayed in `pilot-v1/`. C and E1 retained identical selected weights from epochs 39 and 44 respectively, before the overflow. This calculation let training finish but did not correct the instability.

**Question.** Can a physical constraint reduce the number of labeled positions needed to reach 20 cm mean 3D localization error? All four groups receive the same extra recordings with coordinates withheld. The comparison isolates the added consistency terms. A pilot can show whether the methods behave as intended. Independent confirmation is still required to establish label savings.

## Data

The [generator](../src/ssl_research/four/render.py) starts with 1,200 ESC-50 development clips from 919 original uploads. The 800 reserved test clips are outside this workflow. Each clip keeps its two earlier XYZ positions and gains two distinct positions. We simulate **all four** again from the original mono audio in one of the [five new layouts](room_layouts.md). Each clip keeps its layout, target reverberation and noise level across those four positions. The eight microphones stay fixed on the 0.8 m cube. Noise seeds vary. The four recordings are separate labels but correlated observations.

| Inventory | Per layout | Per original block | Total |
|---|---:|---:|---:|
| Labeled positions | 960 | 1,600 | 4,800 |
| Additional positions without training labels | 1,500 | 2,500 | 7,500 |

The additional pool has six or seven new positions per clip, including changes in layout. These are extra acoustic observations of the same source library. There are 12,300 distinct XYZ positions. Simulation coordinates for the auxiliary examples remain in the regeneration audit only. The [development reader](../src/ssl_research/four/data.py) never reads that audit. No source name, upload, room, simulator delay, true coordinate or impulse response is a predictor input.

In each of three folds, one entire block is held out. All excerpts of an upload stay together. Neither labeled fitting nor unlabeled fitting sees the held block. At maximum capacity the two fitting blocks supply 3,200 labeled and 5,000 unlabeled positions. The third block supplies 1,600 validation labels. Its 2,500 auxiliary recordings are excluded. Each auxiliary position is eligible in two folds, which explains why three folds of 5,000 need 7,500 unique auxiliary recordings. These counts measure exposure, not independent sample sizes.

The five rooms occur throughout development. Validation measures transfer to different sounds in development rooms. It cannot establish transfer to unseen room designs. The original testing partitions remain closed. Preserve the historical Stage 2 exposure caveat in [the paired study](paired_training.md).

## Files on the research computer

All generated files are local under [runs/four-positions-v1](../runs/four-positions-v1/). They are excluded from Git.

- [Labeled ground truth](../runs/four-positions-v1/catalog/labeled/ground_truth.csv) has coordinates in metres, block, clip, upload, placement, acoustic conditions and audio path. A blank SNR means no added noise.
- [Unlabeled index](../runs/four-positions-v1/catalog/unlabeled/index.csv) has identifiers, audio paths and checksums. There are no XYZ columns or label tensors in this pool.
- Each recording under `recordings/<pool>/<prefix>/<id>/` has 24-bit eight-channel FLAC at 16 kHz, 91,199 samples per channel including the tail, a feature archive, a measurement record and checksums. Impulse responses are regenerated when needed. The simulator uses the frozen inputs and generator identity in `audit/simulation.json`.
- [Verification](../runs/four-positions-v1/catalog/verified.json) covers both catalogs and fold maps. The index order matches the memory-mapped feature arrays. Each example contains an 8 × 160 envelope, 28 measured delays and five one-second views with 8 × 28 envelope bins, 28 delays and a quality flag per view. Delay sign is arrival at j minus arrival at i for i < j. All groups use the same microphone-distance bounds and fourfold GCC-PHAT interpolation.

## Matched pilot

[Configuration](../configs/four-pilot.toml) and [CPU trainer](../src/ssl_research/four/pilot.py). The pilot has four groups, three budgets, two seeds (32029 and 32031) and three folds, totalling 72 independent fits. A label budget counts every selected XYZ, including validation. Smaller selections are nested within larger selections for a given seed. The order favors distinct uploads before additional clips. Additional unlabeled draws come from a fixed pool independent of the budget.

| Labels per draw | Selected clips | Fitting labels per fold | Validation labels per fold | Auxiliary pool per fold |
|---:|---:|---:|---:|---:|
| 480 | 120 | 320 | 160 | 5,000 |
| 960 | 240 | 640 | 320 | 5,000 |
| 1,440 | 360 | 960 | 480 | 5,000 |

These [group names](../src/ssl_research/four/groups.py) apply only here. The historical C and E groups had different objectives. Every new model uses the same full-recording supervised radial smooth L1 loss (8 cm transition), plus agreement between clean and perturbed versions of the same unlabeled view. The perturbation masks 10% of envelope time bins in expectation and adds Gaussian delay jitter with standard deviation half a sample. The clean reference is detached for this common term. The shared CNN includes an explicit microphone presence mask.

| Group | Additional requirement on the clean unlabeled recording |
|---|---|
| C | None. Conventional semi-supervised control |
| E1 | A stationary source should localize to the same position in different reliable one-second windows |
| E2 | Dropping one microphone and its seven delay pairs should leave the estimated position stable |
| E3 | Both requirements |

E1 uses the mean squared 3D spread around the within-recording mean. Require two or more [reliable windows](constraint_checks.md). Each must have at least 1% of peak window power and at least 24 of 28 measured pair delays consistent to within 2 cm of travel. Ineligible examples still contribute to the common loss. E2 averages squared distances from the full prediction across eight seven-channel views. Each subset rescales using its retained channels. All groups see these same views. Consistency by itself permits a constant prediction, so every group retains the supervised anchor. Neither SRP-PHAT nor multilateration enters training.

The pilot uses fixed coefficients of 0.5 per metre for each active squared-distance penalty, chosen before examining outcomes. The combined group sums both with unchanged coefficients, so it may have more total regularization. Training uses the previous AdamW and cosine schedule, minibatches of 32, initial learning rate 0.003, weight decay 0.001 and gradient norm limit 3. Each labeled sample is paired with one unlabeled draw from successive random permutations of the 5,000. Every arm runs the full 240 epochs to match update counts. We retain a checkpoint when mean validation error improves by more than 0.5 mm. This replaces the older early stop. Models, optimizers, schedulers and random streams are fresh for every fit. Matched fits start identically and use identical data and perturbation sequences. No prior CNN weights are imported.

Average all held-out 3D distances per group, seed and budget. Each selected recording contributes once across folds. Average the two seed means equally. Use unrounded means for the 20 cm criterion. Look at both seeds. Folds and seeds overlap, and model selection uses validation, so these are exploratory results only. Keep label costs across seeds and budgets separate from a single draw. Do not tune the threshold to favor a result.

## Verification

Run from the project root. The following checks do not launch a study.

```sh
.venv/bin/python -m ssl_research.four.render
.venv/bin/python scripts/check_four.py --plan-only
.venv/bin/python -m ssl_research.four.pilot
.venv/bin/python -m pytest -q -W error tests/test_four.py tests/test_four_pilot.py
```

After generation, use `.venv/bin/python scripts/check_four.py` for file hashes, feature replay and label isolation. After the pilot, use `.venv/bin/python scripts/report_four.py` to audit all matched histories, recompute validation distances and regenerate [the curves](../runs/four-positions-v1/pilot-v1/validation/curves.png) and [table](../runs/four-positions-v1/pilot-v1/validation/summary.csv).

**Do not restart the completed pilot.** The original `pilot-v1/progress.json` stopped counting at 64 when the worker pool reported an exception. Use `pilot-v1/validation/verified.json` for the combined completion count. The following commands are the historical execution record. The recovery commands refer to the original interrupted state.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m ssl_research.four.render --execute --workers 12
.venv/bin/python -m ssl_research.four.catalog
.venv/bin/python scripts/check_four.py
.venv/bin/python -m ssl_research.four.pilot --execute --workers 8
.venv/bin/python -m ssl_research.four_recovery --resume C
.venv/bin/python -m ssl_research.four_recovery --resume E1
.venv/bin/python scripts/report_four.py
```
