# Development log

Add new dated entries above the existing history. Include the objective, changes, evidence, unresolved decisions and the next step.

## 2026-12-31 · Finer development allocations

Prepared the [96-label schedule](docs/four_positions.md) between 480 and 960. Four new budgets of 576, 672, 768 and 864 each add 24 matched fits. The [planned fits](runs/four-positions-v1/grid-96-v1/planned_fits.csv) exclude previously measured budgets. The existing pilot code and original recordings are unchanged. Ran `.venv/bin/python -m ssl_research.four_grid`, checked all 36 combinations of budget, seed and fold against the development reader, and verified that the original endpoint IDs and artifacts match. All ten focused tests in `tests/test_four_grid.py` and `tests/test_four.py` passed. Ruff checks passed.

This is a schedule only. No new fits, refits or testing. The estimated 55–75 minutes of CPU work for 96 new fits needs researcher confirmation. Retain the pilot instability warning and use a separate run folder for follow-up work.

## 2026-12-31 · Four-position CNN pilot complete

Resumed after 62 completed fits using the original 8-worker CPU command. The original pool produced 70 completed fits. Reproduced FP32 gradient norm overflow on finite gradients in the 1,440-label, seed 32031, fold 3 C and E1 fits. Preserved both source checkpoints. Ran `.venv/bin/python -m ssl_research.four_recovery --resume C` and the same command for E1 under a separate run identity. The fallback used FP64 for overflowing norm calculations only, with the same clipping limit and finite-value checks. All 72 reached epoch 240. Both recovered selections are identical to the weights already saved before overflow. The original progress counter stalled at 64 and must not trigger another run.

Ran `.venv/bin/python scripts/report_four.py`. [Combined verification](runs/four-positions-v1/pilot-v1/validation/verified.json) confirmed 18 matched sets, 72 exact validation replays and 23,040 distances. [Results](docs/four_positions.md) show the same first qualifying budget of 960 for all four groups. Late instability affected 15 C and 13 E1 fits, using final mean error above 10 m as a descriptive flag. No fits excluded. All 12 focused software tests passed with warnings as errors. Ruff checks passed. Investigate stability before requesting any further training. No final refit or independent testing.

## 2026-12-31 · Four-position render verified

Resumed the frozen plan after interruptions, first from 2,774 and then from 4,084 saved recordings. The 12-worker render finished at 12:16 Shanghai time. The [catalog](runs/four-positions-v1/catalog/verified.json) and `.venv/bin/python scripts/check_four.py` passed. All 12,300 recordings are saved locally (about 20 GiB including features and audits). The 4,800 labels cover 1,200 clips at four unique coordinates each. The additional 7,500 recordings have no coordinates in the learning catalog. The labeled and auxiliary pools contain 960 and 1,500 examples respectively per layout. The temporal filter accepts 3,706 labeled and 5,833 auxiliary recordings. Each fold has zero shared uploads between validation and either fitting pool. Replayed one FLAC from each pool and layout against its feature arrays. No test data used.

Started the previously authorized CPU development pilot after verification with `.venv/bin/python -m ssl_research.four.pilot --execute --workers 8` and one thread per worker. See [study protocol](docs/four_positions.md). Keep all results separate from earlier experiments.

## 2026-12-30 · Four-position development data and CNN pilot

The researcher requested four placements per development clip, all audio retained, a separate auxiliary pool, and the four groups. They then authorized starting the new CNNs without testing. See [data, protocol and recovery](docs/four_positions.md). The first render stopped after 633 saved examples. Resumed the same plan at 19:23 Shanghai time on 12 CPU workers and started the catalog verifier. Frozen plan SHA256 `a92c61b6814e7f287bd79054f2eaf10f6e6a737b1e0b2307ab7e64e3baabedc9`. Never edit generator code in place or restart a live job.

The generator, fold reader, objectives, 72-fit CPU pilot and validation audit are separate from earlier work. The plan audit confirmed 12,300 unique positions and both retained coordinates for all 1,200 clips. All 58 focused tests passed, including a synthetic interrupted training comparison. Check `runs/four-positions-v1/render.json`, then `catalog/verified.json` and `pilot-v1/progress.json` for status. No final refit or testing authorized.

## 2026-12-30 · Constraint feasibility checks

Ran `.venv/bin/python -m ssl_research.constraint_measure` on 2,400 development recordings and 30 earlier previews. Rendered 180 additional in-memory observations of two positions each from 18 distinct development uploads in all five rooms. Saved measurements in `runs/constraint-validation/20261230T053754Z-3622b9692f`. Ran the validation and plotting commands in [the diagnostic report](docs/constraint_checks.md). Verified 56,120 valid local perturbations across the three inventories. All 39 focused tests passed with warnings treated as errors. Ruff checks passed. No new training, test scoring, SRP-PHAT or multilateration.

Temporal filtering retained 1,761 of 2,400 recordings. Seven-microphone directions were more consistent than six-microphone directions. Standalone curvature was weaker than the existing robust TDOA score. These are signal diagnostics only. Keep the supervised XYZ anchor and compare filtered temporal consistency first if training is separately authorized.

## 2026-12-30 · Five fixed-array room layouts

Completed the existing draft in `room_layouts.py` and added the [development preview CLI and floor plans](docs/room_layouts.md). The eight original microphone coordinates and channel order are enforced at room construction. The frozen shoebox simulator, labels, recordings, studies and both reserved partitions were left intact. No CNN training or testing. All 2,400 placements passed the five geometry checks. Original ground-truth SHA256 remained `3e4e3b5d4c00b13f3656df90c7b4af58c7b517b8d7c024b7269d1fe73a591f7e`.

Ran `.venv/bin/python -m ssl_research.layout_preview --check-only` and `--all-decays`. The latter saved 30 previews of one development clip in `runs/layout-previews/20261230T053125Z-5ee7515658` (64 MiB). All 15 calibrations met the 5% reference tolerance. Verified every preview hash, coordinate and microphone match. Replayed five outputs in a fresh process with identical records. The 65 tests covering layouts, rooms, acoustics, audio, sources, spatial processing and the pilot passed with warnings treated as errors. These previews use synthetic material profiles and a hybrid reflection engine. Retain them separately from any future training manifest.

## 2026-12-30 · Evaluation report

Created [the five-page evaluation report](output/pdf/SSL-evaluation-report.pdf) from the saved development summaries and earlier pilot report. Checked 330 seed means against 990 fit records, all 66 group and budget summaries, seed variability and the first qualifying counts. Inspected all five rendered pages. The earlier classical pilot had its own test results. No CNN training, final refit or independent test scoring was performed for this report.

## 2026-12-30 · CPU training with TDOA and masked labels

The researcher authorized finer development increments, TDOA geometry and semi-supervision on CPU only. See [the follow-up methods](docs/semisupervised.md). Implemented the four-group matrix, masked observation streams, matched starting-state and sample checks, historical control reuse, restart guards and validation-only reporting. Verified all 255 allocations before launching at approximately 11:05 Shanghai time. The study includes 885 new fits plus 105 historical control scores. No test data, stopped trials or transferred weights are allowed.

Launch command used once from the project root

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m ssl_research.stage3.semi_run --execute --workers 8
```

Only an identical interrupted run can be resumed. Check the live process and progress before considering recovery. The first 36 audited fits passed data, order, hash and prediction checks. Synthetic trials reproduced identical fitted weights after hiding coordinates with NaNs and interrupting then resuming U and ST. The primary threshold remains 20 cm mean error. The common 480 positions check is descriptive only.

**Completed at 12:00 Shanghai time. Do not resume.** All 885 new fits finished in 3,343 seconds using eight CPU workers. The full software suite passed 150 checks with warnings treated as errors. Ruff lint and formatting passed. Ran `.venv/bin/python -m ssl_research.stage3.semi_report` and visually checked the plot. Verified 990 trial records and 226,800 validation distances. C, T and ST reached the target at 900 labels, U at 1,200. ST at 840 was 20.0067 cm before display rounding. ST improved mean error over C at 900 by 4.15 mm. The secondary common subset changes the C crossing, so avoid inferring label savings. All test sets remained closed and the original study is preserved.

## 2026-12-30 · GitHub export preparation

Prepared the project for a public code repository. The Git upload set contains 99 text files (622,545 bytes) including the previously untracked Stage 3 code, configurations, tests and written results. `git diff --check` and `git diff --cached --check` passed. A search of the upload set found no common credential patterns or personal email addresses. Added a README note that the ignored recordings, saved fits and generated charts remain local. No training or test scoring was run. Publishing to GitHub is pending repository access and a first commit.

## 2026-12-30 · Label learning curves

Ran `.venv/bin/python scripts/label_curves.py` using only the 525 completed development fits. Recomputed 3D distances from saved predictions and verified all 35 means against the formal validation grid. Added interactive HTML, PDF, CSV and PNG charts under `runs/stage3/two-positions/validation`. The percentage within 20 cm is descriptive. Mean error remains the primary criterion. No fitting, test data, stopped runs or extra budgets were used.

## 2026-12-29 · Additional groups and stopped exploratory run

The researcher requires explicit authorization before any new increment training. An eight-group run was started before the clarification arrived. The first interrupt left workers running. Terminated the manager and all eight workers and verified they exited. The excluded folder `runs/stage3/two-positions/exploratory-120-8` contains 28 completed fits and 16 partial fits. The manager's progress file is stale. Do not resume or analyze them. Removed execution from the refinement CLI. The original 525 fits remain separate and intact.

Added E12, E13 and E23 paired loss definitions alongside E4. The code hash changed. The original report can read the frozen selection without refitting. Generated `validation/combined_terms.pdf` and CSV with `scripts/combined_terms.py` from the original 105 E4 histories alone. Checked the four terms sum to the logged total. With CPU fallback disabled, `scripts/benchmark_stage3_device.py` verified actual AdamW updates on synthetic inputs on Metal. CPU versus MPS timings for batches of 32 averaged 3.2 versus 29.26 ms for C and 6.43 versus 66.03 ms for E4 over 20 measured steps after five warmup steps. The experiment runner remains CPU-only.

## 2026-12-29 · Completed all 525 paired development runs

See [validation results](docs/paired_results.md) and [the frozen design](docs/paired_training.md). Generated 1,200 second Pyroomacoustics placements using the original development WAVs, room parameters and noise levels with new position and noise seeds. Preserved the original recordings. Each of the 1,200 pairs remains in one block along with any other excerpts of the same upload. No test recording access, test scoring or final refitting. The old single-placement pilots are preserved. The updated split code has a new hash, so the original pilot training folders remain historical and cannot resume under the new code.

Ran the Stage 3 modules `second_position --workers 7`, `paired_cache --workers 6`, `paired_checks`, and `runner formal --execute-reviewed --workers 8 --config configs/stage3-paired.toml` with the project interpreter. The allocation digest is `36415b073dc1a6d28e04705ae1c6ff910f9e7cb781dcb04dfa9e1b595d6beff7`. The 525 fits took 3,014.78 seconds, with no cached training results. Checked 11 synthetic software cases including source isolation, matched starts and checkpoint recovery. Corrected a pandas column-name collision in the post-training movement report. Regenerated `paired_report` from the saved validation predictions. No training was repeated. All 105 comparisons matched the preflight, with no shared uploads, clips or positions across fitting and validation. Verified 525 unique fitted weight hashes and recomputed 189,000 validation distances.

All groups first met the 0.20 m target at 960 labels on average. E4 averaged 0.19406 m there versus 0.19689 m for C. At 2,400 labels E4 averaged 0.14143 m, with 0.14723 m error at the second position compared with 2.04620 m for replaying its first prediction. No reduced budget demonstrated. The selection digest is `46c3f8317cdc66906c2f703fccfbdb72090cd64603aa6afa9276554d2c76381f`. Preserve the results, configuration and input cache. No permission for testing or final refits.

## 2026-12-29 · Paired development training authorization

The researcher approved 525 development fits and explicitly chose 1,200 clips twice each, 2,400 labeled positions per seed at maximum and seven doubled budgets. No final refits or testing. See [the paired amendment](docs/paired_training.md) and `configs/stage3-paired.toml`. The design check enumerated 525 trials, digest prefix `6a96dbfb271d5b`. Work is in `runs/stage3/two-positions`. Check the render, cache, allocation and formal status there before resuming. The old pilot checkpoints retain their original training code hashes. Preserve them.

## 2026-12-29 · Stage 3 CNN pilots and protocol for review

The Stage 3 brief authorizes CNN development, diagnostics and pilot comparisons. The primary outcome is a reduction in the labeled budget for equivalent independently confirmed accuracy. See the [research report](docs/stage3_report.md), [implementation and references](docs/stage3_methods.md) and [proposed protocol with commands](docs/stage3_protocol.md). Preserved both original scientific specifications, all Stage 2 data, the historical comparison design, existing Git index and environment. No dependencies changed. No 525-run training, final model refits or CNN test-set scoring took place.

### Implementation and integrity

- Added `src/ssl_research/stage3/`, two TOML pilot configurations, independent training and recovery, checks, accounting, evaluation, report rendering and prospective selection and confirmation routines. Updated AGENTS, README and the data guide. Local outputs under `runs/stage3/` remain excluded from Git.
- Verified the expanded ESC-50 dataset. Audited 2,000 unique positions and recordings, cube order, 28 measured delays, labels, manifests and disjoint uploads. No duplicate across blocks in 83,005 active source windows. Each 400-row test block has 93 rows sharing uploads with the old pilot. All room families have prior exposure.
- Used a fixed recording-local front end with 8 × 160 RMS frames and the 28 measured TDOAs. Rechecked 27 development recordings across conditions against recomputed GCC-PHAT delays and the raw-input CNN. The 8,675-parameter model has a common architecture for C, E1 energy with fitted diffuse background, E2 blind DRR, E3 yaw consistency and E4 combined. A is supervised rotation augmentation. Simulator DRR was used for diagnostic comparisons only.
- Validated all 24 proper cube rotations and used the three nonidentity yaw rotations for training. Checked finite gradients, exact zero-weight equivalence, storage isolation, nested splits, matching IDs and batch order, recovery and refusal of changed checkpoints. DRR pair discrepancy was 1.22 dB against a peak-window reference, rising to 3.29 dB on the 124 least reliable recordings. The recording quality weight and free-field assumptions need review.

### Runs and results

The 90-epoch preliminary controls and five small diagnostics preceded the full pilot comparison. Used seed 32029 for the matched curves, 2653 for preliminary checks and 8128 for the development room swap. The initial cap of 120 epochs, minimum 24 and patience 18 left every main group above 0.20 m even at 1,200 labels. A 240-epoch cap alone left two controls stopping early. The subsequent exploratory schedule used a 240-epoch cap, minimum 120 and patience 60 with identical data, initial weights, optimizer and physics coefficients. Saved the two schedules separately as `pilot` and `patience`. Longer jobs resumed from saved progress. The completed endpoint checks are counted once.

Verified 304 distinct completed trial IDs and their recorded artifact hashes. These comprise 2 preliminary, 5 diagnostic, 3 cap-only, 30 room swap and twice 132 matched and negative-control runs. Each 132 includes 105 main, 21 supplementary augmentation and 6 shuffled. Verified 126 matched starting states and data allocations between schedules. Both `report` and `extended-report` contain 12 CSVs, 12 PNG/PDF pairs, a 12-page PDF and JSON costs. Recomputed errors from stored XYZ predictions and checked batch order, nested IDs and hashes.

In the longer curve, C and all four physics arms first reached the provisional 20 cm validation target at 960. E3 averaged 18.88 cm there, versus 19.31 cm for C. A crossed at 720. In C at 1,200, mean error fell from 21.11 to 16.63 cm but errors over one metre increased from 13 to 28. Shuffling labels raised the longer control's error to 1.53 m. An additional 150 alternate placements from the old development clips were used only for memorization checks. The transfer result changed direction across the two development shapes. No percentage reduction is established.

### Verification and next decision

Ran the project interpreter with `-m ssl_research.pilot verify --output runs/expanded/esc50-once` and Stage 3 modules `audit`, `overlap`, `prepare`, `physics_check`, `checks --benchmark`, `runner` pilot phases, `probes`, `transfer`, `sensitivity`, `accounting` and `report`. See the [command sequence](docs/stage3_protocol.md#reproduce-the-development-work) for both output roots. The Metal smoke check verified the historical diagnostic. Stage 3 used CPU workers with one thread each. `.venv/bin/python -m pytest -q -W error` passed 143 tests, including synthetic confirmation and incomplete-manifest cases. Ruff lint and format checks passed for 56 files. The formal dry run with `configs/stage3-extended.toml` enumerated 525 jobs only, design `c9ad0d1ab45b9a`.

Propose weights 0.20 m for energy, 0.05 m for DRR and 0.03 for yaw, the longer schedule, a 0.20 m target and ±0.02 m equivalence band. At 960 labels per draw the five proposed draws cover 1,169 distinct labels. Count all 1,200 used for development tuning. The formal matrix projects to about 60–90 minutes on three workers and 149 MiB of trial files before reports, controls and refits. Review the protocol, tuning cost, treatment of DRR and independent confirmation data with the researcher first. Preserve original and follow-up pilot evidence separately.

## 2026-12-28 · Full ESC-50 expansion

The researcher specified one placement per WAV, 1,200 training rows and 800 test rows. The original pilot remains unchanged. An initial two-placement run started before clarification and was moved to `.cache/esc50-two-placement-intermediate` (3.8 GiB). The final dataset at `runs/expanded/esc50-once` (3.8 GiB) reused 965 matching recordings including one per pilot clip and generated 1,035 more. It overlaps the inspected pilot and cannot serve as a fresh independent confirmation set. No CNN training or comparison schedule was run. Existing generation computes classical estimates internally.

Ran `.venv/bin/python -m ssl_research.esc50`, `.venv/bin/python scripts/expand_esc50.py runs/expanded/esc50-once configs/expanded.toml` and `.venv/bin/python scripts/export_truth.py runs/expanded/esc50-once`. Expansion verified all 2,000 recordings. Independent CSV checks matched every WAV once, 2,000 unique XYZ positions, exact manifest coordinates and 250 original pilot rows. Training and testing used 919 and 605 disjoint uploads. Test counts were 400 familiar and 400 unseen. Both scripts passed Ruff checks and formatting.

## 2026-12-28 · Stage 2 verified with 500 3D examples

The researcher extended the study to the full ESC-50 collection, eight microphones, XYZ labels and a source-disjoint 60:40 split. The primary comparison is the number of labeled positions required for equal accuracy. The two original specifications and the historical planar diagnostic are preserved. No CNN training, selection of final physics constraints, large audio campaign, staging or commit occurred.

### Completion checklist

- [x] Integrated real ESC-50 audio and checked metadata, quality, licensing and provenance.
- [x] Defined an eight-microphone cube with two coordinates per axis.
- [x] Generated seeded room geometries with independent unseen rooms.
- [x] Sampled distinct 3D positions, two per selected sound.
- [x] Varied reverberation and measured achieved decay.
- [x] Varied background noise and verified added SNR.
- [x] Split by upload before simulation, with grouped validation inside development.
- [x] Generated and verified 500 eight-channel pilot recordings.
- [x] Evaluated all 14,000 pairwise GCC-PHAT delay estimates.
- [x] Scored 3D multilateration and near-field SRP-PHAT against simulator coordinates.
- [x] Verified parallel generation, checkpoint recovery, manifests, integrity checks and nested subsets.
- [x] Benchmarked time, memory and storage. Projected costs through 50,000 examples.
- [x] Reviewed eight figures and documented protocols, matched comparisons, related research and results.

### Execution and evidence

The GitHub archive transfer was interrupted. The unused partial transfer is in `.cache/ESC-50-interrupted.zip.partial`. Resumed via individual GitHub files at commit `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`. Verified 2,000 WAV files and four supporting files. The pilot deliberately paused at eight examples before resuming.

```sh
.venv/bin/python -m ssl_research.esc50 --files
.venv/bin/python -m ssl_research.esc50
.venv/bin/python -m ssl_research.pilot generate --workers 4 --limit 8
.venv/bin/python -m ssl_research.pilot generate --workers 4 --resume
.venv/bin/python -m ssl_research.pilot verify
.venv/bin/python -m ssl_research.pilot report
.venv/bin/python -m pytest -q -W error
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```

All 130 tests passed with warnings treated as errors. Ruff passed both checks across 34 files. Independent checks confirmed disjoint upload IDs and source hashes, unique position vectors, two placements per clip, feature separation and matched development schedules. The original inventory has 1,200 development and 800 test clips. The pilot used 250 different uploads, yielding 300 development, 100 familiar-room test and 100 unseen-room test examples. Both estimators returned all 500 predictions. Mean 3D test errors were 7.09 cm for multilateration and 1.72 cm for SRP-PHAT. Of 4,000 channel decay estimates, 42 had inadequate fits and remain missing.

See the [report](docs/stage2_report.md), [reproduction instructions](docs/pilot.md), [parallel comparison](docs/comparison.md) and [literature counts](docs/related_work.md). Four CPU workers needed about 4.6 minutes including planning, and the recordings and initial metadata used 0.95 GiB. The pilot assumes ideal synchronization, stationary emitters and a known search region. Its test results have been viewed. Reserve independent confirmation data. Before training, agree on the target error and acceptable difference, check candidate penalties for bias and confirm label accounting. No reduction in required labels has yet been demonstrated.

## 2026-12-28 · Development foundation verified

**Scope.** Read both scientific specifications before inspecting the workspace. The initial directory contained the two specifications, a working `.venv` and a project-local uv cache. No prior implementation, dataset or Git repository was present. Both specifications were preserved. SHA-256 checks before and after development matched.

| File | SHA-256 |
| --- | --- |
| `SSL_Methodology.md` | `047ea5389b1dea3dff920f27576bdb893696c18ed657af2dce8e991b35d0e532` |
| `SSL_Experimental_Design.md` | `a11a9dc1372d445d2e57ae1eb8f370c1d7e3b261e7f438c06dc3026851c61b8e` |

### Local setup

- Intel MacBook Pro running macOS 26.3.1. The 2.4 GHz Core i9-9980HK has 8 physical cores and 16 logical processors. There are 64 GB of RAM, an Intel UHD 630 and a discrete Radeon Pro 5500M with 8 GB of video memory. Approximately 780 GiB was available on the project volume at setup.
- Kept system Python 3.9.6 untouched. Reused isolated CPython 3.12.14 and uv 0.12.7. The editable project package and Ruff 0.17.8 were installed in `.venv`. The original scientific stack and pytest passed dependency checks.
- Verified PyTorch 2.2.2, NumPy 1.26.4, SciPy 1.17.1, Pyroomacoustics 0.11.1, SoundFile 0.14.0 with libsndfile 1.2.2, pandas 3.0.6, Matplotlib 3.11.2 and pytest 9.2.0. Recorded all 31 runtime and development dependencies with versions and hashes in `requirements-macos-intel.txt`.
- Used Visual Studio Code's own CLI because the shell's `code` points to Cursor. Installed the Microsoft Python extension 2026.14.0 in VS Code and its environment manager, Pylance and debugger dependencies. Set workspace interpreter and test discovery defaults and created three process-based tasks. Validated the task JSON, interpreter path and underlying commands. An existing VS Code interpreter selection can override a workspace default. The interactive editor selection was not checked.
- Initialized local Git on `main`, with no remote, staged files or commits. The environment, caches, recordings and outputs are ignored. A null Git revision in early run metadata is expected. The run also records individual source and specification hashes.

### What was implemented

The editable `ssl_research` package provides TOML settings, seeding, device checks, run records, a JSON Lines manifest, split checks, deterministic training subsets, on-demand float32 audio loading, a direct-path simulator, signed GCC-PHAT delays, a two-input diagnostic CNN, an extensible loss combiner and mean 2D Euclidean error. The CLI supports `doctor`, `smoke` and `check-manifest`. The diagnostic writes an audio example, delays, a plot, a partial manifest and JSON metadata.

The diagnostic uses equal heights in a 3D shoebox to keep target positions two-dimensional. The delay estimator uses a geometric limit and clips the outer bin to the continuous physical bound. Both groups must share this preprocessing if used later. The subset helper offers unstratified seeded prefixes, with optional familiar-room coverage checks at each budget. These are implementation choices for verification and prototyping.

### Evidence and issues resolved

| Check | Outcome |
| --- | --- |
| `uv pip check` and `.venv/bin/python -m pip --no-cache-dir check` | Compatible installed packages |
| `.venv/bin/python -m pytest -q -W error` | 71 passed, including audio fidelity, split isolation, matched subsets, sign convention, gradients, loss ablations, metric, replay and failed-run handling |
| Ruff lint and formatting checks | Both passed across source and test files |
| Fresh temporary project with spaces and ampersand in path | Rebuilt offline from project cache with `scripts/setup.sh`, passed the same 71 tests and CPU smoke check, then removed the temporary copy |
| Normal-session automatic device selection | Metal (`mps`) passed the convolution and gradient probe and the full synthetic pipeline |
| Explicit CPU diagnostic | Same decoded waveform and delay table as Metal. Both completed with zero optimizer steps |
| Manifest CLI | Accepted the diagnostic with `--partial`. Complete mode rejected the missing splits as intended |

A restricted shell reported Metal unavailable. Outside that shell, the first convolution probe revealed float32 rounding of 6.0 to 6.0000004768. The corrected probe uses a relative tolerance and checks the analytical input gradient. A separate CPU and Metal forward/backward comparison with identical weights gave matching predictions within float32 precision. No speed benchmark was performed.

The final diagnostic used 4 channels × 1,208 samples at 16 kHz. Across 6 pairs, mean absolute delay error was 0.283224 sample and maximum absolute error was 0.383257 sample. Earlier runs showed that float WAV headers can differ by a timestamp. The current summary records both file and decoded-sample hashes.

| Device | Local run under `runs/diagnostics/` |
| --- | --- |
| CPU | `20261228T072208Z-d345a7458b` |
| Metal | `20261228T072216Z-669ce2f131` |

Both decoded-sample fingerprints were `8016f9cb98f214e3ed3c4ee5b92d567e553cb1d0f8d2221694e4642a3f8a9a0a`. The outputs are local and can be regenerated. No dataset was downloaded and no formal model training was performed.

### Open decisions and next step

Propose a pilot protocol for researcher review covering dataset license and provenance, clip grouping, room identity, array geometry and coordinates, resource estimates, noise and reverberation ranges, and precautions against leakage. Check the timing pipeline and traditional localization baselines on a small pilot before scaling. Threshold, label budgets, repetitions, constraint definitions, ablations, final network and optimization settings all remain open. The diagnostic cannot answer the research question.
