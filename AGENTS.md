# Working in this repository

## Start each session

1. Read `SSL_Methodology.md` and `SSL_Experimental_Design.md` first. They are the authoritative scientific specifications. Preserve them unless the user explicitly requests edits.
2. Read the latest entry in `DEVELOPMENT_LOG.md`, then `README.md` and the relevant code and tests. Use `data/README.md` for split and signal conventions.
3. Check `git status --short`. Preserve existing work, environments, recordings and results. The original foundation was created without staging or committing.
4. The researcher has a physics and mathematics background and limited programming experience. Explain actions, results and limitations in plain language. Resolve routine engineering details autonomously. Consult the researcher before a material scientific choice or a substantial computation or storage commitment.

## Current stage

**Completed 2026-12-31.** The [four-position pilot](docs/four_positions.md) is complete. Do not resume it. Read `runs/four-positions-v1/pilot-v1/validation/verified.json` for the combined audit of 70 original and two numerically recovered fits. The earlier worker progress count is stale. Preserve both original and recovery folders and their source hashes. Rebuild validation only with `.venv/bin/python scripts/report_four.py`. All four groups first reached 20 cm at 960 labels. Disclose severe late divergence in 15 C and 13 E1 fits. No new fits, refits or independent testing without fresh authorization.

**2026-12-30 · Four positions.** The researcher authorized the full five-layout development render and starting the new CNNs, with no testing. Read [the four-position study](docs/four_positions.md) before working under `runs/four-positions-v1`. Check the log and progress files before resuming. Keep original uploads in one block, all four labels per selected clip together, and every validation upload out of the 5,000 eligible auxiliary positions. The C, E1, E2 and E3 objectives in `four/groups.py` and the four-position label budgets supersede the historical conventions below for this pilot only. Do not extend the pilot, run final refits, or open test partitions without fresh authorization.

## Previous studies

**Completed 2026-12-30.** The [semi-supervised development study](docs/semisupervised.md) with TDOA geometry and finer increments is complete. Do not restart it. All 885 new trials and 105 historical controls were verified. The masked pool comes exclusively from the two fitting blocks. Validation includes both placements of every selected clip in the third block. Rebuild with `.venv/bin/python -m ssl_research.stage3.semi_report`. C, T and ST first reached 20 cm at 900 labels, U at 1,200. Keep this exploratory result separate from the original selection. No final refits or testing.

**Do not launch or resume any new training, including smaller increments, until the researcher explicitly authorizes it.** E12 (energy + DRR), E13 (energy + rotation) and E23 (DRR + rotation) are defined for a possible later study. The refinement module only previews the design. Exclude the stopped folder `runs/stage3/two-positions/exploratory-120-8` from analysis and future runs. Preserve the original 525 results.

**Completed on 2026-12-29.** All 525 paired fits were verified. Read [the paired results](docs/paired_results.md). Do not rerun training. To rebuild the report use `.venv/bin/python -m ssl_research.stage3.paired_report`. The locked selection is a development outcome. No refits or test scoring have taken place.

The researcher authorized **525 development fits only**, then selected two positions per clip and doubled budgets. Read [the paired training amendment](docs/paired_training.md), [Stage 3 pilots](docs/stage3_report.md), [the previous protocol](docs/stage3_protocol.md) and [implementation notes](docs/stage3_methods.md). No final refits or testing are authorized. Keep all test partitions closed. Preserve the initial pilot, schedule sensitivity and paired development results separately. Check `runs/stage3/two-positions/formal/formal.json` and the log before taking action. Resume only the same interrupted job with its original configuration. Never start a duplicate matrix.

The main question is how many fewer labeled recordings achieve equivalent, independently confirmed localization accuracy. Track learning curves, compare the contributions of E1 inverse-square energy, E2 recording-only DRR and E3 yaw equivariance, and test whether E4 combining them adds value over individual constraints. C is supervised only. A is a supplementary rotation-augmentation control. Absolute accuracy and unfamiliar-room generalization are secondary. Never read a lower error at one budget as a confirmed label saving.

Use the 8-microphone 0.8 m cube. The 3D expansion in `runs/expanded/esc50-once` retains one position per clip. Blocks 1–3 are development (1,200 clips), 4 and 5 are separate familiar and unseen tests (400 each). The paired development cache at `runs/stage3/two-positions/development` adds one new simulation per development clip and references the first recording in place. Keep both placements and all excerpts of each upload together in the same block. For each test block 93 examples have uploads exposed to Stage 2. Both room families were inspected then. See [Stage 2 report](docs/stage2_report.md) for history. Do not concatenate the original pilot with the expansion. Preserve true delays, RIRs, coordinates and metadata outside the predictor.

## Local commands

Run these from the project root. Quote the path when using `cd` because the folder contains spaces and `&`.

```sh
.venv/bin/python -m ssl_research doctor
.venv/bin/python -m pytest -q -W error
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/python -m ssl_research smoke --device cpu
.venv/bin/python -m ssl_research.stage3.runner formal --dry-run --config configs/stage3-paired.toml
```

- The installed package is editable under `src/ssl_research`. Use the project interpreter. System Python is a different version. Keep dependencies in the project environment.
- `./scripts/setup.sh` recreates the Intel Mac environment using uv and the pinned lock. When deliberately changing dependencies, update `pyproject.toml`, regenerate the platform lock on Intel macOS with `uv --cache-dir .uv-cache pip compile pyproject.toml --extra dev --generate-hashes -o requirements-macos-intel.txt`, inspect the changes and test a fresh environment. Test upgrades separately before replacing a working environment.
- Metal was accessible in a normal session but was hidden in a restricted shell. Use `smoke --device mps` where available when touching network or device code. No GPU is required for the normal test suite. Explicit device requests must never silently change devices.
- Keep the small `configs/smoke.toml` fixture stable and copy it for manual experiments. Tests must not need external data or network access. Record meaningful changes, commands, results, assumptions and remaining issues in `DEVELOPMENT_LOG.md`.

## Protect the comparison

- Work in metres and seconds. Keep microphone order fixed, arrays in `[channels, samples]`, network inputs in `[batch, channels, samples]` and position outputs in `[batch, 3]` for the 3D study (the older smoke test is 2D). For `i < j` use arrival time at j minus time at i.
- Compute input delays from waveforms. Keep reference delays from ground truth out of the features. The current GCC-PHAT search uses a geometry bound. Keep shared preprocessing equal between groups and disclose such priors.
- Use grouped prefixes at 120, 240, 480, 960, 1,440, 1,920 and 2,400 labeled positions. Each fold reserves one third for validation. Draw half as many original clips as labels, then include both positions. Include validation and tuning labels in cost accounting. The old single-placement pilot schedules are historical.
- Start every model from scratch at every budget, seed and fold. Match data, untrained weights, sampler, stopping policy, architecture and features. Keep gradients, checkpoints, optimizer, scheduler and random streams independent. Restore only the same interrupted trial. Checkpoints and logs in `runs/stage3` use an exact code and input identity. Create a new run folder for changed inputs or training code.
- Report the mean per-recording Euclidean distance in 3D. Predefine the accuracy criterion. Identify the minimum tested budget on validation data and confirm it separately on independent test data before computing a reduction. Report unseen-room performance at equal budgets. Keep failed threshold crossings explicit.
- The measurements in the diagnostic are signal timing checks. Do not present them as trained localization accuracy, data efficiency, ablation or generalization results. The active 3D classical baselines are in `spatial.py`. The original 2D reference is in `localization.py`. Never feed room IDs, file names, ground truth or theoretical delays into the future CNN.
