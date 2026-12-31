# Can Physics-Informed Learning Reduce Label Requirements for Sound Source Localization?

**Repository copy.** The `runs/` and `data/raw/` paths linked below refer to generated files on the research computer. They are excluded from Git, so those links will not open on GitHub. The source code, configuration, written results and reproduction instructions are included here; back up the recordings and saved fits separately.

**Study goal.** Find the minimum number of labeled 3D sound positions needed for the same independently confirmed localization accuracy, comparing a CNN with and without additional physics terms.

## Four positions per clip and a matched CNN pilot

[Finer label schedule](docs/four_positions.md#finer-label-schedule-between-480-and-960) adds planned measurements every 96 labels between 480 and 960. The intermediate budgets have no validation scores yet.

[Pilot results and methods](docs/four_positions.md) for the five fixed-array rooms. All four groups first reached 20 cm validation error at 960 labeled positions. Training became unstable in 28 of 72 fits. The two groups with seven-microphone consistency avoided the extreme late failures. Both reserved test sets remained closed.

## Feasibility of three new constraints

[Acoustic checks and results](docs/constraint_checks.md) cover the original 2,400 development recordings and a matched pilot across five layouts. Filtered time windows were the most promising candidate for a future training comparison. The checks did not measure label savings or use either reserved test set.

## Five room layouts with fixed microphones

[View the floor plans and simulation instructions](docs/room_layouts.md). The new Pyroomacoustics previews use the same fixed cube and development coordinates. Run `.venv/bin/python -m ssl_research.layout_preview --check-only` to verify the 2,400 positions, or omit `--check-only` to render one development sound at two positions in each layout. The previews are separate from the original study.

## CPU follow-up · Timing geometry and masked labels

The [semi-supervised study](docs/semisupervised.md) compared four methods across 17 budgets from 30 to 2,400 labels. All 885 new CPU fits and 105 historical controls were verified. The baseline and both timing methods first reached 20 cm at **900 labels**. Semi-supervised timing reduced mean error by 4.15 mm at that budget. No smaller label requirement was demonstrated. Both test sets remain closed. [Open the four learning curves](runs/stage3/semisupervised-v1/validation/learning_curves.pdf).

## Completed · 525 development CNN fits

[Explore the five learning curves](runs/stage3/two-positions/validation/label_curves.html) or [open the two-page PDF](runs/stage3/two-positions/validation/label_curves.pdf).

Start with the [five-group development results](docs/paired_results.md), [four-page figure packet](runs/stage3/two-positions/validation/development.pdf) and [fairness audit](runs/stage3/two-positions/validation/fairness.csv). Each of 1,200 development clips now has two XYZ positions. The [ground truth table](runs/stage3/two-positions/development/ground_truth.csv) links them to the recordings. The [paired training protocol](docs/paired_training.md) supersedes the pilot budgets.

All five groups first reached the 20 cm target at 960 labeled positions on average over five seeds. No smaller budget was demonstrated for the physics groups. All 525 fits finished and their results were verified. The held-out tests and final refits remain outside the authorized work.

The following commands inspect the design or regenerate the development report without training or using test recordings.

```sh
.venv/bin/python -m ssl_research.stage3.runner formal --dry-run --config configs/stage3-paired.toml
.venv/bin/python -m ssl_research.stage3.paired_report
```

## Earlier Stage 3 · CNN pilot results

Start with the [research report](docs/stage3_report.md), [figures for the longer pilot](runs/stage3/extended-report/pilot_figures.pdf) and [proposed formal protocol](docs/stage3_protocol.md). The [methods](docs/stage3_methods.md) explain the model, the physics, the mathematics and safeguards. The original [shorter pilot figures](runs/stage3/report/pilot_figures.pdf) remain available.

With the longer schedule, the conventional CNN and all four physics variants first averaged at most 20 cm of validation error at 960 labels. A separate supervised rotation-augmentation control reached the same target at 720. Neither pilot confirms a percentage saving. These earlier trials used one placement per clip.

From the project root, these commands check the software and inspect the historical single-position design.

```sh
.venv/bin/python -m pytest -q -W error
.venv/bin/python -m ssl_research.stage3.accounting
.venv/bin/python -m ssl_research.stage3.runner formal --dry-run --config configs/stage3-extended.toml
```

To verify the saved pilots and regenerate their CSV, PNG and PDF reports, use the following commands. They require the existing development cache and run folders. For a fresh project copy see [reproduction and recovery](docs/stage3_protocol.md#reproduce-the-development-work).

```sh
.venv/bin/python -m ssl_research.stage3.report
.venv/bin/python -m ssl_research.stage3.report --root runs/stage3/patience --output runs/stage3/extended-report
```

Each row of [validation.csv](runs/stage3/extended-report/validation.csv) gives the errors in metres for one group and budget. The [label table](runs/stage3/extended-report/label_efficiency.csv) identifies the first crossing. The reduction field stays empty until independent confirmation. The [large-error table](runs/stage3/extended-report/large_errors.csv) tracks rare misses. Back up `runs/` separately.

## Full ESC-50 dataset · one position per clip

The [development coordinates](runs/expanded/esc50-once/results/train_ground_truth.csv) cover 1,200 clips. The 800 held-out clips comprise separate 400-recording familiar and unseen room tests. Keep test labels outside model development. Coordinates are in metres. Match each recording ID to its audio path in the corresponding manifest under `runs/expanded/esc50-once/`. This dataset overlaps the Stage 2 pilot. Do not combine them or treat the expanded test set as independent of the pilot.

To verify the full dataset, run `.venv/bin/python -m ssl_research.pilot verify --output runs/expanded/esc50-once`. To reproduce it from the original pilot, use a fresh directory with `.venv/bin/python scripts/expand_esc50.py runs/expanded/replay configs/expanded.toml`, then `.venv/bin/python scripts/export_truth.py runs/expanded/replay`. The expansion script selects one position per file. The generic pilot generator repeats clips.

## Earlier 3D ESC-50 pilot

Start with the [Stage 2 results and limitations](docs/stage2_report.md). The pilot includes 500 labeled positions from 250 original sounds, with two classical estimates for each position.

The researcher's later instructions extend [the methodology](SSL_Methodology.md) and [experimental design](SSL_Experimental_Design.md) to XYZ coordinates, an eight-microphone cube, repeated sounds at new positions and a source-disjoint 60:40 split. Both original files are preserved. For details see the [pilot protocol](docs/pilot.md), [matched model comparison](docs/comparison.md), [published sample counts](docs/related_work.md) and [development log](DEVELOPMENT_LOG.md).

Open `runs/pilot/esc50-v1/results/ground_truth.csv` for the correct answers in metres. Open `results/recordings.csv` within the same run to compare them with multilateration and SRP-PHAT predictions. The generated charts are in `figures/`. The full WAV collection is in `data/raw/ESC-50/audio/`. These large local outputs are excluded from Git.

In VS Code, choose **Terminal → Run Task → SSL - Verify 3D pilot**. From the project directory, check the original download and the pilot or regenerate the analysis.

```sh
.venv/bin/python -m ssl_research.esc50
.venv/bin/python -m ssl_research.pilot verify
.venv/bin/python -m ssl_research.pilot report
```

For a new computer or independent run, follow [the recreation steps](docs/pilot.md). The Stage 2 pipeline runs on CPU. Its entry point is `pilot.py`. The source adapter is in `sources.py`, split and geometry planning in `design.py`, simulation in `rooms.py` and `generation.py`, classical localization in `spatial.py`, and reporting in `analysis.py` and `figures.py`. The old four-arm schedule in `comparison.py` is historical.

## Stage 1 · Optional 2D diagnostic

In VS Code, open the entire project folder. Choose **Terminal → Run Task** and then **SSL - Run diagnostic**. The adjacent tasks check the environment and run the tests. Each task invokes the project interpreter directly. If the Python status bar shows a different interpreter, run **Python: Select Interpreter** from the Command Palette and select `.venv/bin/python`. On this Mac the shell command `code` opens Cursor.

You can also run these commands in a terminal. The quotes around the folder name matter because it contains spaces and an ampersand.

```sh
cd "$HOME/Downloads/SSL Research Information&Code"
.venv/bin/python -m ssl_research doctor
.venv/bin/python -m ssl_research smoke
.venv/bin/python -m pytest -q
```

The first command after `cd` reports the interpreter, package versions and a working PyTorch device. The second runs the diagnostic. The last checks the code. You do not need to activate the environment when using these commands.

## Read your first run

Look for **PASS** and the output path in the terminal. Open `diagnostic.png` in that folder. The left panel shows the source and four microphones. On the right, the crosses show the measured arrival-time differences. The circles are the expected differences calculated from distances. A positive delay means the second microphone heard the sound later.

For the supplied configuration, the largest discrepancy was about **0.383 sample**, or **24 microseconds** at 16 kHz, across six pairs. The one-sample tolerance checks a simple direct path with no reflections. This measures delay extraction only. The active Stage 3 study uses mean 3D Euclidean distance in metres.

Each invocation creates a separate folder in `runs/diagnostics/`.

| File | What to look for |
| --- | --- |
| `run.json` | Status, resolved settings, seed, software versions, device and source file hashes |
| `summary.json` | Delay errors, sample fingerprint, network check and zero optimizer steps |
| `diagnostic.wav` and `manifest.jsonl` | A short four-channel float WAV and its metadata. It can exceed normal playback levels. Use it for analysis. |
| `delays.csv` and `diagnostic.png` | Per-pair measurements, reference values and a visual check |

Compare `samples_sha256` to check repeated audio. The WAV container can include a different time stamp even when its samples are identical. A run marked `failed` or still `running` is incomplete. If an error occurs before a run starts, read the terminal message.

## Try a small change

Keep the tested configuration intact and edit a copy. For instance, move `source_m` to another position strictly inside the 6 × 5 m room, away from the microphones. Run the check again and compare the plots.

```sh
cp configs/smoke.toml configs/my-check.toml
.venv/bin/python -m ssl_research smoke --config configs/my-check.toml --device cpu
```

The example uses a seeded broadband signal, common height of 1.5 m inside a 3 m high room, direct propagation at 343 m/s and an integer-sample GCC-PHAT peak. The estimator limits the delay using microphone spacing. This adds geometry information to preprocessing. Keep the feature pipeline identical across both groups if it is retained. All fixture values and the small network are for software verification only.

## Where things live

| Location | Purpose |
| --- | --- |
| `configs/` | Human-readable TOML settings |
| `src/ssl_research/stage3/` | 3D data checks, preprocessing, CNN, physics losses, experiment manager, evaluation and plots |
| `runs/stage3/` | Local development cache, physics diagnostics, pilot checkpoints, logs and reports |
| `src/ssl_research/acoustics.py` | Direct-path simulation and signed GCC-PHAT delays |
| `src/ssl_research/data.py`, `audio.py` | Recording index, split checks, matched selections and audio loading |
| `src/ssl_research/learning.py` | Diagnostic CNN, mean distance metric and optional weighted loss terms |
| `src/ssl_research/config.py`, `runtime.py`, `runs.py` | Settings, seeds, device checks and run records |
| `src/ssl_research/diagnostics.py`, `__main__.py` | End-to-end diagnostic and terminal commands |
| `tests/` | Small tests using generated examples |
| `data/`, `runs/` | Local datasets and outputs, excluded from Git except for the data guide |
| `scripts/setup.sh`, `pyproject.toml`, `requirements-macos-intel.txt` | Environment setup, dependencies and the tested version lock |

The Stage 3 loss in `stage3/physics.py` adds the active terms to the position loss. The control uses only the position loss. The two pilot configurations record the settings used for each schedule.

## Hardware and reproducibility

For the Stage 1 diagnostic, `auto` checks CUDA, Metal (`mps`) and CPU in that order. It tests a convolution and its gradient. On this Intel Mac the normal session selected Metal. A restricted shell may report only CPU. To require a specific backend, add `--device mps` or `--device cpu` to `doctor` or `smoke`. Explicit choices fail if unavailable. Stage 3 uses one CPU thread per worker with independent processes and cached inputs. The pilot benchmark used three workers for most phases.

Pyroomacoustics and the FFT calculations run on CPU. The Radeon has 8 GB of video memory, separate from the Mac's 64 GB of RAM. Test realistic batch sizes before scheduling training. An older PyTorch build is pinned for this Intel Mac. Recheck numerical agreement and performance when changing versions, machines or devices.

A seed reproduces the synthetic inputs here. It cannot guarantee identical training across different hardware or libraries. Save the selected recording IDs, initial weights, sampler order, environment and code version for each future paired trial. The code logs file hashes even before the first Git commit. Hashes identify content but cannot restore it. Keep source versions and back up irreplaceable datasets and results separately.

## Rebuilding and maintenance

The current environment is already usable. On a fresh Intel Mac project copy with `uv` on the PATH, run the following from the project root. The tested tool was uv 0.12.7. The first installation needs package access or a complete local cache.

```sh
./scripts/setup.sh
.venv/bin/python -m pytest -q -W error
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```

Setup uses Python 3.12.14, checks package hashes, installs this project in editable mode and runs the device probe. It leaves an existing incompatible interpreter in place and stops. If the folder moves, create a fresh environment from the source and lock file. Scripts inside a virtual environment can contain absolute paths.

For another platform, create a fresh Python 3.12 virtual environment, install `uv pip install -e '.[dev]'` there and validate it before adopting a separate platform lock. This path is untested. The Intel Mac lock and setup script are specific to this machine family. Avoid unreviewed upgrades during a study.

## Next research step

Review the [development results](docs/paired_results.md) and the [independent confirmation proposal](docs/stage3_protocol.md#independent-confirmation) with the researcher. Keep both test sets closed pending separate instructions.
