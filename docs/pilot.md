# 3D ESC-50 pilot protocol

The latest instructions change the task to **3D**, **eight microphones**, the full **ESC-50** inventory and a **60:40 outer split**. The original 2D specifications and smoke test remain intact for historical reference. The pilot does not fit any CNN. Its true answer for every recording is the simulator input vector (x, y, z), in metres, with horizontal origin at the array centre and height from the floor.

## Reproduce from the project root

The following commands use the installed project environment. The first command downloads any missing GitHub files and rechecks existing ones. The other commands work offline when the required local files are present.

```sh
.venv/bin/python -m ssl_research.esc50 --files
.venv/bin/python -m ssl_research.pilot generate --output runs/pilot/replay --workers 4 --limit 8
.venv/bin/python -m ssl_research.pilot generate --output runs/pilot/replay --workers 4 --resume
.venv/bin/python -m ssl_research.pilot verify --output runs/pilot/replay
.venv/bin/python -m ssl_research.pilot report --output runs/pilot/replay
```

For the original run, omit the output argument to select `runs/pilot/esc50-v1`. Use `verify` to check it without regenerating anything. A new run requires a fresh directory. To change settings, copy [configs/pilot.toml](../configs/pilot.toml) and supply `--config` at creation. Resumption reads the saved plan, requires matching code, runtime and input digests, and refuses damaged completed bundles. A numerical analysis rerun regenerates the derived figures and tables in the run folder.

## Sound identities and the split

All 2,000 WAVs from [the pinned ESC-50 repository](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) are inventoried with category, original fold, grouped block, upload ID, attribution key, hash and quality measurements. See [sources.md](sources.md). Repeated excerpts of the same upload are never split between training and testing. The ratio refers to WAVs and simulated examples. It does not force exactly 60% of distinct uploads because different uploads yielded different numbers of excerpts.

| Pool | Blocks | Original WAVs | Distinct uploads in inventory | Pilot WAVs | Labeled XYZ examples |
| --- | --- | ---: | ---: | ---: | ---: |
| Training and internal validation | 1–3 | 1,200 | 919 | 150 | 300 |
| Test in familiar rooms | 4 | 400 | 294 | 50 | 100 |
| Test in unseen rooms | 5 | 400 | 311 | 50 | 100 |

Official folds 1–3 and 4–5 give exactly 24 and 16 clips per category and have no shared upload IDs. Uploads 131943 and 134049 span folds 2 and 3. Uploads 209698 and 234879 span folds 4 and 5. Move their excerpts to the lower-numbered block, swapping singleton uploads within each affected category to preserve counts. Ten excerpts change sub-block, none change outer pool. Original fold and assigned block remain separate fields. No duplicate WAV file digests or upload ID overlaps are allowed across blocks. These checks cannot rule out related material posted under different IDs.

In the supplied plan one random eligible excerpt per category per block gets **two distinct 3D vectors**. Each new vector is one new labeled simulation. All CNN comparison arms would reuse it. The two recordings of one sound are correlated. They do not double the number of independent sound identities. The pilot includes all 50 categories. The remaining original files are available for controlled expansion.

The pilot therefore has 250 selected original sounds and 500 simulated recordings. The full development pool has 1,200 original ESC-50 clips, but those remaining clips were not rendered in this initial pilot. `results/ground_truth.csv` has 500 records and a header, which is 501 spreadsheet lines. Its nine columns are identifiers, split fields and the three simulator coordinates.

## Acoustics and measurement

- [Room geometry, propagation and noise](room_model.md) describe the cube, stationarity, cylindrical sampling and RT calibration. Two familiar and two unseen rectangular room shapes are each simulated with three fixed material settings. A room ID includes shape and material. Unseen shapes are absent entirely from the training pool.
- Each example has a new vector and one of nine RT/SNR combinations. Conditions are shuffled within each block. The next placement of the same sound switches shape in the two-shape pilot. The counts are close to balanced, but the positions differ. Differences across conditions are descriptive. A separate controlled study could render paired perturbations at a fixed position, counting them as one labeled vector.
- Inputs are resampled to 16 kHz and convolved with aligned 0.70 s impulse responses. Each 24-bit FLAC has 8 channels and 91,199 frames, about 5.70 s. A shared gain preserves relative channel levels. The saved RIR arrays are float32. The original simulator convolution uses float64.
- [3D baseline algorithms](localization.md) use all 28 measured delays or their signed correlation curves. The true vector only enters the simulator, integrity checks and scoring. Never use reference delays or true positions as predictor inputs. The grid gives both classical methods the same volume prior. Classical error is the distance from each predicted position to the simulation input, averaged over valid examples. Failures are logged separately.
- Summaries group recordings by split, category, 45° sector from +x, horizontal radius (cuts at 1.25 and 1.7 m), height (cuts at the two microphone planes), acoustics and room. The exploratory percentile bootstrap resamples test upload identities with replacement 2,000 times, retaining all their positions and pairing both methods on jointly valid examples. It conditions on the sampled room shapes and cannot quantify between-room population uncertainty.

## Run contents

| File | Purpose |
| --- | --- |
| `sources.csv`, `ESC-LICENSE.txt` | Full inventory and recognition of original creators |
| `plan.json`, `config.toml`, `plan.sha256` | Frozen assignments, seeds, dependencies and room registry |
| `samples/` | One folder per example with audio, impulse responses, observations and checksums |
| `manifest.jsonl`, `train_manifest.jsonl`, `test_manifest.jsonl` | Full and separate labeled recording indexes. Test includes the unseen subset. |
| `features.jsonl` | Waveform location and observed delays. IDs and paths are for lookup only. |
| `measurements.jsonl` | Complete audit records including labels, RIR properties and estimates |
| `results/ground_truth.csv` | Exact coordinates for scoring |
| `results/recordings.csv`, `results/by_*.csv` | Predictions, errors and grouped diagnostics |
| `results/summary.json`, `results/failures.json` | Performance, bootstrap, failures and resources |
| `results/comparison.json` | Future matched trial groups, budgets and seeds. No training. |
| `progress.json`, `results/estimates.csv` | Checkpoint sessions and larger-run projections |
| `figures/` | Eight figures including 3D estimates and a future comparison diagram |

## Scaling

The recipe generates 250 times `scenes_per_category_fold` examples. Every pair of placements advances to another shuffled clip within the block and category. After exhausting that list it cycles to new positions. A value of 16 covers the full eligible clip inventory when every excerpt is eligible. The default value is 2. Values 4, 20, 40 and 200 correspond to 1,000, 5,000, 10,000 and 50,000 placements. A large run would still have at most 2,000 different ESC-50 files.

Each worker processes a single multichannel recording at a time. The driver submits bounded batches, serializes metadata and verifies files before publishing indexes. The run folder is locked during generation. Each completed example is renamed atomically from temporary storage. Interrupted temporary files are ignored. A resume checks completed digests and fills only missing jobs. File damage is reported rather than silently replaced.

Resource projections use the actual workload, fixed planning time and linear scaling of generation, classical scoring, verification and logical output bytes. They exclude network transfer, raw data, rendering report figures, any model fitting and disk allocation overhead. Peak RSS is recorded separately for the parent and the largest worker. It is not a simultaneous whole-machine memory measurement. Metadata grows with sample count. Estimate the working set again before scaling, especially if room count, sampling rate, decay, worker count or hardware change.
