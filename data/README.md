# Recording and split conventions

## Four-position development pilot

See the [four-position protocol](../docs/four_positions.md) and [verified catalog](../runs/four-positions-v1/catalog/verified.json). Use the fold-aware reader in `ssl_research.four.data`. The 4,800 labeled positions and 7,500 auxiliary positions have separate catalogs. Only 5,000 auxiliary positions are eligible in a given fold. Never use the simulator audit as model input or combine this dataset with earlier recordings.

## Previous Stage 3 data

The [paired development design](../docs/paired_training.md) uses only blocks 1–3 from `runs/expanded/esc50-once`. Keep those 1,200 first placements in place. Their second simulations and combined 2,400-row learning cache live in `runs/stage3/two-positions/`. See [the paired ground truth](../runs/stage3/two-positions/development/ground_truth.csv). Audio and RIR paths in this table are relative to the project root. Each clip and every clip from its original upload stay within one block. Select whole pairs with the Stage 3 sampler. Block 4 contains 400 familiar-room test rows and block 5 contains 400 unseen-room test rows. Keep both separate from development.

The cube has 0.8 m sides and is centred 1.5 m above the floor. Audio is eight channels by 91,199 samples at 16 kHz. Use the 28 measured signed delays defined below. The development cache stores labels separately from observations. Room IDs and source identities are for assignment and auditing. Keep simulator answers out of the predictor. Never append the earlier pilot to this pool.

## Earlier 3D pilot

Read [the pilot protocol](../docs/pilot.md) for the 60:40 grouped split and [the source guide](../docs/sources.md) for licenses. The original download is in `raw/ESC-50/`. Stage 2 labels include `z_m`. The separate training and test manifests live beside their recordings under `runs/pilot/esc50-v1/` and use that directory as the dataset root. Validation rotates inside training, so use `.venv/bin/python -m ssl_research.pilot verify` instead of the four-partition command below.

## Earlier 2D convention and four-way manifests

Keep downloaded originals and their licenses under `data/raw/`. Place simulated multichannel WAV files under `data/processed/` and versioned JSON Lines indexes under `data/manifests/`. These local files are ignored by Git. Back them up separately. Create new versions when preprocessing changes.

A manifest lists recordings. It contains one JSON object per line. The following example is fictitious.

```json
{"recording_id":"r001","audio_path":"processed/r001.wav","source_clip_id":"clip001","room_id":"room_a","array_id":"array_a","sample_rate_hz":16000,"x_m":1.2,"y_m":3.5,"split":"train"}
```

- Each `recording_id` and relative `audio_path` is unique. Use forward slashes. Pass the dataset root to `load_audio`. A diagnostic uses its run directory as the root.
- The same `source_clip_id` follows all derivatives of an original clip. Assign a clip to one split before making transformations. Review speaker, session and overlapping segment identity separately if relevant.
- The `room_id` must describe a real scenario in a separately saved room registry. Reusing a room with a different name can conceal leakage. Define what constitutes a distinct room with the researcher before a pilot.
- One cohort uses one `array_id` and sample rate. The array definition must preserve physical geometry and channel order. Save the actual positions with the scenario. The current diagnostic stores them in `run.json`.
- Coordinates are in metres. Signals in memory have shape `[channels, samples]`. WAV readers return frames first, so `load_audio` checks the rate and channel count and transposes the result. It performs no automatic mixing or resampling.
- For every pair `i < j`, TDOA is arrival at j minus arrival at i, in seconds. Pair indices start at zero and are ordered lexicographically. The CNN receives waveform and measured delays. Reference delays calculated from true coordinates are for diagnostics only.

## Split checks

| Value | Intended use |
| --- | --- |
| `train` | Only pool eligible for selecting labeled training examples |
| `validation` | Model and label-budget selection |
| `test` | Independent confirmation in rooms seen during training |
| `unseen_test` | Generalization in rooms absent from every other split |

To check a complete index, substitute the name of your manifest.

```sh
.venv/bin/python -m ssl_research check-manifest data/manifests/pilot.jsonl
```

Complete validation requires all four splits and familiar-room coverage for `test`. The `--partial` flag allows missing splits and skips that coverage check. Other checks still run. The command checks metadata only. It cannot detect duplicate audio assigned unrelated IDs or verify licenses. The audio loader checks each selected file on access.

For a future label budget, apply the checks again **after selection**. The following snippet assumes the path, budget and seed have already been defined.

```python
from ssl_research.data import read_manifest, training_subset

rows = read_manifest(manifest_path, require_complete=True)
selected = training_subset(rows, label_budget, seed=repeat_seed, require_complete=True)
recording_ids = [row.recording_id for row in selected]
```

Use the same IDs for both groups. The utility sorts training IDs, shuffles locally using the given seed, then takes the first requested number. Equal seeds generate nested subsets across budgets. This is an available sampling method, with no stratification. It can omit a familiar room at small budgets. Review the sampling design if that happens. Do not silently reroll seeds or redefine test rooms after seeing results.

The current format is a labeled cohort index. Preserve dataset provenance, license, source checksums, array and room definitions, simulation settings and split assignments alongside any future pilot. Keep unseen-room labels outside model selection.
