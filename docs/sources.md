# ESC-50 source recordings

## Provenance and reuse

Karol J. Piczak curated ESC from Freesound recordings. Cite [Piczak, ACM Multimedia 2015](https://doi.org/10.1145/2733373.2806390). The [official GitHub repository](https://github.com/karolpiczak/ESC-50#repository-content) contains 2,000 five-second mono WAV excerpts at 44.1 kHz. The pilot samples all 50 categories. A legacy loader also supports the 400 marked `esc10=True` in [the upstream CSV](https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv). The subset has ten categories with 40 excerpts each. Keep the full dataset's metadata, license and download revision together with the original audio.

The [upstream LICENSE](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) identifies two dataset licenses.

| Material | Published terms |
| --- | --- |
| Complete ESC-50 | [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/), including the noncommercial condition |
| ESC-10 subset | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |

Keep the dataset credit and the original clip credits when sharing derivatives. Include creator, supplied title, applicable license and source links, and describe changes such as resampling, level adjustment, room simulation and noise addition. The repository's `LICENSE` lists individual credits under legacy OGG names. Each row’s `attribution_key` reconstructs the upstream credit, including the irregular key `5-141683-Ad.ogg` for `5-141683-A-35.wav`. Check the original credit and any other applicable rights before redistribution. The download and pilot are intended for local research.

## Reading the full collection

The adapter extracts the inventory as an index so the original audio only needs to be stored once. It reads one waveform at a time.

```python
from pathlib import Path
from ssl_research.sources import prepare_audio, scan_esc50

root = Path("data/raw/ESC-50")
rows = scan_esc50(root, fs=16000)
example = next(row for row in rows if row["eligible"])
source = prepare_audio(root / "audio" / example["filename"], fs=16000)
```

The `filename` identifies the excerpt. The `src_file` identifies its original Freesound upload. For example, two takes of the same upload have different filenames and share a single `source_clip_id`. Keep these takes together during splitting and report counts for original uploads, selected excerpts and simulated recordings separately. The 60:40 split uses folds 1–3 and 4–5. Four upload IDs straddle adjacent folds within these pools. The grouped block reassignment keeps them together as described in [the pilot protocol](pilot.md). Neither a fold nor a file hash detects every possible shared recording session.

The loader rejects missing or inconsistent metadata, escaped audio paths, non-finite samples and non-mono input. A silent or constant clip with peak at most 10⁻¹⁰ after centering and conversion is ineligible. Each row includes the original file's SHA-256 digest, original and prepared sample rates, prepared sample count, duration and normalization gain.

To integrate another collection, implement its metadata and identity reader and call `assess_source(path, fs)` for each mono file. Reuse `prepare_audio` for simulation. Use namespaced identifiers for original uploads and preserve duplicate identities across collections when they share a source.

## Audio preparation

Work on a float64 copy. Subtract the clip mean, use [SciPy polyphase resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html) with its anti-alias filter when rates differ, and remove residual DC. The 44,100 to 16,000 Hz ratio is 160/441. This yields 80,000 samples per full clip and excludes frequencies above the new 8 kHz Nyquist limit. The lower rate is a pilot choice to reduce processing and storage. Validate other rates before committing to a study bandwidth.

Scale the source once to an absolute peak of 0.9 before applying the room response. The scale makes the input level predictable while preserving the source's temporal dynamics. It removes any absolute recording-level calibration. Use shared gain across channels if output level adjustment is needed. No denoising, trimming or dereverberation is applied.

## Interpreting clip-level quality checks

Review the following fields for individual clips. Heuristic flags prioritize listening and sensitivity checks. They do not automatically exclude clips. The measurements use prepared samples except for raw level checks.

| Field | Measurement and provisional flag | Interpretation |
| --- | --- | --- |
| `near_full_scale_fraction` | Original samples with absolute level ≥ 0.999, flagged at ≥ 0.1% | Possible clipping. Prior attenuation may hide clipping. |
| `frame_contrast_db` | 90th minus 10th percentile of power in nonoverlapping 20 ms frames, flagged below 8 dB | Small differences can reflect sustained sound, a high background or compression. |
| `post_peak_db` | Mean power from 100 to 300 ms after the start of the strongest frame relative to that frame, flagged above −15 dB | Sustained energy may arise from reflections, continued emission, noise or another event. A missing full interval produces a separate flag. |
| `bandwidth_90_hz` | Span between the 5% and 95% cumulative squared-magnitude FFT bins, flagged below 500 Hz | Narrowband or tonal content can yield ambiguous correlation peaks. |

Power ratios use a −120 dB floor. Thresholds are transparent engineering choices for review, without a calibrated pass/fail interpretation. The [dataset authors flag class-dependent filtering](https://github.com/karolpiczak/ESC-50#caveats). Report quality distributions by category and avoid using test localization errors to select clips.

The original environmental recordings include unknown acoustic conditions. A mono excerpt alone does not isolate the original event, background or room response. The indicators cannot establish the original SNR or RT60. Only the simulated room response and added noise are controlled. Even a trial without added noise may contain existing background sound. For distributed or moving events such as rain or a helicopter, the target is the simulated position of a stationary point emitter playing that recording. It gives no location for the original event. A follow-up with dry, single-event material would help separate source coloration from the added room acoustics.
