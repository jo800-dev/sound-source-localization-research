# Five-group CNN training results · 29 December 2026

**All 525 development fits completed.** All five groups first reached the proposed 20 cm mean-error target at **960 labeled positions**. The combined physics group had slightly smaller errors across the curve. No group demonstrated a smaller label requirement on this grid. The result is based entirely on development validation. No final refits, independent testing, equivalence tests or confirmation of label savings took place.

[Four-page figure packet](../runs/stage3/two-positions/validation/development.pdf) · [Validation statistics in metres](../runs/stage3/two-positions/validation/validation.csv) · [Fairness audit](../runs/stage3/two-positions/validation/fairness.csv) · [Training protocol](paired_training.md)

## Learning curves

[Interactive five-group chart](../runs/stage3/two-positions/validation/label_curves.html) · [Both charts as PDF](../runs/stage3/two-positions/validation/label_curves.pdf) · [Plotted values](../runs/stage3/two-positions/validation/label_curves.csv)

The horizontal spacing reflects the number of labels. Toggle individual groups to compare overlapping lines. Mean 3D error is the primary measure. The optional percentage view counts how often a prediction landed within 20 cm. Meeting the target on average allows some individual misses to exceed 20 cm. Run `.venv/bin/python scripts/label_curves.py` to regenerate both views from saved validation predictions.

For each sound, the simulator supplied two positions. Each position counts as one label. For each seed and budget, a model learned from two development blocks and used the third to choose its checkpoint. Rotating the blocks gave one validation prediction per selected position for each group and seed. Each entry below averages the five seed means. The values are straight-line distances in **centimetres**, rounded after averaging.

| Labeled positions | C conventional | E1 energy | E2 DRR | E3 rotation | E4 combined |
|---:|---:|---:|---:|---:|---:|
| 120 | 28.55 | 28.50 | 28.52 | 28.15 | 28.14 |
| 240 | 26.08 | 26.00 | 26.05 | 25.84 | 25.72 |
| 480 | 23.68 | 23.75 | 23.72 | 23.42 | 23.42 |
| **960** | **19.69** | **19.75** | **19.67** | **19.52** | **19.41** |
| 1,440 | 16.78 | 16.70 | 16.67 | 16.50 | 16.42 |
| 1,920 | 15.24 | 15.15 | 15.24 | 15.00 | 14.99 |
| 2,400 | 14.37 | 14.35 | 14.34 | 14.20 | 14.14 |

![Development learning curves and paired differences](../runs/stage3/two-positions/validation/labels_error.png)

At **960 labels**, a draw contains 480 sounds. Each individual model fits 320 sounds at two positions each, then validates on the remaining 160 sounds at two positions each. In each draw the model uses 640 fitting and 320 validation labels. Across the five draws at this budget, the union covers 2,042 distinct placements. Including the original positions used during pilot tuning gives 2,221. The entire search used 2,400. See [the accounting table](../runs/stage3/two-positions/planned_labels.csv).

### What changed with physics?

- E3 was the strongest individual constraint at all seven budgets. E4 improved on E3 at six budgets. The largest such mean advantage was about 1.2 mm. At 480, E3 was slightly better before rounding.
- E4 beat C by 2.84 mm at 960 and by 2.24 mm at 2,400. E4 used roughly 83% more worker time than C. E1 and E2 each had small effects in both directions. A smaller error at the same budget need not move the first crossing.
- At 960, C and E1 reached 20 cm in three of five seeds. E2, E3 and E4 did so in four. All five groups first reached 20 cm at 1,440 for seed 331. The five-seed mean is the preselected criterion. The crossing is sensitive to the draw. No budget between 480 and 960 was measured. See [individual seed results](../runs/stage3/two-positions/formal/seed_means.csv) and [first crossings](../runs/stage3/two-positions/formal/seed_crossings.csv).

## Could the network just remember the sound?

The [ground truth file](../runs/stage3/two-positions/development/ground_truth.csv) links 1,200 ESC-50 clips from 919 uploads to 2,400 distinct XYZ positions. The typical separation between placements was 2.13 m (median). Each pair kept the same room and noise level. The second position had a new impulse response and, where applicable, a fresh noise realization. The second recording was simulated independently of the first prediction.

The [audit](../runs/stage3/two-positions/validation/fairness.csv) verifies all 105 matched comparisons. Each had **zero shared positions, clips and uploads** between the fitting and validation subsets. Each comparison used the same five-group starting state and data order through the last shared epoch. All 105 initialization fingerprints were distinct across comparisons. There were 525 distinct fitted weight fingerprints. No trained weights transferred across trials. Recorded checkpoint and file hashes were checked, and all 189,000 validation distances were recomputed from saved XYZ coordinates. Repeated predictions across budgets, groups and seeds are dependent.

At the largest budget, E4 missed the second position by **14.72 cm** on average. Reusing its prediction for the first position would have missed by **2.05 m**. For C those values were 14.92 cm and 2.05 m. This supports sensitivity to the change in sound location. It cannot rule out every shortcut. See [the displacement check](../runs/stage3/two-positions/validation/motion.csv).

At 2,400 labels E4 averaged 8.27 cm on fitting rows and 14.14 cm on validation rows. The validation median was 7.41 cm, but the 95th percentile was 53.92 cm. Of 12,000 validation predictions across repeated seeds, 264 missed by more than a metre. These gaps and large misses matter even when the mean meets the target. Validation influenced checkpoint choice. Performance on the two reserved test sets remains unknown.

## Saved work

The [training ledger](../runs/stage3/two-positions/validation/runs.csv) lists checkpoint directories, model identifiers, resource usage and scores. Each run directory has its split, configuration, epoch history, predictions and checkpoint. [All validation predictions](../runs/stage3/two-positions/validation/predictions.csv) and the [frozen selection](../runs/stage3/two-positions/formal/selection.json) are available locally. The latter records possible future refit instructions. None was executed.

The 525 fits completed in 50 minutes 15 seconds on eight workers, totaling 6.58 worker-hours and 2,800,644 optimizer updates. Peak measured worker memory was 451 MiB. The second placements and impulse responses occupy about 2.3 GiB. The formal training folder occupies about 178 MiB. No new dependencies were installed. The separate 800 test recordings have no role in these results.

To rebuild the summary from saved development data and checkpoints without fitting or testing any network, run the following from the project root.

```sh
.venv/bin/python -m ssl_research.stage3.paired_report
```
