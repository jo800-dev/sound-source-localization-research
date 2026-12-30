# Same 3D accuracy with fewer labeled positions

**Primary question.** What is the smallest tested number of labeled sound–position examples required to reach the same predeclared 3D localization accuracy? The unit is one original excerpt played at one new stationary position, recorded simultaneously by eight microphones. Counting all eight channels, all 28 delays, multiple windows, or multiple training runs as new labels would inflate the budget.

## How the parallel comparison works

Generate one bank of multichannel recordings, once. Give the same examples to every arm. There is no physical difference in the recordings between the arms. Physics enters only when computing a loss during future training. All arms receive the same ordered audio channels and observed GCC-PHAT delays. All predict one point in metres. The Stage 1 two-output diagnostic CNN cannot serve as this three-output network.

| Proposed arm | Additional training signal beyond the common position loss | Purpose |
| --- | --- | --- |
| Control | None | Measure label needs without a physics penalty |
| Travel time | Consistency of range differences with measured delays | Test propagation time |
| Spreading | Consistency of relative amplitude with spherical spreading | Test attenuation separately |
| Combined | Both, with the same component definitions | Test the interaction and permit leave-one-out comparisons |

These are candidates for ablation, not finalized constraints. Do not add features, parameters, extra labeled examples or extra unlabeled recordings to one arm alone. The common GCC lag bound and known microphone geometry already supply physical information to all groups.

For position prediction $\hat p$ and microphones $m_i$, let $d_i=\|\hat p-m_i\|_2$. A possible travel-time residual in metres is $d_j-d_i-c\widehat{\tau}_{ij}$ with $c=343$ m/s. Here the delay comes from the waveform. Never use the simulator's true source distances or reference delays in this penalty.

For a point emitter in free field, pressure amplitude scales approximately as $1/d$. For RMS amplitude $A_i$ the candidate spreading residual is $\log(A_j/A_i)+\log(d_j/d_i)$. Pressure ratios remove unknown source gain under this model. Reflection, noise, directional sources and microphone gain errors can break it. Define silence guards, distance floors, robust penalty scaling and label-free reliability weights using development data alone. First test residual distributions against simulator truth as a separate diagnostic. Reject an unsuitable candidate before the formal comparison and document why. Both penalties share microphones and their 28 terms are correlated.

## Label accounting and leakage control

1. Split by original Freesound upload before choosing positions. Keep all excerpts, transformations, overlapping windows, and simulations of an upload in one block. The 60% development pool has three source-disjoint blocks. The 40% test pool has two blocks, one with familiar rooms and one with independent room geometries. Category overlap is intentional. The same sound identity never appears on both sides.
2. Use the future schedule in `runs/pilot/esc50-v1/results/comparison.json`. It contains only development recording IDs. Within each repeat, each larger budget includes every smaller prefix. It samples different uploads before revisiting a sound at a new vector. This limits dependence on individual timbres. Keep both counts in publications.
3. Rotate validation over the three development blocks. Each budget includes **all** distinct labels used for fitting and validation. Every arm uses identical partitions. Each held-out source is absent from the corresponding fit. Aggregate out-of-fold per-recording distances. A final run at a selected budget would refit on that entire labeled prefix before independent testing.
4. At each matched trial, initialize one fresh parameter state, then copy it into independent models with separate optimizers. Fix architecture, normalization learned on fit data, preprocessing, example order, augmentation, early stopping rule, monitoring metric, training duration limits and tuning effort. Replay initialization and minibatch seeds for every arm. Never carry weights between budgets. Parallel here means matched branches. Sequential execution avoids GPU memory contention.
5. Keep IDs and filenames out of input tensors. Read waveforms and measured delays from `features.jsonl` via an allowlist. Fetch XYZ labels separately. Do not feed model inputs from the complete measurement table, which contains the answers. Exclude metadata such as room, category, SNR, decay time and seeds. No channel-wise normalization that erases relative amplitudes.
6. Monitor train versus out-of-fold error, check a shuffled-label control and test whether the same sound at two positions yields different predictions. Also test unseen sounds in familiar rooms and unseen sounds in held-out rooms separately. A source-disjoint split limits memorization but cannot guarantee that the network learns physics. Repeated scenes from one upload require grouped uncertainty estimates. Before a formal study, check near duplicates and related sessions beyond the available IDs.

### Illustrative nested pilot schedule

| Unique labels used | Fit per fold | Validate per fold | Distinct pilot uploads across folds |
| ---: | ---: | ---: | ---: |
| 30 | 20 | 10 | 30 |
| 60 | 40 | 20 | 60 |
| 120 | 80 | 40 | 120 |
| 180 | 120 | 60 | 150 |
| 240 | 160 | 80 | 150 |
| 300 | 200 | 100 | 150 |

The plan has three provisional repeats and three validation folds, giving 54 matched trials and four candidate arms. **Zero training runs have been launched.** In the upper budgets additional labels mainly add positions for known sounds. A useful separate experiment holds the number of original sounds constant and varies positions per sound. Another holds positions per sound constant while varying sound diversity. Do not attribute both effects to one factor.

## Criteria for a meaningful reduction

Use mean per-recording 3D Euclidean error $E = N^{-1}\sum_i\|\hat p_i-p_i\|_2$ in metres. Before fitting models, choose an application-relevant maximum error $E_*$ and a scientifically defensible acceptable difference $\delta$ in metres. Do not choose them from the test results. The classical references are context for the task and do not automatically define the success criterion.

For each arm, find the **smallest tested budget** meeting $E_*$ on validation under a predeclared repeat aggregation rule. Freeze that selection. Compare the selected arms once on identical independent examples. Require confirmation of the threshold for both. For a claim of no practically important loss, predefine a non-inferiority check, for example an upper paired confidence bound on physics minus control error below $\delta$. For two-sided equivalence require the interval inside $[-\delta,+\delta]$. Plan how repeats, source groups, rooms and multiple candidate comparisons enter uncertainty estimates before training. Report failures and the number of independent units. Do not tune or choose a replacement budget from the test results.

If both qualify, report $100(1-N_{physics}/N_{control})$ percent fewer labels. A tie means zero savings. A negative value means the physics arm used more labels. A missing crossing is unresolved within the grid. Do not invent a crossing by extrapolation. Separately report unseen-room error at matched budgets. With two unseen room shapes the pilot cannot support broad population claims.

The pilot test data are inspected for the classical baseline as requested. Treat this as exploratory. Reserve fresh, unexamined test sources and rooms before any confirmatory CNN comparison, and explicitly exclude any pilot data used for method development.
