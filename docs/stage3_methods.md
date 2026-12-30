# Stage 3 methods and reproducibility

The researcher's Stage 3 brief extends the two original specifications to XYZ, the fixed cube, five groups and seven budgets. [Results](stage3_report.md) and [the proposed protocol](stage3_protocol.md) separate observations from decisions that still need review.

## What a prediction uses

The eight channels retain their recorded order. The cube centre is $o=(0,0,1.5)$ m. Horizontal coordinates use the room's centre as origin and Z uses the floor. Rows 1–4 run around the lower square starting at $(-0.4,-0.4,1.1)$, then increasing X, then Y, then decreasing X. Rows 5–8 repeat at Z = 1.9 m. Every stored time difference in seconds is arrival at j minus arrival at i for $i<j$, in lexicographic order.

Each full eight-channel 16 kHz recording provides two inputs. The time envelope preserves relative loudness and transients. The 28 measured GCC-PHAT peak delays preserve the fine timing that envelope averaging discards. The shared Stage 2 search already bounds lags by known spacing and sound speed. All arms share this physical prior. The comparison measures the incremental effect of training penalties.

| Operation | Output excluding batch | Learned parameters |
|---|---|---:|
| Read simultaneous audio | 8 × 91,199 | 0 |
| Append one zero, take RMS over 570 samples and divide by whole-recording RMS | 8 × 160 | 0 |
| log(1 + RMS), Conv1d 8 → 16, width 5, stride 2, padding 2, SiLU | 16 × 80 | 656 |
| Conv1d 16 → 16, width 3, stride 2, padding 1, SiLU | 16 × 40 | 784 |
| Mean over time | 16 | 0 |
| Concatenate all delays scaled by $343/0.8$ per second | 44 | 0 |
| Linear 44 → 64, SiLU | 64 | 2,880 |
| Linear 64 → 64, SiLU | 64 | 4,160 |
| Linear 64 → 3 and add $o$ | 3 metres | 195 |
| **Total** | | **8,675** |

The RMS interval is 35.625 ms. One second-layer activation spans nine input frames, about 321 ms. Time pooling makes an event's absolute start time less informative. A fixed, parameter-free front end is cached for speed. It uses no fitted population statistics. The CNN learns temporal and spatial filters on the envelopes. It does not learn sample-level phase filters. The second input comes from the full waveforms, independently of the network. The code checks that the full-waveform and cached prediction paths agree. There is no learned normalization, batch normalization, dropout or post-hoc projection into the permitted volume. Regularization uses a small parameter count, AdamW weight decay and early stopping.

The supervised term is smooth L1 applied to the **radial 3D error**, with transition at 0.08 m. For radial error $r$ and transition $b$ it equals $r^2/(2b)$ when $r<b$ and $r-b/2$ otherwise. This limits the effect of very large misses. The evaluation metric always uses the unsmoothed mean of individual 3D distances. The same supervised term is used by all five groups.

## Physical constraints

For a prediction $\hat p$ define $d_i^2=\max(\Vert \hat p-m_i\Vert^2,0.05^2)$ in square metres. The floor avoids a singularity near a sensor. All observation-side quantities below are frozen functions of the recording. Only the prediction path needs gradients. The level losses use smooth L1 with transition 1 on residuals divided by 3 dB, averaged over the 28 correlated pairs and then recordings. A 3 dB step is roughly a factor of two in power. The scale is a robustness choice. Each recording remains one example.

### E1 · Inverse-square attenuation

The [inverse-square relation for an ideal source](https://dbauer.physics.ucla.edu/5b/21-sound-intensity/) follows by spreading fixed acoustic power over the area $4\pi d^2$. Under common acoustic impedance and gain, mean-square direct pressure is proportional to intensity. The measured microphone signal includes reflections. Using its total power as pure direct intensity attenuates inter-channel contrasts. Across the development data the measured dB contrast had a through-origin slope of 0.523 against the free-field prediction.

The energy estimate subtracts the channel's final 100 ms mean-square noise estimate from its DC-removed power with a floor of 2% of the uncorrected power. This uses the common recording tail after the five-second source ends. Residual reverberation can bias the estimate. It assumes stationary background noise and matched sensor gains, as in the simulation. Normalize corrected powers by their microphone mean to obtain $v_i$. The model $I_i=A/d_i^2+B$ allows a shared nonnegative diffuse background. Put $u_i=d_i^{-2}/\operatorname{mean}_k d_k^{-2}$. The normalized model is $w_i=1+a(u_i-1)$. The least-squares direct fraction per recording is

$$a=\operatorname{clip}_{[0,1]}\frac{\sum_i(v_i-1)(u_i-1)}{\max(10^{-6},\sum_i(u_i-1)^2)}.$$

Compare $10\log_{10}(w_i/w_j)$ with $10\log_{10}(v_i/v_j)$. At $a=1$ the predicted ratio is exactly $(d_j/d_i)^2$. Profiling the diffuse term makes this a modified inverse-square model and weakens range identification. A fitted zero fraction can yield no energy gradient at implausible positions. The supervised term stays active. Do not treat the fitted fraction as a measured DRR. Real arrays need independent gain calibration.

### E2 · Recording-only direct-to-reverberant ratio

[Schwarz and Kellermann](https://arxiv.org/abs/1502.03784) describe estimating coherent versus diffuse energy from spatial coherence. Here we use a separate eight-channel broadband approximation. Coherent energy is a proxy for direct energy. Early echoes can also be coherent, diffuse noise need not be uncorrelated, and a colored source can create correlation ambiguity.

1. Infer robust relative arrivals from the 28 measured delays by taking the median over two-edge paths between sensors, then subtract the array mean through column averaging. Advance each spectrum by its measured offset.
2. Apply a common spectral weighting over 0.5–6.5 kHz. Smooth the array power over 100 Hz, reduce the weight of bins near the estimated white noise floor and limit spectral peaks. The covariance diagonal subtracts the filtered noise estimate. The minimum spacing is 0.8 m. In a diffuse isotropic field the coherence magnitude is bounded by $c/(2\pi f d)$, at most about 0.137 in this band. Actual shoebox reflections can violate the diffuse assumption.
3. Suppose aligned channels satisfy $x_i=a_i s+r_i$ with a common direct waveform and weakly correlated residuals. Off-diagonal normalized covariances then approximate $\rho_{ij}=\sqrt{q_i q_j}$, where $q_i$ is each channel's direct fraction. Fit $\log \rho_{ij}\approx b_i+b_j$ with four robust weighted least-squares iterations, downweighting weak or negative correlations. Set $q_i=\operatorname{clip}(\exp(2b_i),0.01,0.97)$. Use $D_i=10\log_{10}[q_i/(1-q_i)]$.
4. If diffuse power is nearly constant, $D_i-D_j\approx20\log_{10}(d_j/d_i)$. Compare these pair differences. Multiply the recording's loss by the square of a quality score in [0,1] combining covariance fit, unclipped channels, effective bandwidth and measured-lag agreement. All recordings retain their supervised weight. The quality score is heuristic, not a probability.

The separate diagnostic estimates a simulator reference by comparing energy within ±2.5 ms of each impulse response's largest absolute peak with energy in the remainder. This assumes the strongest peak marks the direct arrival, which can fail when reflections overlap. We also check ±1 ms. Window definitions affect which reflections count as direct, as illustrated by [this DRR window analysis](https://re.public.polimi.it/retrieve/5f3e3c8b-d54b-408e-a0c3-3e800badab75/icassp_sparse_sph-3.pdf#page=4). The reference is broadband. Neither it nor the simulated impulse response is used by a training arm. In the development set, the reference and the recording-only estimate differ by 0.87 dB per channel and 1.22 dB per pair on average. The association between pair contrasts is 0.849. The lowest-confidence cases need caution. [Diagnostic tables](../runs/stage3/physics/validation.csv) include all nine noise and decay combinations.

E1 and E2 share a distance signature, predicted distances, microphones and source. Across the 1,200 recordings the raw energy and DRR contrasts correlate at 0.673. Their raw residuals relative to ideal geometry correlate at 0.064. These descriptive correlations do not establish independence. E1 estimates a nuisance background from total power, whereas E2 uses delay-aligned covariance. E4 tests the joint penalty. The five groups cannot identify every two-way interaction.

### E3 · Rotational equivariance

[Wang et al.](https://arxiv.org/abs/2101.02919) study channel swapping for spatial sound. [Diaz-Guerra et al.](https://arxiv.org/abs/2203.16940) study rotationally equivariant localization. Our implementation uses a consistency penalty on a Cartesian regressor. For a proper signed permutation matrix $R$, let $\pi(i)$ be the old sensor at $o+R^\top(m_i-o)$. The actively rotated waveforms satisfy $x'_i=x_{\pi(i)}$. The new lag is the old lag for $(\pi(i),\pi(j))$ with a minus sign when the pair order reverses. The rotated position is $o+R(p-o)$. The same operation applies to the RMS channels. It commutes with common-gain normalization and temporal framing.

Every proper cube permutation is tested against both analytical arrival times and re-estimated GCC peaks from reordered waveforms. Only 90°, 180° and 270° yaw are sampled, once per minibatch. Other rotations can move emitters outside the allowed height or horizontal annulus. A permutation rotates the entire field, reflections included. It does not simulate moving a source while leaving the room fixed.

The penalty is the mean norm of $f(RX)-[o+R(f(X)-o)]$ in metres. Gradients flow through both predictions. A constant prediction at the centre can achieve zero consistency loss, so supervised position loss is essential. The supplementary control A averages the original and rotated supervised position losses using a rotated copy of the same label. It has the same two forward passes as E3 and no consistency penalty. It is outside the five main groups.

### E4 · Combination and scale

Each training step sums the position term and the active terms with coefficients 0.20 m for E1, 0.05 m for E2 and 0.03 for E3. These are starting values for review. E4 uses all three unchanged. A preliminary control at 60 and 1,200 labels measured the relative gradient norms on fitting rows. At initialization these weights give approximate energy, DRR and rotation gradient sizes of 6–8%, 17–18% and 14–17% of the supervised norm. This keeps supervision dominant at initialization. Norms evolve during fitting and the sum can contain reinforcing or opposing directions. See the [gradient observations](../runs/stage3/checks/gradients.csv). There was no search over test accuracy.

## Isolation and recovery

One CPU thread per worker, independent processes, deterministic PyTorch algorithms, and fresh seeded model factories are used. Seeds derive from repeat, budget and fold, excluding arm identity. Initialization runs inside a private RNG scope. Batches and rotations each use independent per-epoch generators. Replaying an epoch requires only its index and the trial identity. Every trial creates a new model, AdamW optimizer and cosine scheduler. No running batch statistics exist. The exact same batch order is checked for every common epoch. Different early stopping times are possible.

The initial weight digest, IDs, code and input fingerprints, hyperparameters and execution path form part of each run's identity. A filesystem lock prevents concurrent writers. Epoch snapshots include optimizer and scheduler state, last and best weights and full history. Writes are atomic. An interruption within an epoch may repeat that epoch from the last committed state. A completed run is skipped after verification. An incompatible checkpoint is rejected. The approach follows the [PyTorch checkpoint guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). Use only trusted local files. Exact reproduction on other platforms or releases is not guaranteed.

The implementation checks gradients numerically, paired batch hashes, nonaliasing of model and optimizer tensors, bitwise equality with zero coefficients, input order, nested budgets, missing trial detection and replay of interrupted runs. Raw audio is never cut into separately labeled examples. Data were screened by upload ID, file hashes and exact active half-second source windows at a 100 ms hop. Edited copies with changed timing can remain undetected.
