# Stage 2 · Room acoustics and noise

The latest request supersedes the planar pilot. Eight omnidirectional microphones form a cube. Target coordinates are three-dimensional. Side length retains the earlier 0.8 m spacing and the cube centre retains the 1.5 m height. Room and source ranges, decay conditions and noise are provisional controls.

## Geometry and coverage

Horizontal coordinates use the array centre as origin. Height is measured from the floor. The lower and upper rings follow the same counterclockwise order viewed from above. All values are in metres.

| Lower mic | Upper mic | x | y | lower z | upper z |
| --- | --- | ---: | ---: | ---: | ---: |
| M1 | M5 | −0.4 | −0.4 | 1.1 | 1.9 |
| M2 | M6 | +0.4 | −0.4 | 1.1 | 1.9 |
| M3 | M7 | +0.4 | +0.4 | 1.1 | 1.9 |
| M4 | M8 | −0.4 | +0.4 | 1.1 | 1.9 |

Each source is one stationary emitter. For every new example, draw horizontal angle uniformly over one turn, squared horizontal radius uniformly from 0.8² to 2.1² m² and height uniformly from 0.7 to 2.1 m. This is volume-uniform in a cylindrical shell, preserving the specified horizontal annulus. Equal radial increments do not have equal volume. The minimum separation from a microphone is about 0.234 m. The cube resolves above/below ambiguity. See [3D baselines](localization.md) for limitations.

`sample_room` independently samples length, width and height uniformly over 5.5–8.0, 5.5–7.0 and 2.7–3.6 m by default. Even the smallest room gives 0.65 m horizontal wall clearance for the entire annulus, avoiding direction-dependent rejection. Custom ranges must allow at least 0.5 m clearance to every boundary. Adding (length/2, width/2, 0) to both microphone and source coordinates converts to Pyroomacoustics' corner origin while preserving separations.

These are meeting-room-scale examples. [Eaton et al., Table I, ACE Challenge](https://www.commsp.ee.ic.ac.uk/~sap/uploads/publications/Eaton2016.pdf#page=4) report a 6.61 × 5.11 × 2.95 m meeting room with mean broadband decay time 0.437 s and a lecture room with 0.638 s. The 0.40 and 0.60 s pilot targets explore related decay times, while 0.20 s provides a lower-reflection comparison. The uniform ranges deliberately cover the apparatus and do not estimate a population distribution of real rooms.

## Reflections and their measurement

The simulator uses [Pyroomacoustics ShoeBox](https://pyroomacoustics.readthedocs.io/en/stable/pyroomacoustics.room.html) and the [image method of Allen and Berkley](https://jontalle.web.engr.illinois.edu/Public/Allen-pdf/AllenBerkley79.pdf). Reflections are specular with a common, frequency-independent energy absorption on all six surfaces. The speed of sound is fixed at 343 m/s. The model omits scattering, furniture, occlusion, atmospheric absorption and microphone mismatch. The installed library applies its default 10 Hz RIR high-pass filter. The shared 81-tap fractional-delay filter contributes a common delay of 40 samples, which cancels in time differences.

**Absorption.** With volume V, total boundary area S, sound speed c and desired decay time T, the [Eyring approximation](https://physics.byu.edu/docs/publication/2040#page=1) gives a starting estimate of logarithmic energy loss per reflection.

\[
q=\frac{24\ln(10)V}{cST},\qquad \alpha_0=1-\exp(-q).
\]

The ideal diffuse-field approximation can differ from the simulated specular field. For each room, simulate one reference source at (1.4, 0.6, 1.5) m at 16 kHz, then take the median valid decay estimate M across the array. Require at least six measurable channels. Use one correction, α = 1 − exp(−qM/T), since increasing loss shortens the decay. Freeze this absorption for every recording in that room. The reference source is fixed independently of all experiment clips and source locations. The calibration uses no localization results. Measured decays can still differ by position, channel and sampling rate.

**Reflection order.** Unfold a ray into a straight line through reflected copies of the room. Along dimension i of length Lᵢ the ray crosses at most |Δᵢ|/Lᵢ + 1 boundaries. Summing the three bounds and applying Cauchy–Schwarz gives the conservative order for paths up to length cT.

\[
N=\left\lceil cT\sqrt{L_x^{-2}+L_y^{-2}+L_z^{-2}}+3\right\rceil.
\]

Higher orders grow rapidly in cost. The implementation rejects orders above 150 as a resource guard. Each synchronized room impulse response (RIR) uses a common 0.70 s window with right padding or truncation. This retains the pilot decay fitting interval and prevents source-dependent recording lengths. For longer decays, revisit both the common window and the order guard.

**Achieved RT60.** For each noiseless channel, compute the [Schroeder backward energy integral](https://www.ee.columbia.edu/~dpwe/papers/Schro65-reverb.pdf) of the RIR. Fit a least-squares line to its normalized energy in dB over [−5 to −25 dB](https://pmc.ncbi.nlm.nih.gov/articles/PMC6375510/). If the slope is b dB/s, the T20 estimate of the 60 dB decay time is −60/b seconds. These are broadband simulated decay estimates, with no claim of a standards-certified measurement. Report a missing estimate if the decay never reaches −25 dB, lacks positive energy or a negative slope, or provides fewer than three fit samples or less than 17 dB of actual fit coverage. That last rule is a pilot quality check. Near a microphone, a dominant direct arrival can jump across a large part of the fitting interval in one step. Retain the recording and the other channels. Track missing estimates when comparing distances.

## Signal and noise model

`render` performs full linear FFT convolution of the same mono signal with each of the eight aligned RIRs. A 5 s source at 16 kHz produces 80,000 + 11,200 − 1 = 91,199 samples per channel. The simulator applies no channel-specific normalization or alignment.

`add_noise` provides an additive, independent white Gaussian sensor-noise control. One gain is applied to the entire noise array. Let P denote the mean square across all channels and samples including the reverberant tail. For a clean multichannel signal s, simulated noise n and requested SNR D in dB, the mixture is

\[
y=s+n\sqrt{P(s)/P(n)}\,10^{-D/20}.
\]

The mixer recalculates the achieved SNR as 10 log₁₀[P(s)/P(y−s)]. The generator uses one protective gain across all eight channels of a recording. It checks SNR again on the decoded 24-bit FLAC recordings and stores that value. This describes added noise across the whole array. Individual channels may have different SNRs because distance affects signal level. ESC-50 source clips may themselves contain recorded ambience or reverberation, which propagate through the simulated room along with the event. Neither this SNR nor the RIR measurement removes those original conditions.

The pilot compares no added noise (`"clean"` in TOML, `None` in Python), 20 dB and 5 dB. The latter two inject 1% and about 31.6% of the clean array power. They test mild and substantial interference while signal power still exceeds noise power. Each position has one noise draw and one room response. RT and SNR are assigned by shuffled blocks of the full factorial within each partition. The same audio clip appears at another position. The conditions have different samples and positions, so their trends are descriptive. Only the comparison between future model arms is exactly paired.

Independent sensor noise does not reproduce spatially correlated background sources. A future noise model can supply a callable `kind(rng, shape)` to `add_noise` that returns a finite, non-silent array of the requested shape. Preserve the same array-wide scaling convention and record the model and seed.

## Independent physical checks

For the four room shapes in the pilot configuration, use position seeds 0, 1 and 2 in every room at each target. This separate check covered 36 RIR arrays. The maximum local peak offset from geometric arrival plus common filter delay was 0.499 sample across the 288 channels, searching ±10 samples around each expected direct path. Every channel had a usable decay fit.

| Target (s) | Absorption range | Orders | Median across positions and shapes of channel medians (s) |
| ---: | ---: | ---: | ---: |
| 0.20 | 0.529–0.554 | 29–32 | 0.1996 |
| 0.40 | 0.312–0.335 | 54–61 | 0.4025 |
| 0.60 | 0.219–0.235 | 79–89 | 0.6188 |

The main simulation rechecks analytical timing within one sample. Localizing the recordings uses only audio and common geometry. One Pyroomacoustics RIR worker thread per process keeps summation order stable. Parallel workers receive independent assigned seeds. Hardware and library changes can still affect floating point output.
