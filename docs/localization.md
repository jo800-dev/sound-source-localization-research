# Three-dimensional localization

The active implementation lives in `spatial.py`. Call `localize(audio, 16000)` on eight channels in the documented order. The output has observed delays, both predicted XYZ vectors and any error descriptions. The older `localization.py` is a separate 2D reference and is never used by the 3D pilot.

## Delay convention

Channels follow the [cube order](room_model.md). Pairs are the 28 combinations in lexicographic order, M1–M2, M1–M3, …, M7–M8. For a pair with i < j, positive delay means microphone j receives the wave later. For a candidate position **p** and microphones **m**, the near-field prediction in seconds is

\[
\tau_{ij}(\mathbf p) = (\|\mathbf p-\mathbf m_j\| - \|\mathbf p-\mathbf m_i\|)/343.
\]

The reverse triangle inequality bounds each absolute delay by the microphone separation divided by the speed of sound. At 16 kHz one sample lasts 62.5 μs.

| Pairs | Separation (m) | Maximum absolute delay (ms) | Equivalent samples at 16 kHz |
| --- | ---: | ---: | ---: |
| 12 edges | 0.8000 | 2.3324 | 37.318 |
| 12 face diagonals | 1.1314 | 3.2985 | 52.775 |
| 4 body diagonals | 1.3856 | 4.0398 | 64.636 |

The 28 ideal delays share microphones and have only seven independent arrival-time differences. Treat them as correlated measurements.

## GCC-PHAT

The implementation follows [Knapp and Carter (1976)](https://doi.org/10.1109/TASSP.1976.1162830) and the [SRP tutorial, sections 2.3–2.5](https://arxiv.org/html/2405.02991v1). For one stationary source, process a whole recording as one frame. Zero-pad each channel to at least twice the original length minus one to prevent wraparound of physically distinct lags. Divide the cross-spectrum `X_j * conj(X_i)` by its magnitude and suppress numerically empty bins. Preserve the sign of the inverse transform for SRP. Pick the largest **absolute** value for the pairwise delay, within the pair's delay bound rounded outwards. Clamp the outermost estimate to the continuous physical bound.

The pilot uses fourfold Fourier interpolation by zero-padding the PHAT spectrum before inversion. With an even FFT length, split the old Nyquist bin between its positive and negative frequencies. At 16 kHz this gives 15.625 μs between sampled lags. Interpolation reduces discretization error without adding independent measurements. The original Stage 1 `estimate_tdoas` keeps its integer-sample default. Use `estimate_tdoas(..., interpolation=4)` to reproduce the pilot features. For plotting, all 28 curves share a common axis spanning the longest baseline. Show the shorter physical intervals separately.

Only estimated waveform delays belong in future network features. Compute reference delays from the known simulator coordinates separately for diagnostic error calculations. The geometry bound is a shared physical prior in preprocessing, so the same estimator and settings must serve both CNNs.

## Baselines

**GCC-PHAT multilateration.** Pick 28 peaks, multiply the measured delays by 343 m/s and find the position minimizing the sum of squared range-difference residuals. This is the nonlinear least-squares approach discussed by [Lui, Chan and So (2009)](https://doi.org/10.1016/j.sigpro.2009.03.009). Use the best point on the global grid as the starting estimate, then solve in cylindrical coordinates with SciPy's bounded least-squares solver. Height and horizontal radius are bounded to the pilot volume. Angles can wrap continuously. Every pair has unit weight. A strong reflected peak can therefore bias the fit.

**Near-field SRP-PHAT.** Each trial position predicts 28 spherical-wave delays. Interpolate the signed GCC values linearly at those delays and add them, as in the [time-domain SRP formulation, equations 14–15](https://arxiv.org/html/2405.02991v1). Select the position with the highest sum. This preserves secondary peaks, so consistent weaker arrivals can outweigh isolated false maxima.

The shared coarse grid uses 14 radii (0.1 m steps), 360 azimuths (1° steps) and 29 heights (0.05 m steps). It contains 146,160 trial positions. SRP refines around the best location three times on 9 × 9 × 9 grids with the search half-width shrinking fourfold each time. Spatial resolution of the numerical search is not a guarantee of measurement accuracy. The search can follow a reflected peak.

## Interpretation

The 0.8 m cube spans all three axes and breaks the mirror symmetry across a flat array. At large radius the wavefront becomes flatter, so delays tend to constrain direction more strongly than range. A single narrowband phase measurement can be ambiguous for these spacings, even above about 214 Hz on the shortest edges. Broadband signals improve delay resolution. See the [SRP tutorial on interpolation and aliasing](https://doi.org/10.1186/s13636-024-00377-z). Comparing with future CNNs must disclose that the two classical estimators know the permitted source volume.

- A failed measurement or prediction is stored as `None` with reasons in `failures`. Silent, invalid or too-short channels preclude both estimates. A failed range fit does not suppress a valid SRP prediction. Nonfinite or out-of-region estimates and spatially separated numerical ties are flagged. The tie guard checks whether equally good grid points within 1e−12 in score differ by more than 10 cm. It is a numerical safeguard, not a confidence threshold. A valid result can still be grossly wrong under noise.
- For each method report the number of failures alongside the mean Euclidean distance of valid predictions. Compare on the common valid subset if failure patterns differ. Never replace failed predictions with the origin or the true position.

## Direct-path verification

Run `.venv/bin/python -m pytest -q -W error tests/test_spatial.py`. Independent reflection-free simulations place four broadband sources at off-grid points spanning all four quadrants and a range of heights. The checks enforce maximum errors of 0.2 sample for delays, 4 cm for multilateration and 8 cm for SRP on these examples. They also check exact analytical range differences, mirrored heights, failed estimates and channel order. These are diagnostic checks, not a target for the research hypothesis.
