# CPU benchmark and controls

The primary comparison uses held-out output error for the fixed 4-bit codec against the Dory v3 LUT-4 recipe. Each matrix has one vote. The test contains 480 synthetic matrices in 12 seed clusters. Every matrix was evaluated under 20 methods. The [full CSV](results/paired.csv) records 9,600 observations. The [summary](results/summary.json) groups them by role and target.

## Metrics and uncertainty

Write $E=W-\widehat W$. Weight NMSE is $\|E\|_F^2/\|W\|_F^2$. Held-out error is $\|X_{\rm test}E^T\|_F^2/\|X_{\rm test}W^T\|_F^2$. Both measure squared error divided by squared signal. The tables multiply the ratios by 100. A smaller value is better.

Each role uses 256 calibration vectors and 512 independent test vectors from one latent covariance per replicate. Holds across different tail regimes share those vectors. The encoder sees the weights. Covariance-aware arms see the calibration vectors. None use test vectors to fit gains, select modes or choose a gauge.

The pilot used seed prefix 410027. The reported run uses 414141. Within each cluster, average the paired differences across cases. Resample the 12 clusters with replacement 10,000 times using seed 451. The 2.5th and 97.5th percentiles provide descriptive intervals. They quantify seed variation under this generator. They are unadjusted for multiple comparisons and exclude model-selection uncertainty.

| Method | Payload bits per weight | Weight NMSE (%) | Held-out (%) |
|---|---:|---:|---:|
| RTN symmetric INT4 | 4.25 | 2.2398 | 2.2615 |
| NF4 | 4.25 | 1.2963 | 1.3076 |
| FP4 E2M1 | 4.25 | 1.4774 | 1.4898 |
| Signed H64 plus INT4 | 4.25 | 1.0289 | 1.0328 |
| Dory v3 LUT-4 | 4.25 | 0.8026 | 0.8066 |
| v4 LUT-4 | 4.25 | 0.6241 | 0.6266 |
| v4 mixed 4 | 4.25 | 0.5846 | 0.5861 |
| v3 recipe extended to 3 bits | 3.25 | 2.9809 | 2.9919 |
| v4 LUT-3 | 3.25 | 2.3497 | 2.3580 |
| v4 mixed 3 | 3.25 | 2.1922 | 2.2002 |
| v4 LUT-2 | 2.25 | 8.5978 | 8.6299 |

LUT-4 beat all five 4-bit baselines on each of the 480 cases for both metrics. Against v3 the mean held-out change was −0.1800 percentage points with a 95% interval of [−0.1810, −0.1791]. Mixed 4 beat v3 on 480 cases and fixed LUT-4 on 355. Its mean change against v3 was −0.2205 points [−0.2226, −0.2182].

LUT-3 beat the 3-bit extension in all 480 cases. It lost to 4-bit v3 in every case. Mixed 3 also exceeded the 4-bit v3 mean error. Strict improvement across bit rates is unsupported. A universal strict win cannot hold even at equal rate because the zero tensor can already have zero error.

## Distribution and calibration

`calibration.json` stores aggregates only. The source files below set the calibration statistics. They are unnecessary for replay.

| Source | SHA-256 | Use |
|---|---|---|
| `diagnostics.json` | `0fd7ce01772b581953795e9c778cb4c796d02181527fb135e22959267c2be7b9` | Mean Pearson kurtosis 5.5141226 over 231 projections and 8.2939125 over 62 input projections |
| `daughter_tomography_stats.json` | `1dab1fa2a50ff2f87e75b11160405c11c0be81c24d56c74c754a6e22276995c2` | EIM-1 Daughter, 16 attention matrices of shape 128 by 128, top singular energy fraction and rank for 90% energy |
| `codebook.json` | `7f481793466d243d7ee5142705a557f5a98bb76da62ebb9ec5419117604a25fc` | FP16 Gaussian levels in the v3 control |

For each seed and role the stress sweep starts with independent Gaussian weights. Above target 3 it adds four columns of concentrated noise and sparse signed impulses. A bisection fits the finite-sample central fourth moment divided by squared variance. Scale to RMS 0.02. Q, O and both expert cases have 128 rows. K and V have 64. All have 128 inputs.

The spectral control constructs 48 additional square matrices. Independent random orthogonal factors surround a diagonal spectrum. Set the first squared singular value to the measured energy fraction. Distribute the remaining energy uniformly within two bands so cumulative energy at the measured rank reaches 0.901. The top fraction and rank match per case. The other singular values are synthetic.

The spectral and tail controls fit different marginal statistics. Their joint distribution, activation spectra, routing probabilities and layer sensitivities are unmeasured for the seven deployment targets. Kurtosis 30, 100 and 300 are deliberate stress settings. The Gaussian control has sample kurtosis near 3.

| Target | Cases | Measured kurtosis | Mean top energy | v3 held (%) | LUT-4 held (%) | Mixed 4 held (%) |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 72 | 3.008 | 0.0347 | 0.8216 | 0.6229 | 0.6229 |
| Dory all | 72 | 5.514 | 0.0354 | 0.8156 | 0.6285 | 0.6282 |
| Dory input | 72 | 8.294 | 0.0370 | 0.8199 | 0.6289 | 0.6283 |
| 30 | 72 | 30.000 | 0.0444 | 0.8010 | 0.6241 | 0.6108 |
| 100 | 72 | 100.000 | 0.0648 | 0.8000 | 0.6319 | 0.5604 |
| 300 | 72 | 300.000 | 0.0932 | 0.7739 | 0.6240 | 0.4401 |
| Spectral controls | 48 | 3.032 | 0.0728 | 0.8176 | 0.6251 | 0.6250 |

The activation generator adds five latent factors to independent Gaussian noise and multiplies columns by lognormal scales. The routed control accepts only inputs where expert zero wins a four-way linear router. The shared control accepts every input. The weight generator is common across these two roles. This isolates the sampling effect without assuming real expert statistics.

## Baselines and controls

All main baselines share group size 64 and one FP16 scale. RTN rounds to signed levels −7 through 7 with absolute maximum divided by seven. The Hadamard control adds the same signs and normalized transform used by v3. [NF4](https://arxiv.org/abs/2305.14314) uses its 16 fixed levels and group absolute maximum. FP4 uses E2M1 finite magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. Duplicate zero does not change reconstruction.

The local v3 reference follows Dory `quantize.py` and `METHOD.md`. Apply column signs and normalized Sylvester H64, then the Gaussian lookup table with an RMS start, three least-squares updates and final nearest assignment. Round each gain to FP16. Ties choose the lower scalar. The 3-bit extension substitutes eight Gaussian levels.

This CPU comparison uses double arithmetic around the stored scales. The shared MT19937 signs use seed `20261227 + 23*rep + role_index`. Source Triton FP32 reduction order, PyTorch seed parity, pinned W8 matrices, BF16 rounding, token generation and released checkpoint bytes are outside the comparison. Different local SphereMap releases can use other recipes.

| Control | Held-out (%) | Interpretation |
|---|---:|---|
| Scalar null | 0.6548 | Both frames and two starts, 1 and 0.88, give four scalar candidates. LUT-4 wins 449 of 480. Candidate counts match, encoding work differs. |
| Only raw frame | 1.2314 | Scalar and polar without Hadamard lose to v3 on average. |
| Only signed H64 | 0.6694 | Raw candidates add value even when rotation alone is strong. |
| Covariance fit | 0.5870 | Rank the four candidates with each diagonal 64 by 64 block of the input second moment. |
| Shuffled covariance | 0.6641 | Permute both axes together. Spectrum and candidate count stay fixed. Correct covariance wins 480 cases. |
| Always smooth | 0.6331 | A stand-alone diagonal wrapper plus covariance scoring can hurt. |
| Shuffled scales | 0.8290 | Permute the exponent vector and transport the covariance consistently. Always smoothing wins 389 cases against this control. |
| Guarded smoothing | 0.5726 | Choose the wrapper only if it reduces full calibration error. Pays for one int8 exponent per column. |
| Schur feedback | 0.6530 | Trailing solve with ridge 0.0001. Each tile restarts the default signs, so this comparison also changes the sign schedule. |

Both wrapper arms and their scale control average 4.33125 bits per weight across shapes. The guard chose the nonidentity candidate 89 times, improved 82 held-out results and worsened seven. The other 391 cases kept the plain covariance fit. The average change against that fit was −0.0144 points [−0.0163, −0.0124]. The Schur method stays optional because its average error exceeded ordinary LUT-4.

The CSV fraction field records polar selection for fixed rates, the share of reallocated pairs for mixed rates and the wrapper selection indicator for the guard. Polar codes won 77.36% of LUT-4 groups. Mixed 4 reallocated 4.85% of pairs. The 24-byte file header, external model metadata and shared lookup constants are outside the payload measure.

## Nonlinear and geometry controls

The [block experiment](results/blocks.json) uses 12 independent 128-token inputs. Four query heads share two KV heads of width 32 with half-split RoPE and causal softmax. A second block uses four routed SwiGLU experts and one shared expert. Its full-precision router is fixed across methods. Every fourth case repeats the tail schedule of 3, 5.514, 30 and 300 with fresh weights.

| Method | GQA output error (%) | Expert output error (%) |
|---|---:|---:|
| v3 | 2.7730 | 2.4326 |
| LUT-4 | 2.0937 | 1.8427 |
| Mixed 4 | 1.9465 | 1.7235 |
| LUT-3 | 7.8874 | 6.9426 |
| Mixed 3 | 7.0389 | 6.5241 |

The legal dyadic Q/K and V/O transformation changed no FP64 attention output on these fixtures. The [phase test](results/phase.json) isolates the angular offsets at unit scale on twelve samples of 32,768 Gaussian pairs. The LUT-4 per-coordinate squared errors were 0.00791290 for the gyroid phase and 0.00791081 for its permutation. The paired interval includes zero. LUT-2 has identical phases in both shells.
