# B1: when is keeping the tail worth two bits?

At the pruned arm's total storage budget, keeping every expert wins on all
five uniform-routing seeds and loses on every dead- and near-dead-tail seed.
On specialist switches it wins against each pruned arm on three of five seeds.
The distinction matters: recovering a token whose experts were discarded does
not guarantee lower error across the whole layer. This is a synthetic top-2
routed layer (32 experts, 16 outputs, 32 inputs), not a task-accuracy result.

## What the decoder stores

| Arms | Experts x bits/weight | Codec | Weight bits | Scale bits | Bitmap bits | Total bits |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| A / B / B_EF | 16 x 4 | RTN / trellis / trellis + EF | 32,768 | 4,096 | 32 | 36,896 |
| C / D_noEF / D | 32 x 2 | RTN / trellis / trellis + EF | 32,768 | 8,192 | 0 | 40,960 |
| D_totmatched | 32 x 2 | trellis + EF, pair scales | 32,768 | 4,096 | 0 | 36,864 |

Every loss uses weights decoded from bytes, including scales and, where
applicable, the expert bitmap. The trellis uses the asymmetric switched
Had.16.3 transform and Feistel emissions. ActGram-EF uses calibration
activations in the **encoder only**; it adds zero stored inference parameters.
`B_EF` versus B and D versus `D_noEF` isolate that encoder change. Only
`D_totmatched` fits the pruned arms' **total** budget: one uint16 scale per
adjacent pair of output rows saves 4,096 bits versus D and leaves 32 bits
unused versus A. These are clean-room conventions, not external codec
compatibility claims.

## Held-out error

Test SQNR in dB, mean (sample SD) over seeds 101, 211, 307, 401 and 503.
`rho` is the mean of each seed's tail/kept signal-energy ratio, not the
fraction of tokens routed to the tail.

| Regime | rho | A | B | B_EF | C | D_noEF | D | D_totmatched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zipf 0.0 | .9549 | 2.97 (.27) | 3.02 (.31) | 3.05 (.31) | 4.32 (.23) | 6.00 (.44) | 7.50 (.44) | 6.70 (.32) |
| Zipf 0.7 | .4376 | 4.97 (.71) | 5.00 (.73) | 5.07 (.72) | 4.50 (.46) | 5.89 (.54) | 7.75 (.33) | 6.99 (.33) |
| Zipf 1.1 | .2279 | 6.81 (.77) | 7.01 (.86) | 7.15 (.87) | 4.37 (.25) | 5.71 (.62) | 8.05 (.36) | 7.40 (.46) |
| Zipf 1.5 | .1332 | 8.50 (.76) | 8.73 (.87) | 9.00 (.94) | 4.37 (.25) | 5.84 (.75) | 8.55 (.63) | 7.79 (.44) |
| Zipf 2.0 | .0407 | 11.79 (.87) | 12.48 (1.07) | 13.22 (1.16) | 4.55 (.40) | 5.88 (.95) | 9.59 (1.01) | 8.73 (.87) |
| Zipf 3.0 | .0019 | 15.12 (.76) | 16.70 (.71) | 19.53 (1.51) | 4.51 (.22) | 5.89 (1.24) | 9.81 (.64) | 9.14 (.56) |
| Switch | .2112 | 7.26 (1.24) | 7.48 (1.38) | 7.65 (1.41) | 4.39 (.23) | 5.91 (.78) | 8.41 (.62) | 7.61 (.50) |
| Dead | 0 | 15.55 (.37) | 17.01 (.32) | 19.26 (.41) | 4.44 (.42) | 5.84 (.49) | 9.62 (.57) | 8.83 (.49) |
| Near-dead | .0106 | 14.13 (.23) | 15.09 (.29) | 15.71 (.30) | 4.28 (.22) | 6.15 (.42) | 7.81 (.43) | 7.06 (.36) |

Calibration selects the 16 kept experts. Held-out switch routes draw from
their actual complement, not a fixed range of expert IDs: all 91 switch
tokens had zero kept gate mass. A, B and B_EF returned zero on all 91, so
their error energy equalled the nonzero signal energy (0 dB). The dead
regime had **no tail routes**; zero net tail energy alone would not show that.

| Switch decile, mean SQNR (dB) | A | B | B_EF | C | D_noEF | D | D_totmatched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Worst 10% ranked within each arm | 0 | 0 | 0 | 1.365 | 1.780 | 1.780 | 1.379 |
| Same tokens and weights as A's worst 10% | 0 | 0 | 0 | 4.127 | 5.435 | 5.435 | 5.485 |

Each seed contributes exactly a decile of its switch-token mass, including a
fractional boundary token. All switch tokens tie under A's error/signal
ranking, so its common cohort follows token order. `one_minus_nmse` is
`1 - error_energy/signal_energy`; it is not the fraction of nonzero outputs.

## Crossover

The rational witnesses `alpha_hi=1/16` and `alpha_lo=1/10` or `1/4` give
`rho*=(alpha_lo-alpha_hi)/(1-alpha_lo)` exactly `1/24` or `1/4`. Below the
threshold prune wins, at it the losses tie, and above it full wins in the
cross-term-free model. These witnesses are not fitted rates.

| D against | Measured D wins / 45 | Same-split nominal winner correct | Calibrated winner correct | Exact gap reproduced | One-sided certified | Two-sided certified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 21 | 45 | 41 | 45 | 7 | 2 |
| B | 19 | 45 | 41 | 45 | 9 | 3 |
| B_EF | 19 | 45 | 41 | 45 | 10 | 4 |

Including both observed residual cross terms explains 135/135 loss gaps;
that is an accounting check, not a prediction. Transferring calibration
rates and supplying test `rho` picks 123/135 winners. The one-sided bound
certifies 26 wins **conditional on observed D loss**. Only 9 survive allowing
both cross terms their worst signs simultaneously. The latter requires
`EP + QK - DK - DP > 2 sqrt(EP QK) + 2 sqrt(DK DP)`, checked with strict
integer comparisons. Neither bound is necessary for D to win.

**Where is the crossing?** Freeze the Zipf 1.1 calibration keep set and all
seven packed codecs. Predict from calibration rates alone, then vary the
mixture of two independent held-out 128-token pools, uniformly routed within
the kept and discarded sets respectively. Reweight whole pools at tail mass
`j/128` from 0 to 1; the resulting `rho=EP/EK` grid is not evenly spaced.
All 60 seed/arm pairs exhibit a measured crossing, but only **6/60**
predictions fall in the interval between adjacent grid points that bracket
it (5 against C, 1 against D_noEF, none against D or D_totmatched).

| Seed, A vs D | Calibration rho* | Measured rho bracket | Exact mixture crossing, rounded |
| ---: | ---: | --- | ---: |
| 101 | .08629 | [.18575, .19686] | .18654 |
| 211 | .09516 | [.18765, .19805] | .19150 |
| 307 | .09489 | [.24350, .25611] | .25487 |
| 401 | .06802 | [.16569, .17560] | .17506 |
| 503 | .06975 | [.16867, .18082] | .17363 |

The calibration prediction is low on all five A/D seeds. Each sweep token
has either head or tail routes, never both, so an omitted head/tail cross
term cannot explain these misses. A rate measured under one routing mixture
need not describe another. `b1_results.json` contains exact fractional
predictions and brackets for every pair, endpoint loss integers, the grid,
and packed-model digests alongside the nine-regime per-seed metrics.

## Reproduction

Run `python3 -I -B verify_b1_crossover.py`. On Python 3.14.8, `-I -B`,
`-I -O -B`, and `-I -B -W error` each exited 0 with **0 stderr bytes**.
Stdout was byte-identical (965 bytes, SHA-256
`2f145f5eca5ae6431c63fb0259c8a3a58e40953e68a448910c9385cf64efcb77`);
the JSON was byte-identical (400,298 bytes, SHA-256
`fb31d07817b8650b6bd5a8521d36057c4352afcfbb958a2fddb167e986031f3a`).
The 200 MiB RSS guard remains active; `--report-rss` opts into the
process-specific measurement. All six negative controls rejected their mutation,
including a valid but symmetric Walsh matrix, a repeated activation under a
fresh ID, and an inverted winner on the measured dead route.

The Lean clean build had zero warnings. The inventory prints all 142 public
theorems once: 42 use no axioms, 35 use only `propext`, 2 use only
`Quot.sound`, and 63 use both. Both fresh kernel checks exited 0. The five
packed permutation vectors agree with Python; the two Lean round-trip
theorems cover every 32-bit input, not just those five vectors.
