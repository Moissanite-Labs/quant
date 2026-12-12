# Where the E15 loss comes from

All interventions use only the 32 validation windows. Start with the 36.90742 PPL teacher. Replace one family of matrices across all layers, or all seven families in one depth range, by the exact stored E15 G codes and steps. Let each model propagate its own hidden state. The reference KL against itself is zero. [Per-window observations](results/validation) · [Decomposition](results/attribution.json)

| Intervention | PPL | ΔPPL | ΔNLL, nats | ΔKL, nats |
|---|---:|---:|---:|---:|
| q | 37.936798 | +1.029381 | +0.027509 | 0.031168 |
| k | 38.144068 | +1.236652 | +0.032958 | 0.034401 |
| v | 41.079058 | +4.171642 | +0.107086 | 0.112600 |
| o | 39.491547 | +2.584131 | +0.067674 | 0.073338 |
| gate | 46.430352 | +9.522935 | +0.229541 | 0.213608 |
| up | 51.161831 | +14.254414 | +0.326581 | 0.340770 |
| down | 57.601939 | +20.694522 | +0.445144 | 0.441038 |
| 0–3 | 50.095523 | +13.188107 | +0.305519 | 0.311757 |
| 4–25 | 88.339809 | +51.432393 | +0.872778 | 0.883815 |
| 26–29 | 51.498819 | +14.591403 | +0.333146 | 0.310401 |
| All 210 | 170.972048 | +134.064632 | +1.533088 | 1.528503 |

## A quantitative obstruction

A validation PPL of 55 allows $\log(55/36.90742)=0.39892$ extra nats per label. **Down projections alone add 0.44514 nats.** The three feedforward families account for 79.83% of the sum of isolated KL increments. The first and last four layers contribute similar isolated KL despite being separated by 22 middle layers. Raw activation MSE ranks differently since inputs and output units differ by matrix.

Let $\delta_j$ denote the mean NLL increase for group $j$ and let $I$ be the mean over windows of the joint increase minus the sum of the isolated increases. Then

$$
\frac{P_{all}}{P_{fp}}=\exp\left(\sum_j\delta_j\right)\exp(I).
$$

The empirical result depends strongly on the partition. For projection families, $1.533088=1.236493+0.296595$ nats. The joint penalty is **1.3453×** the product of isolated ratios. A paired 95% interval for the interaction is [0.1992, 0.3927] nats. The KL analogue is $1.528503=1.246922+0.281581$. Grouping by the three depth bands leaves only 0.02164 nats of interaction, interval [−0.0511, 0.0857]. This identity measures net nonadditivity for each partition. It cannot uniquely assign higher-order effects to layer pairs.

## Why a larger radius is insufficient

At stored steps, unbounded E8 cells account for 91.2052% of nearest weight SSE. Missing directions cost 8.5370%, clipping beyond the complete radius costs 0.2578%. See [the exact nested search](GEOMETRY.md). These terms describe weights. Even the nearest unbounded lattice gives **2.1551** validation output MSE at those steps without feedback. The stored E15 residual is **0.1722**. Negative cross terms from feedback matter far more in this metric. This explains why changing a few large columns after fitting can worsen the model.

| Controlled change | Validation PPL | Interpretation |
|---|---:|---|
| E15 G → E15 P | 170.97 → 2,777.62 | Removing feedback while retaining a two-step fit loses accuracy. |
| E15 G → E15 D | 170.97 → 245.31 | Initial row RMS steps lose accuracy at the same byte count. |
| Right → both axes, E15 G | 170.97 → 237.13 | Additional output rotation hurts. |
| Replace energetic columns | 170.97 → 316.51 | Replacing about 1% raises MSE from 0.1722 to 0.2127. |
| Joint residual, equal budget | 170.97 → 141.46 | Conditional improvement ranking and a joint solve recover some loss. |
| Shifted row → half → groups 64 → 32 | 108.68 → 99.73 → 99.18 → 90.85 | Finer scales help unevenly. |
| 8 → 64 decision width, one pass | 99.39 → 163.15 | Simultaneous octets forfeit feedback within a 64-column block. |
| One pass → second sweep, group 64 | 99.39 → 99.18 | Small improvement after the first scale solve. |
| Fixed ridge → bounded condition number | 99.18 → 95.36 | Matrix-specific conditioning helps the untuned fit. |
| Teacher KL at group 64 | 99.18 → 82.02 | Activation MSE increases from 0.12248 to 0.13649. |
| Teacher KL at group 32 | 90.85 → 125.28 or 76.06 | The smaller update stabilizes calibration. |

The ridge comparison and distillation experiments are separate. The final distillation base used the common fixed ridge. The condition experiment had the lowest teacher-input MSE among the shifted group-64 variants. The ordering by PPL favors end-to-end calibration. The results support a mechanism of coarse cell error, feedback cancellation and nonlinear interaction. They do not establish a universal rate-distortion bound or a direct conversion from MSE to PPL.
