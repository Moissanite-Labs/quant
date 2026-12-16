# Locked accuracy results

The FP32 and compressed rows use the same 4,064 labels per split. All compressed rows cover all 210 matrices. Wins count strictly lower mean negative log likelihood in 32 paired windows. Equal models tie. The [CSV](results/accuracy.csv) contains full precision, [all pairings](results/paired.json) include ties and interval endpoints, and the [registration](registration.json) records the decision rule.

## Storage

Bytes include all rank, sign, shift, scale, padding, minimum and index bytes. Total includes the shared FP32 table and normalization parameters. See [wire definitions](METHODS.md).

| Stream | Code and sign B | Scale and minimum B | Linear B | Total B | bpw |
|---|---:|---:|---:|---:|---:|
| fp32 | 424,673,280 | 0 | 424,673,280 | 538,060,032 | 32.0 |
| e15zero_r128G | 24,883,200 | 622,080 | 25,505,280 | 138,892,032 | 1.921875 |
| p-half | 26,542,080 | 622,080 | 27,164,160 | 140,550,912 | 2.046875 |
| p64 | 26,542,080 | 3,317,760 | 29,859,840 | 143,246,592 | 2.25 |
| p-tuned-64 | 26,542,080 | 3,317,760 | 29,859,840 | 143,246,592 | 2.25 |
| p32 | 26,542,080 | 6,635,520 | 33,177,600 | 146,564,352 | 2.5 |
| p-small-32 | 26,542,080 | 6,635,520 | 33,177,600 | 146,564,352 | 2.5 |
| mix15_r128P | 24,883,200 | 622,080 | 25,505,280 | 138,892,032 | 1.921875 |
| mix15_r128G | 24,883,200 | 622,080 | 25,505,280 | 138,892,032 | 1.921875 |
| s-rtn-half | 26,542,080 | 622,080 | 27,164,160 | 140,550,912 | 2.046875 |
| s-half | 26,542,080 | 622,080 | 27,164,160 | 140,550,912 | 2.046875 |
| s-rtn-64 | 26,542,080 | 3,317,760 | 29,859,840 | 143,246,592 | 2.25 |
| s64 | 26,542,080 | 3,317,760 | 29,859,840 | 143,246,592 | 2.25 |
| s-rtn-32 | 26,542,080 | 6,635,520 | 33,177,600 | 146,564,352 | 2.5 |
| s32 | 26,542,080 | 6,635,520 | 33,177,600 | 146,564,352 | 2.5 |
| int2ws | 26,542,080 | 622,080 | 27,164,160 | 140,550,912 | 2.046875 |
| q2k | 33,177,600 | 10,368,000 | 43,545,600 | 156,932,352 | 3.28125 |

## Test

All projection inputs use FP32 in this table. The final column is the ratio of model PPL to E15 G PPL with a paired percentile interval.

| Stream | PPL | Teacher MSE | Wins vs E15 | vs Q2_K | vs FP32 | Ratio [95%] |
|---|---:|---:|---:|---:|---:|---:|
| fp32 | 37.896822 | 0.00000000 | 32 | 32 | — | 0.211 [0.1824, 0.2421] |
| e15zero_r128G | 179.566037 | 0.18247115 | — | 32 | 0 | — |
| p-half | 109.847385 | 0.13911081 | 32 | 32 | 0 | 0.6117 [0.566, 0.661] |
| p64 | 101.665311 | 0.13048880 | 32 | 32 | 0 | 0.5662 [0.5206, 0.613] |
| p-tuned-64 | 87.665635 | 0.14393207 | 32 | 32 | 0 | 0.4882 [0.4454, 0.5349] |
| p32 | 98.941192 | 0.12488849 | 32 | 32 | 0 | 0.551 [0.5112, 0.5892] |
| p-small-32 | 82.116537 | 0.12724686 | 32 | 32 | 0 | 0.4573 [0.4219, 0.4924] |
| mix15_r128P | 1,115,322.377789 | 4.91725060 | 0 | 0 | 0 | 6211 [4775, 8070] |
| mix15_r128G | 352.249938 | 0.23331919 | 3 | 31 | 0 | 1.962 [1.474, 2.854] |
| s-rtn-half | 497,473.819333 | 3.39528626 | 0 | 0 | 0 | 2770 [2074, 3740] |
| s-half | 145.109936 | 0.18007466 | 28 | 32 | 0 | 0.8081 [0.7497, 0.8774] |
| s-rtn-64 | 156,013.696986 | 2.33411250 | 0 | 0 | 0 | 868.8 [650.8, 1202] |
| s64 | 125.891491 | 0.16639299 | 32 | 32 | 0 | 0.7011 [0.6557, 0.7486] |
| s-rtn-32 | 753,470.904122 | 2.26693116 | 0 | 0 | 0 | 4196 [3086, 5824] |
| s32 | 128.711407 | 0.15875538 | 30 | 32 | 0 | 0.7168 [0.667, 0.7686] |
| int2ws | 328,481,627.238037 | 29.07554901 | 0 | 0 | 0 | 1.829e+06 [7.549e+05, 4.908e+06] |
| q2k | 9,050.777608 | 1.79861645 | 0 | — | 0 | 50.4 [42.99, 59.36] |

### Test lattice details

For A8, the E15 comparison also uses A8. The two matched-budget comparisons use FP32 activations on both sides. Each pair of controls appears in the storage table in RTN, feedback order.

| Stream | A8 PPL | A8 wins vs E15 | A8 wins vs Q2_K FP32 | FP32 wins vs matched RTN | vs matched feedback |
|---|---:|---:|---:|---:|---:|
| e15zero_r128G | 181.119797 | — | 32 | 32 | 29 |
| p-half | 110.026009 | 32 | 32 | 32 | 30 |
| p64 | 102.267974 | 32 | 32 | 32 | 29 |
| p-tuned-64 | 87.987815 | 32 | 32 | 32 | 32 |
| p32 | 103.738755 | 32 | 32 | 32 | 32 |
| p-small-32 | 83.248853 | 32 | 32 | 32 | 32 |

## Validation

All projection inputs use FP32 in this table. The final column is the ratio of model PPL to E15 G PPL with a paired percentile interval.

| Stream | PPL | Teacher MSE | Wins vs E15 | vs Q2_K | vs FP32 | Ratio [95%] |
|---|---:|---:|---:|---:|---:|---:|
| fp32 | 36.907416 | 0.00000000 | 32 | 32 | — | 0.2159 [0.1891, 0.2451] |
| e15zero_r128G | 170.972048 | 0.17223198 | — | 32 | 0 | — |
| p-half | 99.726762 | 0.13093115 | 32 | 32 | 0 | 0.5833 [0.5487, 0.6192] |
| p64 | 99.180192 | 0.12247874 | 32 | 32 | 0 | 0.5801 [0.5377, 0.6235] |
| p-tuned-64 | 82.019289 | 0.13648777 | 32 | 32 | 0 | 0.4797 [0.4389, 0.5242] |
| p32 | 90.847707 | 0.11728468 | 32 | 32 | 0 | 0.5314 [0.4953, 0.5669] |
| p-small-32 | 76.057784 | 0.11975942 | 32 | 32 | 0 | 0.4449 [0.4127, 0.4801] |
| mix15_r128P | 1,167,276.636940 | 5.16727933 | 0 | 0 | 0 | 6827 [5022, 9285] |
| mix15_r128G | 322.749521 | 0.22168430 | 0 | 31 | 0 | 1.888 [1.459, 2.695] |
| s-rtn-half | 433,532.299158 | 3.56422014 | 0 | 0 | 0 | 2536 [1845, 3532] |
| s-half | 140.319189 | 0.16954636 | 28 | 32 | 0 | 0.8207 [0.7605, 0.8954] |
| s-rtn-64 | 136,225.336775 | 2.43814713 | 0 | 0 | 0 | 796.8 [565.6, 1235] |
| s64 | 121.802178 | 0.15644028 | 31 | 32 | 0 | 0.7124 [0.6753, 0.7554] |
| s-rtn-32 | 697,184.472896 | 2.36895953 | 0 | 0 | 0 | 4078 [2820, 6095] |
| s32 | 122.192289 | 0.14917473 | 31 | 32 | 0 | 0.7147 [0.6801, 0.7517] |
| int2ws | 204,611,928.839410 | 30.84712714 | 0 | 0 | 0 | 1.197e+06 [4.608e+05, 3.307e+06] |
| q2k | 9,225.932387 | 1.88318434 | 0 | — | 0 | 53.96 [44.68, 65.55] |

### Validation lattice details

For A8, the E15 comparison also uses A8. The two matched-budget comparisons use FP32 activations on both sides. Each pair of controls appears in the storage table in RTN, feedback order.

| Stream | A8 PPL | A8 wins vs E15 | A8 wins vs Q2_K FP32 | FP32 wins vs matched RTN | vs matched feedback |
|---|---:|---:|---:|---:|---:|
| e15zero_r128G | 174.255439 | — | 32 | 32 | 32 |
| p-half | 101.068181 | 32 | 32 | 32 | 32 |
| p64 | 99.469260 | 32 | 32 | 32 | 27 |
| p-tuned-64 | 82.033476 | 32 | 32 | 32 | 32 |
| p32 | 95.557096 | 32 | 32 | 32 | 32 |
| p-small-32 | 77.300822 | 32 | 32 | 32 | 32 |

## Validation-only ablations

| Stream | bpw | PPL | KL, nats | Teacher MSE |
|---|---:|---:|---:|---:|
| e15zero_r128G | 1.921875 | 170.972048 | 1.528503 | 0.17223198 |
| e15zero_r128D | 1.921875 | 245.305155 | 1.918717 | 3.29347546 |
| e15zero_r128P | 1.921875 | 2777.619164 | 4.247782 | 0.47398253 |
| e15zero_d128G | 1.921875 | 237.126005 | 1.855554 | 0.17620865 |
| protect | 2.086168 | 316.506754 | 2.163328 | 0.21270503 |
| residual | 2.086168 | 141.464260 | 1.373161 | 0.16270240 |
| p-tuned-32 | 2.500000 | 125.283365 | 1.290385 | 0.15071640 |
| p-row | 2.023438 | 108.677971 | 1.090706 | 0.13466971 |
| p-one-64 | 2.250000 | 99.386247 | 1.025067 | 0.12458784 |
| p-b64-64 | 2.250000 | 163.154641 | 1.448959 | 0.19592180 |
| p-cap-64 | 2.250000 | 95.363674 | 0.977549 | 0.11278266 |
| p-half | 2.046875 | 99.726762 | 1.035532 | 0.13093115 |
| p64 | 2.250000 | 99.180192 | 1.005453 | 0.12247874 |
| p-tuned-64 | 2.250000 | 82.019289 | 0.858634 | 0.13648777 |
| p32 | 2.500000 | 90.847707 | 0.942303 | 0.11728468 |
| p-small-32 | 2.500000 | 76.057784 | 0.782945 | 0.11975942 |

The larger learning rate for 32-weight groups also produced 123.642790 A8 PPL on validation. It was excluded from test during registration. Each interval uses 10,000 paired window resamples with seed 812. Validation intervals are descriptive after selection. Small samples and dependence within the corpus limit extrapolation.
