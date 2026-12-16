# Interleaved greedy decode

Each cell reports median tokens/s [IQR width] over 7 shuffled rounds of 12 timed tokens, after one warmup round. Linear covers all 210 projections including input conversion. Full also includes attention, the tied FP32 vocabulary head, greedy selection and remaining transformer work. Sampled one-minute loads spanned 5.95 to 6.94. [Protocol](README.md) · [Raw trials](../results/engine_time.json)

| Pack | 1T linear | 1T full | 4T linear | 4T full | 8T linear | 8T full |
|---|---:|---:|---:|---:|---:|---:|
| e15zero_r128G | 66.28 [2.24] | 43.99 [0.42] | 195.62 [28.44] | 94.09 [14.09] | 321.44 [31.38] | 116.25 [13.04] |
| int2ws | 322.24 [37.15] | 94.23 [8.28] | 701.73 [97.70] | 156.15 [17.11] | 741.03 [84.34] | 143.49 [13.88] |
| q2k | 117.10 [8.94] | 61.01 [3.28] | 314.67 [48.19] | 121.01 [17.16] | 348.90 [108.43] | 114.33 [22.05] |
| p64 | 242.31 [17.66] | 86.91 [5.14] | 540.51 [25.80] | 137.68 [9.20] | 548.27 [146.45] | 129.66 [16.69] |
| p32 | 212.29 [19.58] | 83.07 [4.60] | 479.97 [78.95] | 137.61 [16.58] | 537.64 [35.84] | 136.60 [7.95] |
| p-tuned-64 | 231.58 [26.35] | 80.80 [11.37] | 552.89 [114.61] | 145.44 [23.84] | 528.94 [110.98] | 123.56 [19.47] |
| p-tuned-32 | 212.19 [9.32] | 82.49 [5.43] | 515.41 [46.98] | 142.68 [8.06] | 538.68 [42.71] | 135.21 [6.09] |
| p-small-32 | 213.75 [10.21] | 80.18 [3.90] | 466.10 [156.17] | 131.31 [28.96] | 525.94 [82.78] | 126.65 [12.59] |

## Where the time went at 8T

Medians in ms/token. Conversion and dispatch are nested within linear. Dispatch covers decode, dot, queue traffic, any replays and copying the results. Head includes greedy selection. Stage medians need not add.

| Pack | Conversion | Dispatch | Linear | Head | Full |
|---|---:|---:|---:|---:|---:|
| e15zero_r128G | 0.1109 | 2.9609 | 3.1110 | 4.8694 | 8.6023 |
| int2ws | 0.0829 | 1.2291 | 1.3495 | 4.9122 | 6.9690 |
| q2k | 0.0830 | 2.7435 | 2.8661 | 5.1332 | 8.7467 |
| p64 | 0.1193 | 1.6735 | 1.8239 | 5.2090 | 7.7123 |
| p32 | 0.1157 | 1.7103 | 1.8600 | 4.8918 | 7.3206 |
| p-tuned-64 | 0.1178 | 1.7325 | 1.8906 | 5.5197 | 8.0934 |
| p-tuned-32 | 0.1146 | 1.7085 | 1.8564 | 4.9793 | 7.3961 |
| p-small-32 | 0.1189 | 1.7389 | 1.9014 | 5.2059 | 7.8955 |

The E15 minus INT2 median gap was +1.7615 ms/token in linear work, +0.0280 in conversion and +1.7318 in dispatch. The direct activation timer includes the H128 butterfly and dynamic A8 conversion. These measurements describe this run. They cannot recover causes of fluctuations in an earlier run on a shared host.

## Paired 8T full-step wins

Each count compares total full nanoseconds against the corresponding control in the same round, out of 7. Strict comparisons exclude ties.

| Pack | vs E15 | vs INT2 WS | vs Q2_K |
|---|---:|---:|---:|
| p64 | 7 | 0 | 6 |
| p32 | 7 | 0 | 6 |
| p-tuned-64 | 6 | 1 | 5 |
| p-tuned-32 | 7 | 1 | 7 |
| p-small-32 | 7 | 1 | 5 |

## Repeated matrix kernels

Single-thread medians in ns/weight on two shapes, without the team, activation conversion or vocabulary head. The rank span control intentionally changes weights and has no accuracy claim. [Raw probes](../results/kernel_profile.json)

| Pack | 576 × 576 | 576 × 1536 |
|---|---:|---:|
| e15zero_r128G | 0.16566 | 0.18677 |
| low8 | 0.16184 | 0.17704 |
| int2ws | 0.01734 | 0.02415 |
| q2k | 0.06287 | 0.08040 |
| p64_gather | 0.15110 | 0.18565 |
| p64_scalar | 0.05395 | 0.10250 |
| p64_decode | 0.03085 | 0.03836 |
| p32_gather | 0.16182 | 0.19670 |
| p32_scalar | 0.05604 | 0.09545 |
| p32_decode | 0.03581 | 0.04670 |

Shrinking E15 lookup coverage from 250,888 to 2,048 bytes while retaining the same unpack reduced median time by 2.3% and 5.2% respectively. The register implementation also removes 15-bit rank extraction and changes row layout. Relative to its own lossless gather variant the group-64 kernel ran 4.90× and 4.84× faster. These controls implicate decoding and indexed loads. A small address span alone leaves most of the E15 cost in place. The measurements do not distinguish L1 from L2 stalls or count coherence misses.
