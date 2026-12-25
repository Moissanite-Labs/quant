# Stage 1B findings

- At four loops, 2.84 GiB W4A16 reached perplexity of 10.3515 on WT2, 19.0282 on C4 and 2.2070 on math, below the 8.23 GB BF16 base on the three short evaluations. WT2-1024 remained 0.70% above BF16. The equal-byte W8 placements differed by less than 0.008% in geometric-mean perplexity.

- On H200, BF16 perplexity improved at all four tested clamped depths from 4 to 8. The 8K autoregressive flip rate rose from 7.03% to 8.59%.

- On the RTX 3080, each of the four MTP settings had 0/144 greedy mismatches on strict deterministic histories. Sampled rejection had `TVD = 1.499e-15` on real logits. Sparse squared ReLU compaction can reorder the downstream sum through warp `atomicAdd` and flip zero-margin BF16 ties.

- In-distribution math reached `E[L4] = 3.546`. Held-out WT2 and C4 fell to 1.414 and 1.151. The best out-of-distribution lossless MTP mode reached 44.49 tok/s against 53.06 tok/s for the fused baseline and missed the 100 tok/s target.

- The local NVML, W4 loop-stability and long-context reruns are pending after the host GPU reset. Arm A uses the engine's existing layer-18 fusion. The sparse tie fix remains open.

The [full report](DORY2_STAGE1B_REPORT.md) records the measurements, cloud costs and parity scope.
