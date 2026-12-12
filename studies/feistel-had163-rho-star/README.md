# Zero-Extra-Bit Feistel-Had.16.3-BF16 Trellis and MoE Prune-vs-Feistel Crossover (rho*)

Low-bit (`2-4 bpw`) quantization of heavy-tailed Mixture-of-Experts weights fails along two distinct axes: unrotated LUT-free codebooks clip outlier channels into severe output distortion, whereas naively pruning half the experts to afford `4-bit` weights erases specialist switch tokens down to `0 dB`. This study unifies two machine-checked operator layers and empirical benchmarks addressing both boundaries, pairing `189` standalone Pure-`Init` Lean `4.36.0` theorems (`0` Mathlib, `0` `Classical.choice`, `0` `sorryAx`, `4/4` `leanchecker --fresh` exit `0`) with a C11 ASan/UBSan micro-kernel and exact-rational Python stdlib verification.

## 1. Zero-Extra-Bit `D1_no_diag` (`Had.16.3 + ActGram-EF + Feistel` + `| 0x4300` BF16)

Because `Had.16.3` concentrates outlier energy across coordinates before quantization while encoder-only Cholesky `ActGram-EF` projects error into activation nullspaces without adding inference metadata, **`Arm D1_no_diag`** matches the exact packed bitrate (`2.6875 / 3.65625 / 4.625 bpw`, `18 / 26 / 33` bytes/row at `K=64`, `0.0` extra `diag_d` bits) of unrotated `MiraiS` Feistel Trellis (`Arm B`) and pure-rotation `Arm D0`.

- **Formal Algebra ([`BF16BitPack.lean`](BF16BitPack.lean), `47/47` Pure-`Init` Theorems):** Proves exact two-sided `BitVec 32` bijectivity of the LUT-free Feistel hash (`0xCFCCB83F`, `0x584B4AA3`, `0x85EBCA6B`), zero-borrow/zero-carry 4-lane SWAR `biased_weights` equivalence across all $2^{32}$ inputs, tight reachable weight bounds `[0, 109]` (proving upstream comment bounds `110` and `111` algebraically unreachable; `74` unique levels, mean `111/2`, variance `1477/4`), exact IEEE-754 zero-rounding characterization `bf16(x | 0x4300) - 128 = x <-> x <= 128` (first break at `129 -> 130` vs FP16 `| 0x6400` modulo-`1024` wraparound at `x = 1024 -> 0`), and Sloane Hall Class-III `Had.16.3` orthogonality, Parseval distortion isometry, and exact 4-phase `column_sums` BF16 bias-correction (`182 = 54 + 128`).
- **Heavy-Tailed MoE & Low-Rank LatentMoE (`5` Seeds, `16x64`, Out-of-Sample `X_test`):**
  - On heavy-tailed outlier MoE (`2b / 3b / 4b`), `D1_no_diag` reaches **`19.59 / 25.18 / 28.88 dB`** out-of-sample output SQNR (**`+9.04 / +13.48 / +18.77 dB`** over `Arm B`, **`+7.15 / +4.70 / +1.76 dB`** over `Had.16.3 + INT RTN` `Arm C`).
  - On low-rank correlated `LatentMoE` (`rank=8`, power-law channel spectrum), `D1_no_diag` reaches **`25.34 / 30.15 / 33.06 dB`** output SQNR (`+9.47 / +11.26 / +17.55 dB` vs `B`; `+14.90 / +11.76 / +8.48 dB` vs `C`).
  - At `2-bit (T=4)`, pure-rotation `Arm D0` improves weight SQNR by `+3.00 dB` vs `B` (`10.58` vs `7.58 dB`) and cuts top-5% outlier tail RMSE by `2.29x` (`3.757 -> 1.642`), whereas greedy search (`beam=1`) collapses `-3.54 dB` weight / `-4.80 dB` output relative to Viterbi (`beam=20`).
- **C11 Activation-Side Fusion ([`feistel_trellis_bench.c`](feistel_trellis_bench.c)):** Compiled with `-std=c11 -O2 -Wall -Wextra -Werror -pedantic-errors` and verified under `-fsanitize=address,undefined` (`0 B` stderr, `0` errors), online activation-side `Had.16.3` amortized across `M=1024, K=512` executes at **`0.9902x`** relative to unrotated Feistel (`1.7244` vs `1.7415 ns/weight` median of 5 trials; ASan ratio `0.7786x <= 1.15x`), whereas naive per-row `Had.16.3^T` weight unrotation costs `13.9946 ns/weight` (`~8.0x` slower).

## 2. Exact MoE Prune-vs-Feistel Crossover $\rho^*$

When storage is fixed at a `4-bit` half-expert-pruned budget (`36,896` total bits across `32` experts of shape `16x32`, top-2 routing), retaining all `32` experts at `2-bit` (`D_totmatched`, `36,864` bits via adjacent row-pair scales, `0` extra inference parameters for encoder-only `ActGram-EF`) trades higher kept-expert distortion ($\alpha_{\mathrm{lo}} > \alpha_{\mathrm{hi}}$) for zero discarded routes.

- **Exact Crossover Law ([`ChantlessFeistelCert.lean`](ChantlessFeistelCert.lean), `142/142` Pure-`Init` Theorems):** Formalizes the universal routed MoE orthogonal decomposition, constructive Cauchy-Schwarz one-sided and two-sided dataset cross-term envelopes, exact bit/storage budgets (`36,864 <= 36,896`), switch erasure (`zero_kept_gates_erasure`), dead-tail converse (`dead_tail_prune_wins`), and exact threshold $\rho^* = (\alpha_{\mathrm{lo}} - \alpha_{\mathrm{hi}}) / (1 - \alpha_{\mathrm{lo}})$ proving full-expert retention beats pruning iff tail-to-core signal energy ratio $\rho > \rho^*$ in the cross-term-free model.
- **Specialist Switch Rescue vs Dead-Tail Regime (`5` Seeds, `9` Regimes, `128` Tokens):**
  - Across specialist switch tokens drawing strictly from pruned experts (`91/91` tokens with zero kept gate mass), pruned `4-bit` arms (`A`, `B`, `B_EF`) collapse to **`0 dB`** (total erasure), whereas `2-bit` Feistel `D` / `D_noEF` recover **`+5.435 dB`** (`D_totmatched`: **`+5.485 dB`** on `Arm A`'s worst decile, `3/5` overall switch-seed wins).
  - Under uniform/flat Zipf routing (`zipf_0.0` at $\rho=0.9549$ and `zipf_0.7` at $\rho=0.4376$), `D_totmatched` beats every pruned arm on `5/5` seeds (`6.70` vs `2.97/3.02/3.05 dB` and `6.99` vs `4.97/5.00/5.07 dB`) and `4/5` at `zipf_1.1`.
  - On `dead` ($\rho=0$) and `near_dead` ($\rho=0.0106$) tails, pruned `4-bit` wins `5/5` seeds (`15.55–19.26 dB` vs `8.83–9.62 dB`). In the frozen `zipf_1.1` mixture sweep, all `60` seed/arm pairs cross over empirically, while calibration-estimated $\rho^*$ under-predicts all `5` `A vs D` crossings (`0.068–0.095` predicted vs `0.174–0.255` measured) because tail `2-bit` error rates exceed head rates (`0.246–0.298 > 0.150–0.220`).

## 3. Honest Operating Boundaries & Downstream Integration

- **Isotropic Calibration Guard:** At `N_cal = K = 64` on isotropic Gaussian layers, unconstrained Cholesky `ActGram-EF` (`damp = 0.05`) overfits Wishart noise (`-2.61 dB` for `D1_no_diag` at `2-bit`), so deployment must gate `ActGram-EF` on `N_cal >= 8K` and Gram anisotropy, falling back to `Arm D0`.
- **Sparsity Smearing Crossover:** Against unrotated RTN with an exact zero level (`Arm A`), dense `Had.16.3` smears exact zeros (`C - A = -0.24..-2.52 dB` for `p_nnz <= 0.50`), causing `Arm A` to overtake `Arm D0` below `p_nnz* in (0.0625, 0.10)` at `2-bit` and `(0.20, 0.50)` at `3-bit`; within Trellis (`D0 - B`), `Had.16.3` helps sparse slabs (`+0.55..+3.02 dB` at `2-bit`; `+0.90..+5.15 dB` peak at `p=0.0625` tapering to `+4.585 dB` at `p=0.03125` at `3-bit`). Do not apply dense `Had.16.3` to `>90%`-sparse MoE routers without an explicit zero-mask.
- **`4-bit` Unconditioned Ceiling:** Unconditioned `Arm D0` trails `Had.16.3 + INT4 RTN` by `-2.24 dB` weight / `-1.71 dB` output on `4-bit` outliers due to the `[0, 109]` dynamic-range clip (`[-2.888sigma, +2.784sigma]`), which `D1_no_diag` resolves (`+1.76 dB`).
- **Scope:** Quantitative benchmarks here evaluate synthetic `16x64` matrices and `32`-expert `16x32` top-2 MoE layers rather than end-to-end model perplexity. Real-model proof-carrying compilation sits downstream in `Moissanite-Labs/pc-wsc`.

## 4. Clean-Room Attribution

This study provides an independent clean-room implementation (`Apache-2.0`) matching the bit-level `MiraiS` Feistel and BF16 trellis conventions from [`trymirai/uzu`](https://github.com/trymirai/uzu) (`MIT`) and studying the MoE prune-vs-full tradeoff motivated by [`DeusExperiments/chantless`](https://github.com/DeusExperiments/chantless) (`Apache-2.0`), with zero unlicensed code copied.

## 5. Reproduction

```bash
cd studies/feistel-had163-rho-star
make test-cpu test-asan clean
python3 -I -B verify_feistel_had163.py --check
python3 -I -B verify_feistel_had163.py --check --run-lean   # requires Lean v4.36.0 + leanchecker
python3 -I -B verify_b1_crossover.py --out /tmp/b1_results.json
```

See [`REPORT_D1_NO_DIAG.md`](REPORT_D1_NO_DIAG.md) and [`REPORT_RHO_STAR.md`](REPORT_RHO_STAR.md) for full tables, exact rational witnesses, and SHA-256 parity manifests.
