# Spark-X2.6-4B Real-Weight Ternary 5-Trits/Byte Bit-Slip and FWHT-512 on Apple7 Metal

This study tests 5-trits/byte ternary weight packing (`1.7875` to `1.7891 bits/w`) combined with Walsh-Hadamard rotation (`H_64 + D_64` and `FWHT-512 + D_512`) on real Apache-2.0 `XHToken/Spark-X2.6-4B` weights (`4.11B` parameters, 36 layers, 180 linear projections) and live Apple M1 Max Metal GPU kernels.

It measures 180-matrix kurtosis flattening, widened log-scale ternary accuracy on isolated `L35.mlp.down_proj` across 7 random diagonals, full 36-layer zero-shot PTQ limits, FP32 binary16 versus FP32 gain LUT drift, and modeled projection-stream Metal speed and energy for Moissanite-Labs/kernels#52.

`r4.sh` checks that the committed receipts agree with each other, with hand-set bounds and with this page. It does not run the Metal engine or the evaluator, so it cannot confirm the measurements.

## Summary of Measured Findings

All 31 live Metal benchmark rows (`7` modeled 36-layer projection-stream arms plus `24` per-shape rows) ran in `P6` (`1295.1–1296.0 MHz`, active duty `>= 99.4%`) using `IOReport` GPU energy and `DCS RD` memory counters plus Tick-2 `AppleSMC` telemetry (`0` fallbacks, `0` rejected).

- **180-matrix kurtosis collapse:** Raw `L35.mlp.down_proj` exhibits excess kurtosis `13.77`, max row kurtosis `1009.13`, and `max|w|/rms = 54.63`. `FWHT-512 + D_512` reduces those to `0.28`, `4.18`, and `5.25` (vs `0.44` for `H_64 + D_64`), pulling mean row kurtosis to `2.996–3.105` across all 180 matrices.
- **Widened scale search reverses `H_64` vs `FWHT-512` on `L35.down_proj`:** With widened `[-24..+96]` log-scale search (`10` edge hits across 180 matrices) and FP32 accumulation, `H_64 + D_64` beats `FWHT-512 + D_512` on all 7 random diagonals (`14.25–14.52` vs `13.51–13.82 dB`, max error `7.86` vs `42.79`). Adding `30 KiB` `Peel2` lifts `FWHT-512` to `14.50–14.65 dB` across all 7 seeds.
- **BOS outlier concentration and non-BOS gain:** Four BOS positions `[0, 73, 129, 196]` carry `84.93%` of L35 output energy (channel `4943` peaks at `165.95` on BOS vs `0.39` outside BOS, while all-channel non-BOS peak is `6.75`). On non-BOS tokens, `H_64` and `FWHT-512` lift SQNR from `9.90` to `11.89` and `11.57 dB` (seed 0).
- **KL over all 244 scored positions, BOS included:** `FWHT-512` roughly halves KL on seed 0 (`0.0864` -> `0.0405`) and gives `0.0380–0.0505` across 7 seeds. The study has no KL for non-BOS positions alone.
- **Full 36-layer zero-shot PTQ limit:** Even with widened scale search, zero-shot `1.7875 bpw` ternary across all 180 matrices collapses 244-token quality in every arm (single diagonal seed). `FWHT-512 + Peel2` cuts PPL `2.02x` (`74,793.3 -> 36,980.6`) and KL `8.14 -> 7.30`, yet every arm stays at `<= 6/244` Top-1. Zero-shot PTQ is not enough here. We tried no QAT, Hessian-based or calibration-based method, so those are the next thing to test.
- **True FP32 binary16 vs FP32 gain LUT drift:** In FP32 accumulation (matching Metal kernels), replacing binary16 `635/1024..379/256` with FP32 `0.62..1.48` causes `0.000710` logit RMSE (`244/244` Top-1 match) on isolated L35 and `0.010191` (`243/244` match) across 36 layers. BF16 weight re-rounding on the same LUT alone adds `0.00201`.
- **Modeled 36-layer projection-stream Metal speed:** On synthetic rotating buffers (180 W4 + 36 `g_proj` + W8 LM-head, excluding attention, KV cache, RMSNorm, GeGLU), BF16 runs `24.56 ms/step` (`40.72 steps/s`, `334.9 GB/s`). Checked `5t + radix-8 FWHT-512` runs `10.35 ms/step` (`96.58 steps/s`, `2.37x`) and cuts `DCS RD` `6.66x`.
- **Radix-8 and register `FWHT-512` tie:** Radix-8 runs `10.35 ms/step` (min to p95 `9.76–10.83`) and the register version `10.48` (`9.95–11.05`). Each arm is one burst in a fixed order, so small gaps between arms are not resolved.
- **Poison checks, FWHT cost, and 2-bit ceiling:** Unchecked `5t` hits `9.27 ms/step` (`107.93 steps/s`, `2.65x`, `1.64x` lower GPU energy). All 180 radix-8 `FWHT-512` dispatches add `0.56 ms/step`. Unpacked `2b` hits `7.49 ms/step` (`133.44 steps/s`, `3.28x`, `2.05x` lower GPU energy). Poison checks explain `38.1%` of the checked `5t`-vs-`2b` gap.
- **Live real-weight Metal parity (`18/18`):** Across all 7 compiled GEMV kernel modes (`5t` checked r8/reg, `5t` unchecked, `5t` f32lut, `5t` peel2, `2b`, and `bf16_dense`) on real Spark weights (`L0 q_k_v`, `L35 out/gate/down`), Metal matches PyTorch FP32 reference with `max_abs` up to `2.861e-06` and `rel_rmse` up to `5.100e-07` (`0` NaN, `0` poison).

## Exact Geometry, Superblock Rates, and Provenance

Weights stream read-only from cached Apache-2.0 `XHToken/Spark-X2.6-4B` (commit `12ccdad6047e`, 5 shards SHA-256 locked in `data/spark_ternary_cert.json`) with shared tied W8 embeddings (`44.6351 dB` in FP32) and 244 scored tokens (`token_ids_sha256: a23fbe31d008`) from Apache-2.0 `ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4`.

CPU evaluation ran in FP32 accumulation on Python `3.9.6` and PyTorch `2.8.0` (reference PPL `40.2734`).

- **Exact 5-trits/byte codec (`3^5 = 243`):** Legal codes `0..242` map bijectively to `{-1, 0, +1}^5` (`99.0602%` Shannon efficiency). Illegal codes `243..255` set poison bit 0 in the 1 KiB lookup table and fail closed to `NaN` across all 39 multi-lane `selftest` injections (`K=2560, 4096, 10240`, incl. tail byte `819`).
- **Superblock rates across 180 W4 matrices:** All 180 matrices satisfy `K % 512 == 0`. On 144/180 matrices (`K in {2560, 10240}`, 90.0% of W4 weights), `K % 640 == 0` yields exact `143/80 = 1.7875 bits/w`. On 36/180 `out_proj` matrices (`K = 4096 = 6*640 + 256`), a 13-word tail yields `820 B` trits plus `96 B` scales/gains = `916 B/row = 229/128 = 1.7891 bits/w`.
- **Payload accounting:** All 180 `5t` matrices total `843,522,048 B` (`0.7856 GiB`). Adding 36 BF16 `g_proj` matrices (`2.81 MiB`) and the tied W8 LM-head (`330.00 MiB`) totals `1,192,501,248 B` (`1.1106 GiB`, or `1.1116 GiB` with `1.05 MiB` `Peel2`). BF16 full params (`7.6593 GiB`) exceed the linear stream (`7.6590 GiB`) by `365.0 KiB` for 73 RMSNorm vectors.

## Experiment 1: 180-Matrix Kurtosis and Weight-Space Ternary SQNR

Full 180-row dataset: `data/spark_180_kurtosis_sqnr.csv`. Log-scale tables use `S(s) = 2^((s - 192) / 16)` with widened `[-24..+96]` scale search (`10` edge hits across all 180 matrices). `Peel2` applies only to the 36 `down_proj` matrices.

| Projection (x36) | Shape | 5t BPW | Raw Ex. Kurt (Mean / Max) | H512 Ex. Kurt (Mean) | Max `|w|/rms` (Raw -> H512) | Unrot (dB) | H64 (dB) | H512 (+Peel2) (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `self_attn.q_k_v_proj` | `6144x2560` | 1.7875 | 0.85 / 1.40 | 0.75 | 17.98 -> 6.46 | 7.718 | 7.755 | 7.754 (7.754) |
| `self_attn.out_proj` | `2560x4096` | 1.7891 | 0.23 / 0.74 | 0.17 | 10.46 -> 7.78 | 7.753 | 7.754 | 7.755 (7.755) |
| `mlp.gate_proj` | `10240x2560` | 1.7875 | 1.55 / 4.38 | 0.45 | 46.78 -> 6.30 | 7.720 | 7.758 | 7.754 (7.754) |
| `mlp.up_proj` | `10240x2560` | 1.7875 | 1.18 / 10.82 | 0.13 | 48.11 -> 6.13 | 7.730 | 7.756 | 7.754 (7.754) |
| `mlp.down_proj` | `2560x10240` | 1.7875 | 2.02 / 13.77 | 0.07 | 54.63 -> 6.20 | 7.681 | 7.759 | 7.754 (7.771) |

### Top Three Heavy-Tailed Weight Matrices

| Matrix | Excess Kurtosis (Raw -> H64 -> H512) | Max Row Kurt (Raw -> H512) | Max `|w|/rms` (Raw -> H512) | Ternary SQNR (Unrot / H64 / H512 (+Peel2)) |
| :--- | :---: | :---: | :---: | :---: |
| L35 `mlp.down_proj` | 13.77 -> 0.44 -> 0.28 | 1009.1 -> 4.18 | 54.63 -> 5.25 | 7.509 / 7.786 / 7.761 (7.795) |
| L35 `mlp.up_proj` | 10.82 -> 0.38 -> 0.23 | 2092.7 -> 4.42 | 48.11 -> 5.82 | 7.699 / 7.765 / 7.760 (7.760) |
| L29 `mlp.down_proj` | 7.89 -> 0.14 -> 0.03 | 886.1 -> 4.34 | 54.35 -> 5.57 | 7.741 / 7.759 / 7.754 (7.769) |

## Experiment 2: Isolated `L35.mlp.down_proj` Real-Activation Evaluation

Full 6-row seed-0 dataset: `data/spark_l35_down_real_act_eval.csv`. Preceding layers and other L35 projections remain in BF16 with FP32 accumulation matching Metal. Reference PPL is `40.27`. KL, PPL and Top-1 cover all 244 scored positions, BOS included. Only the SQNR columns have a non-BOS version.

Four BOS positions `[0, 73, 129, 196]` carry `84.93%` of output energy. Channel `4943` peaks at `165.95` on BOS versus `0.39` non-BOS, while the all-channel non-BOS peak is `6.75`.

| Arm | All-248 SQNR (dB) | All-248 RMSE | Max Abs Err | Non-BOS SQNR (dB) | 244-Tok PPL (Delta) | Top-1 Match | KL vs BF16 | Logit RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_ref` | 0.00 | 0.0000 | 0.00 | 0.00 | 40.27 (+0.00%) | 244/244 (100.0%) | 0.0000 | 0.0000 |
| `ternary_unrot_f16lut` | 14.06 | 0.3107 | 19.54 | 9.90 | 44.58 (+10.69%) | 191/244 (78.3%) | 0.0864 | 6.1384 |
| `ternary_h64_d64_f16lut` | 14.25 | 0.3039 | 7.86 | 11.89 | 42.37 (+5.22%) | 207/244 (84.8%) | 0.0415 | 1.7696 |
| `ternary_h512_d512_f16lut` | 13.80 | 0.3202 | 42.79 | 11.57 | 41.91 (+4.07%) | 210/244 (86.1%) | 0.0405 | 2.3051 |
| `ternary_h512_d512_f32lut` | 13.80 | 0.3203 | 42.82 | 11.57 | 41.91 (+4.07%) | 210/244 (86.1%) | 0.0405 | 2.3058 |
| `ternary_h512_d512_peel2_f16lut` | 14.54 | 0.2942 | 8.56 | 11.80 | 41.97 (+4.20%) | 205/244 (84.0%) | 0.0416 | 1.6117 |

### Multi-Diagonal Stability (`7` Seeds on Isolated `L35.mlp.down_proj`)

Full 21-row dataset: `data/spark_l35_down_7seed.csv`. Across all 7 seeds, `H_64 + D_64` beats `FWHT-512 + D_512` on every seed in SQNR and max error, while `FWHT-512 + Peel2` beats `H_64` on every seed in all-248 SQNR. PPL overlaps across seeds (`41.98–44.66` vs `41.91–44.47` vs `41.97–44.30`), so single-seed PPL differences under 2 points are seed noise.

The PPL gain from rotation depends on the seed. `H_64` spans `+4.2%` to `+10.9%` over BF16, and `1/7` seeds is worse than the unrotated arm (`44.66` vs `44.58`). The KL gain holds on every seed of every rotated arm (worst `0.0585` vs `0.0864`).

| Arm (7 Seeds) | All-248 SQNR (dB) | Non-BOS SQNR (dB) | Max Abs Err | 244-Tok PPL Range | KL vs BF16 Range |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ternary_h64_d64_f16lut` | 14.25–14.52 | 11.87–11.97 | 7.86–10.99 | 41.98–44.66 | 0.0415–0.0585 |
| `ternary_h512_d512_f16lut` | 13.51–13.82 | 11.35–11.76 | 39.18–54.38 | 41.91–44.47 | 0.0380–0.0505 |
| `ternary_h512_d512_peel2_f16lut` | 14.50–14.65 | 11.65–11.99 | 7.02–10.31 | 41.97–44.30 | 0.0380–0.0497 |

## Experiment 3: Full 36-Layer Zero-Shot Ternary PTQ (`244` Tokens)

Full 6-row dataset: `data/spark_36l_ternary_244tok.csv` (single diagonal seed per matrix, FP32 accumulation). All 180 W4 matrices are quantized to `1.7875` (or `1.7891`) bpw ternary with the shared tied W8 embedding/LM-head (`44.6351 dB`) and BF16 `g_proj`. Zero non-finite logits occurred in any arm.

| Arm | Payload (GiB) | Mean W4 SQNR | L35 Down SQNR | Min W4 SQNR | 244-Tok PPL | Top-1 | KL vs BF16 | Logit RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_ref` | 7.6593 | 0.000 | 0.000 | 0.000 | 40.27 | 244/244 | 0.0000 | 0.0000 |
| `ternary_unrot_f16lut` | 1.1106 | 7.720 | 7.509 | 7.509 | 74,793.27 | 0/244 | 8.1440 | 12.7782 |
| `ternary_h64_d64_f16lut` | 1.1106 | 7.756 | 7.786 | 7.749 | 65,687.60 | 5/244 | 8.0130 | 7.5822 |
| `ternary_h512_d512_f16lut` | 1.1106 | 7.754 | 7.761 | 7.750 | 62,344.35 | 6/244 | 7.8286 | 10.0418 |
| `ternary_h512_d512_f32lut` | 1.1106 | 7.755 | 7.761 | 7.750 | 62,364.81 | 6/244 | 7.8291 | 10.0441 |
| `ternary_h512_d512_peel2_f16lut` | 1.1116 | 7.758 | 7.795 | 7.750 | 36,980.63 | 6/244 | 7.3026 | 8.3270 |

## Experiment 4: Modeled 36-Layer Projection-Stream Metal Benchmark

Full 7-row dataset: `data/spark_ternary_metal_36l_stream.csv` (columns are per modeled projection-stream step, not per token). Each command buffer runs constant-filled synthetic weight buffers with a fixed activation vector across 180 W4 projections, 36 BF16 `g_proj` layers, and the 131,072-vocab W8 LM-head, excluding attention, KV cache, RMSNorm, and GeGLU.

Ternary arms allocate 36 unique layers (`1.11–1.29 GiB`, `> 23x` M1 Max's 48 MiB SLC). BF16 rotates 6 layers plus LM-head (`1,840 MiB = 1.80 GiB`). `GPU J/step` uses `IOReport` GPU energy, and `PSTR J/step` uses Tick-2 `AppleSMC` system power from only `2` samples per arm, so read that column as rough.

| Arm | Stream (GiB) | Median (ms/step) | Steps/s | Speedup | Eff BW (GB/s) | DCS RD GiB/step (Cut) | GPU Avg (W) | GPU (J/step) | PSTR (J/step) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_dense` | 7.6590 | 24.56 | 40.72 | 1.00x | 334.9 | 7.786 (1.00x) | 23.97 | 0.617 | 1.580 |
| `ternary_5t_checked_reg` | 1.1106 | 10.48 | 95.41 | 2.34x | 113.8 | 1.166 (6.68x) | 32.85 | 0.391 | 0.616 |
| `ternary_5t_checked_r8` | 1.1106 | 10.35 | 96.58 | 2.37x | 115.2 | 1.169 (6.66x) | 33.49 | 0.393 | 0.621 |
| `ternary_5t_checked_peel2_r8` | 1.1116 | 10.61 | 94.25 | 2.31x | 112.5 | 1.167 (6.67x) | 33.11 | 0.393 | 0.636 |
| `ternary_5t_unchecked_r8` | 1.1106 | 9.27 | 107.93 | 2.65x | 128.7 | 1.161 (6.71x) | 35.74 | 0.377 | 0.589 |
| `ternary_5t_unchecked_norot` | 1.1106 | 8.71 | 114.86 | 2.82x | 137.0 | 1.159 (6.72x) | 37.52 | 0.376 | 0.614 |
| `ternary_2b_r8` | 1.2863 | 7.49 | 133.44 | 3.28x | 184.3 | 1.330 (5.86x) | 34.72 | 0.302 | 0.511 |

## Experiment 5: Per-Shape Cold-DRAM Bandwidth and Real-Weight Metal Parity

Full 24-row per-shape dataset: `data/spark_ternary_metal_shapes.csv` (cold rings `131–250 MiB`, `24/24` P6 locked). Across all 4 real Spark W4 shapes, `5t` cuts `DCS RD` by `8.37x–8.60x`, and unpacked `2b` hits `3.05x–3.94x` speedup. `out_proj` (`2560x4096`) runs at lower speedup than `gate_up` (`10240x2560`) due to lower threadgroup count (`160` vs `640` TGs) and the `K=4096` tail path.

| Shape | 5t BPW | BF16 (us, GB/s) | 5t Checked R8 (us, Spd) | 5t Unchecked R8 (us, Spd) | 2b R8 (us, Spd) | 5t DCS Cut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `q_k_v_proj` (`6144x2560`) | 1.7875 | 95.36 (329.9 GB/s) | 41.35 (2.31x) | 35.22 (2.71x) | 26.74 (3.57x) | 8.50x |
| `out_proj` (`2560x4096`) | 1.7891 | 63.78 (328.8 GB/s) | 33.72 (1.89x) | 32.31 (1.97x) | 20.93 (3.05x) | 8.37x |
| `gate_up` (`10240x2560`) | 1.7875 | 155.41 (337.4 GB/s) | 60.33 (2.58x) | 52.17 (2.98x) | 39.43 (3.94x) | 8.60x |
| `down_proj` (`2560x10240`) | 1.7875 | 155.02 (338.2 GB/s) | 65.31 (2.37x) | 60.01 (2.58x) | 41.66 (3.72x) | 8.55x |

### Live Real-Weight Metal Parity (`18/18` Checks Across All GEMV Modes)

Full 18-row dataset: `data/spark_ternary_real_weight_parity.csv`. Every compiled GEMV kernel mode (`5t` checked r8/reg, `5t` unchecked, `5t` f32lut, `5t` peel2, `2b`, and `bf16_dense`) matches PyTorch FP32 outputs on real Spark weights.

| Real Tensor | Metal Mode | Shape | Ref RMS | Max Abs Err | RMSE | Rel RMSE | NaN / Poison |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_self_attn.q_k_v_proj` | `ternary_5t_f16lut_r8` | `6144x2560` | 0.8608 | 9.54e-07 | 2.10e-07 | 2.44e-07 | 0 / 0 |
| `L0_self_attn.q_k_v_proj` | `ternary_5t_f16lut_reg` | `6144x2560` | 0.8608 | 8.94e-07 | 1.80e-07 | 2.09e-07 | 0 / 0 |
| `L0_self_attn.q_k_v_proj` | `ternary_2b_r8` | `6144x2560` | 0.8608 | 1.10e-06 | 2.03e-07 | 2.36e-07 | 0 / 0 |
| `L0_self_attn.q_k_v_proj` | `bf16_dense` | `6144x2560` | 0.9394 | 1.01e-06 | 2.42e-07 | 2.58e-07 | 0 / 0 |
| `L35_self_attn.out_proj` | `ternary_5t_f16lut_r8` | `2560x4096` | 0.8612 | 1.07e-06 | 2.33e-07 | 2.71e-07 | 0 / 0 |
| `L35_self_attn.out_proj` | `ternary_5t_f16lut_reg` | `2560x4096` | 0.8612 | 8.34e-07 | 2.17e-07 | 2.51e-07 | 0 / 0 |
| `L35_self_attn.out_proj` | `ternary_2b_r8` | `2560x4096` | 0.8612 | 9.54e-07 | 2.27e-07 | 2.63e-07 | 0 / 0 |
| `L35_self_attn.out_proj` | `ternary_5t_unchecked_r8` | `2560x4096` | 0.8612 | 1.07e-06 | 2.33e-07 | 2.71e-07 | 0 / 0 |
| `L35_mlp.gate_proj` | `ternary_5t_f16lut_r8` | `10240x2560` | 0.6706 | 9.54e-07 | 1.63e-07 | 2.44e-07 | 0 / 0 |
| `L35_mlp.gate_proj` | `ternary_5t_f16lut_reg` | `10240x2560` | 0.6706 | 9.54e-07 | 1.42e-07 | 2.12e-07 | 0 / 0 |
| `L35_mlp.gate_proj` | `ternary_2b_r8` | `10240x2560` | 0.6706 | 9.54e-07 | 1.58e-07 | 2.36e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `ternary_5t_f16lut_r8` | `2560x10240` | 1.3333 | 2.38e-06 | 5.38e-07 | 4.03e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `ternary_5t_f16lut_reg` | `2560x10240` | 1.3333 | 2.38e-06 | 5.21e-07 | 3.91e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `ternary_2b_r8` | `2560x10240` | 1.3333 | 2.38e-06 | 5.23e-07 | 3.92e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `ternary_5t_unchecked_r8` | `2560x10240` | 1.3333 | 2.38e-06 | 5.38e-07 | 4.03e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `bf16_dense` | `2560x10240` | 1.4611 | 2.86e-06 | 7.45e-07 | 5.10e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `ternary_5t_f32lut_r8` | `2560x10240` | 1.3332 | 2.62e-06 | 5.45e-07 | 4.09e-07 | 0 / 0 |
| `L35_mlp.down_proj` | `ternary_5t_peel2_r8` | `2560x10240` | 1.3327 | 2.86e-06 | 5.45e-07 | 4.09e-07 | 0 / 0 |

## Build and Verification

Compiled binaries and mode stamps live outside this directory in `../bin/`. Switching between telemetry mode (`HAVE_M1MAX_SENSE=1`) and standalone Metal mode (`SENSE_DIR=/nonexistent`, `HAVE_M1MAX_SENSE=0`) triggers an automatic rebuild without `make clean`.

```bash
# 1. Offline verification (pure Python 3 stdlib, SHA256SUMS, 3-mode -I parity, 70-probe --fault-test)
./r4.sh

# 2. Build and run standalone Metal selftest (requires macOS Apple Silicon)
make SENSE_DIR=/nonexistent selftest
```

The energy, DCS RD, P6 and SMC columns need the MIT telemetry helper from the `sense` repository. It is not in this repository and not on the `sense` main branch yet, so fetch it by commit. Without it `bench_36l` and `bench_shapes` stop with an error.

```bash
# 3. Build with the telemetry helper and run the Metal selftest
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" selftest

# 4. Benchmarks, one CSV each (idle GPU, AC power)
mkdir -p ../bin/replay
../bin/spark_ternary_fwht512_metal bench_36l ../bin/replay/spark_ternary_metal_36l_stream.csv
../bin/spark_ternary_fwht512_metal bench_shapes ../bin/replay/spark_ternary_metal_shapes.csv

# 5. Pinned models and Python packages for the evaluator
python3 -m pip install torch==2.8.0 numpy safetensors tokenizers
hf download XHToken/Spark-X2.6-4B --revision 12ccdad6047e5a42fc84915b73ec854b50b6cba5
hf download ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 --revision 1df7822565707ead570aa3baae7352e5581b071d

# 6. spark_ternary_real_weight_parity.csv only (live Metal, 18 rows)
python3 src/run_spark_ternary_fwht512_eval.py --data-dir ../bin/replay --metal-bin ../bin/spark_ternary_fwht512_metal --scratch-dir ../bin/replay_tmp --parity-only

# 7. The other four CSVs and spark_ternary_cert.json (CPU accuracy run)
python3 src/run_spark_ternary_fwht512_eval.py --data-dir ../bin/replay --metal-bin ../bin/spark_ternary_fwht512_metal --scratch-dir ../bin/replay_tmp
```
