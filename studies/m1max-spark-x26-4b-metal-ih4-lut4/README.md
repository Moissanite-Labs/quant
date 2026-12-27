# Spark-X2.6-4B on Apple M1 Max Metal: Fused IH-4 vs Rotated LUT4 (H64, H512, and Peel2)

This study measures `IH-4` and `LUT4` 4-bit weights for the Apache-2.0 `XHToken/Spark-X2.6-4B` model (revision `12ccdad6047e5a42fc84915b73ec854b50b6cba5`) and the Apache-2.0 `ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` checkpoint on Apple M1 Max Metal, answering Target C in Moissanite-Labs/kernels#52.

It answers two concrete questions. First, our Tier 1-style `LUT4` arm (1-shot RMS scales, `down_proj` not rotated) has a `13.3x` higher logit RMSE than published `IH-4` (`6.85` vs `0.515`). Do `Peel2`, `H_64`, or `H_512 + D_512` close that gap on real weights? No published Tier 1 result is committed here, so the gap is between arms of this study only. Second, how fast do fused Apple7 Metal `IH-4` and rotated `LUT4` kernels stream Spark's 36 layers from cold LPDDR5 DRAM?

Zero model weights are stored in this study directory. All real-weight evaluations stream one layer at a time from the standard Hugging Face cache, holding about `1.8 GiB` of layer variants in memory at once instead of the full `7.66 GiB` BF16 checkpoint.

## Plain-Language Overview

Spark-X2.6-4B is a 4.11-billion-parameter language model with 36 layers, head-gated grouped-query attention, and GeGLU feed-forward blocks. All 180 of its 4-bit weight matrices have input widths divisible by both `64` and `512` (`2560`, `4096`, and `10240`), so both 64-point and 512-point Walsh-Hadamard rotations fit cleanly without padding.

On M1 Max, rotating all 180 matrices recovers most of the accuracy our Tier 1-style `LUT4` arm loses. `H_64 + D_64 + LS3` closes `98.4%` of the logit-RMSE gap to `IH-4` but only `88.3%` of the KL gap, and runs `1.53x` faster per modeled projection-stream step than fused Metal `IH-4` (`1.53x` lower GPU energy). `H_512 + D_512 + LS3` closes `97.9%` of the RMSE gap and `92.0%` of the KL gap, and runs `1.35x` faster.

On the `244`-token CPU eval, `IH-4` keeps lower KL (`0.0713` vs `0.1106`) and higher Top-1 (`203` vs `193/244`), so rotated `LUT4` vs `IH-4` is a speed-versus-quality trade-off rather than a strict accuracy win.

## Part E: Exact Codec Math, Artifact Digests, and Kernel Checks

The pure-stdlib verifier (`verify_spark_metal_ih4_lut4.py`) proves the exact codec math and checks that the committed receipts agree with each other and with this page. It never runs the Metal engine or the PyTorch runner. It is not a check of the kernels, and a timing or KL value changed consistently everywhere still passes.

The digests below were checked by `src/run_spark_x26_4b_ablation.py`, and the last two bullets report live runs of `src/spark_metal_ih4_lut4.mm` on the M1 Max:

- **Exact upstream and published artifacts (`data/spark_artifact_cert.json`):** All `5/5` BF16 shards of `XHToken/Spark-X2.6-4B` (`4,112,079,360` parameters) and `model.safetensors` of `ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` (`2,354,754,560 B` = `2.1930 GiB` tensor payload inside the `2,354,830,888 B` file, SHA-256 `c4f277d3...`) match pinned digests.
- **Exact `244`-token evaluation lock:** Tokenizing the four receipt passages with BOS `0` yields lengths `[73, 56, 67, 52]` (`244` scored tokens) and exact digest `a23fbe31d0084082ee58b1a737977956056e84318f9822fe655c550d7673d8e1`.
- **Exact Sylvester `H_64`, `FWHT-512`, `S63`, and `IH-4` integer math:** `verify_spark_metal_ih4_lut4.py` verifies `H_64^T = H_64` and `H_64^2 = I` over all `4,096` rational entries, integer `FWHT-512` orthogonality (`H_512^T H_512 = 512 I`), exact `S63` binary16 anti-symmetry, and deterministic `IH-4` integer recurrence decoding (`SEED = 0x9E375A5A & 0x3FFFF`, `0` mismatches).
- **Live `9/9` Metal `selftest`:** Both `-DHAVE_M1MAX_SENSE=0` and `=1` builds pass all `9/9` NaN-hardened live Metal self-tests (`ih4_ref`, `ih4_gemv`, `ih4_unpack`, `lut4_gemv`, `lut4_h64` with `use_diag=1` and `scale=1/8`, `fwht512_reg`, `lut4_h512`, `bf16_gemv`, `w8_peel2`).
- **Live real-weight Metal parity (`data/spark_real_weight_metal_parity.csv`):** Across `13/13` live dispatches on four real Spark-X2.6-4B matrices (`ih4`, `lut4_h64`, `lut4_h512`, and `lut4_h512_peel2`), fused Metal kernels match CPU FP32 references to `1.01e-06..3.70e-06` max abs error (`rel_rmse <= 5.09e-07`). The `ref_rms` column was added later by rebuilding the same CPU references, and `rmse / ref_rms` gives back every committed `rel_rmse`.

## Part I.1: Closing the 13.3x Gap Between Our Unrotated LUT4 Arm and IH-4 (`244` Tokens, Real 36L Weights)

All `10` arms ran through all `36` real layers on M1 Max CPU in PyTorch (`Python 3.12.15`, `PyTorch 2.16.0`, BF16 linear projections and FP32 residual stream verbatim from `modeling_spark.py`). All nine quantized arms share the exact same tied `W8` embedding (`44.3083 dB` after BF16 cast vs `44.6351 dB` pre-BF16 in `quant_manifest.json`), isolating the `180` W4 matrices.

Our streaming M1 Max CPU forward pass reproduces the RTX 3080 Laptop receipt closely: BF16 PPL `40.27` vs `40.26`, published `IH-4` PPL `42.27` vs `42.17`, KL `0.0713` vs `0.0715`, and logit RMSE `0.5153` vs `0.5193` (`data/spark_36l_ablation_244tok.csv`):

| Arm (`36L`, `244` Tokens) | Payload (`GiB`) | W4 SQNR (`dB`) | L35 `down_proj` (`dB`) | PPL (`Δ%`) | Top-1 vs BF16 | KL | Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_ref` | `7.6593` | - | - | `40.27` (`+0.00%`) | `100.00%` (`244/244`) | `0.0000` | `0.0000` |
| `ih4_published` | `2.1930` | `22.35` | `22.36` | `42.27` (`+4.95%`) | `83.20%` (`203/244`) | `0.0713` | `0.5153` |
| `lut4_unrot_down_rms` | `2.1930` | `20.30` | `17.97` | `65.31` (`+62.19%`) | `61.48%` (`150/244`) | `0.4061` | `6.8483` |
| `lut4_unrot_down_peel2_rms` | `2.1941` | `20.35` | `18.71` | `47.64` (`+18.30%`) | `65.57%` (`160/244`) | `0.1894` | `3.5044` |
| `lut4_unrot_down_ls3` | `2.1930` | `20.87` | `20.14` | `44.73` (`+11.06%`) | `71.72%` (`175/244`) | `0.1236` | `2.3548` |
| `lut4_unrot_down_peel2_ls3` | `2.1941` | `20.89` | `20.38` | `43.46` (`+7.93%`) | `72.54%` (`177/244`) | `0.1124` | `1.4923` |
| `lut4_h64_nodiag_all180_rms` | `2.1930` | `20.39` | `20.41` | `42.50` (`+5.55%`) | `71.31%` (`174/244`) | `0.1169` | `0.7172` |
| `lut4_h64_d64_all180_ls3` | `2.1930` | `20.91` | `20.93` | `40.33` (`+0.16%`) | `79.10%` (`193/244`) | `0.1106` | `0.6172` |
| `lut4_h512_d512_all180_ls3` | `2.1930` | `20.91` | `20.91` | `41.29` (`+2.52%`) | `82.38%` (`201/244`) | `0.0979` | `0.6452` |
| `lut4_h512_d512_peel2_ls3` | `2.1941` | `20.91` | `20.95` | `42.36` (`+5.18%`) | `84.02%` (`205/244`) | `0.0984` | `0.6520` |

Key mechanistic findings across all `180` matrices (`data/spark_180_layer_sqnr.csv`):

- **Our Tier 1-style arm fails at `down_proj`:** Leaving `down_proj` unrotated with 1-shot RMS scaling (`lut4_unrot_down_rms`) drops Layer 35 `down_proj` to `17.97 dB` (`max |w| / row_rms = 54.63x`, `absmax = 2.6094`), driving PPL to `65.31` (`+62.19%`) and logit RMSE to `6.8483`.
- **Why `Peel2` alone stalls on unrotated `down_proj`:** Peeling 2 channels per row cuts unrotated RMS logit RMSE only to `3.5044` (`L35 down_proj` `18.71 dB`). Outliers in this matrix cluster in a few rows. Only `209` of `2,560` rows hold more than two weights above `5x` row RMS, but `2,160` of the `3,393` such weights (`63.7%`) lie beyond the two slots `Peel2` has per row (`data/spark_l35_down_proj_row_outliers.csv`). That fits the stall but does not prove the cause.
- **`LS3` helps more than `Peel2`:** Adding 3-step Lloyd-Max scaling (`LS3`, zero extra bytes) helps more than `Peel2` alone (`2.3548`), and `Peel2 + LS3` still stops at `1.4923`. On KL that last arm (`0.1124`) is already close to rotated `H_64 + D_64 + LS3` (`0.1106`).
- **How much of the gap rotation closes depends on the metric:** `H_64 + D_64 + LS3` closes `98.4%` on logit RMSE and `88.3%` on KL. `H_512 + D_512 + LS3` closes `97.9%` and `92.0%`, and `+Peel2` closes `97.8%` and `91.9%`. Applying `H_64` to all `180` matrices under RMS scaling drops logit RMSE `9.55x` (`6.8483` to `0.7172`). Adding Rademacher diagonals and `LS3` drops it `11.10x` to `0.6172` (`H_64 + D_64`), `0.6452` (`H_512 + D_512`), and `0.6520` (`+Peel2`).
- **One diagonal seed per rotated arm:** The small spread among the three rotated `LS3` arms (`0.6172..0.6520` RMSE, `193..205/244` Top-1, `40.33..42.36` PPL) comes from one diagonal seed and `244` tokens. We did not measure how it changes with the seed, so we do not rank these arms.
- **Speed-versus-quality trade-off under matched rotation:** At `2.1930 GiB`, `IH-4` keeps a real `+1.44 dB` W4 SQNR edge (`22.35` vs `20.91 dB`), lower KL (`0.0713` vs `0.0979..0.1106`), higher Top-1 than `H_64 + D_64 + LS3` (`203` vs `193/244`), and lower logit RMSE (`0.5153` vs `0.6172..0.6520`, PPL `42.27`).

## Part I.2: Live M1 Max Metal Bandwidth, Modeled 36L Projection Stream, and Energy

All `35/35` timed rows (`7` full-36L rows + `28` per-shape rows) ran on Apple M1 Max (`MacBookPro18,2`, 32-core Apple7 GPU, 48 MB SLC, 64 GiB LPDDR5, AC power) one job at a time under a local benchmark lock, with fail-closed `GPUPH P6 = 1` (`1294.2..1296.0 MHz`), `smc_fallback = 0`, and `0` rejected SMC reads.

Headline energy comparisons use the repeatable `120 Hz` `IOReport` GPU energy counter. Because each burst captures only `2` to `3` `1 Hz` `AppleSMC` ticks, board-level `PSTR` and `PHPC + PMVR` rail sums have high run-to-run variance and are logged as secondary telemetry (`PHPC + PMVR` exceeds `PSTR` on `34/35` rows: `7/7` 36L and `27/28` shape rows).

### 1. Full 36-Layer Cold-DRAM Modeled Projection + LM-Head Stream (`data/spark_metal_36l_stream.csv`)

Each modeled projection-stream step in `run_bench_36l` dispatches all `180` W4 projections, `36` BF16 `g_proj` gates, and the tied `W8` `(131072, 2560)` LM-head on constant rotating buffers with a fixed input vector (`2.1927 GiB/step` logical traffic vs `7.6590 GiB/step` BF16, excluding the `373,760 B` RMSNorm vectors, KV attention, RMSNorm, and GeGLU ops).

Because this synthetic harness excludes attention, normalization, and activations, the table reports matched-harness rates and energy per modeled projection-stream step (`ms/step`, `steps/s`, `J/step`) rather than full end-to-end token generation.

Cold-SLC rotating rings (`968 MiB` for 4-bit, `1.21 GiB` for BF16, `>12x` M1 Max's 48 MB SLC) force true LPDDR5 streaming (`SLC = 0.33%..1.43%` on all fused arms). In this table, `lut4_h512_peel2_fused` adds `Peel2` to all `180` projections (`2.2055 GiB/step`), an upper bound on `down_proj`-only `Peel2` (`2.1941 GiB`):

| 36L Metal Arm | Logical (`GiB/step`) | Median (`ms/step`) | Rate (`steps/s`) | vs BF16 | Eff (`GB/s`) | DCS RD (`GiB/step`) / SLC | Energy (`J/step` GPU / PSTR / Rail) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_dense` | `7.6590` | `25.81` | `38.74` | `1.00x` | `318.6` | `7.808` / `0.33%` | `0.652` / `1.923` / `2.714` |
| `ih4_fused` | `2.1927` | `18.01` | `55.52` | `1.43x` | `130.7` | `2.296` / `0.85%` | `0.865` / `1.780` / `1.911` |
| `ih4_unpacked_bf16` | `2.1927` | `99.02` | `10.10` | `0.26x` | `23.8` | `7.481` / `24.06%` | `3.148` / `9.189` / `9.452` |
| `lut4_fused` | `2.1927` | `11.42` | `87.57` | `2.26x` | `206.2` | `2.262` / `0.97%` | `0.557` / `1.101` / `1.170` |
| `lut4_h64_fused` | `2.1927` | `11.80` | `84.76` | `2.19x` | `199.6` | `2.262` / `1.09%` | `0.564` / `1.181` / `1.345` |
| `lut4_h512_fused` | `2.1927` | `13.30` | `75.20` | `1.94x` | `177.0` | `2.272` / `1.16%` | `0.574` / `1.316` / `1.419` |
| `lut4_h512_peel2_fused` | `2.2055` | `13.31` | `75.12` | `1.94x` | `177.9` | `2.283` / `1.43%` | `0.581` / `1.299` / `1.404` |

- **Fusing `IH-4` eliminates materialization overhead:** Stateless 4-step `uint` register decoding plus online `H_64` (`ih4_fused`) runs `5.50x` faster than unfused `ih4_unpacked_bf16` (`18.01` vs `99.02 ms/step`, `55.52` vs `10.10 steps/s`), cuts DRAM reads `3.26x`, and cuts `IOReport` GPU energy `3.64x`.
- **Per-block decode overhead limits `IH-4` on Apple7:** Although `ih4_fused` cuts DRAM reads `3.40x` below BF16, its overall per-block decode, bit-unpack, and ALU overhead caps effective bandwidth at `130.7 GB/s` and raises `IOReport` GPU energy `1.33x` above BF16 (`0.865` vs `0.652 GPU J/step`).
- **Rotated `LUT4` kernels are faster and use less GPU energy in this harness:** `lut4_h64_fused` runs in `11.80` vs `18.01 ms/step` (`84.76 steps/s`, `2.19x` BF16, `1.53x` faster than `ih4_fused`) at `199.6 GB/s`, with `1.53x` lower GPU energy than `IH-4` (`0.564` vs `0.865 GPU J/step`) and `1.16x` lower than BF16.
- **What the `1.53x` compares:** It is codec plus dispatch shape, not codec alone. `LUT4` kernels handle 2 rows per SIMDgroup and `ih4_fused` handles 1. We did not run a 1-row `LUT4` kernel, so the two effects are not separated.
- **`FWHT-512` and `Peel2` overhead:** Zero-TGEM `lut4_h512_fused` reaches `75.20 steps/s` (`1.35x` `IH-4`). Adding `Peel2` across all `180` projections implies `+0.165 ms/step` from per-shape medians (`+0.013 ms/step` for `down_proj`-only). The `+0.013 ms/step` single-run 36L stream delta lies within timing noise (`75.12 steps/s`).

### 2. Per-Shape Cold-DRAM Kernel Bandwidth (`data/spark_metal_shape_bandwidth.csv`)

Across all four Spark W4 shapes (`>220 MiB` cold rings per shape), dense BF16 sustains `328.5..337.4 GB/s`, fused `IH-4` sustains `112.4..123.1 GB/s`, `lut4_h64_fused` sustains `155.3..215.2 GB/s`, and `lut4_h512_fused` sustains `130.4..193.7 GB/s`:

| Shape (`R x K`) | Arm | Median (`us`) | Eff (`GB/s`) | vs BF16 | DCS RD (`MiB`) / SLC | Energy (`mJ` GPU / PSTR) |
|---|---|---:|---:|---:|---:|---:|
| `q_k_v_proj` (`6144x2560`) | `bf16_dense` | `95.76` | `328.5` | `1.00x` | `30.53` / `0.32%` | `2.398` / `5.521` |
| `q_k_v_proj` (`6144x2560`) | `ih4_fused` | `70.27` | `118.9` | `1.36x` | `8.29` / `1.39%` | `3.284` / `4.932` |
| `q_k_v_proj` (`6144x2560`) | `ih4_unpacked_bf16` | `367.50` | `22.7` | `0.26x` | `17.87` / `55.41%` | `12.137` / `24.043` |
| `q_k_v_proj` (`6144x2560`) | `lut4_fused` | `41.39` | `201.9` | `2.31x` | `8.18` / `2.14%` | `2.032` / `3.380` |
| `q_k_v_proj` (`6144x2560`) | `lut4_h64_fused` | `44.11` | `189.4` | `2.17x` | `8.20` / `2.44%` | `2.056` / `3.486` |
| `q_k_v_proj` (`6144x2560`) | `lut4_h512_fused` | `51.53` | `162.2` | `1.86x` | `8.26` / `2.57%` | `2.096` / `4.018` |
| `q_k_v_proj` (`6144x2560`) | `lut4_h512_peel2_fused` | `51.74` | `162.9` | `1.85x` | `8.30` / `3.87%` | `2.113` / `4.100` |
| `out_proj` (`2560x4096`) | `bf16_dense` | `63.39` | `330.8` | `1.00x` | `20.32` / `0.54%` | `1.654` / `4.055` |
| `out_proj` (`2560x4096`) | `ih4_fused` | `49.57` | `112.4` | `1.28x` | `5.55` / `3.09%` | `2.284` / `3.870` |
| `out_proj` (`2560x4096`) | `ih4_unpacked_bf16` | `240.58` | `23.1` | `0.26x` | `7.13` / `73.39%` | `8.386` / `17.173` |
| `out_proj` (`2560x4096`) | `lut4_fused` | `32.59` | `170.9` | `1.95x` | `5.48` / `1.66%` | `1.440` / `3.089` |
| `out_proj` (`2560x4096`) | `lut4_h64_fused` | `35.88` | `155.3` | `1.77x` | `5.50` / `2.57%` | `1.477` / `3.765` |
| `out_proj` (`2560x4096`) | `lut4_h512_fused` | `42.70` | `130.4` | `1.48x` | `5.54` / `2.65%` | `1.508` / `4.290` |
| `out_proj` (`2560x4096`) | `lut4_h512_peel2_fused` | `42.96` | `130.4` | `1.48x` | `5.57` / `3.58%` | `1.522` / `4.162` |
| `gate_up` (`10240x2560`) | `bf16_dense` | `155.41` | `337.4` | `1.00x` | `50.83` / `0.23%` | `4.120` / `8.396` |
| `gate_up` (`10240x2560`) | `ih4_fused` | `113.12` | `123.1` | `1.37x` | `13.91` / `0.61%` | `5.615` / `9.679` |
| `gate_up` (`10240x2560`) | `ih4_unpacked_bf16` | `702.48` | `19.8` | `0.22x` | `59.23` / `12.36%` | `21.797` / `52.906` |
| `gate_up` (`10240x2560`) | `lut4_fused` | `62.39` | `223.2` | `2.49x` | `13.61` / `2.15%` | `3.422` / `5.874` |
| `gate_up` (`10240x2560`) | `lut4_h64_fused` | `64.72` | `215.2` | `2.40x` | `13.61` / `1.03%` | `3.452` / `5.875` |
| `gate_up` (`10240x2560`) | `lut4_h512_fused` | `71.88` | `193.7` | `2.16x` | `13.66` / `1.11%` | `3.500` / `6.234` |
| `gate_up` (`10240x2560`) | `lut4_h512_peel2_fused` | `73.75` | `190.5` | `2.11x` | `13.78` / `2.36%` | `3.545` / `7.233` |
| `down_proj` (`2560x10240`) | `bf16_dense` | `157.54` | `332.8` | `1.00x` | `50.89` / `1.05%` | `4.106` / `9.348` |
| `down_proj` (`2560x10240`) | `ih4_fused` | `114.35` | `121.8` | `1.38x` | `13.91` / `2.72%` | `5.629` / `10.126` |
| `down_proj` (`2560x10240`) | `ih4_unpacked_bf16` | `707.18` | `19.7` | `0.22x` | `59.14` / `12.99%` | `21.592` / `51.757` |
| `down_proj` (`2560x10240`) | `lut4_fused` | `76.79` | `181.4` | `2.05x` | `13.71` / `1.77%` | `3.485` / `6.569` |
| `down_proj` (`2560x10240`) | `lut4_h64_fused` | `79.23` | `175.8` | `1.99x` | `13.72` / `2.64%` | `3.506` / `6.995` |
| `down_proj` (`2560x10240`) | `lut4_h512_fused` | `86.66` | `160.7` | `1.82x` | `13.76` / `2.67%` | `3.550` / `7.448` |
| `down_proj` (`2560x10240`) | `lut4_h512_peel2_fused` | `87.02` | `160.4` | `1.81x` | `13.81` / `3.23%` | `3.577` / `7.261` |

### 3. Live Metal Real-Weight Parity (`data/spark_real_weight_metal_parity.csv`)

Each row runs the live Metal kernel directly on packed weights from `XHToken/Spark-X2.6-4B` or `ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` against an FP32 CPU reference:

| Real Spark Tensor | Metal Mode | Shape | Max Abs Err | RMSE | Rel RMSE |
|---|---|---|---:|---:|---:|
| `L0_self_attn.q_k_v_proj` | `ih4` | `6144x2560` | `1.19e-06` | `2.55e-07` | `2.68e-07` |
| `L0_self_attn.q_k_v_proj` | `lut4_h64` | `6144x2560` | `1.19e-06` | `2.48e-07` | `2.60e-07` |
| `L0_self_attn.q_k_v_proj` | `lut4_h512` | `6144x2560` | `1.19e-06` | `2.47e-07` | `2.59e-07` |
| `L35_self_attn.out_proj` | `ih4` | `2560x4096` | `1.07e-06` | `2.87e-07` | `3.04e-07` |
| `L35_self_attn.out_proj` | `lut4_h64` | `2560x4096` | `1.01e-06` | `2.87e-07` | `3.05e-07` |
| `L35_self_attn.out_proj` | `lut4_h512` | `2560x4096` | `1.28e-06` | `2.89e-07` | `3.07e-07` |
| `L35_mlp.gate_proj` | `ih4` | `10240x2560` | `1.07e-06` | `1.94e-07` | `2.62e-07` |
| `L35_mlp.gate_proj` | `lut4_h64` | `10240x2560` | `1.28e-06` | `1.90e-07` | `2.58e-07` |
| `L35_mlp.gate_proj` | `lut4_h512` | `10240x2560` | `1.19e-06` | `1.93e-07` | `2.62e-07` |
| `L35_mlp.down_proj` | `ih4` | `2560x10240` | `2.86e-06` | `7.09e-07` | `4.76e-07` |
| `L35_mlp.down_proj` | `lut4_h64` | `2560x10240` | `3.70e-06` | `7.57e-07` | `5.09e-07` |
| `L35_mlp.down_proj` | `lut4_h512` | `2560x10240` | `2.86e-06` | `7.26e-07` | `4.88e-07` |
| `L35_mlp.down_proj` | `lut4_h512_peel2` | `2560x10240` | `3.58e-06` | `7.50e-07` | `5.04e-07` |

## Reproducing and Verifying

```bash
# 1. Offline verification (14-file SHA-256 manifest + 3-mode -I parity + 51/51 fault-test)
./r4.sh

# 2. Portable build + live 9/9 Metal selftest without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)
make SENSE_DIR=/nonexistent build
../bin/spark_metal_ih4_lut4 selftest
```

The benchmarks need the MIT telemetry helper from the `sense` repository. It is not on the `sense` main branch yet, so fetch it by commit. Without it `make build` prints a warning and `bench_36l` stops with an error.

```bash
# 3. Full build + live 9/9 Metal selftest with IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build
../bin/spark_metal_ih4_lut4 selftest

# 4. Replay the 36L projection stream and the per-shape sweep into scratch files (requires idle GPU)
../bin/spark_metal_ih4_lut4 bench_36l ../bin/replay_36l.csv
../bin/spark_metal_ih4_lut4 bench_shapes ../bin/replay_shapes.csv

# 5. Rerun the 244-token CPU accuracy arms and the live Metal parity rows into a scratch folder
python3 -m pip install torch==2.16.0 numpy safetensors tokenizers
hf download XHToken/Spark-X2.6-4B --revision 12ccdad6047e5a42fc84915b73ec854b50b6cba5
hf download ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 --revision 1df7822565707ead570aa3baae7352e5581b071d
mkdir -p ../bin/replay
python3 src/run_spark_x26_4b_ablation.py --data-dir ../bin/replay --metal-bin ../bin/spark_metal_ih4_lut4 --scratch-dir ../bin/replay_tmp
python3 src/count_down_proj_row_outliers.py ../bin/replay/spark_l35_down_proj_row_outliers.csv
```

Compiled binaries live in `../bin/` so zero binaries or weight files reside inside this study directory.
