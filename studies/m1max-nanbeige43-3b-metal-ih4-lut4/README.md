# Nanbeige4.3-3B on Apple M1 Max Metal: Dual-Loop IH-4 vs Rotated LUT4 (H64, H512, and Peel2)

This study measures activation-side `H_64` fused `IH-4` and rotated `LUT4` 4-bit weights for the Apache-2.0 dual-loop `Nanbeige/Nanbeige4.3-3B` model (revision `1839e48bbb22c1991b1b7ff53122a26d981fc82d`) and the Apache-2.0 `ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` checkpoint on Apple M1 Max Metal.

It tests three concrete questions on a third architecture. First, our Tier 1-style `LUT4` arm (1-shot RMS scales, `down_proj` not rotated) drops `L21.down_proj` to `19.30 dB` and has `6.6x` the KL divergence of `IH-4`. No published Tier 1 result is committed here to compare with. Do `H_64 + D_64 + LS3` or `H_512 + D_512 + LS3` close that gap across `44` effective recurrent layers?

Second, how does quantization error grow from Loop 1 to Loop 2? Third, how fast do fused Apple7 Metal `IH-4` and rotated `LUT4` kernels stream Nanbeige's `44` effective layers and untied `W8` head from cold LPDDR5 DRAM?

Zero model weights are committed to this study directory. All real-weight evaluations stream one layer at a time from the standard Hugging Face cache without writing a dense quantized checkpoint to disk.

## Plain-Language Overview

Nanbeige4.3-3B is a 4.17-billion-parameter dual-loop language model that runs `22` physical SwiGLU layers twice (`44` effective layer calls) with an untied `166,144 x 3072` output head. All `154` of its 4-bit matrices have input widths divisible by both `64` and `512` (`3072`, `6144`, and `10752`), so both `H_64` and `H_512` rotations fit without padding.

On M1 Max, rotating all `154` matrices with `H_64 + D_64 + LS3` closes `97.7%` of the KL gap between our Tier 1-style `LUT4` arm and published `IH-4`, but only `85.3%` of the logit-RMSE gap. `H_512 + D_512 + LS3` closes `97.0%` and `85.9%`. Each arm is one run with one diagonal seed.

The `H_64` kernel runs `1.40x` faster per modeled projection-stream step than Metal `IH-4`, with `1.52x` lower `IOReport` GPU energy. That ratio compares codec plus dispatch shape, because the `LUT4` kernels work on 2 rows per SIMDgroup and `IH-4` on 1.

On the `289`-token chat eval, `IH-4` keeps lower KL (`0.2765` vs `0.3124..0.3319`), lower logit RMSE (`1.1994` vs `1.4153..1.4495`), and higher Top-1 (`224` vs `214..223/289`), so the choice between `IH-4` (lower error) and fused `DL3` (`H_64 + D_64 + LUT4`, faster) is a speed-versus-quality trade-off.

## Part E: Exact Codec Math, Artifact Digests, and Kernel Checks

The pure-stdlib verifier (`verify_nanbeige_metal_ih4_lut4.py`) proves the exact codec math with its own code and checks that the committed receipts agree with each other and with this page. It never runs the Metal engine or the PyTorch runner. It is not a check of the kernels, and a timing or KL value changed consistently everywhere still passes.

The digests below were checked by `src/run_nanbeige43_3b_ablation.py`, and the last two bullets report live runs of `src/nanbeige_metal_ih4_lut4.mm` on the M1 Max:

- **Exact upstream and published artifacts (`data/nanbeige_artifact_cert.json`):** Both BF16 shards of `Nanbeige/Nanbeige4.3-3B` (`4,169,800,704` parameters) and `model.safetensors` of `ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` (`2,725,804,032 B` = `2.5386 GiB` tensor payload inside the `2,725,863,928 B` file, SHA-256 `a1dcaa19...`) match pinned digests.
- **Exact `289`-token chat dialogue lock:** The four-turn seed-exchange dialogue from `eval_r4_fused_receipt.json` has `290` token IDs (`289` scored next-token predictions) and exact digest `edff3d2d7f6fa725c0fc93cee905a524480465b203fc5ae4934f1b9aa5be6457`.
- **Exact Sylvester `H_64`, `FWHT-512`, `S63`, and `IH-4` integer math:** `verify_nanbeige_metal_ih4_lut4.py` proves `H_64^T = H_64` and `H_64^2 = I` over all `4,096` rational entries, integer `FWHT-512` orthogonality (`H_512^T H_512 = 512 I`), exact `S63` binary16 anti-symmetry, and deterministic `IH-4` integer decoding (`SEED = 0x9E375A5A & 0x3FFFF`, `0` mismatches).
- **Live `9/9` Metal `selftest` (`K = 3072`):** Both `-DHAVE_M1MAX_SENSE=0` and `=1` builds pass all `9/9` NaN-hardened live Metal self-tests at Nanbeige's real hidden width `K = 3072` (`ih4_ref`, `ih4_gemv`, `ih4_unpack`, `lut4_gemv`, `lut4_h64`, `fwht512_reg`, `lut4_h512`, `bf16_gemv`, `w8_head`).
- **Live real-weight Metal parity (`data/nanbeige_real_weight_metal_parity.csv`):** Across `17/17` live dispatches covering all `5` W4 projection shapes plus the untied `W8` `lm_head` (`166144x3072`), fused Metal kernels match CPU FP32 references to `4.77e-07..1.91e-06` max abs error (`rel_rmse <= 5.06e-07`).

## Part I.1: Dual-Loop 44-Layer Accuracy & 6.59x KL Collapse (`289` Tokens, Real Weights)

All `10` arms ran through all `22` real physical layers twice (`44` effective layers, with `model.norm` applied after each loop per `modeling_nanbeige.py`) on M1 Max CPU in PyTorch (`Python 3.12.15`, `PyTorch 2.16.0`). All nine quantized arms share the exact same untied `W8` `embed_tokens` (`44.1520 dB` after BF16 cast) and `lm_head` (`44.2220 dB`), isolating the `154` W4 matrices.

Our streaming M1 Max CPU forward pass reproduces the RTX 3080 Laptop receipt closely: BF16 PPL `138.74` (between RTX 8-tok `136.84` and 1-tok `139.36`), published `IH-4` PPL `119.61` vs `119.68`, Top-1 `77.51%` vs `79.24%`, KL `0.2765` vs `0.2777`, and logit RMSE `1.1994` vs `1.1962` (`data/nanbeige_44l_ablation_289tok.csv`):

| Arm (`22L x 2`, `289` Tokens) | Payload (`GiB`) | W4 / L21 `down` (`dB`) | L1 -> L2 Rel RMSE | Top-1 vs BF16 | KL / Target Align (`nats`) | Logit RMSE | Chat PPL | P1 1st Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bf16_ref` | `7.7669` | - | - | `100.00%` (`289/289`) | `0.0000` / `+0.0000` | `0.0000` | `138.74` | `4` |
| `ih4_published` | `2.5386` | `22.35` / `22.36` | `0.1596` -> `0.1856` (`1.16x`) | `77.51%` (`224/289`) | `0.2765` / `-0.4249` | `1.1994` | `119.61` | `4` |
| `lut4_unrot_down_rms` | `2.5386` | `20.34` / `19.30` | `0.6181` -> `0.4519` (`0.73x`) | `44.64%` (`129/289`) | `1.8220` / `-2.0569` | `2.9056` | `109.70` | `1` |
| `lut4_unrot_down_peel2_rms` | `2.5394` | `20.37` / `19.52` | `0.3791` -> `0.2935` (`0.77x`) | `64.71%` (`187/289`) | `0.6313` / `-0.8780` | `1.9203` | `108.42` | `4` |
| `lut4_unrot_down_ls3` | `2.5386` | `20.88` / `20.38` | `0.2265` -> `0.2336` (`1.03x`) | `74.05%` (`214/289`) | `0.4483` / `-0.6118` | `1.5110` | `117.81` | `4` |
| `lut4_unrot_down_peel2_ls3` | `2.5394` | `20.90` / `20.49` | `0.2103` -> `0.2195` (`1.04x`) | `73.70%` (`213/289`) | `0.4251` / `-0.6095` | `1.4066` | `115.39` | `4` |
| `lut4_h64_nodiag_all154_rms` | `2.5386` | `20.39` / `20.41` | `0.1914` -> `0.2182` (`1.14x`) | `72.32%` (`209/289`) | `0.3766` / `-0.4459` | `1.3855` | `129.46` | `4` |
| `lut4_h64_d64_all154_ls3` | `2.5386` | `20.91` / `20.93` | `0.1865` -> `0.2160` (`1.16x`) | `77.16%` (`223/289`) | `0.3124` / `-0.6364` | `1.4495` | `100.34` | `4` |
| `lut4_h512_d512_all154_ls3` | `2.5386` | `20.91` / `20.91` | `0.1878` -> `0.2192` (`1.17x`) | `77.16%` (`223/289`) | `0.3236` / `-0.3054` | `1.4406` | `141.29` | `4` |
| `lut4_h512_d512_peel2_ls3` | `2.5394` | `20.91` / `20.93` | `0.1873` -> `0.2168` (`1.16x`) | `74.05%` (`214/289`) | `0.3319` / `-0.3059` | `1.4153` | `142.40` | `4` |

Key mechanistic findings across all `154` matrices (`data/nanbeige_154_layer_sqnr.csv`):

- **Severe unrotated `down_proj` failure:** Leaving all `22` `down_proj` layers unrotated with 1-shot RMS (`lut4_unrot_down_rms`) drops `L21.mlp.down_proj` to the lowest weight SQNR (`19.30 dB`, `29.98x` crest, kurtosis `4.47`) and `L1.mlp.down_proj` to `19.79 dB` (`34.02x`), spiking KL `6.59x` to `1.8220`, cutting Top-1 to `129/289` (`44.64%`), and flipping `P1` (`17+25`) from `4` to `1`.
- **KL plus target-alignment identity (`log(PPL_q/PPL_p) = D_KL + target_align`):** Broken `lut4_unrot_down_rms` has lower chat PPL (`109.70`) than BF16 (`138.74`) because its negative target-alignment (`-2.0569 nats`) overpowers `+1.8220` KL (same sign on this one-seed `DL3` run, `-0.6364` vs `IH-4` `-0.4249`, seed sensitivity not measured).
- **Sub-linear dual-loop drift under rotation:** Across all four rotated `LUT4` arms (including `lut4_h64_nodiag_all154_rms`), Pass-2 hidden rel RMSE grows `1.14x..1.17x` (`0.1865..0.1914` -> `0.2160..0.2192`, matching `IH-4` `1.16x`) with inter-loop `model.norm` active (not ablation-isolated). Unrotated `LUT4` reaches `0.6181` at Pass-1 end (not layer-isolated).
- **`LS3` beats `Peel2` alone on both metrics:** `Peel2` alone closes `77.0%` of the KL gap (`0.6313`), while `LS3` (`0 B` extra) closes `88.9%` (`0.4483`). Logit RMSE falls from `2.9056` to `1.9203` and `1.5110`.
- **How much of the gap rotation closes depends on the metric:** `H_64 + D_64 + LS3` closes `97.7%` on KL and `85.3%` on logit RMSE. `H_512 + D_512 + LS3` closes `97.0%` and `85.9%`, and `+Peel2` closes `96.4%` and `87.3%`.
- **On logit RMSE an unrotated arm beats all three:** `lut4_unrot_down_peel2_ls3` leaves `down_proj` unrotated and reaches `1.4066` (`87.9%` closed) against `1.4153..1.4495` for the rotated `LS3` arms. On KL it is worse (`0.4251`, `90.4%` closed).
- **Rotated arms in detail:** Rotating all `154` matrices with `H_64 + D_64 + LS3` reaches `KL 0.3124` (`223/289` Top-1, `L21` `20.93 dB`), and `H_512 + D_512 + LS3` reaches `KL 0.3236` (`223/289` Top-1).
- **One diagonal seed per rotated arm, and a speed-versus-quality trade-off:** The spread among the three rotated `LS3` arms (`0.3124..0.3319` KL, `214..223/289` Top-1, `1.4153..1.4495` RMSE) comes from one seed and `289` tokens. We did not measure seed sensitivity, so we do not rank them. At `2.5386 GiB`, `IH-4` keeps a `+1.44 dB` W4 SQNR edge (`22.35` vs `20.91 dB`), lower KL (`0.2765`), and lower RMSE (`1.1994`).

## Part I.2: Live M1 Max Metal Bandwidth, Modeled 44L Projection Stream, and Energy

All `42/42` timed rows (`7` modeled 44L rows + `35` per-shape rows) ran on Apple M1 Max (`MacBookPro18,2`, 32-core Apple7 GPU, 48 MiB SLC, 64 GiB LPDDR5, AC power) one job at a time under a local benchmark lock, with fail-closed `GPUPH P6 = 1` (`1292.6..1295.9 MHz`), `smc_fallback = 0`, and `0` rejected SMC reads.

Headline energy comparisons use the repeatable `120 Hz` `IOReport` GPU energy counter. Because each burst captures only `2` to `3` `1 Hz` `AppleSMC` ticks, board-level `PSTR` and `PHPC + PMVR` rail sums have high run-to-run variance and are logged as secondary telemetry (`PHPC + PMVR` exceeds `PSTR` on `39/42` rows: `7/7` 44L and `32/35` shape rows).

### 1. Modeled 44-Effective-Layer (`22L x 2`) + Untied `lm_head` Stream (`data/nanbeige_metal_44l_stream.csv`)

Each modeled projection-stream step in `run_bench_44l` dispatches `308` W4 projections (`44` effective layers x `7` projections) plus the untied `W8` `(166144, 3072)` `lm_head` on constant rotating buffers with a fixed input vector (`3.6061 GiB/step` logical traffic vs `12.6812 GiB/step` BF16, excluding RMSNorm, KV attention, and SwiGLU ops).

Because this synthetic harness omits attention, normalization, and activations, all timings and energies are reported per modeled projection-stream step (`ms/step`, `steps/s`, `GPU J/step`, `GiB/step`) rather than full end-to-end token generation.

Activation-side `ih4_fused` shares `H_64` across `(q, k, v)` and `(gate, up)` (`176` `fwht64` dispatches/step), while rotated `LUT4` applies independent per-matrix diagonals (`308` dispatches/step).

Even though Nanbeige reuses `22` physical layers twice, its unique W4 layer footprint (`1.56 GiB` = `33.2x` M1 Max's 48 MiB SLC, and `5.87 GiB` = `125x` SLC in BF16) prevents inter-loop SLC caching. Our `16`-layer rotating W4 ring (`1.133 GiB` = `1,160.25 MiB` = `24.2x` SLC, `1.62 GiB` total RSS with `lm_head`, vs `1.75 GiB` BF16) confirms `SLC = 0.23%..3.09%` on all fused arms:

| 44L Metal Arm | Logical (`GiB/step`) | Median (`ms/step`) | Rate (`steps/s`) | vs BF16 | Eff (`GB/s`) | DCS RD (`GiB/step`) / SLC | Energy (`J/step` GPU / PSTR / Rail) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_dense` | `12.6812` | `40.00` | `25.00` | `1.00x` | `340.4` | `12.697` / `0.23%` | `0.966` / `2.528` / `3.018` |
| `ih4_fused` | `3.6061` | `28.20` | `35.45` | `1.42x` | `137.3` | `3.616` / `1.14%` | `1.353` / `2.034` / `2.361` |
| `ih4_unpacked_bf16` | `3.6061` | `159.42` | `6.27` | `0.25x` | `24.3` | `13.188` / `14.73%` | `4.839` / `9.944` / `11.214` |
| `lut4_fused` | `3.6061` | `19.40` | `51.54` | `2.06x` | `199.6` | `3.612` / `1.75%` | `0.879` / `1.485` / `1.646` |
| `lut4_h64_fused` | `3.6061` | `20.16` | `49.61` | `1.98x` | `192.1` | `3.618` / `2.35%` | `0.887` / `1.533` / `1.803` |
| `lut4_h512_fused` | `3.6061` | `22.23` | `44.99` | `1.80x` | `174.2` | `3.678` / `2.46%` | `0.915` / `1.695` / `1.869` |
| `lut4_h512_peel2_fused` | `3.6237` | `22.39` | `44.65` | `1.79x` | `173.8` | `3.634` / `3.09%` | `0.899` / `1.588` / `1.843` |

- **Activation-side fused `IH-4` eliminates materialization overhead:** Sharing `fwht64` across `(q, k, v)` and `(gate, up)` plus register-only decoding (`ih4_fused`) runs `5.65x` faster than unfused `ih4_unpacked_bf16` (`28.20` vs `159.42 ms/step`), cuts DRAM reads `3.65x`, and cuts `IOReport` GPU energy `3.58x`.
- **Per-block decode overhead still limits `IH-4` on Apple7:** Although `ih4_fused` cuts DRAM reads `3.51x` below BF16, its overall per-block decode, bit-unpack, and ALU overhead caps effective bandwidth at `137.3 GB/s` and raises `IOReport` GPU energy `1.40x` above BF16 (`1.353` vs `0.966 GPU J/step`).
- **Rotated `LUT4` kernels are faster and use less GPU energy in this harness:** `lut4_h64_fused` runs in `20.16` vs `28.20 ms/step` (`49.61 steps/s`, `1.98x` BF16, `1.40x` faster than `ih4_fused`) at `192.1 GB/s`, with `1.52x` lower GPU energy than `IH-4` (`0.887` vs `1.353 GPU J/step`) and `1.09x` lower than BF16.
- **What the `1.40x` compares:** It is codec plus dispatch shape, not codec alone. `LUT4` kernels handle 2 rows per SIMDgroup and `ih4_fused` handles 1. That difference may be part of the ratio on every shape. We did not run a 1-row `LUT4` kernel.
- **`FWHT-512` and `Peel2` overhead:** Zero-TGEM `lut4_h512_fused` reaches `44.99 steps/s` (`1.27x` `IH-4`, `1.48x` lower GPU energy). Adding `Peel2` across all `308` W4 dispatches adds `+0.167 ms/step` (`+0.180 ms/step` implied from per-shape medians, and `+0.000 ms/step` `down_proj`-only, within timing noise).

### 2. Per-Shape Cold-DRAM Bandwidth & Narrow-GQA Occupancy (`data/nanbeige_metal_shape_bandwidth.csv`)

Across the four tall W4 shapes (`q_proj`, `o_proj`, `gate_up`, `down_proj`, `>220 MiB` cold rings), dense BF16 sustains `319.2..359.2 GB/s`, fused `IH-4` sustains `123.0..131.7 GB/s`, `lut4_h64_fused` sustains `190.8..208.5 GB/s`, and `lut4_h512_fused` sustains `170.4..193.7 GB/s`.

On narrow GQA `k_v_proj` (`1024x3072`), 1-row-per-SIMDgroup `ih4_fused` (`256` threadgroups = `8` TGs/core, `18.56 us`) beats 2-row-per-SIMDgroup `lut4_fused` (`128` TGs = `4` TGs/core, `22.66 us`), `lut4_h64_fused` (`24.60 us`), and `lut4_h512_fused` (`32.30 us`). The likely cause is the 1-row vs 2-row dispatch shape, since the order flips only on this narrow matrix. This study did not sweep a 1-row `LUT4` kernel, so that is not proven:

| Shape (`R x K`) | Arm | Median (`us`) | Eff (`GB/s`) | vs BF16 | DCS RD (`MiB`) / SLC | Energy (`mJ` GPU / PSTR) |
|---|---|---:|---:|---:|---:|---:|
| `q_proj` (`6144x3072`) | `bf16_dense` | `108.21` | `348.9` | `1.00x` | `36.03` / `0.11%` | `2.739` / `6.399` |
| `q_proj` (`6144x3072`) | `ih4_fused` | `81.23` | `123.4` | `1.33x` | `9.58` / `0.93%` | `3.867` / `6.008` |
| `q_proj` (`6144x3072`) | `ih4_unpacked_bf16` | `438.70` | `22.9` | `0.25x` | `27.22` / `41.22%` | `14.193` / `29.737` |
| `q_proj` (`6144x3072`) | `lut4_fused` | `48.78` | `205.6` | `2.22x` | `9.58` / `2.29%` | `2.417` / `3.824` |
| `q_proj` (`6144x3072`) | `lut4_h64_fused` | `51.30` | `195.4` | `2.11x` | `9.57` / `2.77%` | `2.429` / `4.309` |
| `q_proj` (`6144x3072`) | `lut4_h512_fused` | `56.62` | `177.1` | `1.91x` | `9.61` / `2.76%` | `2.463` / `4.657` |
| `q_proj` (`6144x3072`) | `lut4_h512_peel2_fused` | `56.78` | `177.9` | `1.91x` | `9.65` / `3.94%` | `2.468` / `3.965` |
| `k_v_proj` (`1024x3072`) | `bf16_dense` | `22.38` | `281.1` | `1.00x` | `6.01` / `0.80%` | `0.451` / `1.084` |
| `k_v_proj` (`1024x3072`) | `ih4_fused` | `18.56` | `90.0` | `1.21x` | `1.61` / `4.88%` | `0.647` / `1.170` |
| `k_v_proj` (`1024x3072`) | `ih4_unpacked_bf16` | `75.63` | `22.1` | `0.30x` | `1.64` / `87.83%` | `2.333` / `4.515` |
| `k_v_proj` (`1024x3072`) | `lut4_fused` | `22.66` | `73.7` | `0.99x` | `1.61` / `2.92%` | `0.494` / `1.088` |
| `k_v_proj` (`1024x3072`) | `lut4_h64_fused` | `24.60` | `67.9` | `0.91x` | `1.61` / `4.85%` | `0.507` / `1.441` |
| `k_v_proj` (`1024x3072`) | `lut4_h512_fused` | `32.30` | `51.7` | `0.69x` | `1.60` / `4.70%` | `0.519` / `1.329` |
| `k_v_proj` (`1024x3072`) | `lut4_h512_peel2_fused` | `32.89` | `51.2` | `0.68x` | `1.61` / `6.37%` | `0.519` / `1.331` |
| `o_proj` (`3072x6144`) | `bf16_dense` | `118.25` | `319.2` | `1.00x` | `36.03` / `0.37%` | `2.673` / `5.530` |
| `o_proj` (`3072x6144`) | `ih4_fused` | `81.55` | `123.0` | `1.45x` | `9.58` / `0.88%` | `3.827` / `5.862` |
| `o_proj` (`3072x6144`) | `ih4_unpacked_bf16` | `445.45` | `22.5` | `0.27x` | `25.25` / `46.35%` | `13.941` / `27.413` |
| `o_proj` (`3072x6144`) | `lut4_fused` | `50.43` | `198.8` | `2.35x` | `9.58` / `0.57%` | `2.373` / `3.996` |
| `o_proj` (`3072x6144`) | `lut4_h64_fused` | `52.55` | `190.8` | `2.25x` | `9.57` / `1.22%` | `2.389` / `4.273` |
| `o_proj` (`3072x6144`) | `lut4_h512_fused` | `58.83` | `170.4` | `2.01x` | `9.58` / `1.21%` | `2.415` / `4.628` |
| `o_proj` (`3072x6144`) | `lut4_h512_peel2_fused` | `59.37` | `169.5` | `1.99x` | `9.61` / `1.70%` | `2.432` / `4.513` |
| `gate_up` (`10752x3072`) | `bf16_dense` | `183.91` | `359.2` | `1.00x` | `63.09` / `0.13%` | `4.801` / `9.694` |
| `gate_up` (`10752x3072`) | `ih4_fused` | `133.25` | `131.7` | `1.38x` | `16.77` / `0.48%` | `6.773` / `11.079` |
| `gate_up` (`10752x3072`) | `ih4_unpacked_bf16` | `851.73` | `20.6` | `0.22x` | `77.48` / `3.10%` | `25.737` / `60.483` |
| `gate_up` (`10752x3072`) | `lut4_fused` | `87.76` | `199.9` | `2.10x` | `16.76` / `2.52%` | `4.203` / `7.206` |
| `gate_up` (`10752x3072`) | `lut4_h64_fused` | `90.47` | `193.9` | `2.03x` | `16.77` / `2.58%` | `4.219` / `7.559` |
| `gate_up` (`10752x3072`) | `lut4_h512_fused` | `97.15` | `180.6` | `1.89x` | `16.77` / `2.58%` | `4.244` / `7.857` |
| `gate_up` (`10752x3072`) | `lut4_h512_peel2_fused` | `98.26` | `179.9` | `1.87x` | `16.88` / `3.61%` | `4.293` / `8.000` |
| `down_proj` (`3072x10752`) | `bf16_dense` | `201.19` | `328.4` | `1.00x` | `63.06` / `1.00%` | `4.864` / `11.695` |
| `down_proj` (`3072x10752`) | `ih4_fused` | `136.18` | `128.8` | `1.48x` | `16.76` / `2.89%` | `6.819` / `10.869` |
| `down_proj` (`3072x10752`) | `ih4_unpacked_bf16` | `864.71` | `20.3` | `0.23x` | `75.61` / `6.15%` | `25.804` / `60.322` |
| `down_proj` (`3072x10752`) | `lut4_fused` | `81.54` | `215.2` | `2.47x` | `16.76` / `1.95%` | `4.197` / `6.528` |
| `down_proj` (`3072x10752`) | `lut4_h64_fused` | `84.15` | `208.5` | `2.39x` | `16.76` / `2.62%` | `4.224` / `7.514` |
| `down_proj` (`3072x10752`) | `lut4_h512_fused` | `90.59` | `193.7` | `2.22x` | `16.76` / `2.68%` | `4.276` / `7.772` |
| `down_proj` (`3072x10752`) | `lut4_h512_peel2_fused` | `90.59` | `194.1` | `2.22x` | `16.80` / `3.00%` | `4.278` / `7.780` |

### 3. Live Metal Real-Weight Parity (`data/nanbeige_real_weight_metal_parity.csv`)

Each row runs the live Metal kernel directly on packed weights from `Nanbeige/Nanbeige4.3-3B` or `ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` against an FP32 CPU reference:

| Real Nanbeige Tensor | Metal Mode | Shape | Max Abs Err | RMSE | Ref RMS | Rel RMSE |
|---|---|---|---:|---:|---:|---:|
| `L0_self_attn.q_proj` | `ih4` | `6144x3072` | `5.96e-07` | `1.44e-07` | `4.88e-01` | `2.94e-07` |
| `L0_self_attn.q_proj` | `lut4_h64` | `6144x3072` | `6.11e-07` | `1.39e-07` | `4.87e-01` | `2.86e-07` |
| `L0_self_attn.q_proj` | `lut4_h512` | `6144x3072` | `7.15e-07` | `1.38e-07` | `4.88e-01` | `2.82e-07` |
| `L0_self_attn.k_proj` | `ih4` | `1024x3072` | `6.85e-07` | `1.81e-07` | `6.43e-01` | `2.82e-07` |
| `L0_self_attn.k_proj` | `lut4_h64` | `1024x3072` | `8.94e-07` | `1.85e-07` | `6.42e-01` | `2.88e-07` |
| `L0_self_attn.k_proj` | `lut4_h512` | `1024x3072` | `7.75e-07` | `1.81e-07` | `6.44e-01` | `2.82e-07` |
| `L21_self_attn.o_proj` | `ih4` | `3072x6144` | `1.43e-06` | `2.17e-07` | `5.63e-01` | `3.85e-07` |
| `L21_self_attn.o_proj` | `lut4_h64` | `3072x6144` | `1.91e-06` | `2.21e-07` | `5.61e-01` | `3.93e-07` |
| `L21_self_attn.o_proj` | `lut4_h512` | `3072x6144` | `8.34e-07` | `2.21e-07` | `5.65e-01` | `3.90e-07` |
| `L21_mlp.gate_proj` | `ih4` | `10752x3072` | `5.96e-07` | `1.03e-07` | `3.64e-01` | `2.83e-07` |
| `L21_mlp.gate_proj` | `lut4_h64` | `10752x3072` | `5.36e-07` | `1.01e-07` | `3.65e-01` | `2.78e-07` |
| `L21_mlp.gate_proj` | `lut4_h512` | `10752x3072` | `4.77e-07` | `9.89e-08` | `3.65e-01` | `2.71e-07` |
| `L21_mlp.down_proj` | `ih4` | `3072x10752` | `1.31e-06` | `3.19e-07` | `6.48e-01` | `4.92e-07` |
| `L21_mlp.down_proj` | `lut4_h64` | `3072x10752` | `1.91e-06` | `3.16e-07` | `6.49e-01` | `4.88e-07` |
| `L21_mlp.down_proj` | `lut4_h512` | `3072x10752` | `1.43e-06` | `3.27e-07` | `6.49e-01` | `5.04e-07` |
| `L21_mlp.down_proj` | `lut4_h512_peel2` | `3072x10752` | `1.43e-06` | `3.29e-07` | `6.49e-01` | `5.06e-07` |
| `lm_head` | `w8_head` | `166144x3072` | `5.96e-07` | `1.07e-07` | `3.83e-01` | `2.79e-07` |

## Reproducing and Verifying

```bash
# 1. Offline verification (12-file SHA-256 manifest + 3-mode -I parity + 63/63 fault-test)
./r4.sh

# 2. Portable build + live 9/9 Metal selftest (K=3072) without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)
make SENSE_DIR=/nonexistent build
../bin/nanbeige_metal_ih4_lut4 selftest
```

The benchmarks need the MIT telemetry helper from the `sense` repository. It is not on the `sense` main branch yet, so fetch it by commit. Without it `make build` prints a warning and `bench_44l` stops with an error.

```bash
# 3. Full build + live 9/9 Metal selftest (K=3072) with IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build
../bin/nanbeige_metal_ih4_lut4 selftest

# 4. Replay the 44L projection stream and the per-shape sweep into scratch files (requires idle GPU)
../bin/nanbeige_metal_ih4_lut4 bench_44l ../bin/replay_44l.csv
../bin/nanbeige_metal_ih4_lut4 bench_shapes ../bin/replay_shapes.csv

# 5. Rerun the 289-token CPU accuracy arms and the live Metal parity rows into a scratch folder
#    --lock-sh is optional: a wrapper script that runs GPU jobs one at a time
python3 -m pip install torch==2.16.0 numpy safetensors
hf download Nanbeige/Nanbeige4.3-3B --revision 1839e48bbb22c1991b1b7ff53122a26d981fc82d
hf download ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4 --revision 2cbcc0370a14e324f1beb58abc16e58d0d5ba527
python3 src/run_nanbeige43_3b_ablation.py --out-dir ../bin/replay --metal-bin ../bin/nanbeige_metal_ih4_lut4
```

Compiled binaries live in `../bin/` so zero binaries or weight files reside inside this study directory.
