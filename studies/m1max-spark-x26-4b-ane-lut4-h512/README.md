# Spark-X2.6-4B 4-Bit Native ANE Execution with Kronecker H_512

This study measures native 4-bit lookup-table (`constexpr_lut_to_dense`) and Kronecker Hadamard (`H_512 = H_8 x H_64`) inference for `XHToken/Spark-X2.6-4B` (`4,112,079,360` parameters, Apache-2.0) on an Apple M1 Max 16-core Neural Engine (ANE H13).

It pairs on the exact same pinned model (`12ccdad6047e...`), published IH-4 checkpoint (`c4f277d3641f...`), and `244`-scored-token corpus (`a23fbe31d008...`) with the M1 Max Metal IH-4 study in open PR #223.

Kernel engineers and hardware researchers can use these live measurements to study 36-layer fixed-point bounds, ANE lookup-table bandwidth cliffs, Kronecker rotation cost, and BOS-token outlier rescue. The offline verifier checks that the committed numbers agree with each other. It does not rerun the hardware or the model.

## Plain-Language Summary of Key Findings

- **Exact 36-layer Q15.16 inventory (`216` matrices):** Across `180` W4 matrices and `36` `g_proj` matrices, `0/216` cross `32,767` at `A = 24`, `62/216` cross at `A = 160` (`36/36` `down_proj`, `26/36` `out_proj`), and `2/216` cross on all `248` tokens (`L22.down_proj (38,975.53), L35.down_proj (74,511.95)`).
- **BOS-token concentration (`0/216` non-BOS crossings):** Both real crossings occur only on the `4` identical BOS tokens opening the four passages (`positions 0, 73, 129, 196`), which carry `84.95%` of `L35` output energy. Excluding them drops `L35` peak to `6.78` (bound `3,044`), `L22` peak to `3.44` (bound `1,654`), and crossings to `0/216`.
- **Co-located BOS outlier on `L35.down_proj`:** Channel `4943` of `10,240` hits `166.0` on the 4 BOS tokens (`20.27x` above channel `5849` at `8.1875`) and is also the largest weight column (`2.6094`), collapsing unrotated 4-bit ANE to `2.30 dB`.
- **ANE per-row LUT4 cliff vs factored `lut4_g64_out_ps`:** Naive per-row LUTs run slower than FP16 (`1536.7` vs `1350.8 us` on `L35.down_proj`, `S = 1`). Moving scales to post-conv `mb.mul` with 64-row S63 LUTs (`2/0` ops) runs `1.92x` to `2.35x` faster than FP16. The high end is the 3-burst energy median (`575.1 us`), the low end is the single-pass shape sweep (`650.3` vs `1248.3 us`). In the energy bursts it cuts `ANE0 DCS` `3.91x` and `PSTR` energy `2.50x`.
- **Kronecker `H_512 = H_8 x H_64 + D_512` on ANE (`12/0` ops):** Factoring `H_512` uses `8.125 KiB` of Hadamard weights plus a `20.0 KiB` `D_512` tile for `K = 10,240`, matching FP64 within `max_err = 0.007402` (`11/0` ops standalone). In the `L35.down_proj` energy bursts at `S = 1`, it beats FP16 by `2.19x` on speed (`616.5 us`, against `2.13x` in the shape sweep), `2.19x` on `PSTR` (`13.75` to `20.05 mJ`), and `1.75x` on `PSVR`.
- **Pure 4-bit scalar vs trellis `IH-4`:** Without peeling, live ANE `H_512 + D_512` lifts `L35.down_proj` from `2.30 dB` (unrotated) and `13.71 dB` (`H_64`) to `26.28 dB` (all-248) and `24.92 dB` (no-BOS), trailing GPU trellis `IH-4` by `2.17` to `2.98 dB` across `L35`, `L12`, and `L19`.
- **In-graph ANE `Peel2` vs equal-footing `IH-4 + Peel2`:** Running `Peel2` (`[4943, 5849]`, `10 KiB` FP16) inside the ANE graph (`17/0` ops, `+7.4 us` at `S = 1`) reaches `33.14 dB` (all-248, combined Q15.16 `932.5`, `35.1x` headroom). On equal footing, `IH-4 + Peel2` reaches `35.34 dB` (`+2.20 dB`), and without BOS `Peel2` adds `0.06 dB` while unpeeled `IH-4` leads at `27.18 dB`.
- **Projected 180-matrix ANE sums (linear layers only):** Summing per-shape ANE latencies across all `180` W4 matrices gives `93.41 ms` (`10.71 tok/s`, `1.97x` vs FP16) at `S = 1` and `144.50 ms` (`442.90 tok/s`, `1.37x` vs FP16) at `S = 64`, cutting `ANE0 DCS` from `7.06` to `1.80 GiB`.

## Evidence Split and Execution Boundaries

This study keeps exact mathematical certificates separate from live hardware measurements:

- **Part E (Exact Bounds and References):** Exact `Fraction` binary16 `||w_i||_1` and `Q15.16` bounds (`216` rows, `data/spark_x26_4b_q15_16_36l_inventory.csv`) on `XHToken/Spark-X2.6-4B` (`12ccdad6047e...`), real BF16 activations (`PPL = 40.2696` vs receipt `40.2555`), signed `Q15.16` emulation, and FP64 `ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` (`2.193 GiB` payload).
- **Part I (Live 16-Core ANE Runs):** Native CoreML iOS 18 `MLProgram` runs on Apple M1 Max (`MacBookPro18,2`, macOS `27.2.1`, `64 GiB` unified memory, `coremltools 9.0`, `torch 2.16.0`), verified by `MLComputePlan` (`cpu_ops == 0`), output finiteness scanning (`0` non-finite), `IOReport` `ANE0 DCS` counters, and `Tick-2+` `AppleSMC` power rails (`PSTR`, `PSVR`, `PHPC`, `PMVR`).

Every live ANE arm in this study uses output-grouped LUTs (`(M//64, 1, 1, 1, 16, 1)`) with `cpu_ops == 0`. No arm tests an input-axis LUT on a Spark shape.

The choice rests on an earlier placement probe of a synthetic `12288x3072` layer with random LUT values, copied unchanged from open PR #220 into `data/hw_caps_lut_topologies.json`. CoreML planned the input-grouped `lut4_g64_in` convolution (LUT shape `(1, 48, 1, 1, 16, 1)`) on CPU (`0/1` ANE/CPU ops, `3,599.9 us`) and the output-grouped `lut4_g64_out` on ANE (`1/0`, `861.1 us`).

Open PR #221 records the same CPU fallback on small `64x128` tiles with LUT shapes `(64, 2, 1, 1, 16, 1)` and `(1, 2, 1, 1, 16, 1)`. Both are different layers from the ones measured here, so read the fallback as an expectation for Spark shapes, not a result.

## Part E: Exact 36-Layer Q15.16 Inventory (`216` Matrices)

Every linear matrix across all 36 layers (`180` W4 projections totaling `3,774,873,600` weights plus `36` `g_proj` matrices) is certified in exact rational arithmetic (`data/spark_x26_4b_q15_16_36l_inventory.csv`). Worst-row indices on both `out_proj` and `down_proj` lock onto residual row `592` in layers `0` through `14` and switch to row `407` in layers `15` through `35`.

| Projection | Shape | Matrices | Worst L1 Layer | Max FP16 L1 | Max `A=24` | Max `A=160` (`>=32768`) | Max Real Act (Layer) | Max Real Bound (`>=32768`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `q_k_v_proj` | `6144x2560` | 36 | L17 | 151.77 | 3,642.4 | 24,282.6 (0/36) | 4.875 (L20) | 680.9 (0/36) |
| `out_proj` | `2560x4096` | 36 | L19 | 326.25 | 7,829.9 | 52,199.5 (26/36) | 1.359 (L33) | 382.0 (0/36) |
| `gate_proj` | `10240x2560` | 36 | L19 | 171.25 | 4,110.0 | 27,400.1 (0/36) | 8.125 (L35) | 1,234.2 (0/36) |
| `up_proj` | `10240x2560` | 36 | L34 | 190.26 | 4,566.3 | 30,442.0 (0/36) | 8.125 (L35) | 1,145.1 (0/36) |
| `down_proj` | `2560x10240` | 36 | L12 | 631.67 | 15,160.2 | 101,067.2 (36/36) | 166.000 (L35) | 74,512.0 (2/36) |
| `g_proj` | `16x2560` | 36 | L34 | 58.03 | 1,392.7 | 9,284.3 (0/36) | 4.875 (L20) | 221.2 (0/36) |

## Part I: Live 16-Core ANE Bandwidth and Projected 36-Layer Sums

All `40` live shape-bandwidth runs (`4` real Spark W4 shapes x `S in {1, 64}` x `5` native ANE arms in `data/spark_x26_4b_ane_shape_bandwidth.csv`) execute with `0` CPU ops and `0` non-finite outputs. Tables 2 and 3 use a single pass per configuration in fixed arm order.

Factoring per-row scales out of the LUT table into `mb.mul` removes the ANE LUT-reload bottleneck across all four shapes while matching `lut4_per_row` up to binary16 LUT rounding (`<= 4.9e-4` relative on table entries).

| `S` | Shape (`MxK`) | Arm | ANE/CPU Ops | p50 (us) | Weight (MiB) | ANE0 DCS (MiB) | DCS BW (GB/s) | Speedup vs FP16 | DCS Cut |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `q_k_v_proj` (`6144x2560`) | `fp16` | `1/0` | 820.23 | 30.000 | 30.092 | 38.47 | 1.000x | 1.000x |
| 1 | `q_k_v_proj` (`6144x2560`) | `lut4_per_row` | `1/0` | 1039.50 | 7.688 | 8.203 | 8.27 | 0.789x | 3.668x |
| 1 | `q_k_v_proj` (`6144x2560`) | `lut4_g64_out_ps` | `2/0` | 426.06 | 7.515 | 7.617 | 18.75 | 1.925x | 3.950x |
| 1 | `q_k_v_proj` (`6144x2560`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 417.71 | 7.527 | 7.631 | 19.16 | 1.964x | 3.943x |
| 1 | `q_k_v_proj` (`6144x2560`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 429.83 | 7.527 | 7.640 | 18.64 | 1.908x | 3.938x |
| 1 | `out_proj` (`2560x4096`) | `fp16` | `1/0` | 631.96 | 20.000 | 20.137 | 33.41 | 1.000x | 1.000x |
| 1 | `out_proj` (`2560x4096`) | `lut4_per_row` | `1/0` | 717.77 | 5.078 | 5.384 | 7.86 | 0.880x | 3.740x |
| 1 | `out_proj` (`2560x4096`) | `lut4_g64_out_ps` | `2/0` | 345.58 | 5.006 | 5.164 | 15.67 | 1.829x | 3.900x |
| 1 | `out_proj` (`2560x4096`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 370.67 | 5.022 | 5.181 | 14.66 | 1.705x | 3.887x |
| 1 | `out_proj` (`2560x4096`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 402.92 | 5.022 | 5.192 | 13.51 | 1.568x | 3.878x |
| 1 | `gate_up_proj` (`10240x2560`) | `fp16` | `1/0` | 1207.58 | 50.000 | 50.105 | 43.51 | 1.000x | 1.000x |
| 1 | `gate_up_proj` (`10240x2560`) | `lut4_per_row` | `1/0` | 1646.94 | 12.812 | 13.635 | 8.68 | 0.733x | 3.675x |
| 1 | `gate_up_proj` (`10240x2560`) | `lut4_g64_out_ps` | `2/0` | 591.40 | 12.524 | 12.625 | 22.39 | 2.042x | 3.969x |
| 1 | `gate_up_proj` (`10240x2560`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 552.08 | 12.537 | 12.634 | 24.00 | 2.187x | 3.966x |
| 1 | `gate_up_proj` (`10240x2560`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 587.65 | 12.537 | 12.654 | 22.58 | 2.055x | 3.959x |
| 1 | `down_proj` (`2560x10240`) | `fp16` | `1/0` | 1248.29 | 50.000 | 50.334 | 42.28 | 1.000x | 1.000x |
| 1 | `down_proj` (`2560x10240`) | `lut4_per_row` | `1/0` | 1640.50 | 12.578 | 13.136 | 8.40 | 0.761x | 3.832x |
| 1 | `down_proj` (`2560x10240`) | `lut4_g64_out_ps` | `2/0` | 650.33 | 12.506 | 12.897 | 20.79 | 1.919x | 3.903x |
| 1 | `down_proj` (`2560x10240`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 611.38 | 12.533 | 12.933 | 22.18 | 2.042x | 3.892x |
| 1 | `down_proj` (`2560x10240`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 586.54 | 12.534 | 12.930 | 23.12 | 2.128x | 3.893x |
| 64 | `q_k_v_proj` (`6144x2560`) | `fp16` | `1/0` | 847.27 | 30.000 | 30.011 | 37.14 | 1.000x | 1.000x |
| 64 | `q_k_v_proj` (`6144x2560`) | `lut4_per_row` | `1/0` | 1091.94 | 7.688 | 8.130 | 7.81 | 0.776x | 3.691x |
| 64 | `q_k_v_proj` (`6144x2560`) | `lut4_g64_out_ps` | `2/0` | 526.90 | 7.515 | 7.533 | 14.99 | 1.608x | 3.984x |
| 64 | `q_k_v_proj` (`6144x2560`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 626.79 | 7.527 | 7.556 | 12.64 | 1.352x | 3.972x |
| 64 | `q_k_v_proj` (`6144x2560`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 601.65 | 7.527 | 7.552 | 13.16 | 1.408x | 3.974x |
| 64 | `out_proj` (`2560x4096`) | `fp16` | `1/0` | 663.94 | 20.000 | 20.011 | 31.60 | 1.000x | 1.000x |
| 64 | `out_proj` (`2560x4096`) | `lut4_per_row` | `1/0` | 792.06 | 5.078 | 5.283 | 6.99 | 0.838x | 3.788x |
| 64 | `out_proj` (`2560x4096`) | `lut4_g64_out_ps` | `2/0` | 431.10 | 5.006 | 5.034 | 12.24 | 1.540x | 3.975x |
| 64 | `out_proj` (`2560x4096`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 549.12 | 5.022 | 5.069 | 9.68 | 1.209x | 3.948x |
| 64 | `out_proj` (`2560x4096`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 583.94 | 5.022 | 5.070 | 9.10 | 1.137x | 3.947x |
| 64 | `gate_up_proj` (`10240x2560`) | `fp16` | `1/0` | 1306.29 | 50.000 | 50.020 | 40.15 | 1.000x | 1.000x |
| 64 | `gate_up_proj` (`10240x2560`) | `lut4_per_row` | `1/0` | 1581.83 | 12.812 | 13.566 | 8.99 | 0.826x | 3.687x |
| 64 | `gate_up_proj` (`10240x2560`) | `lut4_g64_out_ps` | `2/0` | 761.38 | 12.524 | 12.572 | 17.31 | 1.716x | 3.979x |
| 64 | `gate_up_proj` (`10240x2560`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 835.15 | 12.537 | 12.588 | 15.80 | 1.564x | 3.974x |
| 64 | `gate_up_proj` (`10240x2560`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 834.83 | 12.537 | 12.575 | 15.79 | 1.565x | 3.978x |
| 64 | `down_proj` (`2560x10240`) | `fp16` | `1/0` | 1367.40 | 50.000 | 50.026 | 38.36 | 1.000x | 1.000x |
| 64 | `down_proj` (`2560x10240`) | `lut4_per_row` | `1/0` | 1559.83 | 12.578 | 12.786 | 8.60 | 0.877x | 3.913x |
| 64 | `down_proj` (`2560x10240`) | `lut4_g64_out_ps` | `2/0` | 693.60 | 12.506 | 12.573 | 19.01 | 1.971x | 3.979x |
| 64 | `down_proj` (`2560x10240`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 1083.98 | 12.533 | 12.630 | 12.22 | 1.261x | 3.961x |
| 64 | `down_proj` (`2560x10240`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 1158.69 | 12.534 | 12.634 | 11.43 | 1.180x | 3.960x |

Table 3 sums the measured per-shape ANE latencies and `ANE0 DCS` reads across all `180` W4 matrices (`36` `q_k_v_proj`, `36` `out_proj`, `72` `gate_up_proj`, `36` `down_proj`). Attention, KV cache, `g_proj`, embeddings, `lm_head`, RMSNorm, and GeGLU are excluded, so these numbers bound the W4 linear projection path only.

| `S` | Arm | 180-Matrix Sum (ms) | Projected Linear tok/s | 180-Matrix Weight (GiB) | 180-Matrix ANE0 DCS (GiB) | Speedup vs FP16 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `fp16` | 184.16 | 5.43 | 7.0312 | 7.0584 | 1.000x |
| 1 | `lut4_per_row` | 240.90 | 4.15 | 1.7918 | 1.8982 | 0.764x |
| 1 | `lut4_g64_out_ps` | 93.77 | 10.66 | 1.7604 | 1.7904 | 1.964x |
| 1 | `h64_d64_lut4_g64_out_ps` | 90.14 | 11.09 | 1.7633 | 1.7934 | 2.043x |
| 1 | `h512_d512_lut4_g64_out_ps` | 93.41 | 10.71 | 1.7633 | 1.7954 | 1.972x |
| 64 | `fp16` | 197.68 | 323.75 | 7.0312 | 7.0343 | 1.000x |
| 64 | `lut4_per_row` | 237.87 | 269.05 | 1.7918 | 1.8749 | 0.831x |
| 64 | `lut4_g64_out_ps` | 114.28 | 560.04 | 1.7604 | 1.7678 | 1.730x |
| 64 | `h64_d64_lut4_g64_out_ps` | 141.49 | 452.34 | 1.7633 | 1.7730 | 1.397x |
| 64 | `h512_d512_lut4_g64_out_ps` | 144.50 | 442.90 | 1.7633 | 1.7721 | 1.368x |

## Part I: Fail-Closed Tick-2+ Energy on Real `L35.down_proj`

All `30` accepted bursts (`3` randomized rounds per arm at `S = 1` and `S = 64` in `data/spark_x26_4b_ane_down_proj_energy_bursts.csv` and `data/spark_x26_4b_ane_down_proj_energy.csv`) ran with `0` CPU ops and `0` non-finite outputs.

Each burst was retried up to `48` times until it passed every acceptance filter:

- valid SMC telemetry with at least `2` samples, at least `2` ticks and `0` rejected reads
- `0 < GPU < 1.5 W`, `0 < PSVR < 15 W` and `PSTR > PSVR`
- `p95 < 10,000 us`

The `PSVR` and `p95` filters act on quantities this section reports. Accepted bursts peak at `PSVR = 14.23 W` and `p95 = 3,127 us`. Rejected attempts were printed but not saved, so the number of rejections behind these `30` bursts is not known. The runner now saves each one with the filters it failed.

Quiet idle SMC telemetry measured `PSTR = 15.08 W`, `PSVR = 5.25 W`, and `PHPC+PMVR = 13.72 W` across `2` samples (`3` ticks, `0` rejected reads).

Because the uncalibrated `PHPC+PMVR` rail sum exceeds system-total `PSTR` on `18/30` bursts, Table 4 reports `PSTR` and `PSVR` directly (with `PHPC+PMVR` retained in the CSVs as a rail sum only).

| `S` | Arm | ANE/CPU | Median p50 (us) | p50 Spread (us) | ANE0 DCS (MiB) | PSTR (mJ) | PSTR Spread (mJ) | Delta PSTR (mJ) | PSVR (mJ) | GPU Range (W) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `fp16` | `1/0` | 1350.75 | 162.69 | 50.330 | 33.86 | 4.50 | 11.85 | 12.19 | 0.9695 to 1.0166 |
| 1 | `lut4_per_row` | `1/0` | 1536.69 | 117.77 | 13.094 | 36.11 | 1.96 | 8.65 | 11.82 | 0.9501 to 1.1057 |
| 1 | `lut4_g64_out_ps` | `2/0` | 575.08 | 18.30 | 12.877 | 13.56 | 2.71 | 4.15 | 6.44 | 1.1089 to 1.1923 |
| 1 | `h64_d64_lut4_g64_out_ps` | `8/0` | 613.08 | 252.04 | 12.929 | 19.86 | 9.13 | 6.39 | 8.31 | 0.9380 to 1.1515 |
| 1 | `h512_d512_lut4_g64_out_ps` | `12/0` | 616.54 | 35.69 | 12.913 | 15.45 | 6.30 | 4.27 | 6.95 | 0.9353 to 1.1384 |
| 64 | `fp16` | `1/0` | 1362.92 | 24.53 | 50.037 | 36.38 | 3.38 | 15.76 | 15.47 | 0.9341 to 1.0802 |
| 64 | `lut4_per_row` | `1/0` | 1558.58 | 22.50 | 12.761 | 40.18 | 7.84 | 16.33 | 22.25 | 0.9724 to 1.0818 |
| 64 | `lut4_g64_out_ps` | `2/0` | 721.17 | 183.50 | 12.573 | 19.61 | 8.76 | 8.56 | 10.43 | 0.9310 to 1.0506 |
| 64 | `h64_d64_lut4_g64_out_ps` | `8/0` | 1227.71 | 498.35 | 12.628 | 32.62 | 8.91 | 10.68 | 13.70 | 0.9569 to 0.9829 |
| 64 | `h512_d512_lut4_g64_out_ps` | `12/0` | 1099.62 | 515.61 | 12.627 | 30.22 | 12.08 | 10.49 | 13.38 | 0.9581 to 0.9865 |

At `S = 1`, `h512_d512_lut4_g64_out_ps` delivers `2.19x` lower latency, `2.19x` lower `PSTR` energy (`13.75` to `20.05 mJ` across 3 rounds), and `1.75x` lower `PSVR` energy than FP16.

At `S = 64`, `h512_d512_lut4_g64_out_ps` remains faster and lower-energy on median than FP16 (`1.24x` speed, `1.20x` lower `PSTR`, `1.16x` lower `PSVR`). Each burst captures `2` post-tick-2 SMC frames (`6` frames per arm), and `S = 64` rotated bursts show higher spread (`515.6 us`, overlapping FP16 on `1` of 3 rounds).

## Part I + Part E: Real-Activation Rescue, BOS Split, and In-Graph `Peel2`

Table 5 compares live 16-core ANE outputs against FP64 original-weight outputs (`data/spark_x26_4b_ane_accuracy_and_2p.csv`, `50` rows total). Casting upstream BF16 weights to binary16 yields `160.39 dB` weight SQNR on `L35.down_proj`.

Every `_peel2` arm executes both the residual LUT4 branch and the 2-column FP16 peel branch inside the ANE MIL graph (`8/0`, `13/0`, and `17/0` ANE ops, zero host FP64 addition).

| Layer | Regime | Arm | Target | ANE/CPU | Weight SQNR (dB) | Output SQNR (dB) | RMSE vs `W` | Linf vs `W` | RMSE vs `W_hat` | Q15 Res / Combined |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `L35.down_proj` | `real_248tok` | `fp16` | `live_ane` | `1/0` | 160.39 | 68.28 | 6.051e-04 | 4.452e-02 | 6.051e-04 | 74,511.9 / 74,511.9 |
| `L35.down_proj` | `real_248tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 17.26 | 2.30 | 1.204e+00 | 3.933e+02 | 2.059e-04 | 87,155.8 / 87,155.8 |
| `L35.down_proj` | `real_248tok` | `unrot_s63_g64_tier1_held` | `fp64_ref` | `0/0` | 17.97 | 4.58 | 9.262e-01 | 3.044e+02 | 0.000e+00 | 69,027.1 / 69,027.1 |
| `L35.down_proj` | `real_248tok` | `unrot_lut4_g64_out_ps_peel2` | `live_ane` | `8/0` | 17.34 | 16.98 | 2.221e-01 | 2.304e+01 | 3.974e-04 | 3,502.3 / 3,939.9 |
| `L35.down_proj` | `real_248tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 20.06 | 13.71 | 3.235e-01 | 9.454e+01 | 5.170e-04 | 15,066.5 / 15,066.5 |
| `L35.down_proj` | `real_248tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 26.28 | 7.613e-02 | 1.029e+01 | 5.114e-04 | 5,776.4 / 5,776.4 |
| `L35.down_proj` | `real_248tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.37 | 29.11 | 5.495e-02 | 1.578e+00 | 0.000e+00 | 74,801.2 / 74,801.2 |
| `L35.down_proj` | `real_248tok` | `h64_d64_lut4_g64_out_ps_peel2` | `live_ane` | `13/0` | 20.07 | 31.55 | 4.151e-02 | 2.045e+00 | 2.886e-04 | 824.0 / 1,261.6 |
| `L35.down_proj` | `real_248tok` | `h512_d512_lut4_g64_out_ps_peel2` | `live_ane` | `17/0` | 20.19 | 33.14 | 3.458e-02 | 3.168e-01 | 4.371e-04 | 494.9 / 932.5 |
| `L35.down_proj` | `real_248tok` | `ih4_tier2_published_peel2` | `fp64_ref` | `0/0` | 22.37 | 35.34 | 2.685e-02 | 2.115e-01 | 0.000e+00 | 3,034.4 / 3,472.0 |
| `L35.down_proj` | `no_bos_244tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 17.26 | 8.97 | 2.185e-01 | 1.222e+01 | 1.473e-04 | 3,560.5 / 3,560.5 |
| `L35.down_proj` | `no_bos_244tok` | `unrot_lut4_g64_out_ps_peel2` | `live_ane` | `8/0` | 17.34 | 9.12 | 2.146e-01 | 1.201e+01 | 1.805e-04 | 3,502.3 / 3,503.5 |
| `L35.down_proj` | `no_bos_244tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 20.06 | 23.28 | 4.208e-02 | 1.343e+00 | 2.100e-04 | 853.1 / 853.1 |
| `L35.down_proj` | `no_bos_244tok` | `h64_d64_lut4_g64_out_ps_peel2` | `live_ane` | `13/0` | 20.07 | 23.45 | 4.127e-02 | 1.319e+00 | 2.455e-04 | 824.0 / 825.2 |
| `L35.down_proj` | `no_bos_244tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 24.92 | 3.482e-02 | 4.372e-01 | 2.232e-04 | 514.6 / 514.6 |
| `L35.down_proj` | `no_bos_244tok` | `h512_d512_lut4_g64_out_ps_peel2` | `live_ane` | `17/0` | 20.19 | 24.98 | 3.458e-02 | 3.168e-01 | 2.560e-04 | 494.9 / 496.0 |
| `L35.down_proj` | `no_bos_244tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.37 | 27.18 | 2.687e-02 | 2.123e-01 | 0.000e+00 | 3,055.8 / 3,055.8 |
| `L35.down_proj` | `no_bos_244tok` | `ih4_tier2_published_peel2` | `fp64_ref` | `0/0` | 22.37 | 27.18 | 2.685e-02 | 2.115e-01 | 0.000e+00 | 3,034.4 / 3,035.6 |
| `L12.down_proj` | `real_248tok` | `fp16` | `live_ane` | `1/0` | 158.62 | 36.87 | 6.721e-04 | 3.173e-03 | 6.721e-04 | 419.6 / 419.6 |
| `L12.down_proj` | `real_248tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 19.68 | 17.33 | 6.379e-03 | 4.850e-01 | 1.828e-05 | 435.4 / 435.4 |
| `L12.down_proj` | `real_248tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 20.17 | 20.69 | 4.334e-03 | 5.372e-02 | 9.313e-05 | 88.5 / 88.5 |
| `L12.down_proj` | `real_248tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.20 | 20.70 | 4.324e-03 | 4.137e-02 | 9.864e-05 | 75.6 / 75.6 |
| `L12.down_proj` | `real_248tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.36 | 22.87 | 3.369e-03 | 2.986e-02 | 0.000e+00 | 418.9 / 418.9 |
| `L19.out_proj` | `real_248tok` | `fp16` | `live_ane` | `1/0` | 159.94 | 46.05 | 3.500e-04 | 2.705e-03 | 3.500e-04 | 261.3 / 261.3 |
| `L19.out_proj` | `real_248tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 19.93 | 17.96 | 8.877e-03 | 1.194e+00 | 2.177e-05 | 270.3 / 270.3 |
| `L19.out_proj` | `real_248tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 19.95 | 17.88 | 8.960e-03 | 1.319e+00 | 5.394e-05 | 284.5 / 284.5 |
| `L19.out_proj` | `real_248tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.01 | 18.66 | 8.195e-03 | 8.465e-01 | 6.113e-05 | 255.4 / 255.4 |
| `L19.out_proj` | `real_248tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.35 | 21.64 | 5.812e-03 | 1.013e-01 | 0.000e+00 | 260.3 / 260.3 |

On all `248` tokens, pure 4-bit ANE `H_512 + D_512` beats unrotated fast-ANE by `23.98 dB`, beats Tier-1 held group-64 by `21.70 dB`, and beats `H_64` by `12.57 dB` on `L35.down_proj`, while trailing GPU trellis `IH-4` by `2.83 dB` (`L35`), `2.17 dB` (`L12`), and `2.98 dB` (`L19`).

Adding in-graph `Peel2` (`[4943, 5849]`, `10 KiB` FP16) lifts `L35.down_proj` (all `248` tokens) to `16.98 dB` (unrotated), `31.55 dB` (`H_64`), and `33.14 dB` (`H_512`), exceeding unpeeled `IH-4` (`29.11 dB`) while trailing equal-footing `IH-4 + Peel2` (`35.34 dB`) by `2.20 dB`.

Excluding the `4` opening BOS tokens (`no_bos_244tok`) removes the `166.0` channel-`4943` spike (`84.95%` of `L35` output energy). On those `244` non-BOS tokens, `H_512` beats unrotated by `15.95 dB` and `H_64` by `1.64 dB`, `Peel2` adds `0.06 dB`, and unpeeled `IH-4` (`27.18 dB`, `IH-4 + Peel2` `27.18 dB`) leads `H_512 + Peel2` by `2.19 dB`.

Table 6 reports both residual-graph and combined Q15.16 L1 certificates for Astra `2^p` scaling on `L35.down_proj`. Including the peeled columns raises the `p = 0` bound from `494.9` (residual) to `932.5` (`35.1x` combined headroom).

Combined L1 certification holds through `p = 5` (`29,836.1 < 32,767`, `0` overflows). At `p = 6`, the combined bound reaches `59,672.1 > 32,767` (residual-only certified at `31,667.7` if peel is added after unscaling, empirical corpus peak `29,168.0`, `0` overflows).

On `small_bulk_0p01` (`0.01x` peeled activations), `p = 0` to `10` cuts live ANE error vs `W_hat` by `444.0x` (`fp16`), `11.38x` (`unrot`), `65.59x` (`H_64`), and `61.37x` (`H_512`), eliminating `97.5%` to `99.8%` of V022 early-zero products.

Against original `W`, `p = 10` cuts `fp16` RMSE by `444.0x` while changing `unrot` (`1.00x`), `H_64` (`1.05x`), and `H_512` (`1.08x`) only modestly because 4-bit weight quantization dominates total error. At `p = 10`, unrotated exceeds Q15.16 L1 (`36,458.5 > 32,767`), while `H_64` (`8,735.0`) and `H_512` (`5,268.8`) remain certified.

| Regime | Arm | `p` | Max Pre-Unscale | Q15 Res / Combined | V022 EZ Prods/Tok | RMSE vs `W` | RMSE vs `W_hat` | Emul Q15.16 SQNR (dB) | Overflows |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `real_248tok` | `h512_d512_lut4_g64_out_ps_peel2` | 0 | 455.750 | 494.9 / 932.5 | 16,071.5 | 3.458e-02 | 4.371e-04 | 87.85 | 0 |
| `real_248tok` | `h512_d512_lut4_g64_out_ps_peel2` | 2 | 1823.000 | 1,979.3 / 3,729.6 | 4,308.9 | 3.459e-02 | 4.295e-04 | 88.05 | 0 |
| `real_248tok` | `h512_d512_lut4_g64_out_ps_peel2` | 4 | 7292.000 | 7,917.0 / 14,918.1 | 1,142.5 | 3.459e-02 | 4.302e-04 | 88.06 | 0 |
| `real_248tok` | `h512_d512_lut4_g64_out_ps_peel2` | 5 | 14584.000 | 15,833.9 / 29,836.1 | 587.9 | 3.459e-02 | 4.305e-04 | 88.06 | 0 |
| `real_248tok` | `h512_d512_lut4_g64_out_ps_peel2` | 6 | 29168.000 | 31,667.7 / 59,672.1 | 258.9 | 3.459e-02 | 4.308e-04 | 88.06 | 0 |
| `small_bulk_0p01` | `fp16` | 0 | 0.270 | 30.5 / 30.5 | 22,246,894.9 | 7.070e-04 | 7.070e-04 | 52.90 | 0 |
| `small_bulk_0p01` | `fp16` | 10 | 277.000 | 31,169.4 / 31,169.4 | 559,398.3 | 1.592e-06 | 1.592e-06 | 91.79 | 0 |
| `small_bulk_0p01` | `unrot_lut4_g64_out_ps` | 0 | 0.090 | 35.7 / 35.7 | 2,658,186.8 | 2.214e-03 | 1.853e-05 | 51.22 | 0 |
| `small_bulk_0p01` | `unrot_lut4_g64_out_ps` | 10 | 92.062 | 36,458.5 / 36,458.5 | 13,383.5 | 2.214e-03 | 1.628e-06 | 78.85 | 0 |
| `small_bulk_0p01` | `h64_d64_lut4_g64_out_ps` | 0 | 0.255 | 8.6 / 8.6 | 1,246,194.0 | 4.460e-04 | 1.366e-04 | 52.87 | 0 |
| `small_bulk_0p01` | `h64_d64_lut4_g64_out_ps` | 10 | 262.250 | 8,735.0 / 8,735.0 | 1,912.3 | 4.237e-04 | 2.082e-06 | 80.86 | 0 |
| `small_bulk_0p01` | `h512_d512_lut4_g64_out_ps` | 0 | 0.270 | 5.2 / 5.2 | 1,116,821.6 | 3.759e-04 | 1.414e-04 | 52.85 | 0 |
| `small_bulk_0p01` | `h512_d512_lut4_g64_out_ps` | 10 | 277.500 | 5,268.8 / 5,268.8 | 1,776.8 | 3.482e-04 | 2.304e-06 | 80.85 | 0 |

Table 7 times `h512_no_peel` (`12/0` ops) against in-graph `h512_ingraph_peel2` (`17/0` ops) across `5` interleaved rounds on `L35.down_proj` (`0` CPU ops, `0` non-finite outputs). The `S = 1` delta (`+7.39 us`) sits within run-to-run timing noise.

| `S` | Graph | ANE/CPU Ops | Weight (MiB) | Median p50 (us) | Median p95 (us) | ANE0 DCS (MiB) | Peel2 Overhead |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `h512_no_peel` | `12/0` | 12.5336 | 583.71 | 662.57 | 12.916 | baseline |
| 1 | `h512_ingraph_peel2` | `17/0` | 12.5433 | 591.10 | 703.99 | 12.952 | `+7.39 us`, `+0.036 MiB` |
| 64 | `h512_no_peel` | `12/0` | 12.5336 | 1065.23 | 1143.42 | 12.625 | baseline |
| 64 | `h512_ingraph_peel2` | `17/0` | 12.5433 | 1106.38 | 1178.03 | 12.632 | `+41.15 us`, `+0.007 MiB` |

## Build, Reproduce, and Offline Verification

The native Objective-C++ runner compiles into `../bin/spark_x26_4b_ane_runner` so zero binaries sit inside this study folder. Passing `SENSE_DIR=/nonexistent` builds standalone without live telemetry. `make selftest` runs a NaN-hardened CPU-only arithmetic selftest (Kronecker `H_8 x H_64 == H_512`, S63 binary16 anti-symmetry, and RNA drift, with no CoreML model loaded).

`r4.sh` checks checksums, derived columns, ranges, orderings, and this README rebuilt from `data/`. It does not show that the measurements are true: a value changed consistently in the CSV, README and manifest still passes.

```sh
# Offline verification (pure Python 3 stdlib, Linux or macOS)
./r4.sh

# Build native CoreML runner and run CPU-only arithmetic selftest (macOS)
make build
make selftest

# Standalone zero-telemetry build
make SENSE_DIR=/nonexistent build
```

Regenerating `data/` needs an M1 Max, Xcode, both pinned model snapshots, and the MIT telemetry helper from the `sense` repository. That helper is not on the `sense` main branch yet, so fetch it by commit. Without it `smc_valid` stays `0` and the energy phase stops with an error.

```sh
# From this study folder, on macOS
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build

python3 -m pip install coremltools==9.0 numpy==2.5.5 torch==2.16.0 safetensors 'tokenizers<1' transformers
hf download XHToken/Spark-X2.6-4B --revision 12ccdad6047e5a42fc84915b73ec854b50b6cba5
hf download ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 --revision 1df7822565707ead570aa3baae7352e5581b071d
python3 src/run_spark_x26_4b_ane_study.py
```

Set `TORCH_PYTHON` if `torch` lives in a different interpreter from `coremltools`. The run rewrites every file in `data/` except the copied placement probe. Then rebuild this README with `src/verify_spark_x26_4b_ane.py --render-readme` and reseal `SHA256SUMS`.

## Scope Limitations and Falsification Boundaries

- **Per-projection accuracy vs end-to-end perplexity:** Live ANE accuracy is measured per projection (`L35.down_proj`, `L12.down_proj`, `L19.out_proj`) on real BF16 activations rather than chaining all 36 quantized layers end-to-end on ANE. Full-model ANE perplexity is not measured here.
- **In-sample `Peel2` channels:** Channels `4943` and `5849` are the top two by peak activation on the same `248` tokens the `_peel2` rows are scored on. The `33.14 dB` figure is therefore an in-sample choice. `IH-4 + Peel2` gets the same choice, but unpeeled `IH-4` does not.
- **Isolated W4 timing scope:** Table 3 sums single-pass fixed-order ANE latencies across the `180` W4 linear matrices only and omits attention, KV cache, `g_proj`, embeddings, `lm_head`, RMSNorm, and GeGLU.
- **Bit-budget footing and single diagonal seed:** Pure 4-bit scalar `H_512` trails vector trellis `IH-4` by `2.17` to `2.98 dB` across the three tested layers, and `IH-4 + Peel2` leads in-graph `H_512 + Peel2` by `2.20 dB` on equal footing. Random sign vectors `D_64` and `D_512` use one fixed seed (`20261227`), so narrow gaps (including `L19.out_proj`) reflect a single-seed draw.
- **Host platform and license boundary:** All live ANE timings, `IOReport` counters, and `AppleSMC` readings come from one M1 Max host (`MacBookPro18,2`, macOS `27.2.1`). All artifacts derive strictly from Apache-2.0 `Spark-X2.6-4B` checkpoints with zero committed model weights.
- **Falsification triggers:** Any verified run showing non-zero `cpu_ops` or non-finite outputs on any live ANE arm, any rejected SMC read or GPU power outside `(0, 1.5) W` on energy bursts, any Q15.16 inventory recomputation mismatch across the `216` matrices, or any byte mismatch between `README.md` and `data/` falsifies the claims above.
