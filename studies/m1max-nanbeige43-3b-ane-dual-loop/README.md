# Nanbeige4.3-3B Dual-Loop 4-Bit Native ANE Study with Kronecker H_512

This study measures native 4-bit lookup-table (`constexpr_lut_to_dense`) and Kronecker Hadamard (`H_512 = H_8 x H_64`) execution for `Nanbeige/Nanbeige4.3-3B` (`4,169,800,704` parameters, `22` physical layers looped twice to `44` effective layers, Apache-2.0) on an Apple M1 Max 16-core Neural Engine (ANE H13).

It pairs on the exact pinned model (`1839e48bbb22...`), published IH-4 checkpoint (`a1dcaa194296...`), and `289`-scored-token chat dialogue (`edff3d2d7f6f...`) with the M1 Max Metal IH-4 study in open PR #226.

Kernel engineers and hardware researchers can use these live measurements to study dual-loop Q15.16 bounds, non-BOS outlier persistence, shared-weight channel switching, ANE compiler placement rules, and power-of-2 lookup-table scaling. The offline verifier checks that the committed numbers agree with each other. It does not rerun the hardware or the model.

## Plain-Language Summary of Key Findings

- **BOS-only peeling fails on Nanbeige (`9/154` non-BOS crossings remain):** Across `154` W4 matrices, `0/154` cross `32,767` at `A = 24`, `54/154` at `A = 160`, `5/154` in Pass 1, `8/154` in Pass 2, and `9/154` in union. Excluding position 0 or all `5` BOS tokens (`0, 21, 60, 154, 189`) still leaves `9/154` crossings.
- **`L1.down_proj` non-BOS triple-sink:** `L1.down_proj` peaks at `9,728` in Pass 1 (`6,560` without BOS) and `484` in Pass 2 on channels `[2493, 4983, 6883]`, collapsing unrotated 4-bit ANE to `1.05 dB` (Pass 1) and `1.16 dB` (Pass 2).
- **`L21.down_proj` disjoint channel switching:** `L21.down_proj` (highest weight L1 at `783.24`) peaks on non-BOS tokens (`<= 1.61%` BOS energy) and switches from `[2184, 280]` in Pass 1 (`1,120`) to disjoint `[9914, 3422]` in Pass 2 (`278`).
- **`2^-5` LUT exponent shift removes the non-finites:** On `L1.down_proj` Pass 1, unit `S63` yields `3` non-finite outputs of `890,880` (`12/0` ANE/CPU ops). Shifting `S63` by `2^-5` yields `0` (`max = 29,872`) with the same op count. The run stored only these counts and maxima, so it does not show which numeric limit each element hit.
- **Width-safe `H_512` (`S <= 16,384`) and `QKV` fusion:** Packing `64 * b_blk` into `H` keeps every dim under ANE's `16,384` width limit at `S = 290` (`11/0` ops, `max_err = 0.043022`). Standalone `k_proj` (`1024x3072`) falls back to CPU at `S = 1` (`0/12`), whereas fused `qkv_fused` (`8192x3072`) runs `100%` on ANE (`12/0`, `510.4 us`).
- **Live ANE accuracy rescue (`Peel3` and union `Peel4`):** Pure `H_512` lifts `L1.down_proj` Pass 1 to `22.77 dB` (`+9.82 dB` over `H_64`), and in-graph `Peel3` (`18/0`, `18 KiB`) hits `52.01 dB` (`52.52 dB` no-BOS). On `L21.down_proj`, union `Peel4` (`19/0`, `24 KiB`, `+20.6 us`) hits `33.52` (Pass 1) and `25.49 dB` (Pass 2).
- **Modeled 44-layer linear stream (`220` fused calls/step):** Per-shape ANE sums give `129.20 ms/step` (`7.74 steps/s`, `2.20x` vs FP16) at `S = 1` and `235.86 ms/step` (`1.34x`) at `S = 64`, cutting `ANE0 DCS` from `11.77` to `2.98 GiB/step`.
- **Tick-2+ energy on `L21.down_proj` (`63.0` vs `15.8 MiB`):** At `S = 64`, `H_512` beats FP16 on medians (`1.36x` speed, `1.57x` `PSTR`, `1.16x` `PSVR`) while only `lut4_g64_out_ps` separates cleanly across 3 bursts (`H_64` and `H_512` overlap FP16). At `S = 1`, `lut4_g64_out_ps` and `H_64` separate cleanly while `H_512` overlaps FP16 on `PSTR` and `PSVR`.

## Evidence Split and Execution Boundaries

This study keeps exact mathematical certificates separate from live hardware measurements:

- **Part E (Exact Bounds and References):** Exact `Fraction` binary16 `||w_i||_1` and `Q15.16` bounds (`154` rows, `data/nanbeige43_3b_q15_16_22l_inventory.csv`) on `Nanbeige/Nanbeige4.3-3B` (`1839e48bbb22...`), real BF16 activations (`PPL = 138.7447`, RTX `136.8426` to `139.3646`), `Q15.16` emulation, and FP64 `ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` (`2.539 GiB`).
- **Part I (Live 16-Core ANE Runs):** Native CoreML iOS 18 `MLProgram` runs on Apple M1 Max (`MacBookPro18,2`, macOS `27.2.1`, `64 GiB`, `coremltools 9.0`, `torch 2.16.0`), verified via `MLComputePlan` (`cpu_ops == 0`), output finiteness scanning (`0` non-finite), `IOReport` `ANE0 DCS` and fabric counters, and `Tick-2+` `AppleSMC` (`PSTR`, `PSVR`, `PHPC`, `PMVR`).

Every production ANE arm uses output-grouped LUTs (`(M//64, 1, 1, 1, 16, 1)`) shifted by `2^-5` with per-row scales in `mb.mul`, executing with `cpu_ops == 0`. No arm tests an input-axis LUT on a Nanbeige shape.

The choice rests on an earlier placement probe of a synthetic `12288x3072` layer with random LUT values, copied unchanged from open PR #220 into `data/hw_caps_lut_topologies.json`. CoreML planned the input-grouped `lut4_g64_in` convolution (LUT shape `(1, 48, 1, 1, 16, 1)`) on CPU (`0/1` ANE/CPU ops, `3,599.9 us`) and the output-grouped `lut4_g64_out` on ANE (`1/0`, `861.1 us`).

Open PR #221 records the same CPU fallback on small `64x128` tiles with LUT shapes `(64, 2, 1, 1, 16, 1)` and `(1, 2, 1, 1, 16, 1)`. Both are different layers from the ones measured here, so read the fallback as an expectation for Nanbeige shapes, not a result.

## Part E: Exact 22-Layer Dual-Loop Q15.16 Inventory (`154` Matrices)

Every W4 projection across all `22` physical layers (`154` matrices totaling `3,148,873,728` weights, executed twice per forward pass for `308` logical calls) is certified in exact rational arithmetic (`data/nanbeige43_3b_q15_16_22l_inventory.csv`). All `44/44` residual-writing matrices (`o_proj` and `down_proj`) lock onto two residual rows: `33/44` on row `2279` and `11/44` on row `2373`.

| Projection | Shape | Physical / Calls | Worst L1 Layer | Max FP16 L1 | Max `A=160` (`>=32768`) | Max Pass-1 Act (Layer) | Max Pass-2 Act (Layer) | Crossings (P1 / P2 / Union / No-BOS) |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| `q_proj` | `6144x3072` | `22/44` | L0 | 151.42 | 24,226.5 (0/22) | 53.25 (L19) | 56.75 (L19) | `0 / 0 / 0 / 0` |
| `k_proj` | `1024x3072` | `22/44` | L0 | 264.00 | 42,240.6 (1/22) | 53.25 (L19) | 56.75 (L19) | `0 / 0 / 0 / 0` |
| `v_proj` | `1024x3072` | `22/44` | L21 | 139.00 | 22,240.6 (0/22) | 53.25 (L19) | 56.75 (L19) | `0 / 0 / 0 / 0` |
| `o_proj` | `3072x6144` | `22/44` | L21 | 725.91 | 116,146.0 (22/22) | 15.25 (L21) | 14.12 (L20) | `0 / 0 / 0 / 0` |
| `gate_proj` | `10752x3072` | `22/44` | L1 | 369.84 | 59,175.0 (6/22) | 142.00 (L21) | 141.00 (L21) | `0 / 1 / 1 / 1` |
| `up_proj` | `10752x3072` | `22/44` | L1 | 403.20 | 64,511.9 (3/22) | 142.00 (L21) | 141.00 (L21) | `1 / 2 / 2 / 2` |
| `down_proj` | `3072x10752` | `22/44` | L21 | 783.24 | 125,318.4 (22/22) | 9728.00 (L1) | 484.00 (L1) | `4 / 5 / 6 / 6` |

## Part I: ANE Compiler Placement, Bandwidth, and Modeled 44-Layer Sums

Live `MLComputePlan` checks confirm that standalone `k_proj` (`1024x3072`) falls back to CPU at `S = 1` (`0/1` FP16, `0/2` `lut4_g64_out_ps`, `0/12` `H_512`) while running `100%` on ANE at `S = 64` (`1/0`, `2/0`, `12/0`). Standalone `q_proj` (`6144x3072`, `441.8 us`) and fused `qkv_fused` (`8192x3072`, `510.4 us`) both run `100%` on ANE at `S = 1`.

All `40` live fused-shape bandwidth runs (`4` ANE-native shapes covering `100%` of the `154` W4 matrices x `S in {1, 64}` x `5` native ANE arms in `data/nanbeige43_3b_ane_shape_bandwidth.csv`) execute with `0` CPU ops and `0` non-finite outputs. Tables 2 and 3 use a single pass per configuration in fixed arm order.

Factoring per-row scales out of the LUT table into `mb.mul` removes the ANE LUT-reload bottleneck across all four shapes while matching `lut4_per_row` up to binary16 LUT rounding (`<= 4.9e-4` relative on table entries). Factoring `H_512 = H_8 x H_64 + D_512` uses `8.125 KiB` of Hadamard weights plus a `21.0 KiB` `D_512` tile for `K = 10,752`.

Both `gate_up_proj` (`10752x3072`) and `down_proj` (`3072x10752`) occupy `63.0 MiB` in FP16 (above the M1 Max `48 MiB` SLC) vs `15.8 MiB` in 4-bit native ANE. At `S = 64` on `down_proj`, FP16 reads `63.06 MiB` from DRAM (`65.86 MiB` fabric), while `H_512` reads `15.93 MiB` from DRAM (`25.29 MiB` fabric, a `9.35 MiB` fabric-minus-DCS gap consistent with SLC buffering, inferred from counters).

| `S` | Shape (`MxK`) | Arm | ANE/CPU Ops | p50 (us) | Weight (MiB) | ANE0 DCS (MiB) | ANE0 Fabric (MiB) | Speedup vs FP16 | DCS Cut |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `qkv_fused` (`8192x3072`) | `fp16` | `1/0` | 1154.38 | 48.000 | 48.099 | 48.394 | 1.000x | 1.000x |
| 1 | `qkv_fused` (`8192x3072`) | `lut4_per_row` | `1/0` | 1363.23 | 12.250 | 12.915 | 13.209 | 0.847x | 3.724x |
| 1 | `qkv_fused` (`8192x3072`) | `lut4_g64_out_ps` | `2/0` | 608.38 | 12.020 | 12.143 | 12.443 | 1.897x | 3.961x |
| 1 | `qkv_fused` (`8192x3072`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 542.52 | 12.033 | 12.172 | 12.447 | 2.128x | 3.952x |
| 1 | `qkv_fused` (`8192x3072`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 548.44 | 12.033 | 12.161 | 12.448 | 2.105x | 3.955x |
| 1 | `o_proj` (`3072x6144`) | `fp16` | `1/0` | 947.17 | 36.000 | 36.192 | 36.591 | 1.000x | 1.000x |
| 1 | `o_proj` (`3072x6144`) | `lut4_per_row` | `1/0` | 1140.90 | 9.094 | 9.493 | 9.920 | 0.830x | 3.813x |
| 1 | `o_proj` (`3072x6144`) | `lut4_g64_out_ps` | `2/0` | 453.06 | 9.007 | 9.208 | 9.599 | 2.091x | 3.930x |
| 1 | `o_proj` (`3072x6144`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 416.35 | 9.027 | 9.211 | 9.595 | 2.275x | 3.929x |
| 1 | `o_proj` (`3072x6144`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 490.92 | 9.027 | 9.255 | 9.631 | 1.929x | 3.911x |
| 1 | `gate_up_proj` (`10752x3072`) | `fp16` | `1/0` | 1459.85 | 63.000 | 63.098 | 63.393 | 1.000x | 1.000x |
| 1 | `gate_up_proj` (`10752x3072`) | `lut4_per_row` | `1/0` | 1660.65 | 16.078 | 16.922 | 17.212 | 0.879x | 3.729x |
| 1 | `gate_up_proj` (`10752x3072`) | `lut4_g64_out_ps` | `2/0` | 605.75 | 15.776 | 15.891 | 16.187 | 2.410x | 3.971x |
| 1 | `gate_up_proj` (`10752x3072`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 618.83 | 15.789 | 15.911 | 16.202 | 2.359x | 3.966x |
| 1 | `gate_up_proj` (`10752x3072`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 606.60 | 15.789 | 15.919 | 16.212 | 2.407x | 3.964x |
| 1 | `down_proj` (`3072x10752`) | `fp16` | `1/0` | 1438.94 | 63.000 | 63.335 | 63.862 | 1.000x | 1.000x |
| 1 | `down_proj` (`3072x10752`) | `lut4_per_row` | `1/0` | 1783.73 | 15.844 | 16.395 | 16.947 | 0.807x | 3.863x |
| 1 | `down_proj` (`3072x10752`) | `lut4_g64_out_ps` | `2/0` | 653.44 | 15.757 | 16.138 | 16.659 | 2.202x | 3.925x |
| 1 | `down_proj` (`3072x10752`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 675.65 | 15.786 | 16.192 | 16.710 | 2.130x | 3.912x |
| 1 | `down_proj` (`3072x10752`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 683.85 | 15.786 | 16.193 | 16.718 | 2.104x | 3.911x |
| 64 | `qkv_fused` (`8192x3072`) | `fp16` | `1/0` | 1229.35 | 48.000 | 48.004 | 48.587 | 1.000x | 1.000x |
| 64 | `qkv_fused` (`8192x3072`) | `lut4_per_row` | `1/0` | 1519.04 | 12.250 | 12.822 | 15.415 | 0.809x | 3.744x |
| 64 | `qkv_fused` (`8192x3072`) | `lut4_g64_out_ps` | `2/0` | 699.12 | 12.020 | 12.052 | 14.624 | 1.758x | 3.983x |
| 64 | `qkv_fused` (`8192x3072`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 816.44 | 12.033 | 12.063 | 16.151 | 1.506x | 3.979x |
| 64 | `qkv_fused` (`8192x3072`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 819.33 | 12.033 | 12.069 | 16.145 | 1.500x | 3.978x |
| 64 | `o_proj` (`3072x6144`) | `fp16` | `1/0` | 994.29 | 36.000 | 36.006 | 36.962 | 1.000x | 1.000x |
| 64 | `o_proj` (`3072x6144`) | `lut4_per_row` | `1/0` | 1184.58 | 9.094 | 9.303 | 10.282 | 0.839x | 3.870x |
| 64 | `o_proj` (`3072x6144`) | `lut4_g64_out_ps` | `2/0` | 571.19 | 9.007 | 9.035 | 9.984 | 1.741x | 3.985x |
| 64 | `o_proj` (`3072x6144`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 749.77 | 9.027 | 9.086 | 13.027 | 1.326x | 3.963x |
| 64 | `o_proj` (`3072x6144`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 768.46 | 9.027 | 9.083 | 13.031 | 1.294x | 3.964x |
| 64 | `gate_up_proj` (`10752x3072`) | `fp16` | `1/0` | 1549.08 | 63.000 | 63.006 | 64.912 | 1.000x | 1.000x |
| 64 | `gate_up_proj` (`10752x3072`) | `lut4_per_row` | `1/0` | 2464.92 | 16.078 | 16.887 | 20.090 | 0.628x | 3.731x |
| 64 | `gate_up_proj` (`10752x3072`) | `lut4_g64_out_ps` | `2/0` | 1113.44 | 15.776 | 15.847 | 19.018 | 1.391x | 3.976x |
| 64 | `gate_up_proj` (`10752x3072`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 1144.04 | 15.789 | 15.863 | 20.570 | 1.354x | 3.972x |
| 64 | `gate_up_proj` (`10752x3072`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 1154.17 | 15.789 | 15.864 | 20.558 | 1.342x | 3.972x |
| 64 | `down_proj` (`3072x10752`) | `fp16` | `1/0` | 1854.65 | 63.000 | 63.062 | 65.857 | 1.000x | 1.000x |
| 64 | `down_proj` (`3072x10752`) | `lut4_per_row` | `1/0` | 2269.33 | 15.844 | 16.164 | 18.927 | 0.817x | 3.901x |
| 64 | `down_proj` (`3072x10752`) | `lut4_g64_out_ps` | `2/0` | 1038.33 | 15.757 | 15.857 | 18.685 | 1.786x | 3.977x |
| 64 | `down_proj` (`3072x10752`) | `h64_d64_lut4_g64_out_ps` | `8/0` | 1370.90 | 15.786 | 15.908 | 23.974 | 1.353x | 3.964x |
| 64 | `down_proj` (`3072x10752`) | `h512_d512_lut4_g64_out_ps` | `12/0` | 1464.25 | 15.786 | 15.934 | 25.288 | 1.267x | 3.958x |

Table 3 sums per-shape ANE latencies and `ANE0 DCS` reads across all `220` fused W4 calls per modeled projection-stream step (`44` `qkv_fused`, `44` `o_proj`, `88` `gate_up_proj`, `44` `down_proj`, covering `308` logical calls across both loops). Attention, KV cache, untied W8 embeddings and `lm_head`, RMSNorm, and SwiGLU are excluded, so these numbers bound the linear stream only.

| `S` | Arm | Modeled Sum (ms/step) | Modeled Rate | Unique 154-W4 (GiB) | Streamed 220-Call (GiB/step) | ANE0 DCS (GiB/step) | Speedup vs FP16 |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `fp16` | 284.25 | 3.52 steps/s | 5.8652 | 11.7305 | 11.7658 | 1.000x |
| 1 | `lut4_per_row` | 334.80 | 2.99 steps/s | 1.4898 | 2.9796 | 3.1216 | 0.849x |
| 1 | `lut4_g64_out_ps` | 128.76 | 7.77 steps/s | 1.4682 | 2.9363 | 2.9765 | 2.208x |
| 1 | `h64_d64_lut4_g64_out_ps` | 126.38 | 7.91 steps/s | 1.4700 | 2.9401 | 2.9819 | 2.249x |
| 1 | `h512_d512_lut4_g64_out_ps` | 129.20 | 7.74 steps/s | 1.4700 | 2.9401 | 2.9841 | 2.200x |
| 64 | `fp16` | 315.76 | 202.68 linear-tok/s | 5.8652 | 11.7305 | 11.7341 | 1.000x |
| 64 | `lut4_per_row` | 435.72 | 146.88 linear-tok/s | 1.4898 | 2.9796 | 3.0965 | 0.725x |
| 64 | `lut4_g64_out_ps` | 199.56 | 320.70 linear-tok/s | 1.4682 | 2.9363 | 2.9493 | 1.582x |
| 64 | `h64_d64_lut4_g64_out_ps` | 229.91 | 278.37 linear-tok/s | 1.4700 | 2.9401 | 2.9555 | 1.373x |
| 64 | `h512_d512_lut4_g64_out_ps` | 235.86 | 271.35 linear-tok/s | 1.4700 | 2.9401 | 2.9569 | 1.339x |

## Part I: Fail-Closed Tick-2+ Energy on Real `L21.down_proj`

All `30` accepted randomized bursts (`3` rounds per arm at `S = 1` and `S = 64` in `data/nanbeige43_3b_ane_down_proj_energy_bursts.csv` and `data/nanbeige43_3b_ane_down_proj_energy.csv`) ran with `0` CPU ops and `0` non-finite outputs.

Each burst was retried up to `48` times until it passed every acceptance filter:

- valid SMC telemetry with at least `2` samples, at least `2` ticks and `0` rejected reads
- `0 < GPU < 1.5 W`, `0 < PSVR < 17 W` and `PSTR > PSVR`
- `p50 < 2,200 us` at `S = 1` or `p50 < 2,800 us` at `S = 64`
- `p95 < 5,000 us`

The latency and `PSVR` filters act on quantities this section reports, so slow or high-power bursts were excluded by design and the medians below could be low. Accepted bursts peak at `p50 = 1,820 us` (`S = 1`), `p50 = 1,897 us` (`S = 64`), `p95 = 2,767 us` and `PSVR = 16.58 W`.

Rejected attempts were printed but not saved, so neither their number nor their reasons are known for these `30` bursts. The runner now saves each one with the filters it failed.

Quiet idle SMC telemetry measured `PSTR = 10.28 W`, `PSVR = 1.68 W`, and `PHPC+PMVR = 6.33 W` across `2` samples (`3` ticks, `0` rejected reads).

Because the uncalibrated `PHPC+PMVR` rail sum exceeds system-total `PSTR` on `23/30` bursts, Table 4 reports `PSTR` and `PSVR` directly (with `PHPC+PMVR` retained in the CSVs as a rail sum only).

| `S` | Arm | ANE/CPU | Median p50 (us) | p50 Spread (us) | ANE0 DCS (MiB) | PSTR (mJ) | PSTR Spread (mJ) | Delta PSTR (mJ) | PSVR (mJ) | GPU Range (W) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `fp16` | `1/0` | 1472.77 | 16.35 | 63.330 | 28.32 | 24.95 | 12.79 | 11.80 | 0.0491 to 0.3269 |
| 1 | `lut4_per_row` | `1/0` | 1813.67 | 14.36 | 16.380 | 31.62 | 42.07 | 12.63 | 21.05 | 0.0516 to 0.3089 |
| 1 | `lut4_g64_out_ps` | `2/0` | 658.88 | 5.46 | 16.142 | 13.99 | 4.58 | 6.23 | 6.93 | 0.0515 to 0.2301 |
| 1 | `h64_d64_lut4_g64_out_ps` | `8/0` | 677.12 | 24.02 | 16.181 | 12.51 | 2.48 | 5.26 | 5.53 | 0.0539 to 0.1093 |
| 1 | `h512_d512_lut4_g64_out_ps` | `12/0` | 891.15 | 580.88 | 16.189 | 29.13 | 12.93 | 15.27 | 8.07 | 0.1266 to 0.3432 |
| 64 | `fp16` | `1/0` | 1646.35 | 35.97 | 63.003 | 39.16 | 5.88 | 22.28 | 18.07 | 0.1479 to 1.3047 |
| 64 | `lut4_per_row` | `1/0` | 1878.96 | 18.43 | 16.048 | 45.51 | 7.83 | 25.60 | 28.32 | 0.0855 to 0.3092 |
| 64 | `lut4_g64_out_ps` | `2/0` | 799.62 | 14.96 | 15.816 | 22.97 | 10.19 | 14.01 | 11.51 | 0.0613 to 0.5639 |
| 64 | `h64_d64_lut4_g64_out_ps` | `8/0` | 1149.92 | 9.65 | 15.870 | 26.17 | 15.68 | 13.83 | 15.98 | 0.1675 to 0.2112 |
| 64 | `h512_d512_lut4_g64_out_ps` | `12/0` | 1214.35 | 221.18 | 15.866 | 24.99 | 22.55 | 12.06 | 15.54 | 0.0615 to 0.2685 |

At `S = 1`, `lut4_g64_out_ps` (`2.24x` speed, `2.02x` lower `PSTR`, `1.70x` lower `PSVR`) and `H_64` (`2.18x` speed, `2.26x` lower `PSTR`, `2.13x` lower `PSVR`) separate cleanly below FP16 across all 3 bursts.

On `S = 1`, `h512_d512_lut4_g64_out_ps` beats FP16 on median speed (`1.65x`) and median `PSVR` (`1.46x`), while its 3-burst `PSTR` (`19.00` to `31.94 mJ`) and `PSVR` (`7.36` to `16.54 mJ`) both overlap FP16 (`26.93` to `51.88 mJ` `PSTR`, `10.80` to `26.28 mJ` `PSVR`).

At `S = 64`, all three factored W4 arms beat FP16 on medians (`lut4_g64_out_ps` `2.06x` speed / `1.70x` `PSTR`, `H_64` `1.43x` / `1.50x`, `H_512` `1.36x` / `1.57x` / `1.16x` `PSVR`).

Across the 3 `S = 64` bursts, only `lut4_g64_out_ps` (`16.69` to `26.88 mJ` `PSTR`, `9.80` to `14.03 mJ` `PSVR`) separates cleanly below FP16 (`39.14` to `45.02 mJ`, `16.49` to `20.88 mJ`). Both `H_64` (`24.35` to `40.03 mJ`, `13.73` to `19.55 mJ`) and `H_512` (`21.98` to `44.53 mJ`, `13.10` to `20.99 mJ`) overlap FP16.

## Part I + Part E: Dual-Loop Rescue, Non-BOS Persistence, and In-Graph Peel

Table 5 compares live 16-core ANE outputs against FP64 original-weight outputs (`data/nanbeige43_3b_ane_accuracy_and_2p.csv`, `72` rows total). Casting upstream BF16 weights to binary16 yields `157.76 dB` weight SQNR on `L21.down_proj`. Every `_peel2`, `_peel3`, and `_peel4` arm executes both branches inside the ANE MIL graph (`9/0` to `19/0` ops, zero host FP64 addition).

| Layer | Regime | Arm | Target | ANE/CPU | Weight SQNR (dB) | Output SQNR (dB) | RMSE vs `W` | RMSE vs `W_hat` | Q15 Res / Combined |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `L1.down_proj` | `pass1_290tok` | `fp16` | `live_ane` | `1/0` | 159.29 | 73.79 | 8.049e-03 | 8.049e-03 | 4,893,928.7 / 4,893,928.7 |
| `L1.down_proj` | `pass1_290tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 19.43 | 1.05 | 3.490e+01 | 2.481e-03 | 5,103,572.3 / 5,103,572.3 |
| `L1.down_proj` | `pass1_290tok` | `unrot_s63_g64_tier1_held` | `fp64_ref` | `0/0` | 19.79 | 3.55 | 2.617e+01 | 0.000e+00 | 4,766,886.1 / 4,766,886.1 |
| `L1.down_proj` | `pass1_290tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 20.17 | 12.95 | 8.871e+00 | 6.437e-03 | 689,289.4 / 689,289.4 |
| `L1.down_proj` | `pass1_290tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 22.77 | 2.865e+00 | 1.564e-02 | 253,135.7 / 253,135.7 |
| `L1.down_proj` | `pass1_290tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.35 | 26.31 | 1.905e+00 | 0.000e+00 | 4,881,472.4 / 4,881,472.4 |
| `L1.down_proj` | `pass1_290tok` | `unrot_lut4_g64_out_ps_peel3` | `live_ane` | `9/0` | 19.50 | 34.78 | 7.183e-01 | 7.079e-03 | 211,827.6 / 242,127.6 |
| `L1.down_proj` | `pass1_290tok` | `h64_d64_lut4_g64_out_ps_peel3` | `live_ane` | `14/0` | 20.18 | 46.19 | 1.932e-01 | 1.144e-02 | 28,825.0 / 59,124.9 |
| `L1.down_proj` | `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel3` | `live_ane` | `18/0` | 20.20 | 52.01 | 9.884e-02 | 3.992e-03 | 12,378.7 / 42,678.7 |
| `L1.down_proj` | `pass1_290tok` | `ih4_tier2_published_peel3` | `fp64_ref` | `0/0` | 22.36 | 54.53 | 7.396e-02 | 0.000e+00 | 202,611.8 / 232,911.8 |
| `L1.down_proj` | `pass1_no_bos_285tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 19.43 | 1.05 | 1.922e+01 | 1.520e-03 | 3,441,553.7 / 3,441,553.7 |
| `L1.down_proj` | `pass1_no_bos_285tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 22.71 | 1.588e+00 | 4.510e-03 | 168,878.1 / 168,878.1 |
| `L1.down_proj` | `pass1_no_bos_285tok` | `h512_d512_lut4_g64_out_ps_peel3` | `live_ane` | `18/0` | 20.20 | 52.52 | 5.130e-02 | 2.511e-03 | 6,279.9 / 26,102.9 |
| `L1.down_proj` | `pass1_no_bos_285tok` | `ih4_tier2_published_peel3` | `fp64_ref` | `0/0` | 22.36 | 54.99 | 3.861e-02 | 0.000e+00 | 121,366.5 / 141,189.5 |
| `L1.down_proj` | `pass2_290tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 19.43 | 1.16 | 1.940e+00 | 5.297e-04 | 253,919.6 / 253,919.6 |
| `L1.down_proj` | `pass2_290tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 22.64 | 1.637e-01 | 9.064e-04 | 13,595.1 / 13,595.1 |
| `L1.down_proj` | `pass2_290tok` | `h512_d512_lut4_g64_out_ps_peel3` | `live_ane` | `18/0` | 20.20 | 38.11 | 2.755e-02 | 5.300e-04 | 1,460.8 / 2,926.9 |
| `L1.down_proj` | `pass2_290tok` | `ih4_tier2_published_peel3` | `fp64_ref` | `0/0` | 22.36 | 40.28 | 2.146e-02 | 0.000e+00 | 17,427.7 / 18,893.8 |
| `L21.down_proj` | `pass1_290tok` | `fp16` | `live_ane` | `1/0` | 157.76 | 74.31 | 6.038e-03 | 6.038e-03 | 877,228.2 / 877,228.2 |
| `L21.down_proj` | `pass1_290tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 18.94 | 5.43 | 1.679e+01 | 4.590e-03 | 955,393.2 / 955,393.2 |
| `L21.down_proj` | `pass1_290tok` | `unrot_s63_g64_tier1_held` | `fp64_ref` | `0/0` | 19.30 | 5.99 | 1.573e+01 | 0.000e+00 | 830,776.2 / 830,776.2 |
| `L21.down_proj` | `pass1_290tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 20.17 | 25.42 | 1.680e+00 | 8.941e-03 | 141,738.1 / 141,738.1 |
| `L21.down_proj` | `pass1_290tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 27.42 | 1.334e+00 | 1.033e-02 | 67,133.1 / 67,133.1 |
| `L21.down_proj` | `pass1_290tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.36 | 28.95 | 1.120e+00 | 0.000e+00 | 876,412.9 / 876,412.9 |
| `L21.down_proj` | `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel2` | `live_ane` | `17/0` | 20.20 | 33.53 | 6.608e-01 | 8.712e-03 | 19,672.7 / 22,021.7 |
| `L21.down_proj` | `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | `live_ane` | `19/0` | 20.20 | 33.52 | 6.609e-01 | 8.892e-03 | 19,629.4 / 22,042.1 |
| `L21.down_proj` | `pass1_290tok` | `ih4_tier2_published_peel4` | `fp64_ref` | `0/0` | 22.37 | 35.98 | 4.980e-01 | 0.000e+00 | 250,925.8 / 253,338.5 |
| `L21.down_proj` | `pass2_290tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 18.94 | 15.28 | 2.042e+00 | 3.062e-03 | 237,142.3 / 237,142.3 |
| `L21.down_proj` | `pass2_290tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 20.17 | 24.23 | 7.292e-01 | 3.966e-03 | 36,120.9 / 36,120.9 |
| `L21.down_proj` | `pass2_290tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.19 | 24.23 | 7.290e-01 | 4.581e-03 | 17,775.9 / 17,775.9 |
| `L21.down_proj` | `pass2_290tok` | `h512_d512_lut4_g64_out_ps_peel2` | `live_ane` | `17/0` | 20.20 | 24.30 | 7.227e-01 | 5.155e-03 | 17,611.7 / 17,829.1 |
| `L21.down_proj` | `pass2_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | `live_ane` | `19/0` | 20.20 | 25.49 | 6.302e-01 | 4.522e-03 | 15,346.1 / 15,814.5 |
| `L21.down_proj` | `pass2_290tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.36 | 26.51 | 5.605e-01 | 0.000e+00 | 217,538.3 / 217,538.3 |
| `L21.down_proj` | `pass2_290tok` | `ih4_tier2_published_peel4` | `fp64_ref` | `0/0` | 22.37 | 27.70 | 4.887e-01 | 0.000e+00 | 160,530.2 / 160,998.6 |
| `L10.down_proj` | `pass1_290tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 19.85 | 18.11 | 8.117e-02 | 5.353e-04 | 6,071.9 / 6,071.9 |
| `L10.down_proj` | `pass1_290tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 20.20 | 21.02 | 5.813e-02 | 5.150e-04 | 841.4 / 841.4 |
| `L10.down_proj` | `pass1_290tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.35 | 23.14 | 4.551e-02 | 0.000e+00 | 5,882.7 / 5,882.7 |
| `L21.o_proj` | `pass2_290tok` | `unrot_lut4_g64_out_ps` | `live_ane` | `2/0` | 18.52 | 20.63 | 2.331e-01 | 7.637e-04 | 9,473.7 / 9,473.7 |
| `L21.o_proj` | `pass2_290tok` | `h64_d64_lut4_g64_out_ps` | `live_ane` | `8/0` | 18.73 | 20.74 | 2.303e-01 | 8.481e-04 | 8,031.4 / 8,031.4 |
| `L21.o_proj` | `pass2_290tok` | `h512_d512_lut4_g64_out_ps` | `live_ane` | `12/0` | 19.67 | 23.41 | 1.693e-01 | 9.184e-04 | 6,448.3 / 6,448.3 |
| `L21.o_proj` | `pass2_290tok` | `ih4_tier2_published` | `fp64_ref` | `0/0` | 22.36 | 26.71 | 1.159e-01 | 0.000e+00 | 9,376.8 / 9,376.8 |

On `L1.down_proj`, pure `H_512 + D_512` lifts Pass 1 by `+21.71 dB` over unrotated (`+9.82 dB` over `H_64`). Adding in-graph `Peel3` (`[2493, 4983, 6883]`, `18 KiB`) reaches `52.01 dB`, trailing equal-footing `IH-4 + Peel3` (`54.53 dB`) by `2.52 dB`.

Removing all 5 BOS tokens (`pass1_no_bos_285tok`) still collapses unrotated ANE on `L1.down_proj` to `1.05 dB`, while `H_512 + Peel3` reaches `52.52 dB` and brings combined Q15.16 below `32,767` (`26,102.9`). With BOS included, residual Q15.16 is certified (`12,378.7`), while the 3 peeled columns (`30,300`) push combined Q15.16 to `42,678.7`.

On `L21.down_proj`, pure `H_512` lifts Pass 1 from `5.43` (`5.99 dB` Tier-1 held) to `27.42 dB`, trailing `IH-4` (`28.95 dB`) by `1.52 dB`. Because Pass 1 and Pass 2 spike on disjoint non-BOS channels (`[2184, 280]` vs `[9914, 3422]`), Pass-1 `Peel2` adds `0.08 dB` on Pass 2, whereas union `Peel4` (`24 KiB`) reaches `33.52` (Pass 1) and `25.49 dB` (Pass 2).

On zone representatives, `IH-4` leads pure `H_512` by `2.12 dB` on `L10.down_proj` and `3.29 dB` on `L21.o_proj`, where `H_512` beats `H_64` by `+2.68 dB`.

Table 6 reports residual and combined Q15.16 bounds for `2^p` scaling on `L21.down_proj`. On Pass 1 (`Peel4`), combined certification holds at `p = 0` (`22,042.1 < 32,767`, `0` overflows). At `p = 3`, the final ANE output before unscaling reaches `39,168.0` (`0` non-finite), while Q15.16 emulation overflows (`2` overflows). That maximum is taken after the residual and peel branches are added. Peaks inside each convolution were not recorded.

On Pass 2 (`Peel4`), combined certification holds through `p = 1` on the fixed seed `20261227` (`31,628.9 < 32,767`, `0` overflows) and fails at `p = 2` (`63,257.7`). This study has no run with another diagonal seed, so whether `p = 1` holds more widely is unknown.

On `small_bulk_0p01` (`0.01x` peeled `L21` Pass-1 activations), `p = 0` to `10` cuts live ANE error vs `W_hat` by `23.7x` (`fp16`), `29.2x` (`unrot`), `12.1x` (`H_64`), and `9.4x` (`H_512`), cutting `99.5%` to `99.9%` of V022 early-zero products.

At `p = 4` on `small_bulk_0p01`, unrotated already crosses Q15.16 (`43,948.2 > 32,767`), while `H_64` (`6,747.6`) and `H_512` (`3,177.1`) remain certified. Against original `W`, `p = 10` cuts `fp16` RMSE by `23.7x` while 4-bit arms shift only modestly because weight quantization dominates.

| Regime | Arm | `p` | Max Pre-Unscale | Q15 Res / Combined | V022 EZ Prods/Tok | RMSE vs `W` | RMSE vs `W_hat` | Emul Q15.16 SQNR (dB) | Overflows |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 0 | 4896.000 | 19,629.4 / 22,042.1 | 54,878.8 | 6.609e-01 | 8.892e-03 | 83.65 | 0 |
| `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 1 | 9792.000 | 39,258.7 / 44,084.0 | 27,571.7 | 6.609e-01 | 8.968e-03 | 83.65 | 0 |
| `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 2 | 19584.000 | 78,517.4 / 88,168.0 | 13,700.1 | 6.609e-01 | 8.965e-03 | 83.65 | 0 |
| `pass1_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 3 | 39168.000 | 157,034.6 / 176,335.9 | 6,781.7 | 6.609e-01 | 8.965e-03 | 30.93 | 2 |
| `pass2_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 0 | 630.500 | 15,346.1 / 15,814.5 | 36,147.3 | 6.302e-01 | 4.522e-03 | 80.18 | 0 |
| `pass2_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 1 | 1261.000 | 30,692.1 / 31,628.9 | 18,160.4 | 6.302e-01 | 4.509e-03 | 80.18 | 0 |
| `pass2_290tok` | `h512_d512_lut4_g64_out_ps_peel4` | 2 | 2522.000 | 61,384.1 / 63,257.7 | 9,014.4 | 6.302e-01 | 4.507e-03 | 80.18 | 0 |
| `small_bulk_0p01` | `fp16` | 0 | 25.703 | 2,522.1 / 2,522.1 | 18,176,940.7 | 9.068e-04 | 9.068e-04 | 81.95 | 0 |
| `small_bulk_0p01` | `fp16` | 4 | 411.250 | 40,352.6 / 40,352.6 | 3,247,173.1 | 5.283e-05 | 5.283e-05 | 87.77 | 0 |
| `small_bulk_0p01` | `fp16` | 10 | 26320.000 | 2,582,559.8 / 2,582,559.8 | 97,134.0 | 3.826e-05 | 3.826e-05 | 87.82 | 0 |
| `small_bulk_0p01` | `unrot_lut4_g64_out_ps` | 0 | 12.336 | 2,746.8 / 2,746.8 | 16,828,972.4 | 8.043e-02 | 8.771e-04 | 75.64 | 0 |
| `small_bulk_0p01` | `unrot_lut4_g64_out_ps` | 4 | 197.500 | 43,948.2 / 43,948.2 | 2,474,646.1 | 8.005e-02 | 4.322e-05 | 79.02 | 0 |
| `small_bulk_0p01` | `unrot_lut4_g64_out_ps` | 10 | 12640.000 | 2,812,677.4 / 2,812,677.4 | 53,803.3 | 8.005e-02 | 3.002e-05 | 79.04 | 0 |
| `small_bulk_0p01` | `h64_d64_lut4_g64_out_ps` | 0 | 25.484 | 421.8 / 421.8 | 8,771,924.2 | 6.562e-03 | 6.636e-04 | 80.72 | 0 |
| `small_bulk_0p01` | `h64_d64_lut4_g64_out_ps` | 4 | 407.750 | 6,747.6 / 6,747.6 | 745,574.9 | 6.510e-03 | 5.980e-05 | 84.28 | 0 |
| `small_bulk_0p01` | `h64_d64_lut4_g64_out_ps` | 10 | 26096.000 | 431,841.1 / 431,841.1 | 11,825.7 | 6.512e-03 | 5.463e-05 | 84.30 | 0 |
| `small_bulk_0p01` | `h512_d512_lut4_g64_out_ps` | 0 | 25.594 | 198.6 / 198.6 | 4,819,609.7 | 6.403e-03 | 5.898e-04 | 80.56 | 0 |
| `small_bulk_0p01` | `h512_d512_lut4_g64_out_ps` | 4 | 409.250 | 3,177.1 / 3,177.1 | 341,779.3 | 6.371e-03 | 6.641e-05 | 83.93 | 0 |
| `small_bulk_0p01` | `h512_d512_lut4_g64_out_ps` | 10 | 26192.000 | 203,326.6 / 203,326.6 | 5,244.1 | 6.372e-03 | 6.269e-05 | 83.95 | 0 |

Table 7 times `h512_no_peel` (`12/0`), `h512_ingraph_peel2` (`17/0`, `12 KiB`), and dual-loop union `h512_ingraph_peel4` (`19/0`, `24 KiB`) across `5` interleaved rounds on `L21.down_proj` (`0` CPU ops, `0` non-finite outputs). Union `Peel4` adds `+20.65 us` at `S = 1` and `+4.21 us` at `S = 64`. Differences between `Peel4` and `Peel2` lie within run-to-run ANE dispatch variance.

| `S` | Graph | ANE/CPU Ops | Weight (MiB) | Median p50 (us) | Median p95 (us) | ANE0 DCS (MiB) | Peel Overhead |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `h512_no_peel` | `12/0` | 15.7858 | 651.25 | 762.19 | 16.189 | baseline |
| 1 | `h512_ingraph_peel2` | `17/0` | 15.7975 | 683.65 | 774.64 | 16.221 | `+32.40 us`, `+0.032 MiB` |
| 1 | `h512_ingraph_peel4` | `19/0` | 15.8092 | 671.90 | 769.50 | 16.220 | `+20.65 us`, `+0.031 MiB` |
| 64 | `h512_no_peel` | `12/0` | 15.7858 | 1212.17 | 1282.59 | 15.860 | baseline |
| 64 | `h512_ingraph_peel2` | `17/0` | 15.7975 | 1278.73 | 1398.29 | 15.876 | `+66.56 us`, `+0.016 MiB` |
| 64 | `h512_ingraph_peel4` | `19/0` | 15.8092 | 1216.38 | 1289.67 | 15.903 | `+4.21 us`, `+0.043 MiB` |

## Build, Reproduce, and Offline Verification

The native Objective-C++ runner compiles into `../bin/nanbeige43_3b_ane_runner` (keeping zero binaries inside this study directory) and auto-detects `m1max_sense_helper` for live 120 Hz `IOReport` and `Tick-2+` `AppleSMC` telemetry:

```bash
# Standalone zero-sense build and CPU-only arithmetic self-test
make SENSE_DIR=/nonexistent selftest

# Live M1 Max telemetry build and self-test (auto-detects m1max_sense_helper)
make selftest

# Offline verification: SHA256SUMS + 3-mode Python -I parity + 88-case --fault-test
./r4.sh
```

`r4.sh` checks checksums, derived columns, ranges, orderings, and this README rebuilt from `data/`. It does not show that the measurements are true: a value changed consistently in the CSV, README and manifest still passes.

Regenerating `data/` needs an M1 Max, Xcode, both pinned model snapshots, and the MIT telemetry helper from the `sense` repository. That helper is not on the `sense` main branch yet, so fetch it by commit. Without it `smc_valid` stays `0` and the energy phase stops with an error.

```sh
# From this study folder, on macOS
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build

python3 -m pip install coremltools==9.0 numpy==2.5.5 torch==2.16.0 safetensors 'tokenizers<1' transformers
hf download Nanbeige/Nanbeige4.3-3B --revision 1839e48bbb22c1991b1b7ff53122a26d981fc82d
hf download ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4 --revision 2cbcc0370a14e324f1beb58abc16e58d0d5ba527
python3 src/run_nanbeige43_3b_ane_study.py
```

Set `TORCH_PYTHON` if `torch` lives in a different interpreter from `coremltools`. The run rewrites every file in `data/` except the copied placement probe. Then rebuild this README with `src/verify_nanbeige43_3b_ane.py --render-readme` and reseal `SHA256SUMS`.

## Scope and Limitations

- **Modeled linear sums only:** Table 3 sums measured per-shape ANE latencies across `220` fused W4 calls (`308` logical calls across 2 loops) and excludes attention, KV cache, untied W8 embeddings and `lm_head`, RMSNorm, and SwiGLU. No cross-device ratios are formed against full end-to-end GPU generation.
- **Single-pass shape sweep and single-seed diagonals:** Tables 2 and 3 measure one pass per configuration in fixed arm order. Rotation arms use one fixed random diagonal seed (`20261227`) for `D_64` and `D_512`. Multi-seed variance is not swept here.
- **Single-layer power coverage and retries:** Fail-closed `Tick-2+` power measurements (`30` accepted bursts, `2` post-tick-2 frames per burst, up to `48` retries/burst on battery power, filtered on latency and power as listed above) cover `L21.down_proj` and do not extrapolate whole-model joules per token. Table 7 retains the final retry if a burst exceeds its p95 target.
- **Evaluated dialogue slice:** Activation peaks, non-BOS crossings (`9/154`), and peel channels (`[2493, 4983, 6883]` on `L1.down_proj`, `[2184, 280, 9914, 3422]` on `L21.down_proj`) reflect the pinned `290`-token (`289`-scored-token) Apache-2.0 chat dialogue.
- **Zero committed weights and license:** All upstream BF16 shards and IH-4 tensors are read from local cache during reproduction and deleted from scratch on exit. Only source code, CSV/JSON summaries, and checksums are tracked (Apache-2.0).
