# Apple M1 Max ANE SphereMap Palettization and 3-Engine Braiding

This study maps SphereMap and SiliQuant non-uniform weight codebooks onto the 16-core Apple Neural Engine (ANE H13) on an Apple M1 Max (64 GiB unified memory, macOS 27.2.1, AC 140W power) using real Dory-2.0-4B-BF16 weights. It benchmarks CoreML `constexpr_lut_to_dense` palettization, tests looped versus non-looped layer placement across ANE and Metal GPU with the 48 MiB system level cache (SLC), and runs a prepared-input three-engine overlap combining ANE, 2P-AMX, and Metal GPU. Every live hardware run is verified with `MLComputePlan` op placement, unprivileged `IOReport` physical DRAM counters (`V020`), `GPUPH` P6 (`1296 MHz`) frequency lock checks, and `V022` `Q15.16` fixed-point silicon output audits.

## Quick Build and Verification

```sh
# Offline verification (Linux or macOS, zero external packages)
./r4.sh

# Build native Metal/CoreML/AMX harnesses (standalone fallback without sense)
make

# Build with live V020 IOReport/SMC/IOHID counters from Moissanite-Labs/sense
make SENSE_DIR=/path/to/sense/tests/m1max_portals/m1max_sense_helper
```

`r4.sh` runs `src/verify_wave5_ane.py` in three isolated Python modes (`-I -B`, `-I -O -B`, `-I -B -W error`), confirms byte-identical JSON reports, checks five exact Part E integer/rational identities, audits every CSV/JSON artifact, enforces zero host-path leaks and zero bare asserts, and validates `SHA256SUMS`.

## Key Findings (Part E Exact vs Part I Sampled)

### 1. M1 Max ANE `constexpr_lut_to_dense` Hardware Capability Matrix (`Part I`, `data/hw_caps_lut_topologies.json`)

Probing 8 `[12288, 3072]` Dory-sized projections confirms which CoreML iOS18 palettization topologies run natively on M1 Max ANE and which silently fall back to CPU:

| Topology | `MLComputePlan` (ANE/GPU/CPU) | Median (`us`) | `ANE0 DCS RD` (`MiB/it`) | `CPU DCS RD` (`MiB/it`) | Hardware Behavior |
|---|---:|---:|---:|---:|---|
| `lut4_g64_out` | `1 / 0 / 0` | `861.1` | `18.14` | `3.07` | Native ANE, `4.00x` DRAM cut |
| `lut4_per_tensor_spheremap_h64` | `10 / 0 / 0` | `858.3` | `18.15` | `2.07` | Native ANE (`dc -> H_64 -> lut4 -> dr`) |
| `lut3_g64_out` (`uint3`) | `1 / 0 / 0` | `789.6` | `18.15` | `3.48` | Native ANE, widened to 4-bit in DRAM |
| `lut2_g64_out` | `1 / 0 / 0` | `822.3` | `9.15` | `1.92` | Native ANE, `8.00x` DRAM cut |
| `lut4_per_out_ch` | `1 / 0 / 0` | `2,041.4` | `19.33` | `4.36` | Native ANE, `2.37x` LUT reload overhead |
| `lut4_g64_in` (input-axis group) | `0 / 0 / 1` | `3,599.9` | `0.00` | `77.46` | Silent CPU fallback (`4.2x` slower) |
| `lut8_vec4_in` (`VECTOR_SIZE=4`) | `0 / 0 / 1` | `3,597.3` | `0.01` | `79.25` | Silent CPU fallback (`4.2x` slower) |
| `int4_blk64_control` | `0 / 0 / 1` | `3,615.9` | `0.01` | `78.41` | Silent CPU fallback (`4.2x` slower) |

Because ANE rejects input-axis group scaling (`int4_blk64`, `lut4_g64_in`) and multi-element vector palettes (`VECTOR_SIZE=4`), SphereMap (`mul_dc -> H_64 -> constexpr_lut_to_dense -> mul_dr`) provides a hardware-native way to equalize input-column variance while keeping all 10 projection ops (23 ops for a full `relu2` MLP block) on ANE with zero CPU splits.

### 2. Real Dory-2.0-4B-BF16 Quantization Accuracy, MIL-Fold + `Q15.16` Lift, and `L10.down_proj` Outlier Ablation (`Part I`)

Across 10 real Dory-2.0-4B MLP layers (20 matrices, 755M parameters across input, looped-4x, and output zones; `arm2g` covers the 4-layer / 8-matrix subset `L1, L10, L15, L51`) evaluated on 128 real Dory tokens through `RMSNorm -> up_proj -> relu2 -> down_proj + residual` and `model.norm_f + lm_head.weight` (`data/exp_a_dory_quant_weights.csv`, `data/exp_a_dory_quant_blocks_kl.csv`, `data/exp_a_dory_ane_silicon_bench.csv`):

| Arm (CS-08 exact bpw) | ANE Ops | Weight SNR (`dB`) | Act SNR (`dB`) | Logit KL | Top-1 | PPL Ratio | Live `L1` `p50` (`us`) | `ANE0 DCS` (`MiB`) | ANE `V022` Cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16_ref` (`16.000`) | `5 / 0` | ref | ref | `0.0` | `100.0%` | `1.000` | `2,949.4` | `144.11` | `0.999998` |
| `arm1b_lut4_g64_out_unif` (`4.001`) | `6 / 0` | `10.16` | `4.83` | `5.39e-1` | `65.5%` | `0.956` | -- | -- | -- |
| `arm1a_lut4_g64_out_lm` (`4.001`) | `6 / 0` | `19.62` | `11.27` | `8.67e-2` | `84.0%` | `1.113` | `1,067.0` | `36.22` | `0.997809` |
| `arm2a_h64_lut4_g64_out` (`4.001`) | `20 / 0` | `20.02` | `16.64` | `4.15e-2` | `90.6%` | `1.047` | `1,105.0` | `36.22` | `0.998404` |
| `arm2d_spheremap_dc4_lut4` (`4.007`) | `23 / 0` | `20.21` | `16.82` | `3.71e-2` | `90.6%` | `1.026` | `1,117.8` | `36.22` | **`0.999989`** |
| `arm2e_spheremap_dc4_lut4g64` (`4.008`) | `23 / 0` | **`20.21`** | **`16.95`** | **`3.34e-2`** | `90.6%` | `1.034` | `1,129.5` | `36.36` | **`0.999988`** |
| `arm2g_spheremap_dc4_power07` (`4.007`, 4L) | CPU only | `19.84` | -- | -- | -- | -- | -- | -- | -- |
| `arm1c_lut2_g64_out_lm` (`2.000`) | `6 / 0` | `8.99` | `4.68` | `3.45e-1` | `70.3%` | `1.093` | `1,048.3` | `18.20` | `0.997772` |
| `arm2f_spheremap_dc4_lut2g64` (`2.007`) | `23 / 0` | `9.30` | `6.56` | `2.68e-1` | `70.9%` | `1.071` | `1,116.9` | `18.31` | **`0.999982`** |
| `arm3_int4_blk64_cpu_trap` (`4.250`) | **`0 / 5`** | `19.09` | `17.56` | `1.51e-2` | `93.4%` | `0.995` | **`4,922.3`** | `0.02` | `n/a (CPU)` |

Three hardware interactions stand out in the live silicon measurements:

1. **MIL Constant-Folding Asymmetry and `V022` `Q15.16` Lift:** To defend against `relu2` FP16 overflow on ANE, `down_proj` scales inputs by `0.0625` and unscales outputs by `16.0`. CoreML constant-folds `16.0` into dense FP16 `const()` weights (rescuing `fp16_ref` to `0.999998`), but refuses to fold `16.0` into `constexpr_lut_to_dense`, pushing unwhitened `lut4_g64_out` (`w_rms = 0.023`) `16x` deeper into `V022` `Q15.16` `2^-16` LSB / `e_a + e_b < -16` underflow (`cos = 0.997809` on `L1`, `0.998581` on `L10`). Either pre-folding `16.0` into the LUT or applying Sinkhorn-L2 whitening (`SphereMap`, lifting `w_dn` roughly `43x` to unit RMS and absorbing `16.0` into `dr`) cures this ANE-exclusive precision loss, restoring live silicon cosine similarity to `0.999989` on `L1` and `0.999984` on `L10` while cutting quantization KL `2.60x`.
2. **All-23-Layer Outlier Scan and `L10.down_proj` Rescue (`data/dory_all23_mlp_outlier_profile.csv`, `data/exp_a_l10_outlier_stress.csv`, `data/exp_a_l10_w8_rescue.json`):** Scanning all 46 Dory MLP matrices (1.74B params) finds 75 dead or subnormal columns (`col_rms < 1e-6`) across `L1..L17` `down_proj` layers that push unguarded Sinkhorn `dc_ratio` to `1.24e8x-2.13e8x`, requiring `dc_cap = 4.0` to protect FP16 ranges. `L10.down_proj` also holds the single largest weight (`1.7344`) and highest kurtosis (`4.285`). Under a `2,838.7x` activation spike on that outlier column, plain `lut4_g64_out` collapses (`act_SNR = 0.48 dB`, `KL = 3.07`, `PPL = 57.8x`). Guarded `SphereMap + H_64 + lut4_g64` reduces KL `11.7x` (`KL = 0.262`, `PPL = 1.54x`), while pinning only `L10.down_proj` to ANE-native `int8_per_ch` (`1/0` ANE, `1,086.2 us`, `36.40 MiB` DRAM = `2.0x` cut) restores `act_SNR = 43.38 dB`, `KL = 1.31e-4`, and `100.0%` top-1 agreement.
3. **`4.0 MiB` ANE Activation SRAM Prefill Sweet Spot:** On real `Dory L1 lut4_g64`, `S = 64` keeps the `1.50 MiB` intermediate activation inside ANE SRAM (`ane0_wr = 0.42 MiB`, `p50 = 1,238.3 us`, `7.36 TF` solo at `8.19 W` PSVR = `0.90 TF/W`, `9.02 TF` pipelined `K=2`). At `S = 128` (`3.0 MiB`), activation spills jump `ane0_wr` `16x` to `6.81 MiB` and `ane0_rd` to `115.24 MiB` (served by the 48 MiB SLC while `ane0_dcs_rd` stays at `36.25 MiB`), dropping throughput to `5.83 TF`.

### 3. Dory-2.0-4B 3-Zone Looped-4x Placement Split: Metal/SLC vs ANE (`Part I`, `data/exp_b_dory_3zone_loop_split.csv`, `data/exp_b_dory_52L_projection.csv`)

Using ring-buffered cold working sets (`108-288 MiB >> 48 MiB` SLC) so `R=1` passes read genuinely cold DRAM while `R=4` passes loop 4 times per layer slot (all 9/9 Metal arms locked at `GPUPH P6`, `1295 MHz`):

| Arm | Engine | Working Set | `us/pass` | Eff BW (`GB/s`) | `DCS RD/pass` (`MiB`) | `xPass` | `xUniq` | `V018` `G13` SLC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `metal_fp16_1L_r1_cold` | Metal 32c | `144.0 MiB` | `482.8` | `312.7` | `144.76` | `1.005` | `1.005` | `0.2%` |
| `metal_fp16_1L_r4_loop` | Metal 32c | `144.0 MiB` | `441.6` | `341.9` | `144.63` | `1.004` | `4.018` | `0.3%` |
| `metal_lut4_g64_1L_r1_cold` | Metal 32c | `36.0 MiB` | `208.8` | `180.8` | `36.28` | `1.008` | `1.008` | `0.4%` |
| `metal_lut4_g64_1L_r4_loop_slc` | Metal 32c | `36.0 MiB` | `183.9` | `205.3` | `21.63` | `0.601` | `2.403` | `41.6%` |
| `metal_lut4_g64_2L_r4_loop_spill` | Metal 32c | `72.0 MiB` | `180.3` | `209.4` | `35.99` | `1.000` | `3.998` | `1.5%` |
| `metal_lut2_g64_1L_r4_loop_slc` | Metal 32c | `18.0 MiB` | `135.6` | `139.2` | `5.35` | **`0.297`** | **`1.189`** | **`70.6%`** |
| `metal_lut2_g64_2L_r4_loop_slc` | Metal 32c | `36.0 MiB` | `133.8` | `141.1` | `11.12` | `0.618` | `2.471` | `41.0%` |
| `metal_lut2_g64_4L_r4_loop_spill` | Metal 32c | `72.0 MiB` | `133.0` | `142.0` | `17.96` | `0.998` | `3.990` | `3.2%` |
| `ane_lut4_g64_1L_r4_loop` (`L15`) | ANE 16c | `36.0 MiB` | `890.6` | `42.4` | `36.15` | `1.004` | `4.016` | `0%` (bypass) |
| `ane_lut2_g64_1L_r4_loop` (`L15`) | ANE 16c | `18.0 MiB` | `877.4` | `21.5` | `18.10` | `1.006` | `4.023` | `0%` (bypass) |

On the 52-layer Dory MLP stack (13 non-looped + `10 x 4 = 40` looped passes = 53 MLP passes/token), placing looped layers on Metal/SLC rather than ANE cuts looped DRAM reads up to `3.38x` (`lut2_g64`) and `1.67x` (`lut4_g64`), bringing hybrid `lut4_g64` (ANE non-looped + Metal/SLC looped) to `22.17 ms` (`1,336 MiB/tok`, `2.28x` faster than All-ANE `50.44 ms` only) and hybrid `lut2_g64` to `20.03 ms` (`681 MiB/tok` = `11.3x` less DRAM than FP16, `345.5 mJ/tok` projected). For comparison, all-Metal `lut4_g64` stays faster in standalone MLP projection (`10.071 ms` SLC core / `9.926 ms` cold core, `1,337`/`1,911 MiB/tok`, `386.9`/`388.0 mJ/tok` projected; `23.94 ms` all-Metal FP16). Reciprocal projected MLP time is not whole-model `tok/s`, and whether ANE offloading frees enough GPU time to win end-to-end remains unmeasured.

### 4. Prepared-Input Three-Engine Overlap (`Part I`, `data/exp_c_3engine_braid.csv`, `data/exp_c_3engine_braid.json`)

Combining 16-core ANE (`Dory L1 lut4_g64` `relu2` FFN), `+128 B`-padded 2P-AMX (`WD-CSD v5` Mode A/B centroid screening with `#pragma clang fp contract(off)`, `0` FP64 certificate violations across `C = 1024` / `32K` context, `min_anchor_slack = +1.8311 > 0`, `p_U = 39.88%` Mode A / `8.92%` Mode B), and pipelined 32-core Metal (split-K `64 TGs x 4 simdgroups = 256` simdgroups `WD-CSD v5` GQA `G=3` split-half `INT8-K/INT4-V` union gather with `9.14e-8` max FP64 error, plus FP16 `simdgroup_half8x8` prefill GQA):

- **Work-Matched Prepared-Input Three-Engine Overlap (`64` repeated stage calls per engine, not 64 causal model layers):** Serial `323.17 ms` (`2P-AMX` `89.8 ms` + split-K `Metal` `82.8 ms` + `ANE` `150.5 ms`) drops to **`137.19 ms` (`2.36x` speedup)**. In `src/wave5_braided_layer.mm`, Metal buffers (`active_blks`, `active_masks`, `active_cnts`, `MuPivot`) are snapshotted before timing, AMX writes its original output vectors, and ANE reads a fixed input without receiving `bOut` or checking parity during the timed loop. This measures concurrent hardware overlap across repeated stage work rather than causal inter-layer data handoffs.
- **Concurrent Decode Non-Interference (`dec_4_3engine_braid_all`):** All three engines run simultaneously with zero throughput loss (`ANE = 993.7/s` vs `992.8/s` solo, split-K `Metal = 3,262/s` vs `3,132/s` solo at `G13 SLC = 88.3%` and `P6 = 1296 MHz` locked, `2P-AMX = 1,065/s` vs `1,071/s` solo, `PSVR = 21.48 W`, `PSTR = 32.31 W`).
- **Separate Peak Concurrent 3-Engine Prefill Envelope (`pre_5_3engine_braid_all`):** **`19.92 TFLOPS`** sustained (`8.74 TF` real `Dory lut4_g64` ANE + `8.84 TF` Metal `P6 = 1296 MHz` locked + `2.34 TF` `+128 B` `2P-AMX`, `98.2%` of the `20.28 TF` sum of solos) at multi-tick averaged `PSVR = 63.31 W`, `PSTR = 77.92 W`, and `IOHID tdie0 = 45.79 C` with zero throttling. This prefill power figure is separate from the timed decode overlap pipeline's energy.

## Scope Limitations and Falsification Boundaries

- Single-host measurement (`MacBookPro18,2`, Apple M1 Max 64 GiB, macOS 27.2.1, AC 140W power).
- Token-level logit KL and perplexity ratios in `exp_a_dory_quant_blocks_kl.csv` evaluate each real MLP layer block on 128 real Dory tokens projected through `model.norm_f + lm_head.weight` rather than a full 52-layer end-to-end GDP+GQA autoregressive rollout.
- In `exp_b_dory_52L_projection.csv`, `est_mlp_mj_per_tok` combines `IOReport` GPU-rail energy (`gpu_mj_per_layer_pass`) for Metal arms with whole-SoC `PSVR` estimates for ANE arms. Single-read SMC snapshots in `exp_b_dory_3zone_loop_split.csv` can show `smc_psvr_w_after > smc_pstr_w_after` on fast transitions (`metal_lut2`, `42.80 > 35.26 W`) due to `V011` 1 Hz SMC latch phase skew. In `exp_c`, 8-tick burst averaging eliminates this skew (`smc_psvr_w < smc_pstr_w` across all 9 arms).
- The 52-layer `SLC-core` strategy in `exp_b_dory_52L_projection.csv` models per-layer SLC reuse (`1L` `36 MiB` or `2L` `36 MiB` fitting the 48 MiB SLC); un-blocked execution of all 10 recurrent MLPs (`360 MiB` at `lut4`) spills SLC and follows the `cold_core` (`2L_r4_loop_spill`) row.
- The `pre_5_3engine_braid_all` arm measures sustained concurrent hardware non-interference across independent prefill workloads (`S=64` ANE FFN, Metal `simdgroup_half8x8`, and `768x768` `+128 B` 2P-AMX), separate from the work-matched `pipeline_1to1` (`64` repeated stage calls, prepared-input three-engine overlap) measurement.
- Track S106 `H5a` Flow-SphereMap ($W D_{\text{flow}}$ into Sinkhorn) is omitted from hardware runs because Sinkhorn column normalization algebraically annihilates $D_{\text{flow}}$ (verified in exact rational arithmetic in `src/verify_wave5_ane.py`).

## License and Artifact Policy

Apache License 2.0. `WEIGHTS=0` (no model weight files are bundled; real Dory-2.0-4B-BF16 tensors are read locally from the user Hugging Face cache).
