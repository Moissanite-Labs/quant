# Live M1 Max 16-Core ANE Silicon Verification of Cross-Silicon Q15.16 and LUT Vectors

This suite runs the `ane_q15_16_and_lut_vectors.json` test vectors from `Moissanite-Labs/quant` pull request 219 (`sha256: a11252946fc4...`) and the real `Dory-2.0-4B` `L6.down_proj` 2-channel spike peel directly on Apple M1 Max 16-core Neural Engine (ANE H13) silicon (64 GiB unified memory, macOS 27.2.1, AC 140W power). Every live ANE probe is confirmed via `MLComputePlan` per-op placement (`cpu_ops = 0`), unprivileged `IOReport` `ANE0 DCS RD` bytes, and side-by-side Metal GPU and CPU controls. Raw `CE2` (`+Inf + (-Inf)`) is explicitly skipped on live ANE to prevent the known 100-second hardware watchdog hang (`V013`), and tested safely through its pre-scaled cure `CE4`.

## Quick Verification (Offline, Linux or macOS)

```sh
./r4.sh
```

`r4.sh` runs `src/verify_quant219_ane.py` in three isolated Python modes (`-I -B`, `-I -O -B`, `-I -B -W error`), verifies byte-identical JSON output, checks exact Part E rational `Q15.16` identities and all 10 packed tile wire hashes, audits all three live silicon CSVs, enforces zero host-path leaks and zero bare asserts, and verifies `SHA256SUMS`.

## Key Live Silicon Results

### 1. `CE1-CE5` `Q15.16` Accumulator Safety Vectors (`Part E` exact + `Part I` live silicon, `data/ce1_ce5_live_ane_silicon.csv`)

Every active probe ran 100% on 16-core ANE (`probe_dev = ANE`, `ane_ops = 6`, `cpu_ops = 0`, `ANE0 DCS RD = 8.05-10.02 MiB/iter` via a parallel 8 MiB anchor conv):

| Case (`K`) | Expected | Live ANE | ANE Output (`FP16 hex`) | GPU / CPU | Silicon Finding |
|---|---|---|---|---|---|
| `CE1_boundary_safe` (`64`) | `FINITE` | **`FINITE`** | `32752.0` (`0x77ff`) | `32752.0 / 32752.0` | Exact match (`0.0` err) |
| `CE1_boundary_overflow` (`64`) | `POS_INF` | **`POS_INF`** | `+inf` (`0x7c00`) | `32768.0 / 32768.0` | Sharp `32768` ANE cliff |
| `CE2_watchdog_hang_zero_dot` (`64`) | `WATCHDOG_HANG` | **`SKIPPED_WATCHDOG_KNOWN_V013`** | `SKIPPED` | `0.0 / 0.0` | Skipped by mandatory safety rule |
| `CE3a_direct_fp16_cast` (`64`) | `POS_INF` | **`POS_INF`** | `+inf` (`0x7c00`) | `32768.0 / 32768.0` | `fp16(512 - 2^-17) == 512.0` collapses to `CE1` |
| `CE3b_true_fp16_rna_drift_over` (`64`) | `POS_INF` | **`POS_INF`** | `+inf` (`0x7c00`) | `32768.0 / 32768.0` | Exact FP16 real sum `32768 - 2^-13` overflows ANE via 16x RNA(`2^-17 -> 2^-16`) |
| `CE3c_true_fp16_rna_drift_safe` (`64`) | `FINITE` | **`FINITE`** | `32768.0` (`0x7800`) | `32768.0 / 32768.0` | 15x RNA(`2^-17 -> 2^-16`) leaves `32768 - 2^-16` finite |
| `CE4_prescale_cure_of_CE2` (`64`) | `FINITE` | **`FINITE`** | `0.0` (`0x0000`) | `0.0 / 0.0` | `alpha = 0x37ff` cures `CE2` with zero hang |
| `CE5_q219_amax160_uncured` (`12288`) | `POS_INF` | **`POS_INF`** | `+inf` (`0x7c00`) | `21072.0 / 21072.0` | Exact sum `38448.4` overflows ANE; FP16 GPU/CPU swamp at `21072` |
| `CE5_q219_amax160_global_alpha` (`12288`) | `FINITE` | **`FINITE`** | `32768.0` (`0x7800`) | `17808.0 / 17808.0` | `alpha = 0x3ad1` cures `CE5` (`32760.1`); ANE beats FP16 GPU/CPU swamping (`-45.6%`) |

Two findings refine the offline simulator model. First, `CE3`'s rational `67108863/131072` is not directly representable in binary16 (it rounds to `512.0`), so we constructed `CE3b` using exact binary16 inputs (`31*1024 + 1023.5 + 0.5*(1 - 2^-11) + 16*(0.5*2^-16)` = `32768 - 2^-13 < 32768`), proving live ANE RNA drift overflow to a single `2^-17` bit (`16` terms -> `+inf`, `15` terms -> finite `32768.0`). Second, on `CE5` (`K = 12288`), CoreML `FLOAT16` GPU and CPU accumulators swamp small terms (`~3.9 < 8.0`) once running sums pass `16384`, losing `45.6%` (`17808` vs `32760.1`), whereas ANE `Q15.16` holds constant `2^-16` precision up to `32768` (`32768.0`, `0.024%` error).

### 2. Real `Dory-2.0-4B` `L6.down_proj` (`[3072, 12288]`) and 2-Channel Spike Peel (`Part I`, `data/l6_down_proj_spike_peel_live_ane.csv`)

Auditing all 3,072 rows of real cached `model.layers.6.mixer.down_proj.weight` reveals a worst row (`row 1276`) with `w_l1 = 436.103` (`A_max* = 75.14`), `1.81x` higher than the `w_l1 = 240.303` slice used in `CE5` (median row `w_l1 = 225.152`). On live 16-core ANE (`cpu_ops = 0` on all 13 arms):

| Regime & Weight Format | Method | ANE Ops | `p50` (`us`) | `S_l1` (`row 1276`) | Non-Finite | RMSE vs FP64 | `Linf` vs FP64 | Row-0 Early-Zero (`e_a+e_b<-16`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `row 1276` aligned `160` (`FP16`) | `uncured` | `6/0` | `548.0` | `69,776.5` | `1` (`+inf`) | `inf` | `inf` | `0` |
| `row 1276` aligned `160` (`FP16`) | `global_alpha_0x3ad1` | `6/0` | `508.2` | `59,453.1` | `1` (`+inf`) | `inf` | `inf` | `0` |
| `row 1276` aligned `24` (`FP16`) | **`2ch_spike_peel_alpha1`** | `6/0` | `603.2` | **`10,466.5`** | **`0`** | `0.8612` | `0.8612` | `0` |
| `bulk <= 24` + `{160,-155}` (`FP16`) | `global_alpha_0x3ad1` | `1/0` | `1,622.2` | `59,453.1` | `0` | `0.003519` | `0.019946` | `0` |
| `bulk <= 24` + `{160,-155}` (`FP16`) | **`2ch_spike_peel_alpha1`** | `1/0` | `1,626.1` | **`10,466.5`** | `0` | **`0.002231`** | **`0.012238`** | `0` |
| `bulk <= 24` + `{160,-155}` (`lut4_g64`) | `global_alpha_0x3ad1` | `3/0` | `728.1` | `59,453.1` | `0` | `0.005467` | `0.027432` | `0` |
| `bulk <= 24` + `{160,-155}` (`lut4_g64`) | **`2ch_spike_peel_alpha1`** | `1/0` | **`701.0`** | **`10,466.5`** | `0` | **`0.002238`** | **`0.015368`** | `0` |
| `small bulk` + `{160,-155}` (`FP16`) | `global_alpha_0x3ad1` | `1/0` | `1,595.2` | `59,453.1` | `0` | `0.001771` | `0.011890` | `2,565` (`+281`) |
| `small bulk` + `{160,-155}` (`FP16`) | **`2ch_spike_peel_alpha1`** | `1/0` | `1,595.6` | **`26.2`** | `0` | **`0.000716`** | **`0.003310`** | `2,284` |
| `small bulk` + `{160,-155}` (`lut4_g64`) | `global_alpha_0x3ad1` | `3/0` | `676.4` | `59,453.1` | `0` | `0.003531` | `0.015840` | `2,416` (`+312`) |
| `small bulk` + `{160,-155}` (`lut4_g64`) | **`2ch_spike_peel_alpha1`** | `1/0` | `714.2` | **`26.2`** | `0` | **`0.000760`** | **`0.003002`** | `2,104` |

Slice-calibrated global `alpha = 0x3ad1` still overflows real `row 1276` at `A_max = 160` (`+inf`), pushes `281-312` extra products per row across `V022`'s `e_a + e_b < -16` early-zero gate on small bulk activations, and triggers non-foldable post-scale noise under `constexpr_lut_to_dense`. Peeling only the 2 spike channels (`{160, -155}`) keeps `alpha = 1.0`, holds `row 1276` `3.13x` below `32768`, and reduces live ANE RMSE by `1.58x-2.47x` on FP16 and `2.44x-4.65x` on `lut4_g64_out` (`Linf` reduced up to `5.28x`).

### 3. Live 16c ANE Execution of All 5 Packed `64 x 128` `LUT4`/`LUT2` Tiles (`Part E` + `Part I`, `data/packed_lut_tiles_live_ane.csv`)

- **Zero-Repack Wire Parity (`Part E`):** All `10/10` packed `uint8` tiles (`5` `LUT4` low-nibble-first + `5` `LUT2` LSB-first) match `packed_u8_sha256` and little-endian `sm_86` `first4_u32_le_hex` bit-for-bit with zero repacking.
- **Input-Axis LUT Lowering Trap (`Lowering A`):** Emitting a single conv with input-axis LUT grouping (`lut_shape = (64, 2, 1, 1, 16, 1)` or `coreml_tile_lut4_64x64_codebooks_f16` `(1, 2, 1, 1, 16, 1)`) silently falls back to **CPU** (`probe_conv_dev = CPU`, `ANE/CPU = 5/1`) on M1 Max ANE.
- **100% ANE-Native Execution (`Lowering B` & `Lowering C`, `20/20` live ANE runs):** Splitting `K = 128` into two `64 x 64` `constexpr_lut_to_dense` convs using either per-tensor shared unit codebooks plus post-scale (`Lowering B`, `12/0` ANE) or pre-folded per-row LUTs (`Lowering C`, `10/0` ANE) runs **100% on 16-core ANE (`cpu_ops = 0`, `ANE0 DCS RD = 8.03-8.30 MiB`)** across all 5 tiles (`spheremap_s63_lut4`, `lloyd_t3_lut4`, `spheremap_s63_lut2`, unrotated and `H_64`-rotated outlier, uniform control). Every one of the 20 runs achieves `cos_vs_fp32_ref = 1.000000`, `max_abs_err = 0.000175-0.000846`, and matches `y_q15_16_ane_lut4` within `0.000183-0.000901` (pure FP16 output rounding).

## Scope Limitations and License

- Single-host M1 Max measurement (`MacBookPro18,2`, macOS 27.2.1, AC 140W).
- `CE2` raw `+Inf + (-Inf)` is not executed on live ANE due to the known `V013` 100s hardware watchdog hang.
- Apache License 2.0. `WEIGHTS=0` (real `Dory-2.0-4B` `L6.down_proj` weights are read locally from the user Hugging Face cache; `ane_q15_16_and_lut_vectors.json` contains only synthetic `64x128` test vectors from `Moissanite-Labs/quant` pull request 219).
