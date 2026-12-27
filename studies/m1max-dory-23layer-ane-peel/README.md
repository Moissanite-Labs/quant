# Full 23-Layer Dory-2.0-4B Live M1 Max ANE Q15.16 Safety and Adaptive 2^p Gain Study

This study measures all 23 MLP `down_proj` layers (and 459 linear matrices across 774 header tensors) of `Dory-2.0-4B-BF16` directly on the 16-core Apple Neural Engine (ANE H13) of an Apple M1 Max (64 GiB unified memory, macOS 27.2.1, AC 140W power).

It separates four activation-envelope overflow regimes on original FP16 weights and decoded 4-bit LUT weights, tests certified adaptive power-of-two ANE gain (`2^p`) with and without 2-channel original-weight correction, and measures fail-closed 3-round randomized Tick-2 AppleSMC energy alongside dependent-path CPU overhead.

Every ANE-placed live run verifies `MLComputePlan` preferred devices (`cpu_ops == 0`) and physical `ANE0 DCS RD` bytes. All 36 energy bursts also run a matched input vector across all three arms and enforce a strict positive quiet-GPU gate (`0.0 < gpu_avg_watts < 1.5 W`).

## Quick Build and Verification

```sh
# Offline verification: 3-mode -I parity, 27-case semantic fault injection, & SHA256SUMS
# Run `make clean` first if you built in-tree so no untracked binaries remain.
./r4.sh

# Standalone build without sense (rebuilds automatically on mode switch without make clean)
make SENSE_DIR=/nonexistent build selftest

```

### Reproduce the measurements

This needs an M1 Max, Xcode, the pinned model and the MIT telemetry helper from the `sense` repository. The helper is not on the `sense` main branch yet, so fetch it by commit. The original run did not record its `coremltools` and `numpy` versions. The versions below are the ones the sibling ANE studies recorded.

```sh
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build selftest

python3 -m pip install coremltools==9.0 numpy==2.5.5
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --revision d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be

# Rewrites all six files in data/. BENCH_LOCK_DIR is a folder used as a run lock.
BENCH_LOCK_DIR=/tmp/ane_bench_lock python3 src/run_wave6_dory_23layer_peel.py
make clean
```

The energy bursts stop with an error if the build has no telemetry helper. After a rerun, update the numbers on this page and reseal `SHA256SUMS`, then run `./r4.sh`.

`r4.sh` runs `src/verify_wave6_dory_peel.py` in three isolated Python modes (`-I -B`, `-I -O -B`, `-I -B -W error`), checks byte-identical JSON output, runs a 27-case negative fault-injection test (`--fault-test`) on isolated temp copies, verifies exact rational bounds and whole-line README parity, rejects any binary or unmanifested file, and validates `SHA256SUMS`.

## Key Findings (Part E Exact vs Part I Live Silicon)

### 1. Full 52-Layer Inventory and Four-Regime Overflow Decomposition (`Part E`, `data/dory_52layer_summary.json`, `data/dory_23layer_exact_and_live_ane.csv`)

Across the 774 header tensors (`4,116,202,816` parameters, snapshot `d6a003a0790b`), the 436 non-`down_proj` matrices are scanned in FP64 from binary16 weights, and all 23 MLP `down_proj` layers are computed with exact dyadic rational (`Fraction`) FP16 row-L1 sums plus per-term `Q15.16` RNA drift (`K / 2^17`, equal to `3/32 = 0.09375` for `K = 12,288`):

| Matrix Group | Scanned | Worst Matrix | Max Row `w_l1` | `A = 24` Overflows | Common `A = 160` Overflows |
|---|---:|---|---:|---:|---:|
| Post-RMSNorm mixer projections | `202` | `L0.mixer.out_proj` | `266.7254` | `0 / 202` (`max 6,401.43`) | `3 / 202` (`L0`, `L2`, `L7.out_proj`: `34,578–42,676`) |
| Attention `o_proj` | `6` | `L12.mixer.o_proj` | `224.5394` | `0 / 6` (`max 5,388.97`) | `1 / 6` (`L12.o_proj`: `35,926.33`) |
| Loop conditioning weights | `228` | `L37.loop_cond.down_proj` | `78.4934` | `0 / 228` (`max 1,883.86`) | `0 / 228` (`max 12,558.96`) |
| MLP `down_proj` (`[3072, 12288]`) | `23` | `L3.mixer.down_proj` | `448.2767` | `0 / 23` (`5,326.14–10,758.73`) | `23 / 23` (`35,507.06–71,724.36`) |

Separating the activation-envelope assumption from 2-channel peeling across all 23 `down_proj` layers on original FP16 weights `W` and decoded Lloyd-Max `lut4_g64_out` weights `W_hat` isolates what controls `Q15.16` overflow:

| Activation Envelope Regime (`K = 12,288`) | FP16 `W` Bound Range | FP16 `>= 32,768` | LUT4 `W_hat` Bound Range | LUT4 `>= 32,768` | Live 16c ANE (`23/23` Worst Rows) |
|---|---:|---:|---:|---:|---|
| E1a: Uniform signed `+-160` (0 peeled) | `35,507.06–71,724.36` | `23 / 23` | `35,457.05–65,712.63` | `23 / 23` | `23 / 23` `+inf` (`0x7c00`) |
| E1b: Uniform signed `+-160`, best 2 cols peeled | `35,477.21–71,567.80` | `23 / 23` | `35,436.61–65,683.18` | `23 / 23` | Unsafe without bulk reduction |
| E2: Nonnegative squared-ReLU box `[0, 160]` | `18,752.08–50,369.41` | `7 / 23` | `18,783.42–48,782.49` | `7 / 23` | `7 / 23` `+-inf` (`L1..L13`, `L36`), `16 / 23` finite |
| E3: Unpeeled 2 spikes (`<=160`) + bulk (`<=24`), 0 peeled | `5,437.47–10,900.05` | **`0 / 23`** | `5,337.17–9,882.01` | **`0 / 23`** | `23 / 23` finite (`5,352–10,888`) |
| E4: Bulk (`<=24`), 2 spikes peeled | `5,326.14–10,758.73` | **`0 / 23`** | `5,318.64–9,856.97` | **`0 / 23`** | `23 / 23` finite (`5,320–10,736`) |

1. **Envelope change vs peeling:** The `6.666567–6.666617x` bound drop (including `3/32` RNA drift) comes from tightening the bulk envelope from `160` to `24`. Peeling two channels from a uniform `+-160` vector still leaves `23 / 23` layers overflowing (`>= 35,477.21`). Under a 2-spike (`<=160`) plus bounded bulk (`<=24`) envelope, all `23 / 23` layers stay safe with zero peeling (`max <= 10,900.05` FP16, certifying up to `97` arbitrary `160`-spikes, and `max <= 9,882.01` LUT4, certifying up to `1,780` arbitrary `160`-spikes).
2. **Nonnegative `relu2` box and global `alpha`:** Under Dory's nonnegative squared-ReLU box `[0, 160]`, only `7 / 23` layers (`L1, L3, L6, L8, L10, L13, L36`) cross `32,768` on both `W` and `W_hat`, verified live using single-sign worst vertices (`5` `+inf`, `2` `-inf`, `16` finite). Slice-calibrated global `alpha = 0x3ad1` (`fp16(160 * 0x3ad1) = 136.375`, unrounded `136.328`) leaves the same `7 / 23` layers overflowing live ANE, while layer-optimal `alpha_L` keeps `23 / 23` finite.
3. **Repeated worst-row coordinates:** All `6 / 6` `input_nonloop` layers (`L1..L13`) share worst output row `1276` (`w_l1 = 402.28–448.28`), `L29`, `L31`, and `L36` share row `1190` (`332.69` at `L36`), and the seven `output_nonloop` layers (`L38..L51`) have similar worst-row norms (`228.78–229.89`) across seven distinct row indices.

### 2. Certified Adaptive Power-of-Two ANE Gain (`2^p`) and Error-Selected Correction (`Part I`, `data/full_matrix_exp_b_accuracy_live_ane.csv`)

Because unpeeled 2-spike plus bulk inputs leave `3x–6x` unused `Q15.16` headroom, we evaluate certified adaptive power-of-two ANE gain `y = 2^-p * ANE(W_hat, 2^p * x_barP) + W_P * x_P` across all 120 live `[3072, 12288]` arms on `L3` (worst), `L29` (median), `L27` (lightest), and `L38` (output). Outward `L_max_g[192]` bounds certify `2^p * B(P) + 3/32 < 32,768` and `2^p * ||x_barP||_inf <= 65,504`, subject to a hard cap of `p <= 10` (`1,024x` gain). No higher gain was run.

Every arm is measured against original unquantized `W` (FP64) and decoded `W_hat` (FP64) with matched host-FP64 unscaling (plus an explicit `arm1b` in-graph FP16 control), storing 8 significant digits of RMSE and `Linf`.

The inputs are synthetic. On `smallbulk` two spikes (`160` and `-155`) sit on a bulk with standard deviation `0.012`, so the two columns corrected in host FP64 carry nearly all of the signal. A cosine near `1` for `arm3b` and `arm5a` mostly reflects that host part, not the ANE:

| Layer / Regime (`W` Format) | `arm1` `alpha_L` | `arm2` Unpeeled `p=0` | `arm4` `2^p` Alone (`k=0`) | `arm3a` 2ch `W_hat` `p=0` | `arm3b` 2ch Orig `W` `p=0` | `arm5a` `2^p` + 2ch `|x|` Orig `W` | `arm5b` `2^p` + 2ch `d_j|x|` Orig `W` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L3` `smallbulk` (`FP16`, `orig W` RMSE) | `0.002433` | `0.001237` | `0.000982` (`p=5`) | `0.000744` | `0.000744` | **`6.50e-06`** (`p=10`) | n/a: selector has no signal on `FP16` (raw `0.001008`) |
| `L29` `smallbulk` (`FP16`, `orig W` RMSE) | `0.002143` | `0.001314` | `0.001086` (`p=6`) | `0.000733` | `0.000733` | **`5.78e-06`** (`p=10`) | n/a: selector has no signal on `FP16` (raw `0.001080`) |
| `L3` `smallbulk` (`LUT4`, `orig W` RMSE) | `0.494522` | `0.494543` | `0.494525` (`p=5`) | `0.494542` | `0.003196` | **`0.003110`** (`p=10`) | **`0.003110`** (`p=10`) |
| `L3` `smallbulk` (`LUT4`, `W_hat` RMSE) | `0.002551` | `0.001245` | `0.001014` (`p=5`) | `0.000757` | -- | -- | -- |
| `L27` `relu2 bulk24` (`LUT4`, `orig W` RMSE / `Linf`) | `1.195 / 9.26` | `1.195 / 9.25` | `1.195 / 9.25` (`p=2`) | `1.195 / 9.25` | `1.098 / 9.20` | **`1.098`** / `9.20` (`p=2`) | `1.185` / **`7.46`** (`p=2`) |
| `L38` `relu2 bulk24` (`LUT4`, `orig W` RMSE / `Linf`) | `1.277 / 10.16` | `1.277 / 10.17` | `1.277 / 10.17` (`p=2`) | `1.277 / 10.17` | `1.145 / 9.90` | **`1.145`** / `9.90` (`p=2`) | `1.194` / **`5.77`** (`p=2`) |

1. **Unpeeled `p = 0` beats `global_alphaL` in RMSE:** Skipping unnecessary global prescaling (`arm2`) cuts live `W_hat` RMSE `1.20x–2.05x` across all four layers with zero extra work, though `Linf` worsens in `5 / 8` nonnegative `bulk24` cases.
2. **FP16 output mantissa wall limits `2^p` alone (`arm4`):** On `smallbulk`, `2^p` alone (`p = 5–6`, `0` peeled) cuts `V022` early-zero counts `18.3x–36.4x` (`1,450–2,314 -> 61–85` across all 23 layers) and beats `arm2` (`0.00093–0.00111` vs `0.00117–0.00134` `W_hat` RMSE). Because two giant spikes remain in ANE, the 10-bit FP16 output mantissa ULP stays pinned to the spike output magnitude (`~0.001` floor), and on `LUT4` the spike weight-quantization error `(W - W_hat)[:, spike] * 160` dominates end-to-end RMSE (`0.483–0.534`).
3. **Combined `2^p` and 2-channel original-`W` correction (`arm5a`):** Peeling the two spikes removes their output-mantissa masking, unlocks `p = 10` (`1,024x` gain), and removes their LUT4 weight error. On `FP16` `smallbulk`, live ANE RMSE drops to **`5.78e-06–6.50e-06`** (`Linf = 2.81e-05–5.42e-05`, `151x–188x` lower than `2^p` alone and `114x–127x` lower than `p = 0` peeling across all four layers), so on `FP16` the gain does the work.
4. **On `LUT4` the CPU correction does almost all the work, not `2^p`:** The same original-`W` correction at `p = 0` (`arm3b`) already cuts `smallbulk` RMSE `154.7x–171.2x` against `arm2`. Adding `2^p` (`arm5a`) lowers it by only another `2.8%–3.3%`. Together they give `159.0x–176.8x` (`0.483–0.534 -> 0.00299–0.00311`).
5. **Error-weighted `d_j * |x_j|` (`arm5b`) vs magnitude `|x_j|` (`arm5a`):** On `smallbulk`, both select the two spikes identically on `4 / 4` LUT4 layers. On `nonneg_relu2_2spike_bulk24`, `d_j = ||W_{:j} - W_hat_{:j}||_inf` selects different bulk columns on `L27` and `L38`, cutting end-to-end `Linf` by **`18.9%`** (`9.20 -> 7.46`) and **`41.7%`** (`9.90 -> 5.77`) while magnitude selection keeps `4.1%–7.3%` lower L2 RMSE because `Linf` column scores optimize worst-row error rather than L2 norm.
6. **`arm5b` means nothing on `FP16`:** There `d_j` is only the binary16 rounding error of BF16 weights, which is almost always zero. The selector then picks unrelated columns (`4173,12285` on `L3` instead of the spikes `17,4093`). The CSV keeps those rows, but they are not evidence about the method.

### 3. Fail-Closed 3-Round Randomized Energy and Dependent-Path CPU Overhead (`Part I`)

Three randomized interleaved rounds per layer (`36 / 36` accepted bursts in `data/full_matrix_lut4_energy_bursts.csv`, aggregated in `data/full_matrix_lut4_energy_live_ane.csv`) run the exact same matched `x_r1` (`nonneg_relu2_2spike_bulk24`) input across all three arms. Every burst enforces `0.0 < gpu_avg_watts < 1.5 W` (observed `0.57–1.08 W`, zero zero-watt ticks), `smc_ticks_seen >= 2`, `smc_valid_samples >= 2` complete four-rail post-tick-2 frames, `PSVR < PSTR`, and fail-closed abort on retry exhaustion. Quiet idle baseline measured `PHPC + PMVR = 12.95 W`, `PSVR = 4.13 W`, `PSTR = 12.59 W`:

| Layer (`Role`) | Arm (`ANE/CPU`, 3 bursts) | Median `p50` (`us`, spread) | `ANE0 DCS` (`MiB`) | Median `PHPC+PMVR` (`mJ`, spread) | Median `PSVR` (`mJ`, spread) | Max `GPU W` |
|---|---|---:|---:|---:|---:|---:|
| `L3` (`worst`) | `fp16_unscaled_conv` (`1/0`) | `1,620.6` (`7.6`) | `72.39` | `43.06` (`1.88`) | `13.62` (`0.24`) | `0.70` |
| `L3` (`worst`) | `lut4_g64_out_unscaled_conv` (`1/0`) | `689.6` (`2.2`) | `18.41` | `18.37` (`1.35`) | `6.60` (`0.28`) | `0.72` |
| `L29` (`median`) | `fp16_unscaled_conv` (`1/0`) | `1,619.6` (`1.0`) | `72.39` | `45.26` (`12.65`) | `13.72` (`8.67`) | `0.69` |
| `L29` (`median`) | `lut4_g64_out_unscaled_conv` (`1/0`) | `700.4` (`379.0`) | `18.42` | `18.32` (`18.13`) | `6.76` (`7.09`) | `0.70` |
| `L27` (`lightest`) | `fp16_unscaled_conv` (`1/0`) | `1,621.4` (`16.4`) | `72.39` | `42.07` (`3.61`) | `13.83` (`0.62`) | `0.69` |
| `L27` (`lightest`) | `lut4_g64_out_unscaled_conv` (`1/0`) | `705.1` (`23.5`) | `18.39` | `19.39` (`5.81`) | `6.43` (`2.79`) | `0.68` |
| `L38` (`output`) | `fp16_unscaled_conv` (`1/0`) | `1,619.6` (`17.6`) | `72.39` | `42.74` (`5.39`) | `14.71` (`2.95`) | `0.97` |
| `L38` (`output`) | `lut4_g64_out_unscaled_conv` (`1/0`) | `690.0` (`2.3`) | `18.43` | `18.70` (`1.69`) | `7.04` (`0.21`) | `1.06` |

Native `lut4_g64_out` (`18.39–18.43 MiB`) cuts physical ANE DRAM reads `3.93x–3.94x`, cuts median ANE latency `2.30x–2.35x`, and cuts median `PHPC + PMVR` SoC energy `2.17x–2.47x` (`2.03x–2.15x` on `PSVR`). The 3-op `lut4_g64_out_global_alphaL_3op` arm measured `691.0–694.9 us` median (spread `5.1–10.9 us`, `15.85–20.14 mJ` SoC).

**Dependent-path CPU overhead and weight-only memory budgets (`--bench-e2e-peel 200`, real-sized `[3072, 12288]` buffers with synthetic contents):**

- **`2^p` gain alone (`k = 0`, `384 B/layer` `L_max_g` = `8,832 B` / 23 layers):** `10.58 us` p50 (`11.67 us` p95) for group maxima, `p` certification, input scaling, and output unscaling (`1.5%` of `690 us` ANE latency).
- **Dynamic top-2 scan + `2^p` certification:** `342.65 us` naive scalar `[3072, 192]`, `67.67 us` AMX `cblas_sgemv` (`52.25 us` error-weighted, where the full `[3072, 192]` FP16 table takes `1.125 MiB/layer` / `25.875 MiB` for 23 layers), or `41.29 us` using the compact `L_max_g[192]` upper bound (`384 B/layer`).
- **Packed `18 MiB` strided nibble unpack (`0 B` extra weights, restores `W_hat` only):** `19.71 us` p50 (`29.33 us` p95), or `61.00 us` when the separately measured `L_max_g` scan median is added (`8.8%` of `690 us` ANE, not a measured combined path). Because this path restores `W_hat` rather than original `W`, live LUT4 `smallbulk` RMSE against original `W` stays at `0.483–0.534` (matching `arm3a`), not `arm5a`'s `0.00299–0.00311`.
- **True `__fp16` (`1.5 MiB/layer`, `1,572,864 B`) 256-column original-`W` sidecar (`34.50 MiB` across 23 layers, or `17.25 MiB` with `128` columns):** This benchmark times synthetic buffers only. On hits its accuracy is expected to match `arm5a` (`0.00299–0.00311`), but that was not measured, because `arm5a` adds the two columns in host FP64. At `100%` hit rate (`200 / 200` both-present), restoration takes `0.62 us` p50 (`1.00 us` p95), or `41.92 us` when the separate `L_max_g` scan median is added (`6.1%` of `690 us` ANE).
- **Sidecar with misses:** Under a mixed hit/miss workload (`100` both-present, `50` one-present, `50` both-missing, `62.5%` column hit rate) where misses fall back to strided nibble unpack from the `18 MiB` packed `W_hat` buffer, restoration takes `2.75 us` p50 (`5.43 us` mean, `16.86 us` p95).
- **Weight-only footprint estimates:** `2.390381 GiB` (`4.25 bpw` trunk + `8 bpw` embed/head) and `2.294571 GiB` (uniform `4.0013 bpw` trunk baseline excluding shape-specific LUT overhead and padding). A static 2-col FP16 sidecar across 23 layers is `282,624 B` (`0.00997%` of the `2.639 GiB` peer release target).

### 4. Real Dory `[64, 128]` Packed `LUT4` `Lowering A` / `B` / `C` (`Part I`, `data/packed_lut4_lowering_bc_dory_live_ane.csv`)

Worst-row-anchored `[64, 128]` tiles from `L3`, `L29`, `L27`, and `L38` are packed into low-nibble-first `uint8` wire bytes (`packed_u8_sha256` and `first4_u32_le` verified) and unpacked directly from those wire bytes with no logical index reordering or re-quantization before calling CoreML's `mb.constexpr_lut_to_dense` builder (which compiles its own internal ANE weight blob):

- **Input-axis control (`Lowering A`, `(64, 2, 1, 1, 16, 1)` on `L3`):** `MLComputePlan` selects `CPU` (`cpu_ops = 1`).
- **Split-K `Lowering B` (`11 / 0` ANE) and `Lowering C` (`9 / 0` ANE):** All `8 / 8` live runs execute with `0` CPU ops (`cos_vs_w_hat_fp64 = 1.000000`, `Linf_vs_w_hat = 0.000168–0.000296`, `rmse_vs_orig_w = 0.013573–0.018195`). The `8.07–8.10 MiB` `ane0_dcs_rd_mib_incl_anchor` read per iteration is dominated by the four `1024 x 1024` FP16 ANE anchor convs.

## Scope Limitations and Falsification Boundaries

- Single-host measurement (`MacBookPro18,2`, Apple M1 Max 64 GiB, macOS 27.2.1, AC 140W power).
- Worst-row overflow tests isolate row 0 with single-sign products and benign rows `1..63` (`scale = 5e-4`) so no row triggers the known `V013` `+inf + (-inf)` hardware watchdog hang.
- `ane_peel_runner` reports `MLComputePlan` preferred devices, IOReport AMC/GPU counters, and Tick-2+ AppleSMC rail averages. It does not read ANE clock or frequency residency counters, so burst-to-burst latency spreads are reported as measured without clock attribution.
- Full-matrix accuracy tests use synthetic nonnegative `relu2` and signed small-bulk inputs with fixed spike channels (`17, 4093`, discovered dynamically by the selectors) rather than chronological 2,048-token autoregressive traces. End-to-end logit KL on full 52-layer rollouts remains for follow-up evaluation.
- `WEIGHTS=0`: no model weights or compiled binaries are committed. Real `Dory-2.0-4B-BF16` tensors are read from the local Hugging Face cache at the pinned revision.
- `r4.sh` checks that the committed files agree with each other and with this page. It does not run the ANE, so it cannot confirm the measurements.

## License

Apache License 2.0.
