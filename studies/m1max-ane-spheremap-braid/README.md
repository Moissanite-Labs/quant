# Apple M1 Max ANE SphereMap Palettization and Three-Engine Runs

This study runs non-uniform weight codebooks (SphereMap and Lloyd-Max tables) on the 16-core Apple Neural Engine (ANE H13) of an Apple M1 Max (64 GiB, macOS 27.2.1, AC 140W power) with real `Dory-2.0-4B-BF16` weights. It measures Core ML `constexpr_lut_to_dense` placement and speed, compares looped layers on the ANE and the Metal GPU, and runs ANE, AMX and GPU at the same time on prepared inputs.

`MLComputePlan` gives the device of each operation, and `IOReport` gives the DRAM read counters.

## Offline verification (Linux or macOS)

```sh
./r4.sh
```

`src/verify_wave5_ane.py` uses only the Python standard library. It recomputes the derived files from the raw JSON receipts (looped-layer table, 52-layer projection, energy, TFLOPS, bits per weight). It cross-checks SNR against MSE, and renders every table and result line on this page from the data. `r4.sh` runs it in three isolated Python modes, runs its fault test and checks `SHA256SUMS`.

Latency, power and KL values have no offline source. An edit to one is caught only where another column or this page depends on it.

## Reproduce the measurements

The live runs need an M1 Max, Xcode, `coremltools 9.0` and the MIT telemetry helper from the `sense` repository. The helper is not on the `sense` main branch yet, so fetch it by commit. The `numpy` version was not recorded. The one below is what a sibling ANE study used.

```sh
SENSE="$(mktemp -d)/sense"
git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"
git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b
git -C "$SENSE" checkout FETCH_HEAD
export SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper"
make -C "$SENSE_DIR"
make

python3 -m pip install coremltools==9.0 numpy==2.5.5
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --revision d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be

python3 src/probe_lut_hw_caps.py               # hw_caps_lut_topologies.json
python3 src/exp_a_dory_quant_eval.py           # exp_a_dory_*.csv, L10 stress file, compiled models
python3 src/exp_a_l10_w8_rescue.py             # int8 row and rescue JSON
python3 src/exp_b_c_runner.py                  # exp_b_* and exp_c_*, uses the compiled models
make clean
```

The scan file is reused if it exists. Delete `data/dory_all23_mlp_outlier_profile.csv` to rebuild it. `exp_a_dory_quant_eval.py --skip-a2` rebuilds the accuracy files on the CPU alone. `BENCH_LOCK_DIR` sets the folder used as a run lock.

## 1. Which LUT layouts run on the ANE

One `[12288, 3072]` matrix per layout (`data/hw_caps_lut_topologies.json`):

| Layout | Ops on ANE / GPU / CPU | Median (us) | `ANE0 DCS RD` (MiB) | `CPU DCS RD` (MiB) | Result |
|---|---:|---:|---:|---:|---|
| `lut4_g64_out` | `1 / 0 / 0` | `861.1` | `18.14` | `3.07` | Runs on the ANE, `3.97x` less DRAM than FP16 (`72 MiB`) |
| `lut4_per_tensor_spheremap_h64` | `10 / 0 / 0` | `858.3` | `18.15` | `2.06` | Runs on the ANE (`dc -> H_64 -> lut4 -> dr`) |
| `lut3_g64_out` | `1 / 0 / 0` | `789.6` | `18.15` | `3.48` | Runs on the ANE, reads as much DRAM as 4-bit |
| `lut2_g64_out` | `1 / 0 / 0` | `822.3` | `9.15` | `1.92` | Runs on the ANE, `7.87x` less DRAM than FP16 |
| `lut4_per_out_ch` | `1 / 0 / 0` | `2,041.4` | `19.33` | `4.36` | Runs on the ANE, `2.4x` the time of `lut4_g64_out` |
| `lut4_g64_in` | `0 / 0 / 1` | `3,599.9` | `0.00` | `77.46` | Falls back to the CPU, `4.2x` the time |
| `lut8_vec4_in` | `0 / 0 / 1` | `3,597.3` | `0.01` | `79.25` | Falls back to the CPU, `4.2x` the time |
| `int4_blk64_control` | `0 / 0 / 1` | `3,615.9` | `0.01` | `78.41` | Falls back to the CPU, `4.2x` the time |

Input-axis groups and vector palettes fall back to the CPU without a warning. SphereMap scales the input columns with separate operations instead, so a full `relu2` MLP block (23 operations) stays on the ANE.

## 2. Accuracy on real Dory MLP layers

Ten MLP layers (20 matrices) were scored on one passage of 128 tokens. Each layer runs `RMSNorm -> up_proj -> relu2 -> down_proj`, and its output goes straight to `model.norm_f` and `lm_head`. The hidden state passes only through the tested MLP layers. Attention and all other layers are left out, so these KL values are not whole-model results.

Values are means over the ten layers. The last three columns are live ANE runs on `L1`:

| Arm | Bits per weight | Weight SNR (dB) | Activation SNR (dB) | Logit KL | Top-1 | PPL ratio | p50 (us) | `ANE0 DCS RD` (MiB) | ANE cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16_ref` | `16.000` | ref | ref | ref | ref | ref | `2,949.4` | `144.11` | `0.999998` |
| `arm1a_lut4_g64_out_lm` | `4.001` | `19.62` | `11.27` | `0.0867` | `84.0%` | `1.113` | `1,067.0` | `36.22` | `0.997809` |
| `arm1b_lut4_g64_out_unif` | `4.001` | `10.16` | `4.83` | `0.5390` | `65.5%` | `0.956` | n/a | n/a | n/a |
| `arm1c_lut2_g64_out_lm` | `2.000` | `8.99` | `4.68` | `0.3448` | `70.3%` | `1.093` | `1,048.3` | `18.20` | `0.997772` |
| `arm2a_h64_lut4_g64_out` | `4.001` | `20.02` | `16.64` | `0.0415` | `90.6%` | `1.047` | `1,105.0` | `36.22` | `0.998404` |
| `arm2b_h64_lut2_g64_out` | `2.000` | `9.17` | `6.23` | `0.3188` | `69.8%` | `1.122` | n/a | n/a | n/a |
| `arm2c_spheremap_unguarded_lut4` | `4.007` | `20.21` | `16.85` | `0.0368` | `90.7%` | `1.025` | n/a | n/a | n/a |
| `arm2d_spheremap_guarded_dc4_lut4` | `4.007` | `20.21` | `16.82` | `0.0371` | `90.5%` | `1.026` | `1,117.8` | `36.22` | `0.999989` |
| `arm2e_spheremap_guarded_dc4_lut4g64` | `4.007` | `20.21` | `16.95` | `0.0334` | `90.5%` | `1.034` | `1,129.5` | `36.36` | `0.999988` |
| `arm2f_spheremap_guarded_dc4_lut2g64` | `2.007` | `9.30` | `6.56` | `0.2680` | `70.9%` | `1.071` | `1,116.9` | `18.31` | `0.999982` |
| `arm3_int4_blk64_cpu_trap` | `4.250` | `19.09` | `17.56` | `0.0151` | `93.4%` | `0.995` | `4,922.3` | `0.02` | n/a |
| `arm2g_spheremap_dc4_power07_lut4` | `4.007` | `19.84` | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

`arm2g` covers four layers and has no activation run. `arm3` runs on the CPU, so it has no ANE cosine.

- **`H_64` gives most of the gain:** plain `lut4` to `arm2a` raises activation SNR by `5.37 dB` and lowers KL `2.09x`.
- **SphereMap adds a smaller step:** `arm2a` to `arm2e` adds `0.31 dB` and lowers KL `1.24x`. KL improves on `8` of `10` layers.
- **Both together:** `5.68 dB` and `2.60x` lower KL than plain `lut4`.
- **The `dc_cap = 4` guard was not needed here:** the unguarded `arm2c` has the same largest stored weight as `arm2d` (`2.748` and `2.748`), also passes the Q15.16 check, and scores about the same (KL `0.0368` and `0.0371`).

### ANE precision and the unscaling factor

The live ANE output is closer to an FP64 run of the same decoded weights when SphereMap is used. On `L1` the cosine is `0.997809` for plain `lut4`, `0.998404` with `H_64` and `0.999988` with SphereMap (`arm2e`). On `L10` it rises from `0.998581` to `0.999984`.

To avoid FP16 overflow, `down_proj` inputs are scaled by `0.0625` and outputs by `16.0`. Core ML folds the `16.0` into dense FP16 weights but not into a lookup table. We think the smaller stored values then lose precision in Q15.16, and that SphereMap avoids this because it stores weights near unit RMS. Folding `16.0` into the table by hand might also work. That arm was not run.

### Injected spike on `L10.down_proj`

A scan of all `46` Dory MLP matrices finds `75` columns with RMS below `1e-6`, all in `down_proj` of `L1` to `L17`. They push the raw Sinkhorn column ratio to `1.24e+08` to `2.13e+08`. `L10.down_proj` holds the largest weight (`1.7344`).

**The spike below is synthetic. It was not seen in Dory activations.** The script overwrites input column `3072`, which holds the largest weight, with one constant for all tokens. The constant is `2838.7` times the median column RMS. The factor comes from quant#213, where it is a ratio of weighted column scores, so the two are not the same quantity.

| Arm under the injected spike | Bits per weight | Activation SNR (dB) | Logit KL | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|
| `arm1a_lut4_g64_out_lm` | `4.000` | `0.48` | `3.07` | `11.7%` | `57.81` |
| `arm2a_h64_lut4_g64_out` | `4.000` | `4.17` | `0.481` | `42.2%` | `2.64` |
| `arm2e_spheremap_guarded_dc4_lut4g64` | `4.007` | `6.12` | `0.262` | `37.5%` | `1.54` |
| `arm3_int4_blk64_cpu_trap` | `4.250` | `30.68` | `0.00208` | `91.4%` | `1.01` |
| `arm4_l10_w8_int8_perch_ane_rescue` | `8.001` | `43.38` | `0.000131` | `100.0%` | `0.99` |

The `int8` matrix ran on the ANE (`1/0` ops) in `1,086.2` us and read `36.40 MiB`, half of FP16.

The table shows that storing this one matrix in `int8` survives the injected input. It does not show that real prompts need it.

### Prefill length on the ANE

`L1` with `lut4_g64_out`:

| Tokens | p50 (us) | TFLOPS | `ANE0 WR` (MiB) | `ANE0 RD` (MiB) | `ANE0 DCS RD` (MiB) | SoC power (W) |
|---:|---:|---:|---:|---:|---:|---:|
| `64` | `1,238.3` | `7.36` | `0.42` | `36.75` | `36.13` | `8.19` |
| `128` | `3,264.7` | `5.83` | `6.81` | `115.24` | `36.25` | `8.48` |
| `256` | `5,902.2` | `6.52` | `13.57` | `194.05` | `36.28` | `8.68` |

Throughput is highest at `64` tokens. ANE writes jump at `128`, which fits activations spilling out of on-chip memory.

## 3. Looped layers on Metal and on the ANE

Dory runs its 10 core MLP layers four times per token. `r1` reads cold weights once. `r4` repeats a block of one, two or four layers four times. `x W` is DRAM read per pass divided by the weight size:

| Arm | Working set (MiB) | us per pass | GB/s | `DCS RD` per pass (MiB) | `x W` | SLC hit rate |
|---|---:|---:|---:|---:|---:|---:|
| `metal_fp16_1L_r1_cold` | `144.0` | `482.8` | `312.7` | `144.76` | `1.005` | `0.2%` |
| `metal_fp16_1L_r4_loop` | `144.0` | `441.6` | `341.9` | `144.63` | `1.004` | `0.3%` |
| `metal_lut4_g64_1L_r1_cold` | `36.0` | `208.8` | `180.8` | `36.28` | `1.008` | `0.4%` |
| `metal_lut4_g64_1L_r4_loop_slc` | `36.0` | `183.9` | `205.3` | `21.63` | `0.601` | `41.6%` |
| `metal_lut4_g64_2L_r4_loop_spill` | `72.0` | `180.3` | `209.4` | `35.99` | `1.000` | `1.5%` |
| `metal_lut2_g64_1L_r1_cold` | `18.0` | `159.3` | `118.5` | `18.27` | `1.015` | `1.5%` |
| `metal_lut2_g64_1L_r4_loop_slc` | `18.0` | `135.6` | `139.2` | `5.35` | `0.297` | `70.6%` |
| `metal_lut2_g64_2L_r4_loop_slc` | `36.0` | `133.8` | `141.1` | `11.12` | `0.618` | `41.0%` |
| `metal_lut2_g64_4L_r4_loop_spill` | `72.0` | `133.0` | `142.0` | `17.96` | `0.998` | `3.2%` |
| `ane_fp16_1L_r1` | `144.0` | `3,000.2` | `50.3` | `144.12` | `1.001` | n/a |
| `ane_lut4_g64_1L_r1` | `36.0` | `1,139.5` | `33.1` | `36.20` | `1.005` | n/a |
| `ane_lut4_g64_1L_r4_loop` | `36.0` | `890.6` | `42.4` | `36.15` | `1.004` | n/a |
| `ane_lut2_g64_1L_r1` | `18.0` | `1,129.2` | `16.7` | `18.18` | `1.010` | n/a |
| `ane_lut2_g64_1L_r4_loop` | `18.0` | `877.4` | `21.5` | `18.10` | `1.006` | n/a |

The 48 MiB system level cache (SLC) helps Metal only when one small block repeats back to back. The ANE reads its weights from DRAM on every pass.

### Projection to the 52-layer MLP stack

Each row adds 13 single passes and 40 looped passes per token from the table above. Dory loops all 10 core layers as one block (`360 MiB` at 4 bits), so weights are evicted before the next loop. **The spill rows are the ones that apply.**

| Placement | Loop schedule | MLP time (ms per token) | DRAM read (MiB per token) |
|---|---|---:|---:|
| All Metal, FP16 | spill | `23.94` | `7,667` |
| All Metal, `lut4` | spill | `9.93` | `1,911` |
| All ANE, `lut4` | spill | `50.44` | `1,917` |
| Hybrid, `lut4` | spill | `22.02` | `1,910` |
| All ANE, `lut2` | spill | `49.78` | `960` |
| Hybrid, `lut2` | spill | `20.00` | `955` |
| All Metal, `lut4` | hypothetical SLC reuse | `10.07` | `1,337` |
| Hybrid, `lut4` | hypothetical SLC reuse | `22.17` | `1,336` |
| Hybrid, `lut2` | hypothetical SLC reuse | `20.03` | `681` |

- **No DRAM saving with the schedule the model runs:** hybrid `lut4` reads `1,910 MiB` per token against `1,917 MiB` for all-ANE. For `lut2` it is `955` against `960 MiB`.
- **Time:** hybrid `lut4` takes `22.02 ms`, `2.29x` less than all-ANE. All-Metal is faster still at `9.93 ms`, so the hybrid wins only against all-ANE.
- **Hypothetical SLC reuse:** re-reading one layer four times in a row cuts DRAM per pass `1.67x` (`lut4`) and `3.38x` (`lut2`) against the ANE. Dory does not run in that order.

This is MLP time only. It says nothing about whole-model token rate, and whether moving layers to the ANE frees useful GPU time was not measured. The energy columns in the CSV mix GPU-rail energy with whole-SoC power snapshots, so do not compare them across engines.

## 4. Three engines at once on prepared inputs

The ANE runs the Dory `L1` MLP, AMX runs a `WD-CSD v5` cluster screen, and Metal runs the matching gather. Inputs are fixed before timing. No engine receives another engine's output, and outputs are not compared with a serial run. These are 64 repeated calls per engine, not 64 model layers.

- **Measured:** the serial arm took `323.17 ms` (AMX `89.78`, Metal `82.78`, ANE `150.46`). The overlapped arm took `137.19 ms`, a ratio of `2.36x`.
- **This is not an overlap speedup.** The overlapped arm finished before the ANE stage of the serial arm alone. Overlap of these stages could give at most `2.15x`, so the calls themselves were slower in the serial arm.
- **Likely cause:** each engine idles while the other two run, then has to wake up. A serial ANE call took `2.35 ms`, but `1.07 ms` back to back.
- **Against busy engines the gain almost vanishes:** at the solo rates of the decode arms, 64 calls take `59.7 + 20.4 + 64.5 = 144.6 ms` in series. That is `1.05x` the overlapped time. This is an estimate, because the solo Metal arm batches 16 gathers per command buffer.

We therefore withdraw the `2.36x` speedup claim. `src/wave5_braided_layer.mm` now also times each stage as a back-to-back batch of 64 and reports the ratio against that. This new code passes a compiler syntax check but has not been run on hardware.

Separate arms measured sustained rates:

- **Decode, all engines at once:** ANE `994/s`, Metal `3,262/s` and AMX `1,065/s`, which is `-0.6%` to `+4.2%` against each engine alone. SoC power was `21.48 W`.
- **Prefill, all engines at once:** `19.92 TFLOPS` (ANE `8.74`, Metal `8.84`, AMX `2.34`), `98.2%` of the solo sum, at `63.31 W` SoC and `77.92 W` system power.
- **WD-CSD screen:** `0` FP64 certificate violations over `1,024` clusters, smallest anchor slack `+1.8311`, largest Metal gather error `9.14e-08`.

The prefill power belongs to that arm only. It is not the energy of the overlapped run.

## Limits

- One machine (`MacBookPro18,2`, macOS 27.2.1) and one text passage. There are no error bars on KL.
- Single SMC snapshots in the looped-layer file can show SoC power above system power, because the two sensors update at different times.
- The flow-field variant of SphereMap was not run. Column normalization cancels it exactly, which the verifier checks on a small rational example.

## License

Apache License 2.0. `WEIGHTS=0`: no model weights are included. The Dory tensors are read from the local Hugging Face cache.
