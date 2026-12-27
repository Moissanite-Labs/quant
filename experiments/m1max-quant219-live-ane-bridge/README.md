# Live M1 Max 16-Core ANE Runs of the Q15.16 and LUT Vectors from Pull Request 219

This suite runs the `ane_q15_16_and_lut_vectors.json` test vectors from `Moissanite-Labs/quant` pull request 219 (`sha256: a11252946fc4...`) on the 16-core Apple Neural Engine (ANE H13) of an Apple M1 Max (64 GiB, macOS 27.2.1, AC 140W power). It also runs the real `Dory-2.0-4B` `L6.down_proj` weight matrix with synthetic inputs.

`MLComputePlan` gives the device of each operation, and `IOReport` gives the `ANE0 DCS RD` bytes. Raw `CE2` (`+Inf + (-Inf)`) was not run, because it is known to hang the ANE for about 100 seconds (`V013`). Its pre-scaled form `CE4` was run instead.

## Offline verification (Linux or macOS)

```sh
./r4.sh
```

`src/verify_quant219_ane.py` uses only the Python standard library. It rebuilds the probe inputs from the vector file and models the ANE as integer Q15.16 accumulation. It then checks every `CE` value and every tile output bit saved by the live run, and renders the numbers on this page from the data files. `r4.sh` runs it in three isolated Python modes, runs its fault test and checks `SHA256SUMS`.

Latencies and `ANE0 DCS RD` bytes cannot be recomputed. They are only checked against range limits and against this page.

## Reproduce the measurements

The live run needs an M1 Max and Xcode. It used `coremltools 9.0`, as recorded in the compiled models. Its `numpy` version was not recorded, so the version below is the one a sibling ANE study used.

```sh
python3 -m pip install coremltools==9.0 numpy==2.5.5
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --revision d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be
make build
python3 src/run_quant219_live_ane.py   # ANE: rewrites the live and raw-output CSVs
python3 src/check_weight_blobs.py      # CPU: rewrites data/packed_lut_weight_blobs.csv
python3 src/model_l6_cpu.py            # CPU: rewrites data/l6_cpu_model.json
make clean
```

`src/model_l6_cpu.py --check` compares with the committed JSON instead. It needs only `numpy` and the weights, so it runs on any machine. After a rerun, update this page and `SHA256SUMS`, then run `./r4.sh`.

## 1. `CE1-CE5` accumulator vectors

`8` of `8` executed cases gave the expected status and `1` case was skipped. Each executed probe ran on the ANE (`cpu_ops = 0`, `ANE0 DCS RD = 8.05-10.02 MiB` per iteration, most of it from a parallel 8 MiB anchor convolution).

| Case (`K`) | Expected | Live ANE output | GPU / CPU | Note |
|---|---|---|---|---|
| `CE1_boundary_safe` (`64`) | `FINITE` | `32752.0` (`0x77ff`) | `32752.0 / 32752.0` | Exact match |
| `CE1_boundary_overflow` (`64`) | `POS_INF` | `+inf` (`0x7c00`) | `32768.0 / 32768.0` | The ANE overflows at `32768`, the FP16 GPU and CPU do not |
| `CE2_watchdog_hang_zero_dot` (`64`) | `WATCHDOG_HANG` | `SKIPPED` | `SKIPPED / SKIPPED` | Not run, on any device |
| `CE3a_direct_fp16_cast` (`64`) | `POS_INF` | `+inf` (`0x7c00`) | `32768.0 / 32768.0` | `fp16(512 - 2^-17)` is `512.0`, so this repeats `CE1` |
| `CE3b_true_fp16_rna_drift_over` (`64`) | `POS_INF` | `+inf` (`0x7c00`) | `32768.0 / 32768.0` | Real sum `32768 - 2^-13`, 16 products round up and overflow |
| `CE3c_true_fp16_rna_drift_safe` (`64`) | `FINITE` | `32768.0` (`0x7800`) | `32768.0 / 32768.0` | 15 such products leave `32768 - 2^-16`, which is finite |
| `CE4_prescale_cure_of_CE2` (`64`) | `FINITE` | `0.0` (`0x0000`) | `0.0 / 0.0` | `alpha = 0x37ff` makes `CE2` safe |
| `CE5_q219_amax160_uncured` (`12288`) | `POS_INF` | `+inf` (`0x7c00`) | `21072.0 / 21072.0` | Exact sum `38448.4` overflows the ANE |
| `CE5_q219_amax160_global_alpha` (`12288`) | `FINITE` | `32768.0` (`0x7800`) | `17808.0 / 17808.0` | `alpha = 0x3ad1` lowers the exact sum to `32760.1` |

- **Rounding drift is real:** the `CE3` input `67108863/131072` in the vector file is not a binary16 value and rounds to `512.0`. `CE3b` and `CE3c` replace it with exact binary16 inputs. Sixteen products of `2^-17` each round up to `2^-16` and overflow a real sum that is below `32768`. Fifteen do not.
- **FP16 GPU and CPU lose small terms:** on `CE5` both Core ML paths return exactly what a running binary16 sum gives (`17808.0` against an exact `32760.1`, `45.6%` low). The ANE returns `32768.0`, the nearest binary16 value.
- **The `CE5` row is synthetic:** the vector file draws it from a Gaussian and scales it to `w_l1 = 240.303`. It is not a slice of the model.

## 2. `L6.down_proj` (`[3072, 12288]`) and spike handling

The weights are real. **The inputs are synthetic PRNG vectors, not captured activations.** Channels `17` and `4093` hold `160` and `-155`. The other channels are either 10% dense and uniform in `+-24` ("bulk <= 24"), or Gaussian with standard deviation `0.012` ("small bulk").

### Overflow on the worst row

- Row `1276` has `w_l1 = 436.103`, so it can overflow once every input reaches `75.14`. With all inputs aligned at `160` the live ANE returned `+inf` uncured and `+inf` with `alpha = 0x3ad1`.
- A third run drove the same row at amplitude `24` with channels `17` and `4093` set to zero. It returned `10464.0`. This is not a peel, only a smaller input. With both spikes put back at `160` the exact sum is `10485.4`, which is also finite without any peel.
- The p50 latencies of these three anchored probes were `548.0`, `508.2` and `603.2` us.
- The same `alpha` is safe for the `CE5` row, whose `w_l1` is `1.81x` smaller. An `A_max* = 136.4` limit taken from that row does not hold for the full matrix.

### Error on the full matrix

In the peel arms the ANE sees only the bulk. The host adds the two spike products in FP64, and p50 leaves that work out. The live peel errors are therefore a best case, not a deployable result. The FP16 alpha rows also undo alpha in host FP64.

| Input, weights | Method | Source | ANE / CPU ops | p50 (us) | RMSE vs FP64 | `Linf` vs FP64 | Row 0 early-zero products |
|---|---|---|---:|---:|---:|---:|---:|
| bulk <= 24, FP16 | uncured | live | `1/0` | `1634.1` | `0.002462` | `0.015444` | `0` |
| bulk <= 24, FP16 | global alpha | live | `1/0` | `1622.2` | `0.003519` | `0.019946` | `0` |
| bulk <= 24, FP16 | peel, spikes added in host FP64 | live | `1/0` | `1626.1` | `0.002231` | `0.012238` | `0` |
| bulk <= 24, FP16 | peel, spikes added in FP16 | CPU model | n/a | n/a | `0.003575` | `0.022077` | n/a |
| bulk <= 24, `lut4_g64` | uncured | live | `1/0` | `719.0` | `0.002476` | `0.0148` | `0` |
| bulk <= 24, `lut4_g64` | global alpha | live | `3/0` | `728.1` | `0.005467` | `0.027432` | `0` |
| bulk <= 24, `lut4_g64` | global alpha, folded into the table | CPU model | n/a | n/a | `0.003719` | `0.01653` | n/a |
| bulk <= 24, `lut4_g64` | peel, spikes added in host FP64 | live | `1/0` | `701.0` | `0.002238` | `0.015368` | `0` |
| bulk <= 24, `lut4_g64` | peel, spikes added in FP16 | CPU model | n/a | n/a | `0.003612` | `0.022583` | n/a |
| small bulk, FP16 | uncured | CPU model | n/a | n/a | `0.00133` | `0.007279` | n/a |
| small bulk, FP16 | global alpha | live | `1/0` | `1595.2` | `0.001771` | `0.01189` | `2565` |
| small bulk, FP16 | peel, spikes added in host FP64 | live | `1/0` | `1595.6` | `0.000716` | `0.00331` | `2284` |
| small bulk, FP16 | peel, spikes added in FP16 | CPU model | n/a | n/a | `0.001688` | `0.010444` | n/a |
| small bulk, `lut4_g64` | uncured | CPU model | n/a | n/a | `0.001326` | `0.00791` | n/a |
| small bulk, `lut4_g64` | global alpha | live | `3/0` | `676.4` | `0.003531` | `0.01584` | `2416` |
| small bulk, `lut4_g64` | global alpha, folded into the table | CPU model | n/a | n/a | `0.001822` | `0.008269` | n/a |
| small bulk, `lut4_g64` | peel, spikes added in host FP64 | live | `1/0` | `714.2` | `0.00076` | `0.003002` | `2104` |
| small bulk, `lut4_g64` | peel, spikes added in FP16 | CPU model | n/a | n/a | `0.001757` | `0.010023` | n/a |

`src/model_l6_cpu.py` reproduces the saved ANE outputs bit for bit on `10` of `10` full-matrix arms (`3,072` outputs each). It also supplies the `CPU model` rows, which were never run on the ANE.

`ANE0 DCS RD` per iteration was `72.39-72.40 MiB` for FP16, `18.41-18.45 MiB` for `lut4` and `9.95-9.97 MiB` for the row `1276` probes.

- **Against uncured, live:** the gain on bulk <= 24 is only `1.10x` (FP16) and `1.11x` (`lut4`).
- **Against uncured, small bulk:** the CPU model gives `1.86x` (FP16) and `1.74x` (`lut4`).
- **Against global alpha, live:** `1.58x` and `2.47x` (FP16), `2.44x` and `4.65x` (`lut4`). The `lut4` baseline is handicapped: it applies alpha with two extra FP16 multiplies at run time.
- **Against alpha folded into the `lut4` table:** the CPU model lowers those two ratios to `1.66x` and `2.40x`.
- **With the spike part also in FP16:** peeling is worse than doing nothing. Modelled RMSE is `27%-46%` higher than uncured in all `4` cases.

So these data do not show an accuracy benefit from peeling two spikes when everything stays in FP16. They show that global alpha costs accuracy, and that a host FP64 sum is more accurate than an FP16 output. In the "FP16" rows the two spike products are summed exactly and rounded once, then added to the ANE output with one more rounding.

## 3. Packed `64 x 128` `LUT4`/`LUT2` tiles

- **Wire format:** all `10` packed tiles match the `packed_u8_sha256` and the first four little-endian words stored in the vector file. This is an integrity check on the format. No `sm_86` code was run.
- **Bytes inside Core ML:** the runner unpacks the tiles to indices and `coremltools` packs them again. The packed bytes appear unchanged in all `22` compiled weight files (`data/packed_lut_weight_blobs.csv`). The two Lowering A models hold each tile as one run. The split-K models hold the left and right half of each row as separate runs. The compiled files are not committed, so `r4.sh` cannot repeat this search.
- **Input-axis tables fall back to the CPU:** a single convolution with input-axis LUT groups (`(64, 2, 1, 1, 16, 1)` or `(1, 2, 1, 1, 16, 1)`) was placed on the CPU (`5/1` ops).
- **Split-K runs on the ANE:** `20` of `20` runs had `cpu_ops = 0` and `ANE0 DCS RD = 8.04-8.11 MiB` per iteration. Lowering B uses shared codebooks plus a post-scale (`12/0` ops). Lowering C folds the scales into per-row tables (`10/0` ops).
- **Error:** `max_abs_err = 0.000175-0.000846` against the FP32 reference in the vector file, `0.000183-0.000901` against its Q15.16 simulator (`LUT4` only) and `0.000732-0.001953` against Core ML on the CPU. Cosine rounds to `1.000000`.

The offline model reproduces all `1,280` saved ANE outputs and all `1,280` saved CPU outputs bit for bit. These outputs were copied from the working folder of the live run after the review, together with the `L6` output hashes.

## Limits and license

- One M1 Max (`MacBookPro18,2`, macOS 27.2.1). Other ANE generations may differ.
- `lut4_g64` here is a Lloyd-Max table per 64 output rows, made by `src/spheremap_quant.py`. Its reference is the decoded `lut4` matrix, not the original weights.
- The `lut4` arm with alpha folded into the table exists only in the CPU model. It still needs a live run.
- Apache License 2.0. `WEIGHTS=0`: the Dory weights are read from the local Hugging Face cache, and only hashes of the `L6` outputs are committed.
