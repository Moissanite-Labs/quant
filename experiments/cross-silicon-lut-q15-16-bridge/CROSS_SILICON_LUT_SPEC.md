# Cross-Silicon Lookup-Table Quantization and Certified ANE Q15.16 Bridge

This specification defines a shared 4-bit and 2-bit lookup-table (LUT) weight format that runs natively on both Apple Silicon Neural Engine (ANE) and NVIDIA Ampere (`sm_86`) GPUs without repacking weight bytes. It also proves exact rational bounds that prevent fixed-point accumulation overflow and hardware watchdog hangs on M1 Max ANE.

## 1. Exact Q15.16 No-Overflow Certificate for M1 Max ANE

M1 Max ANE accumulates matrix products in signed `Q15.16` fixed-point arithmetic using round-half-away-from-zero (RNA). Any intermediate partial sum reaching `32768` converts to `+Inf` (and `-32768` to `-Inf`), and adding opposite infinities (`+Inf + (-Inf)`) triggers a 100-second hardware watchdog hang.

Bounding only the final dot product `|w . x| < 32768` is unsafe because an intermediate sum can overflow before a later term cancels it (counterexample `CE2`: `[+128, -128] . [256, 256] = 0` hangs). Each RNA step also adds up to `2^-17`, so `K` terms can drift past `32768` even when their exact sum is below `32768` (`CE3`: `64` terms of `512 - 2^-17`).

For a quantized row `w_hat` of length `K` in groups of `g = 64`, four exact rational (`fractions.Fraction`) bounds prevent intermediate overflow in any accumulation order:

- **Activation-bound L1 envelope (`|x_j| <= A_max`):** `S_l1 = A_max * sum_j |w_hat_j| + K * 2^-17 < 32768`, with single-term guard `A_max * max_j |w_hat_j| + 2^-17 < 32768`. This gives safe ceiling `A_max* = (32768 - K * 2^-17) / ||w_hat||_1` and pre-scale `alpha_r = (32768 - K * 2^-17 - 2^-16) / (A_max * ||w_hat||_1)`.

- **Pre-scale cure (`CE4`):** Multiplying `w_hat` by the largest IEEE binary16 value `<= alpha_r` cures `CE2` (`alpha_r = 0.499755859375`, `0x37ff`, finite output `0.0`).

- **Group-LUT upper envelope (`O(K / 64)`):** For per-group scales `s_m` and codebook `C_m`, `S_grp = A_max * 64 * sum_{m=1}^{K/64} (s_m * max_k |c_{m,k}|) + K * 2^-17 < 32768`.

- **RMSNorm L2 exact-squared check:** For layers fed by RMSNorm (`x_j = gamma_j * h_j / RMS(h)`), Cauchy-Schwarz gives `K * sum_j (gamma_j * w_hat_j)^2 < (32768 - K * 2^-17)^2`, evaluated over exact rationals without square-root approximation.

- **Verification counts:** `verify_cross_silicon_lut.py` verifies `128/128` adversarial sorted-order trials (`max_rna_err_over_bound = 0.0`), `6/6` boundary counterexamples, and `8/8` fault-injection traps.

## 2. Worst-Case Quantization Error and Empirical Signal-to-Noise Comparison

For group `m` with scale `s_m`, sorted codebook `c_0 < ... < c_{L-1}`, and maximum weight magnitude `M_m = max |w|`, the exact worst-case element error is `eps_inf(m) = max(0.5 * s_m * max_k (c_{k+1} - c_k), max(0, M_m - s_m * max |c|))`. That bounds dot-product error by `|<w - w_hat, x>| <= sum_m ||x_m||_1 * eps_inf(m)`.

Uniform symmetric INT4 (`15` levels) uses flat spacing `M_m / 14` (`~0.189 * sigma` on a 64-weight Gaussian group). The 16-entry `SphereMap-S63` table (`c_max = 2.6211`, core half-gap `0.1224 * sigma`) shrinks core error by `1.55x`, while `Lloyd-t3` (`c_max = 9.656`, core `0.1371 * sigma`) covers heavy tails. At 2 bits, `SphereMap-S63` (`{+-0.4517, +-1.4990}`) nearly halves uniform UINT2 (`R / 6`) core spacing.

The table reports signal-to-quantization-noise ratio (SQNR, dB) and exact `Q15.16` row certificates from `verify_cross_silicon_lut.py` on synthetic distributions (`64 x 2048`), a uniform negative control, and 64-row slices of locally cached `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` weights (`0` downloads).

Bit rates include scale or codebook overhead: `Tile4b` (`64 x 64` shared FP16 LUT) uses `4.0625` bits per weight (bpw), `INT4`/`S63-4b`/`t3-4b` use `4.25` bpw, `UINT4` uses `4.50` bpw, `BestLUT2` uses `2.0156` to `2.25` bpw, and `UINT2` uses `2.50` bpw.

| Distribution / Cached Dory-2.0-4B Layer | `INT4` | `UINT4` | `S63-4b` | `t3-4b` | `Tile4b` | `UINT2` | `BestLUT2` | `w_l1` / `A_max*` / `S_l2` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gaussian` (synthetic) | `19.38` | `20.94` | `20.86` | `17.59` | `19.87` | `6.94` | `9.52` | synthetic |
| `student_t3` (synthetic) | `14.83` | `17.76` | `14.80` | `17.85` | `14.31` | `3.56` | `6.33` | synthetic |
| `dory_like_outlier` (synthetic) | `12.68` | `16.29` | `13.53` | `18.77` | `13.38` | `2.03` | `6.42` | synthetic |
| `uniform_null` (negative control) | `23.14` | `23.94` | `21.54` | `17.43` | `24.14` | `9.93` | `12.07` | uniform beats `S63-4b` (`-1.60` dB) |
| `Dory L5.k_proj` (`1024 x 3072`) | `19.10` | `15.55` | `11.23` | `16.81` | `15.15` | `1.75` | `8.41` | `14.89` / `2200.5` / `21.69` safe |
| `Dory L5.q_proj` (`3072 x 3072`) | `16.32` | `15.98` | `12.61` | `17.27` | `15.35` | `2.08` | `7.06` | `14.57` / `2248.8` / `5.71` safe |
| `Dory L5.o_proj` (`3072 x 3072`) | `18.26` | `20.18` | `19.58` | `17.53` | `17.61` | `6.06` | `8.73` | `38.15` / `858.9` / post-attn safe |
| `Dory L6.up_proj` (`12288 x 3072`) | `19.28` | `20.94` | `20.66` | `17.56` | `19.40` | `6.90` | `9.46` | `68.17` / `480.7` / `19.05` safe |
| `Dory L6.down_proj` (`3072 x 12288`) | `19.13` | `20.80` | `20.58` | `17.56` | `19.39` | `6.79` | `9.37` | `240.30` / `136.4` (`S_l1=19224` at `80`) |

Key empirical constraints from the table:

1. **2-bit non-uniform LUTs outperform uniform UINT2 everywhere:** Gains range from `+2.56` dB on `L6.up_proj` to `+6.66` dB on `L5.k_proj`, at `0.25` to `0.48` fewer bits per weight.

2. **Unrotated outlier projections need `H_64` pre-rotation before Gaussian LUT4:** `S63-4b` beats `INT4` by `+1.32` to `+1.45` dB on `o_proj`/`up_proj`/`down_proj`, but clips unrotated `L5.k_proj` (`11.23` vs `19.10` dB). Orthogonal 64-point Walsh-Hadamard rotation (`H_64`, dot-product error `< 1e-12`) raises synthetic outlier `S63-4b` from `13.59` to `21.39` dB (`+7.81` dB) and `Tile4b` from `12.98` to `18.72` dB.

3. **`L6.down_proj` is the only Q15.16 overflow bottleneck:** RMSNorm layers stay far below `32768` (`S_l2 <= 21.7`), while `L6.down_proj` receives unbounded SwiGLU outputs and has `A_max* = 136.4`. Vector `CE5` (`K = 12288`, `w_l1 = 240.303`) fails at `A_max = 160` (`S_l1 = 38448.5`) and passes (`S_l1 = 32760.1`) under binary16 pre-scale `alpha_r = 0.85205078125` (`0x3ad1`, absorbable into `up_proj`).

## 3. Zero-Repack Binary Layout and `sm_86` Register-LUT Compilation

CoreML `constexpr_lut_to_dense` packs 4-bit indices two per `uint8` byte, low nibble first (`b = i0 | (i1 << 4)`), and 2-bit indices four per byte from least significant bit upward (`i0 | (i1 << 2) | (i2 << 4) | (i3 << 6)`). Reading those bytes as little-endian `uint32` or `uint4` words on NVIDIA `sm_86` yields the exact same index sequence with zero repacking (`4bit = True`, `2bit = True`).

Compiling `spheremap_lut4_g64_gemv_sm86` and `spheremap_lut2_g64_gemv_sm86` on CPU with `nvcc 13.4` and `ptxas -v -arch=sm_86` (`CUDA_VISIBLE_DEVICES=""`) verifies the instruction mix:

- `ld.global.b8`: `0` (zero scalar byte loads)

- `ld.global.v4.u32`: `19` (128-bit vectorized loads fetching 32 4-bit weights or 64 2-bit weights per load)

- `shfl.sync.idx.b32`: `128` (16-entry FP16 LUT held in warp register lanes `0..15`)

- Shared memory: `0` bytes; register usage: `40` per thread for both kernels; spills: `0` bytes.

## 4. Why Non-Uniform LUTs Unify ANE, `sm_86`, and Orthogonal Head Geometry

1. **Observed bottleneck:** Blockwise uniform linear quantization (`int4_blk64`) falls back to CPU on M1 Max ANE, while unrotated Gaussian LUT4 clips high-kurtosis attention projections and unscaled `down_proj` risks `Q15.16` watchdog hangs.

2. **Hardware mechanism:** ANE silicon has dedicated `constexpr_lut_to_dense` hardware decompression (`4x` compression at 4 bits, `8x` at 2 bits) coupled to `Q15.16` RNA accumulators. On `sm_86`, single-token decode is memory-bandwidth bound (`ld.global.v4.u32`) and warp shuffles (`shfl.sync.idx.b32`) evaluate a 16-entry FP16 LUT in registers without shared memory.

3. **Shared algebraic condition:** Both targets consume the identical `uint8` low-nibble-first index stream and 16-entry FP16 table. Orthogonal `H_64` pre-rotation (and orthogonal congruence on rotary-free attention heads) makes weight groups nearly Gaussian so one fixed `SphereMap-S63` table or `64 x 64` tile table reaches `18.7` to `21.4` dB.

4. **Unified checkpoint contract:** Combining `H_64` pre-rotation, `Q15.16`-certified `alpha_r` pre-scaling on `down_proj`, and bit-identical LUT4/LUT2 index streams lets one checkpoint run natively on M1 Max ANE and RTX `sm_86` without format conversion. Live M1 Max ANE runtime measurements using `ane_q15_16_and_lut_vectors.json` remain to be executed on Apple Silicon hardware.
