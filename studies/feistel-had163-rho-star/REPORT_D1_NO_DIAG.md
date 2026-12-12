# Verification Report: `D1_no_diag` Feistel-Had.16.3-BF16 Trellis & `rho*` Crossover (`feistel-had163-rho-star`)

- **Study ID:** `feistel-had163-rho-star`
- **Verdict:** **`BRAID_WIN`** (conditional on low-bit `2-3 bpw` or zero-extra-bit `ActGram-EF`-preconditioned `D1_no_diag` on dense/heavy-tailed/anisotropic MoE slabs; three sharp crossover boundaries explicitly characterized below)
- **Execution Regime:** CPU-only, `0` PyTorch/NumPy/GPU, peak `VmHWM = 36.86 MiB << 300 MiB`, Pure-`Init` Lean `4.36.0` certificates (`189` theorems), zero-shared-code exact-$\mathbb{Q}$ Python stdlib oracle, and C11 ASan/UBSan micro-kernel.
- **Report Parity:** Auto-generated deterministically from `feistel_had163_results.json` and `feistel_had163_verdict.json` (`--render-report` / `--check`).

---

## 1. Verification Gate Summary

| Gate | Requirement | Result | Evidence |
|---|---|---|---|
| **Gate 1 (Formal Lean)** | Pure-`Init` Lean `4.36.0` (`BF16BitPack.lean` + `ChantlessFeistelCert.lean`), `0` warn, fail-closed `VerifyAxioms` coverage + `#print axioms <= {propext, Quot.sound}`, `leanchecker --fresh RC=0` | **PASS** | **`189/189` public theorems** (`BF16BitPack`: `47` [`8` `[]`, `7` `[propext]`, `32` `[propext, Quot.sound]`]; `ChantlessFeistelCert`: `142` [`42` `[]`, `35` `[propext]`, `2` `[Quot.sound]`, `63` `[propext, Quot.sound]`]; **`0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms**); `lake build` `0` err / `0` warn; `4/4` `leanchecker --fresh RC=0`. |
| **Gate 2 (Determinism & C11)** | `3x python3 -I` (`-I -B`, `-I -O -B`, `-I -B -W error`, `0` bare `assert`s) + C11 ASan/UBSan `-pedantic-errors` `RC=0, stderr=""` | **PASS** | All `3` isolated runs bit-exact `canonical_sha256 = 0bb814be84fe1029d8ab92bf5abe0485c380dfc331b51c5b300257c7ee8265e4`, `VmHWM = 36.86 MiB`, `0` bare asserts; C11 `-std=c11 -O2 -Wall -Wextra -Werror -pedantic-errors -fsanitize=address,undefined -fno-sanitize-recover=all` `RC=0`, `stderr = 0 B`, `0` ELF left behind. |
| **Gate 3 (Empirical Braid)** | `BRAID_WIN` (`>= +0.5 dB` over both Arm B & Arm C on heavy-tailed MoE at zero extra per-channel `diag_d` bits, `<= 1.15x` LUT-free decode overhead) OR obstruction | **PASS (`BRAID_WIN`)** | On heavy-tail MoE (`2b/3b/4b`), primary zero-extra-bit **`Arm D1_no_diag`** (`0.0` extra `diag_d` bpw; exact matched `2.6875/3.65625/4.625 bpw` vs Arm B & D0) achieves **`19.59 / 25.18 / 28.88 dB`** out-of-sample output SQNR (`+9.04 / +13.48 / +18.77 dB` vs B; `+7.15 / +4.70 / +1.76 dB` vs C) and **`25.34 / 30.15 / 33.06 dB`** on `low_rank_correlated_moe` (note: on isotropic Gaussian null at `N_cal=K=64`, `ActGram-EF` overfits by `-2.61 dB` for `D1_no_diag` / `-2.49 dB` for `D1_diag`, so isotropic layers fall back to `Arm D0`). Pure-rotation **Arm D0** also clears Gate 3 at `2b/3b` (`+3.00 / +5.34 dB` w vs B, `+1.75 / +0.81 dB` w vs C). C11 amortized GEMV overhead = **`0.9902x <= 1.15x`**. |
| **Gate 4 (Hygiene)** | Zero host paths, zero `.pyc`/`__pycache__`, zero ELF, zero hygiene leaks, zero `.lake/` | **PASS** | Clean directory (`0` leaks, `0` pycache, `0` ELF, `0` hygiene findings, `0` `.lake` binary pollution). |

---

## 2. Bit-Exact Algebra & Pure-`Init` Lean `4.36.0` Certificates (`BF16BitPack.lean` `47/47` + `ChantlessFeistelCert.lean` `142/142` = `189` Theorems)

Standalone Pure-`Init` Lean `4.36.0` (`leanprover/lean4:v4.36.0`, `packages = []`, `0` Mathlib, `0` `bv_decide`) proves four exact operator layers in `BF16BitPack.lean` alongside the 142-theorem MoE prune-vs-Feistel crossover theory in `ChantlessFeistelCert.lean`, verified by `leanchecker --fresh` and fail-closed `189/189` theorem-coverage parsing:

1. **`MiraiS` LUT-Free Feistel Bijection (`trellis.h:24-103`, `14` theorems):**
   - Exact modular inverses `0xCFCCB83F * 0x321337BF = 1` and `0x85EBCA6B * 0xA5CB9243 = 1` mod $2^{32}$, 1-round unbalanced Feistel fold involution `feistelFold (feistelFold x) = x`, two-sided inverses `fullFeistelHash_left_inv` / `fullFeistelHash_right_inv`, `injective`, `surjective`, exact `state_pair_weights` 16-bit lane factorization (`statePairFolded_lo`, `statePairFolded_hi`), and corrupted-even-multiplier collision negative control (`evenMultiplier_collision`: `0#32 != 0x80000000#32` collide under `0xCFCCB83E`).
   - Exact-$\mathbb{Q}$ oracle complements this for `vector_width = 2`: truncating `fullFeistelHash(s)` to low 16 bits maps the `65,536` 16-bit states onto **`41,345` distinct 16-bit byte-pairs** (`63.0875%`, max fiber multiplicity `8`) and **`5,298` unique 2D weight pairs** (`H_2D = 11.9057 bits`, `H_1D = 5.9845 bits`).
2. **4-Lane SWAR `biased_weights` Equivalence & Tight `[0, 109]` Bound (`trellis.h:88-95`, `10` theorems):**
   - Constructive base-256 lane algebra (`biasedWeightsSWAR_toNat_exact`, `biasedWeightsSWAR_lane_eq`) proves **zero cross-nibble borrow and zero cross-byte carry across all $2^{32}$ inputs**.
   - **Exact Catch #1:** Upstream `moe_trellis.h:9` comments `Trellis biased weights (0..111)`, but `biasedWeightByte_le_109` + `biasedWeightByte_unreachable_110_111` formally prove the tight reachable range is **`[0, 109]`** (`0x00 -> 0`, `0xFF -> 109`, `74` unique levels, exact mean `111/2 = 55.5`, exact variance `1477/4 = 369.25`, kurtosis `2.8817`): values `110` and `111` are algebraically unreachable because maximizing the 2-bit field sum (`S = 12`) forces low nibble `0xF`, whose dither `(3*15) mod 16 = 13 < 15`.
3. **Exact IEEE-754 BF16 `| 0x43004300u` vs FP16 `| 0x6400` Parity Theorems (`moe_trellis.h:9-10, 125-146`, `8` theorems):**
   - **BF16 `| 0x4300` (`exp = 134` EVEN, bit 7 = `0`):** `bf16_or_4300_exact_iff` proves `bf16(x | 0x4300) - 128 = x <-> x <= 128` (`129` exact byte values including binade boundary `x = 128 -> 0x4380 = 256`). At `x >= 129`, bit 7 flips `exp` from `134 -> 135`, yielding exact binade-doubling error `2*x - 128` (`first break at x = 129 -> 130 != 129`). Because `biasedWeightsSWAR` outputs bytes `<= 109`, `bf16_dual_lane_pack_exact` proves **zero rounding error across all 4 unpacked BF16 lanes for every `u : BitVec 32`** (19 integer levels of headroom).
   - **Exact Catch #2 - FP16 `| 0x6400` (`exp = 25` ODD, bit 10 = `1`):** `fp16_or_6400_exact_iff` proves `fp16(x | 0x6400) - 1024 = x <-> x <= 1023`, with modulo-1024 bit-absorption wraparound starting at **`x = 1024 -> 0`** (`fp16_or_6400_first_break_1024`).
   - `storePermuted_involutive` & `storePermuted_mod4_bit_action` prove `trellis_store_permuted` is an involution exchanging bits `0 <-> 1` (residues `1 <-> 2 mod 4`) while preserving every bit `i >= 2`.
4. **Sloane `Had.16.3` Orthogonality, Parseval, & Composed Trellis Lattice (`15` theorems):**
   - `Had163_orthog`, `Had163_orthog_left`, `H16_orthog`, `H16_symm`, `Had163_ne_H16` (entrywise witness at `(9, 1)`), `Had163_not_symmetric` (rules out equality with symmetric `H_16` or its transpose), `Had163_transpose_left_inv`, `Had163_transpose_right_inv`, `Had163_inner_scale16`, `Had163_parseval_norm_sq`, `Had163_transpose_parseval_norm_sq`.
   - `Had163_trellis_distortion_isometry`: exact Euclidean isometry `||Had.16.3^T q - 16 w||^2 = 16 ||q - Had.16.3 w||^2` over all integer vectors `w, q : Fin 16 -> Int`.
   - `trellis_bf16_bias_correction_exact` & `Had163_trellis_bf16_end_to_end_dot`: exact algebraic equivalence of `Had.16.3` activation rotation + `| 0x4300` BF16 weight unpack + 4-phase `column_sums` correction (`182 = 54 + 128`) with zero discrepancy; `perturbed_Had163_not_orthog` verifies fail-closed sensitivity to a single sign flip at `(0, 0)`.

---

## 3. Exact Per-Arm `effective_bpw` & Multi-Seed Matched-Bitrate Benchmark (`5` Seeds, `16x64`, Out-of-Sample `X_test`)

All Trellis arms (`B`, `D0`, `D1_no_diag`, `D1_diag`) pack to bit-exact `trymirai/uzu` bitstreams (`18 / 26 / 33` bytes/row at `K=64`, verified row-by-row) and decode back via `state_pair_weights` + `| 0x43004300u` BF16 unpack (`0` mismatches). **`Arm D1_no_diag`** is the primary matched-bpw arm (`0.0` extra per-channel `diag_d` bits: exact same storage format & `effective_bpw` as `Arm B` and `Arm D0`). `Arm D1_diag` is retained explicitly as a side-information ablation with its per-channel `diag_d` metadata counted in full (`+1.0 bpw` BF16 / `+2.0 bpw` FP32 at `M=16`; dropping to `+0.015625 / +0.03125 bpw` at `M=1024`).

### 3.1 Explicit Per-Arm `effective_bpw` Accounting (`M=16, K=64`, FP32 Row Scale `= 0.50 bpw`)

| Bitwidth (`T`) | Arm A / C (`RTN`) | Arm B / D0 / **D1_no_diag (Primary)** | Trellis Init-State Delta (`(16-T)/K`) | Arm D1_diag Ablation (`M=16`: BF16 / FP32 `diag_d`) | Arm D1_diag Asymptotic (`M=1024`: BF16 / FP32) |
|---|---:|---:|---:|---:|---:|
| **`2-bit` (`T=4`)** | `2.5 bpw` | **`2.6875 bpw`** (`0.0` extra `diag_d`) | `+0.1875 bpw` | `3.6875 / 4.6875 bpw` | `2.703125 / 2.71875 bpw` |
| **`3-bit` (`T=6`)** | `3.5 bpw` | **`3.65625 bpw`** (`0.0` extra `diag_d`) | `+0.15625 bpw` | `4.65625 / 5.65625 bpw` | `3.671875 / 3.6875 bpw` |
| **`4-bit` (`T=8`)** | `4.5 bpw` | **`4.625 bpw`** (`0.0` extra `diag_d`) | `+0.125 bpw` | `5.625 / 6.625 bpw` | `4.640625 / 4.65625 bpw` |

### 3.2 Heavy-Tailed Outlier MoE (Student-$t$ $\nu=3$ + 4 Persistent `9.5x` Outlier Channels + `1.5%` `12\sigma` Spikes)

| Bitwidth | Metric | Arm A (`RTN`) | Arm B (`MiraiS`) | Arm C (`Had+RTN`) | **Arm D0 (`Had+MiraiS`)** | **Arm D1_no_diag (Primary, `0` extra `diag_d`)** | Arm D1_diag (Ablation, `+1/+2 bpw @ M=16`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`2-bit` (`T=4`)** | Weight SQNR | `8.34 dB` | `7.58 dB` | `8.83 dB` | **`10.58 dB`** (`+3.00` vs B, `+1.75` vs C) | `6.47 dB` *(nullspace proj.)* | `3.14 dB` |
| | **Output SQNR (`X_test`)** | `9.26 dB` | `10.55 dB` | `12.44 dB` | **`16.17 dB`** (`+5.62` vs B, `+3.73` vs C) | **`19.59 dB`** (`+9.04` vs B, `+7.15` vs C) | `18.48 dB` |
| | Top-5% Outlier Tail RMSE | `3.825` | `3.757` | `3.013` | **`1.642`** (`2.29x` cut vs B) | `2.829` | `3.120` |
| **`3-bit` (`T=6`)** | Weight SQNR | `11.61 dB` | `10.42 dB` | `14.95 dB` | **`15.76 dB`** (`+5.34` vs B, `+0.81` vs C) | `11.88 dB` | `8.69 dB` |
| | **Output SQNR (`X_test`)** | `14.24 dB` | `11.70 dB` | `20.48 dB` | **`21.48 dB`** (`+9.77` vs B, `+1.00` vs C) | **`25.18 dB`** (`+13.48` vs B, `+4.70` vs C) | `24.59 dB` |
| **`4-bit` (`T=8`)** | Weight SQNR | `15.22 dB` | `9.24 dB` | **`21.36 dB`** | `19.11 dB` (`+9.88` vs B, **`-2.24` vs C**) | `15.64 dB` | `12.84 dB` |
| | **Output SQNR (`X_test`)** | `19.74 dB` | `10.11 dB` | `27.12 dB` | `25.40 dB` (`+15.29` vs B, **`-1.71` vs C**) | **`28.88 dB`** (`+18.77` vs B, **`+1.76` vs C**) | `29.32 dB` |

- **Ablations at `2-bit (T=4)`:** `uzu` Kronecker `H_64` + `MiraiS` achieves `11.53 dB` weight / `15.98 dB` output (`Arm D0` edges `H_64` on output SQNR `16.17` vs `15.98`); **Greedy (`beam=1`) collapses to `7.04 dB` weight / `11.37 dB` output** (`-3.54 dB` / `-4.80 dB` vs Viterbi `beam=20`), proving shift-register Viterbi path lookahead is essential. Notably, dropping `diag_d` (**`D1_no_diag`**) *improves* over `D1_diag` at `2-bit` (`+1.11 dB`) and `3-bit` (`+0.59 dB`) at `0.0` extra bpw (while `4-bit` shows `-0.44 dB`).

### 3.3 Low-Rank Correlated LatentMoE (`rank=8` + Power-Law Spectrum) & Matched Gaussian Null

| Regime | Bitwidth | Arm A (`y`) | Arm B (`y`) | Arm C (`y`) | **Arm D0 (`y`)** | **Arm D1_no_diag (`y`, Primary)** | Arm D1_diag (`y`, Ablation) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`low_rank_correlated_moe`** | `2-bit (T=4)` | `8.33 dB` | `15.87 dB` | `10.45 dB` | `17.46 dB` (`+1.59` vs B) | **`25.34 dB`** (`+9.47` vs B, `+14.90` vs C) | `24.40 dB` |
| | `3-bit (T=6)` | `14.42 dB` | `18.89 dB` | `18.39 dB` | `22.31 dB` (`+3.42` vs B) | **`30.15 dB`** (`+11.26` vs B, `+11.76` vs C) | `29.86 dB` |
| | `4-bit (T=8)` | `21.25 dB` | `15.51 dB` | `24.58 dB` | `24.07 dB` (`-0.51` vs C) | **`33.06 dB`** (`+17.55` vs B, `+8.48` vs C) | `32.92 dB` |
| **`gaussian_null`** | `2-bit (T=4)` | `8.70 dB` | `11.61 dB` | `8.72 dB` | `11.78 dB` (`w: +0.038 dB` vs B) | `9.00 dB` *(`-2.61 dB` `N=K` overfit!)* | `9.12 dB` *(`-2.49 dB`)* |
| | `3-bit (T=6)` | `14.72 dB` | `16.79 dB` | `14.77 dB` | `16.82 dB` (`w: -0.071 dB` vs B) | `14.13 dB` *(`-2.66 dB` `N=K` overfit!)* | `14.26 dB` *(`-2.53 dB`)* |
| | `4-bit (T=8)` | `20.57 dB` | `21.15 dB` | `20.74 dB` | `20.85 dB` (`w: -0.154 dB` vs B) | `18.80 dB` *(`-2.35 dB` `N=K` overfit!)* | `18.80 dB` *(`-2.35 dB`)* |

---

## 4. Sparsity Destructive-Interference Sweep, Honest Boundaries, & C11 Throughput

### 4.1 Sparsity Destructive-Interference Crossover (Weight SQNR, 3 Seeds)

| Nonzero Frac `p_nnz` (`Zero %`) | `2b` Arm A (RTN) | `2b` Arm B (`MiraiS`) | `2b` Arm C (`Had+RTN`) | `2b` Arm D0 (`BRAID`) | `2b` `D0 - B` | `2b` `D0 - A` | `3b` `D0 - B` | `3b` `D0 - A` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0000` (`0.0%`) | `8.59` | `11.55` | `8.41` | `11.43` | `-0.12` | **`+2.84`** | `-0.10` | **`+1.96`** |
| `0.5000` (`50.0%`) | `8.65` | `10.80` | `8.37` | `11.35` | `+0.55` | **`+2.70`** | `+0.90` | **`+1.93`** |
| `0.2000` (`80.0%`) | `9.96` | `9.80` | `8.91` | `11.10` | `+1.30` | **`+1.14`** | `+2.50` | **`-0.49`** |
| `0.1000` (`90.0%`) | `9.63` | `8.47` | `9.33` | `10.97` | `+2.50` | **`+1.34`** | `+4.52` | **`-1.51`** |
| `0.0625` (`93.75%`) | `11.55` | `7.89` | `9.48` | `10.64` | `+2.75` | **`-0.92`** | `+5.15` | **`-3.17`** |
| `0.03125` (`96.88%`) | `14.53` | `7.11` | `13.68` | `10.14` | `+3.02` | **`-4.39`** | `+4.58` | **`-6.47`** |

- **Two-Part Sparsity Interference Law (Exact Per-Bitwidth Ranges, Non-Monotonic at `3-bit`):** (1) Within `MiraiS` Trellis (`D0 - B`), dense Gaussian (`p_nnz = 1.0`) shows slight negative noise (`-0.12 dB` at `2-bit`, `-0.10 dB` at `3-bit`), while on sparse matrices (`p_nnz <= 0.50`) `Had.16.3` consistently improves `MiraiS`: at `2-bit`, `D0 - B` spans **`+0.55..+3.02 dB`** across `p_nnz = 0.50..0.03125`; at `3-bit`, `D0 - B` rises from **`+0.90 dB`** (`p=0.50`) to a peak of **`+5.15 dB`** (`p=0.0625`) before tapering to **`+4.58 dB`** (`p=0.03125`), explicitly non-monotonic at extreme sparsity; (2) Against unrotated RTN with an exact `0` code (`Arm A`), `Had.16.3` smears exact zeros into dense nonzeros (`Arm C - Arm A = -0.24..-2.52 dB` for `p_nnz <= 0.50`), causing `Arm A` to overtake `Arm D0` below **`p_nnz* in (0.0625, 0.10)` at 2-bit** and **`p_nnz* in (0.20, 0.50)` at 3-bit**. Do **not** apply dense `Had.16.3 + MiraiS` to `>90%`-sparse MoE routers without an explicit zero-mask.

### 4.2 Three Honest Operating Boundaries
1. **4-Bit Unconditioned Ceiling (`T=8`):** `Arm D0` loses `-2.24 dB` weight / `-1.71 dB` output to `Arm C` (`Had.16.3 + INT4 RTN`) because fixed `MiraiS` `biased_weights in [0, 109]` caps dynamic range at `+-2.85 sigma`, whereas adaptive INT4 RTN expands to cover residual block-16 outlier tails. Pairing zero-extra-bit `ActGram-EF` (**`Arm D1_no_diag`**) restores **`+1.76 dB`** output SQNR over `Arm C` at exact matched trellis bpw.
2. **Finite-Sample `ActGram-EF` Overfitting on Flat Spectra (`N_cal = K = 64`):** On isotropic `gaussian_null`, unconstrained Cholesky `ActGram-EF` (`damp = 0.05`) overfits Marchenko-Pastur Wishart noise (`-2.61 dB` for `D1_no_diag`, `-2.49 dB` for `D1_diag` at `2-bit`). Production quantization must gate `ActGram-EF` on `N_cal >= 8K` and Gram spectral anisotropy, falling back to zero-cost `Arm D0` on isotropic layers.
3. **C11 Throughput & Fusion Requirement (`M=1024, K=512`, `T=4`, `-O2 -pedantic-errors` clean median of 5 interleaved trials):**
   - `Arm B` (LUT-free Feistel + `| 0x43004300u` BF16 GEMV): **`1.7415 ns/weight`** (range `[1.4191, 1.8220]`, IQR `0.1034`; max diff vs 64K LUT = `0.000016451`)
   - `Arm D` (`Had.16.3` with pure `+-1` signs for `D0`/`D1_no_diag` + LUT-free Feistel BF16 GEMV): **`1.7244 ns/weight`** (range `[1.5387, 1.7906]`, IQR `0.0787`, ratio **`0.9902x <= 1.15x`**, ASan `0.7786x <= 1.15x`) because `Had.16.3` executes once on the `K=512` activation vector and amortizes over `M=1024` rows (identical FLOPs if `d_inv` is folded in `D1_diag`).
   - Naive per-row weight unrotation (`Had.16.3^T`) costs **`13.9946 ns/weight` (`8.0x` slower)**, proving online activation-side `Had.16.3` fusion is mandatory; on x86 CPUs whose L2/L3 cache accommodates a `512 KiB` `65536x2` FP32 table, LUT gather runs at `1.2401 ns/weight` (whereas GPU SMEM lacks `512 KiB` capacity and suffers 32-way bank conflicts, motivating `uzu`'s LUT-free register Feistel).

---

## 5. Adversarial Negative Controls & Artifacts

- **Fail-Closed Negative Controls (ALL CAUGHT):** (1) Single-sign flip at `Had.16.3(0,0)` -> off-diagonal Gram `-2 != 0` (Lean `perturbed_Had163_not_orthog` + Python + C11); (2) Unaligned lane shift `>> 7` vs `>> 8` -> `253/256` BF16 mismatches (Python + C11); (3) Even Feistel multiplier `0xCFCCB83E` -> `h(0) == h(0x80000000)` collision (Lean `evenMultiplier_collision` + Python + C11); (4) BF16 `| 0x4300` overflow at `129` -> decoded `130 != 129` (Lean `bf16_or_4300_first_break_129` + Python + C11); (5) `--check` negative controls confirm omitted Lean theorems/lemmas, forbidden axioms (`Classical.choice`/`sorryAx`/`Lean.ofReduceBool`/custom), `effective_bpw` parity tampering, and 1-digit report drift all fail closed.
- **Artifacts in `studies/feistel-had163-rho-star/`:**
  - `BF16BitPack.lean` (`sha256:f95f48cd9269ecbb9a40740cc0baa9e8dd1a41c324cf0491aeec05d89f43eb3d`)
  - `VerifyAxiomsBF16.lean` (`sha256:965496872705451f4e20371c80b94c67d76b6f8ef195622713d7bda1efe4f387`)
  - `axioms_bf16.log` (`sha256:7338df76757129ddcdf6f94471fa8c537b03ae03daf415afa6ff67132c1c6e90`)
  - `ChantlessFeistelCert.lean` (`sha256:8dd86735843b943fe33b41d778cf82b26c10a73aac02b12e3ff49e5bba5cd11b`)
  - `VerifyAxiomsChantless.lean` (`sha256:81d60a881cd0922f9bbaab86e9244f103475c8be711cd44f5178b739c6a5389e`)
  - `axioms_chantless.log` (`sha256:a5a211edeeba9bd29fad734d254a429c947c389f234799f4a8c2bf6324c52dcc`)
  - `verify_feistel_had163.py` (`sha256:50e5f2556fde4b7cf268cc6c8055bd4506580db5accac7d5bb6eb2dca1388542`)
  - `feistel_trellis_bench.c` (`sha256:d8aeadf8864ddf37da512d2c23985013bbcea0d96a6ab062887f1360e001a540`)
  - `feistel_had163_results.json` (`sha256:0bc0eecc686374936eb468e34f0c31121ca09b7b6c3f6f7c6321919a7bec4736`)
  - `verify_b1_crossover.py` (`sha256:489a8eb6e3b3b583f1f6f87554f22eb829f75a8e86c564c554d8adc95f00aafc`)
  - `b1_results.json` (`sha256:fb31d07817b8650b6bd5a8521d36057c4352afcfbb958a2fddb167e986031f3a`)
  - `feistel_had163_verdict.json`, `REPORT_D1_NO_DIAG.md`, `REPORT_RHO_STAR.md`
