# Equal-Byte Gosset $E_8$ Runtime Specification & Bit-Exact C11 Oracle (`144 B` & `84 B` Super-Blocks)

High-dimensional ball-ranked lattice quantisers such as `hA16BG128:b560s16` (`4.5018` modelled bits per weight) substantially cut Kullback-Leibler divergence against standard scalar formats (`0.017873` vs `0.031031` WikiText KL for `Q4_K_M-imat`), yet cannot execute natively inside `ggml` / `llama.cpp` decode loops unless their wire layout matches established super-block byte budgets and avoids multiprecision combinatorial unranking on the critical path. When `128`-dimensional ball codewords are materialised back to `16`-bit floating-point tensors for runtime compatibility, a `27B` checkpoint expands to `49.09 GiB` (`3.31x` larger than a packed `4.50 bpw` payload), forfeiting the memory-bandwidth advantage that motivates low-bit quantisation during single-token autoregressive decode.

Even when dimension is lowered from `128` to `8` so that the Gosset lattice $E_8 = D_8 \cup (D_8 + \frac{1}{2}\mathbf{1}_8)$ admits direct table indexing, a second hardware wall appears. Indexing a `65,536`-point spherical $E_8$ ball alongside a `65,536`-point $E_8 / 4 E_8$ Voronoi coset leader table (`SQ4_E8K`, `144 B / 256` weights) requires `512 KiB + 512 KiB = 1.0 MiB` of random-access lookup tables. Because `1.0 MiB` exceeds a `32-48 KiB` L1D cache by more than twentyfold, random 16-bit codeword gathers thrash L1D and contend with streaming weight tiles in L2/L3 during batch-1 GEMV (`3,296.24 us` vs `1,048.10 us` for stock `Q4_K` on `4096 x 4096`).

This directory provides a self-contained, zero-dependency C11 + Python reference implementation (`sq_e8k_c11.h`, `sq_e8k_c11.c`, `verify_and_bench_sq_e8k.py`) that resolves both the preconditioning algebra and the L1D cache bottleneck at **exact byte parity** with `block_q4_K` (`144 B / 256` weights = `4.5000 bpw`) and `block_q2_K` (`84 B / 256` weights = `2.6250 bpw`), using unmodified `292 B` `block_q8_K` activations.

---

## 1. Unified Preconditioning Algebra & Linear-RoPE Key-Bias Separation

Three algebraic invariants govern equal-byte quality under outlier-heavy and domain-shifted activations:

1. **Wishart Micro-Ridge Regularisation ($H_a$) and Out-of-Distribution Crossover:**
   Given calibration second-moment diagonal $h_j = \mathbb{E}[x_j^2]$ with mean $\bar{h} = \frac{1}{C}\sum_{j=1}^C h_j$, the damped importance vector and fourth-root column preconditioner are
   $$h_{a,j} = \frac{h_j + a\,\bar{h}}{1 + a}, \qquad D_{a,jj} = h_{a,j}^{1/4}.$$
   Undamped scaling ($a = 0$) collapses dormant calibration channels ($h_j \approx 0$) to zero scale so they explode when activated out of distribution (`0.004274` relative OOD error), whereas heavy ridge damping ($a \ge 0.50$) flattens persistent super-weight outliers back toward unweighted Frobenius MSE (`0.005669` F-MSE vs `0.008703` at $a^* = 0.015$, yet worse OOD error `0.003718` vs `0.003552`). A light micro-ridge $a^* \in [0.01, 0.02]$ (`0.015` default) guards dormant MoE and domain channels without forfeiting outlier protection.

2. **Non-Commuting Preconditioning Order ($[H_8, D_a] \neq 0$):**
   Because block-diagonal Walsh-Hadamard rotation $H_8$ mixes eight adjacent columns, $H_8$ and diagonal scaling $D_a$ do not commute whenever $D_a$ varies within an 8-channel block. Quantising $W_{\mathrm{rot}} = (W D_a) H_8$ and applying the dual activation turn $\tilde{x} = H_8 (D_a^{-1} x)$ **once per token** ($O(C)$ cost outside the $R$-row matrix loop) preserves exact bilinear identity:
   $$(W D_a H_8)\,(H_8 D_a^{-1} x) = W D_a H_8^2 D_a^{-1} x = W x.$$
   Reversing the encoding order to $(W H_8) D_a$ while decoding as $(W_{\mathrm{q}} H_8) D_a^{-1}$ fails to invert the inner transform ($H_8 D_a H_8 \neq D_a$), inflating `144 B` OOD relative error by `7.11x` (`0.025255` vs `0.003552`).

3. **Zero-Bit (`0.0000 bpw`) Linear-RoPE Key-Bias Separation:**
   Because rotary position embedding $R_{\Theta,t}$ is a real linear operator on $\mathbb{R}^{d_h}$,
   $$R_{\Theta,t}(W_k h_t + b_k) = R_{\Theta,t}(W_k h_t) + R_{\Theta,t}(b_k).$$
   Keeping each layer's static pre-RoPE key bias $b_k \in \mathbb{R}^{n_{kv} \times d_h}$ in FP16/FP32 (`0.0000 bpw` amortised across weight matrices, `< 2 KiB` per layer) removes high-amplitude attention-beacon offsets before quantising $W_k h_t$ or the key cache, yielding a `+34.65 dB` KV signal-to-quantisation-noise gain (`MSE` `3243.19 -> 1.1107`) with `0` ULP discrepancy between C11 and Python binary32 execution.

---

## 2. Two Equal-Byte Super-Block Regimes: Ball-Voronoi LUT (`SQ*_E8K`) vs Zero-LUT Register-Direct (`SQ*_E8Y`)

### A. `SQ4_E8Y` (`144 B == sizeof(block_q4_K)`) and `SQ2_E8Y` (`84 B == sizeof(block_q2_K)`) — Zero-LUT AVX2 Register-Direct $E_8$

Every vector in $2 E_8$ satisfies $z_0 \equiv \dots \equiv z_7 \pmod 2$ and $\sum_{k=0}^7 z_k \equiv 0 \pmod 4$. Writing $z_k = 2 n_k + c - N$ with $n_k \in \{0, \dots, N-1\}$ and coset flag $c \in \{0, 1\}$ yields $\sum_{k=0}^7 (2 n_k + c - N) = 2 \sum_{k=0}^7 n_k + 8c - 8N \equiv 2 \sum_{k=0}^7 n_k \pmod 4$ for even $N \in \{4, 16\}$. Thus
$$\frac{1}{2}(2 n + c \mathbf{1}_8 - N \mathbf{1}_8) \in E_8 \iff \sum_{k=0}^7 n_k \equiv 0 \pmod 2 \quad \text{for both } c = 0 \text{ and } c = 1.$$

This identity splits any $2 E_8$ inner product with `int8` activations $x_q$ into a standard unsigned nibble/crumb dot product plus a low-dimensional 8-element activation-sum correction $S_{8,e} = \sum_{k=0}^7 x_{q,8e+k}$:
$$\sum_{k=0}^7 (2 n_k + c_e - N)\, x_{q,k} = 2 \sum_{k=0}^7 n_k x_{q,k} + (c_e - N)\, S_{8,e}.$$
The vector inner loop executes the exact same `_mm256_maddubs_epi16` nibble/crumb instructions as `Q4_K` and `Q2_K` with **zero lookup-table memory traffic**, while removing `fp16_to_fp32` header conversions and asymmetric `dmin` unpacking:

| Format | Bytes / `256w` (`bpw`) | Wire Layout | LUT Working Set | Held-Out OOD Rel. Error (`vs Stock`) | `4096x4096` CPU Decode (`vs Stock`) | `Qwen4-35B-A3B` MoE `24x(2048x768)` (`vs Stock`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Stock `Q4_K` | `144 B` (`4.5000`) | `2xFP16` + `12B` sc/min + `128B` `qs` | `0 B` | `0.005980` (baseline) | `1,048.10 us` (baseline) | `2,324.83 us` (baseline) |
| **`SQ4_E8Y`** | **`144 B` (`4.5000`)** | `FP32 d` (`4B`) + `8x u8` sc (`8B`) + `u32` cosets (`4B`) + `128B` `qs` | **`128 B` (2 L1 lines)** | **`0.003887` (`-35.01%`)** | **`655.45 us` (`-37.46%`)** | **`1,359.67 us` (`-41.52%`)** |
| `SQ4_E8K` | `144 B` (`4.5000`) | `2xFP16` (`4B`) + `16x 6b` sc (`12B`) + `32x u32` Ball$\times$Vor (`128B`) | `1,024 KiB` (L2/L3) | `0.003552` (`-40.61%`) | `3,296.24 us` (`+214.50%`) | `6,656.83 us` (`+186.34%`) |
| Stock `Q2_K` | `84 B` (`2.6250`) | `16B` sc/min + `64B` `qs` + `2xFP16` | `0 B` | `0.106183` (baseline) | `846.99 us` (baseline) | `1,910.38 us` (baseline) |
| **`SQ2_E8Y`** | **`84 B` (`2.6250`)** | `FP32 d` (`4B`) + `16x (6b sc \| 2b cos)` (`16B`) + `64B` `qs` | **`0 B` (pure YMM)** | **`0.060474` (`-43.05%`)** | **`568.82 us` (`-32.84%`)** | **`1,278.89 us` (`-33.06%`)** |
| `SQ2_E8K` | `84 B` (`2.6250`) | `2xFP16` (`4B`) + `32x 4b` sc (`16B`) + `32x u16` Ball (`64B`) | `512 KiB` (L2) | `0.053749` (`-49.38%`) | `2,045.56 us` (`+141.51%`) | `4,200.05 us` (`+119.85%`) |

### B. `SQ4_E8K` and `SQ2_E8K` — Bijective Spherical-Ball $\times$ Gosset-Voronoi LUT Regime

Where larger batch sizes (`batch >= 16` GEMM) or GPU warp-resident shared/L2 tables amortise table fetches, `SQ4_E8K` pairs each `65,536`-point spherical $E_8$ shell vector (`u_hi`) bijectively with an exact zero-float integer Voronoi coset leader of $E_8 / 4 E_8$ (`u_lo`, `q_i8 = 4 * LUT_BALL[u_hi] + LUT_VOR[u_lo]`), delivering an additional `5.6` to `6.3` percentage points of OOD error reduction (`-40.61%` vs `Q4_K`; `-49.38%` vs `Q2_K`).

---

## 3. Hardening Recommendations for Open Gemma-Ball Branches

1. **Unify Wishart Micro-Ridge Regularisation with Non-Commuting `(W D_a) H_8` Preconditioning:**
   Adding `column_scales_from_imp` with a default `imatrix_ridge = 0.0` leaves dormant calibration channels unguarded on domain shift, while fixing `(W D) H_8` ordering without Wishart damping remains vulnerable to near-zero importance spikes. Both changes should land together on `experiments/model-output-gemma-ball-2026-11-23/run.py` with default `imatrix_ridge = 0.015`.
2. **Distinguish Modelled Codebook Entropy from Dequantised `F16` GGUF Container Size:**
   Materialising `128`-D `560`-bit ball vectors into `16`-bit floating-point GGUF tensors (`49.09 GiB`) validates codebook quality offline, whereas end-to-end runtime deployment should pack directly into `144 B` `block_sq4_e8y` (CPU/hybrid decode) or `block_sq4_e8k` (batched GPU decode) super-blocks (`~14.8 GiB` at `4.50 bpw`) and strip workstation-local filesystem paths from experiment metadata.

---

## 4. Reproducing Bit-Exact Verification & Benchmarks

```bash
# 3x deterministic certificate check (compiles C11 under -O3 -Wall -Wextra -Werror and -fsanitize=address,undefined)
python3 -I -B studies/equal-byte-sq-e8k-runtime/verify_and_bench_sq_e8k.py --deterministic-cert
python3 -I -O -B studies/equal-byte-sq-e8k-runtime/verify_and_bench_sq_e8k.py --deterministic-cert
python3 -I -B -W error studies/equal-byte-sq-e8k-runtime/verify_and_bench_sq_e8k.py --deterministic-cert

# Full verification + end-to-end AVX2 single-token decode benchmark receipt
python3 -I -B studies/equal-byte-sq-e8k-runtime/verify_and_bench_sq_e8k.py \
  --write-json studies/equal-byte-sq-e8k-runtime/results_sq_e8k_c11.json
```
