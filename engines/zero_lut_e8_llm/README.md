# End-to-End `SmolLM2-135M` Validation and C11 AVX-512 Runtime for Zero-LUT `SQ2_E8Y` (`84 B`) and `SQ4_E8Y` (`144 B`)

Quantising neural weights onto the Gosset lattice $E_8$ usually trades memory accuracy against decode latency, because a `65,536`-entry `8D` codebook (`512 KiB–1 MiB`) exceeds `32–48 KiB` L1D SRAM and forces scalar index gathers across every inner loop. Factoring the scaled lattice through its `[8,7,2] + [8,1,8]` glue code, $2E_8 = 2\mathbb{Z}_{\mathrm{even}}^8 + \{0, \mathbf{1}_8\}$, removes the table lookup altogether: each coordinate $z_k = 2n_k + c_e - N \in 2E_8$ ($\sum_{k=0}^7 n_k \equiv 0 \pmod 2$, $c_e \in \{0, 1\}$, $N \in \{4, 16\}$) splits the `8`-element dot product

$$\sum_{k=0}^7 z_k x_{q,k} \;=\; 2 \sum_{k=0}^7 n_k x_{q,k} \;+\; (c_e - N) \sum_{k=0}^7 x_{q,k}$$

into an unsigned crumb/nibble AVX-512 VNNI pass (`vpdpbusd` + `vpdpwssd`) plus a rank-1 `8`-weight activation block-sum selected in one cycle via `_mm512_mask_mov_epi16`. Repurposing the `dmin` and `min` fields of `Q2_K` (`84 B / 256w`) and `Q4_K` (`144 B / 256w`) for `32` `1`-bit $E_8$ coset flags and symmetric sub-block scales yields two equal-byte super-block formats — `SQ2_E8Y` (`84 B`) and `SQ4_E8Y` (`144 B`) — that match stock GGML byte counts across all `210` linear projections of `SmolLM2-135M` (`43,545,600 B` and `74,649,600 B`) while eliminating `Q2_K`/`Q4_K`'s second `min * bsum` accumulation pass.

## Experimental Protocol (`HuggingFaceTB/SmolLM2-135M`, `210` Projections)

- **Checkpoint and pinned token windows:** `SmolLM2-135M` (`30` layers, `d_model = 576`, `d_kv = 192` GQA `3:1`, `d_ff = 1536`, `vocab = 49,152`; safetensors SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`).
- **Strictly disjoint calibration / validation / test split:** Calibration `cal.npy` (`32 × 128`, token SHA-256 `3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac`) is split into `cal[0:24]` (`3,072` tokens) to capture the `120` layer-input activation Gram matrices and `cal[24:32]` (`1,024` tokens, FP32 PPL `41.00476`) to select `8`-column block-Cholesky `LDLQ` relative ridge (`locked_ldlq_rel_ridge_sq2 = 0.015`, `locked_ldlq_rel_ridge_sq4 = 0.0001`). All nine pre-registered arms are evaluated once on held-out `eval.npy` (`32 × 128`, token SHA-256 `1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97`, FP32 PPL `37.89682`).
- **Exact sub-scale commitment inside `8`-column block-Cholesky `LDLQ`:** Post-hoc Frobenius rescaling breaks `LDLQ` feedback cancellation; `encode_row_sq2_ldlq` and `encode_row_sq4_ldlq` (`zero_lut_e8_engine.c`) search quantised integer sub-scales `sc_g` inside the right-to-left block-Cholesky sweep so committed residuals $e_i = w_i - (d_{\mathrm{sup}} \cdot \mathrm{sc}_g) z_i$ match hardware dequantisation identically.

## Held-Out `SmolLM2-135M` Perplexity and OOD Distortion (`32 × 128` Windows)

All `16,588,800` quantised `8D` blocks per $E_8$ arm pass `zl_verify_e8_parity` ($\sum_{k=0}^7 n_k \equiv 0 \pmod 2$). Both `FP32`-activation and native `256`-wide `Q8_K`-activation perplexities are reported below:

| Arm | Linear Payload (`B`) | Aux Turn (`B`) | `FP32`-Act PPL | `Q8_K`-Act PPL | Unweighted `F-MSE` | Held-Out OOD Rel Err | Paired Wins vs `Q_K` (`32` win.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `FP32` reference | `424,673,280` | `0` | `37.89682` | — | `0.0` | `0.0` | — |
| `INT2_WS` (`2.05` linear bpw) | `27,164,160` | `0` | `3.285e8` | `3.719e8` | `0.004895019` | `0.76529814` | — |
| `Q2_K` (`84 B / 256w`) | `43,545,600` | `0` | `9050.77761` | `9558.81173` | `0.002897264` | `0.04734141` | baseline |
| `SQ2_E8Y` + `Right H128` nearest | `43,545,600` | `0` | `86126.88980` | `87261.47550` | `0.003235576` | `0.04718134` | — |
| **(a)** `SQ2_E8Y` + `(W D_a) H_8` (`a* = 0.015`) | `43,545,600` | `253,440` (`391,680` unf.) | **`182.94728`** | **`183.60625`** | `0.003474771` | `0.00440405` (`-90.70%`) | **`32 / 32`** |
| **(b)** `SQ2_E8Y` + `Right H128` + `LDLQ` (`0.015`) | `43,545,600` | **`0`** | **`132.50463`** | **`132.67530`** | `0.006003851` | `0.00377687` (`-92.02%`) | **`32 / 32`** |
| `Q4_K` (`144 B / 256w`) | `74,649,600` | `0` | `55.85737` | `55.29721` | `0.000213415` | `0.00334072` | baseline |
| `SQ4_E8Y` + `Right H128` nearest | `74,649,600` | `0` | `50.91721` | `50.94195` | `0.000232145` | `0.00340726` | — |
| **(a)** `SQ4_E8Y` + `(W D_a) H_8` (`a* = 0.015`) | `74,649,600` | `253,440` (`391,680` unf.) | **`41.51612`** | **`41.57329`** | `0.000257339` | `0.00030314` (`-90.93%`) | **`32 / 32`** |
| **(b)** `SQ4_E8Y` + `Right H128` + `LDLQ` (`1e-4`) | `74,649,600` | **`0`** | **`40.40603`** | **`40.38288`** | `0.000629698` | `0.00026143` (`-92.17%`) | **`32 / 32`** |

### Why Nearest `SQ2_E8Y` Collapses While `LDLQ` and `(W D_a) H_8` Recover Coherent Language Modelling

Two observations stand out in the table above:

1. **Symmetric `84 B` nearest rounding without Gram preconditioning fails at `2 bpw`:** Unconditioned `SQ2_E8Y + Right H128` nearest (`86,126.89` PPL) performs worse than `Q2_K` (`9,050.78` PPL) because `RHT-128` equalises coordinate variance across `128` columns without informing the `2`-bit $2E_8$ rounder which rotated directions lie along steep activation eigenvectors. Introducing either isometric Wishart column scaling `(W D_a) H_8` (`182.95` PPL) or `8`-column block-Cholesky `LDLQ` (`132.50` PPL, `0` extra bytes because deterministic PRNG signs reconstruct `RHT-128` on the fly) cuts held-out OOD projection error by `10.7x–12.5x` (`0.04734 -> 0.00378`), intentionally raising unweighted Frobenius MSE (`0.00290 -> 0.00600`) so quantization error is steered into the activation Gram nullspace.
2. **Disjoint validation behaviour of `a*` vs `LDLQ` ridge across `30` cascaded layers:** On `cal[24:32]` (`FP32` `41.00476` PPL), `8`-column `LDLQ` requires stronger ridge regularisation at `2 bpw` (`173.77` at `1e-4` $\to$ `153.24` at `1e-3` $\to$ `140.33` at `0.015`) than at `4 bpw` (`42.57` at `1e-4` vs `43.00` at `0.015`), whereas on `(W D_a) H_8` with `floor = 0.01` active, `a = 0.0` slightly edged `a = 0.015` on `cal_val` (`175.96` vs `184.30` on `SQ2_E8Y`; `43.22` vs `43.30` on `SQ4_E8Y`). Pre-registered `a* = 0.015` was kept locked for the held-out evaluation without post-hoc retuning.

## End-to-End `30`-Layer C11 AVX-512 VNNI Decode Throughput (`1T / 4T / 8T`)

All seven decode arms achieve **`0`-ULP bit-exact parity** (`max_ulp = 0` across `196,608` logits per thread mode at `1T`, `4T`, and `8T`) between the multi-threaded C11 AVX-512 VNNI runtime (`zero_lut_e8_engine.c`) and the independent pure-Python reference transformer (`zero_lut_e8_oracle.py`). Throughput below is the median across `7` randomised interleaved rounds (`16` generated tokens after a `2`-token prompt, `1` full warmup round, peak process `VmHWM = 865,020 KiB = 844.7 MiB`):

| Arm (`Payload B`) | Full `1T` (`tok/s`) | Full `4T` (`tok/s`) | Full `8T` (`tok/s`) | Linear `1T` (`tok/s`) | Linear `4T` (`tok/s`) | Linear `8T` (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `INT2_WS` (`27.16 MB`) | `76.81` | `129.72` | `131.34` | `244.92` | `530.35` | `599.08` |
| `Q2_K` (`43.55 MB`) | `60.07` | `116.55` | `107.52` | `129.54` | `334.18` | `352.33` |
| **(a)** `SQ2_E8Y + (W D_a) H_8` (`43.55 MB`) | **`60.52`** (`+0.7%`) | `115.96` (`-0.5%`) | **`115.80`** (`+7.7%`) | **`131.75`** (`+1.7%`) | **`338.66`** (`+1.3%`) | **`364.73`** (`+3.5%`) |
| **(b)** `SQ2_E8Y + R128 + LDLQ` (`43.55 MB`) | `59.75` (`-0.5%`) | `103.13` (`-11.5%`) | **`108.16`** (`+0.6%`) | `129.47` (`-0.1%`) | `285.21` (`-14.7%`) | `326.82` (`-7.2%`) |
| `Q4_K` (`74.65 MB`) | `46.98` | `87.74` | `93.24` | `83.09` | `197.71` | `221.02` |
| **(a)** `SQ4_E8Y + (W D_a) H_8` (`74.65 MB`) | **`56.11`** (`+19.4%`) | **`99.97`** (`+13.9%`) | **`94.65`** (`+1.5%`) | **`116.48`** (`+40.2%`) | **`233.49`** (`+18.1%`) | **`226.33`** (`+2.4%`) |
| **(b)** `SQ4_E8Y + R128 + LDLQ` (`74.65 MB`) | **`57.19`** (`+21.7%`) | **`98.79`** (`+12.6%`) | **`97.29`** (`+4.3%`) | **`119.12`** (`+43.4%`) | **`233.70`** (`+18.2%`) | **`239.55`** (`+8.4%`) |

- **Simultaneous quality + throughput dominance at `144 B` (`SQ4_E8Y` vs `Q4_K`):** `SQ4_E8Y + R128 + LDLQ` (`74,649,600 B`, `0 B` auxiliary overhead) simultaneously cuts held-out `Q8_K`-activation perplexity from `55.30` to **`40.38`** (`32/32` windows) and accelerates full-transformer decode across **`1T` (`+21.7%`), `4T` (`+12.6%`), and `8T` (`+4.3%`)** (`+43.4% / +18.2% / +8.4%` on linear GEMV), because replacing `Q4_K`'s `12`-byte `6`-bit packed scale/min unpacking and second `min * bsum` loop with `SQ4_E8Y`'s `1`-cycle masked coset move saves `0.8–3.6 ms/tok` — far more than the `~0.55 ms/tok` cost of `120` activation `RHT-128` turns.
- **Activation-turn Amdahl trade-off at `84 B` (`SQ2_E8Y` vs `Q2_K`):** Because `43.55 MB` `SQ2_E8Y` completes all `210` linear projections in `2.95 ms/tok` at `4T`, executing `120` `128`-wide `RHT-128` activation butterflies on the leader thread adds `~0.55 ms/tok` (`103.13` vs `116.55 tok/s` at `4T`, edging back ahead at `8T`: `108.16` vs `107.52 tok/s`), whereas `8`-wide `H_8` in `SQ2_E8Y + (W D_a) H_8` adds `<0.04 ms/tok`, beating `Q2_K` on linear GEMV at all of `1T/4T/8T` (`131.75 / 338.66 / 364.73 tok/s`) and by `+7.7%` on full decode at `8T` (`115.80` vs `107.52 tok/s`). Parallelising or SIMD-vectorising `apply_rht128_tail64` across the worker pool would recover that `0.55 ms/tok` on `SQ2_E8Y + R128 + LDLQ` as well.

## Verification and Reproduction

`verify_smollm2_zero_lut_e8.py` runs completely offline (without requiring model weights), compiles `zero_lut_e8_engine.c` under `-fsanitize=address,undefined -fno-sanitize-recover=all` and `-O3 -march=native -Wall -Wextra -Werror`, checks `0`-ULP multi-token decode parity across `7` arms × `{Scalar, AVX-512}` × `{1T, 4T, 8T}`, audits `results_smollm2_135m_zero_lut_e8.json`, and kills `22/22` mutation probes (`20` C11 kernel/turn/transformer source mutations + `2` $2E_8$ lattice parity bitstream corruptions).

```bash
# Offline 3-mode deterministic verification (byte-identical JSON across -I -B, -I -O -B, and -I -B -W error)
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -I -B engines/zero_lut_e8_llm/verify_smollm2_zero_lut_e8.py

# Full 210-projection SmolLM2-135M evaluation and 1T/4T/8T C11 AVX-512 benchmark (using local safetensors + cal/eval.npy)
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -I -B engines/zero_lut_e8_llm/run_smollm2_zero_lut_e8_eval.py \
  --cache-dir /path/to/smollm2_135m_cache \
  --work-dir /tmp/smollm2_zero_lut_work \
  --out-json engines/zero_lut_e8_llm/results_smollm2_135m_zero_lut_e8.json
```
