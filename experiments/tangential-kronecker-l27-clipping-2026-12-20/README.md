# Tangential Fisher × full-Σₐ Kronecker clipping of the last down-projection at 2 bits

## Question

The [published paper](https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25) and the
[circuit-aware SwiGLU record](https://github.com/Moissanite-Labs/quant/pull/205) showed that the
last `W_down` of a 28-layer SwiGLU model collapses at 2 bits (KL 0.6176 base, 0.6362 instruct at
the unclipped RTN point) and that freeing the clip grid below 0.65 rescues most of it. Two questions
remained. Does the final RMSNorm annihilate radial perturbations of its input exactly, so that only
the tangential component of the quantization error can hurt the output? And does coupling the full
per-block input covariance Σₐ with the RMSNorm-tangential Fisher metric of the output rows beat every
simpler clipping objective, including matched nulls that keep the same eigenvalues but destroy the
column alignment?

## Status

`complete`, 2026-12-20. Both models (Qwen2.5-1.5B base `B` and instruct `I`), CPU-only, offline.
Overall verdict `PROMOTED_BOTH`. Not preregistered; the gates below were fixed before the H3
objectives were scored, and the record says so.

## The operators, exactly

Final RMSNorm with ε = 1e-6, hidden width d = 1536: `y = γ ⊙ x / ρ` with `ρ² = ε + ||x||²/d`. Its
Jacobian is the rank-1 Woodbury–Tikhonov resolvent

```
J_x = ρ⁻¹ (I − x xᵀ/(d ρ²)) = ρ⁻¹ (I + x xᵀ/(d ε))⁻¹
```

because `(I + x xᵀ/(dε)) (I − x xᵀ/(dε + ||x||²)) = I` (Sherman–Morrison). Consequently
`J_x x = (ε/ρ²) ρ⁻¹ x`: a perturbation purely along `x` is suppressed by the factor ε/ρ², and in KL
by about (ε/ρ²)². `verify_exact_operators.py` proves this and six further operator identities
(Sherman–Morrison, Fisher form and Hellinger isometry, the 2^-2b bit-allocation convexity barrier
with its 17/8 factor, the Kronecker risk identity `tr(ΔWᵀ G ΔW Σₐ) = vec(ΔW)ᵀ (Σₐ ⊗ G) vec(ΔW)` with
an explicit ranking-reversal counterexample for the diagonal proxy, winner intervals, Schur/Farkas
certificates, and the L27 clipping arithmetic) in 345 exact rational checks with zero floats.

The output-side metric is the Fisher form `G = W_Uᵀ (diag(p) − p pᵀ) W_U` at the lm_head, and the
tangential row weights are `w_r = mean_cal diag(J_xᵀ G J_x)_r` — the diagonal only. For each
128-column block of `W_down` with activation covariance `Σₐ = AᵀA/n` (calibration tokens only) and
quantization error `ΔW(c)` at clip c, the per-block losses are

| objective | loss |
|---|---|
| `RAW` | `‖ΔW‖²_F` |
| `ACT_DIAG` | `Σ_j xrms²_j ‖ΔW_:j‖²` (diagonal proxy) |
| `KRON_SIGMA` | `tr(ΔW Σₐ ΔWᵀ)` — full input covariance |
| `TANG_KRON` | `tr(ΔW Σₐ ΔWᵀ diag(w))` — full Σₐ × tangential Fisher row weights |
| `SHUFFLED_SIGMA_s` | same as `KRON_SIGMA` with a column-permuted Σₐ (same eigenvalues, alignment destroyed) — 3 null seeds |

Calibration uses CAL tokens only; every KL and arithmetic number is held-out TEST. Grid 0.35–1.00
step 0.05, affine 2-bit quantizer, 70 blocks × 128 columns.

## Results in short

**H1 — radial suppression is exact.** Matched-L2 radial vs tangential perturbations of the final
pre-RMSNorm stream: median KL_radial/KL_tangential = **9.22e-15** (`B`) and **−1.85e-14** (`I`) over
864 ratios each — the float64 noise floor, ten orders of magnitude below the 1/10 kill gate, and
tracking the analytical (ε/ρ²)² prediction (~3e-16). Both PASS.

**H2 — the actual 2-bit error is tangential.** The radial energy fraction of the real quantization
error at the RTN point is **0.0025** (`B`) / **0.0022** (`I`), and held-out KL across the clip sweep
tracks the tangential Fisher-RMSNorm risk (Pearson 0.998 on both models) rather than raw weight MSE
or total output L2. KL at c = 1.00 reproduces the prior study's RTN_MAX exactly (relative difference
0), as does RAW against its FROB_MSE condition.

**H3 — TANG_KRON wins, and beats every null.** Held-out prose KL at 2-bit `L27 W_down`:

| objective | B KL | B NLL | B arith/142 | B mean α | I KL | I NLL | I arith/142 | I mean α |
|---|---|---|---|---|---|---|---|---|
| RAW | 0.126903 | 3.460420 | 135 | 0.599 | 0.139366 | 3.511050 | 139 | 0.599 |
| ACT_DIAG | 0.123329 | 3.487056 | 138 | 0.502 | 0.125367 | 3.526257 | 140 | 0.499 |
| KRON_SIGMA | 0.128243 | 3.483779 | 138 | 0.509 | 0.130359 | 3.523023 | 140 | 0.508 |
| **TANG_KRON** | **0.116443** | 3.465124 | **140** | 0.508 | **0.118210** | 3.492763 | **141** | 0.503 |
| SHUFFLED_SIGMA_0 | 0.122603 | 3.458384 | 137 | 0.579 | 0.136302 | 3.509098 | 139 | 0.581 |
| SHUFFLED_SIGMA_1 | 0.148661 | 3.470605 | 138 | 0.574 | 0.148863 | 3.514968 | 139 | 0.576 |
| SHUFFLED_SIGMA_2 | 0.122522 | 3.449779 | 137 | 0.577 | 0.132601 | 3.499103 | 139 | 0.574 |
| FP32 reference | — | 3.399017 | 140 | — | — | 3.443505 | 141 | — |

TANG_KRON cuts held-out KL **5.58%** (`B`) / **5.71%** (`I`) below ACT_DIAG and sits **5.30× / 5.38×**
below RTN_MAX. The promotion gate (best new ≤ 0.97 × best existing, and strictly below all three
shuffled nulls) passes on both models: 0.116443 vs threshold 0.119630 with nulls 0.122603 / 0.148661
/ 0.122522 (`B`); 0.118210 vs 0.121596 with nulls 0.136302 / 0.148863 / 0.132601 (`I`). KRON_SIGMA
alone is *worse* than ACT_DIAG on both models — the full input covariance by itself does not help;
it is the coupling with the tangential output metric that does. And TANG_KRON recovers **exact FP32
arithmetic** (140/142 `B`, 141/142 `I`) at 2 bits, with no custom loader.

## Scope and limitations

- TANG_KRON uses only the *diagonal* of the output Fisher-RMSNorm metric as row weights. The full
  1536×1536 output-metric coupling `tr(ΔW Σₐ ΔWᵀ M)` is CPU-infeasible in this budget — obstructed,
  not falsified.
- The H1/H2 linearized risks are float64 exact-operator quantities. The shipped module upcasts
  RMSNorm to fp32, so sub-1e-12 KL ratios sit near the fp32 noise floor of the real model; the
  float64 path measures the mathematical operator.
- CAL has 173 valid tokens, so full 128×128 block covariances are noisy. The shuffled nulls — same
  noise, destroyed alignment — are the control for that, and TANG_KRON beats all three.
- 2-bit `L27 W_down` only; other layers and bit widths are untouched.
- One model family, two checkpoints, one prose split and one arithmetic panel. The record is
  evidence for what it measured and nothing more.

## Files and reproduction

- `verify_exact_operators.py` — 345 exact rational checks of the operator identities above
  (stdlib only, zero floats, explicit failures).
- `verify_results.py` — stdlib verifier: re-derives every gate, verdict, mean clip, null separation
  and the arithmetic-preservation chain from `results_summary.json`, and runs the hygiene scans.
- `results_summary.json` — the compact verified metrics (both models).
- `probe_radial_kronecker.py` — the live probe that produced the numbers. Needs torch, transformers,
  both models in the local Hugging Face cache, and its sibling harness modules; about hours of CPU.

```bash
python3 -I -B verify_exact_operators.py   # TOTAL_CHECKS 345, VERDICT PASS
python3 -I -B verify_results.py           # ALL CHECKS PASSED
```

Both verifiers pass byte-identically under `-I -B`, `-I -O -B` and `-I -B -W error`.

## Provenance

The data was produced in an external offline CPU campaign with three byte-identical runs per
isolation mode. The committed files relabel internal campaign names for public hygiene; every
measurement, gate and SHA-256 receipt is unchanged. Companion records:
[circuit-aware SwiGLU L27 clipping](https://github.com/Moissanite-Labs/quant/pull/205) and the
[published paper](https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25).
