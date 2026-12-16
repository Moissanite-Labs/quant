# Joint1b × 4/6 NVFP4, Live Top-2 Margin Escalation, and Zero-Training Sleep Consolidation on Qwen4-35B-A3B

## Why stack these mechanisms on a 35B hybrid MoE

Quantising a sparse Mixture-of-Experts backbone at 4-bit precision runs into two coupled failure modes that single-layer weight metrics miss. First, micro-block NVFP4 (`b = 16`, `E2M1` + `UE4M3`) faces a genuine geometric trade-off across blocks: DC-shifted or smooth blocks lose dynamic range unless the block mean is removed and energy is spread by an orthonormal 16-point Walsh–Hadamard transform (`MC-FWHT-16`), whereas sparse-outlier blocks get smeared by a global Hadamard pass and instead favour adaptive `4/6` block scaling in raw coordinates. Second, even when all 40 MoE router gates stay untouched in `BF16` (`41.94 MB`), small weight perturbations in early expert layers accumulate in the residual stream (`delta h`) and flip downstream top-8 expert assignments across depth. Once a single greedy decode step flips onto a different token, autoregressive trajectories diverge permanently.

This study builds directly on our prior `Qwen/Qwen4-35B-A3B` quantisation lineage and companion studies:

- **Published `ahrazzle` Qwen4 checkpoints:** `ahrazzle/SiliQwen-4-35B-A3B-8GB-B2-Pro` (v1, `.slqw v4`), `ahrazzle/siliqwen4-v2-b2pro` (v2, `.slqw v5`), and `ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit` (v3, `23.532 GiB` GPU VRAM vs `66.095 GiB` BF16).
- **Component studies in `Moissanite-Labs/siliquant` and `Moissanite-Labs/silikernels`:** zero-training spectral sleep consolidation (`USWS-MLP`, `siliquant#181`), `Qwen4-35B-A3B` `MC-FWHT-16` NVFP4 and `TubeGuard` trajectory unification (`siliquant#182`), the `Joint1b × 4/6` 5.5625 bpw bit-exact selector (`siliquant#183`), and the live Blackwell `sm_120a` fused kernel `k_joint1b_mcfwht_46` (`silikernels#34`).

Here we run a single controlled, six-arm experiment on the full `Qwen/Qwen4-35B-A3B` model (`40` layers: `30` Gated DeltaNet `linear_attention` + `10` `indexed_attention`, `256` routed experts per layer, `top_k = 8`, `32,212,254,720` expert weights = `2,013,265,920` blocks of `16`, all `40` routers kept bit-identical in `BF16`) on one NVIDIA H200 (`140.401 GiB` VRAM). Every arm sees the exact same held-out evaluation sets:

- `32,768` WikiText-2 `test` tokens (`64 × 512`, SHA-256 `9367ab05...1eaf`), strictly disjoint from `16,384` WikiText-2 `validation` calibration tokens (`a6bb5651...89b`) and `8,192` WikiText-2 `validation` tuning tokens (`1e4b7e68...911`).
- `128` held-out prompts (`48` GSM8K, `40` ARC-Challenge, `40` MBPP; SHA-256 `11f0aad6...80e`) evaluated over a `64`-token exact greedy horizon (`8,192` decision steps per arm), paired with `32` strictly disjoint calibration prompts (`12` GSM8K, `10` ARC-Challenge, `10` MBPP; SHA-256 `c18c630a...8a0`) used solely to fit out-of-sample escalation thresholds.

The bit-exact quantiser (`quant_joint1b46_core.py`) uses exact domain-matched global scales (`gs_raw_46 = amax_raw / (6 × 256)`, `gs_mc_46 = amax_mc / (6 × 256)`), pairwise IEEE-754 `tree_sum16`, 4-stage orthonormal `FWHT_16`, `FP16` block mean `mu`, and the exact per-block MSE gate `bypass = (L0 <= L1)` matching `k_joint1b_mcfwht_46` with zero bit mismatches between the pure-stdlib reference and the vectorised GPU path.

---

## Core Results Across All Six Arms

| Arm | Scheme | bpw | Weight SQNR (dB) | WT2 NLL | WT2 PPL | ΔPPL vs BF16 | % Deg. Recov. | WT2 Top-1 Match | 40-Layer Router Any-Flip | GDN / QSA Flip | 64-Tok Unguarded | TubeGuard 10% (Matched) | Rand-10% (5-Seed) | Δ TG−Rand (pp) | Margin AUROC [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 0 | BF16 Reference | 16.0000 | ∞ | 2.221939 | 9.2252 | 0.0000 | 100.00% | 100.00% | 0.00% | 0.00% / 0.00% | 100.00% | — | — | — | — |
| Arm 1 | Plain NVFP4 | 4.5000 | 20.4799 | 2.235159 | 9.3480 | +0.1228 | 0.00% | 87.90% | 51.05% | 49.95% / 54.36% | 3.91% (5/128) | 37.50% | 5.47% | +32.03 | 0.9280 [0.9188, 0.9372] |
| Arm 2 | Adaptive 4/6 NVFP4 | 4.5000 | 21.2241 | 2.234817 | 9.3448 | +0.1196 | 2.61% | 88.25% | 49.55% | 48.51% / 52.67% | 6.25% (8/128) | 41.41% | 8.44% | +32.97 | 0.9323 [0.9238, 0.9407] |
| Arm 3 | MC-FWHT-16 NVFP4 | 5.5000 | 20.7719 | 2.231606 | 9.3148 | +0.0896 | 27.01% | 87.80% | 50.40% | 49.33% / 53.62% | 3.91% (5/128) | 33.59% | 5.78% | +27.81 | 0.9304 [0.9220, 0.9387] |
| **Arm 4** | **Joint1b × 4/6** | **5.5625** | **22.2630** | **2.231428** | **9.3132** | **+0.0880** | **28.36%** | **88.75%** | **47.50%** | **46.49% / 50.53%** | **4.69% (6/128)** | **40.62%** | **6.41%** | **+34.22** | **0.9423 [0.9349, 0.9497]** |
| Arm 5a | Joint1b×4/6 + Full-MoE USWS-MLP | 5.5625 | — | 2.209589 | 9.1120* | −0.1132* | 192.23%* | **87.26%** | **52.46%** | 51.43% / 55.53% | **1.56% (2/128)** | **18.75%** | 2.81% | +15.94 | 0.9264 [0.9182, 0.9346] |
| Arm 5b | Joint1b×4/6 + Shared USWS-MLP | 5.5625 | — | 2.229920 | 9.2991 | +0.0739 | 39.79% | 88.84% | 47.53% | 46.53% / 50.53% | 4.69% (6/128) | 40.62% | 6.56% | +34.06 | 0.9393 [0.9316, 0.9470] |
| Arm 5\_null | Joint1b×4/6 + Haar RandSpecNull | 5.5625 | — | 2.229775 | 9.2978 | +0.0726 | — | — | — | — | — | — | — | — | — |

*\*Arm 5a's apparent WikiText-2 PPL drop below BF16 is a weight-shrinkage logit-softening mirage that simultaneously degrades WT2 top-1 token match (`88.75% → 87.26%`), worsens MoE router flips (`47.50% → 52.46%`), and halves out-of-domain 64-token survival (`40.62% → 18.75%`); see the dedicated destructive-interference analysis below.*

### Preregistered Decision Verdicts

1. **Quantiser Dominance (`gate_quant_dominance = PASS`):** `Joint1b × 4/6` (Arm 4) strictly beats both `Adaptive 4/6` (Arm 2) and `MC-FWHT-16` (Arm 3) on WikiText-2 PPL (`9.3132 < 9.3148 < 9.3448`, `28.36%` of BF16→Plain degradation recovered), WT2 top-1 agreement (`88.75%` vs `88.25%` / `87.80%`), weight SQNR (`22.263 dB`, `+1.04 dB` above 4/6 and `+1.49 dB` above MC-FWHT-16), and 40-layer MoE router stability (`47.50%` vs `49.55%` / `50.40%`). Both branches of the joint selector are heavily active across the 2.01 billion expert blocks: `42.09%` take the raw `4/6` bypass path and `57.91%` take the `MC-FWHT-16` path, with `39.42%` of blocks selecting the tighter `4`-scale grid.
2. **TubeGuard 64-Token Survival (`gate_tubeguard_survival = PASS`):** On Arm 4, the strictly inference-observable top-2 logit margin achieves step-level DeLong `AUROC = 0.9423` (`95% CI [0.9349, 0.9497]`, beating Shannon entropy `0.9051` and holding false-safe flips above median margin to `0.22%`, `1/445`). At `10%` matched escalation budget, 64-token exact greedy survival rises from `4.69%` unguarded (`6/128`) to `40.62%` (`52/128`), beating the 5-seed Random-10% null (`6.41%`) by **`+34.22 pp`** (exact paired two-sided McNemar worst-seed `p = 2.61 × 10⁻¹²`, Holm-Bonferroni adjusted across all 10 planned comparisons **`p = 2.35 × 10⁻¹¹`**) and beating Entropy-10% (`21.88%`) by **`+18.75 pp`** (`Holm p = 1.82 × 10⁻⁴`). At `5%` matched budget, survival reaches `23.44%` vs `5.16%` Random-5% (`+18.28 pp`, `Holm p = 4.65 × 10⁻⁶`). Using the zero-lookahead threshold calibrated solely on the 32 disjoint prompts (`tau_cal = 0.50` at nominal 10%, realised `p_esc = 10.78%`), survival reaches **`46.09%`** vs `5.62%` Random (`+40.47 pp`, `Holm p = 8.88 × 10⁻¹⁵`). Gains hold across all three held-out domains at 10% matched budget: ARC-Challenge `2.5% → 55.0%`, GSM8K `4.2% → 41.7%`, MBPP `7.5% → 25.0%`.
3. **USWS-MLP Stacked on MoE (`gate_usws_moe_braid = DESTRUCTIVE_INTERFERENCE_ON_MOE`):** Rejected cleanly under our preregistered multi-metric gate. Do not apply `USWS-MLP` on top of a 256-expert MoE; the winning production stack is the clean two-component pair **`Joint1b × 4/6` + `TubeGuard`**.

---

## Structural Findings Beyond the Top-Line Table

### 1. Why `Joint1b × 4/6` wins on 39 out of 39 non-zero MoE layers

Comparing Arm 2 (`Adaptive 4/6`) against Arm 3 (`MC-FWHT-16`) reveals why neither single-mode quantiser is sufficient on its own: `Adaptive 4/6` preserves raw coordinate weight fidelity (`SQNR = 21.224 dB`, `49.55%` router flips) better than `MC-FWHT-16` (`20.772 dB`, `50.40%` router flips), yet `MC-FWHT-16` recovers far more perplexity (`27.01%` vs `2.61%`) by eliminating per-block DC bias. Combining them via the exact 1-bit `sign(L1 - L0)` selector resolves the trade-off rather than splitting the difference:

- At Layer 0, upstream hidden error `delta h_0 = 0`, so every arm has identically `0.00%` router flips (confirming exact `BF16` router bit-identity).
- Across **every single downstream layer `L1..L39` (`39/39`)**, `Joint1b × 4/6` achieves strictly fewer top-8 router flips than both `Adaptive 4/6` and `MC-FWHT-16`:
  - Early (`L0–L9`): `25.44%` (`Joint1b × 4/6`) vs `27.24%` (`4/6`) vs `28.10%` (`MC-FWHT-16`) vs `28.55%` (`Plain`).
  - Mid (`L10–L29`): `50.68%` vs `52.79%` vs `53.69%` vs `54.33%`.
  - Late (`L30–L39`): `63.19%` vs `65.37%` vs `66.14%` vs `66.99%`.
- Router flip rates are systematically `~4.0–4.4 pp` higher on the 10 `indexed_attention` (`QSA`) layers (`50.53%` under Arm 4) than on the 30 `linear_attention` (`GDN`) layers (`46.49%`), while mean top-8 Jaccard overlap rises from `0.8646` (`Plain`) to `0.8763` (`Joint1b × 4/6`).

### 2. Live autoregressive KV-cache parity and hybrid GDN kernel drift

Two subtle numerical behaviours surfaced during exact generation parity checks and are documented here rather than smoothed over:

1. **Left-padded batching drift in BF16:** Comparing `batch_size = 4` left-padded greedy generation against `batch_size = 1` on the first 4 prompts matched only `132/256` tokens (`51.6%`). Our runner detected this automatically and generated all `160` reference trajectories strictly at `batch_size = 1`.
2. **Chunked prefill vs recurrent KV-cache decode in hybrid GDN:** Even in pure `BF16`, teacher-forced `chunk_gated_delta_rule` (`use_cache = False`) agreed with `fused_recurrent_gated_delta_rule` (`use_cache = True`) on `96.069%` of the `8,192` test tokens (`3.93%` per-step numerical divergence inside the recurrent delta state). To ensure our prefix-coupled evaluation did not overstate live serving survival, we ran live step-by-step `use_cache = True` autoregressive decoding on the first `16` held-out test prompts under Arm 4 with the out-of-sample threshold `tau_cal = 0.50`:
   - Live unguarded survival: **`1/16` (`6.25%`)**, matching prefix-coupled `1/16` (`14/16` prompt-level agreement).
   - Live `TubeGuard` survival: **`7/16` (`43.75%`)** at `125/1024 = 12.21%` escalated steps (`+37.50 pp` live autoregressive survival gain), actually exceeding the prefix-coupled estimate (`4/16`, `13/16` prompt-level agreement) because live KV-cache decode eliminates the `3.93%` chunk-vs-recurrent BF16 discrepancy.

### 3. Why `USWS-MLP` failed on a 256-expert MoE — and how our controls caught a PPL mirage

Applying zero-training `USWS-MLP` spectral filtering (`WT-NREM`, `siliquant#181`) directly on top of `Joint1b × 4/6` produced an instructive failure that would have been misread as a win under WikiText-2 PPL alone:

- **Rank-deficient routed Grams:** Across `16,384` disjoint WikiText-2 calibration tokens (`131,072` expert routing slots per layer across `256` experts), `7,331 / 10,240` routed experts (`71.59%`) received fewer than `d_ff = 512` tokens (median `179`, `798` experts unexcited with `0` tokens). Filtering these rank-deficient `512 × 512` Grams at `alpha_rel = 0.05, gamma = 0.70` perturbed routed `down_proj` weights by `18.73%` Frobenius norm (`Arm 5a`).
- **The WikiText-2 logit-softening mirage:** In `Arm 5a`, WikiText-2 PPL fell from `9.3132` to `9.1120` (below `BF16` `9.2252`), yet **every fidelity metric deteriorated sharply**: WT2 top-1 token match vs `BF16` dropped from `88.75%` to `87.26%`, 40-layer MoE router flips jumped from `47.50%` to `52.46%` (worse than Plain NVFP4 `51.05%`, starting with a `+5.45 pp` jump at Layer 1), and out-of-domain 64-token GSM8K/ARC/MBPP survival collapsed from `40.62%` to `18.75%` (`-21.88 pp`, unguarded `4.69% → 1.56%`). Shrinking `down_proj` norms dampens residual scale and softens overconfident next-token logits on WikiText-2, lowering cross-entropy NLL even while corrupting argmax predictions and routing.
- **Steelmanned shared-expert control fails its Haar null:** Restricting `USWS-MLP` solely to the 40 always-active `shared_expert.down_proj` weights (which see all `16,384` calibration tokens per layer) and sweeping `(alpha_rel, gamma)` on disjoint `8,192`-token WikiText-2 validation degraded validation PPL at every setting (`10.4262`, `10.4656`, `10.5108` vs Arm 4 `10.3960`). On held-out test, the mildest setting (`alpha_rel = 0.01, gamma = 0.95`, `0.4093%` Frobenius perturbation, `Arm 5b`) preserved `TG10` survival (`40.62%`) and moved WT2 PPL by `-0.0141` (`9.2991`), but the **Frobenius-norm-matched Haar `RandSpecNull`** (`Arm 5_null`, identical `0.4093%` norm in a random orthogonal basis) moved WT2 PPL by **`-0.0154`** (`9.2978`) — proving the tiny PPL shift comes from isotropic weight-norm shrinkage rather than directional spectral consolidation.

---

## Hardware Energy Telemetry & Methodology Disclaimers

Real board-level GPU power was sampled continuously at `10.0 Hz` via `pynvml` (`42,629` samples across `4,280.08 s` active experiment wall time; total HF Cloud `h200` job duration `4,313 s` = `71.88 min`, cost `$5.99 USD` at `$5.00/hr`, verified `$0` idle billing after completion):

- **GPU / Driver:** NVIDIA H200 (`140.401 GiB` VRAM, driver `580.196.11`), peak VRAM `74.575 GiB` PyTorch / `76.685 GiB` NVML.
- **Power & Energy:** `nvml_avg_power_w = 135.549 W`, `nvml_peak_power_w = 402.275 W`, `energy_j_total = 580,159.473 J`, `energy_wh_run = 161.15541 Wh`, `total_tokens_processed = 496,481`, `energy_j_per_tok = 1.168543 J/tok`, `energy_tok_per_j = 0.8558 tok/J`.
- **Thermal / Clock State:** mean GPU temperature `35.84 °C`, peak `47.0 °C`, throttle mask `0x1` (`gpuIdle` only; `0x0` unknown/thermal/power throttle bits).
- **Mandatory Disclaimers:** NVML reports GPU board-rail power only and excludes host CPU, DRAM, NIC, storage, and datacenter PUE overhead. Measured board-rail energy per token (`1.1685 J/tok`) sits roughly twenty orders of magnitude above the Landauer physical erasure floor (`k_B T ln 2 ≈ 2.87 × 10⁻²¹ J/bit` at `300 K`) because CMOS capacitance switching, HBM/SRAM data movement, and static leakage dominate real silicon dissipation. Shared cloud thermal and power states introduce run-to-run variance and should not be read as an isolated hardware microbenchmark.

---

## Offline Reproducibility & Verification

Everything required to audit the algebra, statistical tests, decision gates, energy arithmetic, and receipt integrity runs completely offline on CPU using only Python 3's standard library (zero PyTorch, NumPy, or network dependencies; zero bare `assert` statements):

```bash
cd studies/qwen4_35b_joint1b46_stack
sha256sum -c SHA256SUMS
python3 -I -B verify_all.py
python3 -I -O -B verify_all.py
python3 -I -B -W error verify_all.py
python3 -I -B test_mutations.py
python3 -I -O -B test_mutations.py
python3 -I -B -W error test_mutations.py
```

`verify_all.py` independently verifies E2M1/UE4M3/FP16/FWHT\_16 bit-exactness, `Joint1b × 4/6` optimality, the Walsh permutation witness, USWS-MLP AM-GM tightness, zero bare `assert`s across all `.py` modules, every perplexity/NLL/recovery/SQNR identity, 40-layer router subgroup means, exact two-sided binomial McNemar `p`-values from raw discordant integer counts `(b, c)`, Holm-Bonferroni family-wise error adjustment, gate booleans, NVML energy arithmetic, and `SHA256SUMS`. `test_mutations.py` exercises 24 fail-closed tampering mutations and confirms every one is rejected.
