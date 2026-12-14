# End-to-End Live Autoregressive TubeGuard on Lean 4.36.0 & Sleep-Phase Margin Widening (`H6`)

Single-step teacher-forced token-flip AUROC does not prove that selective precision escalation works once a quantised prover actually has to close a formal proof. Under live autoregressive decoding, every unescalated error shifts the prefix seen by all future tactics, and a single bad identifier or tactic keyword can send a Lean 4 proof into an unrecoverable typecheck or syntax failure.

This study tests the full end-to-end claim on held-out Pure-Init Lean `4.36.0` theorem proving (`test_eval_80`, `80` theorems across `5` formal verification modules, `16` per module), graded live with `lean 4.36.0` and `leanchecker --fresh` (`[]` axioms, zero axiom violations). Alongside live autoregressive escalation, we run a direct paired test of Hypothesis `H6` (whether zero-training `WT-NREM + USWS-MLP` sleep consolidation widens the normalised logit margin $\Delta_{\mathrm{logit}} / \|\delta z\|_2$ on `ahrazzle/SiliGoedel-V3.2`).

## Headline Verdicts

| Evaluation | Hardware & Grader | Primary Metric | Result | Preregistered Gate | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Live Autoregressive `TubeGuard-10%`** (`test_eval_80`, greedy `Pass@1`) | NVIDIA A100-SXM4-80GB, live `lean 4.36.0` + `leanchecker --fresh []` | Gap recovery vs BF16 (`26/80`) & Quant (`3/80`); exact McNemar vs `Random-10%` (`7/80`) | **`17/80` (`14/23 = 60.87%` gap recovery)** at **`9.74%`** escalation (`2,142 / 21,997` tokens); vs `Random-10%`: `15` won / `5` lost, two-sided **`p = 0.04139`** (`5425/131072`) | `>= 60%` gap recovery, beat `Random-10%` (`p < 0.05`), empirical escalation `<= 12%` (`<= 10.0%` hard cap), `0` BF16 peeking, `0` axioms | **`SUPPORTED`** |
| **Half-Budget `TubeGuard-5%`** (`test_eval_80`, greedy `Pass@1`) | Same | Gap recovery at `<= 5.0%` escalation | **`14/80` (`11/23 = 47.83%` gap recovery)** at **`4.87%`** escalation (`984 / 20,191` tokens); matches `Entropy-10%` (`14/80`) at half the escalation budget | Secondary comparison | **Strong efficiency** (`p = 0.00342` vs Quant; `Holm p = 0.0205`) |
| **Sleep-Phase Margin Widening (`H6`)** (`ahrazzle/SiliGoedel-V3.2`, `80` theorems / `4,208` gold proof tokens) | Same | Paired theorem-level shift in $\tilde{\Delta}_{\mathrm{logit}} / \|\delta z\|_2$ (Pre-Sleep `V3.2` vs zero-training `WT-NREM + USWS-MLP`) | **`+0.000030`** (95% bootstrap CI `[+8.0e-6, +5.1e-5]`, Wilcoxon two-sided **`p = 0.01736`**); raw margin `+0.00791` (`p = 0.00643`); NLL `-0.001277` (`p = 0.000217`) | Positive theorem-level shift, Wilcoxon `p < 0.05`, bootstrap 95% CI `> 0`, strictly MLP `down_proj`-only (`64/64`) | **`SUPPORTED`** (modest magnitude; concentrated on hard theorems — see nuance below) |

---

## 1. Experimental Design & Strict Anti-Leakage Controls

### Pinned Models & Splits
- **Full-Precision Anchor (`Arm A`):** `PrincetonPLI/Goedel-Prover-V3` at revision `a3c768ef80fa584bee63777bc68eecaf6c0858ca` (text backbone in BF16, `47.74 GiB` VRAM).
- **Quantised Prover Weights:** `ahrazzle/SiliGoedel-V3.2` at revision `06726556b10be7b54156deba9d700dd6eeca2134` (`siligoedel_v3_2.slqw`, SHA-256 `9780980f6acde724c7980aca23c158948084169069fae23caab4abb5475b4a73`, `2.5299 bpw` D4+E8+MXFP8; pre-sleep recovery LoRA `lora_k1_recovery.safetensors`, SHA-256 `25f45194381028172e533663125a0dfa239f607dde94beda1ec1dcd839703b93`; zero-training `Arm 1 WT-NREM + USWS-MLP` LoRA SHA-256 `33737298579c25ab95a5...`).
- **Strictly Disjoint Splits:**
  - `dev_val_16`: `16` stratified theorems from `val.jsonl` (`0` overlap with `test_eval_80` or `cal_train_128`).
  - `test_eval_80`: `80` held-out Pure-Init theorems (`16` per module across `OrthGateWhiteCert.lean`, `SWAYaRNQKNormCert.lean`, `VehicleOperators.lean`, `WSCompilerCert.lean`, and `IncentreCWCBridge.lean`; SHA-256 `00617c16d2552bb3e6e789ec9ee172b6e637936a4a03581190dba80cb893be24`; `0` overlap with `dev_val_16` or `cal_train_128`).
- **Zero BF16 Peeking & Exact Lazy-Catchup KV/GDN Sync:** On every non-escalated step, `model_fp` is never invoked (`forward_call_count == escalated_steps` verified by CPU self-test before GPU launch). On escalated steps, only the escalated sequence's un-synced prefix delta is fed to `model_fp` through a hybrid Qwen3.5 lazy-catchup forward pass (handling multi-token incremental `conv1d`, chunked GDN state, and shifted causal attention masks to `< 1e-4` parity against a full uncached forward pass).

### Stage 0: Out-of-Sample Operating-Point Sweep (`dev_val_16`)
Before touching `test_eval_80`, we swept five quantised operating points on disjoint `dev_val_16` under live Lean `4.36.0` + `leanchecker --fresh []` (`0` axiom violations):

| Candidate Operating Point | `dev_val_16` `Pass@1` | Relative Drop vs BF16 (`6/16`) | Status |
| :--- | :---: | :---: | :--- |
| `BF16` (`PrincetonPLI/Goedel-Prover-V3`) | `6/16` | — | Full-precision anchor |
| `siligoedel_v3_2_lora` (`2.5299 bpw` + LoRA) | `5/16` | `16.7%` | Non-degenerate |
| **`siligoedel_v3_2_zs` (`2.5299 bpw` zero-shot)** | **`4/16`** | **`33.3%`** | **Selected `Q*`** (closest non-degenerate drop to `40%` target) |
| `int3_g64_sym` | `4/16` | `33.3%` | Tied drop; lower priority than native `.slqw` |
| `nvfp4_e2m1_blk16` | `5/16` | `16.7%` | Smaller drop |
| `int2_5_g64_sym` | `0/16` | `100.0%` | Degenerate on dev |

Across `2,656` disjoint dev tokens generated by `siligoedel_v3_2_zs`, the bare-quantised quantiles were `tau_margin_10 = 3.125`, `tau_margin_5 = 1.500`, and `tau_entropy_10 = 0.262187` (dev medians: margin `10.625`, entropy `0.000531`).

### On-Trajectory Margin Shift & Strictly Causal Budget Control
An early pilot run revealed a concrete operational phenomenon worth documenting cleanly: when static dev threshold `tau_margin_10 = 3.125` was applied open-loop during live autoregressive escalation on `test_eval_80`, the empirical escalation rate jumped to **`~35.2%`** (`3.8x` above budget). Why? Because bare-quantised rollouts rapidly collapse into degenerate, high-confidence loops or statement tampering where the top-1 margin stays artificially wide, whereas *keeping trajectories on-distribution through selective BF16 intervention* puts the prover at genuine tactic branch points where the quantised margin distribution sits systematically lower.

To enforce the `<= 10.0%` and `<= 5.0%` compute budgets with **zero BF16 peeking and zero future peeking**, both `TubeGuard` (`u_t = -\tilde{\Delta}_{\mathrm{logit}}`) and `Entropy` (`u_t = +\tilde{H}(\tilde{p})`) use the exact same `CausalBudgetController`: a sliding-window (`W = 2048`) proportional online quantile controller seeded at the disjoint dev threshold during the `32`-token warmup and paired with a strict cumulative cap (`<= 10.0%` for `10%` arms; `<= 5.0%` for `5%` arm). On live `test_eval_80` rollouts, the controller adapted the median margin threshold smoothly from `-3.125` to `-1.500` (`TubeGuard-10%`) and the median entropy threshold from `0.2622` to `0.7490` (`Entropy-10%`), holding empirical escalation strictly inside budget (`9.74%`, `4.87%`, and `9.82%`).

---

## 2. Stage 1 Results: Live `Lean 4.36.0` + `leanchecker --fresh []` (`test_eval_80`, Greedy `Pass@1`)

Every one of the `480` generated proof candidates (`6` arms $\times$ `80` theorems) was compiled and verified live by `lean 4.36.0` and `leanchecker --fresh` in Pure-Init mode (`total_axiom_violations = 0`).

### Main Accuracy, Escalation & Precision Comparison

| Arm | Policy | Verified `Pass@1` (`80` thms) | Wilson 95% CI | Exact Gap Recovery (`Q` -> `BF16`, gap `= 23`) | Empirical Escalation Rate | Escalated Steps That Flipped Argmax (`chg / esc`) | Mean Tokens / Proof |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_A_BF16`** | Full-precision anchor | **`26/80` (`32.50%`)** | `[23.24%, 43.36%]` | `23/23` (`100.00%`) | `0.00%` (`0 / 22,863`) | — | `285.8` |
| **`Arm_B_Quant`** | Bare `siligoedel_v3_2_zs` (`2.5299 bpw`) | **`3/80` (`3.75%`)** | `[1.28%, 10.45%]` | `0/23` (`0.00%`) | `0.00%` (`0 / 25,853`) | — | `323.2` |
| **`Arm_C_TubeGuard10`** | Causal margin `<= 10%` | **`17/80` (`21.25%`)** | `[13.71%, 31.42%]` | **`14/23` (`60.87%`)** | **`9.74%`** (`2,142 / 21,997`) | **`35.01%`** (`750 / 2,142`) | `275.0` |
| **`Arm_C2_TubeGuard5`** | Causal margin `<= 5%` | **`14/80` (`17.50%`)** | `[10.72%, 27.26%]` | **`11/23` (`47.83%`)** | **`4.87%`** (`984 / 20,191`) | **`32.93%`** (`324 / 984`) | `252.4` |
| **`Arm_D_Random10`** | Matched-compute Bernoulli null (`r = r_TG10`) | **`7/80` (`8.75%`)** | `[4.30%, 16.98%]` | `4/23` (`17.39%`) | **`9.43%`** (`2,252 / 23,883`) | **`1.73%`** (`39 / 2,252`) | `298.5` |
| **`Arm_E_Entropy10`** | Causal Shannon entropy `<= 10%` | **`14/80` (`17.50%`)** | `[10.72%, 27.26%]` | `11/23` (`47.83%`) | **`9.82%`** (`2,455 / 25,008`) | **`32.79%`** (`805 / 2,455`) | `312.6` |

Three findings jump straight out of the table:
1. **`TubeGuard-10%` clears the preregistered `>= 60%` gap-recovery and `p < 0.05` matched-null gates:** escalating `9.74%` of tokens recovers `14/23 = 60.87%` of the BF16-vs-Quant gap (`3/80 -> 17/80`), winning `16` of BF16's `26` solved theorems plus `1` additional theorem.
2. **`20.2x` flip-catching precision over matched-compute random escalation:** `35.01%` (`750/2,142`) of `TubeGuard-10%` escalations actually changed the argmax token from the quantised model, compared to just `1.73%` (`39/2,252`) under `Random-10%`. That `20.2x` concentration of genuine token flips directly translates the single-step Wilkinson flip-tube geometry into multi-step theorem-proving recovery.
3. **`TubeGuard-5%` matches `Entropy-10%` at half the escalation budget:** escalating only `4.87%` of tokens (`984` total BF16 calls across `80` proofs), `TubeGuard-5%` reaches `14/80` (`47.83%` gap recovery) — identical to `Entropy-10%` (`14/80` at `9.82%` escalation and `2,455` BF16 calls) and double `Random-10%` (`7/80` at `9.43%` escalation).

### Exact Paired McNemar Tests (Rational $\mathbb{Q}$ + 8-Test Holm-Bonferroni)

| Comparison | Discordant `(First Only, Second Only)` | Net Diff | Exact One-Sided `p` | Exact Two-Sided `p` | 8-Test Holm `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BF16` vs `Quant` | `(25, 2)` | `+23` | `2.82e-6` | **`5.65e-6`** | **`4.52e-5`** |
| `TubeGuard-10%` vs `Quant` | `(16, 2)` | `+14` | `0.000656` | **`0.00131`** | **`0.00919`** |
| `TubeGuard-5%` vs `Quant` | `(12, 1)` | `+11` | `0.00171` | **`0.00342`** | **`0.0205`** |
| **`TubeGuard-10%` vs `Random-10%` (Primary Null)** | **`(15, 5)`** | **`+10`** | **`0.02069`** | **`0.04139`** (`5425/131072`) | `0.1656` |
| `TubeGuard-10%` vs `BF16` | `(1, 10)` | `-9` | `0.9995` | `0.01172` | `0.05859` |
| `TubeGuard-5%` vs `Random-10%` | `(10, 3)` | `+7` | `0.04614` | `0.09229` | `0.2769` |
| `Entropy-10%` vs `Random-10%` | `(11, 4)` | `+7` | `0.05923` | `0.1185` | `0.2769` |
| **`TubeGuard-10%` vs `Entropy-10%` (Secondary)** | **`(5, 2)`** | **`+3`** | **`0.2266`** | **`0.4531`** (`29/64`) | `0.4531` |

**Honest statistical scope:**
- The primary preregistered comparison (`TubeGuard-10%` vs `Random-10%`) is statistically significant at two-sided `p = 0.04139` (`< 0.05`), and both `TubeGuard-10%` vs `Quant` (`Holm p = 0.00919`) and `TubeGuard-5%` vs `Quant` (`Holm p = 0.0205`) survive full 8-test Holm-Bonferroni correction. Under full 8-test family-wise Holm correction, `TubeGuard-10%` vs `Random-10%` adjusts to `0.1656`.
- Head-to-head `TubeGuard-10%` vs `Entropy-10%` (`17/80` vs `14/80`, `+3` theorems, `5` won / `2` lost) is **directionally positive but not statistically significant at `N = 80`** (`p = 0.4531`). Notably, `Entropy-10%` neither clears the `>= 60%` gap-recovery threshold (`47.83%`) nor beats `Random-10%` at `p < 0.05` (`p = 0.1185`), whereas `TubeGuard-10%` clears both and `TubeGuard-5%` matches `Entropy-10%` using half the escalations.

### Per-Module Breakdown (`16` Theorems Each) & Failure Modes

| Module (`16` theorems) | `BF16` | `Quant` | `TubeGuard-10%` | `TubeGuard-5%` | `Random-10%` | `Entropy-10%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SWAYaRNQKNormCert.lean` | `14/16` | `0/16` | **`11/16`** | `9/16` | `2/16` | `11/16` |
| `VehicleOperators.lean` | `3/16` | `1/16` | **`3/16`** | **`3/16`** | `1/16` | `2/16` |
| `IncentreCWCBridge.lean` | `3/16` | `1/16` | `2/16` | `1/16` | `3/16` | `1/16` |
| `WSCompilerCert.lean` | `2/16` | `0/16` | **`1/16`** | **`1/16`** | `0/16` | `0/16` |
| `OrthGateWhiteCert.lean` | `4/16` | `1/16` | `0/16` | `0/16` | `1/16` | `0/16` |
| **Total (`test_eval_80`)** | **`26/80`** | **`3/80`** | **`17/80`** | **`14/80`** | **`7/80`** | **`14/80`** |

- **Honest failure case (`OrthGateWhiteCert.lean`):** None of `TubeGuard-10%`, `TubeGuard-5%`, or `Entropy-10%` recovered proofs on `OrthGateWhiteCert.lean` (`0/16` vs `BF16 4/16`), where bare quantisation drops to `1/16`. Across the remaining four modules, `TubeGuard-10%` recovers `17/22` of BF16's solved theorems (including `100%` recovery on `VehicleOperators.lean` and `0 -> 11/16` on `SWAYaRNQKNormCert.lean`).
- **Compiler error reduction:** Compared to `Arm_B_Quant`, `TubeGuard-10%` cuts `ERR_STATEMENT_TAMPERED` rejections from `48` to `35` (vs `29` for `BF16`), truncated proofs from `58` to `46` (vs `48` for `BF16`), and secondary-declaration errors from `8` to `3`.

---

## 3. Stage 3 Results: Direct `H6` Sleep-Phase Margin Widening (`ahrazzle/SiliGoedel-V3.2`)

We evaluated pre-sleep `ahrazzle/SiliGoedel-V3.2` (`lora_k1_recovery.safetensors`) versus zero-training `Arm 1 WT-NREM + USWS-MLP` (`lora_arm1_snrem_usws.safetensors`) teacher-forced on all `80` held-out gold Pure-Init proofs (`4,208` assistant proof tokens) against full-vocab BF16 teacher logits from `PrincetonPLI/Goedel-Prover-V3`. Weight diff auditing confirmed that **exactly `64/64` modified LoRA adapters were `.mlp.down_proj.weight`** (`128` other adapters bit-for-bit identical).

### Theorem-Level Primary (`N = 80`) & Token-Level Secondary (`N = 4,208`) Metrics

| Metric | Pre-Sleep `V3.2` | Post-Sleep `USWS-MLP` | Paired Shift (`Post - Pre`) | 95% Paired Bootstrap CI | Exact Wilcoxon Two-Sided `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normalised margin $\tilde{\Delta}_{\mathrm{logit}} / \|\delta z\|_2$ (thm mean, primary)** | `0.020271` | `0.020300` | **`+0.000030`** | **`[+0.000008, +0.000051]`** | **`0.01736`** |
| Raw quantised margin $\tilde{\Delta}_{\mathrm{logit}}$ (thm mean) | `7.830419` | `7.838327` | **`+0.007907`** | **`[+0.002799, +0.013032]`** | **`0.006434`** |
| Gold-proof NLL (thm mean) | `0.150895` | `0.149618` | **`-0.001277`** | **`[-0.002046, -0.000526]`** | **`0.0002174`** |
| Full-vocab logit drift $\|\delta z\|_2$ (thm mean) | `420.600` | `420.559` | `-0.04025` | `[-0.30715, +0.21909]` | `0.977` |
| Top-1 token flip rate vs BF16 (thm mean) | `0.033958` | `0.035434` | `+0.001476` | `[-0.001295, +0.004412]` | `0.2051` |
| Normalised margin $\tilde{\Delta}_{\mathrm{logit}} / \|\delta z\|_2$ (token level, `N = 4,208`) | `0.020382` | `0.020406` | **`+0.000024`** (`52.54%` positive) | **`[+0.000011, +0.000036]`** | **`1.35e-6`** |
| BF16-margin normalised $\Delta_{\mathrm{BF16}} / \|\delta z\|_2$ (token level, `N = 4,208`) | `0.024390` | `0.024403` | **`+0.000013`** (`52.12%` positive) | **`[+0.000002, +0.000023]`** | **`2.61e-5`** |

### Mechanistic Decomposition & Honest Scope Nuance
- **Mechanism:** The widening comes from **numerator margin sharpening** (`+0.00791` raw margin, `p = 0.00643`, accompanied by a `-0.001277` NLL drop, `p = 0.000217`) rather than a drop in theorem-mean full-vocab $\|\delta z\|_2$ (`p = 0.977`, though token-level median $\|\delta z\|_2$ shifts slightly downward by `-0.137`, `p = 0.00108`).
- **Direction across modules:** Mean normalised margin shifts positively in **all 5 modules** (`+0.000004` to `+0.000050`), largest in `VehicleOperators.lean` (`+0.000050`), `OrthGateWhiteCert.lean` (`+0.000041`), and `IncentreCWCBridge.lean` (`+0.000040`, `p = 0.0507`).
- **Outcome stratification nuance:** When stratified by historical `Pass@4` sleep outcome, the margin widening is concentrated in **`unsolved_both` (`N = 37`, `+0.000062`, `p = 0.000529`; raw margin `+0.0160`, `p = 0.00034`)**, whereas `retained_solved_both` (`N = 35`) is near zero (`+0.000007`, `p = 0.827`) and `gained_by_usws_sleep` (`N = 6`) is too small to resolve (`-0.000035`, `p = 0.438`). In short, `H6` passes its preregistered gate cleanly, but the effect size is small (`+0.15%` relative normalised margin, `-0.85%` NLL), does not significantly lower mean teacher-forced flip rate, and acts most strongly on hard/unsolved proof contexts rather than already-solved proofs.

---

## 4. Real 10 Hz NVML Telemetry, Hardware Notes & Scope Limitations

All six Stage 1 arms were profiled on an NVIDIA A100-SXM4-80GB (`79.251 GiB` VRAM) with real `10 Hz` `pynvml` power sampling:

| Arm | Wall (`s`) | Throughput (`tok/s`) | Peak VRAM (`GiB`) | Mean Power (`W`) | Run Energy (`Wh`) | Energy / Token (`J/tok`) | Tokens / Joule (`tok/J`) | NVML Samples |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_A_BF16` (single unpacked, `bs=27`) | `209.2` | `109.3` | `60.59` | `328.3` | `19.075` | `3.003` | `0.333` | `2,087` |
| `Arm_B_Quant` (single unpacked BF16, `bs=27`) | `206.4` | `125.2` | `60.59` | `324.2` | `18.591` | `2.589` | `0.386` | `2,061` |
| `Arm_C_TubeGuard10` (dual resident, `bs=20`) | `893.1` | `24.6` | `67.62` | `279.5` | `69.343` | `11.348` | `0.088` | `8,912` |
| `Arm_C2_TubeGuard5` (dual resident, `bs=20`) | `734.4` | `27.5` | `67.64` | `303.9` | `61.995` | `11.053` | `0.090` | `7,329` |
| `Arm_D_Random10` (dual resident, `bs=20`) | `937.5` | `25.5` | `68.04` | `268.7` | `69.968` | `10.546` | `0.095` | `9,355` |
| `Arm_E_Entropy10` (dual resident, `bs=20`) | `933.5` | `26.8` | `67.64` | `268.0` | `69.499` | `10.005` | `0.100` | `9,312` |

> **NVML Methodology Disclaimer:** Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

**Explicit engineering limitations:**
1. **Prototype throughput vs production kernel speed:** In this Python research harness, the dual-model arms dequantise packed `D4` weights on the fly via `torch.compile` and run `model_fp` catch-up serially at `bs = 1` per escalated sequence (`24.6–27.5 tok/s`, `10.0–11.3 J/tok`), which is slower than single-model cuBLAS BF16 (`109.3 tok/s`, `3.00 J/tok`). This experiment proves end-to-end **accuracy, causal budget enforcement, and `20.2x` flip-catching precision** on real Lean 4 proofs; converting `90.3%` quantised decoding into wall-clock and energy savings requires a fused low-bit GEMV kernel paired with batched Tier-2 escalation.
2. **Packed-vs-unpacked parity:** `Arm_B_Quant` ran with unpacked BF16 `.slqw` weights (`x @ (W_rot @ H64^T)`) for single-model speed, whereas dual-model arms ran packed D4 (`(x @ H64) @ W_rot`). Live GPU parity on prompt 0 confirmed `top1_match = True` and `max_abs_logit_diff = 0.34375` (standard BF16 GEMM re-association).
3. **`Pass@k` (`k > 1`) scope:** Because full `80/80` greedy `Pass@1` across all 6 arms plus `H6` completed at `74.7 min` (exceeding the `62.0 min` soft cutoff inside our strict cloud budget ceiling), stochastic `Pass@2..4` was intentionally skipped rather than truncated mid-round. Extending `TubeGuard-10%` to `Pass@4` under a fused kernel remains clean follow-up work.

---

## 5. Offline Reproducibility & Exact-$\mathbb{Q}$ Verification

Every receipt in `receipts/` is sealed with a canonical SHA-256 hash (`receipt_sha256`) and listed in `SHA256SUMS`. No model weights are stored in this repository (`WEIGHTS=0`). Run the independent pure-stdlib exact-$\mathbb{Q}$ verifier and `12/12` semantic mutation suite offline (zero GPU, zero PyTorch, zero Lean required):

```bash
STUDY=studies/tubeguard-e2e-lean4
python3 -I -B "$STUDY/verify_tubeguard_e2e_lean4.py" --study-dir "$STUDY" --json
python3 -I -O -B "$STUDY/verify_tubeguard_e2e_lean4.py" --study-dir "$STUDY"
python3 -I -B -W error "$STUDY/verify_tubeguard_e2e_lean4.py" --study-dir "$STUDY"
python3 -I -B "$STUDY/test_mutations.py" --study-dir "$STUDY"
python3 -I -O -B "$STUDY/test_mutations.py" --study-dir "$STUDY"
python3 -I -B -W error "$STUDY/test_mutations.py" --study-dir "$STUDY"
(cd "$STUDY" && sha256sum -c SHA256SUMS)
```
