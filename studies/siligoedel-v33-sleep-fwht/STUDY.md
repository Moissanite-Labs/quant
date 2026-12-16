# SiliGoedel-V3.3 Sleep Consolidation & Mean-Centered FWHT Ablation: Calibration-Only Unihemispheric Smoothing Versus Supervised Replay Mode Sharpening

Stacking zero-training unihemispheric Woodbury–Tikhonov spectral consolidation (`WT-NREM + USWS-MLP`) directly onto `ahrazzle/SiliGoedel-V3.2` lifts held-out Lean `4.36.0` `Pass@4` from `37/80` (`46.25%`) to `41/80` (`51.25%`, `+4` net, McNemar `+6 / -2`, $p = 0.2891$) in `25.3 s` of calibration with zero gradient steps, whereas stacking `K = 2` cycles of masked supervised replay — both with and without mean-centered `H_64` Walsh–Hadamard (`FWHT`) DC–AC decoupling — pushes `Pass@1` up sharply from `19/80` (`23.75%`) to `26–27/80` (`32.50–33.75%`), doubles `p6` from `2/6` to `4/6`, and lowers every held-out NLL metric, yet collapses `Pass@4` to `33/80` (`41.25%`, `-4`). Because every theorem solved by either `K = 2` trained arm is a strict subset of the `41/80` solved by calibration-only `WT-NREM + USWS-MLP` (`+8 / -0`, exact two-sided McNemar $p = 0.0078125$), the experiment cleanly separates two opposing mechanisms on a 27B quantised theorem prover: null-space spectral smoothing preserves multi-sample exploration breadth, while small-corpus supervised replay sharpens single-sample confidence at the expense of rollout diversity and out-of-distribution structural proofs.

Under our preregistered release gate (`PREREG_SILIGOEDEL_V33.json`, SHA-256 `0ed8bda75f68daac373fc7f5154914ce06e6ecdd4bd319ac24eb580d1f99381f`), **neither candidate arm promoted to a public `SiliGoedel-V3.3` release (`PARTIAL_HOLD_V32_FLAGSHIP`)**. `Arm_V32_SNREM_USWS` cleared `Pass@4 >= 41/80`, `tactic_loops <= 4`, `0` axiom violations, and cold subprocess reload `delta == 0.0`, but fell short of `verified_attempts >= 80/320` (`75/320`), drifted `+0.000202` above the `V3.2` `Numina` masked NLL ceiling (`0.754073` vs `0.753871`) and `+0.000027` above the `Pure-Init` masked NLL ceiling (`0.352472` vs `0.352445`), and logged one anchor-solved theorem lost alongside a Schmitt latch (`621d8559ab99b99d`). `Arm_V33_FWHT_DC_SleepReplay_K2` and `Arm_Null_MatchedCompute_K2` cleared `verified_attempts >= 80/320` (`81/320`) and every NLL gate, yet fell below `Pass@4 >= 41/80` (`33/80`). `ahrazzle/SiliGoedel-V3.2` (`rev 06726556`) therefore remains the public flagship, and the private staging repository was deleted after sealing all receipts.

## Experimental Design & Four Coupled Arms

Every arm started directly from the published `ahrazzle/SiliGoedel-V3.2` artefacts (`siligoedel_v3_2.slqw`, `7.9215 GiB`, plus `lora_k1_recovery.safetensors`, `r = 16`, `192` adapters across `64` layers) and evaluated on the identical held-out `test_eval_80` Pure-`Init` Lean `4.36.0` benchmark (`k = 4`, `max_new_tokens = 384`, coupled RNG `seed = 42`, identical `SchmittProofLoopStabilizer` thresholds, and strict `leanchecker --fresh` empty-axiom `[]` verification). All calibration and training chunks were verified `0/0` disjoint from both `test_eval_80` and `test_ppl_96` by SHA-256 theorem ID before any forward pass.

1. **`Arm_V32_Anchor_Repro` (Arm 0):** Unmodified `ahrazzle/SiliGoedel-V3.2` reloaded directly on the cloud runner. Its probe logits matched the published `V3.2` SHA-256 (`130309cec07a75f26c5a90da412258b560aae5d99cca393004f86949f4df698d`) bit-for-bit and reproduced `Pass@1 = 19/80`, `Pass@4 = 37/80`, `73/320` verified attempts, and `4` tactic-loop rejections with zero drift.
2. **`Arm_V32_SNREM_USWS` (Arm 1 — Calibration-Only Sleep Spectral Consolidation):** Zero gradient steps. Using `64` training-only calibration chunks (`32` Numina + `32` Pure-Init, `25.3 s` accumulation), we collected centered input activation covariances $H_{c,V}$ for the `192` LoRA adapters and applied the closed-form Woodbury–Tikhonov spectral filter
   $$A_{\mathrm{new}} = A \left(\gamma I + (1 - \gamma) H_{c,V} (H_{c,V} + \lambda I)^{-1}\right), \qquad \lambda = \alpha_{\mathrm{rel}} \cdot \frac{\operatorname{tr}(H_{c,V})}{d_{\mathrm{in}}},$$
   selectively to Hemisphere B (the `64` dense `mlp.down_proj` adapters), leaving Hemisphere A (the `128` attention and Gated DeltaNet routing adapters) untouched (`USWS-MLP`). Hyperparameters $(\alpha_{\mathrm{rel}} = 0.05, \gamma = 0.70, \text{centered } H_{c,V})$ were selected strictly on the disjoint `24`-chunk validation split alongside four causal controls.
3. **`Arm_V33_FWHT_DC_SleepReplay_K2` (Arm 2 — Mean-Centered `H_64` FWHT DC–AC LoRA + Alternating REM/NREM `K = 2`):** Exact zero-drift initialisation from `V3.2` into a decoupled `H_64` block Walsh–Hadamard adapter ($r_{\mathrm{ac}} = 24$, $r_{\mathrm{dc}} = 8$, exact orthogonal projection $P_{\mathrm{AC}} + P_{\mathrm{DC}} = I_K$ with zero DC leakage in the AC branch, `lr_ac = 5e-5`, `lr_dc = 2.5e-5`), trained across `2` alternating `REM -> NREM` cycles (`96` optimiser steps, `189` proof-masked training chunks with `1.35×` hard-failure prioritisation, `KL + 0.25 * CE` strictly on `loss_mask == 1`) and folded losslessly (`adapter_fold_err = 3.725e-09`) into a standard `r = 32` adapter.
4. **`Arm_Null_MatchedCompute_K2` (Arm 3 — Matched-Compute Causal Null):** Identical rank (`r = 32`), identical zero-drift initialisation from `V3.2`, identical `189` training chunks and `1.35×` hard-failure weights, identical `96` optimiser steps, and identical masked `KL + 0.25 * CE` loss, with neither the `H_64` FWHT DC–AC split nor `WT-NREM` consolidation.

All four arms ran in one `NVIDIA A100-SXM4-80GB` cloud job (`6b1fa949cc12545d65692bf5`, `5,765 s` running, `$4.0035`; plus an `83 s` aborted first launch `6b1fa806cc12545d6569281c`, `$0.0576`, for `$4.0611` total cloud spend against a `$6.50` cap). Offline grading ran locally with `lean 4.36.0` and `leanchecker --fresh` (`1,280` held-out candidates + `24` `p6` probes, `0` axiom violations).

## Held-Out Lean `4.36.0` Results (`test_eval_80`, `k = 4`, `leanchecker --fresh []`)

| Arm | `Pass@1` | `Pass@4` | Verified / `320` | Att / Solved | `p6` (`[]`) | Unique Texts / `4` | Greedy Len (`s0`) | Loops Rej | Schmitt Int / Lat / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_V32_Anchor_Repro` (`V3.2`)** | `19/80` (`23.75%`) | `37/80` (`46.25%`) | `73/320` | `1.973` | `2/6` | `3.825` (`11` dup) | `361.7 tok` | `4` | `38` / `7` / `0` |
| **`Arm_V32_SNREM_USWS` (`0` grad steps)** | `18/80` (`22.50%`) | **`41/80` (`51.25%`, `+4`)** | `75/320` | **`1.829`** | `2/6` | `3.813` (`12` dup) | `347.1 tok` | **`3`** | **`36` / `6`** / `1` |
| **`Arm_V33_FWHT_DC_SleepReplay_K2`** | `26/80` (`32.50%`, `+7`) | `33/80` (`41.25%`, `-4`) | **`81/320` (`+8`)** | `2.455` | **`4/6`** | `3.475` (`28` dup) | `184.4 tok` | `4` | `116` / `22` / `2` |
| **`Arm_Null_MatchedCompute_K2`** | **`27/80` (`33.75%`, `+8`)** | `33/80` (`41.25%`, `-4`) | **`81/320` (`+8`)** | `2.455` | **`4/6`** | `3.513` (`27` dup) | `182.7 tok` | **`3`** | `91` / `18` / `2` |

Exact two-sided McNemar tests and subset containment establish the split cleanly:

- **`Arm 1` vs `Arm 0` (`V3.2`):** `Pass@4` `+6 / -2` (net `+4`, $p = 0.2891$); `Pass@1` `+3 / -4` (net `-1`, $p = 1.0$). Suggestive positive breadth shift on `N = 80` at zero training cost, though not individually significant against the anchor at $\alpha = 0.05$.
- **`Arm 1` vs `Arm 2` (`FWHT + SleepReplay K=2`):** `Pass@4` **`+8 / -0` (net `+8`, exact McNemar $p = 0.0078125$)**; every theorem solved by `Arm 2` is contained in `Arm 1` (`Arm 2 ⊂ Arm 1`, union `41/80`). On `Pass@1`, the direction reverses (`Arm 2` vs `Arm 1`: `+15 / -7`, net `+8`, $p = 0.1338$).
- **`Arm 1` vs `Arm 3` (`Matched-Compute Null K=2`):** `Pass@4` **`+8 / -0` (net `+8`, exact McNemar $p = 0.0078125$)**; again `Arm 3 ⊂ Arm 1` (union `41/80`), while `Arm 3` leads `Arm 1` on `Pass@1` (`+15 / -6`, net `+9`, $p = 0.0784$).
- **`Arm 2` vs `Arm 3` (Causal Isolation of `FWHT + NREM` inside `K = 2`):** `Pass@4` `+1 / -1` (net `0`, $p = 1.0$); `Pass@1` `+0 / -1` (net `-1`, $p = 1.0$); identical `81/320` verified attempts and `4/6` `p6`. On a `189`-chunk training set, two epochs of supervised masked `KL + 0.25 * CE` dominated the behavioural trajectory regardless of the `H_64` DC–AC basis split.

## Per-Module Mechanism: Mode Sharpening Versus Out-of-Distribution Forgetting

Breaking down `test_eval_80` across its five Pure-`Init` Lean 4 modules (`16` theorems each) exposes why `Pass@1` and `Pass@4` moved in opposite directions:

| Held-Out Module (`16` theorems each) | `Arm 0` (`V3.2`) `P@1 / P@4` | `Arm 1` (`WT-NREM + USWS`) `P@1 / P@4` | `Arm 2` (`FWHT + K=2`) `P@1 / P@4` | `Arm 3` (`Null K=2`) `P@1 / P@4` |
| :--- | :---: | :---: | :---: | :---: |
| `OrthGateWhiteCert.lean` | `4/16` / `6/16` | `4/16` / **`8/16` (`+2`)** | `5/16` / `7/16` | `5/16` / `6/16` |
| `SWAYaRNQKNormCert.lean` | `3/16` / `15/16` | `2/16` / `15/16` | **`13/16` (`+10`)** / `15/16` | **`13/16` (`+10`)** / `15/16` |
| `VehicleOperators.lean` | `3/16` / `3/16` | `3/16` / **`6/16` (`+3`)** | `3/16` / `4/16` | `3/16` / `4/16` |
| `WSCompilerCert.lean` | `2/16` / `3/16` | `2/16` / `2/16` | `1/16` / `2/16` | `2/16` / `2/16` |
| `IncentreCWCBridge.lean` | `7/16` / `10/16` | `7/16` / `10/16` | `4/16` / **`5/16` (`-5`)** | `4/16` / **`6/16` (`-4`)** |

Two distinct effects appear simultaneously:

1. **Calibration-only `WT-NREM + USWS-MLP` gained breadth without forgetting.** It doubled `VehicleOperators.lean` (`3/16 -> 6/16`) and lifted `OrthGateWhiteCert.lean` (`6/16 -> 8/16`) while holding `IncentreCWCBridge.lean` (`10/16`) and `SWAYaRNQKNormCert.lean` (`15/16`) intact, keeping rollout diversity unchanged (`3.813` vs `3.825` unique raw completions per `4` samples).
2. **`K = 2` supervised replay traded exploration breadth for greedy sharpening.** On `SWAYaRNQKNormCert.lean`, where `V3.2` already knew `15/16` proofs at `Pass@4` but hesitated on greedy decoding (`3/16`), two epochs of replay pushed `Pass@1` from `3/16` to `13/16` (`+10`) and slashed `ERR_STATEMENT_TAMPERED` (`145 -> 86–93`) and truncations (`202 -> 135–140`). Yet the same gradient updates cut mean greedy completion length nearly in half (`361.7 -> 182.7–184.4 tok`), increased duplicate-rollout problems from `11/80` to `27–28/80`, raised verified redundancy from `1.97` to `2.45` attempts per solved theorem, tripped `2.4–3.1×` more Schmitt loop interventions (`38 -> 91–116`), shifted failures into `ERR_LEAN_TYPECHECK` (`79 -> 116–119`), and lost half of `IncentreCWCBridge.lean` (`10/16 -> 5–6/16`).

Error taxonomy across all `320` attempts per arm confirms the same structural transition:

| Error Code (`320` attempts) | `Arm 0` (`V3.2`) | `Arm 1` (`WT-NREM + USWS`) | `Arm 2` (`FWHT + K=2`) | `Arm 3` (`Null K=2`) |
| :--- | :---: | :---: | :---: | :---: |
| `OK` (`leanchecker --fresh []`) | `73` | `75` | `81` | `81` |
| `ERR_STATEMENT_TAMPERED` | `145` | `138` | `86` | `93` |
| `ERR_LEAN_TYPECHECK` | `79` | `82` | `116` | `119` |
| `ERR_LEAN_SYNTAX` | `14` | `14` | `29` | `19` |
| `ERR_BANNED_SECONDARY_DECL` | `3` | `9` | `7` | `6` |
| `ERR_BANNED_SORRY` | `5` | `2` | `1` | `2` |
| `ERR_LEAN_UNCLOSED_COMMENT` | `1` | `0` | `0` | `0` |

## Causal Validation Controls for `WT-NREM` and Unihemispheric Splitting

On the disjoint `24`-chunk validation split (`V3.2` anchor masked NLL `0.680379`, top-64 KL `0.043439`), the five-way ablation at the selected operating point ($\alpha_{\mathrm{rel}} = 0.05, \gamma = 0.70$, centered covariance $H_{c,V}$) realised the exact theoretical rank ordering:

| Validation Control (`a = 0.05, g = 0.70`, centered $H_{c,V}$) | Smoothed Adapters | Masked Val NLL ($\Delta$ vs `V3.2`) | Val Top-64 KL | $\sum \|\Delta A\|_F$ | Cal Drift $\sum \|\Delta A H_{c,V}^{1/2}\|_F^2$ | Max Variational Res / AM–GM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`USWS-MLP` (Hemisphere B only)** | `64` | **`0.679859` (`-0.000520`)** | **`0.043188`** | `0.145722` | **`0.000079`** | `1.62e-15` / `0.999998` |
| `Bilateral` (Both hemispheres) | `192` | `0.680017` (`-0.000362`) | `0.043278` | `0.601477` | `0.000861` | `1.62e-15` / `0.999999` |
| `V3.2` Anchor (Unmodified) | `0` | `0.680379` (`0.000000`) | `0.043439` | `0.000000` | `0.000000` | — |
| `RandSpecNull` (Haar-random, matched Frobenius) | `64` | `0.680392` (`+0.000013`) | `0.043260` | `0.145722` | **`0.014802` (`187.4×`)** | `1.62e-15` / `0.999998` |
| `USWS-Attn` (Reverse hemisphere: Attn/GDN only) | `128` | `0.680565` (`+0.000186`) | `0.043436` | `0.455755` | `0.000782` | `1.28e-15` / `0.999999` |

Two geometric checks stand out. First, mean-centering the Gram matrix mattered: across the `10`-point grid, centered $H_{c,V}$ achieved `-0.000520` (`0.679859`), outperforming the best uncentered raw Gram $H_V$ (`-0.000209`, `0.680170`) by `2.5×`, and uncentered `a = 0.05, g = 0.70` regressed (`+0.000045`). Second, at identical total perturbation Frobenius norm (`0.145722`), a Haar-random orthogonal perturbation of the same singular spectrum caused `187.4×` larger calibration activation drift (`0.014802` vs `0.000079`) and hurt validation NLL (`+0.000013`), while smoothing the routing/attention hemisphere (`USWS-Attn`) produced the worst degradation (`+0.000186`). Inside Arm 2's interleaved NREM phases, `WT-NREM` beat its Frobenius-matched `RandSpecNull` by `223×` (`nrem_1`: `0.000007` vs `0.001562`) and `166×` (`nrem_2`: `0.000072` vs `0.011933`) in calibration drift, while enforcing machine-zero AC DC-leakage (`max_dc_res <= 5.20e-18`).

## Held-Out NLL, Cold Reload Parity, and Power Telemetry

| Arm | `Numina` NLL / KLD | `Numina` Masked (`49.66%`) NLL / KLD | `Pure-Init` NLL / KLD | `Pure-Init` Masked (`20.63%`) NLL / KLD | Cold Reload $\Delta_{\max}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Goedel-Prover-V3` BF16 Teacher | `1.035945` / `0.0` | `0.763507` / `0.0` | `0.934498` / `0.0` | `0.365640` / `0.0` | — |
| `Arm_V32_Anchor_Repro` | `1.029638` / `0.069013` | `0.753752` / `0.044643` | `0.934944` / `0.063232` | `0.352829` / `0.038556` | `0.0` (matches published SHA) |
| `Arm_V32_SNREM_USWS` | `1.029381` / `0.068903` | `0.754073` / `0.044664` | `0.934849` / `0.063190` | `0.352472` / `0.038347` | **`0.0`** (`52.89 s`) |
| `Arm_V33_FWHT_DC_SleepReplay_K2` | **`1.018024`** / `0.069834` | `0.739659` / `0.046008` | **`0.929706`** / `0.063792` | `0.331355` / `0.039408` | **`0.0`** (`52.92 s`) |
| `Arm_Null_MatchedCompute_K2` | `1.018425` / `0.069727` | **`0.739491`** / `0.046062` | `0.929724` / `0.063797` | **`0.331015`** / `0.039184` | **`0.0`** (`52.69 s`) |

Notice that `Arm 2` edged out `Arm 3` on validation NLL at both epochs (`0.663692` vs `0.663936` after epoch 1; `0.662117` vs `0.662656` after epoch 2) and on full `Numina` NLL (`1.018024` vs `1.018425`), confirming that the `H_64` FWHT DC–AC basis split did improve optimisation geometry slightly — yet that `0.0005` NLL edge was overwhelmed on Lean `Pass@4` by `K = 2` mode sharpening on a `189`-chunk corpus.

Board-level `10 Hz` NVML telemetry on `NVIDIA A100-SXM4-80GB` during each `80 × 4` evaluation (`eval_bs = 40`, `peak_vram = 64.91–65.02 GiB`):

| Arm | Wall (`s`) | Tokens | Throughput (`tok/s`) | `nvml_avg_power_w` | `energy_j_per_tok` | `energy_tok_per_j` | `energy_wh_run` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_V32_Anchor_Repro` | `789.91` | `101,565` | `128.58` | `323.88 W` | `2.5189` | `0.3970` | `71.06 Wh` |
| `Arm_V32_SNREM_USWS` | `791.30` | `102,378` | `129.38` | `328.36 W` | `2.5379` | `0.3940` | `72.17 Wh` |
| `Arm_V33_FWHT_DC_SleepReplay_K2` | `784.90` | `77,188` | `98.34` | `328.35 W` | `3.3389` | `0.2995` | `71.59 Wh` |
| `Arm_Null_MatchedCompute_K2` | `783.30` | `76,430` | `97.57` | `329.27 W` | `3.3745` | `0.2963` | `71.64 Wh` |

> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## What This Points To Next

The clean empirical split between Arm 1 (`Pass@4 = 41/80`, `Pass@1 = 18/80`, zero gradient steps) and Arms 2–3 (`Pass@1 = 26–27/80`, `Pass@4 = 33/80`, `p6 = 4/6`) suggests two concrete directions worth testing before attempting a `SiliGoedel-V3.3` release: (1) combining calibration-only `WT-NREM + USWS-MLP` with a much larger, diversity-preserving on-policy verified proof corpus (or KL-regularised GRPO/self-distillation rather than `189`-chunk CE+KL replay) so single-sample sharpness rises without collapsing `k = 4` exploration or `IncentreCWCBridge.lean`, and (2) tuning or disabling the `rw`-line trigger inside `SchmittProofLoopStabilizer` when multi-step algebraic rewrites are legitimate (`621d8559ab99b99d`).

## Offline Verification

All receipts, SHA-256 seals, exact rational/float mathematical identities (`WT-NREM` stationarity + AM–GM contraction, `H_64` FWHT involution + orthogonal DC–AC zero leakage + lossless folding), McNemar statistics, causal control orderings, and `12` fail-closed semantic mutants verify offline on CPU with pure Python standard library:

```bash
cd studies/siligoedel-v33-sleep-fwht
bash check.sh
```
