# SiliGoedel-V3.2 Masked-Loss Causal Resolution: Strict Assistant-Proof Masking Over PC-WSC+DRQ

Masking the rank-16 `K = 1` LoRA recovery loss strictly to assistant proof tokens (`loss_mask = 0` on every system, user, file-context, and theorem-header prefix token; `masked_token_fraction = 0.495209`; `0` prompt-token leaks) resolves the surrogate-oracle dissociation isolated in [`Moissanite-Labs/siliquant#179`](https://github.com/Moissanite-Labs/siliquant/pull/179) (`4d55afda`) and lifts live `lean 4.36.0` + `leanchecker --fresh` proving accuracy far past our published [`ahrazzle/SiliGoedel-V3.1`](https://huggingface.co/ahrazzle/SiliGoedel-V3.1) anchor. Over the bit-identical `7.9215 GiB` `PC-WSC+DRQ` base archive of `PrincetonPLI/Goedel-Prover-V3` (`rev a3c768ef80fa584bee63777bc68eecaf6c0858ca`), the single isolated change turns a fail-closed `NO_GO` (`Pass@1 = 3/80`, `Pass@4 = 15/80`, `23/320` verified) into a statistically significant `GO` release published live at [`ahrazzle/SiliGoedel-V3.2`](https://huggingface.co/ahrazzle/SiliGoedel-V3.2) (`rev 06726556b10be7b54156deba9d700dd6eeca2134`) and added to [`ahrazzle/best-in-class-standard-stack`](https://huggingface.co/collections/ahrazzle/best-in-class-standard-stack-6b060e6988afd65942cd7768): `Pass@1` more than doubles from `8/80` (`10.00%`) to `19/80` (`23.75%`, exact two-sided McNemar `p = 0.00738525`), `Pass@4` jumps from `20/80` (`25.00%`) to `37/80` (`46.25%`, `p = 7.629e-5`), verified attempts rise from `30/320` to `73/320` (`2.43x`), and compiler-rejected tactic loops fall to `4/320` (`-73.33%` vs `V3.1`, `-80.95%` vs `V3`) with zero false positives across all `73` verified proofs and zero axiom violations.

## Isolated Causal Variable and Pre-Flight Audit

In PR `#179`, the `PC-WSC+DRQ` base weights already cut zero-shot `NuminaMath-LEAN` top-64 KL divergence against the BF16 teacher by `5.0406x` (`0.387614 -> 0.076899`), yet applying unmasked KL+CE distillation across raw concatenated Pure-`Init` calibration files taught the LoRA adapter to predict prompt definitions (`namespace ...`, `def ...`, `abbrev ...`) rather than proof bodies. At evaluation time, the model re-echoed prompt declarations verbatim inside its `384`-token assistant budget (`\ndef ` / `\nprivate ` rose from `191` in `V3` to `253` in `#179`), doubling `ERR_BANNED_SECONDARY_DECL` (`11 -> 22`) and inflating `ERR_STATEMENT_TAMPERED` (`154 -> 186`).

To test that diagnosis cleanly, this run kept the entire `PC-WSC+DRQ` quantisation pass, calibration splits (`96` `NuminaMath-LEAN` + `32` Pure-`Init` chunks, `0` UUID or `record_id` overlap), LoRA rank (`r = 16`, `alpha = 32`, `192` adapters, `50.86M` parameters), coupled evaluation RNG (`seed = 42`, `k = 0` greedy `T = 0.0`, `k = 1..3` sampled `T = 0.6, top_p = 0.95`, `max_new_tokens = 384`), and calibrated Schmitt proof-loop stabiliser fixed, changing only the training mask. Every calibration and validation sequence is formatted through the model's exact chat template with `loss_mask[j] = 1` strictly on assistant completion tokens after `<|im_start|>assistant\n` (aligned to next-token target `chunk[j + 1]`) and `loss_mask[j] = 0` everywhere else. Before launching cloud compute, a local CPU pre-flight audit (`CUDA_VISIBLE_DEVICES=""`) verified across all `128` calibration chunks (`65,536` tokens; `32,454` masked, `masked_token_fraction = 0.495209`) and `24` validation chunks (`12,288` tokens; `5,107` masked, `0.415609`) that `0` prompt/header tokens entered the loss (`prompt_token_leak_count = 0`) and `100%` of sequences carried non-empty proof spans (`24..443` tokens per chunk).

Everything executed in a single `a100-large` cloud run (`4,487 s` running, `$3.1160` total spend within the `$3.50` cap; `0 s` / `$0.00` on a cancelled CLI launch), producing bit-identical base weights (`siligoedel_v3_2.slqw`, `7.9215 GiB`, `max_lattice_rt_err = 0.0`, SHA-256 `9780980f6acde724...`) and a verified cold subprocess reload (`delta_max_abs = 0.0`, `logits_sha256 = 130309cec07a75f2...`). Once `ahrazzle/SiliGoedel-V3.2` passed Hub SHA-256 verification across all `19` files, the temporary private staging repository was deleted.

## Five-Arm Head-to-Head `leanchecker --fresh` Comparison

All `320` candidates per arm on `test_eval_80` (`80` held-out Pure-`Init` theorems across `5` modules, `k = 4`) and all `p1..p6` canonical prompts were graded offline with `lean 4.36.0` (`611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`) and `leanchecker --fresh` (`axiom_mode = pure_init`, `[]` axioms permitted, `allow_shaped_partial = false`, `0` axiom violations across every arm).

| Arm (`test_eval_80`, `k = 4`, `leanchecker --fresh []`) | `Pass@1` | `Pass@4` | Verified / `320` | Rejected Loops | Truncated Rej. | `p1..p6` | Release Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ahrazzle/SiliGoedel-V3` (`Arm_V3_Base`) | `8 / 80` (`10.00%`) | `20 / 80` (`25.00%`) | `30 / 320` (`9.38%`) | `21` | `189` | `3 / 6` | Live baseline |
| `ahrazzle/SiliGoedel-V3.1` (`Arm_T1_V3_Schmitt`) | `8 / 80` (`10.00%`) | `20 / 80` (`25.00%`) | `30 / 320` (`9.38%`) | `15` (`-28.57%`) | `185` | `3 / 6` | Live anchor |
| Unmasked Track 2 + Schmitt (`siliquant#179`, `4d55afda`) | `3 / 80` (`3.75%`) | `15 / 80` (`18.75%`) | `23 / 320` (`7.19%`) | `8` (`-42.86%`) | `210` | `3 / 6` | `NO_GO` |
| `SiliGoedel-V3.2` Masked LoRA (`Track2_PCWSC_MaskedLoRA`) | `19 / 80` (`23.75%`) | `37 / 80` (`46.25%`) | `73 / 320` (`22.81%`) | `5` | `204` | `2 / 6` | `GO` (ablation) |
| **`SiliGoedel-V3.2` Masked LoRA + Schmitt (`ahrazzle/SiliGoedel-V3.2`)** | **`19 / 80` (`23.75%`)** | **`37 / 80` (`46.25%`)** | **`73 / 320` (`22.81%`)** | **`4` (`-20.0%` / `-73.33%` vs `V3.1`)** | **`202`** | **`2 / 6`** | **`GO` (Published)** |

Against `ahrazzle/SiliGoedel-V3.1`, `SiliGoedel-V3.2` gains `13` theorems and loses `2` at `Pass@1` (`+11`, `2.375x`, exact two-sided McNemar `p = 0.00738525`), and gains `18` theorems while losing `1` at `Pass@4` (`+17`, `1.85x`, exact two-sided McNemar `p = 7.629e-5`). Gains hold across all five held-out modules with zero module-level regressions:

| Held-Out Pure-`Init` Module (`16` theorems each) | `V3.1` `Pass@1` | `V3.2` `Pass@1` | `V3.1` `Pass@4` | `V3.2` `Pass@4` |
| :--- | :---: | :---: | :---: | :---: |
| `SWAYaRNQKNormCert.lean` | `0 / 16` | `3 / 16` (`+3`) | `8 / 16` | `15 / 16` (`+7`) |
| `IncentreCWCBridge.lean` | `3 / 16` | `7 / 16` (`+4`) | `5 / 16` | `10 / 16` (`+5`) |
| `OrthGateWhiteCert.lean` | `1 / 16` | `4 / 16` (`+3`) | `3 / 16` | `6 / 16` (`+3`) |
| `WSCompilerCert.lean` | `1 / 16` | `2 / 16` (`+1`) | `1 / 16` | `3 / 16` (`+2`) |
| `VehicleOperators.lean` | `3 / 16` | `3 / 16` (`0`) | `3 / 16` | `3 / 16` (`0`) |

On the six small context-free `p1..p6` smoke prompts, graded by `leanchecker --fresh`, `SiliGoedel-V3.2` passes `2/6` (`p3_list_reverse_length`, `p5_bool_demorgan`), versus `3/6` for `V3`/`V3.1` (`p2_mul_add_distrib`, `p3_list_reverse_length`, `p4_nat_ineq_omega`) and `3/6` for zero-shot `PC-WSC+DRQ` (`p3_list_reverse_length`, `p4_nat_ineq_omega`, `p5_bool_demorgan`). Against `V3.1`, `V3.2` gains `p5_bool_demorgan` but loses `p2_mul_add_distrib` and `p4_nat_ineq_omega`, both to `ERR_STATEMENT_TAMPERED`; `p1_add_comm_assoc` fails type-checking in every arm, and `p6_exists_even_square` is statement-tampered in `V3`/`V3.1` and fails type-checking in `V3.2` and zero-shot.

## Causal Forensics: Collapse of Prefix Re-Echo

Comparing the verbatim completion text statistics and verifier error codes across `V3`, unmasked `#179`, and masked `V3.2` confirms the causal mechanism directly:

| Diagnostic Count (`320` attempts) | `V3` (`Arm_V3_Base`) | Unmasked `#179` (`4d55afda`) | Masked `V3.2` (`LoRA+Schmitt`) | Delta (Unmasked `->` Masked) |
| :--- | :---: | :---: | :---: | :---: |
| Outputs containing `\ndef ` or `\nprivate ` | `191` (`59.7%`) | `253` (`79.1%`) | **`94` (`29.4%`)** | **`-159` (`-49.7 pp`)** |
| Outputs containing `namespace ` | `202` (`63.1%`) | `252` (`78.8%`) | **`71` (`22.2%`)** | **`-181` (`-56.6 pp`)** |
| Outputs containing `import Init` | `55` (`17.2%`) | `59` (`18.4%`) | **`14` (`4.4%`)** | **`-45` (`-14.1 pp`)** |
| `ERR_BANNED_SECONDARY_DECL` | `11` | `22` | **`3`** | **`-19` (`-86.4%`)** |
| `ERR_STATEMENT_TAMPERED` | `154` | `186` | **`145`** | **`-41` (`-22.0%`)** |
| `ERR_LEAN_TYPECHECK` | `93` | `68` | `79` (`77` LoRA) | `+11` (still `-14` vs `V3`) |
| `ERR_LEAN_SYNTAX` | `28` | `19` | **`14`** (`16` LoRA) | `-5` (`-14` vs `V3`) |
| `ERR_BANNED_SORRY` | `4` | `2` | `5` | `+3` |

All three canonical failure exemplars documented in `#179` (`nat_le_add_right_af` `2b1896f6f2d0a03e`, `rep_of_pair_eq` `de66474040b24395`, and `zIntIsZero_spec` `e98c63dacbe5e940`) recovered cleanly at greedy `Pass@1`. Masking stopped the adapter from spending capacity on prompt definitions (`\ndef` / `\nprivate` fell even below `V3`'s `191` down to `94`), freeing generation budget for the target proof itself.

## Full and Assistant-Masked Surrogate Fidelity

Because the loss no longer rewards memorising file-context headers, full-sequence Pure-`Init` NLL sits right at the BF16 teacher (`0.934950` vs `0.934498`, `+0.000452`) instead of artificially undercutting it as in `#179` (`0.920573`), whereas **assistant-masked** NLL beats the BF16 teacher on both held-out corpora and cuts Pure-`Init` masked top-64 KL divergence by `33.92%` relative to zero-shot `PC-WSC+DRQ`:

| Model (A100 Streamed BF16 Teacher) | Numina Full NLL / KLD | Numina Masked (`49.66%`) NLL / KLD | Pure-`Init` Full NLL / KLD | Pure-`Init` Masked (`20.63%`) NLL / KLD |
| :--- | :---: | :---: | :---: | :---: |
| `Goedel-Prover-V3` BF16 Teacher | `1.035945` / `0.0` | `0.763507` / `0.0` | `0.934498` / `0.0` | `0.365640` / `0.0` |
| `SiliGoedel-V3` (`V3` / `V3.1`) | `1.059824` / `0.154938` (`0.387614` ZS) | — | `1.043213` / — | — |
| `PC-WSC+DRQ` Zero-Shot | `1.065899` / `0.076899` (`5.04x` vs V3 ZS) | `0.800154` / `0.049924` | `0.949718` / `0.070310` | `0.373532` / `0.058095` |
| **`SiliGoedel-V3.2` (Masked `K=1` LoRA)** | **`1.029626` / `0.068970` (`2.25x` vs V3)** | **`0.753871` / `0.044693`** | `0.934950` / `0.063202` | **`0.352445` / `0.038389`** |

## Schmitt Proof-Loop Stabiliser on `SiliGoedel-V3.2`

Assistant-masked LoRA already dropped compiler-rejected tactic loops from `21` (`V3`) and `15` (`V3.1`) down to `5`. Enabling the calibrated exact-integer Schmitt stabiliser (`theta_low = 4, theta_high = 8, v_max = 32, step_up = 2, step_down = 1, min_period = 3, max_period = 64, min_match = 12, require_full_period = true, penalty = 10.0, max_banned = 4`) cut rejected loops further from `5` to `4` (`-20.0%` incremental, `-73.33%` vs `V3.1`, `-80.95%` vs `V3`) and trimmed `592` wasted tokens (`102,157 -> 101,565`) across `6` intervened trajectories (`7` latches, `38` interventions; `5/6` on `384`-token loops such as `crossSumSq_example` `384 -> 84` and `384 -> 93`, plus `subPair_of_add_eq` `s = 2` at `372 -> 371` with first latch at step `339`). Zero of the `73` verified proofs experienced a latch (`0/73` false positives), `Pass@1` (`19/80`), `Pass@4` (`37/80`), and `p1..p6` (bit-exact strings) remained untouched, and wall time stayed flat (`793.06 s` vs `794.98 s`).

## Energy and Power Telemetry (Uncontrolled Board-Only)

All four A100 `test_eval_80` arms logged GPU board power, temperature, and clock-throttle flags live at `~10 Hz` via `pynvml` (`0` polling errors, `throttle_mask_hex = 0x0000000000000004`, status `UNCONTROLLED_CLOUD_BOARD_ONLY_NOT_CLAIMED`).

| Arm (`NVIDIA A100-SXM4-80GB`, `320` candidates) | Avg Power (`W`) | Energy / Token (`J/tok`) | Efficiency (`tok/J`) | Run Energy (`Wh/run`) | Peak / Mean Temp (`C`) | NVML Samples (`Hz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SiliGoedel_V3_Baseline` (`91,080` tok, `805.62 s`) | `328.59 W` | `2.9064 J/tok` | `0.3441 tok/J` | `73.5324 Wh` | `71.0 / 61.4 C` | `8,039` (`9.98 Hz`) |
| `SiliGoedel_V3_1_Schmitt` (`90,583` tok, `802.90 s`) | `319.38 W` | `2.8308 J/tok` | `0.3533 tok/J` | `71.2290 Wh` | `64.0 / 52.8 C` | `8,014` (`9.98 Hz`) |
| `Track2_PCWSC_MaskedLoRA` (`102,157` tok, `793.06 s`) | `327.49 W` | `2.5424 J/tok` | `0.3933 tok/J` | `72.1442 Wh` | `62.0 / 52.7 C` | `7,917` (`9.98 Hz`) |
| `Track2_PCWSC_MaskedLoRA_Schmitt` (`101,565` tok, `794.98 s`) | `326.00 W` | `2.5517 J/tok` | `0.3919 tok/J` | `71.9893 Wh` | `59.0 / 51.8 C` | `7,937` (`9.98 Hz`) |

> [!NOTE]
> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Offline Verification

This study directory carries zero model weights and verifies cleanly on CPU using Python's standard library alone across `-I -B`, `-I -O -B`, and `-I -B -W error`, including `7` fail-closed negative mutant checks (`max_banned = 0`, `max_banned = -1`, invalid hysteresis thresholds, tampered `go_publish_hf`, re-sealed axiom violation, re-sealed cold-reload failure, and re-sealed prompt-token mask leak):

```bash
cd studies/siligoedel-v32b-masked-lora
bash check.sh
```
