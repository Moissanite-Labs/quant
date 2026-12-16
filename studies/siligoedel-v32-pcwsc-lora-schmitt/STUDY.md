# SiliGoedel-V3.2 Track 2 Study: PC-WSC+DRQ, Multi-Corpus LoRA, and Fail-Closed Surrogate-Oracle Dissociation

This study completes the full single-pass evaluation of the Track 2 weight-space upgrade for the 27-billion-parameter Lean 4 theorem prover `PrincetonPLI/Goedel-Prover-V3` (`rev a3c768ef80fa584bee63777bc68eecaf6c0858ca`), tested directly against our live published releases [`ahrazzle/SiliGoedel-V3`](https://huggingface.co/ahrazzle/SiliGoedel-V3) (`rev ef8dafdd2f8dc7b6ce12b1b98b99c26da94f708c`) and [`ahrazzle/SiliGoedel-V3.1`](https://huggingface.co/ahrazzle/SiliGoedel-V3.1) (`rev 020dcc236658bccea66688d305d66fcbd333c849`). The candidate pipeline pairs preconditioned weight-space lattice quantisation and discrete refinement (PC-WSC+DRQ, which aligns weight matrices using second-order Hessian curvature before packing into `D4` and `E8` lattices and flips discrete lattice cells when a local loss check improves) with a rank-16 `K = 1` BF16 LoRA recovery sidecar trained on a mixture of `NuminaMath-LEAN` and Pure-`Init` Lean 4 chunks, followed by the exact-integer Schmitt proof-loop stabiliser (a two-threshold hysteresis automaton that penalises repeating periodic suffix cycles without touching non-looping trajectories).

The release gate failed closed at `NO_GO`, so `ahrazzle/SiliGoedel-V3.2` was held back from Hugging Face and its temporary private staging repository was deleted. Every surrogate metric improved by a wide margin: zero-shot `NuminaMath-LEAN` top-64 KL divergence against the BF16 teacher dropped by a factor of `5.04x` (`0.387614 -> 0.076899`), post-LoRA KL divergence dropped by `2.38x` (`0.154938 -> 0.065060`), and held-out negative log-likelihood beat the unquantised BF16 teacher on both `NuminaMath-LEAN` (`1.0111` vs `1.0359`) and Pure-`Init` (`0.9206` vs `0.9345`). When graded offline on `80` held-out Pure-`Init` theorems (`k = 4`, `320` attempts per arm) using `lean 4.36.0` and `leanchecker --fresh` with strict `[]` axioms, live proving accuracy dropped from `Pass@1 = 8/80` and `Pass@4 = 20/80` (`30/320` verified attempts) in `SiliGoedel-V3.1` down to `Pass@1 = 3/80` and `Pass@4 = 15/80` (`23/320` verified attempts). Forensic inspection of the candidate outputs isolates the exact cause to unmasked token-level distillation over raw file-context prefixes in the Pure-`Init` calibration chunks, while the same run independently replicated the Schmitt proof-loop stabiliser on a separate weight checkpoint, cutting compiler-rejected tactic loops by `42.86%` (`14 -> 8`) with zero false positives across all `23` verified proofs.

## Resolving the Prefill OOM on `NVIDIA A100-SXM4-80GB`

The previous Track 2 build attempt ran out of GPU memory during the first batched evaluation pass (`73.40 GiB` allocated on a `79.25 GiB` A100) because the forward pass kept linear-attention states, convolutional buffers, and gated-MLP intermediates alive inside one Python stack frame across `eval_bs = 40` sequences up to `1,726` prompt tokens long. Separating token mixing (`_layer_tok_mix`) from the gated MLP (`_layer_mlp`), micro-batching multi-token prefill in chunks of `16` sequences (`prefill_chunk_bs = 16`) under `no_grad`, and applying in-place SiLU gating cut peak decode VRAM to `64.922 GiB` (`14.328 GiB` free headroom) while keeping full `eval_bs = 40` throughput during autoregressive token generation (`seq_len = 1`). Both Track 2 arms (`Arm_T2_LoRA_Schmitt` and the coupled ablation `Arm_T2_LoRA`) plus bit-exact cold subprocess reload verification completed in one `a100-large` cloud run (`4,221 s` running; `$2.93` total cloud spend across the run and a `4 s` cancelled setup launch, within the `$3.50` cap).

## Head-to-Head `leanchecker --fresh` Results

All `1,280` candidates across the four coupled-RNG arms (`k = 0` greedy `T = 0.0`, `k = 1..3` sampled `T = 0.6, top_p = 0.95`, `max_new_tokens = 384`, `seed = 42`) and all `p1..p6` canonical prompts were verified offline under `lean 4.36.0` and `leanchecker --fresh` (`axiom_mode = pure_init`, `[]` axioms permitted, `allow_shaped_partial = false`, `0` axiom violations across every arm).

| Arm (`test_eval_80`, `k = 4`, `leanchecker --fresh`) | `Pass@1` | `Pass@4` | Verified Attempts | Rejected Tactic Loops | Truncated Rejections | Mean Gen Tokens | `p1..p6` | Release Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ahrazzle/SiliGoedel-V3` (`Arm_V3_Base`) | `8 / 80` (`10.00%`) | `20 / 80` (`25.00%`) | `30 / 320` | `21 / 320` | `189 / 320` | `284.62` | `3 / 6` | Live baseline |
| `ahrazzle/SiliGoedel-V3.1` (`Arm_T1_V3_Schmitt`) | `8 / 80` (`10.00%`) | `20 / 80` (`25.00%`) | `30 / 320` | `15 / 320` (`-28.57%`) | `185 / 320` | `283.07` | `3 / 6` | Live anchor |
| `Track 2 PC-WSC+DRQ + K=1 LoRA` (`Arm_T2_LoRA`) | `3 / 80` (`3.75%`) | `15 / 80` (`18.75%`) | `23 / 320` | `14 / 320` | `216 / 320` | `316.73` | `3 / 6` | `NO_GO` |
| `Track 2 + Schmitt` (`Arm_T2_LoRA_Schmitt`) | `3 / 80` (`3.75%`) | `15 / 80` (`18.75%`) | `23 / 320` | `8 / 320` (`-42.86%`) | `210 / 320` | `312.92` | `3 / 6` | `NO_GO` |

Against `SiliGoedel-V3.1`, Track 2 gained `1` greedy theorem (`2acdcb30d0c2c3ba`) and lost `6` (`Pass@1` delta `-5`, exact two-sided McNemar `p = 0.125`), and at `k = 4` gained `4` theorems while losing `9` (`Pass@4` delta `-5`, exact two-sided McNemar `p = 0.2668457`). Every non-oracle release requirement passed: `siligoedel_v3_2.slqw` verified at `7.9215 GiB` (`6.7002 GiB` GPU payload, `1.2211 GiB` CPU embedding payload, `2.5299 bpw`, `0.0` maximum lattice round-trip error), cold subprocess reload reproduced exact float32 probe logits (`delta_max_abs = 0.0`, `logits_sha256 = 886117b672bbd75f...`), `Pass@4 > Pass@1` held without diversity collapse, and `0` axiom violations occurred. Because the live `leanchecker --fresh` gate requires strictly beating `SiliGoedel-V3.1`, the candidate failed closed.

## Surrogate-Oracle Dissociation and Exact Root Cause

| Metric (Held-Out Splits, A100 Streamed BF16 Reference) | BF16 Teacher | `SiliGoedel-V3` (`V3` / `V3.1`) | Track 2 Zero-Shot (`PC-WSC+DRQ`) | Track 2 + Multi-Corpus `K=1` LoRA |
| :--- | :---: | :---: | :---: | :---: |
| `NuminaMath-LEAN` Eval NLL (`32` chunks, `16,384` tok) | `1.035945` | `1.0598` | `1.065899` (`+0.0300`) | `1.011116` (`-0.0248` vs BF16) |
| `NuminaMath-LEAN` Eval Top-64 KL Divergence | `0.0` | `0.154938` (`0.387614` ZS) | `0.076899` (`5.04x` cut vs V3 ZS) | `0.065060` (`2.38x` cut vs V3 LoRA) |
| Pure-`Init` `test_ppl_96` NLL (`240` chunks, `122,880` tok) | `0.934498` | `1.0432` | `0.949718` (`+0.0152`) | `0.920573` (`-0.0139` vs BF16) |
| Pure-`Init` `test_ppl_96` Top-64 KL Divergence | `0.0` | `N/A` | `0.070310` | `0.058289` |

Comparing the verifier error-code distributions and generated texts between `Arm_V3_Base` and `Arm_T2_LoRA` explains why lower NLL and KL divergence produced fewer compiling proofs:

| Diagnostic Count (`320` attempts) | `Arm_V3_Base` (`V3`) | `Arm_T2_LoRA` | Delta (`V3 -> Track 2`) |
| :--- | :---: | :---: | :---: |
| Outputs containing `\ndef ` or `\nprivate ` | `191 / 320` (`59.7%`) | `253 / 320` (`79.1%`) | `+62` (`+19.4 pp`) |
| `ERR_BANNED_SECONDARY_DECL` | `11` | `22` | `+11` (`2.0x`) |
| `ERR_STATEMENT_TAMPERED` (no matching target header) | `154` | `186` | `+32` |
| Truncated at `384`-token generation cap | `190 / 320` | `216 / 320` | `+26` |
| `ERR_LEAN_TYPECHECK` | `93` | `68` | `-25` |
| `ERR_LEAN_SYNTAX` | `28` | `19` | `-9` |

In `siligoedel_v32_core.py`, `build_pure_init_token_chunks` packed the `32` Pure-`Init` calibration chunks as raw concatenated file context followed by the theorem and proof (`f"{ctx}\n\n{sig} := by\n{body}\n"`), and `train_k1_lora_multicorpus` applied unmasked token-level KL distillation across every token in those chunks. Because the prompt context (`namespace ...`, `def ...`, `abbrev ...`, and `-- [... truncated earlier proofs ...]`) dominates chunk token volume, the rank-16 adapter earned large NLL gains on `test_ppl_96` (`1.0432 -> 0.9206`, beating the BF16 teacher) by memorising and predicting those file-header prefixes. At evaluation time, `test_eval_80` already supplies the context inside the user prompt and asks the assistant for only the target `theorem` block within `384` tokens. The adapted model began re-echoing the prompt definitions verbatim inside the assistant turn: on `nat_le_add_right_af` (`2b1896f6f2d0a03e`, where `V3` passed in `71` tokens) and `zIntIsZero_spec` (`e98c63dacbe5e940`, where `V3` passed in `102` tokens), Track 2 spent all `384` tokens copying prompt `def` blocks and truncated before reaching the theorem statement (`ERR_STATEMENT_TAMPERED`); on `rep_of_pair_eq` (`de66474040b24395`, where `V3` passed in `74` tokens), Track 2 emitted the exact same valid three-line proof (`subst hp; subst hn; exact h`) but prepended three re-copied `def` declarations, triggering `ERR_BANNED_SECONDARY_DECL`.

By contrast, `ERR_LEAN_TYPECHECK` fell (`93 -> 68`), `ERR_LEAN_SYNTAX` fell (`28 -> 19`), and the context-free `p1..p6` suite held at `3/6` across both zero-shot `PC-WSC+DRQ` and post-LoRA Track 2 (trading `p2_mul_add_distrib` for `p5_bool_demorgan`). The base `PC-WSC+DRQ` weights (`130` DRQ rounds, `265,764` flips, `5.04x` lower zero-shot KL divergence) did not fail on Lean typing; the regression entered through unmasked prefix loss in the multi-corpus LoRA step. The concrete hypothesis for a subsequent iteration is to retain `PC-WSC+DRQ` and restrict LoRA KL distillation loss strictly to chat-formatted assistant proof tokens, or to evaluate zero-shot `PC-WSC+DRQ` paired with `NuminaMath-LEAN`-only recovery directly under `leanchecker --fresh`.

## Independent Replication of the Schmitt Proof-Loop Stabiliser

Running `Arm_T2_LoRA` and `Arm_T2_LoRA_Schmitt` under coupled per-sequence RNG provides an out-of-checkpoint test of the calibrated Schmitt Proof-Loop Stabiliser (`theta_low = 4, theta_high = 8, v_max = 32, step_up = 2, step_down = 1, min_period = 3, max_period = 64, min_match = 12, require_full_period = true, penalty = 10.0, max_banned = 4`, with explicit `max_banned >= 1` validation). On this completely distinct `.slqw v4` checkpoint, the stabiliser cut compiler-rejected tactic loops from `14` to `8` (`-42.86%` relative, `-61.90%` relative to `V3`'s `21`), reduced `384`-token truncations (`216 -> 210`), and eliminated `1,218` wasted loop tokens (`101,352 -> 100,134`). Every one of the `12` intervened trajectories (`16` latches, `93` token steps) was a `384`-token truncated loop in `Arm_T2_LoRA` (for example `crossSumSq_example` dropped from `384` to `84` and `85` tokens, `nat_mul_cross_both_pos` dropped from `384` to `154`, and `d_of_lt` dropped from `384` to `178`). Zero of the `23` verified proofs experienced a latch (`0/23` false positives), `Pass@1` (`3/80`), `Pass@4` (`15/80`), and `p1..p6` (`3/6`, bit-exact strings) remained untouched, and wall time stayed flat (`785.69 s` vs `787.64 s`).

## Energy and Power Telemetry (Uncontrolled Board-Only)

All four A100 `test_eval_80` arms logged GPU board power, temperature, and clock-throttle flags live at `~10 Hz` via `pynvml` (`0` polling errors, `throttle_mask_hex = 0x0000000000000004`, status `UNCONTROLLED_CLOUD_BOARD_ONLY_NOT_CLAIMED`).

| Arm (`NVIDIA A100-SXM4-80GB`, `320` candidates) | Avg Power (`W`) | Energy / Token (`J/tok`) | Efficiency (`tok/J`) | Run Energy (`Wh/run`) | Peak / Mean Temp (`C`) | NVML Samples (`Hz`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SiliGoedel_V3_Baseline` (`91,080` tok, `805.62 s`) | `328.59 W` | `2.9064 J/tok` | `0.3441 tok/J` | `73.5324 Wh` | `71.0 / 61.4 C` | `8,039` (`9.98 Hz`) |
| `SiliGoedel_V3_1_Schmitt` (`90,583` tok, `802.90 s`) | `319.38 W` | `2.8308 J/tok` | `0.3533 tok/J` | `71.2290 Wh` | `64.0 / 52.8 C` | `8,014` (`9.98 Hz`) |
| `Track2_PCWSC_LoRA` (`101,352` tok, `785.69 s`) | `327.77 W` | `2.5409 J/tok` | `0.3936 tok/J` | `71.5350 Wh` | `67.0 / 60.7 C` | `7,849` (`9.99 Hz`) |
| `Track2_PCWSC_LoRA_Schmitt` (`100,134` tok, `787.64 s`) | `327.47 W` | `2.5758 J/tok` | `0.3882 tok/J` | `71.6457 Wh` | `67.0 / 60.2 C` | `7,870` (`9.99 Hz`) |

> [!NOTE]
> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## Offline Verification

This study directory contains no model weights and verifies cleanly on CPU using Python's standard library alone across `-I -B`, `-I -O -B`, and `-I -B -W error`, including `6` fail-closed negative mutant checks (`max_banned = 0`, `max_banned = -1`, invalid hysteresis thresholds, tampered `go_publish_hf`, re-sealed axiom violation, and re-sealed cold-reload failure):

```bash
cd studies/siligoedel-v32-pcwsc-lora-schmitt
bash check.sh
```
