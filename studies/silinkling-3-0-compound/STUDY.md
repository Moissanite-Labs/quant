# Ancestry-First Compounding on Quantised Inkling-2-Mini: A Fail-Closed Falsification of `SilInkling-3.0`

Stacking weight-space suppression and runtime loop guards directly onto an existing quantised checkpoint should, if both mechanisms compose cleanly, eliminate re-quantisation drift while carrying forward gains observed on the unquantised base model. We tested that hypothesis directly on [`ahrazzle/SilInkling-2-Mini-FormA`](https://huggingface.co/ahrazzle/SilInkling-2-Mini-FormA) (`5c3f5a3cbc`, a 4-bit Block-Hadamard `A_16` quantisation of `thinkingmachines/Inkling-2-Mini`, with [`ahrazzle/SilInkling-2.0`](https://huggingface.co/ahrazzle/SilInkling-2.0) `@72792978f5` as sibling reference) under a locked preregistration (`SHA-256 = 40167d01368e842eb993270e4b50f7fb4ddb458c8d55d76e1ef18330828ae869`) and strict fail-closed release gates. Every packed expert, dense projection, and MoE router remained byte-identical; only the 48 unquantised BF16 loop-message `down_proj` controllers (`14,155,776` parameters across layers `6..17`) and the single-stream KV-cache runtime controller were touched.

Both interventions failed the full 2048-token non-regression gate against the quantised parent. Because `SilInkling-2-Mini-FormA` already solved `20/20` prompts (`4/4` clean, `16/16` loop-trap) with `0/20` stalls, default-on `Schmitt-PAC` regressed to `18/20` (`-10 pp`) through two premature cutoffs, and loop-controller-only `REM` (`eps = 0.75`)—despite decisive Stage 1 wins over both the parent and matched orthogonal nulls—regressed to `19/20` (`-5 pp`) by inducing a runaway stall on `p12` (`2048` tokens, `+7.65%` total token expansion). The release gate returned `NO-GO`, and no `SilInkling-3.0` checkpoint was published to Hugging Face Hub.

## Lineage and Conservation Constraints

Re-quantising an already-compressed MoE introduces compounding error, and prior sparse-MoE perturbation work showed that touching the 24 MoE routers (`mlp.gate.weight`, `mlp.gate.e_score_correction_bias`) inverts dream-amplification suppression (`+0.87%` to `-1.60%`). The compound harness therefore enforced three hard invariants throughout Stage 0, Stage 1, and Stage 2:

| Component | Parameter Scope | Modification Policy | Verified Baseline SHA-256 (prefix) |
| :--- | :--- | :--- | :--- |
| MoE routers (`layers.0..23`) | 24 router gates + correction biases | Zero diff (untouched) | `8413cbd0a19b9a46` |
| Packed `A_16` experts & dense linears | 3,072 packed experts + 133 dense linears | Zero re-quantisation | `d8e78f259a009d74` |
| Loop-message controllers (`layers.6..17`) | 48 unquantised BF16 `down_proj` tensors (`14.16M` params) | Orthogonalised rank-64 `REM` update (`eps = 0.75`) | `e5809096f48bddeb` -> candidate delta `46dbca20b828bbaa` |

Stage 0 verified the packed checkpoint load (`syndrome_rows_init = 1448`), recorded the exact conservation digests above, and measured parent baseline quality (`WT2 PPL = 8.0434`, `DreamAmp l23/l0 = 6.286531`, `AdvAmp l23/delta = 3.695837`, `concise_12 = 9/12`, `trap8@256 = 2/8`).

## Stage 1: Loop-Controller `REM` Sweep and Matched Nulls

We extracted a rank-64 Hessian-orthogonalised dream basis per loop-controller tensor (`cal_leak_delta = 3.00e-8`) and swept `eps in {0.25, 0.50, 0.75}` alongside two matched 48-tensor random controls at `eps = 0.75`: a Hessian-orthogonalised random subspace (`null_rand_rem_orth`) and an unorthogonalised random subspace (`null_rand_raw`).

| Arm | `WT2 PPL` | `WT2 KLD` | `Concise KLD` | `DreamAmp (l23/l0)` | `DreamRed` | `AdvAmp (l23/delta)` | `AdvAmp Delta` | `concise_12` | `trap8@256` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_baseline` (`SilInkling-2-Mini-FormA`) | `8.0434` | `0.000000` | `0.000000` | `6.286531` | `0.000%` | `3.695837` | `0.00%` | `9/12` | `2/8` |
| `loop_rem` (`eps = 0.25`) | `8.0542` | `0.001149` | `0.012006` | `6.250971` | `+0.566%` | `3.596483` | `-2.69%` | `9/12` | `2/8` |
| `loop_rem` (`eps = 0.50`) | `8.0504` | `0.001302` | `0.009964` | `6.217459` | `+1.099%` | `3.363958` | `-8.98%` | `9/12` | `1/8` |
| **`loop_rem` (`eps = 0.75`, selected)** | **`8.0488`** | **`0.001540`** | **`0.011911`** | **`6.177972`** | **`+1.727%`** | **`3.154424`** | **`-14.65%`** | **`9/12`** | **`3/8`** |
| `null_rand_rem_orth` (`eps = 0.75`) | `8.0496` | `0.001370` | `0.013769` | `6.275415` | `+0.177%` | `3.592679` | `-2.79%` | `9/12` | `3/8` |
| `null_rand_raw` (`eps = 0.75`) | `8.0452` | `0.002640` | `0.021701` | `6.310716` | `-0.385%` | `3.551836` | `-3.90%` | `8/12` | `2/8` |

On Stage 1 metrics alone, `loop_rem(0.75)` looks unambiguously strong: `WT2 KLD = 0.001540` stays nearly an order of magnitude below the `0.010` ceiling, `DreamRed` reaches `+1.727%` (`9.76x` the matched Hessian-orthogonal null's `+0.177%`), `AdvAmp` drops `-14.65%` (`5.25x` the matched orthogonal null's `-2.79%`), and `null_rand_raw` degrades both perplexity stability (`WT2 KLD = 0.002640`) and concise accuracy (`8/12`). Yet notice two subtler warning signs already visible in Stage 1: `null_rand_rem_orth` tied `loop_rem(0.75)` on `trap8@256` (`3/8`), and inner recurrent-core amplification (`dream_core_p3_over_p1`) actually ticked upward under `loop_rem(0.75)` (`0.806358 -> 0.846325`) even as end-to-end `l23/l0` fell.

## Stage 2: Full 2048-Token Evaluation Exposes Both Regressions

Stage 2 evaluated the preregistered 20-prompt suite (`4` clean arithmetic/reasoning controls `s01..s04` plus `16` loop-trap problems `p01..p16`) at `effort = high` and `max_new_tokens = 2048` using exact-unpacked resident BF16 serving (`packed-vs-BF16` parity previously verified at `KL = -1e-8`).

| Stage 2 Arm | Total Acc | Clean Acc | Trap Acc | Stalls | Cutoffs | Clean FPR | Dwell Viol. | Total Tokens | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v2_baseline` (`SilInkling-2-Mini-FormA`) | **`20/20`** | `4/4` | `16/16` | `0/20` | `0` | `0/4` | `0` | `14,001` | Parent reference |
| `v2_schmitt_pac` (stock `theta_high = 0.50`, default-on) | `18/20` | `4/4` | `14/16` | `0/20` | `2` (`p04`, `p12`) | `0/4` | `0` | `12,076` (`-13.75%`) | **Regressed (`-10 pp`)** |
| `v2_loop_rem` (`eps = 0.75`, unguarded, deterministic) | `19/20` | `4/4` | `15/16` | `1/20` (`p12`) | `0` (`shadow=['p12']`) | `0/4` | `0` | `15,072` (`+7.65%`) | **Regressed (`-5 pp`)** |

### Why Default-On `Schmitt-PAC` Regressed (`20/20 -> 18/20`)

On the unquantised base model, stock `Schmitt-PAC` (`theta_low = 0.26`, `theta_high = 0.50`, `ema_alpha = 0.25`, `delta_max = 0.20`, `r = 4`, `dwell_required = 3`, `min_chunks = 192`, formal dwell bound `D_min = ceil((0.50 - 0.26) / 0.20) = 2`) saved trajectories that genuinely stalled past `2048` tokens. On `SilInkling-2-Mini-FormA`, however, the model converged cleanly on all 20 prompts without stalling (`max_len = 1,889` on `p15`). Two hard trap prompts (`p04` and `p12`) crossed `theta_high = 0.50` briefly while still making slow productive progress (`peak_hazard = 0.5077` on `p04`, cut at token `538`, answering `8` instead of `12`; `peak_hazard = 0.5126` on `p12`, cut at token `798`, answering `1` instead of `30`). Clean controls remained untouched (`4/4` correct, `0/4` false cutoffs, `0` dwell violations), and replay chatter ablation confirmed `-50.0%` flips versus `single_high` (`1` vs `2`) and `-96.55%` versus `single_mid` (`1` vs `29`).

### Why `loop-REM(0.75)` Regressed (`20/20 -> 19/20`) Despite Stage 1 Wins

Suppressing the outer `down_proj` dream modes shortened several medium-length traps (`p07`: `420 -> 216`, `p13`: `1354 -> 1124`, `p15`: `1889 -> 1637`) and kept `p04` below the hazard threshold (`peak_hazard = 0.4516`, solved in `982` tokens). On three longer multi-step reasoning traps, however, the update stretched the thinking chain dramatically:

- `p02`: `375 -> 1,049` tokens (`+179.7%`, still correct);
- `p16`: `1,617 -> 2,042` tokens (`+26.3%`, finished 6 tokens before the `2048` cap, still correct);
- `p12`: `1,608 -> 2,048` tokens (**stalled** at the token limit, wrong answer `12` vs `30`, `peak_hazard = 0.7353`).

Two methodological details deserve explicit disclosure. First, `v2_baseline` and `v2_schmitt_pac` executed on an earlier batched MoE scatter path using `index_add_` (where floating-point atomic accumulation order can vary slightly across batches), whereas `v2_loop_rem` executed on the refactored hoisted `index_copy_` scatter-sum that is bit-exact deterministic; in every failed case (`p04`/`p12` premature cutoffs in `v2_schmitt_pac` and `p12` max-token stall in `v2_loop_rem`), the direct failure mechanism is recorded in the per-prompt receipt. Second, on `v2_loop_rem`, the shadow `Schmitt-PAC` monitor latched exclusively on `['p12']`—`1/1` stall precision and `1/1` recall with `0/4` clean FPR, `0` dwell violations, `-85.71%` fewer flips than `single_high` (`1` vs `7`), and `-97.67%` fewer than `single_mid` (`1` vs `43`). That confirms the controller's value strictly as an opt-in runaway-loop safety guard when a deployment actually exhibits stalling, not as an uncalibrated default-on wrapper around a parent that already finishes `20/20`.

## Fail-Closed Gate Verdict

Running the preregistered gate evaluator (`python/verify_silinkling3_receipts.py`) over the five sealed stage receipts yields:

- **Gate A (retain 48-tensor loop-controller `REM` weights):** `False` (`kld_ok = True`, `clean_ok = True`, `beats_parent_and_null = True`, **`total_non_regression_ok = False`** due to `19/20 < 20/20`).
- **Gate B (publish `SilInkling-3.0`):** `False` (`total_ok = False`, `measurable_gain = False` on the fallback arm `18/20 < 20/20`).
- **Final Ship Verdict:** **`NO-GO`** (`hf_publish_action = HELD_FAIL_CLOSED`).

The central takeaway is sharper than a naive negative result: short-horizon proxy gains (`WT2 KLD = 0.001540`, `9.76x` null-beating `DreamRed`, `5.25x` null-beating `AdvAmp`, and `+1/8` on 256-token traps) do not automatically carry through to 2048-token multi-step reasoning on an already-strong quantised parent, because damping the loop-message `down_proj` subspace can raise internal core pass ratio (`0.8064 -> 0.8463`) and elongate difficult reasoning trajectories until one hits the horizon.

## Reproduction and Offline Verification

All sealed receipts, the locked preregistration, the full PyTorch harness, and the zero-dependency offline verifier live in this directory (with zero binary weight files committed):

```bash
cd studies/silinkling-3-0-compound
bash check.sh
```

`check.sh` verifies zero bare `assert` statements and valid Python syntax across `python/*.py`, checks `SHA256SUMS`, runs the independent stdlib verifier (`python/verify_silinkling3_receipts.py`) and the 7-mutant tamper/AST/gate suite (`python/test_mutants.py`) across `-I -B`, `-I -O -B`, and `-I -B -W error` for byte-identical output, and confirms a bytecode-free, weight-free tree.
