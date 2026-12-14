# Selective Token-Mixing Precision and Spherical Quantisation-Rescue on a 27B Hybrid Formal-Proof Model

Quantising all 400 linear projections of a 27B hybrid GatedDeltaNet + full-attention theorem prover (`ahrazzle/SiliGoedel-V3.2`) with `Joint1b x 4/6` NVFP4 (`5.5625 bpw`) barely moves held-out WikiText-2 perplexity (`8.4030 -> 8.5983`, `+0.195`), yet live autoregressive Lean `4.36.0` proving (`leanchecker --fresh []`, zero axioms) drops from `29/80` (`36.25%`) to `19/80` (`23.75%`). A small single-step logit perturbation compounds into early trajectory divergence (`mean_first_mismatch_pos = 10.44` tokens) and elevated statement tampering (`37` vs `29`), where a single wrong token inside a formal tactic script invalidates the rest of the proof.

This study tests two competing mechanical hypotheses on an NVIDIA H200 under identical greedy decoding, zero-overlap splits (`dev/test/cal = [0, 0, 0]`), and fail-closed Lean `4.36.0` + `leanchecker --fresh []` grading (`9` arms x `80` held-out theorems = `720` formally verified proofs, `0` axiom violations):

1. **Selective state-mixing precision (`Arm B`, `Arm C`, `Arm D`, `Arm D_alt`, `Arm S`):** whether the autoregressive proof cliff lives exclusively inside the `48` recurrent GatedDeltaNet layers (`Arm C`: quantise `192` MLP + `64` full-attention matrices, keep only `144` GDN matrices in exact BF16), or across *all* `208` token-mixing projections (`Arm B`: quantise only the `192` memoryless dense MLP matrices, keep all `144` GDN + `64` full-attention matrices in exact BF16), and how each interacts with a `24`-byte zero-float causal controller (`Hone-X 24B`) at a `5%` escalation budget.
2. **Zero-BF16 spherical quantisation-rescue (`Arm E` vs `Arm E_null`):** whether a `320.25 KiB` (`327,936 B`) int8 per-layer contrastive residual bank extracted on `16` disjoint calibration sequences — applied via norm-preserving spherical secant steering exclusively on `Hone-X 24B`-flagged low-margin tokens (`10%` budget, zero BF16 weights at inference) — can recover formal proving on fully quantised `All-400` weights above both unsteered `Arm A` and a matched-norm Haar-random orthogonal steering null (`Arm E_null`).

## Preregistered Decision Gates and Honest Verdicts

Three gates were fixed before running on GPU. Two failed and one passed:

| Gate | Criterion | Observed Result | Verdict |
| --- | --- | --- | --- |
| **Gate 1 (Standalone Recurrent-GDN Cliff)** | Standalone `Arm B` or `Arm C` reaches `>= 25/80` (`>= 86.2%` of BF16) with `mean_first_mismatch_pos >= 3x` `Arm A` (`>= 31.32`). | `Arm C` stayed flat at `19/80` (`mfd = 10.16`, `0.973x`); `Arm B` reached `23/80` (`mfd = 19.77`, `1.894x`). | **FAIL** |
| **Gate 2 (Zero-BF16 Spherical Rescue)** | `Arm E` (`320.25 KiB` int8 bank, zero BF16 weights) beats both `Arm A` (`19/80`) and matched orthogonal null `Arm E_null` by `>= +3` theorems. | `Arm E = 21/80` beats `Arm E_null = 18/80` by `+3`, but beats `Arm A = 19/80` by `+2` (one theorem short of `+3`-over-both). | **FAIL** |
| **Gate 3 (Export & Public Release Eligibility)** | Standalone `>= 25/80` (and `>= Arm S`) OR `Hone-X 24B 5%` `>= 27/80` (`>= 93.1%` of BF16) at `>= 1.6x` 400-linear compression. | **`Arm D` (`MLP-Only + Hone-X 24B 5%`) = `27/80` (`93.1%` of BF16, McNemar `p = 0.7266`)** at **`1.8481x`** 400-linear compression (`8.65776 bpw`); `Arm B` (`23/80`) also beats stock `Arm S` (`21/80`). | **PASS** |

Because **Gate 1** failed on `Arm C`, the narrow "GDN-only" explanation is falsified: quantising the `16` full-attention layers (`64` Q/K/V/O matrices) is sufficient on its own to keep standalone Pass@1 pinned at `19/80` (McNemar vs BF16 `p = 0.00635`) and to cap `Hone-X 24B 5%` (`Arm D_alt`) at `20/80`. By contrast, preserving *all* `208` token-mixing matrices (`48` GDN + `16` full attention) in BF16 gives causal escalation an uncorrupted recurrent and KV state to act upon, producing a `+7`-theorem separation (`27/80` vs `20/80`) at the same `5%` escalation budget. Because **Gate 2** missed its `+3`-over-both threshold by one theorem, spherical steering vectors are omitted from the published checkpoint.

## Architectural Parameter and Packed Footprint Accounting

The text backbone of `PrincetonPLI/Goedel-Prover-V3` (`a3c768ef80fa584bee63777bc68eecaf6c0858ca`, `333` vision tensors stripped; `192` sleep-consolidated LoRA adapters merged for `SiliGoedel-V3.2` lineage `06726556b10be7b54156deba9d700dd6eeca2134`) contains `64` transformer layers (`48` GatedDeltaNet linear-attention layers + `16` full-attention layers) and exactly `400` linear backbone matrices (`24,326,963,200` parameters; `48,653,926,400 B` in BF16; `53,797,287,936 B` total text checkpoint including `5,143,361,536 B` of embeddings, `lm_head`, norms, and GDN conv/decay parameters):

| Parameter Group | Matrices | Parameters | Share of 400 Linear | `Arm A` (`all_400`) | `Arm C` (`mlp_and_attn`) | `Arm B / S / D` (`mlp_only`) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `dense_mlp_mat` (`gate/up/down_proj`) | `192` | `17,112,760,320` | `70.34%` | `Joint1b x 4/6` (`11.90 GB`) | `Joint1b x 4/6` (`11.90 GB`) | `Joint1b x 4/6` (`11.90 GB`) |
| `gdn_linear_attn_mat` (`48` GDN layers) | `144` | `5,536,481,280` | `22.76%` | `Joint1b x 4/6` (`3.85 GB`) | **BF16 (`11.07 GB`)** | **BF16 (`11.07 GB`)** |
| `full_attn_qo_mat` (`16` Attn Q/O) | `32` | `1,509,949,440` | `6.21%` | `Joint1b x 4/6` (`1.05 GB`) | `Joint1b x 4/6` (`1.05 GB`) | **BF16 (`3.02 GB`)** |
| `full_attn_kv_mat` (`16` Attn K/V) | `32` | `167,772,160` | `0.69%` | `Joint1b x 4/6` (`0.12 GB`) | `Joint1b x 4/6` (`0.12 GB`) | **BF16 (`0.34 GB`)** |
| **400-Linear Total** | **`400`** | **`24,326,963,200`** | **`100.00%`** | **`16,914,844,800 B` (`5.5625 bpw`, `2.8764x`)** | **`24,138,221,568 B` (`7.93793 bpw`, `2.0156x`)** | **`26,327,123,456 B` (`8.65776 bpw`, `1.8481x`)** |
| **Full Text Checkpoint** | **`851` tensors** | — | — | **`22,058,206,336 B` (`2.4389x`)** | **`29,281,583,104 B` (`1.8372x`)** | **`31,470,484,992 B` (`1.7095x`)** |

Across all `192` quantised MLP matrices in `Arm B` (`mlp_only`), `Joint1b x 4/6` achieves **`22.2619 dB`** weighted SQNR (`rel_rmse = 0.077074`, `bypass_frac = 0.41975`, `sel4_frac = 0.39710`), matching `Arm A` (`22.2624 dB`) and `Arm C` (`22.2620 dB`).

## Complete 9-Arm Live Lean 4.36.0, Trajectory, WT2, and 10 Hz NVML Results

All `9` arms ran sequentially on a single NVIDIA H200 (`139.803 GiB` VRAM, driver `595.112.13`) with `max_new_tokens = 384`, deterministic greedy decoding, zero teacher peeking (`zero_peeking_verified = True` on all `9/9` arms), `0` NaN/Inf events, and `0` Lean axiom violations across all `720` graded proofs:

| Arm | Scope & Policy | 400-Lin bpw (Comp) | WT2 PPL (`64x512`) | Lean 4.36.0 Pass@1 (Wilson 95% CI) | `ERR_TAMP` / Loops | `mean_first_diff` / `tokMatch` | Esc Rate (Changed) | NVML Avg / Peak W (`10 Hz`) | Energy J/tok (tok/J, Wh) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **`Arm 0`** | `V3.2` Sleep BF16 | `16.0000` (`1.0000x`) | `8.4030` | **`29/80` (`36.25%`)** `[0.2657, 0.4719]` | `29` / `1` | ref / ref | `0.00%` (`0`) | `511.0` / `676.5 W` | `2.4917` (`0.4013`, `15.65 Wh`) |
| **`Arm D`** | **`MLP-Only` + `Hone-X 24B 5%`** | **`8.6578` (`1.8481x`)** | `8.5116`* | **`27/80` (`33.75%`)** `[0.2435, 0.4464]` | **`29` / `0`** | **`32.81` / `13.16%`** | `4.79%` (`394`) | `343.9` / `840.3 W` | `4.2356` (`0.2361`, `26.81 Wh`) |
| **`Arm B`** | `MLP-Only` (`208` BF16), `0%` esc | `8.6578` (`1.8481x`) | `8.5116` | **`23/80` (`28.75%`)** `[0.1999, 0.3946]` | `35` / `0` | `19.77` / `8.17%` | `0.00%` (`0`) | `509.7` / `690.4 W` | `2.5082` (`0.3987`, `15.95 Wh`) |
| **`Arm S`** | Stock `MLP-Only` (`0` LoRA), `0%` esc | `8.6578` (`1.8481x`) | `8.5394` | `21/80` (`26.25%`) `[0.1786, 0.3682]` | `31` / `2` | `13.30` / `6.26%` | `0.00%` (`0`) | `519.8` / `678.1 W` | `2.6115` (`0.3829`, `15.88 Wh`) |
| **`Arm E`** | `All-400` + `320 KiB` Spherical `10%` | `5.5625` (`2.8764x`) | `8.5983`* | `21/80` (`26.25%`) `[0.1786, 0.3682]` | `35` / `0` | `9.79` / `4.84%` | `9.95%` (`237`) | `379.6` / `670.9 W` | `4.3867` (`0.2280`, `25.46 Wh`) |
| **`Arm D_alt`** | `MLP+Attn` + `Hone-X 24B 5%` | `7.9379` (`2.0156x`) | `8.5216`* | `20/80` (`25.00%`) `[0.1681, 0.3548]` | `30` / `2` | `23.73` / `9.47%` | `4.93%` (`413`) | `352.6` / `670.4 W` | `4.4524` (`0.2246`, `26.84 Wh`) |
| **`Arm C`** | `MLP+Attn` (`144` GDN BF16), `0%` esc | `7.9379` (`2.0156x`) | `8.5216` | `19/80` (`23.75%`) `[0.1576, 0.3414]` | `35` / `0` | `10.16` / `4.98%` | `0.00%` (`0`) | `509.8` / `681.4 W` | `2.4723` (`0.4045`, `16.03 Wh`) |
| **`Arm A`** | `All-400` (`0` BF16 lin), `0%` esc | `5.5625` (`2.8764x`) | `8.5983` | `19/80` (`23.75%`) `[0.1576, 0.3414]` | `37` / `0` | `10.44` / `4.90%` | `0.00%` (`0`) | `515.9` / `678.7 W` | `2.6131` (`0.3827`, `15.83 Wh`) |
| **`Arm E_null`** | `All-400` + Orth Random Null `10%` | `5.5625` (`2.8764x`) | `8.5983`* | `18/80` (`22.50%`) `[0.1473, 0.3279]` | `40` / `0` | `9.64` / `4.96%` | `9.92%` (`117`) | `374.9` / `671.1 W` | `4.2186` (`0.2370`, `26.16 Wh`) |

*\*`Arm D`, `Arm D_alt`, `Arm E`, and `Arm E_null` inherit their underlying static weights' WikiText-2 perplexity (`Arm B`, `Arm C`, and `Arm A` respectively).*

> **Energy Measurement & Physical Floor Disclaimer:** Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). Board-level GPU power is sampled via NVML `nvmlDeviceGetPowerUsage` at `10 Hz` (trapezoidal integration over wall time) and excludes host CPU, DRAM, NIC, storage, and datacenter PUE overhead. Board-rail GPU energy per token sits orders of magnitude above the Landauer physical erasure floor (`k_B T ln 2 ~= 2.87e-21 J/bit` at `300 K`) because CMOS capacitance switching, HBM/SRAM data movement, and static leakage dominate real silicon dissipation. Every arm is tagged `UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK`.

## Exact Paired Statistics (11 Preregistered McNemar + Holm-Bonferroni Comparisons)

All `11` paired exact two-sided McNemar tests and step-down Holm-Bonferroni corrections are recomputed in exact `fractions.Fraction` arithmetic directly from the per-arm verified `pass1_record_ids`:

| Comparison | `a_only` | `b_only` | Net Delta | Exact Two-Sided `p` | Holm-Bonferroni `p` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Arm C` (`MLP+Attn`) vs `Arm 0` (`BF16`) | `1` | `11` | `-10` | `0.00634766` | `0.06982426` |
| `Arm B` (`MLP-Only`) vs `Arm 0` (`BF16`) | `3` | `9` | `-6` | `0.14599609` | `1.0` |
| `Arm D` (`MLP-Only + Hone-X 5%`) vs `Arm B` | `5` | `1` | `+4` | `0.21875000` | `1.0` |
| `Arm B` (`MLP-Only`) vs `Arm C` (`MLP+Attn`) | `6` | `2` | `+4` | `0.28906250` | `1.0` |
| `Arm B` (`MLP-Only`) vs `Arm A` (`All-400`) | `7` | `3` | `+4` | `0.34375000` | `1.0` |
| `Arm E` (`Spherical 10%`) vs `Arm E_null` (`Random Orth 10%`) | `5` | `2` | `+3` | `0.45312500` | `1.0` |
| `Arm B` (`MLP-Only`) vs `Arm S` (`Stock MLP-Only`) | `4` | `2` | `+2` | `0.68750000` | `1.0` |
| `Arm E` (`Spherical 10%`) vs `Arm A` (`All-400`) | `4` | `2` | `+2` | `0.68750000` | `1.0` |
| `Arm D` (`MLP-Only + Hone-X 5%`) vs `Arm 0` (`BF16`) | `3` | `5` | `-2` | `0.72656250` | `1.0` |
| `Arm C` (`MLP+Attn`) vs `Arm A` (`All-400`) | `4` | `4` | `0` | `1.00000000` | `1.0` |
| `Arm D_alt` (`MLP+Attn + Hone-X 5%`) vs `Arm C` | `3` | `2` | `+1` | `1.00000000` | `1.0` |

With `n = 80` theorems, individual pairwise contrasts remain underpowered after `m = 11` multiplicity correction; what separates the configurations cleanly is the joint convergence across Pass@1, exact `mean_first_mismatch_pos`, `ERR_STATEMENT_TAMPERED`, teacher-forced flip rate, and `Hone-X 24B` escalation lift.

## Teacher-Forced Diagnostics and Spherical Calibration Details

On `4,208` gold proof tokens from `Arm 0`'s verified trajectories:

- **`Arm B` (`MLP-Only`)** cuts top-1 token flips against BF16 to **`1.616%`** (`68 / 4,208`), with negative logit-margin AUROC **`0.984395`** (`mean_gold_proof_nll = 0.182292` vs BF16 `0.181726`). At `5%` target escalation, `Hone-X 24B` flags `2.519%` (`106` tokens) and catches `55.88%` (`38/68`) of flips (`22.18x` precision lift); at `10%`, it flags `6.797%` (`286` tokens) and catches `91.18%` (`62/68`, `13.42x` lift).
- **`Arm C` (`MLP+Attn`)** raises top-1 flips to **`1.901%`** (`80 / 4,208`, `AUROC = 0.981220`, `mean_gold_proof_nll = 0.184494`), showing higher distortion concentrated precisely on the attention layers that route cross-token theorem context.
- **Spherical quantisation-rescue calibration (`16` disjoint dev sequences, `256` proof tokens):** the per-layer int8 contrastive residual bank occupies exactly `64 x (5120 + 4) = 327,936 B` (`320.25 KiB`, safetensors file `328,088 B`; mean int8 cosine fidelity `0.998681`), while the deterministic matched orthogonal null bank satisfies `max_abs_cosine_to_rescue = 0.000314`. Over `alpha in {0.005, 0.01, 0.03, 0.06, 0.10}`, `alpha = 0.005` minimised dev low-margin NLL (`0.650829` vs baseline `0.643538`), already signalling that a single layer-mean vector cannot beat zero-alpha teacher-forced NLL on every low-margin token even though live decoding moved `+3` over matched orthogonal null (`21/80` vs `18/80`).

## Cold-Subprocess Reload Verification and Published Artifact

Because **Gate 3** passed on `mlp_only`, the `192`-MLP `Joint1b x 4/6` + `208`-BF16 token-mixing checkpoint was exported to `8` packed safetensors shards (`<= 4.5 GB/shard`, exact `31,470,484,992 B` total tensor payload), memory-zeroed (`torch.cuda.memory_allocated() == 0`), and verified in an isolated `python3 -I -B` subprocess (`cold_verify_v33_gdn.py`) before any Hub write:

- **Published checkpoint:** [`ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4`](https://huggingface.co/ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4) (public, Apache-2.0, `config_parsed = True`, `8/8` shards Hub LFS SHA-256 exact; commit OID recorded in `receipts/publish_receipt.json`).
- **Shard & BF16 integrity:** `8` `.safetensors` shards (max `4.4975 GB`), `1,152` packed MLP buffers (`192 x 6`), `208/208` preserved GDN + Full-Attention BF16 SHA-256 hashes exact, `26,327,123,456 B` 400-linear payload (`8.65776 bpw`, `1.8481x`), `31,470,484,992 B` full checkpoint (`1.7095x`).
- **Cold-reload parity:** held-out WikiText-2 PPL `8.511642` (`|diff| = 0.000000`, `0` NaN/Inf) and live autoregressive Lean `4.36.0` length-sorted Batch 3 (`26/80` theorems, `leanchecker --fresh []`, `0` axioms, `0` loops, `5,328` tokens at `134.24 tok/s`) exact `15/26` solved-set parity (`receipts/cold_reload_receipt.json`).
- **Hub publication & NVML receipt:** public commit `edbd28674afc989c4fbfbe2ce431a409fb6cf1bc` (`config_parsed=True`, `8/8` shards LFS SHA-256 exact, `26/26` files verified in `receipts/publish_receipt.json`; shipped `honex24b_tubeguard_config.json` uses `p_star_q16 = 3276`, matching `P05_Q16` in `honex_24b_ctrl.py`). The separate export + cold-reload job ran on a cloud H200 node with driver `580.196.11` (vs `595.112.13` on the 9-arm study node); combined export + cold-reload 10 Hz NVML read `270.849 W` avg over `160.01 s` (`12.03851 Wh`, `1.13953 J/tok`, `0.8776 tok/J` across `38,032` tokens, subject to the same uncontrolled-cloud and Landauer caveats above).

## Offline Verification

All scripts, receipts, statistical recomputations, rational footprint identities, cold-reload cross-checks, and `20` re-signed adversarial mutations verify purely on CPU with the Python standard library (zero weights stored in this repository):

```bash
cd studies/siligoedel_v33_selective_gdn_spherical
sha256sum -c SHA256SUMS
python3 -I -B verify_all.py
python3 -I -O -B verify_all.py
python3 -I -B -W error verify_all.py
python3 -I -B test_mutations.py
python3 -I -O -B test_mutations.py
python3 -I -B -W error test_mutations.py
```
