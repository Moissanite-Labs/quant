# Gemma-4-26B-A4B-it MoE Quantisation: USWS Routing Geometry, Blockwise FWHT × PC-WSC+DRQ, and H-Orthogonal REM

Blockwise Fast Walsh–Hadamard rotation (`FWHT`, $Q^\top Q = I$ to `1.2e-07`) composed with 4-bit asymmetric `PC-WSC+DRQ` compresses `google/gemma-4-26B-A4B-it` (`4d7ae4984b7d`, `25,805,933,872` parameters, `48.067` GiB BF16) to **`14.752` GiB** (`4.910` all-GPU bpw, `4.584` non-embedding bpw, `3.26×` compression) at **`0.060035`** held-out chat WikiText-2 KL divergence, preserving **`12/12`** OCR exact match and **`12/12`** exact reasoning prompts while recording the lowest top-8 router replacement rate of any quantised arm (`0.03776`). That same `14.752` GiB configuration cuts KL divergence by **`17.9222%`** against unrotated 4-bit `PC-WSC+DRQ` (`0.073144`), by **`7.236%`** against a matched dense Haar random orthogonal null (`0.064718`, router replacement `0.04505`), and by **`5.1984%`** against a `2.076` GiB larger 4-bit RTN baseline (`16.828` GiB, `0.063327`) that leaves attention and vision projections in BF16.

All experiments were preregistered under SHA-256 `018113cfd0e3a21e11a75def2a7201e73b54099aa1fbcb8ad9ecac1c77549d96` prior to cloud GPU execution (`$8.216` total cloud spend against an `$8.50` cap). Stages `G0`, `G1`, and all `20/20` arms of Stage `G2` completed and sealed with verified `100%` tracked-weight zero-drift restoration (`67f53c92b4d08433e469ba0c8b406b3e371b1a24e442b2462ef67789984ae80d`). Stage `G3` (post-D9e hysteretic Schmitt-trigger adaptive PGD defence) completed disjoint calibration, `24`-step contractive adapter training, and static probes before hitting the continuation container wall inside the first `30×2×2` PGD arm; rather than exceed the `$8.50` budget cap, Stage `G3` is left honestly `DEFERRED` with its verified partial log telemetry recorded alongside the sealed `G0–G2` receipts.

**Novelty and scope status:** `N0` empirical transfer and falsification study on `google/gemma-4-26B-A4B-it@4d7ae4984b7d` (`Apache-2.0`). All gate thresholds remain unchanged from the pre-execution preregistration; failed and deferred gates are reported verbatim rather than loosened post hoc.

---

## 1. Architecture Census and Chat-Template Parity (Stage `G0`)

| Component | Count | Parameters | Share of GPU Params |
| --- | ---: | ---: | ---: |
| MoE experts (`30` layers × `128`, top-`8`) | `3,840` | `22,837,985,280` | `88.499%` |
| Attention + vision linears (`27`-layer vision tower) | `305` | `1,658,365,952` | `6.4263%` |
| Text attention (`25` sliding / `5` full) | — | `1,110,179,840` | `4.302%` |
| Vision tower linears | — | `548,186,112` | `2.1243%` |
| Token embeddings | — | `738,197,504` | `2.8606%` |
| Parallel dense MLP linears | `90` | `535,265,280` | `2.0742%` |
| Other BF16 tensors (norms, scalars, vision embed) | — | `25,218,096` | `0.0977%` |
| Router weights (`30` router projections) | `30` | `10,901,760` | `0.0422%` |
| **Total GPU parameters (`meta_params = 0`)** | — | **`25,805,933,872`** | **`100.0%`** |

Evaluating an instruction-tuned Gemma-4 MoE without its chat template produces a three-order-of-magnitude perplexity artefact (`mode1`/`mode2` raw BOS probe PPL `65081.6343`, full held-out `raw_wt2_ppl = 46066.5578`) whereas `model.model` plus softcap matches full forward logits identically (`max_abs_logit_diff_model_dot_model_vs_full = 0.0`) and chat-formatted held-out WikiText-2 restores coherent language modelling (`mode4` probe `46.9641`, `mode5` continuation `41.7114`, full `16`-passage / `3,498`-token held-out `wt2_ppl = 57.6479`, `wt2_nll = 4.054353`). Baseline BF16 scores `12/12` on the `12`-task visual OCR suite (`mean_erank = 153.996`, `mean_frob_norm = 1405.6468`), `12/12` on exact reasoning prompts, `dream_amp_l29_over_l0 = 0.537383`, and `adv_amp_l29_over_l0 = 5.682025` (`adv_logit_kl = 0.571901`, `adv_router_flip_rate = 0.10026`). Textured visual autograd verified end-to-end pixel gradients (`px_grad_norm = 385.871552`, `proj_grad_norm = 0.350665`, differentiable preprocessor `diff_preproc_mean_err = 0.000963`, `diff_preproc_max_err = 0.035369`).

One-pass calibration over disjoint calibration passages (`cal_eval_overlap = 0`) constructed `90`-site $H$-orthogonal rank-`64` `REM` operators (`protected_rank = 512`, `mean_protected_trace_capture = 0.91717`, `max_orth_leak = 5.122e-08`), yielding `7.291×` lower calibration leak than matched non-orthogonal perturbations (`mean_cal_leak_rem = 0.003064` vs `mean_cal_leak_rand_raw = 0.022341`).

---

## 2. USWS Combinatorial Identity and Cross-Expert Schur Coupling (Stage `G1`)

For `E = 128` experts with `k = 8` active per token, exact uniform pairwise co-activation is $\frac{k(k-1)}{E(E-1)} = \frac{7}{2032} \approx 0.0034448819$, conditional co-activation is $\frac{k-1}{E-1} = \frac{7}{127} \approx 0.0551181102$, and uniform macro-half co-activation is $1 - \frac{2\binom{64}{8}}{\binom{128}{8}} = 99.3808\%$.

| Layer Subset | Layers | Max Mean-Pair Err vs `7/2032` | Active Pair Frac | Pair Gini | Macro-Half Co-Act | $\rho_{\mathrm{bin}}$ (Rand) | $\rho_{\mathrm{bin}}$ (Fiedler OOS) | $\rho_{\mathrm{wt}}$ (Rand) | $\rho_{\mathrm{wt}}$ (Fiedler OOS) | Perm Null (Fiedler) | Fiedler Beats Rand (Bin / Wt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All layers | `30` | `4.337e-19` | `0.37887` | `0.90401` | `99.3275%` | `0.83687` | `0.69812` | `0.8371` | `0.66645` | `0.61818` | `30/30` / `29/30` |
| Sliding attention | `25` | `4.337e-19` | `0.38657` | `0.9013` | `99.3474%` | `0.83543` | `0.69674` | `0.83796` | `0.6593` | `0.61805` | `25/25` / `25/25` |
| Full attention | `5` | `0.0` | `0.34033` | `0.91755` | `99.228%` | `0.84411` | `0.70498` | `0.83282` | `0.70224` | `0.61883` | `5/5` / `4/5` |

Empirical pair averages satisfy the exact `7/2032` identity to machine precision across all `30` layers (`max_mean_pair_err = 4.337e-19`), yet routing is strongly concentrated (`mean_pair_gini = 0.90401`, only `37.887%` of expert pairs active on held-out passages). Partitioning experts out-of-sample by the calibration Fiedler eigenvector suppresses cross-half Schur coupling relative to random balanced splits on **`30/30`** layers binary (`0.83687 -> 0.69812`) and **`29/30`** weighted (`0.8371 -> 0.66645`), confirming `CLUSTERED_MINCUT_SUPPRESSES_SCHUR`.

---

## 3. Quantisation, Blockwise FWHT, 90-Site REM, and 3-Bit RTN Ablations (Stage `G2`)

Per the `P1c` exclusion constraint, no arm applies pre-quantisation `WT-NREM` ahead of `PC-WSC+DRQ`, because `PC-WSC+DRQ` already solves under the damped Hessian $H + aI$. Every number below is taken verbatim from `receipts/stage_g2_quant_rem.json` (`20/20` arms, `post_g2_zero_drift_verified = true`).

| Arm | Size (GiB) | All-GPU / Non-Emb bpw | Chat WT2 KLD | Chat WT2 PPL | Router Repl | Raw WT2 KLD | OCR | Prompts | DreamAmp | AdvAmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16 baseline (Stage G0)` | `48.067` | `16.000 / 16.000` | `0.000000` | `57.6479` | `0.00000` | `0.000000` | `12/12` | `12/12` | `0.537383` | `5.682025` |
| `G2_bf16_fwht_identity` | `48.067` | `16.000 / 16.000` | `0.006018` | `57.6591` | `0.01641` | `0.514366` | — | — | — | — |
| `G2a_4b_rtn` | `16.828` | `5.601 / 5.295` | `0.063327` | `58.5413` | `0.04141` | `1.353408` | `12/12` | `12/12` | — | — |
| `G2a_4b_pcwsc` | `14.752` | `4.910 / 4.584` | `0.071921` | `59.9378` | `0.04010` | `1.743042` | `12/12` | `12/12` | — | — |
| `G2a_4b_pcwsc_drq` | `14.752` | `4.910 / 4.584` | `0.073144` | `59.1153` | `0.04323` | `1.737196` | `12/12` | `12/12` | `0.571628` | `6.220044` |
| `G2b_4b_null_haar_pcwsc_drq` | `14.752` | `4.910 / 4.584` | `0.064718` | `57.5265` | `0.04505` | `1.454961` | `12/12` | `12/12` | — | — |
| **`G2b_4b_fwht_pcwsc_drq`** | **`14.752`** | **`4.910 / 4.584`** | **`0.060035`** | **`59.0543`** | **`0.03776`** | **`1.46312`** | **`12/12`** | **`12/12`** | **`0.547811`** | **`6.174872`** |
| `G2bc_4b_fwht_pcwsc_drq_rem_0p15` | `14.752` | `4.910 / 4.584` | `0.062373` | `57.4854` | `0.04036` | `1.684339` | `12/12` | `12/12` | `0.548103` | `8.086868` |
| `G2c_4b_pcwsc_drq_rem_0p15` | `14.752` | `4.910 / 4.584` | `0.073283` | `57.9856` | `0.04323` | — | — | `12/12` | `0.544081` | `7.060823` |
| `G2c_4b_pcwsc_drq_rem_0p30` | `14.752` | `4.910 / 4.584` | `0.089939` | `58.0858` | `0.04271` | — | — | `12/12` | `0.546057` | `7.0886` |
| `G2c_4b_pcwsc_drq_null_rand_rem_0p30` | `14.752` | `4.910 / 4.584` | `0.079802` | `56.9970` | `0.04167` | — | — | — | `0.554648` | `6.18821` |
| `G2c_4b_pcwsc_drq_null_rand_raw_0p30` | `14.752` | `4.910 / 4.584` | `0.112182` | `57.4614` | `0.04818` | — | — | — | `0.522919` | `8.541065` |
| `G2c_bf16_rem_0p15` | `48.067` | `16.000 / 16.000` | `0.014979` | `56.4921` | `0.02057` | — | — | `12/12` | `0.559703` | `5.527131` |
| `G2c_bf16_rem_0p30` | `48.067` | `16.000 / 16.000` | `0.028306` | `56.1367` | `0.02734` | — | — | `12/12` | `0.554522` | `6.889268` |
| `G2c_bf16_rem_2p00_overdose` | `48.067` | `16.000 / 16.000` | `0.544630` | `61.2394` | `0.11667` | — | — | — | `0.507944` | `5.683815` |
| `G2d_3b_rtn_plain` | `14.169` | `4.716 / 4.384` | `0.236694` | `58.8724` | `0.07292` | — | — | `12/12` | — | — |
| `G2b_3b_pcwsc_drq` | `14.169` | `4.716 / 4.384` | `0.213586` | `62.7668` | `0.06979` | `2.334424` | — | `12/12` | — | — |
| **`G2b_3b_fwht_pcwsc_drq`** | **`14.169`** | **`4.716 / 4.384`** | **`0.201066`** | **`58.7434`** | **`0.05755`** | **`2.184722`** | — | **`12/12`** | — | — |
| `G2d_3b_rtn_torpor_freeze` | `14.169` | `4.716 / 4.384` | `0.350044` | `46.7390` | `0.09687` | — | — | `12/12` | — | — |
| `G2d_3b_rtn_wt_nrem_5e2_g035` | `14.169` | `4.716 / 4.384` | `0.494990` | `51.4380` | `0.11146` | — | — | `12/12` | — | — |
| `G2d_3b_rtn_wt_nrem_15e2_g050` | `14.169` | `4.716 / 4.384` | `0.573992` | `49.9229` | `0.11927` | — | — | `12/12` | — | — |

Four structural findings emerge cleanly from the `20`-arm matrix:

1. **Blockwise `FWHT` is the decisive catalyst on `Gemma-4-26B-A4B-it`.** Quantising both experts (`4.25` bpw) and all `305` attention+vision linears (`5.25` bpw) down to `14.752` GiB without rotation yields slightly higher KL (`0.071921` / `0.073144`) than the `2.076` GiB larger BF16-attention RTN baseline (`0.063327`). Composing blockwise `FWHT` with `PC-WSC+DRQ` at the exact same `14.752` GiB budget cuts KL by **`17.9222%`** to **`0.060035`**, outperforms the matched dense Haar orthogonal null (`0.064718`) by **`7.236%`**, outperforms `4b_rtn` by **`5.1984%`**, and lowers top-8 router replacement to **`0.03776`** (`-16.18%` vs Haar `0.04505`). At 3-bit experts (`14.169` GiB), `FWHT × PC-WSC+DRQ` cuts KL by `15.05%` vs 3-bit RTN (`0.236694 -> 0.201066`) and drops perplexity by `4.0234` vs unrotated 3-bit `PC-WSC+DRQ` (`62.7668 -> 58.7434`).
2. **BF16 round-trip routing sensitivity explains the `G2_bf16_fwht_identity` floor.** Although `fwht_max_orth_err = 1.2e-07`, multiplying activations and weights by $Q$ and $Q^\top$ in `7`-bit-mantissa BF16 flips `1.641%` of marginal top-8 router ties (`wt2_kld_mean = 0.006018`, `ΔPPL = +0.0112`). Under the strict preregistered `<= 0.001` threshold, `G2_bf16_fwht_zero_drift` is logged as `FALSIFIED`; operationally, that BF16 mantissa floor is `10×` smaller than 4-bit quantisation KLD.
3. **90-site $H$-orthogonal `REM` shows a sharp overdose cliff and mixed 4-bit transfer.** At BF16, `eps = 0.15` lowers `AdvAmp` (`5.682025 -> 5.527131`, `adv_logit_kl` `-35.1%`) while `eps = 2.00` triggers a **`19.2408×`** KLD cliff (`0.028306 -> 0.544630`, `rtr_repl = 0.11667`). On 4-bit `PC-WSC+DRQ`, $H$-orthogonality clearly protects against the non-orthogonal raw null (`0.089939` vs `0.112182` KLD, `7.0886` vs `8.541065` `AdvAmp`), and `G2bc_4b_fwht_pcwsc_drq_rem_0p15` records the lowest 4-bit perplexity (`57.4854 < BF16 57.6479`), yet adding `REM` raises `AdvAmp` (`6.174872 -> 8.086868`) and KLD (`0.060035 -> 0.062373`). The preregistered transfer gate `G2c_rem_transfer_and_nulls` is therefore `FALSIFIED`, and `REM` is excluded from the default export.
4. **3-bit RTN `WT-NREM` is falsified on 26B MoE, exposing a perplexity-only trap.** `G2d_3b_rtn_wt_nrem_5e2_g035` doubles KL divergence relative to plain 3-bit RTN (`0.236694 -> 0.494990`, **`+109.1266%`** penalty; `torpor_freeze = 0.350044`), even though weight shrinkage softens logit temperature and artificially lowers perplexity (`58.8724 -> 51.4380`, `torpor_freeze = 46.7390`). Evaluating quantisation by perplexity without BF16 KL divergence would have inverted the ranking.

---

## 4. Stage `G3` Disposition (Honest `DEFERRED` Status)

Continuation run `6b1f1aea83f78225c4a35b8e` (`NVIDIA H200`, `29.22` min, `$2.435`) sealed Stage `G2` (`post_g2_zero_drift_verified = true`) and executed the first three sub-steps of Stage `G3` before hitting its `30`-minute container wall inside `G3_D0_undefended` (preregistered `30` steps × `2` restarts × `2` EoT samples = `120` forward+backward passes through the 26B model per target):

- **Disjoint post-D9e calibration (completed):** `max_clean_score = 2.634 -> theta_high = 3.634`, `theta_low = 1.999`, `dwell_min = 2`; `max_clean_erank = 175.47 -> tau_single = 178.47`.
- **Shared post-D9e contractive `V_ctrl` training (completed):** `97,795` trainable parameters (`0.000379%` of GPU parameters), `24/24` steps (`step 1`: `clean_kl = 0.0171`, `adv_kl = 0.0050` -> `step 24`: `clean_kl = 0.0134`, `adv_kl = 0.0057`).
- **Static probes (completed):** `ocr_serial_12px` (`HF_KL = 27.938`, `Phase_KL = 22.875`, `amp_diff = 0.0171`); `table_invoice_13px` (`HF_KL = 0.0`, `Phase_KL = 0.0`, `amp_diff = 0.0057`).

With `$8.216` spent against the `$8.50` cap (`$0.284` remaining), launching a dedicated `~38`-minute H200 `G3` run (`~$3.15`) was declined in favour of preserving the hard cap and reserving compute for public weight export. Gates `G3a`, `G3b`, `G3c`, and `G3_zero_drift` are therefore formally recorded as `DEFERRED` (and our offline verifier blocks any attempt to mark them `VERIFIED` without a sealed `stage_g3_schmitt_zero_drift.json`).

---

## 5. Complete Gate Verdict Ledger (15 Gates, Zero Threshold Drift)

| Gate | Verdict | Sealed Evidence |
| --- | --- | --- |
| `G0_load_and_parity` | **VERIFIED** | `meta_params = 0`, `30` layers (`25/5`), `3,840` experts, `27` vision layers, softcap diff `0.0`, `90` REM sites (`max_orth_leak = 5.122e-08`) |
| `G1a_combinatorial_identity` | **VERIFIED** | Exact `7/2032` & `7/127` (`max_mean_pair_err = 4.337e-19 <= 1e-10`) |
| `G1b_usws_schur_coupling` | **VERIFIED** | Fiedler min-cut suppresses cross-half Schur coupling on `30/30` layers binary (`0.83687 -> 0.69812`) and `29/30` weighted |
| `G2_bf16_fwht_zero_drift` | **FALSIFIED** | Algebraic $Q^\top Q = I$ to `1.2e-07`, but BF16 7-bit mantissa flips `1.641%` of router ties (`KLD = 0.006018 > 0.001`) |
| `G2a_4b_baseline` | **FALSIFIED** | Unrotated `14.752` GiB `4b_pcwsc` (`0.071921`) and `4b_pcwsc_drq` (`0.073144`) lag `16.828` GiB BF16-attn `4b_rtn` (`0.063327`) until `FWHT` is added |
| `G2b_fwht_4b_pcwsc_drq` | **VERIFIED** | `KLD = 0.060035` (`-17.9222%` vs unrotated DRQ, `-7.236%` vs Haar `0.064718`, `-5.1984%` vs `4b_rtn`), `12/12` OCR, `12/12` prompts, `rtr_repl = 0.03776` |
| `G2b_fwht_3b_transfer` | **PARTIAL** | `KLD = 0.201066` (`-5.86%` vs unrotated 3b DRQ `0.213586`, `-15.05%` vs 3b RTN `0.236694`, PPL `-4.0234`), short of `>= 10%` vs unrotated 3b DRQ |
| `G2c_rem_transfer_and_nulls` | **FALSIFIED** | Lowers `DreamAmp` (`-4.82%`) and beats raw null (`0.089939` vs `0.112182`), but raises 4-bit `AdvAmp` (`6.220 -> 7.061` / `6.175 -> 8.087`) |
| `G2c_rem_overdose_cliff` | **VERIFIED** | BF16 `REM(2.0)` KLD `0.544630` = `19.2408×` jump vs `REM(0.30)` (`0.028306`) |
| `G2d_3b_rtn_wt_nrem` | **FALSIFIED** | `3b_rtn_wt_nrem_5e2_g035` KLD `0.494990` (`+109.1266%` worse than plain 3-bit RTN `0.236694`) |
| `post_g2_zero_drift` | **VERIFIED** | `weights_sha256_before == weights_sha256_after_g2 == 67f53c92b4d08433...` across all `3,840` experts + `425` linears/routers |
| `G3a_clean_zero_waste` | **DEFERRED** | Budget cap preserved (`$8.216 / $8.50`); disjoint calibration (`theta_high = 3.634`, `theta_low = 1.999`) & `24`-step `V_ctrl` logged |
| `G3b_chattering_suppression` | **DEFERRED** | Budget/wall-capped prior to oscillating-boundary sequence |
| `G3c_adaptive_passband_defense` | **DEFERRED** | Budget/wall-capped inside `G3_D0_undefended` `30×2×2` PGD (`static_probes`: `ocr_serial_12px` `HF_KL = 27.938`, `Phase_KL = 22.875`) |
| `G3_zero_drift` | **DEFERRED** | Stage `G3` did not reach final checkpoint; `post_g2_zero_drift` already verified `100%` tracked-weight restoration |

---

## 6. 10 Hz Board-Level NVML Energy Telemetry

| Sealed Stage Snapshot | GPU | Samples (Eff Hz) | Avg / Peak Power (W) | Energy (Wh) | J/tok | tok/J | Peak NVML VRAM (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage_g0_baseline.json` | `NVIDIA A100-SXM4-80GB` | `5,348` (`9.86`) | `91.867 / 317.877` | `13.83535` | `2.071591` | `0.4827` | `56.502` |
| `stage_g1_usws_moe.json` | `NVIDIA A100-SXM4-80GB` | `5,953` (`9.67`) | `91.142 / 317.877` | `15.5828` | `2.333239` | `0.4286` | `56.502` |
| `stage_g2_quant_rem.json` | `NVIDIA H200` | `9,342` (`9.92`) | `139.589 / 258.271` | `36.49863` | `3.654025` | `0.2737` | `63.676` |

> **NVML Methodology Disclaimer:** Board-level GPU power sampled via NVML `nvmlDeviceGetPowerUsage` at `10 Hz` (trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, storage, and datacentre PUE overhead.

---

## 7. Compounding Roadmap into the `ahrazzle/SiliGemma-*` Lineage

Rather than exporting `Gemma-4-26B-A4B-it` as a disconnected stock checkpoint, the verified `G2b_4b_fwht_pcwsc_drq` recipe compounds directly onto our published `ahrazzle/SiliGemma-*` family:

| Existing `SiliGemma-*` Lineage Artifact | Inherited Operator / Representation | Compounded Role in **`SiliGemma-4-26B-A4B-FWHT-PCWSC-DRQ-4bit`** |
| --- | --- | --- |
| `ahrazzle/SiliGemma-4-E2B-FormA` & `SiliGemma-4-E2B-FormB-Native` | Multimodal Gemma-4 chat-template parity, native zero-drift runtime hooks, and verified visual OCR grading | Supplies the exact `G0b` chat-template evaluation contract and `12/12` OCR validation harness across the `27`-layer vision tower |
| `ahrazzle/SiliGemma-4-E4B-E8Y-PCWSC-C2-4.5bpw` | Damped-Hessian `PC-WSC` (`a_rel = 0.15`) mixed-precision allocation (`4.5` bpw regime) | Extends `PC-WSC` + exact `DRQ` (`alpha = 0.30`) across all `3,840` MoE experts (`4.25` bpw) and `305` attention+vision linears (`5.25` bpw) at `4.584` non-embedding bpw (`14.752` GiB) |
| `ahrazzle/siligemma4-31b-v2` (`.slqw v5`) | Production `.slqw v5` packed container format, router/dense-MLP BF16 preservation, and blockwise transform metadata | Provides the deployment container for fusing blockwise `FWHT` (`O(n log n)` online Walsh–Hadamard transform, zero dense rotation matrix storage) with `PC-WSC+DRQ` weights while keeping all `30` routers and `90` parallel dense MLP linears in BF16 |
| `ahrazzle/gemma-4-31b-it-orthtriad-lora` | Subspace-orthogonal post-quantisation adapter discipline | Informs why 90-site `REM` is kept as an optional, separately toggled diagnostic adapter rather than baked into the base checkpoint, and frames the follow-on `Stage G3` `V_ctrl` (`97,795`-param) Schmitt-trigger adapter |

**Exact Go/No-Go Export Recipe (`ahrazzle/SiliGemma-4-26B-A4B-FWHT-PCWSC-DRQ-4bit`):**
- **GO (`14.752` GiB, `3.26×` compression):** Blockwise `FWHT` × `PC-WSC+DRQ` (`a_rel = 0.15`, `alpha = 0.30`, `group_size = 128`): `4`-bit asymmetric experts (`3,840`), `5`-bit asymmetric attention+vision linears (`305`), BF16 preserved for routers (`30`), parallel dense MLPs (`90`), and embeddings.
- **NO-GO for default export:** Pre-quantisation `WT-NREM` (excluded by `P1c` and falsified at 3-bit RTN, `+109.1266%` KLD) and default `REM` baking (optional diagnostic only because 4-bit `AdvAmp` rises from `6.174872` to `8.086868`).
- **Next follow-on (`Stage G3`):** Complete the deferred `30×2×2` adaptive PGD verification for the `97,795`-parameter post-D9e Schmitt-trigger `V_ctrl` adapter as an additive runtime guard atop the released checkpoint.

---

## 8. Offline Verification (`0` GPU, Pure Stdlib)

```bash
bash studies/gemma4-26b-a4b-usws-rem-pcwsc/check.sh
python3 -I -B site/build_hub.py --check
```

`check.sh` validates `SHA256SUMS`, verifies the pre-execution preregistration (`018113cfd0e3a21e11a75def2a7201e73b54099aa1fbcb8ad9ecac1c77549d96`) and runner (`8bd1799d0acd4e2a14f95a02b2aac76f661f6ac52fa8171e13619770397fb887`) SHA-256 locks, compiles all Python modules under `-I -B -W error`, runs `python/verify_gemma4_26b_a4b_receipts.py` across `-I -B`, `-I -O -B`, and `-I -B -W error` (exact byte parity, `0` bare `assert`s via AST), and executes `python/test_mutants.py` requiring **`14/14` (`100%`)** tamper and AST mutants killed.
