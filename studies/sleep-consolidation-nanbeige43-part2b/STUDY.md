# Cached-Cholesky Smooth WT-NREM, Rank-64 REM Anti-Hebbian Ladder, PC-WSC+DRQ Showdown, and Bidirectional Braid on Nanbeige4.3-3B (Part 2B)

This study completes the preregistered live-GPU gates left unrun when the earlier single-container Part 2 job (`studies/sleep-consolidation-nanbeige43-part2/`, PR `#165`) hit its 28-minute timeout after Stage `P1b`. Replacing ten redundant per-config Cholesky solves with a single three-ridge cached resolvent pass (`a_rel in {1e-2, 5e-2, 1.5e-1}`) and splitting execution cleanly across two cryptographically linked `1x NVIDIA L4` containers under one locked pre-execution preregistration (`locked_preregistration_sha256 = 3e209837f179b0275282bdb4546073791541707b28f487e26640c0559ef3fd99`) yielded five sealed stage receipts covering every remaining gate (`P0`, `P2a`, `P2b`, uncapped 3-bit `WT-NREM`, passive `torpor_freeze` controls, `P1c` 4-bit and 3-bit `PC-WSC+DRQ`, `P3` bidirectional `WT-NREM x REM` braid, and bit-exact zero-drift restoration).

The live results draw a sharp operational boundary between the two sleep-inspired weight operators:

- **Rank-64 orthogonalised REM anti-Hebbian suppression (`P2a` VERIFIED, `P2b` VERIFIED) behaves as a genuine, low-cost spectral regulariser with a real overdose wall.** At the automatically selected dose `eps* = 0.30`, `W(I - eps V_REM V_REM^T)` lowers held-out WikiText-2 BF16 perplexity from `31.7334` to `31.2269` at `KLD = 0.022246`, preserves `9/16` exact-check prompts, and suppresses synthetic dream and adversarial perturbation amplification by `-9.58%` and `-10.71%` (`-10.14%` mean), beating both matched `H`-orthogonal and unconstrained rank-64 random frames. Pushing the dose past `eps = 1.0` triggers a sharp nonlinear collapse (`KLD 0.1391 -> 0.3686 -> 0.6864 -> 1.5312`, an `11.01x` jump; `PPL 31.03 -> 92.88`; prompts `7/16 -> 2/16`; `AdvAmp` flipping from `-46.1%` suppression to `+363.5%` blowup), matching the sign-flip threshold predicted in `Foundation-0/bi0#4` Theorem 2.
- **Pre-quantisation smooth `WT-NREM` helps uncompensated RTN (`P1b` PARTIAL, `torpor_freeze` PARTIAL) but is strictly redundant and harmful ahead of Hessian-compensated `PC-WSC+DRQ` (`P1c_4b` FALSIFIED, `P1c_3b` FALSIFIED).** On uncompensated 3-bit RTN, uncapped `WT-NREM` stays completely Gibbs-free (`global_max_abs = 1.4219 <= 1.45` against Part-1 Hard-SHY `2.2969`), reaches an interior U-shaped optimum at `(a_rel = 5e-2, gamma = 0.35)` (`KLD = 2.2396`, `PPL = 120.91`, `-37.6%` KLD below base `3.5907 / 467.26`), and crushes Frobenius-matched passive global scaling `torpor_freeze_3b` (`3.9491 / 660.66`) and per-matrix `null_unif` (`4.7758 / 1605.82`). Once `PC-WSC+DRQ` is active, however, the quantiser already performs curvature-weighted error compensation under the same dual-loop Hessian `H + aI`. Pre-shrinking weights with `WT-NREM` simply injects irreversible pre-quantisation BF16 drift before `PC-WSC+DRQ` starts, so `PC-WSC+DRQ` faithfully preserves a drifted target rather than the unmodified weights (`4b`: `0.2011` vs `0.1945` base; `3b`: `1.6641` vs `1.1570` base).
- **The `WT-NREM x REM` braid commutes to `0.158%` relative Frobenius norm across all 154 decoder matrices, yet fails the combined `P3` gate (`P3` FALSIFIED).** Composition is mildly sub-additive in BF16 (`interaction_delta_kld = -0.0023`, order gap `0.000221`), but `wt_safe_1` (`0.0503`) plus `REM(0.30)` (`0.0222`) puts combined BF16 KLD at `0.0703 > 0.06`, and on 4-bit `PC-WSC+DRQ` the braid inherits `wt_safe_1`'s KLD penalty (`0.2100` vs `0.1945` base). By contrast, standalone `rem_only + 4b PC-WSC+DRQ` costs only `+0.0028` KLD over base (`0.1974` vs `0.1945`) while cutting `DreamAmp` by `-10.0%` (`0.5963 -> 0.5368`) and `AdvAmp` by `-3.6%` (`0.2661 -> 0.2564`).

---

## Preregistered Gate Verdicts

Every verdict below is recomputed independently from the five sealed stage receipts by `python/verify_sleep_part2b_receipts.py` without trusting stored boolean flags.

| Gate | Verdict | Key Measured Evidence (`Nanbeige/Nanbeige4.3-3B`, `seed=42`) |
| --- | --- | --- |
| `P0_parity` | **VERIFIED** | Exact `0.0` abs diff on `WT2 PPL=31.7334`, `9/16` prompts, `Hol=5.341537`, `DreamAmp=0.571383`, `AdvAmp=0.366706`; `L0 qkv cos=0.014497`, `gen_cond=3987.656`, `orth_leak=4.10e-8`, `min_k_eff=64/64`, `5/5` AM-GM bounds pass (`max_r=0.8173`). |
| `P2a_therapeutic_window` | **VERIFIED** | `eps*=0.30`: `PPL=31.2269`, `KLD=0.022246 <= 0.05`, `9/16` prompts, `DreamAmp -9.58%`, `AdvAmp -10.71%` (mean `-10.14%`), beating `null_rand_rem_orth` (`DreamAmp +3.7%`, mean `7.45%`) and `null_rand_raw` (`KLD 0.0735`, `DreamAmp +7.8%`, `AdvAmp +4.2%`). |
| `P2b_live_overdose_cliff` | **VERIFIED** | `eps = 1.00 -> 1.50 -> 2.00 -> 2.50`: `KLD 0.1391 -> 0.3686 -> 0.6864 (4.94x) -> 1.5312 (11.01x)`, `PPL 31.03 -> 92.88 (2.93x)`, prompts `7/16 -> 2/16`, `AdvAmp -46.1% -> +363.5%`. |
| `P1b_uncapped_3b_vs_hard_shy` | **PARTIAL** | All 4 configs Gibbs-free (`max_abs=1.4219 <= 1.45`); interior minimum `wt_a5e-2_g0.35` (`3b RTN KLD=2.2396`, `PPL=120.91`) beats base (`3.5907`) and Part-2 capped (`2.3375`) but not Part-1 Hard-SHY (`1.6794 / 76.45`). |
| `torpor_freeze_anti_example` | **PARTIAL** | 3-bit passes decisively (`best_wt_3b 2.2396` vs `torpor_3b 3.9491`; `wt(1.5e-1,0.50) 2.4781` vs `null_unif 4.7758`); 4-bit fails only BF16 KLD (`torpor_4b 0.0305` vs `wt_safe_1 0.0503` due to RMSNorm absorption of a `2%` global scalar), while active `wt_safe_1` still beats `torpor_4b` on 4-bit RTN (`0.4583` vs `0.4748`). |
| `P1c_4b_pcwsc_drq` | **FALSIFIED** | `base` (`KLD 0.19454, PPL 31.76, 8/16`) beats both `wt_safe_1` (`0.20114, 32.51, 9/16`, `+0.00660`) and `torpor_freeze_4b` (`0.19651, 32.84, 11/16`). |
| `P1c_3b_pcwsc_drq` | **FALSIFIED** | `base` (`KLD 1.15698, PPL 58.66, 2/16`) beats both `best_wt_3b` (`1.66406, 93.50, 2/16`, `+0.50708`) and `torpor_freeze_3b` (`1.45222, 83.59, 2/16`, `+0.29524`). |
| `P3_braid` | **FALSIFIED** | Exact all-layer commutator tiny (`rel_frob=0.001580 < 1%`), 4b PC-WSC+DRQ interaction non-destructive (`+0.006062 <= 0.01`), BF16 sub-additive (`-0.002300`), but BF16 KLD `0.070256 > 0.06` and 4b PC-WSC+DRQ braid `0.210010 > 0.194540` base. |
| `zero_drift` | **VERIFIED** | `weights_sha256_after == weights_sha256_before == f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415` (bit-exact across all 154 decoder linear weights). |

---

## Stage P2: Rank-64 REM Anti-Hebbian Dose-Response and Overdose Cliff

For each of the 88 decoder input sites, a rank-64 orthonormal frame `V_REM` was extracted strictly inside the orthogonal complement `P_perp` of the protected calibration subspace (`max_v_rem_orth_leak = 4.10e-8`, `max_v_rem_gram_err = 4.77e-7`, `min_k_eff = 64/64`) and applied via `W_REM(eps) = W(I - eps V_REM V_REM^T)` with zero Cholesky solves.

| Arm / Dose | BF16 WT2 PPL | BF16 KLD | 16-Prompt | DreamAmp (vs BF16) | AdvAmp (vs BF16) | Holonomy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_base` (`eps=0.00`) | `31.7334` | `0.000000` | `9/16` | `0.5714 (0.0%)` | `0.3667 (0.0%)` | `5.3415` |
| `V_REM` `eps=0.05` | `31.6492` | `0.005372` | `9/16` | `0.5599 (-2.0%)` | `0.3340 (-8.9%)` | `5.3385` |
| `V_REM` `eps=0.15` | `31.4818` | `0.009718` | `9/16` | `0.5415 (-5.2%)` | `0.3636 (-0.9%)` | `5.3467` |
| **`V_REM` `eps*=0.30`** | **`31.2269`** | **`0.022246`** | **`9/16`** | **`0.5166 (-9.6%)`** | **`0.3274 (-10.7%)`** | **`5.3412`** |
| `V_REM` `eps=0.50` | `30.9986` | `0.046465` | `8/16` | `0.4989 (-12.7%)` | `0.4082 (+11.3%)` | `5.3492` |
| `V_REM` `eps=0.75` | `30.8518` | `0.084834` | `7/16` | `0.4717 (-17.4%)` | `0.1981 (-46.0%)` | `5.3466` |
| `V_REM` `eps=1.00` | `31.0304` | `0.139073` | `7/16` | `0.4488 (-21.5%)` | `0.1976 (-46.1%)` | `5.3513` |
| `V_REM` `eps=1.50` | `35.3204` | `0.368595` | `8/16` | `0.3937 (-31.1%)` | `0.7469 (+103.7%)` | `5.3948` |
| `V_REM` `eps=2.00` | `44.3043` | `0.686398` | `5/16` | `0.3381 (-40.8%)` | `1.2877 (+251.1%)` | `5.3997` |
| `V_REM` `eps=2.50` | `92.8776` | `1.531171` | `2/16` | `0.3939 (-31.1%)` | `1.6996 (+363.5%)` | `5.3264` |
| `null_rand_rem_orth` `eps=0.30` | `31.3867` | `0.019614` | `9/16` | `0.5926 (+3.7%)` | `0.2984 (-18.6%)` | `5.3436` |
| `null_rand_rem_orth` `eps=1.00` | `31.2974` | `0.108777` | `9/16` | `0.6033 (+5.6%)` | `0.2125 (-42.0%)` | `5.3505` |
| `null_rand_rem_orth` `eps=2.00` | `35.9002` | `0.408959` | `5/16` | `0.6171 (+8.0%)` | `0.3415 (-6.9%)` | `5.3682` |
| `null_rand_raw` `eps=0.30` | `30.0057` | `0.073526` | `9/16` | `0.6160 (+7.8%)` | `0.3823 (+4.2%)` | `5.3967` |
| `null_rand_raw` `eps=1.00` | `31.6608` | `0.507905` | `8/16` | `0.6342 (+11.0%)` | `0.3530 (-3.7%)` | `5.5155` |
| `null_rand_raw` `eps=2.00` | `130.7193` | `2.372131` | `0/16` | `0.7640 (+33.7%)` | `1.4985 (+308.6%)` | `5.4911` |

Two structural points stand out from the null comparisons. First, `null_rand_rem_orth` increases `DreamAmp` monotonically across every dose (`+3.7% -> +5.6% -> +8.0%`), proving that dream-mode suppression is specific to the measured dream eigenvectors `V_REM` rather than a generic side-effect of rank-64 damping inside `P_perp`. Second, at `eps = 2.00` (`I - 2 V V^T`, an exact Householder-like reflection on the rank-64 subspace), unorthogonalised `null_rand_raw` suffers catastrophic collapse (`PPL 130.72`, `KLD 2.3721`, `0/16`), whereas both `P_perp`-protected frames remain `3.5x-5.8x` lower in KLD even after crossing the sign-flip threshold.

---

## Stage P1c: Uncapped 3-Bit RTN Curve, Passive Torpor-Freeze Controls, and PC-WSC+DRQ Showdown

Using the exact resolvent identity `W_WT(a, gamma) = W - (1 - gamma) Z(a)` with `Z(a) = a W (H + aI)^{-1}` cached once per `a_rel` (`3` Cholesky passes total, `0` fp64 fallbacks, `462/462` fp16 cached tensors, all `5/5` AM-GM bounds verified with `max_r <= 0.8173 <= 1.0005`), we swept the uncapped 3-bit RTN curve and ran the matched `PC-WSC+DRQ` showdown.

### Uncapped 3-Bit RTN and Torpor-Freeze Controls

| Arm | `global_max_abs` (Gibbs <= 1.45) | `frob_r` vs BF16 | BF16 KLD | 4-Bit RTN KLD (PPL) | 3-Bit RTN KLD (PPL, Prompts) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base` | `1.4141` | `1.0000` | `0.00000` | `0.47453 (35.24)` | `3.59069 (467.26, 0/16)` |
| `wt_safe_1` `(1e-2, 0.75)` | `1.4141` (`True`) | `0.9795` | `0.05031` | `0.45834 (35.80)` | `2.91735 (251.75, 0/16)` |
| `torpor_freeze_4b` (`g=0.9795`) | `1.3828` | `0.9794` | `0.03047` | `0.47482 (35.70)` | — |
| `wt_a5e-2_g0.50` | `1.4219` (`True`) | `0.8794` | — | — | `2.36680 (141.11, 1/16)` |
| **`best_wt_3b`: `wt_a5e-2_g0.35`** | **`1.4219` (`True`)** | **`0.8458`** | **`1.31885`** | — | **`2.23959 (120.91, 1/16)`** |
| `wt_a1.5e-1_g0.50` | `1.4219` (`True`) | `0.7898` | — | — | `2.47808 (141.59, 1/16)` |
| `wt_a1.5e-1_g0.35` | `1.4219` (`True`) | `0.7319` | `2.86693` | — | `3.03722 (225.29, 0/16)` |
| `torpor_freeze_3b` (`g=0.8458`) | `1.1953` | `0.8458` | `0.70161` | — | `3.94915 (660.66, 3/16)` |
| `null_unif(1.5e-1, 0.50)` | `0.8906` | `0.7898` | `1.85443` | — | `4.77581 (1605.82, 0/16)` |

The passive scaling split clarifies why `torpor_freeze_anti_example` grades `PARTIAL` rather than `VERIFIED`. At 3-bit, uniform down-scaling destroys quantisation fidelity (`3.9491 / 660.66` global, `4.7758 / 1605.82` per-matrix) because it shrinks high-curvature signal directions alongside low-curvature noise, leaving RTN step size proportional to signal while compounding BF16 residual-stream mismatch. At 4-bit, however, a `2.05%` global scalar (`g = 0.9795`) is largely absorbed by pre-attention and pre-MLP RMSNorm layers in BF16 (`0.0305` vs `0.0503` for `wt_safe_1`), even though passive scaling yields zero 4-bit RTN gain (`0.4748` vs `0.4745` base) whereas active `wt_safe_1` reduces 4-bit RTN KLD to `0.4583`.

### Dual-Loop PC-WSC+DRQ Showdown (4-Bit and 3-Bit)

| Bitwidth & Arm | WT2 PPL | KLD vs BF16 | Delta KLD vs Base | Top-1 Match | 16-Prompt | DreamAmp / AdvAmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4b PC-WSC+DRQ` [`base`] | **`31.7577`** | **`0.194540`** | `0.000000` | `0.8182` | `8/16` | `0.5963 / 0.2661` |
| `4b PC-WSC+DRQ` [`torpor_freeze_4b`] | `32.8437` | `0.196512` | `+0.001972` | `0.8195` | `11/16` | — |
| `4b PC-WSC+DRQ` [`wt_safe_1`] | `32.5122` | `0.201137` | `+0.006597` | `0.8179` | `9/16` | `0.5631 / 0.3206` |
| `3b PC-WSC+DRQ` [`base`] | **`58.6586`** | **`1.156981`** | `0.000000` | **`0.5914`** | `2/16` | — |
| `3b PC-WSC+DRQ` [`torpor_freeze_3b`] | `83.5948` | `1.452216` | `+0.295235` | `0.5574` | `2/16` | — |
| `3b PC-WSC+DRQ` [`best_wt_3b`] | `93.5048` | `1.664064` | `+0.507083` | `0.5174` | `2/16` | — |

The falsification at both bitwidths is mechanistically clean. Unmodified `base + 3b PC-WSC+DRQ` (`KLD 1.1570`, `PPL 58.66`) outperforms every 3-bit RTN variant (including Hard-SHY `1.6794 / 76.45` and `best_wt_3b` RTN `2.2396 / 120.91`) by more than `0.52` KLD, and placing `best_wt_3b` (`BF16 KLD 1.3188`) ahead of `3b PC-WSC+DRQ` adds `+0.5071` KLD because `PC-WSC+DRQ` faithfully tracks the already-drifted `W_WT` matrix rather than `W_orig`.

---

## Stage P3: Bidirectional Braid, Exact All-Layer Commutator, and Zero-Drift Check

Across all 22 physical layers (154 decoder linear weights), the exact operator commutator `||W_{WT->REM} - W_{REM->WT}||` at `(wt_safe_1, eps*=0.30, k=64)` has `max_abs = 0.003906` (`qkv: 0.001953`, `o: 0.003906`, `gateup: 0.003906`, `down: 0.001953`) and `rel_frob = 0.001580` (`0.158%`).

| Regime | `base` KLD | `wt_safe_1` KLD | `rem_only` KLD | `WT->REM` KLD (DreamAmp) | `REM->WT` KLD (DreamAmp) | `WT->randREM` KLD (DreamAmp) | 2x2 Interaction (`WT->REM`) | Order Diff KLD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | `0.00000` | `0.05031` | `0.02225` | `0.07026 (0.5236)` | `0.07004 (0.5244)` | `0.06690 (0.6021)` | `-0.002300` | `0.000221` |
| **4b RTN** | `0.47453` | `0.45834` | `0.57794` | `0.53784 (0.6291)` | `0.51476 (0.6270)` | — | `-0.023903` | `0.023078` |
| **4b PC-WSC+DRQ** | `0.19454` | `0.20114` | **`0.19735`** (`0.5368`) | `0.21001 (0.5259)` | `0.21829 (0.5105)` | `0.20804 (0.5703)` | `+0.006062` | `0.008276` |
| **3b RTN** | `3.59069` | `2.91735` | `3.67264` | `2.68033` | `2.73567` | — | **`-0.318973`** | `0.055340` |

Two contrasting secondary signals emerge from the 2x2 factorial table:

1. In uncompensated **3-bit RTN**, composing `WT-NREM` with `REM(0.30)` produces genuine sub-additive synergy (`interaction_delta_kld = -0.3190`), driving `WT->REM` (`2.6803`) below `wt_safe_1` alone (`2.9174`) even though `rem_only` alone slightly raises 3-bit RTN KLD (`3.6726`).
2. In **4-bit `PC-WSC+DRQ`** (exploratory, not preregistered), dropping `WT-NREM` altogether and applying `rem_only(eps*=0.30)` directly before `PC-WSC+DRQ` achieves `KLD = 0.19735` (`+0.00281` vs base `0.19454`), `PPL = 31.8948`, `DreamAmp = 0.5368` (`-10.0%` vs base `0.5963`), and `AdvAmp = 0.2564` (`-3.6%` vs base `0.2661`), beating the full `WT x REM` braid on both KLD and adversarial stability while avoiding the `WT-NREM` drift overhead.

After all evaluations completed, bit-exact restoration of all 154 physical decoder weights passed with `weights_sha256_after == weights_sha256_before == f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415`.

---

## Execution Provenance, Compute Spend, and NVML Telemetry

Because `ONE-PASS PC-WSC+DRQ` across ten full 3B `(arm, bit)` pairs takes `667.4s` (`11.1 min`) on a single L4 GPU, running `P0 + P2 + P1c-rtn` (`15.6 min`) and `PC-WSC+DRQ + P3` (`16.5 min`) inside one 25-minute container would exceed the container timeout. Stage 1 (`6b1ec04dcc12545d6566cc8c`) was therefore cancelled cleanly after sealing `stage_p0_parity.json`, `stage_p2_rem_ladder.json`, and `stage_p1c_uncapped_rtn.json`, and Stage 2 (`6b1ec62483f78225c4a2cb98`) ran in verified resume mode (`--resume-from-dir`), cryptographically verifying every Stage-1 self-hash, the locked preregistration SHA-256, `weights_sha256_before`, calibration/evaluation token SHAs, and `torpor_gamma` parity before completing `stage_p1c_pcwsc_uncapped.json`, `stage_p3_braid.json`, and `SHA256SUMS`.

All compute runs on `1x NVIDIA L4` (`$0.80/hr`, active running seconds billed; scheduling seconds unbilled) are accounted for below:

| Job | Status | Running Secs | `compute_spend_usd` | Role |
| --- | --- | ---: | ---: | --- |
| `6b1eb917cc12545d6566c6ae` (`v1`) | `CANCELED` | `1,188` (observed lower bound) | `$0.264000` | Prior disk-Z-cache run cancelled prior to RAM-first v2 redesign (no receipts used) |
| `6b1ec03383f78225c4a2c5af` | `ERROR` (exit 126) | `0` | `$0.000000` | Shell argument quoting error prior to Python startup |
| `6b1ec04dcc12545d6566cc8c` (`Stage 1`) | `CANCELED` | `1,312` (observed lower bound) | `$0.291556` | Sealed `P0`, `P2`, and `P1c-rtn` receipts |
| `6b1ec62483f78225c4a2cb98` (`Stage 2`) | `COMPLETED` | `1,269` (HF API exact) | `$0.282000` | Cryptographically resumed; sealed `P1c-pcwsc`, `P3`, and `SHA256SUMS` |
| **Productive Stage 1 + Stage 2** | — | **`2,581`** | **`$0.573556`** | Complete 5-receipt verified dataset |
| **Total All Jobs** | — | **`3,769`** | **`$0.837556`** | Full end-to-end campaign spend including cancelled `v1` |

NVML board-level GPU power telemetry (`nvmlDeviceGetPowerUsage`, sampled at `10 Hz` with trapezoidal wall-time integration; **board-level GPU power only — excludes host CPU, DRAM, NIC, storage, and datacenter PUE overhead**):

- **Stage 1 (at `stage_p1c_uncapped_rtn.json` flush, `+935.8s`, `9,276` samples):** `nvml_avg_power_w = 61.438 W`, `nvml_peak_power_w = 77.464 W`, `energy_wh_run = 15.97045 Wh`, `energy_j_per_tok = 0.080661 J/tok`, `energy_tok_per_j = 12.3975 tokens/J`, `peak_vram_nvml_gib = 20.474 GiB` (`peak_vram_torch_gib = 18.722 GiB`).
- **Stage 2 (at `stage_p3_braid.json` completion, `+1,241.5s`, `12,320` samples):** `nvml_avg_power_w = 63.174 W`, `nvml_peak_power_w = 79.080 W`, `energy_wh_run = 21.78540 Wh`, `energy_j_per_tok = 0.168469 J/tok`, `energy_tok_per_j = 5.9358 tokens/J`, `peak_vram_nvml_gib = 20.494 GiB` (`peak_vram_torch_gib = 18.722 GiB`).

---

## Scope Limits and Next-Scale Guidance

These conclusions are scoped to a single looped 3B model (`Nanbeige/Nanbeige4.3-3B`), WikiText-2 calibration/evaluation splits (`16,384` tokens each), synthetic dream and embedding-perturbation probes, and a 16-item deterministic exact-answer check suite. Within that scope, the preregistered evidence yields a concrete architectural decision for larger H200-scale follow-on work (e.g. `Qwen4-35B-A3B`): do **not** stack pre-quantisation `WT-NREM` ahead of `PC-WSC+DRQ`, as curvature-compensated quantisation already dominates it at both 4-bit and 3-bit; instead, evaluate standalone orthogonalised `REM(eps in [0.15, 0.30], k=64)` paired directly with standard `PC-WSC+DRQ` as a lightweight spectral regulariser against out-of-distribution and perturbation amplification.

## Offline Verification

```bash
cd studies/sleep-consolidation-nanbeige43-part2b
bash check.sh
```

`check.sh` enforces zero bare `assert` statements across `python/*.py`, validates `SHA256SUMS`, runs `python/verify_sleep_part2b_receipts.py` and `python/test_mutants.py` (`23/23` receipt-tamper mutants + `215/215` single-site AST mutants, `100%` killed) across `-I -B`, `-I -O -B`, and `-I -B -W error` with byte-identical JSON parity, and verifies a clean bytecode-free study tree.
