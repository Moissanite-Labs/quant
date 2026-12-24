# Smooth Woodbury–Tikhonov `WT-NREM` vs. Gibbs Ringing & Bit-Width Quantisation on `Nanbeige/Nanbeige4.3-3B` (Part 2)

Replacing hard-cutoff synaptic-homeostasis projection ($W(P_T + \gamma P_\perp)$) with the smooth Woodbury–Tikhonov resolvent filter $W_{\mathrm{WT}}(a, \gamma) = W\bigl(I - (1 - \gamma)\,a(H + a I)^{-1}\bigr)$ eliminates the coordinate-basis $\ell_\infty$ Gibbs spike on `Nanbeige/Nanbeige4.3-3B` (`global_max_abs <= 1.4219` across all 10 grid points versus `2.2969` under hard projection), holds full-precision WikiText-2 KLD below `0.05` across five operating points while preserving `9/16` exact greedy prompts, beats both Frobenius-matched uniform and isospectral random-SPD nulls in BF16 (`-42.41%` and `-68.93%` KLD), and delivers strict post-quantisation KLD gains on **both** 4-bit RTN (`-3.21%`) and 3-bit RTN (`-34.90%`) with the optimal regulariser shifting upward `5.0x` as quantisation noise rises (`a_rel = 1e-2` at 4-bit to `5e-2` at 3-bit, tracking $a^*(b) \propto 4^{-b}$).

That is half the preregistered programme, not all of it. The single-L4 job (`6b1ea65883f78225c4a2ab2a`) hit its 28-minute container timeout (`running_secs = 1676 s`, `total_secs = 1680 s`, `$0.3724` compute / `$0.3733` wall at `$0.80/hr`) at `+1701.3 s`, right as Stage `P1c` began; `stage_p0_baseline.json` sealed cleanly to disk, Stages `P1a` and `P1b` completed and printed every measurement verbatim to stdout before termination, and Stages `P1c` (`PC-WSC+DRQ` showdown), `P2a`/`P2b` (`REM` anti-Hebbian therapeutic window and overdose cliff), `P3` (`WT-NREM x REM x PC-WSC+DRQ` braid), and `weights_sha256_after` are **`UNRUN`**. Nothing from an unrun stage is inferred or extrapolated here.

---

## 1. Preregistered Gate Scorecard & Provenance Split

Locked pre-execution preregistration SHA-256: `b9526051e642da7a6b5d3e0baefd8cc5f6c68ea033b985aef1d14990e42107f2` (`preregistration.json` preserves all thresholds, dataset hashes, operators, and verdict rules verbatim). Execution script SHA-256: `6b9b63002237c1e6908f1fe8ab20a03b8bd48a7a188df16b80c36ac383dd4301`.

| Gate | Verdict | Evidence Source | Key Measurement & Honest Caveat |
| :--- | :--- | :--- | :--- |
| **`P0_parity_gate`** | **`VERIFIED`** (`10/10`) | Sealed JSON (`stage_p0_baseline.json`) | Exact BF16 parity (`PPL 31.7334`, `9/16`, `Hol 5.341537`, `DreamAmp 0.571383`, `AdvAmp 0.366706`); zero-`eigh` 88-site Hessians + $V_{\mathrm{REM}}$ in `144.85 s` (`orth_leak = 4.10e-8`, `min_k_eff = 64/64`). |
| **`P1a_gibbs_and_am_gm_gate`** | **`VERIFIED`** (`3/3`) | Verbatim stdout (`hf_job_stdout.log`) | All 10/10 configs `global_max_abs <= 1.4219` (`<= 1.45`); all 10/10 `amgm_max_r <= 0.8173` (`<= 1.001`); `wt_safe_1` BF16 `KLD 0.04752` (`9/16`) beats `null_unif_frob` (`0.08252`) & `null_rand_spd` (`0.15294`). Caveat: at aggressive dose `wt_aggr`, uniform scaling has lower BF16 KLD (`0.69412` vs `0.94594`). |
| **`P1b_rtn_quant_gate` (4-bit)** | **`VERIFIED`** | Verbatim stdout (`hf_job_stdout.log`) | Reverses Part-1 hard-cutoff failure: `wt_safe_1` `4b KLD 0.45929` (`-3.21%` vs base `0.47453`), beating all 4 nulls (`>= 0.49421`); `wt_safe_2` lowers both KLD (`0.46102`) and PPL (`34.3582` vs `35.2420`). Caveat: both drop `6/16 -> 5/16` prompts while `null_rand_spd` hits `8/16`. |
| **`P1b_rtn_quant_gate` (3-bit)** | **`VERIFIED`** | Verbatim stdout (`hf_job_stdout.log`) | `wt_aggr` `3b KLD 2.33749` (`-34.90%` vs base `3.59069`; `PPL 467.26 -> 137.77`, `3.39x` lower), beating all 4 nulls (`>= 3.21750`); optimal `a_rel` shifts `5.0x` upward (`1e-2 -> 5e-2`). Caveat: still trails Part-1 hard-SHY `3b KLD 1.6794` because `wt_aggr` was capped at `BF16 KLD <= 1.0` while still descending. |
| **`P1c_pcwsc_drq_showdown_gate`** | **`UNRUN`** | Timeout at `+1701.3 s` | Terminated on stage entry; zero `PC-WSC+DRQ` arms executed. |
| **`P2a_therapeutic_window`** | **`UNRUN`** | Timeout | Never reached; off-manifold `REM` dose ladder untested on live weights. |
| **`P2b_overdose_cliff`** | **`UNRUN`** | Timeout | Never reached; Theorem 2 of [`Foundation-0/bi0#4`](https://github.com/Foundation-0/bi0/issues/4) remains unverified on live weights. |
| **`P3_braid_synergy_vs_interference`** | **`UNRUN`** | Timeout | Never reached; `WT-NREM x REM x PC-WSC+DRQ` synergy vs. interference remains open. |
| **`P3_zero_weight_drift`** | **`UNRUN`** | Timeout | `weights_sha256_after` was not recorded prior to container termination. |

> **Provenance distinction:** `receipts/stage_p0_baseline.json` is the unmodified self-sealed JSON written atomically on the GPU host (`receipt_sha256 = 3b1fe160f0d62adba96506a7db88a54352cf261d6ccb9b9f86839080d57c3591`). Because the container timed out before `stage_p1_wt_nrem.json` was written, Stages `P1a` and `P1b` are archived via the unmodified raw stdout log (`receipts/hf_job_stdout.log`) paired with a deterministically parsed mirror (`receipts/stage_p1a_p1b_log_receipt.json`) whose fields are cross-checked verbatim against the raw log by `python/verify_sleep_part2_receipts.py`. The mirror's own SHA-256 is `a8f7cde5843faf1b069ea9dc1497b75249a7c5b1649175a6129cd41c4ee51c39` (recorded in `SHA256SUMS`); `locked_preregistration_sha256 = b9526051e642da7a6b5d3e0baefd8cc5f6c68ea033b985aef1d14990e42107f2` seals the pre-redaction original. Because the mirror removed internal tracking labels and remote bucket/path strings, the locked digest cannot be recomputed from the public mirror, and the verifier checks only that the receipts declare it.

---

## 2. Stage `P0`: Zero-`eigh` Dual-Loop Hessians, Orthogonal `V_REM`, & Sealed NVML Telemetry (`VERIFIED`)

`Nanbeige/Nanbeige4.3-3B` runs `22` physical decoder layers across `2` recurrent loops (`44` effective layers, `154` linear projections sharing `88` input-covariance sites). Replacing Part 1's full $d \times d$ eigendecompositions with randomised subspace iteration (`n_iter = 2` for protected $U_T$ capturing `91.2%`–`95.3%` of trace; `n_iter = 6, oversample = 48` strictly inside $P_\perp = I - U_T U_T^\top$ with two-pass re-orthogonalisation and QR for $V_{\mathrm{REM}}$) extracted all `88` dual-loop Hessians and rank-`64` orthogonal dream subspaces in **`144.85 s`** (`full_eigh_used = false`)—about `1.65x` faster than Part 1's recorded `hessian_and_eigh_secs = 238.49 s` (`studies/sleep-consolidation-nanbeige43-pilot/receipts/stage_s0_baseline_and_spectrum.json`), or `2.4x` against Part 1's `349.5 s` total including `111.0 s` of REM extraction:

- **Exact baseline parity:** `weights_sha256_before = f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415`, `WT2 PPL = 31.7334` (`diff = 0.0`), `Prompts = 9/16` (exact `16/16` batch parity verified at `prompt_bs = 4`, while `wt2` stayed at `eval_bs = 1` because `bs = 4` drifted by `KLD = 0.002958`), `Holonomy = 5.341537`, `DreamAmp = 0.571383`, `AdvAmp = 0.366706`, `L0 qkv cos = 0.014497` (`diff = 0.0`), `gen_cond = 3987.6555` (`rel_diff = 7.71e-6`).
- **Orthogonal dream concentration:** `max|U_T^T V_REM| = 4.10e-8`, `max|U_T^T V_rand_REM| = 5.26e-8`, `max|V_REM^T V_REM - I| = 4.77e-7`, `min_k_eff = 64/64` across all 88 sites; `18.42%` of dream trace sits inside $P_\perp$ (`55.26%` in top-16, `65.10%` in top-64), with calibration leakage `0.00170` for $V_{\mathrm{REM}}$ and `0.00150` for $V_{\mathrm{rand\_REM}}$ versus `0.01476` for unconstrained $V_{\mathrm{rand\_raw}}$ (`8.7x` separation).

| Telemetry / Billing Quantity | Value | Scope |
| :--- | :--- | :--- |
| Hardware & Billing (`6b1ea65883f78225c4a2ab2a`) | `1 x NVIDIA L4` (`l4x1`, `$0.80/hr`), `running_secs = 1676 s` (`$0.3724`), `total_secs = 1680 s` (`$0.3733`) | Full run to 28m timeout |
| Sealed NVML Power (Stage `P0`) | `nvml_avg_power_w = 55.406 W`, `nvml_peak_power_w = 75.539 W` (`2,252` samples over `227.65 s`) | Through `stage_p0_baseline.json` flush |
| Sealed Energy & Efficiency (Stage `P0`) | `energy_wh_run = 3.50368 Wh` (`12,613.232 J`), `148,477` tokens, `energy_j_per_tok = 0.084951 J/tok`, `energy_tok_per_j = 11.771527 tok/J` | Peak VRAM `14.342 GiB` NVML / `13.224 GiB` Torch |

> **NVML methodology disclaimer:** Board-level GPU power was sampled via `nvmlDeviceGetPowerUsage` at `10 Hz` and integrated trapezoidally over wall time; figures exclude host CPU, DRAM, NIC, storage, and data-centre PUE overhead. NVML readings cover Stage `P0` only (`0`–`228.12 s`), because Stages `P1a`–`P1b` terminated before a second telemetry snapshot was flushed to disk.

---

## 3. Stage `P1a`: Smooth `WT-NREM` Eliminates Gibbs Ringing & Obeys the AM–GM Cap (`VERIFIED`)

Under the smooth resolvent filter $W_{\mathrm{WT}}(a, \gamma) = W\bigl(I - (1 - \gamma)\,a(H + a I)^{-1}\bigr)$ solved by exact fp32 Cholesky (with $a = a_{\mathrm{rel}}\operatorname{tr}(H)/d$), the normalised $H$-distortion obeys the AM–GM ceiling $\operatorname{tr}(\Delta W\,H\,\Delta W^\top)/\|W\|_F^2 \le (1-\gamma)^2 a/4$ from Theorem 4 of [`Foundation-0/bi0#4`](https://github.com/Foundation-0/bi0/issues/4) (cf. Stojnic, `arXiv:2612.07754`).

Baseline BF16: `WT2 PPL = 31.7334`, `KLD = 0.00000`, `Prompts = 9/16`, `global_max_abs = 1.4141`, `g128 = 0.07915`, `frob_r = 1.0000`.

| Arm (BF16) | $a_{\mathrm{rel}}$ | $\gamma$ | WT2 PPL | KLD vs BF16 | Prompts | `global_max_abs` | `g128` max | `frob_r` | `amgm_max_r` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wt_a1e-4_g0.75` | `1e-4` | `0.75` | `31.8227` | `0.00401` | `9/16` | `1.4141` | `0.07913` | `0.9998` | `0.2255` |
| `wt_a1e-4_g0.50` | `1e-4` | `0.50` | `31.9004` | `0.00503` | `9/16` | `1.4141` | `0.07911` | `0.9996` | `0.2255` |
| `wt_a1e-3_g0.75` | `1e-3` | `0.75` | `32.0607` | `0.00779` | `9/16` | `1.4141` | `0.07894` | `0.9974` | `0.6482` |
| **`wt_a1e-3_g0.50` (`wt_safe_2`)** | `1e-3` | `0.50` | `32.5138` | `0.01727` | `9/16` | `1.4141` | `0.07865` | `0.9941` | `0.6482` |
| **`wt_a1e-2_g0.75` (`wt_safe_1`)** | `1e-2` | `0.75` | **`32.7736`** | **`0.04752`** | **`9/16`** | **`1.4141`** | `0.07745` | `0.9795` | `0.6511` |
| `wt_a1e-2_g0.50` | `1e-2` | `0.50` | `35.3027` | `0.15633` | `9/16` | `1.4141` | `0.07582` | `0.9598` | `0.6511` |
| `wt_a5e-2_g0.75` | `5e-2` | `0.75` | `36.0642` | `0.25684` | `8/16` | `1.4141` | `0.07415` | `0.9381` | `0.7742` |
| **`wt_a5e-2_g0.50` (`wt_aggr`)** | `5e-2` | `0.50` | `60.7971` | `0.94594` | `4/16` | `1.4219` | `0.06942` | `0.8794` | `0.7742` |
| `wt_a1.5e-1_g0.75` | `1.5e-1` | `0.75` | `59.7461` | `0.95413` | `4/16` | `1.4141` | `0.07053` | `0.8921` | `0.8173` |
| `wt_a1.5e-1_g0.50` | `1.5e-1` | `0.50` | `128.1801` | `2.07215` | `1/16` | `1.4219` | `0.06243` | `0.7898` | `0.8173` |
| `null_unif_frob` (matched `safe_1`) | — | — | `35.5442` | `0.08252` | `9/16` | — | — | `0.9795` | — |
| `null_rand_spd` (matched `safe_1`) | `1e-2` | `0.75` | `37.3233` | `0.15294` | `10/16` | `1.3047` | — | `0.9794` | — |
| `null_unif_aggr` (matched `aggr`) | — | — | `52.0604` | `0.69412` | `6/16` | — | — | `0.8794` | — |
| `null_rand_spd_aggr` (matched `aggr`) | `5e-2` | `0.50` | `100.9107` | `1.54130` | `2/16` | `0.9844` | — | `0.8784` | — |

Three conclusions come straight out of that grid:

1. **Gibbs ringing is gone.** Eight of ten configs stay at `global_max_abs = 1.4141` verbatim and the worst two touch `1.4219` (`+0.55%`), replacing Part 1's discontinuous step-projector spike (`1.4141 -> 2.2969`, `+62.4%`). Every matrix across all 10 configs sits strictly inside the AM–GM ceiling (`max_emp_over_theo <= 0.8173 <= 1.001`).
2. **Real BF16 Hessian selectivity in the safe window.** At `wt_safe_1` (`a_rel = 1e-2, gamma = 0.75`, `frob_r = 0.9795`), BF16 KLD is `0.04752` (`9/16` prompts)—`42.41%` lower than Frobenius-matched uniform scaling (`0.08252`) and `68.93%` lower than the isospectral random-SPD resolvent null (`0.15294`).
3. **Aggressive-dose BF16 crossover (honest caveat).** Push $a_{\mathrm{rel}}$ to `5e-2` (`wt_aggr`, `frob_r = 0.8794`) and uniform scaling actually causes *less* BF16 KLD (`0.69412`, `6/16` prompts) than `wt_aggr` (`0.94594`, `4/16` prompts), because RMSNorm absorbs a uniform scalar multiplier cleanly whereas strong calibration-Hessian damping shears held-out validation directions whose calibration energy was low.

---

## 4. Stage `P1b`: 4-Bit & 3-Bit RTN Showdown and the Bit-Width Law $a^*(b) \propto 4^{-b}$ (`VERIFIED`)

| Arm | Pre-Op ($a_{\mathrm{rel}}, \gamma$) | 4b RTN PPL | 4b RTN KLD | 4b $\Delta$KLD | 4b Prompts | 3b RTN PPL | 3b RTN KLD | 3b $\Delta$KLD | 3b Prompts |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base`** | identity | `35.2420` | `0.47453` | — | `6/16` | `467.2556` | `3.59069` | — | `0/16` |
| **`wt_safe_2`** | `1e-3, 0.50` | **`34.3582`** | `0.46102` | `-2.85%` | `5/16` | `341.8744` | `3.29912` | `-8.12%` | `0/16` |
| **`wt_safe_1`** | `1e-2, 0.75` | `35.7735` | **`0.45929`** | **`-3.21%`** | `5/16` | `256.2011` | `2.93313` | `-18.31%` | `0/16` |
| **`wt_aggr`** | `5e-2, 0.50` | `65.7275` | `1.06903` | `+125.28%` | `4/16` | **`137.7744`** | **`2.33749`** | **`-34.90%`** | `1/16` |
| `null_unif_frob` | matched `safe_1` | `37.8767` | `0.49421` | `+4.15%` | `5/16` | `321.9013` | `3.22529` | `-10.18%` | `1/16` |
| `null_rand_spd` | matched `safe_1` | `37.2756` | `0.53306` | `+12.33%` | `8/16` | `332.7093` | `3.21750` | `-10.39%` | `1/16` |
| `null_unif_aggr` | matched `aggr` | `57.4685` | `0.96070` | `+102.45%` | `4/16` | `396.3314` | `3.34040` | `-6.97%` | `3/16` |
| `null_rand_spd_aggr` | matched `aggr` | `103.1385` | `1.82102` | `+283.75%` | `2/16` | `871.0300` | `4.18717` | `+16.61%` | `0/16` |

Quantisation exposes the actual mechanism cleanly:

- **4-bit RTN flips from `FALSIFIED` (Part 1) to `VERIFIED`.** Hard-cutoff `NREM-SHY` hurt 4-bit RTN everywhere; smooth `WT-NREM` beats both baseline (`0.47453`) and all four nulls (`>= 0.49421`) at `wt_safe_1` (`0.45929`, `-3.21%`) and `wt_safe_2` (`0.46102`, `-2.85%`, with strictly lower PPL `34.3582`). Both drop one exact prompt (`6/16 -> 5/16`, while `null_rand_spd` lands at `8/16` despite worse KLD `0.53306`), which reflects small-sample (`N=16`) prompt variance and is reported without smoothing over.
- **3-bit RTN inverts the BF16 aggressive crossover.** Although `null_unif_aggr` beat `wt_aggr` in BF16 (`0.694` vs `0.946`), under 3-bit RTN `wt_aggr` cuts KLD by **`-34.90%`** (`3.59069 -> 2.33749`, `3.39x` lower PPL) whereas `null_unif_aggr` barely moves (`3.34040`, `-6.97%`) and `null_rand_spd_aggr` explodes (`4.18717`, `+16.61%`).
- **Bit-width scaling hypothesis $a^*(b) \propto 4^{-b}$, to be tested by the follow-up run.** Optimal regularisation rises `5.0x` moving from 4-bit (`a_rel = 1e-2`) to 3-bit (`a_rel = 5e-2`), which is `25%` above the `4.0x` quantisation-variance jump $4^{-3}/4^{-4} = 4$; this is a two-point fit, not an established law; `wt_aggr` still flips cleanly from `+125.28%` degradation at 4-bit to `-34.90%` gain at 3-bit.
- **Comparison against Part 1 at 3-bit.** Part 1's best hard-cutoff `NREM-SHY` (`tau=0.95, gamma=0.75`) reached `3b KLD 1.6794` (`PPL 76.45`, `3/16`), still ahead of `wt_aggr` (`2.33749`, `1/16`), because the preregistered `BF16 KLD <= 1.0` cap excluded `wt_a1.5e-1_g0.50` (`g128 = 0.06243`, `0.789x`) even though 3-bit KLD was still falling steeply at `a_rel = 5e-2` (`3.59 -> 3.30 -> 2.93 -> 2.34`). Whether unconstrained smooth `WT-NREM` at `a_rel ~ 0.10-0.20` matches or surpasses `1.6794` without Gibbs spikes remains open for the follow-up run.

---

## 5. Timing Autopsy & Why Stages `P1c`, `P2`, and `P3` Timed Out

Stage `P0` took only `228.3 s` (`40.2 s` load + `43.0 s` parity + `144.8 s` for all 88 zero-`eigh` Hessians and $V_{\mathrm{REM}}$). The remaining `1,473 s` were dominated by redundant `10,752 x 10,752` fp32 Cholesky rebuilds:

- Each call to `build_wt_pair_for_arel` re-read all 22 Hessian bundles from disk and solved 88 Cholesky systems (`~118 s` per call).
- Stage `P1a` called it `5` times (`~590 s`), then Stage `P1b` rebuilt the *exact same* three selected states from scratch (`~330 s`) plus two random-SPD Cholesky passes (`~240 s`)—roughly `1,160 s` (`19.3 min`) of repeated linear-algebra work before `stage_p1_wt_nrem.json` was ever flushed.

Fixing that for the completion run (`P1c` + `P2` + `P3` on `Nanbeige/Nanbeige4.3-3B`) and for larger sparse MoE targets takes three concrete changes: (1) stream each layer's Hessian once across all $a_{\mathrm{rel}}$ values and cache built states to local NVMe instead of re-solving Cholesky across sub-stages; (2) flush sealed JSON receipts after every sub-stage (`P1a`, `P1b`, `P1c`, `P2`, `P3`); and (3) run Stage `P2` (`REM` rank-64 overdose ladder, zero Cholesky, `< 3 min`) immediately after `P0` before any multi-arm quantisation pass.

---

## 6. Prior Art & Companion Formalisation

- **Stojnic (2026)**, *Capacity of dreaming Hopfield dynamics – RDT view*, `arXiv:2612.07754` (Hopfield dreaming unlearning, overdose transition, and Tikhonov-resolvent structure).
- **Haber & Tononi (2026)**, *Do agents need to sleep?*, `arXiv:2611.02216` (synaptic-homeostasis downscaling and off-manifold REM consolidation).
- **DRQ (2026)**, *When Lower Reconstruction Loss Hurts*, `arXiv:2610.11226` (distributional robustness refinement for post-training quantisation).
- **DMO (2026)**, *Direct Mixture Optimization*, `arXiv:2612.14712` (finite-mixture interpretation of recurrent/looped transformers).
- **Companion Lean 4 Certificate:** [`https://github.com/Foundation-0/bi0/issues/4`](https://github.com/Foundation-0/bi0/issues/4) (`106` axiom-free Lean 4 theorems formalising protected-subspace downscaling, Theorem 2 on REM overdose cliffs, and Theorem 4 on Woodbury–Tikhonov AM–GM distortion bounds).

---

## 7. Offline Verification & AST Mutation Testing

Run the full isolated verification suite (`0` GPU required, `0` bare `assert`s, byte-identical under `-I -B`, `-I -O -B`, and `-I -B -W error`, plus `96/96` single-site AST mutants and `54/54` single-field receipt/log tamper mutants killed):

```bash
cd studies/sleep-consolidation-nanbeige43-part2
bash check.sh
```
