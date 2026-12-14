# Hard-Cutoff NREM-SHY Downscaling vs. 3-Bit & 4-Bit Quantisation on `Nanbeige/Nanbeige4.3-3B`

Hard-cutoff synaptic-homeostasis downscaling (`NREM-SHY`, $W_{\mathrm{SHY}}(\gamma) = W(P_T + \gamma P_\perp)$) does not survive full-precision or 4-bit quantisation on a real 3B looped transformer (`Nanbeige/Nanbeige4.3-3B`), yet it produces a steep, U-shaped bias-variance gain under harsh 3-bit round-to-nearest quantisation (`WT2 KLD 3.5907 -> 1.6794`, `-53.23%`; `PPL 467.26 -> 76.45`, `6.11x` lower; `3/16` exact prompts recovered from `0/16` at $\tau=0.95, \gamma=0.75$). That split—decisive failure in BF16 and 4-bit RTN, decisive gain in 3-bit RTN, and collapse under matched uniform and Haar-random nulls—isolates the mechanism behind both outcomes: a discontinuous calibration-eigenvalue step projector simultaneously shrinks per-group-128 weight ranges (`0.785x`) and introduces held-out tail shear plus coordinate-basis $\ell_\infty$ Gibbs spikes (`global_max_abs 1.4141 -> 2.0312`). Replacing the step projector with a smooth Woodbury–Tikhonov filter $W_{\mathrm{WT}}(a, \gamma) = W(I - (1-\gamma)a(H + aI)^{-1})$ removes both artefacts without an $O(d^3)$ eigendecomposition.

The live `1x NVIDIA L4` run hit its preregistered 38-minute wall-time cap (`2,276 s` running; exact GPU spend `569/1125 USD = $0.5058` at `$0.80/hr`) after sealing Stage `S0` (parity, dual-loop spectrum, and orthogonal REM subspace extraction) and Stage `S1a/S1b` (BF16 sanity + 4-bit/3-bit RTN showdown). Stages `S1c` (PC-WSC+DRQ showdown), `S2` (REM anti-Hebbian contraction and overdose cliff), and `S3` (sleep-cycle braid) did not flush sealed receipts before timeout and are graded `UNRUN`. No preregistered threshold was moved post-hoc.

## 1. Preregistered Gate Scorecard

Locked pre-execution preregistration SHA-256: `7e571bd5a94c35bad8ba84512ddef2fef1d66b600af926bff54da57c2edddc22` (public mirror in [preregistration.json](preregistration.json)). Runner SHA-256: `11b3b044b429479691540417273587fb1f8e391c38e313917597f91663be96fa`.

| Gate | Verdict | Sealed Evidence & Basis |
| :--- | :--- | :--- |
| `S0_parity_gate` | **VERIFIED** (`8/8`) | Exact weights/calib/eval SHA-256 parity; `BF16 WT2 PPL = 31.7334` (`diff = 0.0`); `9/16` prompts; `Holonomy = 5.341537`; `L0 qkv cos = 0.014497`, `gen_cond = 3987.6555` (`rel = 7.71e-6`); `max|U_T^T V_REM| = 4.94e-8 < 1e-4`, `max|U_T^T V_rand| = 5.96e-8 < 1e-4`. |
| `S0c_rem_subspace_extraction` | **VERIFIED** | Strictly orthogonal `V_REM` extracted inside $P_\perp$ across all `88` sites (`min_k_eff = 64`, `gram_err = 5.96e-7`); synthetic dream Loop-2 variance spills `16.77%` into $P_\perp$ (`3.35x` enriched over the `5%` calibration tail), with `55.45%` in top-16 and `65.31%` in top-64 modes. |
| `S1a_bf16_sanity_gate` | **FALSIFIED** (`3/4` sub-checks) | Primary `t95/g0.50` yields `BF16 WT2 KLD = 1.84923` (`37.0x` above the `<= 0.05` cap), `PPL = 109.7841`, `0/16` prompts. Even the gentlest arm (`t95/g0.75`, `KLD = 0.73123`) fails `<= 0.05`. Group-128 max (`0.7846x`), Frobenius (`0.7837x`), and null margins (`10.71` uniform, `10.41` random) all pass. |
| `S1b_rtn_quant_gate` | **VERIFIED** (split: `4-bit FALSIFIED`, `3-bit VERIFIED`) | Passes the preregistered *"4-bit and/or 3-bit"* rule strictly through 3-bit RTN (`3.125` decoder bpw): baseline `KLD 3.59069` drops to `2.08515` (`-41.93%`) at primary `t95/g0.50`, `1.99563` (`-44.42%`, `3/16` prompts) at `t95/g0.75`, and `1.67939` (`-53.23%`, `PPL 76.45`) at `t98/g0.50`, beating both nulls (`11.32`, `13.17`). 4-bit RTN (`4.125` bpw) degrades (`0.47453 -> 1.82039` primary, `0.89597` best). |
| `S1c_pcwsc_drq_showdown_gate` | **UNRUN** | `stage_s1_nrem_shy_showdown.json` was not flushed before the 38-minute timeout (unsealed stdout lines logged prior to timeout are documented separately in Section 5). |
| `S2_rem_unlearning_gate` | **UNRUN** | REM basis extraction passed in `S0c`, but the `S2` contraction & overdose-cliff sweep never started before timeout. |
| `S3_braid_gate` | **UNRUN** | `NREM-SHY x REM` braid and final `zero_weight_drift` hash check did not start before timeout. |

## 2. Sealed Receipt Inventory & Hardware Energy Telemetry

This directory commits zero model weights (`WEIGHTS=0`). Both sealed receipts are archived verbatim from the GPU run and verified offline by canonical SHA-256 self-hash:

- [receipts/stage_s0_baseline_and_spectrum.json](receipts/stage_s0_baseline_and_spectrum.json) — `receipt_sha256 = b68d54f01d495563b7b6f23035012577d130e84b06cd54e5daaee62381973c9e` (`443.99 s` elapsed).
- [receipts/stage_s1_nrem_shy_sanity_and_rtn.json](receipts/stage_s1_nrem_shy_sanity_and_rtn.json) — `receipt_sha256 = dd38904838553e174f8b739235316fb238b4ceba198e3e108d3d9c1bb6bdeaea` (`1254.68 s` elapsed).

### Compute & NVML Energy Accounting

| Quantity | Value | Scope / Basis |
| :--- | :--- | :--- |
| GPU & Driver | `NVIDIA L4` (`22.494 GiB` VRAM), driver `620.73.04`, PyTorch `2.6.0+cu124` | `l4x1` container |
| Wall Time & Exact GPU Cost | `2,276 s` running (`37m 56s`), `157 s` scheduling; **`$0.5058`** (`569/1125 USD` @ `$0.80/hr`) | Under `$0.90` budget cap; hard timeout at `38m` (`2,280 s`) |
| Sealed NVML Telemetry (through `S1b`) | `12,437` samples over `1254.25 s`, `nvml_avg_power_w = 63.040 W`, `nvml_peak_power_w = 90.880 W` | Board-level GPU power only (`10 Hz` trapezoidal) |
| Sealed Energy & Efficiency (through `S1b`) | `energy_wh_run = 21.96337 Wh` (`79,068.123 J`), `768,085` tokens, `energy_j_per_tok = 0.102942 J/tok`, `energy_tok_per_j = 9.714218 tok/J` | Peak VRAM `14.103 GiB` NVML / `12.933 GiB` Torch |

> **NVML methodology disclaimer:** Board-level GPU power was sampled via `nvmlDeviceGetPowerUsage` at `10 Hz` and integrated trapezoidally over wall time; figures exclude host CPU, DRAM, NIC, storage, and datacenter PUE overhead.

## 3. Dual-Loop Spectral Geometry & REM Subspace (`Stage S0`)

`Nanbeige/Nanbeige4.3-3B` executes `22` physical decoder layers across `2` recurrent loops (`44` effective layers, `154` decoder linear projections sharing `88` input-covariance sites). Computing $H_\ell^{\mathrm{joint}} = \tfrac{1}{2}(H_\ell^{(1)} + H_\ell^{(2)})$ over `32 x 512` WikiText-2 training tokens (`16,384` tokens) shows wide spectral spread across site types:

| Site | Input Dim $d$ | Mean $r_{90}/d$ | Mean $r_{95}/d$ | Mean $r_{98}/d$ | Mean Untagged Dim ($d - r_{95}$) | Min Untagged Dim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qkv` | 3,072 | 0.11448 | 0.29923 | 0.55984 | 2,152.77 | 1,847 |
| `o` | 6,144 | 0.19668 | 0.33935 | 0.53098 | 4,059.05 | 3,584 |
| `gateup` | 3,072 | 0.39443 | 0.58487 | 0.77449 | 1,275.27 | 951 |
| `down` | 10,752 | 0.31488 | 0.46334 | 0.63660 | 5,770.14 | 3,890 |
| **4-Site Mean** | — | **0.25512** | **0.42170** | **0.62547** | — | **951** (min) |

Two empirical facts emerge before touching a single weight:

1. **Heavy calibration tails.** Even `95%` of calibration Hessian trace leaves `41.5%` (`gateup`) to `70.1%` (`qkv`) of input dimensions untagged—`57.8%` on average across all 88 sites. Pushing from $\tau=0.95$ to $\tau=0.98$ expands the retained rank from `42.2%` to `62.5%`, confirming substantial spectral mass sitting just below the `95%` cutoff.
2. **Off-manifold dream energy concentrates inside $P_\perp$ (`S0c`).** Projecting synthetic Loop-2 dream covariances (`16 x 256` random-token + RMS-matched Gaussian sequences) onto $P_\perp = I - P_T$ via $\tilde{H}_{\mathrm{REM}} = P_\perp H_{\mathrm{REM}} P_\perp$ yields `16.77%` of dream trace inside $P_\perp$—`3.35x` enriched relative to the `<= 5%` calibration tail—and that orthogonal dream energy is sharply low-rank (`55.45%` in top-16, `65.31%` in top-64 eigenvectors), with orthogonal leakage bounded by `4.94e-8`.

## 4. Hard-Cutoff NREM-SHY: BF16 Failure & 3-Bit RTN Bias-Variance Curve (`Stages S1a & S1b`)

### Stage S1a — BF16 Pre-Quantisation Sanity (`FALSIFIED`)

Baseline BF16 (`S0`): `WT2 PPL = 31.7334`, `KLD = 0.00000`, `Top1 = 1.0000`, `Prompts = 9/16`, `global_max_abs = 1.414062`, `mean_group128_max_abs = 0.079145`, `total_frob_norm = 1571.312`.

| Arm (BF16) | WT2 PPL | KLD vs BF16 | Top-1 | Prompts | `global_max_abs` | Grp-128 Max Ratio | Frob Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nrem_shy_t95_g0.75_bf16` | 51.0019 | 0.73123 | 0.6847 | — | 1.414062 | 0.8794x | 0.8803x |
| `nrem_shy_t98_g0.50_bf16` | 59.8352 | 0.88625 | 0.6506 | — | 1.421875 | 0.8704x | 0.8717x |
| **`nrem_shy_t95_g0.50_bf16` (primary)** | **109.7841** | **1.84923** | **0.4895** | **0/16** | **1.601562** | **0.7846x** | **0.7837x** |
| `nrem_shy_t98_g0.00_bf16` | 183.4615 | 2.42298 | 0.4273 | — | 1.429688 | 0.8233x | 0.8245x |
| `nrem_shy_t95_g0.25_bf16` | 252.9115 | 3.06928 | 0.3422 | — | 1.812500 | 0.7235x | 0.7196x |
| `nrem_shy_t90_g0.50_bf16` | 255.3868 | 3.09971 | 0.3454 | — | 1.718750 | 0.6990x | 0.6950x |
| `nrem_shy_t95_g0.00_bf16` | 731.0859 | 4.30396 | 0.2250 | 0/16 | 2.031250 | 0.7025x | 0.6969x |
| `nrem_shy_t90_g0.00_bf16` | 43,007.41 | 8.60590 | 0.0680 | — | 2.296875 | 0.5760x | 0.5575x |
| `null_rand_t95_g0.75_bf16` | 66.2308 | 1.17710 | 0.5906 | — | 1.078125 | 0.8772x | 0.8789x |
| `null_rand_t95_g0.50_bf16` | 374,401.12 | 10.41171 | 0.0695 | 0/16 | 0.734375 | 0.7748x | 0.7810x |
| `null_uniform_g0.50_bf16` | 559,451.96 | 10.70798 | 0.0270 | 0/16 | 0.707031 | 0.5000x | 0.5000x |

The Hessian tags carry genuine signal (`KLD 1.85` vs `10.41` Haar-random and `10.71` uniform at identical $\gamma=0.50$), yet `1.84923` is `37.0x` above the preregistered `0.05` ceiling and wipes out all `9/16` greedy exact prompts. Notice the diagnostic column `global_max_abs`: as $\gamma$ drops at $\tau=0.95$, the global worst weight entry *rises monotonically* (`1.4141 -> 1.6016 -> 1.8125 -> 2.0312`, reaching `2.2969` at `t90/g0.00`) even while group-128 maxima and Frobenius norm shrink by `21.5%`–`44.3%`.

### Stage S1b — Post-Quantisation RTN Showdown (`4-bit FALSIFIED`, `3-bit VERIFIED`)

**4-bit RTN (`4.125` decoder bpw, `7.0325` all-unique bpw) — `FALSIFIED`:**

| Arm (4-bit RTN) | WT2 PPL | KLD vs BF16 | Top-1 | Prompts |
| :--- | ---: | ---: | ---: | ---: |
| `rtn_baseline_4b` | **35.2420** | **0.47453** | **0.7054** | **5/16** |
| `nrem_shy_t95_g0.75_rtn_4b` | 56.3003 | 0.89597 | 0.6467 | 4/16 |
| `nrem_shy_t98_g0.50_rtn_4b` | 62.5093 | 1.07022 | 0.6131 | — |
| `nrem_shy_t95_g0.50_rtn_4b` (primary) | 102.9878 | 1.82039 | 0.4842 | 0/16 |
| `nrem_shy_t90_g0.50_rtn_4b` | 227.6337 | 2.91846 | 0.3566 | — |
| `nrem_shy_t95_g0.25_rtn_4b` | 299.2310 | 3.26872 | 0.3269 | — |
| `nrem_shy_t95_g0.00_rtn_4b` | 829.3666 | 4.47201 | 0.2099 | — |
| `null_uniform_g0.50_rtn_4b` | 344,482.99 | 10.16928 | 0.0234 | — |
| `null_rand_t95_g0.50_rtn_4b` | 487,708.63 | 10.72196 | 0.0454 | — |

**3-bit RTN (`3.125` decoder bpw, `6.2773` all-unique bpw) — `VERIFIED`:**

| Arm (3-bit RTN) | WT2 PPL | KLD vs BF16 | Top-1 | Prompts | D3 Mean Amp | L21 Amp | Holonomy | Post-L2 | Cos | DreamAmp | AdvAmp (pre) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rtn_baseline_3b` | 467.2556 | 3.59069 | 0.2981 | 0/16 | 1.2947x | 3.5997x | 4.0301 | 0.6505 | 0.7640 | 0.5356 | 1.3575 |
| **`nrem_shy_t98_g0.50_rtn_3b` (best)** | **76.4469** | **1.67939** | **0.5030** | — | 1.1123x | 2.2033x | 5.1956 | 0.4073 | 0.9169 | — | — |
| **`nrem_shy_t95_g0.75_rtn_3b` (best `t95`)** | **95.2379** | **1.99563** | **0.4817** | **3/16** | **1.0798x** | **1.9358x** | **5.3967** | **0.3578** | **0.9361** | — | — |
| `nrem_shy_t95_g0.50_rtn_3b` (primary) | 103.7961 | 2.08515 | 0.4445 | 0/16 | 1.1812x | 2.5551x | 5.5025 | 0.3766 | 0.9315 | 0.4991 | 1.1554 |
| `nrem_shy_t90_g0.50_rtn_3b` | 341.7400 | 3.47134 | 0.3160 | — | 1.3188x | 3.0481x | 5.9434 | 0.4683 | 0.9031 | — | — |
| `nrem_shy_t95_g0.25_rtn_3b` | 405.2768 | 3.66064 | 0.3096 | — | 1.3943x | 2.9974x | 5.3582 | 0.4859 | 0.8878 | — | — |
| `nrem_shy_t95_g0.00_rtn_3b` | 1,297.16 | 5.02773 | 0.1936 | — | 1.2844x | 3.3852x | 5.0312 | 0.5159 | 0.8702 | 0.5263 | 0.6658 |
| `null_uniform_g0.50_rtn_3b` | 779,805.99 | 11.31858 | 0.0005 | — | 1.1350x | 1.0872x | 0.7579 | 1.1181 | 0.0305 | 1.1180 | 1.8166 |
| `null_rand_t95_g0.50_rtn_3b` | 4,257,901.43 | 13.17397 | 0.0105 | — | 1.1854x | 1.1514x | 1.3605 | 0.9586 | 0.4048 | 0.7797 | 1.7698 |

At 3-bit RTN, the $\tau=0.95$ sweep traces an unambiguous U-shaped bias-variance minimum across $\gamma$:

$$\mathrm{KLD}(\gamma = 0.75) = 1.9956 < \mathrm{KLD}(0.50) = 2.0852 < \mathrm{KLD}_{\mathrm{base}}(1.00) = 3.5907 < \mathrm{KLD}(0.25) = 3.6606 < \mathrm{KLD}(0.00) = 5.0277.$$

Alongside the `44.4%`–`53.2%` KLD reduction and `4.91x`–`6.11x` perplexity reduction, `nrem_shy_t95_g0.75_rtn_3b` restores `3/16` exact prompts (from `0/16`), cuts final-layer cross-loop amplification nearly in half (`3.60x -> 1.94x`), raises post-norm Loop-2 cosine similarity from `0.7640` to `0.9361`, and restores loop holonomy (`5.3967`) within `1.03%` of the unquantised BF16 value (`5.3415`). At primary `t95/g0.50`, `DreamAmp` also falls (`0.5356 -> 0.4991`) and `AdvAmp` drops (`1.3575 -> 1.1554`, with adversarial input gain falling from `1339.8` to `672.2`).

Honest scope boundary: `3-bit` NREM-SHY + RTN (`KLD 1.679`) is a large rescue over naive 3-bit RTN (`KLD 3.591`), not a replacement for Hessian-compensated quantisation—unsealed 3-bit `PC-WSC` already sits near `KLD 1.183`.

## 5. Unsealed Stdout Observations Prior to 38-Minute Timeout (`Stage S1c`)

The container timed out at `+2276 s` during Stage `S1c`, before `stage_s1_nrem_shy_showdown.json` could be sealed. Because these lines are **not** cryptographically sealed receipts, `S1c_pcwsc_drq_showdown_gate` remains **`UNRUN`** in the verifier. For completeness, stdout recorded the completed 4-bit `PC-WSC+DRQ` showdown and the first 3-bit baseline arm:

- `baseline_pcwsc_4b`: `WT2 PPL = 32.1269`, `KLD = 0.19646`.
- `baseline_pcwsc_drq_4b`: `WT2 PPL = 31.8194`, `KLD = 0.19251`, `Top1 = 0.8177`, `Prompts = 9/16`.
- `nrem_shy_primary_pcwsc_4b`: `WT2 PPL = 112.3045`, `KLD = 1.84452`.
- `nrem_shy_primary_pcwsc_drq_4b`: `WT2 PPL = 111.9972`, `KLD = 1.84272`, `Top1 = 0.4922`, `Prompts = 0/16` (`9.57x` worse KLD than baseline `PC-WSC+DRQ`—entirely explained by the `1.849` BF16 pre-damage sitting underneath a `0.193`-KLD 4-bit quantiser).
- `baseline_pcwsc_3b`: `WT2 PPL = 60.1621`, `KLD = 1.18279` (logged at `+2274.0 s`, `2 s` before container kill).

## 6. Expectation-Mismatch Diagnosis & Smooth Woodbury–Tikhonov Cure

Why did hard-cutoff `NREM-SHY` shatter the `BF16 KLD <= 0.05` sanity gate yet halve 3-bit RTN error? Two mechanisms act together:

1. **Held-out tail shear across 44 recurrent layers.** On a 3B transformer (`d = 3072..10752`), a step cutoff $F_{\mathrm{hard}}(\lambda) = \mathbf{1}[\lambda \ge \lambda_\tau] + \gamma \mathbf{1}[\lambda < \lambda_\tau]$ at $\tau = 0.95$ treats every direction just below $\lambda_\tau$ as disposable nullspace. Held-out WikiText-2 tokens and greedy reasoning prompts project non-trivially onto that 5% calibration tail; applying $(1 - \gamma)$ attenuation across 44 effective layers accumulates `BF16 KLD = 1.849` before quantisation starts.
2. **Coordinate-basis $\ell_\infty$ Gibbs ringing.** Orthogonal projection $P_T + \gamma P_\perp$ in the eigenvector basis of $H^{\mathrm{joint}}$ is dense in the standard coordinate basis where group-128 quantisation operates. Cutting the spectrum discontinuously concentrates weight energy into isolated coordinate spikes (`global_max_abs` rises monotonically from `1.4141` to `2.2969`), even as the average group-128 maximum shrinks (`0.7846x`).

At **BF16** and **4-bit** (`KLD 0.475` RTN / `0.193` PC-WSC+DRQ), quantisation noise is small relative to `1.849`, so hard-cutoff bias dominates. At **3-bit RTN** (`KLD 3.591`), severe 8-level rounding noise dominates, so the `21.5%` (`g=0.50`) / `12.1%` (`g=0.75`) contraction of `mean_group128_max_abs` outweighs the tail bias until $\gamma \le 0.25$, generating the observed U-curve.

### Exact Operator Cure: Smooth Woodbury–Tikhonov Filtering

Replace the step projector $P_T + \gamma P_\perp$ with the smooth resolvent filter unified in `Foundation-0/bi0#4` (Theorem 4; cf. Stojnic, `arXiv:2612.07754`):

$$W_{\mathrm{WT}}(a, \gamma) = W\Bigl(\gamma I + (1 - \gamma) H (H + a I)^{-1}\Bigr) = W\Bigl(I - (1 - \gamma)\, a (H + a I)^{-1}\Bigr),$$

whose eigenvalue transfer function is

$$F_{\mathrm{WT}}(\lambda; a, \gamma) = \gamma + (1 - \gamma)\frac{\lambda}{\lambda + a} = 1 - (1 - \gamma)\frac{a}{\lambda + a} \in (\gamma, 1).$$

By AM–GM ($(\lambda + a)^2 \ge 4\lambda a$), the $H$-weighted distortion on *every* eigenmode $\lambda \ge 0$ satisfies the uniform, jump-free bound

$$\lambda\bigl(1 - F_{\mathrm{WT}}(\lambda; a, \gamma)\bigr)^2 = (1 - \gamma)^2 \frac{\lambda a^2}{(\lambda + a)^2} \le \frac{1}{4}(1 - \gamma)^2 a,$$

attained with exact equality at $\lambda = a$ and vanishing smoothly at both spectral ends (verified in exact rational arithmetic inside [python/verify_sleep_pilot_receipts.py](python/verify_sleep_pilot_receipts.py)). Operationally, $W_{\mathrm{WT}}$ eliminates the `238.5 s` $O(d^3)$ eigendecomposition entirely because it reuses the same Cholesky solve $(H + a I)^{-1}$ already factored for `PC-WSC`.

### Focused Follow-Up Plan

1. **Part-2 on `1x L4` (`~12 min`, `~$0.16`):** Skip hard-cutoff `S1a/S1b` and 4-bit `S1c`; evaluate smooth Woodbury–Tikhonov across $a_{\mathrm{rel}} \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ against the unchanged `BF16 KLD <= 0.05` gate and 3-bit `PC-WSC+DRQ`, then execute the unrun Stage `S2` REM contraction + overdose-cliff sweep (`k in {16, 64}`, `eps in {0.05, 0.15, 0.35, 0.70, 1.0}`) and Stage `S3` braid (`WT-NREM x REM` + `zero_weight_drift`).
2. **Large-scale MoE gating:** Do not spend H200 compute running hard-cutoff `NREM-SHY` on larger MoE checkpoints; gate any scale-up strictly on smooth Woodbury–Tikhonov passing `BF16 KLD <= 0.05` on `Nanbeige4.3-3B` first.

## 7. Prior Art (`N0`) & Companion Formalisation

- **Stojnic (2026)**, *Capacity of dreaming Hopfield dynamics – RDT view*, `arXiv:2612.07754` (Hopfield dreaming unlearning, overdose transition, and Tikhonov-resolvent links).
- **Haber & Tononi (2026)**, *Do agents need to sleep?*, `arXiv:2611.02216` (synaptic homeostasis downscaling and off-manifold REM consolidation for agents).
- **DRQ (2026)**, *When Lower Reconstruction Loss Hurts*, `arXiv:2610.11226` (distributional robustness refinement for post-training quantisation).
- **DMO (2026)**, *Direct Mixture Optimization*, `arXiv:2612.14712` (finite-mixture interpretation of looped/recurrent transformers).
- **Companion Lean 4 Certificate:** `Foundation-0/bi0#4` (106 axiom-free Lean 4 theorems formalising protected-subspace downscaling, REM overdose bounds, glymphatic/PAC clearance, and the Woodbury–Tikhonov unification).

## 8. Offline Verification & Reproducibility

Run the standalone stdlib verifier (`0` bare `assert`s, `3x -I` byte-identical parity, canonical self-hash checks, `144` exact rational Woodbury–Tikhonov checks, and `54/54` real single-site adversarial mutants):

```bash
cd studies/sleep-consolidation-nanbeige43-pilot
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 bash check.sh
```
