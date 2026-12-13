# Dual-Loop PC-WSC, DRQ, and DMO Quantisation Study on Nanbeige/Nanbeige4.3-3B

Quantising a looped transformer from Pass-1 activation statistics alone leaves nearly a third of its quantisation KL divergence on the table, because the same physical linear matrix traverses two starkly different activation distributions across its two loops. On live `BF16` weights of `Nanbeige/Nanbeige4.3-3B` (22 physical layers executed twice for 44 virtual layers, `4,169,800,704` unique parameters, `7,318,809,600` effective unrolled parameters, Apache-2.0), the input covariance at Layer 0 `qkv` switches from raw token embeddings on Loop 1 to a post-`RMSNorm` Layer-21 residual stream on Loop 2 (`cosine = 0.0145`, `13.70x` Frobenius shift and `92.74x` generalised spectral condition shift over a matched-N split-half Pass-1 null). Across all 88 input sites (`22` layers x `{qkv, o, gateup, down}`), the cross-loop Hessian shift reaches `2.2665x` the matched split-half null in trace-normalised Frobenius distance and `7.4373x` in generalised condition ratio (`87/88` sites above null).

Replacing Pass-1-only PC-WSC with Joint Dual-Loop PC-WSC (`H_joint = 0.5 * (H^(1) + H^(2))`) cuts held-out WikiText-2 KL divergence against `BF16` by `29.53%` at 4-bit (`0.27997 -> 0.19729`) and `28.36%` at 3-bit (`1.63932 -> 1.17436`, dropping perplexity from `95.15` to `59.40`). Layering Discrepancy-Regularized Quantization (`DRQ`, Algorithm 1 / Appendix C of `arXiv:2610.11226`) in place on top of 4-bit Joint PC-WSC improves all `154/154` decoder linear matrices (`-15.04%` mean top Rayleigh-quotient spectral error), narrows held-out perplexity to `31.8222` (within `+0.0888` of `BF16` `31.7334`, closing `83.0%` of the remaining perplexity gap), trims KLD a further `2.12%` to `0.19311` (`-59.30%` / `2.457x` below `RTN`), and recovers full `9/16` `BF16` exact-prompt accuracy.

## Scope, Novelty, and Honest Run Accounting

- **Novelty and attribution (`N0`):** This study applies existing methods to a live looped architecture: joint-covariance Hessian compensation (PC-WSC), Discrepancy-Regularized Quantization (`DRQ`, `arXiv:2610.11226`), and Depth-Mixture Optimization (`DMO`, `arXiv:2612.14712`). No new theoretical claim is made beyond empirical measurement and exact numerical verification on `Nanbeige/Nanbeige4.3-3B`.
- **Single-seed fake-quant scope (`WEIGHTS=0`):** All quantised arms use deterministic `seed = 42` symmetric per-group (`group_size = 128`, FP16-cast scales, grid `[-qmax, +qmax]`) fake quantisation on a strictly disjoint calibration/evaluation split (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `32 x 512 = 16,384` train tokens vs `32 x 512` validation tokens, `16,352` predicted tokens). Zero weight checkpoints are stored or published.
- **Overall preregistration verdict (`PARTIAL` - `7/11` VERIFIED, `0/11` FALSIFIED, `4/11` UNRUN_40M_TIMEOUT):** The single `1x NVIDIA L4` run hit its `40`-minute (`2,400s`) wall-clock ceiling at `2,396s`, `69s` after `Q3_pcwsc_joint_3b` flushed atomically (`2,313.7s`). Stages `D0`, `D1`, all five 4-bit arms, and the first three 3-bit arms (`Q1`, `Q2`, `Q3`) completed and self-sealed cleanly; `Q4_pcwsc_drq_3b`, `Q5_ablation_control_3b`, Stage `D3` cross-loop error tracking, and the final post-all-arms `zero_weight_drift_verified` hash check did not execute before termination and are explicitly recorded as `UNRUN_40M_TIMEOUT`.
- **Script revision note:** The untouched preregistration manifest (`prereg/prereg_nanbeige43_dual_loop.json`, SHA-256 `7bcb7d67e168947de3847e4f366a221f8607a6b0f0d466432f0dd7bb7e998afa`) recorded the initial pre-run script hash (`4cfbcb3f...`); the live GPU run executed the patched script stored verbatim in `scripts/run_nanbeige43_dual_loop.py` (`ec6aeb11e28ad1badbf4e4c52d4af99476e2f8361c5bfdda4badaef322d3d31c`), which matches `script_sha256` across all three GPU receipts.

## Verified Results

### Stage D0: Architecture Census, BF16 Baseline, and Exact DMO (`VERIFIED`)

- **Looped topology:** `22` physical decoder layers x `2` loops = `44` virtual layers, confirmed live by forward hook call counts (`layer0 = 2`, `norm = 2`, `skip_loop_final_norm = false`). Exact parameter census: `4,169,800,704` unique parameters (`3,148,873,728` decoder linear = `968,884,224` attention + `2,179,989,504` MLP; `510,394,368` `embed_tokens`; `510,394,368` untied `lm_head`; `138,240` RMSNorm parameters across 22 layers plus final norm), unrolling to `7,318,809,600` effective parameters.
- **BF16 baseline vs Loop-1 logit lens:** Held-out `WT2` perplexity improves from `5013.9518` (`NLL = 8.51998`) after Loop 1 to `31.7334` (`NLL = 3.45737`) after Loop 2 (`5.06261` nats gain; Loop-1 vs Loop-2 final hidden cosine `0.122203`, `KL(L2 || L1) = 6.297016`, post-norm holonomy delta ratio `5.341537`). Exact-check 16-prompt accuracy (`enable_thinking=False`, greedy `max_new_tokens=32`): `9/16` (`56.25%`).
- **Exact DMO Jensen-gap identity (`arXiv:2612.14712`):** Across all `16,352` held-out tokens and all four prior mixes (`pi_1 in {0.025613, 0.05, 0.20, 0.50}`), `L_Exp-CE(pi) = L_DMO(pi) + KL(pi || r)` holds in `float64` to `max_abs_err = 7.105e-15` (`< 1e-12` gate; finite-difference gradient check `dL_DMO/dl_d = r_d` within `1.464e-09`). Fitting `pi_1* = 0.025613` on the disjoint calibration split yields a held-out mixture perplexity of `31.2923`, improving `0.4411` PPL below pure Loop 2 even though `93.32%` of tokens individually favour Loop 2.

### Stage D1: Loop-1 vs Loop-2 Activation Hessian Shift (`VERIFIED`)

Across all `88` `(layer, site)` input Hessians on `32 x 512` calibration tokens (ridge `a_rel = 0.15`), comparing Loop-1 Half-A against Loop-2 Half-B (`16` vs `16` sequences) to the matched-N Pass-1 split-half null (`H1_A` vs `H1_B`, `16` vs `16` sequences):

| Site group | Sites | Mean Rel Frob (Matched 16) | Mean Rel Frob (Null 16) | Frob Ratio | Mean Gen Cond (Matched 16) | Mean Gen Cond (Null 16) | Gen Cond Ratio | Sites Gen Cond > Null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All sites** | 88 | **1.051105** | 0.463756 | **2.2665x** | **1617.989** | 217.550 | **7.4373x** | **87/88 (98.86%)** |
| `qkv` | 22 | 0.802019 | 0.215337 | 3.7245x | 814.062 | 52.782 | 15.4230x | 22/22 (100.0%) |
| `o` | 22 | 1.215573 | 0.614425 | 1.9784x | 2286.399 | 483.220 | 4.7316x | 22/22 (100.0%) |
| `gateup` | 22 | 1.023272 | 0.432627 | 2.3653x | 1041.441 | 96.235 | 10.8219x | 22/22 (100.0%) |
| `down` | 22 | 1.163554 | 0.592637 | 1.9634x | 2330.053 | 237.962 | 9.7917x | 21/22 (95.45%) |

An exact `eigvalsh` cross-check against power iteration on Layer 0 `qkv` agrees to `rel_err = 3.1e-07` (`3987.685059` vs `3987.686279`).

### Stage D2: Held-Out 4-bit and 3-bit Showdown (`8/10` Arms Completed)

All quantised arms cover the same `154` decoder linear matrices (`group_size = 128`, FP16 scales -> `b + 0.125` decoder bpw) while keeping `embed_tokens`, `lm_head`, and `RMSNorm` weights in `BF16`:

| Arm | Dec bpw | All-Param bpw | WT2 Val PPL | WT2 Val KLD | Top-1 Match | 16-Prompt Acc | Quant Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q0_bf16` | 16.000 | 16.000 | 31.7334 | 0.00000 | 1.0000 | 9/16 (56.25%) | 0.0 |
| `Q1_rtn_4b` | 4.125 | 7.032 | 35.2420 | 0.47453 | 0.7054 | 5/16 (31.25%) | 0.4 |
| `Q2_pcwsc_p1_4b` | 4.125 | 7.032 | 33.0871 | 0.27997 | 0.7735 | 8/16 (50.00%) | 328.8 |
| `Q3_pcwsc_joint_4b` | 4.125 | 7.032 | 32.2572 | 0.19729 | 0.8162 | 8/16 (50.00%) | 319.3 |
| `Q4_pcwsc_drq_4b` | 4.125 | 7.032 | **31.8222** | **0.19311** | **0.8170** | **9/16 (56.25%)** | 310.6 |
| `Q1_rtn_3b` | 3.125 | 6.277 | 467.2556 | 3.59069 | 0.2981 | 0/16 (0.00%) | 0.4 |
| `Q2_pcwsc_p1_3b` | 3.125 | 6.277 | 95.1522 | 1.63932 | 0.4937 | 2/16 (12.50%) | 328.5 |
| `Q3_pcwsc_joint_3b` | 3.125 | 6.277 | **59.4019** | **1.17436** | **0.5925** | 1/16 (6.25%) | 316.8 |

Headline contrasts and caveats:
- **Joint vs Pass-1 PC-WSC:** `-29.53%` KLD at 4-bit (`1.419x`) and `-28.36%` KLD at 3-bit (`1.396x`, clearing the `>= 10%` preregistered stretch gate by `2.84x` while cutting perplexity `-37.57%` and lifting Top-1 agreement `+9.88 pp`).
- **Joint PC-WSC vs RTN:** `-58.42%` KLD at 4-bit (`2.405x`) and `-67.29%` KLD at 3-bit (`3.058x`, perplexity `467.26 -> 59.40`).
- **DRQ on top of 4-bit Joint PC-WSC:** `2,220,472` pair updates across `2,221,792` rows improved `154/154` matrices (`-2.75%` mean calibration MSE, `-3.97%` composite DRQ objective, `-15.04%` top Rayleigh-quotient spectral error), cutting held-out KLD `-2.12%`, perplexity `-0.4350`, and recovering `9/16` exact-prompt accuracy.
- **3-bit exact-prompt caveat:** Even though `Q3_pcwsc_joint_3b` improves distributional fidelity substantially over `Q2_pcwsc_p1_3b` on `16,352` validation tokens, uniform 3-bit symmetric quantisation across all `154` looped matrices remains weak on greedy short-answer generation (`1/16` vs `2/16` for `Q2_3b`, `0/16` for `Q1_3b`, `9/16` for `BF16`). Evaluating whether `DRQ` (`Q4_3b`) or pinning shared-weight attention projections (`Q5_3b`) restores 3-bit reasoning remains open pending a continuation run.

### Preregistered Kill-Gate Ledger (11 Gates)

| Gate | Status | Measured Value vs Criterion |
|---|---|---|
| `gate_D0_loop_and_dmo_exact` | **VERIFIED** | `22L x 2`, `max_jensen_err = 7.11e-15 < 1e-12` |
| `gate_D1_hessian_shift_exceeds_null` | **VERIFIED** | Frob `2.2665x >= 1.5x`; GenCond `1617.99 > 217.55` (`7.44x`) |
| `gate_D2a_joint_beats_p1_3b` | **VERIFIED** | `1.17436 < 1.63932` |
| `gate_D2b_joint_beats_p1_3b_by_10pct` | **VERIFIED** | `-28.36% >= 10%` |
| `gate_D2c_joint_beats_p1_4b` | **VERIFIED** | `0.19729 < 0.27997` (`-29.53%`) |
| `gate_D2d_drq_beats_joint_3b` | **UNRUN_40M_TIMEOUT** | Timed out ~70s into `Q4_pcwsc_drq_3b` |
| `gate_D2e_drq_beats_joint_4b` | **VERIFIED** | `0.19311 < 0.19729` (`-2.12%`, PPL `31.8222`, `9/16` prompts) |
| `gate_D2f_pcwsc_beats_rtn_both_widths` | **VERIFIED** | 4b `0.19729 < 0.47453`; 3b `1.17436 < 3.59069` |
| `gate_D2g_attn_bf16_ablation_beats_all_3b` | **UNRUN_40M_TIMEOUT** | Queued after `Q4_pcwsc_drq_3b` |
| `gate_D3_error_tracking_complete` | **UNRUN_40M_TIMEOUT** | Stage `D3` flush scheduled after `Q4_pcwsc_drq_3b` |
| `zero_weight_drift_verified` | **UNRUN_40M_TIMEOUT** | Post-all-arms hash check scheduled at end of run |

## Hardware Energy Telemetry (10 Hz NVML)

Cumulative telemetry at the final atomic flush (`receipts/stage_D2.json`, `2,313.32s`, `22,999` samples on `NVIDIA L4`, driver `620.73.04`, CUDA `12.4`, PyTorch `2.6.0+cu124`, `transformers 4.51.1`):

- **Average / peak board power:** `44.806 W` average / `77.956 W` peak
- **Cumulative energy:** `28.79216 Wh` (`103,651.769 J`) across `353,379` processed tokens
- **Per-token energy:** `0.293316 J/tok` (`3.409291 tok/J`)
- **Peak VRAM:** `16.680 GiB` (NVML) / `15.943 GiB` (PyTorch) on `22.494 GiB` L4
- *Board-level GPU power sampled via NVML `nvmlDeviceGetPowerUsage` at `10 Hz` (trapezoidal integration over wall time); excludes host CPU, system DRAM, NIC, storage, and data-centre PUE overhead.*

## Offline Verification

Run the self-contained verification suite (pure Python stdlib, zero GPU or network access required):

```bash
cd studies/nanbeige43-3b-dual-loop-pcwsc-drq-dmo
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 ./check.sh
```

`check.sh` verifies AST cleanliness (`0` bare `assert`s), strict RFC-8259 JSON compliance, `SHA256SUMS` integrity, bit-exact three-mode isolated parity (`python3 -I -B`, `-I -O -B`, `-I -B -W error`), cryptographic provenance (`prereg_sha256`, `script_sha256`, canonical `receipt_sha256`), full Stage D0/D1/D2 leaf-to-aggregate and NVML physics recomputation, and `40/40` mutation kills (`4` cryptographic + `36` re-sealed semantic mutants, `0` survivors).
