# Dual-Loop PC-WSC, DRQ, and DMO Quantisation Study on Nanbeige/Nanbeige4.3-3B

Quantising a looped transformer from Pass-1 activation statistics alone leaves nearly a third of its quantisation KL divergence on the table, because each physical weight matrix traverses two sharply different activation distributions across its two loops. On live `BF16` weights of `Nanbeige/Nanbeige4.3-3B` (22 physical decoder layers executed twice for 44 virtual layers, `4,169,800,704` unique parameters, `7,318,809,600` effective unrolled parameters, Apache-2.0), the input covariance at Layer 0 `qkv` switches from raw token embeddings on Loop 1 to a post-`RMSNorm` Layer-21 residual stream on Loop 2 (`cosine = 0.0145`, `13.70x` Frobenius shift and `92.74x` generalised spectral condition shift over a matched-N split-half Pass-1 null). Across all 88 input sites (`22` layers x `{qkv, o, gateup, down}`), the cross-loop Hessian shift reaches `2.2665x` the matched split-half null in trace-normalised Frobenius distance and `7.4373x` in generalised condition ratio (`87/88` sites above null).

Replacing Pass-1-only PC-WSC with Joint Dual-Loop PC-WSC (`H_joint = 0.5 * (H^(1) + H^(2))`) cuts held-out WikiText-2 KL divergence against `BF16` by `29.53%` at 4-bit (`0.27997 -> 0.19729`) and `28.36%` at 3-bit (`1.63932 -> 1.17436`, dropping perplexity from `95.15` to `59.40`). Layering Discrepancy-Regularized Quantization (`DRQ`, Algorithm 1 / Appendix C of `arXiv:2610.11226`) in place on top of Joint PC-WSC improves all `154/154` decoder linear matrices at both widths: at 4-bit (`-15.04%` mean top Rayleigh-quotient spectral error) it brings held-out perplexity to `31.8222` (within `+0.0888` of `BF16` `31.7334`, closing `83.0%` of the remaining perplexity gap), trims KLD a further `2.12%` to `0.19311` (`-59.30%` / `2.457x` below `RTN`), and restores full `9/16` `BF16` exact-prompt accuracy; at 3-bit (`-16.39%` mean Rayleigh-quotient error) it narrows perplexity from `59.4019` to `57.9821` and cuts KLD `-1.56%` to `1.15602` (`-67.81%` / `3.106x` below 3-bit `RTN`).

Cross-loop residual tracking (Stage D3, all 44 virtual layers) exposes why uniform 3-bit quantisation degrades across loops and where the remaining bottleneck sits. Across all three uniform 3-bit arms (`Q1_rtn_3b`, `Q3_pcwsc_joint_3b`, `Q4_pcwsc_drq_3b`), every physical layer (`22/22`) amplifies relative hidden-state divergence on Loop 2 (`mean_amp = 1.295x..1.317x`; final-layer `L21` jump `3.600x -> 2.916x -> 2.520x`), while 3-bit `RTN` collapses the loop holonomy ratio itself (`4.0301` vs `5.3415` `BF16`, `-24.6%`). Pinning the shared-weight attention projections (`q/k/v/o`, `30.77%` of decoder linear parameters) to `BF16` while keeping the `Q4_pcwsc_drq_3b` 3-bit MLPs (`Q5_ablation_control_3b`, `7.0865` decoder bpw) removes `56.20%` of the remaining 3-bit KLD (`1.15602 -> 0.50637`, PPL `57.98 -> 40.88`), collapses mean cross-loop amplification to `1.0644x` (`L21`: `1.3759x`), and turns `14/22` middle layers (`L5..L18`, min `0.9128x` at `L15`) from error amplifiers into error attenuators. Crucially, however, `Q5_ablation_control_3b` still scores only `2/16` on greedy short-answer generation (`0/4` arithmetic, `0/4` logic, `0/4` code, `2/4` factual): stopping attention-driven cross-loop amplification is not enough on its own to rescue 3-bit exact reasoning while symmetric 3-bit MLP quantisation still carries `0.506` KLD (`PPL 40.88`, above 4-bit `RTN` at `0.475` / `35.24`).

## Scope, Novelty, and Honest Run Accounting

- **Novelty and attribution (`N0`):** This study applies existing methods to a live looped architecture: joint-covariance Hessian compensation (PC-WSC), Discrepancy-Regularized Quantization (`DRQ`, `arXiv:2610.11226`), and Depth-Mixture Optimization (`DMO`, `arXiv:2612.14712`). No new theoretical claim is made beyond empirical measurement and exact numerical verification on `Nanbeige/Nanbeige4.3-3B`.
- **Single-seed fake-quant scope (`WEIGHTS=0`):** All quantised arms use deterministic `seed = 42` symmetric per-group (`group_size = 128`, FP16-cast scales, grid `[-qmax, +qmax]`) fake quantisation on a strictly disjoint calibration/evaluation split (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `32 x 512 = 16,384` train tokens vs `32 x 512` validation tokens, `16,352` predicted tokens). Zero weight checkpoints are stored or published.
- **Overall preregistration verdict (`VERIFIED` - `11/11` VERIFIED, `0/11` FALSIFIED, `0/11` UNRUN):** Execution spanned two `1x NVIDIA L4` runs. Part 1 (`2,396s` GPU wall time) completed and self-sealed Stages `D0`, `D1`, all five 4-bit arms, and `Q1_rtn_3b..Q3_pcwsc_joint_3b` before hitting its `40`-minute ceiling `69s` after `Q3_pcwsc_joint_3b` flushed (`2,313.7s`). Part 2 (`815s` GPU wall time, `794.22s` script elapsed) reloaded the identical `BF16` weights and token splits, proved `0.0` absolute-difference parity against Part 1 on `BF16` (`31.7334` PPL, `9/16` prompts, `5.341537` holonomy), Stage `D1` Layer-0 `qkv` Hessian metrics, `Q1_rtn_3b`, and `Q3_pcwsc_joint_3b`, then completed `Q4_pcwsc_drq_3b`, `Q5_ablation_control_3b`, Stage `D3` cross-loop error tracking across all four 3-bit arms, and the post-all-arms `zero_weight_drift_verified` check (`weights_sha256_before == weights_sha256_after == f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415`).
- **Script provenance note:** The untouched preregistration manifest (`prereg/prereg_nanbeige43_dual_loop.json`, SHA-256 `7bcb7d67e168947de3847e4f366a221f8607a6b0f0d466432f0dd7bb7e998afa`) recorded the initial pre-run script hash (`4cfbcb3f...`). Part 1 executed `scripts/run_nanbeige43_dual_loop.py` (`ec6aeb11e28ad1badbf4e4c52d4af99476e2f8361c5bfdda4badaef322d3d31c`), which implements the full Stage `D0..D3` protocol; Part 2 executed a resume wrapper (`script_sha256 = c09402ba2ccdf53cf45b5bbc8263366bbb4cbe71ed244e0d4f3633643a10ea92`) that re-checked Part-1 anchors bit-for-bit before completing the remaining 3-bit arms and Stage `D3`. Both hashes are pinned in `python/verify_dual_loop_receipts.py` across all six immutable receipts.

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

### Stage D2: Held-Out 4-bit and 3-bit Showdown (`10/10` Arms Completed)

Uniform arms quantise all `154` decoder linear matrices (`group_size = 128`, FP16 scales -> `b + 0.125` decoder bpw) while keeping `embed_tokens`, `lm_head`, and `RMSNorm` weights in `BF16`. `Q5_ablation_control_3b` pins the `88` attention linear matrices (`q/k/v/o`) in `BF16` and keeps the `66` MLP matrices from `Q4_pcwsc_drq_3b`:

| Arm | Dec bpw | All-Param bpw | WT2 Val PPL | WT2 Val KLD | Top-1 Match | 16-Prompt Acc | Quant Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q0_bf16` | 16.000 | 16.000 | 31.7334 | 0.00000 | 1.0000 | 9/16 (56.25%) | 0.0 |
| `Q1_rtn_4b` | 4.125 | 7.032 | 35.2420 | 0.47453 | 0.7054 | 5/16 (31.25%) | 0.4 |
| `Q2_pcwsc_p1_4b` | 4.125 | 7.032 | 33.0871 | 0.27997 | 0.7735 | 8/16 (50.00%) | 328.8 |
| `Q3_pcwsc_joint_4b` | 4.125 | 7.032 | 32.2572 | 0.19729 | 0.8162 | 8/16 (50.00%) | 319.3 |
| `Q4_pcwsc_drq_4b` | 4.125 | 7.032 | **31.8222** | **0.19311** | **0.8170** | **9/16 (56.25%)** | 310.6 |
| `Q1_rtn_3b` | 3.125 | 6.277 | 467.2556 | 3.59069 | 0.2981 | 0/16 (0.00%) | 0.4 |
| `Q2_pcwsc_p1_3b` | 3.125 | 6.277 | 95.1522 | 1.63932 | 0.4937 | 2/16 (12.50%) | 328.5 |
| `Q3_pcwsc_joint_3b` | 3.125 | 6.277 | 59.4019 | 1.17436 | 0.5925 | 1/16 (6.25%) | 316.8 |
| `Q4_pcwsc_drq_3b` | 3.125 | 6.277 | **57.9821** | **1.15602** | 0.5923 | 2/16 (12.50%) | 183.9* |
| `Q5_ablation_control_3b` | 7.087 | 9.269 | **40.8793** | **0.50637** | **0.7095** | 2/16 (12.50%) | 0.2† |

*\*`Q4_pcwsc_drq_3b` refined `Q3_pcwsc_joint_3b` in place (`183.89s` DRQ pass on top of `Q3_3b`). †`Q5_ablation_control_3b` restored the `88` BF16 attention weights on top of `Q4_pcwsc_drq_3b` (`0.16s`).*

Headline contrasts and caveats:
- **Joint vs Pass-1 PC-WSC:** `-29.53%` KLD at 4-bit (`1.419x`) and `-28.36%` KLD at 3-bit (`1.396x`, clearing the `>= 10%` preregistered stretch gate by `2.84x` while cutting perplexity `-37.57%` and lifting Top-1 agreement `+9.88 pp`).
- **Joint PC-WSC vs RTN:** `-58.42%` KLD at 4-bit (`2.405x`) and `-67.29%` KLD at 3-bit (`3.058x`, perplexity `467.26 -> 59.40`).
- **DRQ on top of Joint PC-WSC:** At 4-bit (`2,220,472` pair updates across `2,221,792` rows), DRQ improved `154/154` matrices (`-2.75%` cal MSE, `-3.97%` DRQ obj, `-15.04%` top Rayleigh `lmax`), cutting KLD `-2.12%` and recovering `9/16` prompts. At 3-bit (`2,312,422` pair updates across `2,313,696` rows), DRQ again improved `154/154` matrices (`-2.87%` cal MSE, `-4.11%` DRQ obj, `-16.39%` mean Rayleigh `lmax`: `-18.99%` attention / `-12.91%` MLP), trimming KLD `-1.56%` (`1.17436 -> 1.15602`, `-67.81%` vs `Q1_3b`), lowering PPL `-2.39%` (`59.40 -> 57.98`), and lifting prompt accuracy from `1/16` to `2/16`.
- **3-bit exact-prompt non-rescue caveat:** Pinning shared-weight attention to `BF16` (`Q5_ablation_control_3b`) cuts 3-bit KLD `-56.20%` (`2.283x`, `1.15602 -> 0.50637`), cuts perplexity `-29.50%` (`57.98 -> 40.88`), and lifts Top-1 agreement `+11.72 pp` (`0.5923 -> 0.7095`), **yet exact 16-prompt accuracy stays at `2/16`** (`0/4` arithmetic, `0/4` logic, `0/4` code, `2/4` factual; vs `Q4_3b` `1/4` factual + `1/4` logic). At `0.506` KLD (`PPL 40.88`), symmetric 3-bit MLP noise alone remains worse than 4-bit `RTN` (`0.475` KLD, `PPL 35.24`, `5/16` prompts), showing that attention-only mixed precision removes the cross-loop amplification hazard without resolving 3-bit MLP fidelity for deterministic short-answer tasks.

### Stage D3: Cross-Loop Error Amplification and Holonomy (`VERIFIED`)

Measured across all `44` virtual layers (`22` physical layers x `2` loops) on `8` held-out validation chunks (`4,096` tokens) relative to `BF16` hidden states (`BF16` holonomy delta ratio `= 5.341537`):

| Arm | Loop-1 Mean Rel L2 | Loop-2 Mean Rel L2 | Mean Amp (L2/L1) | L21 Rel L2 (L1 -> L2) | L21 Amp | Layers Amp > 1 | Post-Norm L2 Rel L2 (Cos) | Post-Norm Amp | Holonomy Ratio (vs BF16) |
|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `Q1_rtn_3b` | 0.6227 | 0.8062 | 1.2947x | `0.4020 -> 1.4471` | 3.5997x | 22/22 | `0.6505` (`0.7640`) | 0.7471x | `4.0301` (`-24.55%`) |
| `Q3_pcwsc_joint_3b` | 0.3903 | 0.5142 | 1.3172x | `0.2620 -> 0.7640` | 2.9158x | 22/22 | `0.3657` (`0.9326`) | 0.7750x | `5.3375` (`-0.08%`) |
| `Q4_pcwsc_drq_3b` | 0.3875 | 0.5105 | 1.3172x | `0.2855 -> 0.7193` | 2.5196x | 22/22 | `0.3546` (`0.9369`) | 0.7585x | `5.3600` (`+0.35%`) |
| `Q5_ablation_control_3b` | **0.2522** | **0.2684** | **1.0644x** | **`0.2135 -> 0.2938`** | **1.3759x** | **8/22** | **`0.2237` (`0.9749`)** | 0.7795x | `5.4612` (`+2.24%`) |

Three structural effects stand out:
1. **Holonomy preservation vs collapse:** 3-bit `RTN` collapses the Loop-2 excursion itself (`4.0301` vs `5.3415`), whereas Joint PC-WSC (`5.3375`) and DRQ (`5.3600`) restore the `BF16` loop geometry to within `0.35%` while cutting final-layer Loop-2 divergence `-50.3%` (`1.4471 -> 0.7193`) and dropping `L21` amplification from `3.600x` to `2.520x`.
2. **Attention drives cross-loop amplification:** Every layer amplifies in all three uniform 3-bit arms (`22/22`), whereas keeping attention in `BF16` (`Q5_ablation_control_3b`) cuts `L21` Loop-2 divergence a further `-59.15%` (`0.7193 -> 0.2938`), drops `L21` amplification to `1.3759x`, and flips `14/22` middle layers (`L5..L18`, min `0.9128x` at `L15`) into attenuation.
3. **Final `RMSNorm` absorbs radial error, leaving directional error:** Post-norm amplification stays below `1` (`0.747x..0.779x`) in every arm because `RMSNorm` cancels radial norm blow-up; the residual distortion reaching `lm_head` tracks post-norm Loop-2 cosine fidelity (`0.7640` -> `0.9326` -> `0.9369` -> `0.9749`).

### Preregistered Kill-Gate Ledger (11 Gates - `11/11 VERIFIED`)

| Gate | Status | Measured Value vs Criterion |
|---|---|---|
| `gate_D0_loop_and_dmo_exact` | **VERIFIED** | `22L x 2`, `max_jensen_err = 7.11e-15 < 1e-12` |
| `gate_D1_hessian_shift_exceeds_null` | **VERIFIED** | Frob `2.2665x >= 1.5x`; GenCond `1617.99 > 217.55` (`7.44x`) |
| `gate_D2a_joint_beats_p1_3b` | **VERIFIED** | `1.17436 < 1.63932` |
| `gate_D2b_joint_beats_p1_3b_by_10pct` | **VERIFIED** | `-28.36% >= 10%` |
| `gate_D2c_joint_beats_p1_4b` | **VERIFIED** | `0.19729 < 0.27997` (`-29.53%`) |
| `gate_D2d_drq_beats_joint_3b` | **VERIFIED** | `1.15602 < 1.17436` (`-1.56%`, PPL `57.9821`, `154/154` mats improved) |
| `gate_D2e_drq_beats_joint_4b` | **VERIFIED** | `0.19311 < 0.19729` (`-2.12%`, PPL `31.8222`, `9/16` prompts) |
| `gate_D2f_pcwsc_beats_rtn_both_widths` | **VERIFIED** | 4b `0.19729 < 0.47453`; 3b `1.17436 < 3.59069` |
| `gate_D2g_attn_bf16_ablation_beats_all_3b` | **VERIFIED** | `0.50637 < 1.15602` (`-56.20%` vs `Q4_3b`, PPL `40.8793`) |
| `gate_D3_error_tracking_complete` | **VERIFIED** | `4/4` arms x `44` virtual layers (`8` chunks = `4,096` tokens) |
| `zero_weight_drift_verified` | **VERIFIED** | `before == after == Part-1 orig` (`f013136a...`, `0` drift) |

## Hardware Energy Telemetry (10 Hz NVML)

Both runs executed on `NVIDIA L4` (`22.494 GiB` VRAM, driver `620.73.04`, CUDA `12.4`, PyTorch `2.6.0+cu124`, `transformers 4.51.1`):

| Run | NVML Wall (s) | Samples | Avg / Peak Power (W) | Energy (Wh / J) | Tokens | J/tok (tok/J) | Peak VRAM NVML / Torch (GiB) |
|---|---:|---:|---|---:|---:|---|---:|
| Part 1 (`receipts/stage_D2.json` flush) | 2,313.32 | 22,999 | `44.806 / 77.956` | `28.79216 / 103,651.77` | 353,379 | `0.293316` (`3.409`) | `16.680 / 15.943` |
| Part 2 (`receipts/part2_summary.json`) | 793.86 | 7,873 | `53.491 / 79.212` | `11.79576 / 42,464.73` | 268,504 | `0.158153` (`6.323`) | `14.510 / 13.789` |
| **Combined (Part 1 + Part 2)** | **3,107.18** | **30,872** | `47.025` weighted avg | **`40.58792 / 146,116.50`** | **621,883** | **`0.234958`** (`4.256`) | `16.680 / 15.943` max |

*Board-level GPU power sampled via NVML `nvmlDeviceGetPowerUsage` at `10 Hz` (trapezoidal integration over wall time); excludes host CPU, system DRAM, NIC, storage, and data-centre PUE overhead.*

## Offline Verification

Run the self-contained verification suite (pure Python stdlib, zero GPU or network access required):

```bash
cd studies/nanbeige43-3b-dual-loop-pcwsc-drq-dmo
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 ./check.sh
```

`check.sh` verifies AST cleanliness (`0` bare `assert`s), strict RFC-8259 JSON compliance across all `7` JSON files (preregistration plus `6` immutable receipts), `SHA256SUMS` integrity, bit-exact three-mode isolated parity (`python3 -I -B`, `-I -O -B`, `-I -B -W error`), cryptographic provenance (`prereg_sha256`, Part-1 and Part-2 `script_sha256`, canonical `receipt_sha256`), bit-exact Part-1/Part-2 parity, `zero_weight_drift_verified`, full Stage `D0/D1/D2/D3` leaf-to-aggregate and NVML physics recomputation, and `60/60` mutation kills (`0` survivors).
