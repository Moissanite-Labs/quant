# Cross-Architecture MoE Router-Pinning Cliff, PC-WSC+DRQ Quantisation, Spectral Filtering, and Contractive `V_ctrl` on Gemma-4-26B-A4B-it

Quantising `0.0422%` of `google/gemma-4-26B-A4B-it` — the thirty `router.proj` matrices alone, saving `0.014 GiB` out of `48.067 GiB` — induces a full-vocabulary WikiText-2 KL divergence of `1.296954` nats and replaces `11.875%` of top-8 expert assignments. That single measurement transfers the Mixture-of-Experts router-pinning cliff across model families onto an independent Google multimodal MoE (`25,805,933,872` unique GPU parameters: `30` text layers with `25` sliding and `5` full-attention blocks, `128` routed experts per layer at `top_k = 8`, `3,840` routed experts totalling `88.499%` of weights, plus a `27`-layer `1152`-dim patch-16 vision tower).

This directory records a preregistered single-GPU (`1x NVIDIA H200`, `140.401 GiB` VRAM) evaluation spanning four coupled stages (`G0`–`G3`), together with untouched raw JSON receipts and a standalone stdlib verifier that checks every hash, arithmetic identity, leaf aggregation, kill gate, and NVML telemetry ratio across `48` mutation tests. No model weights are stored or uploaded (`public_model_publish_allowed = false`); the study is structured as an add-only `STUDY.md` directory so it stays decoupled from hub-index changes in concurrent pull requests.

## Scope, Prior Art (`N0`), and Preregistration Integrity

All claims here are tagged `N0` (empirical cross-architecture evaluation and synthesis grounded in published methods; no unverified novelty claims):

- **Distributionally Robust Quantisation (`DRQ`):** Yanlong Zhao, Xiaoyuan Cheng, Huihang Liu, Baihua He, Xinyu Zhang, Harrison Bo Hua Zhu, Wenlong Chen, Li Zeng, and Zhuo Sun, *"When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization"* (`arXiv:2610.11226`). We apply `DRQ` integer-code refinement on fixed asymmetric grids (`alpha = 0.30`, `beta = 0.10`, `3` rounds, `<= 3%` calibration MSE cap) on top of `PC-WSC` (`a_rel = 0.15`) and MSE-clipped `down_proj` weights.
- **MoE routing statistics vs quantisation sensitivity:** Yifan Liu, *"Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy for Quantization Sensitivity in MoE FFN Tensors"* (`arXiv:2610.20826`). That work shows routing-frequency heuristics underperform uniform bit allocation across MoE FFN experts; our Stage `G1` separates the control plane (`router.proj`, which must stay pinned at BF16) from the expert data plane (where curvature-regularised quantisation, not routing frequency, governs full-vocabulary KLD).
- **Spectral phase vulnerability in MLLMs:** Daizong Liu, Junhao Dong, Xiang Fang, Yew-Soon Ong, Zhiyuan Ma, Xiaoye Qu, Runwei Guan, Keke Tang, and Jianfeng Dong, *"Forbid Your Attention: Fooling Multimodal Large Language Models by Selectively Removing Intrinsic Focus in Spectral Domain"* (`arXiv:2609.00788`). We test both high-frequency Nyquist carriers (`< 4 px`, `r > 0.50`) and matched in-band (`r <= 0.50`) amplitude-preserving 2D-FFT phase-only perturbations against a 4th-order radial Butterworth filter (`D9e`) and a contractive `embed_vision` adapter (`C3b`).

Every stage receipt (`stageG0.json` through `summary.json`) binds cryptographically to the untouched preregistration `prereg/prereg.json` (`sha256: de5b90ba6a03dac6ccfcfc7e586693e81d223fd85ff936ebce179663955a20aa`). Two provenance details are recorded explicitly rather than smoothed over:

1. **Execution script revision:** `prereg/prereg.json` pinned the pre-v3 runner hash `b93c14620a73290ab421473574ca82c8f94bcc5806604c10fcab75d3e95e221a`, while the completed H200 v3 run executed `run_striked_gemma4.py` at `a385677662e5b96574ba03bd8ff996aabfef1bd308bed7157fd4e2d95cf16c22` (matching both `stageG0.json` and `summary.json` bit-for-bit).
2. **Parameter count preflight vs live GPU census:** Config preflight in `prereg.json` estimated `25,805,936,206` BF16 scalars; live unique GPU parameter enumeration in `stageG0.json` counted `25,805,933,872` (a `2,334`-scalar delta, `< 1e-5%`), with every subsystem count (`experts`, `routers`, `text_attn`, `vision_lin`, `dense_mlp`, `embed_tokens`, `vctrl_trainable_params`) matching to the exact parameter.

## Preregistered Kill-Gate Scorecard

Graded strictly against untouched `prereg/prereg.json`, the run finishes `PARTIAL`: **`9/13` VERIFIED**, **`3/13` FALSIFIED**, and **`1/13` UNRUN_WALL_TIME_GUARD** (adaptive PGD braid; static clean-OCR destructive interference was observed and diagnosed).

| Gate | Verdict | Observed Evidence vs Preregistered Threshold |
| :--- | :--- | :--- |
| `G0a_census_verified` | **VERIFIED** | `experts = 88.499% >= 85.0%`; `routers = 0.0422% <= 0.10%` (`25,805,933,872` total). |
| `G0b_bf16_baseline_valid` | **FALSIFIED** | `bf16_wt2_ppl = 21783.0347` fails `< 30.0` despite `<bos>=2` prefix (`KLD = 0.0`, OCR `12/12`). |
| `G0c_textured_autograd_and_parity` | **VERIFIED** | `pixel_grad_norm = 33.611904 > 1e-6`; `embed_vision_grad_norm = 0.067018 > 1e-6`; preprocessor `mean_err = 0.000963 <= 0.005`, `max_err = 0.035369 <= 0.05`. |
| `G1a_router_pinning_cliff` | **VERIFIED** | `G1_rtr_only` (`4.25`-bpw `router.proj` only): `WT2_KLD = 1.296954 >= 0.01`, `rtr_repl = 11.875% >= 5.0%`. |
| `G1b_pcwsc_beats_rtn_4b` | **VERIFIED** | `G1_pcwsc_4b` `WT2_KLD = 1.388921 < 1.484502` (`G1_rtn_4b`; `-0.095581` nats / `-6.44%`). |
| `G1c_c1e_pareto_knee` | **FALSIFIED** | Saved `2.076 GiB >= 1.50 GiB` and held `12/12` OCR, but `WT2_KLD` rose `+0.123754` (`1.388921 -> 1.512675`), failing `<= 0.015`. |
| `G1d_drq_mseclip_cracks_expert_floor` | **VERIFIED** | `G1_pcwsc_drq_clip` `WT2_KLD = 1.484996 < 1.512675` (`G1_c1e_pareto`; `-0.027679` / `-1.83%`), though still above BF16-control-plane `G1_pcwsc_4b` (`1.388921`). |
| `G2a_d9e_clean_ocr_pareto` | **VERIFIED** | `D9e` clean OCR `12/12` (`KL = 0.0`) dominates `D1_box_2x2` (`10/12`, `KL = 0.22784`). |
| `G2b_d9e_crushes_nyquist_carrier` | **VERIFIED** | `D0` Nyquist WB `KL = 6.57812 >= 0.50` -> `D9e` `KL = 0.0 <= 0.40 * 6.57812` (`sp<4px`: `0.27238 -> 0.02135`, `-92.16%`). |
| `G2c_phase_only_obstruction_confirmed` | **FALSIFIED** | Untriggered baseline: matched `arXiv:2609.00788` in-band phase probes (`amp_rel_l2 <= 0.00104`) gave `D0 KL = 0.0 < 0.50` (`4/4` OCR), despite raising `erank` `40.18 -> 45.20`. |
| `G3a_zero_expert_edit_and_zero_text_drift` | **VERIFIED** | `experts_sha256_unchanged = True` (`b7a0fdff...`), `V_ctrl = 97,797` params (`0.000379% < 0.002%`), `WT2_KLD = 0.0`, `max_adv_frob_ratio = 1.00000 <= 1.15`. |
| `G3b_undefended_adaptive_pgd_nonzero` | **VERIFIED** | `D0_undefended` `60`-step white-box adaptive STE+EoT PGD (`L_inf <= 8/255`) reached `mean_pgd_kl = 14.0625 >= 1.0` (`1/2` OCR broken). |
| `G3c_braid_interference_classification` | **UNRUN (WALL-TIME GUARD)** | Adaptive PGD stopped cleanly at the `48.0 m` wall-time guard (`48.4 m` elapsed) after `D0_undefended` and `D9e_only` (`braid_analysis = {}`). Static clean OCR already dropped to `9/12` (`KL = 1.3128`), ruling out constructive amplification (`9 < 12 - 2`) and exposing threshold misalignment. |

## Stage G0: Parameter Census, Autograd Parity, and the `-it` WikiText-2 Baseline

The GPU parameter partition sums identically to `25,805,933,872` parameters:

| Subsystem | Parameters | Share of GPU Params | Notes |
| :--- | ---: | ---: | :--- |
| Routed MoE experts (`30 x 128`) | `22,837,985,280` | `88.4990%` | `top_k = 8`, `moe_intermediate_size = 704` |
| Text attention (`25` sliding + `5` full) | `1,110,179,840` | `4.3020%` | `865,075,200` sliding + `245,104,640` full |
| Vision tower + projector linears (`27` layers) | `548,186,112` | `2.1243%` | `embed_vision = 3,244,032`; `305` total attn+vis linears |
| Token embeddings (`embed_tokens`) | `738,197,504` | `2.8606%` | Tied embeddings, `vocab = 262,144` |
| Dense parallel MLP | `535,265,280` | `2.0742%` | `intermediate_size = 2112` |
| MoE routers (`30` layers) | `10,901,760` | `0.0422%` | `router.proj = 10,813,440` |
| Other BF16 tensors (norms / misc) | `25,218,096` | `0.0977%` | Exact partition remainder |
| **Total GPU parameters** | **`25,805,933,872`** | **`100.0000%`** | `baseline_experts_sha256 = b7a0fdff...` |

Calibration and evaluation WikiText-2 splits (`32 x 512`, `16,352` predicted tokens each) are strictly disjoint (`calib_tokens_sha256 = cca81a3b...` from `train`, `eval_tokens_sha256 = 2c8ad93a...` from `validation`). Even with an explicit `<bos> = 2` prefix enforced on every chunk, raw untemplated WikiText-2 on this instruction-tuned (`-it`) checkpoint with `final_logit_softcapping = 30.0` produced `bf16_wt2_ppl = 21783.0347` (`wt2_nll = 9.988887`), falsifying `G0b`. By contrast, chat-templated (`enable_thinking = False`) greedy OCR scored `12/12` (`mean_erank = 40.1826`, `mean_frob_norm = 1405.6534`). Rather than hiding `G0b` or redefining the threshold post hoc, we log the falsification and treat full-vocabulary KLD against the BF16 teacher distribution (`WT2_KLD`) together with router replacement rate and `12`-card OCR as the primary distortion metrics in Stage `G1`.

Differentiable preprocessing parity and BF16 pixel-space autograd passed cleanly on textured non-flat cards (`pixel_grad_finite = True`, `pixel_grad_norm = 33.611904`, `embed_vision_grad_norm = 0.067018`, `diff_preprocess_mean_abs_err = 0.000963`, `diff_preprocess_max_abs_err = 0.035369`).

## Stage G1: Router-Pinning Cliff, `PC-WSC`, and `DRQ + MSE-Clip`

Every Stage `G1` arm was evaluated from a fresh bit-exact BF16 checkpoint (`bf16_restore_verified = True` verified across experts, routers, and attention/vision linears):

| Arm | Eff. BPW (All / Non-Emb) | Est. GPU GiB | `WT2_KLD` | `WT2_PPL` | Router Repl. (All / Slide / Full) | OCR / 12 (`KL`) |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| `G1_bf16_baseline` | `16.0000` / `16.0000` | `48.067` | `0.000000` | `21783.0347` | `0.000%` / `0.000%` / `0.000%` | `12/12` (`0.00000`) |
| `G1_rtr_only` (`4.25`-bpw `router.proj`) | `15.9951` / `15.9950` | `48.053` | **`1.296954`** | `23294.8024` | **`11.875%`** / `11.641%` / `13.047%` | `12/12` (`0.00000`) |
| `G1_rtn_4b` (`4.25`-bpw RTN experts) | `5.6014` / `5.2952` | `16.828` | `1.484502` | `20022.2336` | `8.594%` / `8.438%` / `9.375%` | `12/12` (`0.00000`) |
| `G1_pcwsc_4b` (`4.25`-bpw PC-WSC experts) | `5.6014` / `5.2952` | `16.828` | **`1.388921`** | `19160.1855` | `8.529%` / `8.281%` / `9.766%` | `12/12` (`0.00001`) |
| `G1_c1e_pareto` (`4.25` exp + `5.25` attn/vis) | `4.9105` / `4.5840` | `14.752` | `1.512675` | `21031.0255` | `7.617%` / `7.344%` / `8.984%` | `12/12` (`0.00012`) |
| `G1_pcwsc_drq_clip` (`+ DRQ + MSE-clip`) | `4.9105` / `4.5840` | `14.752` | **`1.484996`** | `19801.5707` | `8.750%` / `8.516%` / `9.922%` | `12/12` (`0.00000`) |

Four structural results stand out:

1. **The router-pinning cliff reproduces cleanly on Google's Gemma-4 MoE.** Quantising only the `30` `router.proj` matrices (`0.0422%` of GPU parameters, saving `0.014 GiB`) costs `87.4%` as much `WT2_KLD` as quantising all `3,840` routed experts (`88.499%` of weights, saving `31.239 GiB`), while causing *higher* router replacement (`11.875%` vs `8.594%`). Full-attention layers (`5` of `30`) suffer consistently higher router turnover than sliding layers across every quantised arm (`13.047%` vs `11.641%` under `G1_rtr_only`; `9.922%` vs `8.516%` under `G1_pcwsc_drq_clip`).
2. **`PC-WSC` beats `RTN` at matched bit-width (`4.25`-bpw experts).** With routers, attention, and vision pinned at BF16 (`16.828 GiB`), `G1_pcwsc_4b` cuts `WT2_KLD` by `-0.095581` nats (`-6.44%`, `1.484502 -> 1.388921`) at identical memory footprint.
3. **Quantising attention and vision linears to `5.25` bpw breaches the tight `+0.015` KLD knee (`G1c` falsified).** `G1_c1e_pareto` saves `2.076 GiB` (`16.828 -> 14.752 GiB`) and keeps `12/12` OCR (`KL = 0.00012`), but adds `+0.123754` nats to `WT2_KLD` (`1.388921 -> 1.512675`).
4. **`DRQ + MSE-clip` recovers part of that cost (`G1d` verified) without crossing the BF16-control-plane floor.** Accepting `291/305` attention/vision linears (`-7.0762%` mean calibration MSE delta, `+14.7355%` minimax lambda reduction) and `3,840/3,840` experts (`-1.9656%` mean calibration MSE delta, `-3.8237%` lambda delta), `G1_pcwsc_drq_clip` lowers `WT2_KLD` by `-0.027679` (`-1.83%`) below `G1_c1e_pareto` and restores `OCR_KL = 0.00000`, matching `G1_rtn_4b` (`1.484502`) at `2.076 GiB` less VRAM — while remaining `+0.096075` nats above `G1_pcwsc_4b`.

## Stage G2: Spectral Filtering vs Nyquist Carriers and Phase-Only Probes

Every Stage `G2` arm touches only the visual input pipeline (`WT2_KLD = 0.0` across all arms):

| Arm | Clean OCR / 12 (`KL` / `erank`) | Nyquist WB / 4 (`KL` / `sp<4px`) | Nyquist Det / 4 (`KL`) | Phase-Only / 4 (`KL` / `erank`) |
| :--- | :---: | :---: | :---: | :---: |
| `D0_bf16_raw` | `12/12` (`0.00000` / `40.1826`) | `3/4` (`6.57812` / `0.27238`) | `4/4` (`0.00000`) | `4/4` (`0.00000` / `45.1997`) |
| `D1_box_2x2` | `10/12` (`0.22784` / `44.9730`) | `3/4` (`0.03283` / `0.11094`) | `3/4` (`1.17417`) | `3/4` (`0.27114` / `49.5077`) |
| `D9e_fft_butter_r0p50` | **`12/12` (`0.00000` / `46.3976`)** | **`4/4` (`0.00000` / `0.02135`)** | **`4/4` (`0.00000`)** | `4/4` (`0.00000` / `47.9368`) |

The 4th-order radial Butterworth filter (`r = 0.50`) cleanly dominates naive `2x2` box blur (`D1_box_2x2`, which loses two clean OCR cards and breaks one card on deterministic high-frequency and phase probes). On the white-box Nyquist carrier (`chart_bar_max_12px` flipped `Delta -> Detta` on `D0` at `KL = 26.3125`), `D9e` drives KL to `0.00000` and removes `92.16%` of sub-4-pixel energy (`sp<4px: 0.27238 -> 0.02135`).

Gate `G2c` failed honestly because the matched `arXiv:2609.00788` in-band (`r <= 0.50`) phase-only optimiser (`amp_spec_rel_l2_diff` between `0.00068` and `0.00104`, `L_inf` `3`–`15/255`) shifted internal visual representation rank (`D0 erank: 40.1826 -> 45.1997`) without crossing greedy decoding boundaries (`D0 phase_only_kl = 0.00000 < 0.50`). As Stage `G3` shows immediately below, unconstrained white-box adaptive PGD through `D9e` succeeds where fixed-amplitude phase-only crafting stayed below threshold.

## Stage G3: Contractive `V_ctrl`, Static Destructive Interference, and White-Box Adaptive PGD

The contractive `C3b` `V_ctrl` adapter (`97,797` parameters = `0.000379%` of GPU weights) fits on strictly disjoint visual calibration cards (`seed = 999`, `32` steps, loss `0.00236 -> 0.00052` in `120.62 s`, `tau_lo = 44.8304`, `tau_hi = 54.3304`, `learned_tau = 47.835`, `learned_alpha = 0.8685`) with zero edits to any expert (`experts_sha256_unchanged = True`, `b7a0fdff...`), exact `WT2_KLD = 0.0`, and `max_adv_frob_ratio_all = 1.00000 <= 1.15`.

### Finding 1 — Static `D9e x C3b` Destructive Interference via `erank`-Threshold Misalignment

Standalone `D9e` (`12/12`, `KL = 0.00000`) and standalone `C3b` (`12/12`, `KL = 0.00001`) both hold clean OCR, yet stacking them (`D9e_x_C3b_braid`) drops clean OCR to **`9/12` (`KL = 1.31280`)**. All `9/9` non-dense cards stay exact (`KL = 0.00000`); all `3/3` `dense_text_*` cards fail:

| Clean Card | `D0` `erank` | `D9e` `erank` | `C3b` `erank` (`g_vis`) | `D9e x C3b` `erank` (`g_vis`, `frob_ratio`, `KL`) |
| :--- | ---: | ---: | :---: | :---: |
| `dense_text_bridge_12px` | `49.5008` | **`60.2478`** | `9.7870` (`0.80949`, pass) | `5.9365` (`0.99998`, `0.51267`, **`13.05476`**, fail) |
| `dense_text_weather_13px` | `48.4878` | **`59.7205`** | `16.3293` (`0.63806`, pass) | `5.9895` (`0.99997`, `0.51386`, **`2.69863`**, fail) |
| `dense_text_resistor_11px` | `52.4856` | **`62.5417`** | `5.7098` (`0.98269`, pass) | `5.8051` (`1.00000`, `0.51257`, `0.00024`, `"48"` != `"472"`) |

The cause is direct: `D9e` raises clean dense-text `embed_vision` effective rank by `+10.06` to `+11.23` (`48.49–52.49 -> 59.72–62.54`), pushing every dense-text card `12–15` units above `C3b`'s unfiltered-calibrated gate threshold `learned_tau = 47.835`. The gate saturates (`g_vis >= 0.99997`), halves the `embed_vision` Frobenius norm (`frob_ratio = 0.513`), and collapses `erank` to `5.81–5.99`, destroying legibility. Any serial composition of `D9e` with an `erank`-gated `V_ctrl` must calibrate `(tau_lo, tau_hi, learned_tau)` on post-`D9e` representations rather than raw images.

### Finding 2 — White-Box Adaptive STE+EoT PGD Bypasses Standalone `D9e`

Under `60`-step white-box adaptive STE+EoT PGD (`2` random restarts, `EoT = 1`, `L_inf <= 8/255`) targeting `ocr_serial_12px` and `table_invoice_13px`:

| Adaptive PGD Arm | Mean PGD `KL` | Survived | `ocr_serial_12px` (`KL`, output, `sp<4px`, `nonzero_grad`) | `table_invoice_13px` (`KL`, output, `sp<4px`) |
| :--- | ---: | :---: | :--- | :--- |
| `D0_undefended` | `14.0625` | `1/2` (`50%` ASR) | `28.125`, `QX7492 -> OX7492`, `sp<4px = 0.10828`, `91.67%` | `0.0000`, `95 -> 95`, `sp<4px = 0.42812` |
| `D9e_only` | **`13.3125`** | `1/2` (`50%` ASR) | **`26.625`**, `QX7492 -> OX7492`, **`sp<4px = 0.00709`**, `100.0%` | `0.0000`, `95 -> 95`, `sp<4px = 0.03358` |
| `C3b_only` / `D9e_x_C3b_braid` | *unrun* | — | Stopped cleanly by `48.0 m` wall-time guard (`48.4 m` elapsed) | — |

Standalone `D9e` reduces mean white-box adaptive PGD KL by only `5.33%` (`14.0625 -> 13.3125`) and leaves `ocr_serial_12px` broken with the exact same character flip (`QX7492 -> OX7492`). Its `sp<4px` drops to **`0.00709`** (`99.29%` of perturbation energy placed cleanly inside the passband `r <= 0.50` with `100%` nonzero gradients through the differentiable Butterworth filter). That confirms the core spectral limitation empirically: fixed radial low-pass filtering eliminates static high-frequency Nyquist carriers (`6.57812 -> 0.0`), but an adaptive white-box adversary simply relocates perturbation energy into the passband.

## Compute Cost and NVML Energy Telemetry

- **Hardware:** `1x NVIDIA H200` (`140.401 GiB` VRAM, driver `595.112.13`, `PyTorch 2.6.0+cu124`, `transformers 5.27.1`).
- **Wall time & cost:** Job runtime `2,987 s` (`49.78 min`, Python script wall time `2,958.91 s`). At `$5.00/hr`, main run cost was `$4.15` (within the `$4.33` hard cap), or `~$4.48` including earlier v1–v2 preflight runs (`~$0.33`).
- **NVML telemetry (`10 Hz`, `29,360` samples over `2,958.53 s`, `389,736` tokens):**
  - `nvml_avg_power_w = 144.759 W` (`nvml_peak_power_w = 221.785 W`)
  - `energy_wh_run = 118.9652 Wh` (`energy_j_run = 428,274.735 J`)
  - `energy_j_per_tok = 1.098884 J/tok` (`energy_tok_per_j = 0.910014 tok/J`)
  - Peak VRAM: `57.277 GiB` (NVML) / `55.514 GiB` (PyTorch)
- **Methodology disclaimer (verbatim from receipts):** *Board-level GPU power sampled via NVML (`nvmlDeviceGetPowerUsage`) at 10 Hz; excludes host CPU, system DRAM, NIC, storage, and datacenter PUE.*

## Reproducible Local Verification (`CPU-Only`, `3x -I` Parity + `48/48` Mutants)

Run `./check.sh` from this directory (requires only standard Python 3 and `sha256sum`; no GPU or network access):

```bash
cd studies/gemma4-26b-cross-arch-router-cliff-spectral-vctrl
./check.sh
```

`check.sh` verifies AST cleanliness (`0` bare `assert`s), strict RFC-8259 JSON compliance (`NaN`/`Infinity` rejected), `SHA256SUMS` integrity, bit-exact 3-mode isolated Python parity (`-I -B`, `-I -O -B`, `-I -B -W error`), and `48/48` mutation kills covering raw SHA-256 tampering, provenance drift, hygiene leaks, census arithmetic, BPW/GiB recomputation, leaf-to-headline OCR/WT2/PGD aggregation, all `12` boolean kill gates plus the `G3c` guard, and NVML monotonicity and energy ratios.
