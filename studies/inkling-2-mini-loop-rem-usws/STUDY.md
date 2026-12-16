# Looped-MoE Routing Coupling, Control-Plane REM, and Inference-Time Schmitt-PAC Stall Control on Inkling-2-Mini

`thinkingmachines/Inkling-2-Mini` (`5703cc202c34`, Apache-2.0) pairs a `128`-expert `top-8` Mixture-of-Experts backbone (`26.4B` total parameters, `3.4B` active per physical layer, `5.4B` effective active across three passes) with a `12`-layer recurrent core (physical layers `6..17` executed for three passes, yielding `48` logical routed steps per token). Its release documentation explicitly notes reasoning-loop stalls in high-effort traces. The model stores its `3,072` expert matrices in mixed ModelOpt NVFP4/MXFP8 (`~24.5B` parameters, `92.7%` of weights) while keeping its attention projections, loop message gates, and MoE routers in BF16/FP32 (`192` weight matrices, `644,087,808` control-plane parameters).

That architectural split raises two clean, falsifiable questions tested under one locked preregistration (`preregistration.json`, SHA-256 `c73c9898006392fdeb6147f18dcadab3ef1d582406e81f64dc6d06ab43289b90`):

1. **Track B1 (weight-space control plane on a single NVIDIA H200, experts untouched):** Does the `48`-step looped router satisfy the exact uniform pairwise co-activation law `7/2032` with non-random spectral block structure and cross-pass Hessian shift, and can `H`-orthogonal rank-`64` residual-energy damping (`REM`) applied solely to the `192` control-plane weights suppress off-manifold amplification (`DreamAmp` / `AdvAmp`) and reasoning stalls at `0.00 ms` inference latency overhead while keeping `WT2 KLD <= 0.05`?
2. **Track B2 (zero-weight inference-time controller on the live `thinkingmachines/inkling-2-mini` streaming endpoint, `$0` GPU):** Can a dual-threshold hysteretic Schmitt-trigger coupled to a `1:r:r^2` (`r = 4`) phase-amplitude-coupling (PAC) hazard monitor interrupt reasoning-loop stalls with zero dwell violations, zero false cutoffs on clean prompts, and lower switching chatter than single-threshold cutoffs?

Two of the four preregistered gates **PASS** and two **FAIL** cleanly. Because Gate 2 (safe control-plane-only REM suppression) fails, the checkpoint release gate returns an explicit **`NO_GO`** for publishing `ahrazzle/Inkling-2-Mini-LoopREM`.

---

## Preregistered Gate Scorecard

| Gate | Criterion | Observed Result | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1 — Looped-MoE USWS** | `max_mean_pair_abs_err <= 1e-8`, Fiedler beats random on `>= 18/24` physical layers, AND `cross_pass_hessian_p1_p2_over_null > 1.0` | `max_err = 0.00e+00`, Fiedler beats random on **`48/48` steps (`24/24` physical layers)**, but `p1_p2_over_null = 0.543` (`0.6161 / 1.1353`) | **FAIL** |
| **Gate 2 — Control-Plane REM** | At selected `eps*` (`WT2 KLD <= 0.05`, `Concise KLD <= 0.05`): `mean_suppression > 0.05`, strictly beats both rank-`64` nulls, bit-exact zero-drift restore, experts SHA unchanged | `eps* = 0.50`: `WT2 KLD = 0.01225`, `Concise KLD = 0.03852`, zero-drift `(True, True)`, experts untouched, but **`mean_suppression = -0.00954`** (`DreamRed = -1.60%`, `AdvRed = -0.31%`), trailing `null_rand_rem_orth` (`+2.61%`) | **FAIL** |
| **Gate 3 — Overdose Cliff** | `WT2 KLD(eps=1.5) / WT2 KLD(eps=0.3) >= 2.0` OR `WT2 KLD(eps=2.0) / WT2 KLD(eps=0.3) >= 4.0` | **`7.7709x`** at `eps = 1.50` (`0.05649 / 0.00727`) and **`12.4924x`** at `eps = 2.00` (`0.09081 / 0.00727`) | **PASS** |
| **Gate 4 — Schmitt-PAC (`$0` GPU)** | Clean FPR `<= 0.25`, `0` dwell violations, live accuracy drop `<= 10.0 pp`, non-negative chatter reduction vs single-mid | Clean FPR **`0.00%` (`0/4`)**, **`0`** dwell violations (`min_dwell_theorem = 2`, `dwell_required = 3`), live accuracy **`20/20 -> 20/20` (`0.0 pp` drop)**, chatter cut **`-83.33%`** vs single-mid and **`-72.22%`** vs single-high | **PASS** |
| **Checkpoint Release Gate** | All Gate 2 + suppression + accuracy + zero-drift conditions met for `ahrazzle/Inkling-2-Mini-LoopREM` | Gate 2 failed; safe control-plane-only REM does not achieve `>5%` suppression without crossing `WT2 KLD > 0.05` | **`NO_GO`** |

---

## Track B1: Live Looped-MoE Tomography and Control-Plane REM

### Execution and Numerical Parity

ModelOpt NVFP4/MXFP8 experts dequantise cleanly to BF16 in pure PyTorch (`48.601 GiB` VRAM post-load in `31.13s` on an `NVIDIA H200`, `140.4 GiB` VRAM). To bypass a `transformers==5.27.1` auto-dispatch incompatibility on PyTorch `2.6.0` (`memory_clock_rate`) while avoiding `6,144` blocking `torch.where` host-device syncs per generated token in eager MoE mode, the runner registers a hybrid dispatch (`batched_mm_experts_forward` for `n_tok <= 12` decode; `grouped_mm_experts_forward` for `n_tok > 12` prefill) and checks numerical parity against eager mode before touching any data:

- **2-token decode parity (`batched_mm` vs `eager`):** cosine `0.999869`, next-token KL `0.002334`, `816.0 ms -> 229.0 ms` (`3.56x` faster).
- **32-token prefill parity (`grouped_mm` vs `eager`):** cosine `0.999442`, next-token KL `0.001557`, `620.9 ms -> 279.9 ms` (`2.22x` faster).
- **Left-padded batched greedy decode parity (2 prompts vs unpadded single-prompt):** `kl_p0 = 0.000000`, `kl_p1 = 0.000000`, exact token match `True` on both prompts.

### Stage B1-1: 48-Step Looped-MoE USWS Co-Activation (`7/2032`) and Cross-Pass Shift

For `E = 128` experts with `k = 8` active per token, any binary `k`-hot router satisfies the exact mean off-diagonal pairwise co-activation identity `k(k-1) / (E(E-1)) = 56 / 16256 = 7/2032 = 0.0034448819...` and uniform balanced-half co-activation `1 - 2 * C(64, 8) / C(128, 8) = 0.993808`. Across all `48` logical steps on held-out WikiText-2 (`4,080` validation tokens), the empirical mean pairwise co-activation matches `7/2032` with maximum absolute error **`0.00e+00`**.

Out-of-sample spectral Fiedler bipartitions (fit strictly on calibration routing and evaluated on disjoint validation routing) reduce the regularised block-Schur cross-expert coupling `rho_usws` relative to matched random bipartitions on **`48/48` logical steps (`24/24` physical layers)**, while pairwise co-activation Gini sits `5.68x` above the uniform-routing null:

| Logical Segment | Steps | Pair Gini (Null) | OOS Macro-Half | OOS Fiedler `rho_usws` | Random Partition `rho_usws` | Weighted Fiedler `rho_usws` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pre_loop` (`L00..L05`) | 6 | `0.7356` (`0.1502`) | `0.8197` | `0.5686` | `0.7454` | `0.5695` |
| `core_p1` (`L06..L17`, pass 1) | 12 | `0.8804` (`0.1497`) | `0.8205` | `0.6774` | `0.8021` | `0.6472` |
| `core_p2` (`L06..L17`, pass 2) | 12 | `0.8632` (`0.1499`) | `0.8151` | `0.6351` | `0.7851` | `0.6354` |
| `core_p3` (`L06..L17`, pass 3) | 12 | `0.8491` (`0.1490`) | `0.8375` | `0.6255` | `0.7683` | `0.6305` |
| `post_loop` (`L18..L23`) | 6 | `0.8780` (`0.1495`) | `0.7791` | `0.6820` | `0.8086` | `0.6552` |

Across the three recurrent passes of the `12`-layer core, baseline hidden states move substantially (`mean_rel_drift_p1_p2 = 0.70618`, `mean_rel_drift_p2_p3 = 0.62120`; cosine `0.83716` then `0.80533`) and router selections turn over by `37.41%` (`P1 -> P2`) and `44.24%` (`P2 -> P3`), while `rho_usws` tightens monotonically across passes (`0.6774 -> 0.6351 -> 0.6255`).

**Why Gate 1 failed honestly (`p1_p2_over_null = 0.543`):** The trace-normalised Frobenius Hessian shift across passes on core `q_proj` inputs is substantial (`mean_shift_p1_p2 = 0.61607`, `mean_shift_p2_p3 = 0.44299`, `mean_shift_p1_p3 = 0.76612`), yet the preregistered split-half null averaged `1.13525`. Inspection of the calibration batching shows the exact cause: concatenating `16` WikiText-2 chunks followed by `12` concise chat-QA traces and bisecting at index `14` placed `14` WikiText-2 chunks in Half-A against `2` WikiText-2 chunks plus `12` chat-QA traces in Half-B. That unstratified split measured prose-versus-chat domain shift rather than an identically distributed split-half variance floor. Because the preregistration locked the unstratified split before execution, Gate 1 stays recorded as **FAIL** rather than being retroactively redefined.

### Stage B1-2: Control-Plane REM Sweep, Matched Nulls, and Component Ablations

`H`-orthogonal rank-`64` subspaces were extracted across all `192` control-plane matrices (`120` attention projections = `622.85M` params, `48` loop message-gate projections = `14.16M` params, `24` MoE routers = `7.08M` params; `644.09M` total, `23.5s`). Orthogonality to the protected calibration subspace (`mean_protected_trace_frac = 0.90813`, `min = 0.81045`) held to **`max_orth_leak = 5.00e-08`**, cutting calibration leakage `6.07x` relative to unprojected rank-`64` random perturbations (`mean_cal_leak_rem = 0.003887` vs `mean_cal_leak_rand_raw = 0.023580`).

Baseline measurements on the untouched model: `WT2 PPL = 7.9074`, `DreamAmp (L23/L0) = 6.196161` (`random_tokens = 8.41166`, `gaussian_embeds = 4.40105`), `AdvAmp (L23/L0) = 6.322672`, concise accuracy `8/12` (`66.67%`), high-effort loop-trap accuracy `1/8` (`12.50%`) with `5/8` stalls (`62.50%`) at `256` max tokens.

| Arm | `eps` | Rel `dW` | WT2 PPL | WT2 KLD | Concise KLD | `DreamRed` | `AdvRed` | Mean Supp. | Concise Acc | Trap Acc (Stalls) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `0.0` | `0.0000` | `7.9074` | `0.00000` | `0.00000` | `0.00%` | `0.00%` | `0.00%` | `8/12` | `1/8` (`5/8`) |
| `rem_full_eps_0p1` | `0.1` | `0.0164` | `7.8876` | `0.00426` | `0.01684` | `-1.87%` | `-12.01%` | `-6.94%` | `9/12` | — |
| `rem_full_eps_0p2` | `0.2` | `0.0327` | `7.8902` | `0.00539` | `0.02010` | `-3.11%` | `-0.90%` | `-2.00%` | `9/12` | — |
| `rem_full_eps_0p3` | `0.3` | `0.0489` | `7.8715` | `0.00727` | `0.02303` | `-2.82%` | `-15.38%` | `-9.10%` | `9/12` | — |
| **`rem_full_eps_0p5` (`eps*`)** | `0.5` | `0.0815` | `7.8650` | `0.01225` | `0.03852` | `-1.60%` | `-0.31%` | `-0.95%` | `8/12` | `2/8` (`5/8`) |
| `rem_full_eps_1p5` (overdose) | `1.5` | `0.2446` | `8.0320` | `0.05649` | `0.13850` | **`+10.17%`** | `-3.59%` | `+3.29%` | `9/12` | `2/8` (`6/8`) |
| `rem_full_eps_2p0` (overdose) | `2.0` | `0.3261` | `8.2578` | `0.09081` | `0.19888` | **`+17.35%`** | **`+13.17%`** | **`+15.26%`** | `9/12` | — |
| `null_rand_rem_orth` (`eps*`) | `0.5` | `0.0784` | `7.8689` | `0.00772` | `0.03569` | `-0.12%` | `+5.34%` | `+2.61%` | `9/12` | `2/8` (`5/8`) |
| `null_rand_raw` (`eps*`) | `0.5` | `0.0809` | `8.0267` | `0.01670` | `0.14622` | `-0.09%` | `-12.96%` | `-6.52%` | `9/12` | `2/8` (`6/8`) |
| `null_rand_raw_1p5` (overdose) | `1.5` | `0.2425` | `8.8314` | `0.10010` | `0.54660` | `+2.03%` | `-4.75%` | `-1.36%` | — | — |
| `rem_loop_controllers_only` | `0.5` | `0.0553` | `7.9049` | **`0.00131`** | **`0.00815`** | `+0.87%` | `-0.75%` | `+0.06%` | `9/12` | **`3/8`** (`5/8`) |
| `rem_attn_plus_ctrl_no_router` | `0.5` | `0.0814` | `7.8857` | `0.01062` | `0.03649` | `+0.79%` | `-8.14%` | `-3.68%` | `7/12` | `2/8` (`6/8`) |

Three empirical findings emerge cleanly from this table:

1. **Why control-plane-only REM fails Gate 2 in the safe regime (`eps <= 0.50`):** `H`-orthogonal projection works as designed on the calibration distribution—cutting `Concise KLD` by **`3.80x`** at `eps = 0.50` (`0.03852` vs `0.14622` for `null_rand_raw`) and **`3.95x`** at `eps = 1.50` (`0.13850` vs `0.54660`). Yet suppressing OOD amplification in a `26.4B` looped MoE without touching the `24.5B` SwiGLU expert weights (`92.7%` of parameters) does not cross zero at `eps <= 0.50`. Genuine dual suppression only activates once `eps` enters the overdose regime (`+10.17%` `DreamRed` at `eps = 1.50`, compared to `+2.03%` for `null_rand_raw_1p5` at `3.95x` higher Concise KLD; `+17.35%` `DreamRed` and `+13.17%` `AdvRed` at `eps = 2.00`, where `WT2 KLD = 0.09081`).
2. **Router perturbation flips `DreamRed` negative:** Comparing the two component ablations against `rem_full_eps_0p5` isolates the exact mechanism. Leaving the `24` MoE routers untouched (`rem_loop_controllers_only` and `rem_attn_plus_ctrl_no_router`) keeps `DreamRed` positive (`+0.87%` and `+0.79%`), whereas adding the `24` routers flips `DreamRed` to `-1.60%` by nudging OOD inputs onto un-damped expert pathways. Notably, `rem_loop_controllers_only` touches only `14.16M` parameters (`0.054%` of the model), keeps `WT2 KLD = 0.00131`, improves concise accuracy `8/12 -> 9/12`, and raises loop-trap accuracy `1/8 -> 3/8`, though stall counts (`5/8`) and `DreamRed` (`+0.87%`) remain far below the `>5%` suppression gate.
3. **Sharp overdose cliff confirmed (Gate 3 PASS):** Increasing `eps` from `0.30` to `1.50` and `2.00` drives `WT2 KLD` up by **`7.7709x`** and **`12.4924x`**, cleanly crossing the preregistered `(2.0x, 4.0x)` threshold.

### Stage B1-3: Bit-Exact Restore, NVML Energy, and Compute Spend

- **Bit-exact `zero_drift` restore (`True`, `True`):**
  - Control-plane SHA-256 (`192` matrices): before `a83199f06a57b97d21d927707ae9d30b2abbcca5d8fd61b5fbf0125cea5f1359` == after `a83199f06a57b97d21d927707ae9d30b2abbcca5d8fd61b5fbf0125cea5f1359`.
  - Experts Merkle SHA-256 (`3,072` experts, untouched throughout): before `9361347062f679ac994a40be104123b8b1a828e86654b7ff1bd465a6b13ba839` == after `9361347062f679ac994a40be104123b8b1a828e86654b7ff1bd465a6b13ba839`.
- **10 Hz NVML Telemetry (`NVIDIA H200`, driver `595.112.13`, `9,411` samples over `949.14s`):**
  - `nvml_avg_power_w = 276.052 W` (peak `458.425 W`), `peak_vram_torch_gib = 51.023 GiB` (`peak_vram_nvml_gib = 56.430 GiB`).
  - `energy_wh_run = 72.7812 Wh` (`262,012.331 J`), `total_tokens_processed = 169,592`, `energy_j_per_tok = 1.544957 J/tok`, `energy_tok_per_j = 0.647267 tok/J`.
  - *Methodology disclaimer:* Board-level GPU power sampled at `10 Hz` via NVML `nvmlDeviceGetPowerUsage` and integrated trapezoidally over wall time; excludes host CPU, DRAM, NIC, storage, and datacenter PUE.
- **Exact cloud spend (`hf_job_execution_metadata.json`):** Final completed H200 job (`ahrazzle/6b1ef54d83f78225c4a2fe7a`, `980s` container runtime, `953.15s` script wall) cost **`$1.3611`**. Including every prior failed or cancelled setup attempt on `a100-large` (using conservative log-derived runtimes where cancelled jobs report `--`), cumulative cloud spend across all `9` attempts totalled **`$2.9092`** (`3,209.0` GPU-seconds), staying within the `$3.75` hard cap.

---

## Track B2: Zero-Weight Schmitt-PAC Loop-Stall Controller (`$0` GPU)

While linear weight-space damping of the control plane alone could not suppress stalls at safe KLD, an inference-time **dual-threshold hysteretic Schmitt-trigger** (`theta_high = 0.50`, `theta_low = 0.26`, `ema_alpha = 0.25`, `delta_max = 0.20`, exact minimum-dwell theorem `ceil((0.50 - 0.26) / 0.20) = 2`, enforced `dwell_required = 3`, `min_chunks = 192`) coupled to a **`1:r:r^2` (`r = 4`, `r^2 = 16`) PAC hazard monitor** was evaluated live on `20` prompts (`4` clean sanity + `16` reasoning loop-traps) against the unguarded `thinkingmachines/inkling-2-mini` endpoint (`stage_b2_schmitt_pac.json`, locked under original v1 preregistration SHA-256 `99a4d100ca4718ec0eb9df0dbda6a9acb32958f82e73417016b81505ab53d1ff`).

| Metric | Unguarded Baseline | Live Schmitt-PAC | Delta / Replay Ablation |
| :--- | :---: | :---: | :--- |
| Exact answer accuracy (`n = 20`) | `20/20` (`100.0%`) | `20/20` (`100.0%`) | **`0.0 pp`** drop |
| Clean-prompt false-cutoff rate (`n = 4`) | `0/4` (`0.0%`) | **`0/4` (`0.0%`)** | Zero false interrupts |
| Live stall rate (`all 20` / `16 traps`) | `15.0%` (`3/20`) / `18.75%` (`3/16`) | **`5.0%` (`1/20`) / `6.25%` (`1/16`)** | **`-66.7%`** relative stall reduction |
| Mean 4-gram repetition / self-checks | `0.05367` / `1.45` | `0.04929` / `1.15` | `-8.2%` rep-4 / `-20.7%` self-checks |
| Total live output tokens (2-turn CLI recovery) | `13,876` (`693.8`/prompt) | `14,769` (`738.5`/prompt) | **`+6.436%`** (honest API boundary overhead) |
| Exact single-stream KV-cache replay savings | — | — | **`-7.839%`** overall (`p12: -61.7%`, `p13: -25.0%`, `p16: -48.9%`) |
| Controller chatter flips (exact 20-stream replay) | — | **`5` flips**, **`0`** dwell violations | **`-72.22%`** vs single-high (`18`), **`-83.33%`** vs single-mid (`30`) |

The live token count reveals an honest systems boundary: the controller caught all three stalled baseline prompts live (`p12`, `p13`, `p16`), cutting their pre-cutoff reasoning tokens from `4,931` to `2,850` (`-42.2%`), yet terminating a black-box streaming CLI and issuing a second-turn answer recovery call (rather than injecting a closing think-tag mid-stream) added `2,554` recovery tokens across those three prompts (`+473` net) and `3,458` recovery tokens across all `5` cut prompts (`+893` / `+6.436%` net across all `20`). On an in-engine KV-cache decoder capable of injecting the closing think token in-place, exact deterministic replay over the same `20` recorded streams projects a `7.84%` chunk reduction overall and `25%–62%` savings on stalled trajectories, with zero dwell violations and `72%–83%` fewer chatter transitions than single-threshold cutoffs.

---

## Reproducibility and Offline Verification

All five receipts, both runner scripts, the preregistration manifest, execution metadata, and sanitised logs are sealed in `SHA256SUMS`. Verification requires only Python 3 standard library (`fractions.Fraction`, `math.comb`, `hashlib`, `ast`) with zero GPU or external package dependencies:

```bash
bash studies/inkling-2-mini-loop-rem-usws/check.sh
```

`check.sh` enforces: (1) zero bare `assert` statements across all study Python files, (2) Track B2 deterministic self-test (`--selftest`), (3) `sha256sum -c SHA256SUMS`, (4) three-mode parity (`-I -B`, `-I -O -B`, `-I -B -W error`) of `python/verify_inkling2_receipts.py`, (5) three-mode `24/24` (`100%`) kill rate on `python/test_mutants.py` (`18` receipt/preregistration tamper mutants + `6` verifier AST logic mutants), and (6) zero `__pycache__` / `.pyc` bytecode left behind.
