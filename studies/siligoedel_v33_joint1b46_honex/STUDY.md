# Stacking Joint1b × 4/6 NVFP4 and Hone-X 24B on SiliGoedel-V3.2: Live Lean 4.36.0 Verification and an Honest No-Publish Result

Stacking low-bit quantisation directly onto an already sleep-consolidated theorem prover (`ahrazzle/SiliGoedel-V3.2`) rather than starting from stock weights (`PrincetonPLI/Goedel-Prover-V3`) behaves constructively across every controlled ablation — higher weight SQNR (`+1.8050 dB`), lower held-out WikiText-2 perplexity (`8.5983` vs `8.6666` and `8.6239`), zero tactic-loop rejections, and `+3` more Lean `4.36.0` proofs verified (`19/80` vs `16/80` for both stock quantisation and plain NVFP4) — yet data-free round-to-nearest (RTN) quantisation across all `400` linear projections still loses `10` theorems against the BF16 flagship (`29/80 -> 19/80`, `65.52%` retention). Adding a strictly causal, zero-float `24`-byte `Hone-X` escalation controller (`Hone-X 24B`) tracks both `5%` and `10%` budgets within `0.056 pp` with zero BF16 peeking, stretches greedy trajectory agreement `6.82×` (`mean_first_diff` `10.44 -> 71.22` tokens, exceeding stock BF16), and recovers `4` of the `10` lost theorems (`23/80`, `79.31%` retention, while a matched `10%` random-escalation null adds `+0`). Because neither the standalone quantised stack (`65.52% < 85%`) nor the `Hone-X 24B` guarded stack (`79.31% < 92%`) met the preregistered retention floor for public model release, **no model checkpoint was published to Hugging Face**. The complete H200 receipts, Lean `4.36.0` verification records, and offline pure-stdlib verification suite are committed here so the constructive braid and the dense-GDN autoregressive cliff are both on the record.

## Experimental Lineage and Protocol

Every quantised arm in this study starts from the exact same `64`-layer hybrid architecture (`48` Gated DeltaNet linear-attention layers interleaved with `16` full-attention layers, `333` vision-encoder tensors stripped, `400` quantisable linear weight matrices totalling `24,326,963,200` linear parameters / `48.65 GB` in BF16):

- **Upstream base:** `PrincetonPLI/Goedel-Prover-V3` at revision `a3c768ef80fa584bee63777bc68eecaf6c0858ca`.
- **Flagship stacked onto:** `ahrazzle/SiliGoedel-V3.2` at revision `06726556b10be7b54156deba9d700dd6eeca2134`, merging `192` sleep-consolidation LoRA adapters (`lora_arm1_snrem_usws.safetensors`, scale `0.25`, SHA-256 `33737298579c25ab65e9cb0f1960a0788278adee88149ac685189fc837319e54`) into the BF16 weights before quantisation, paired with `SchmittProofLoopStabilizer`.
- **Formal benchmark:** `80` held-out Pure-Init Lean `4.36.0` theorems (`test_eval_80.jsonl`, SHA-256 `00617c16d2552bb3e6e789ec9ee172b6e637936a4a03581190dba80cb893be24`, `16` theorems across each of `5` formal modules), decoded deterministically (greedy, `max_new_tokens = 384`) and graded independently by `lean` + `leanchecker --fresh` (`640` graded proofs across `8` arms, **`0` axiom violations**).
- **Out-of-sample controller calibration:** `16` held-out development theorems (`3,642` tokens, `[0, 0, 0]` overlap across dev/test/cal splits), producing initial quantized-margin thresholds $\tau_{0,5\%} = 0.25$ (`q32 = 1073741824`) and $\tau_{0,10\%} = 0.375$ (`q32 = 1610612736`).
- **Held-out language modelling:** WikiText-2 test split (`wt2_test_sha256` `c5b5caea5bd655cb221545a484f2f0f59d35092a17a66840d7b9513d0b99687d`, `64` chunks of `512` tokens = `64 × 511 = 32,704` predicted next tokens, `0` NaN/Inf batches).

One distinction matters when reading the throughput and VRAM columns below: Arms `1`–`3` evaluate the exact bit-level arithmetic of `Joint1b × 4/6` (`5.5625 bpw`, `2.8764×` linear-layer compression) and `Plain NVFP4` (`4.50 bpw`, `3.5556×`) via simulated dequantised BF16 matmuls rather than packed FP4 kernels, and Arms `4`–`6` hold the simulated-quantised model and the BF16 fallback co-resident in H200 VRAM (`112.9 GiB` peak NVML) so exact zero-peeking BF16 catch-up can be verified on every escalated step (`fp_catchup_calls == escalated_steps`). The wall-clock and energy numbers therefore measure simulated-arithmetic evaluation and full-context catch-up on an uncontrolled cloud H200, not packed-kernel deployment throughput.

## Main 8-Arm Controlled Results (`NVIDIA H200`, `1,981.91 s`)

| Arm | Scheme & Control | Linear BPW | SQNR (dB) | WT2 PPL | Lean `4.36.0` Pass@1 | 95% Wilson CI | Loops | Live Esc % | Esc Change % | Aligned Tok Match | Mean First Diff |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `Arm 0s` | Stock BF16 (diagnostic) | `16.0000` | — | `8.4335` | `28/80` (`35.00%`) | `[25.45%, 45.92%]` | `2` | `0.000%` | — | `27.04%` | `69.58` |
| `Arm 0` | `SiliGoedel-V3.2` BF16 (ref) | `16.0000` | — | `8.4030` | `29/80` (`36.25%`) | `[26.57%, 47.19%]` | `1` | `0.000%` | — | `100.00%` | — |
| `Arm 1` | Stock + `Joint1b × 4/6` | `5.5625` | `22.2624` | `8.6239` | `16/80` (`20.00%`) | `[12.70%, 30.05%]` | `2` | `0.000%` | — | `3.63%` | `6.36` |
| `Arm 2` | `V3.2` + Plain NVFP4 | `4.5000` | `20.4574` | `8.6666` | `16/80` (`20.00%`) | `[12.70%, 30.05%]` | `5` | `0.000%` | — | `5.47%` | `12.66` |
| `Arm 3` | `V3.2` + `Joint1b × 4/6` (`0%`) | `5.5625` | `22.2624` | `8.5983` | `19/80` (`23.75%`) | `[15.76%, 34.14%]` | `0` | `0.000%` | — | `4.90%` | `10.44` |
| `Arm 4` | `Arm 3` + `Hone-X 24B` (`5%`) | `5.5625` | `22.2624` | — | `23/80` (`28.75%`) | `[19.99%, 39.46%]` | `1` | `4.989%` | `37.27%` | `11.98%` | `29.73` |
| `Arm 5` | `Arm 3` + `Hone-X 24B` (`10%`) | `5.5625` | `22.2624` | — | `23/80` (`28.75%`) | `[19.99%, 39.46%]` | `1` | `9.944%` | `29.44%` | `25.66%` | `71.22` |
| `Arm 6` | `Arm 3` + `Random-10%` Null | `5.5625` | `22.2624` | — | `19/80` (`23.75%`) | `[15.76%, 34.14%]` | `1` | `10.294%` | `3.49%` | `5.31%` | `11.88` |

Every arm passed `zero_peeking_verified == True`, `nan_inf_detected == 0`, and `0` Lean axiom violations across all `640` proofs. `Arm 5` (`Hone-X 24B` at `9.944%` escalation) matches `Arm 0` BF16 bit-for-bit on `19/80` complete proof sequences (`23.75%` exact sequence match, above Stock BF16's `18/80`), whereas `Arm 6` (`Random-10%` at `10.294%` escalation) produces only `8/80` exact matches (`10.00%`) and changes the quantised argmax on just `3.49%` of escalated steps (`84/2,404`) against `29.44%` (`642/2,181`, **`8.42×`** higher yield) for `Arm 5` and `37.27%` (`401/1,076`, **`10.67×`** higher yield) for `Arm 4`.

## Exact Paired Statistics (McNemar + Holm–Bonferroni)

Because $n = 80$ theorems gives limited statistical power for `3`–`4` theorem paired shifts, every comparison is reported with exact two-sided binomial McNemar $p$-values and step-down Holm–Bonferroni adjustment across all `7` preregistered contrasts:

| Comparison | `A` only | `B` only | Discordant | Net $\Delta$ | Exact $p$ (two-sided) | $p_{\text{Holm}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Arm 3` (`V3.2+J1b46`) vs `Arm 0` (`V3.2 BF16`) | `4` | `14` | `18` | `-10` | `0.03088379` | `0.21618653` |
| `Arm 3` (`V3.2+J1b46`) vs `Arm 1` (`Stock+J1b46`) | `4` | `1` | `5` | `+3` | `0.37500000` | `1.00000000` |
| `Arm 3` (`V3.2+J1b46`) vs `Arm 2` (`V3.2 Plain`) | `6` | `3` | `9` | `+3` | `0.50781250` | `1.00000000` |
| `Arm 4` (`Hone-X 5%`) vs `Arm 3` (`0%`) | `5` | `1` | `6` | `+4` | `0.21875000` | `1.00000000` |
| `Arm 5` (`Hone-X 10%`) vs `Arm 3` (`0%`) | `5` | `1` | `6` | `+4` | `0.21875000` | `1.00000000` |
| `Arm 5` (`Hone-X 10%`) vs `Arm 6` (`Random 10%`) | `6` | `2` | `8` | `+4` | `0.28906250` | `1.00000000` |
| `Arm 0` (`V3.2 BF16`) vs `Arm 0s` (`Stock BF16`) | `4` | `3` | `7` | `+1` | `1.00000000` | `1.00000000` |

None of the `7` theorem-level Pass@1 differences crosses $\alpha = 0.05$ after Holm–Bonferroni correction at $n = 80$; only the unadjusted `Arm 3 vs Arm 0` loss (`4` vs `14`, $p = 0.0309$) is nominally significant on its own. What separates signal from noise here is the convergence of the paired theorem direction with the high-N token-level measurements (`21,569`–`23,354` live decode steps per arm and `4,208` teacher-forced gold-proof tokens).

## Per-Layer Weight Geometry and Teacher-Forced Flip Diagnostics

Across all `400` linear matrices (`24.33B` parameters), `Joint1b × 4/6` delivers uniform fidelity with no outlier layer group:

| Matrix Group | Matrices | Linear Params | `Plain NVFP4` SQNR (dB) | `Joint1b × 4/6` SQNR (dB) | Gain (dB) | `bypass` % | `sel4` % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_mlp_mat` | `192` | `17,112,760,320` | `20.4524` | `22.2619` | `+1.8095` | `41.98%` | `39.71%` |
| `gdn_linear_attn_mat` | `144` | `5,536,481,280` | `20.4605` | `22.2633` | `+1.8028` | `41.97%` | `39.67%` |
| `full_attn_qo_mat` | `32` | `1,509,949,440` | `20.4672` | `22.2629` | `+1.7957` | `42.03%` | `39.55%` |
| `full_attn_kv_mat` | `32` | `167,772,160` | `20.5230` | `22.2598` | `+1.7368` | `42.26%` | `38.98%` |
| **Overall (`Arm 3`)** | **`400`** | **`24,326,963,200`** | **`20.4574`** | **`22.2624`** | **`+1.8050`** | **`41.98%`** | **`39.69%`** |

On the `4,208` teacher-forced gold-proof tokens (where `Arm 0` BF16 mean NLL is `0.181726`), `Arm 3` (`Joint1b × 4/6`) produces mean NLL `0.181067` and flips only `111/4,208` argmax tokens (`2.6378%`, vs `113/4,208` = `2.6854%` for `Arm 2` Plain NVFP4). Negative quantised logit margin $-\Delta = -(z_{(1)} - z_{(2)})$ predicts those flips with **`0.983967` AUROC** (`0.973364` on Plain NVFP4):

- **`Hone-X 24B` (`5%` target, teacher-forced):** escalates `136/4,208` tokens (`3.2319%`), catching `68/111` true flips (`61.26%` recall, `50.00%` precision = **`18.96×`** base-rate lift).
- **`Hone-X 24B` (`10%` target, teacher-forced):** escalates `291/4,208` tokens (`6.9154%`), catching **`101/111` true flips (`90.99%` recall**, `34.71%` precision = **`13.16×`** base-rate lift).
- **`Random-10%` matched null (teacher-forced):** escalates `289/4,208` tokens (`6.8679%`), catching only `8/111` flips (`7.21%` recall, `2.77%` precision).

Both live `Hone-X 24B` runs satisfy the exact rational budget ceiling $E_T \le p^* T + d_{\mathrm{hard}} + (1 - p^*)$ in `24` bytes of integer state with `0` hard-cap hits (`Arm 4`: `1,076 <= 1,095.14`, final state `00b5844000000000000034d0fdffffff90f4090000000000`, FNV-1a `fd4cb67196911510`; `Arm 5`: `2,181 <= 2,210.00`, final state `f7b0f4830000000000009be6f3ffffff717278ffffffffff`, FNV-1a `02d0367d30bc00a5`).

## Why Data-Free RTN Failed the Release Gate Despite High SQNR and Low PPL Shift

This discrepancy is the main finding of the study. Static metrics look almost harmless — uniform `22.26 dB` SQNR across every one of the `400` linear matrices, only `+0.195` WikiText-2 PPL drift (`8.403 -> 8.598`), and a `2.64%` teacher-forced token flip rate — yet live Lean `4.36.0` Pass@1 drops from `29/80` to `19/80`.

The mechanism sits in the compounding dynamics of greedy autoregressive formal proof search through `64` dense layers (`48` recurrent Gated DeltaNet state updates + `16` full attention blocks) when **all `400` linear matrices** are quantised data-free without activation whitening or post-quantisation adaptation. A `2.64%` per-step flip rate implies an expected first divergence well inside the preamble of a `273`-token proof; empirically, `Arm 3` diverges from `Arm 0` at `mean_first_mismatch_pos = 10.44` tokens (`Arm 1` Stock at `6.36`). Once a single tactic token or binder name flips early in a Lean proof, downstream GDN recurrent states propagate off-manifold and compiler rejections shift sharply into structural violations (`ERR_STATEMENT_TAMPERED`: `29 -> 37`; `ERR_BANNED_SECONDARY_DECL`: `0 -> 7`).

`Hone-X 24B` confirms this diagnosis directly: escalating only the `9.94%` lowest-margin tokens pushes `mean_first_mismatch_pos` `6.82×` later (`10.44 -> 71.22`, exceeding Stock BF16's `69.58`) and lifts Pass@1 from `19/80` to `23/80`, because the remaining `~9%` of flips (`10/111` teacher-forced flips that occur even at medium margins) still accumulate over `270+`-token proofs. Reaching `>= 92%` BF16 retention (`>= 27/80`) on a dense `64`-layer hybrid GDN prover almost certainly requires addressing the weight perturbation *in the data manifold* rather than via pre-quantisation RTN alone:

1. **Activation-aware whitening (`PC-WSC`, $H_a = H + a I$) or selective BF16 retention on recurrent GDN + attention projections** (`144 + 64 = 208` matrices representing `29.65%` of linear parameters, leaving `70.35%` in `dense_mlp_mat` quantised).
2. **Post-quantisation masked-proof KL LoRA recovery** trained directly on top of the frozen `Joint1b × 4/6` quantised weights rather than merging sleep-consolidation adapters before quantisation.

## Preregistered Decision Gates (Honest No-Publish Enforcement)

- **Gate 1 (Constructive stacking braid): `PASS`** — `Arm 3` beats `Arm 2` on SQNR (`22.2624 > 20.4574 dB`), beats `Arm 2` on Pass@1 (`19/80 >= 16/80`), and beats `Arm 1` (`Stock + Joint1b × 4/6`) on Pass@1 (`19/80 >= 16/80`).
- **Gate 2 (`Hone-X 24B` zero-float causal control): `PASS`** — live escalation error is `0.011 pp` (`4.989%` vs `5%`) and `0.056 pp` (`9.944%` vs `10%`), both within `±2.0 pp`, with `0` BF16 peeking, beating `Arm 6` (`Random-10%`) on Pass@1 (`23/80 > 19/80`) and aligned token match (`25.66%` vs `5.31%`).
- **Gate 3 (Public Hugging Face release eligibility): `FAIL` -> NO-PUBLISH** — `Arm 3` retains `19/29 = 65.52%` (`< 85%` floor) and `Arm 4/5` retain `23/29 = 79.31%` (`< 92%` floor). No degraded checkpoint was pushed to Hugging Face.

## Board-Level NVML Telemetry (`10 Hz`, Uncontrolled Cloud H200)

> **Energy & Physical-Floor Disclaimer:** Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). Board-level GPU power is sampled via NVML `nvmlDeviceGetPowerUsage` at `10 Hz` (trapezoidal integration over wall time) and excludes host CPU, DRAM, NIC, storage, and datacentre PUE overhead. Board-rail GPU energy per token sits orders of magnitude above the Landauer physical erasure floor ($k_B T \ln 2 \approx 2.87 \times 10^{-21}\,\mathrm{J/bit}$ at $300\,\mathrm{K}$) because CMOS capacitance switching, HBM/SRAM data movement, and static leakage dominate real silicon dissipation.

| Arm | Wall (s) | Gen Tok/s | Avg Power (W) | Peak Power (W) | Energy (J/tok) | Tok/J | Run Energy (Wh) | Peak VRAM NVML / Torch (GiB) | NVML Samples |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Arm 0s` (`Stock BF16`) | `109.82` | `197.42` | `516.34` | `682.03` | `2.6137` | `0.3826` | `15.7413` | `62.62 / 60.61` | `1,090` |
| `Arm 0` (`V3.2 BF16`) | `108.95` | `207.48` | `526.89` | `686.00` | `2.5387` | `0.3939` | `15.9415` | `63.66 / 60.61` | `1,082` |
| `Arm 1` (`Stock+J1b46`) | `108.65` | `207.78` | `531.58` | `688.94` | `2.5570` | `0.3911` | `16.0352` | `64.83 / 60.61` | `1,079` |
| `Arm 2` (`V3.2 Plain`) | `108.67` | `189.09` | `527.44` | `691.65` | `2.7872` | `0.3588` | `15.9085` | `64.30 / 60.61` | `1,079` |
| `Arm 3` (`V3.2+J1b46`) | `112.05` | `194.67` | `517.80` | `693.62` | `2.6596` | `0.3760` | `16.1144` | `64.65 / 60.61` | `1,114` |
| `Arm 4` (`Hone-X 5%`) | `264.19` | `81.64` | `362.43` | `681.53` | `4.4391` | `0.2253` | `26.5961` | `112.86 / 106.67` | `2,625` |
| `Arm 5` (`Hone-X 10%`) | `370.85` | `59.14` | `320.15` | `677.86` | `5.4119` | `0.1848` | `32.9717` | `112.87 / 106.67` | `3,683` |
| `Arm 6` (`Random 10%`) | `406.43` | `57.46` | `308.46` | `670.60` | `5.3680` | `0.1863` | `34.8232` | `113.01 / 106.67` | `4,036` |

## Offline Reproduction and Verification

No GPU, network access, or third-party Python packages are required to audit every figure, seal, rational McNemar/Holm p-value, `400`-matrix SQNR table, `Hone-X 24B` golden trace, and `Joint1b × 4/6` algebraic witness in this directory:

```bash
cd studies/siligoedel_v33_joint1b46_honex
sha256sum -c SHA256SUMS
python3 -I -B verify_all.py
python3 -I -O -B verify_all.py
python3 -I -B -W error verify_all.py
python3 -I -B test_mutations.py
```

### Files in This Study

- `honex_24b_ctrl.py` — Pure-stdlib zero-float `24`-byte Q32.32 `Hone-X` causal escalation controller with exact `fractions.Fraction` budget theorem and `8` golden FNV-1a traces.
- `quant_joint1b46_core.py` — Bit-exact `Joint1b × 4/6` NVFP4 (`5.5625 bpw`) and `Plain NVFP4` (`4.50 bpw`) pure-stdlib reference oracle + PyTorch GPU implementation.
- `siligoedel_joint1b46_loader.py` — Streamed shard loader for `PrincetonPLI/Goedel-Prover-V3` + `ahrazzle/SiliGoedel-V3.2` LoRA merging, vision-encoder stripping, and per-layer SQNR auditing.
- `run_siligoedel_v33_stack_h200.py` — Full `8`-arm H200 runner (Stage 0 out-of-sample calibration, `400`-matrix SQNR audit, WikiText-2 PPL, teacher-forced gold-proof diagnostics, live greedy Lean `4.36.0` + `leanchecker --fresh` grading, and `10 Hz` NVML telemetry).
- `launch_h200_exp.sh` — Reproducible H200 container launcher (parameterised mount paths, Lean `4.36.0` tarball extraction, fail-closed `6/6` CPU+Lean self-test before GPU run).
- `receipts/FINAL_EXPERIMENT_RECEIPT.json` — Cryptographically sealed master receipt (`receipt_sha256`: `6f20c23b9a43bbcddcc36a060debb613adb3deaed4e0506956e658e5c3db8974`).
- `receipts/SQNR_PER_LAYER_AUDIT.json` — Sealed per-layer SQNR, rel-RMSE, `bypass`, `sel4`, and packed-byte audit across all `400` matrices × `3` quantised arms (`receipt_sha256`: `123e43f16567823ee202cf3dec6ecdfe7cab73d0353876ecf3ab3853d52d19b4`).
- `verify_all.py` — Pure-stdlib fail-closed offline verifier recomputing every metric, hash, Wilson CI, rational McNemar/Holm test, NVML identity, and decision gate from scratch.
- `test_mutations.py` — `18` adversarial mutation tests proving `verify_all.py` rejects both hash tampering and re-signed semantic tampering.
- `SHA256SUMS` — Complete SHA-256 manifest covering every file in the study directory.
