# Track S221 Preregistration (`S220` `SOP-22` Forward-Unlock): `0-bpw` Linear-RoPE `k_bias` Separation + Per-Channel / `Had.16.3`-Seq `2-bit` `K` + `Sloane Had.16.3 * D * H_16` `2-bit` `V` (`<= 2.25 bpw`) on `Qwen2.5-1.5B` & `SiliQwen 2.0`

- **Track:** `S221`
- **Experiment ID:** `EXP-Q105d` (`S220` `SOP-22` Forward-Unlock + `S216` `U-1` Anti-Collapse RHT)
- **Status:** `LOCKED_BEFORE_LIVE_GPU`
- **Workspace:** `$HOME/Projects/expedition/track-s221-kv2bit-perch-had16/`
- **Methodology Laws:** Laws 1-5, `K-06` Single-Loader Guard (`host_resource_guard.py`), 1-Pass GPU, Strict `cal/eval` Separation (primary candidate selected strictly on `WT2_cal` PPL with zero peeking at `WT2_test`, eval Passkey, or eval ARC), True Live Bit-Packed KV Verification (`<= 2.25 bpw`, `>= 7.1x` compression at `L=2048`), Exact `0-bpw` Linear-RoPE `k_bias` Separation, Exact-Length Zero-Pad ARC Batching, Dual R5 Adversarial Controls (No `k_bias`-sep + Wrong-Sign/Wrong-Inverse Decoy), Live NVML Telemetry (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`), and Clean VRAM Teardown (`0 B`).

## 1. Scientific Motivation & Exact Per-Channel / `Had.16.3`-Seq Formulation

1. **Track S220 Diagnostic Unlock (`$HOME/Projects/expedition/track-s220-kv2bit-ropebias-had16/`):**
   - Exact `0-bpw` Linear-RoPE `k_bias` separation ($\mathrm{RoPE}_t(W_k h_t + b_k) = \mathrm{RoPE}_t(W_k h_t) + \mathrm{RoPE}_t(b_k)$) lifted Layer-0 `K_sig` SQNR by `+35.8 dB` (`-27.0 -> +8.73 dB`), cut `WT2 L=2048` blowup by `99.98%` (`21,926 -> 14.24`), and achieved `95.0%` Passkey on BF16 (`kbias`-only `2.0625 bpw`) and `100.0% (40/40)` Passkey on `SiliQwen 2.0` (`WT2 15.35` in `3.560 GiB` VRAM).
   - However, a residual `WT2` gap remained (`14.24` vs `10.30` BF16 -> `+3.94` PPL) because per-token `K` quantization hits the Gaussian 2-bit rate-distortion ceiling (`9.40 dB`), whereas `S220`'s locked `WT2_cal` diagnostic revealed that **per-channel `K` quantization (`g=128` along sequence axis) on zero-bias `RoPE_t(W_k h_t)` reaches `10.22 dB` (`+0.81 dB` above per-token `Had.16.3`/`Sylvester`!)**.
2. **Exact Dyadic `16D` Sequence-Axis Operator (`R_16 = Had.16.3 * D_16^bent * H_16`):**
   - Along the sequence axis per channel, low-frequency RoPE channels are nearly constant over `16` tokens, while attention-sink / needle tokens produce sparse single-token spikes.
   - Naive `Had.16.3 * D_16` inflates low-frequency DC crest (`1.0 -> 2.03`), while unrotated `I_16` collapses on single-token spikes (`crest = 4.0`, `2.40 dB`) and Sylvester `H_16` collapses on Walsh-16 / constant modes (`crest = 4.0`, `2.40 dB`).
   - Using the canonical `GF(2)^4` bent sign diagonal $D_{16}^{\text{bent}} = \mathrm{diag}((-1)^{(j_0 j_1) \oplus (j_2 j_3)})$, the exact `16 x 16` orthogonal operator $R_{16} = \mathrm{Had.16.3} \cdot D_{16}^{\text{bent}} \cdot H_{16}$ satisfies:
     - **Exact dyadic integer orthogonality:** $4 R_{16}$ has exact integer entries in $\{-2, -1, 0, +1, +2\}$ (zero FP rounding, bit-shift exact!) and $(4 R_{16})^T (4 R_{16}) = 16 I_{16}$.
     - **Dual anti-collapse bound:** exact `max_walsh_crest = 1.000` across ALL `16` Walsh-16 modes (preserving DC / low-frequency RoPE smoothness with zero crest penalty!) AND exact `max_spike_crest = 2.000` across ALL `16` single-token spikes `e_0..e_15` (`2x` spike-crest cut vs unrotated `4.000`).
3. **Exact `bpw` & Streaming Residual Buffer Accounting (100% Explicit, Byte-Exact Verified):**
   - **Values (`V`, per-token `Had.16.3 * D * H_16` along `head_dim=128`):** `32 B` 2-bit packed codes + `1 B` `float8_e5m2` scale = `33 B` per `128`-dim body head vector (`2.0625 bpw` body; `68,476 B/head = 2.0897 bpw` with `sink=4` at `L=2048`). Every body `V` token is packed immediately (zero residual buffer).
   - **Keys (`K`, per-channel `g_k = 128` tokens along sequence axis per channel):** Each `128`-token chunk across `128` channels packs to `128 * (32 + 1) = 4,224 B/head` (`33 B/tok/head = 2.0625 bpw`). In streaming `PackedKVCache`, incoming body `k_sig` tokens buffer in a small BF16 residual buffer `k_res`: every `128` tokens flush as a `4,224 B` block; any remaining `m16 = (rem // 16) * 16 >= 16` tokens flush as a single-scale `128 * (m16 // 4 + 1) B` per-channel block (`640 B` per `16`-tok decode flush), bounding `k_res` strictly to `< 16` tokens (`0..15` tokens MAX!).
   - **Exact Amortized `K+V` Bitwidth at `L = 2048` & `L = 2060` (Passkey +12 decode tokens):**
     - **`sink = 0` (Arms 2, 3a, 4a):**
       - `WT2 L=2048` & `Passkey L=2048` prefill (`16 * 128`, `0` residual): `K = 67,584 B` (`2.0625 bpw`), `V = 67,584 B` (`2.0625 bpw`), **Combined `KV = 135,168 / 1,048,576 -> 2.0625 bpw` (`7.7576x`)**.
       - `Passkey L=2060` live final (`12` BF16 residual tokens in `K`): `K = 70,656 B` (`2.1437 bpw`), `V = 67,980 B` (`2.0625 bpw`), **Combined `KV = 138,636 / 1,054,720 -> 2.1031 bpw` (`7.6078x`)**.
       - Worst-case streaming residual (`15` BF16 tokens at `L=2063`): **Combined `KV = 2.1132 bpw` (`7.5716x`)**.
     - **`sink = 4` (Arms 3b, 4b, R5a, R5b):**
       - `WT2 L=2048` full-seq (`4` BF16 sink + `15*128 + 112 + 12->16` packed, 100% of body quantized): `K = 68,736 B` (`2.0977 bpw`), `V = 68,476 B` (`2.0897 bpw`), **Combined `KV = 137,212 / 1,048,576 -> 2.0937 bpw` (`7.6419x`)**.
       - `Passkey L=2048` live prefill (`4` BF16 sink + `15*128 + 112` packed + `12` BF16 residual): `K = 71,168 B` (`2.1719 bpw`), `V = 68,476 B` (`2.0897 bpw`), **Combined `KV = 139,644 / 1,048,576 -> 2.1308 bpw` (`7.5089x`)**.
       - `Passkey L=2060` live final (at decode step 4, `12+4=16` flushes a `640 B` `16`-tok block, leaving `8` BF16 residual): `K = 70,784 B` (`2.1476 bpw`), `V = 68,872 B` (`2.0896 bpw`), **Combined `KV = 139,656 / 1,054,720 -> 2.1186 bpw` (`7.5522x`)**.
       - Worst-case streaming residual (`15` BF16 tokens at `L=2063`): **Combined `KV = 2.1441 bpw` (`7.4622x`)**.
   - **Zero BF16 Tail Escape Hatch on Short-Context `ARC-Challenge`:** `eval_arc_challenge_kv` groups sequences by **exact sequence length** (`0` right-padding BOS tokens!), and `roundtrip_kv_for_spec` quantizes 100.0% of body tokens (`t >= sink`) per-channel (Arm 3: exact `rem` tokens; Arm 4: `m16` full 16-tok blocks + final `rem16` zero-padded to `16` through exact `R_16` and sliced back to `rem16`).

## 2. Locked Experimental Arms (11 Total Across BF16 `Qwen2.5-1.5B` & `SiliQwen 2.0`)

**Phase 1 — `BF16 Qwen2.5-1.5B-Instruct` (`8` arms, loaded once via `SafeTensorsPreReader`, freed to `0 B` VRAM before Phase 2):**
1. `bf16_kv` *(Arm 1 — Reference)*: Uncompressed `BF16` KV cache (`16.0000 bpw`, `1.0000x`).
2. `s220_pertok_had163_kbias` *(Arm 2 — S220 Per-Token Anchor)*: Per-token `Had.16.3 * D * H_16` `K + V` + exact `0-bpw` `k_bias`-sep (`sink = 0`, `2.0625 bpw`, `7.7576x`).
3. `perch_unrot_k_had163_v_nosink` *(Arm 3a — Per-Channel Unrot `K` + `Had.16.3` `V`, No Sink)*: Per-channel unrotated `K` (`g=128` seq) + per-token `Had.16.3` `V` + `k_bias`-sep, `sink = 0` (`2.0625` prefill / `2.1031` decode `bpw`).
4. `perch_unrot_k_had163_v_sink4` *(Arm 3b — Per-Channel Unrot `K` + `Had.16.3` `V`, Sink-4)*: Per-channel unrotated `K` (`g=128` seq) + per-token `Had.16.3` `V` + `k_bias`-sep, `sink = 4` (`2.0937` WT2 / `2.1308` prefill / `2.1186` decode `bpw`).
5. `perch_had163_k_had163_v_nosink` *(Arm 4a — Per-Channel `Had.16.3`-Seq `K` + `Had.16.3` `V`, No Sink)*: Per-channel `16`-tok `R_16 = Had.16.3 * D_16^bent * H_16` `K` (`g=128` scale) + per-token `Had.16.3` `V` + `k_bias`-sep, `sink = 0` (`2.0625` prefill / `2.1031` decode `bpw`).
6. `perch_had163_k_had163_v_sink4` *(Arm 4b — Per-Channel `Had.16.3`-Seq `K` + `Had.16.3` `V`, Sink-4)*: Per-channel `16`-tok `R_16 = Had.16.3 * D_16^bent * H_16` `K` (`g=128` scale) + per-token `Had.16.3` `V` + `k_bias`-sep, `sink = 4` (`2.0937` WT2 / `2.1308` prefill / `2.1186` decode `bpw`).
7. `r5_no_kbias_perch_had163` *(Arm 6a — R5 Control A: No `k_bias`-sep)*: Arm 4b with `k_bias_sep = False` (`sink = 4`). Proves `0-bpw` `k_bias` separation remains strictly load-bearing even for per-channel `Had.16.3`-seq `K`.
8. `r5_wrong_inv_decoy` *(Arm 6b — R5 Control B: Wrong-Sign + Wrong-Inverse Decoy)*: Arm 4b with `bias_sign = -1.0` (`-RoPE_t(b_k)`) and deliberately row-permuted wrong inverse `R_16_wrong` / `R_128_wrong`. Proves exact dequantization & inverse rotation are load-bearing and rules out silent BF16 fallback.

**Locked `WT2_cal`-Only Primary Selection Rule (Zero Eval Peeking):**
- Strictly on `WT2_cal` (`8 x 1024`, `validation-00000-of-00001.parquet`), after calibrating each arm's 2-bit Lloyd-Max centroids strictly on `WT2_cal`, evaluate `WT2_cal` PPL for the 4 per-channel candidates (`3a`, `3b`, `4a`, `4b`).
- Deterministically select `cal_selected_primary = argmin WT2_cal PPL` (tie-break within `1e-9`: prefer `perch_had163` over `perch_unrot`, then `nosink` over `sink4`). All 4 BF16 candidates are still evaluated on held-out eval to report the complete honest ablation (`unrot` vs `Had.16.3`-seq and `nosink` vs `sink4`), while `cal_selected_primary` is the sole pre-selected arm tested in `KG-1..KG-3` and deployed on `SiliQwen 2.0`.

**Phase 2 — `SiliQwen 2.0` (`4.7304 bpw` Weights + `<= 2.13 bpw` KV Composition, `3` arms, loaded once after Phase 1 `0 B` teardown):**
9. `slqw_bf16_kv` *(SiliQwen 2.0 Reference)*: `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`) + uncompressed `BF16` KV cache (`16.0000 bpw`).
10. `slqw_s220_pertok_anchor` *(SiliQwen 2.0 S220 Anchor)*: `SiliQwen 2.0` + S220 per-token `Had.16.3` `K + V` + `k_bias`-sep (`sink = 0`, `2.0625 bpw`).
11. `slqw_cal_selected_primary` *(Arm 5 — SiliQwen 2.0 + `cal`-Selected Primary)*: `SiliQwen 2.0` (`4.7304 bpw` weights) + exact `cal_selected_primary` KV configuration inside `< 4.0 GiB` VRAM.

## 3. Held-Out Evaluation Suite (`HF_HUB_OFFLINE=1`)

1. **Long-Context WikiText-2 Test PPL (`L = 2048`):** `16` held-out non-overlapping `2048`-token windows (`32,768` tokens, explicit BOS `151643`) from `wikitext-2-raw-v1/test-00000-of-00001.parquet`.
2. **Needle-in-a-Haystack / Passkey Retrieval (`N = 40` held-out 6-digit passkeys):** `20` items at `L = 1024` + `20` items at `L = 2048`, stratified evenly across `5` depths (`10%, 30%, 50%, 70%, 90%`), executed via TRUE incremental prefill + live bit-packed `PackedKVCache` greedy decode (`max_new_tokens = 12`), with byte-exact live memory verification at `L = 2048` prefill AND `L = 2060` final.
3. **Held-Out ARC-Challenge (`N = 300`, exact S206/S219/S220 `eval_seed = 206004`):** `acc_norm` and `L_ans` across all `11` arms (`BF16` + `SiliQwen 2.0`), grouped by **exact sequence length** (`0` right-padding tokens).
4. **Per-Layer `L0..L27` Real K/V SQNR + Adversarial Sequence-Axis Spike/Walsh-16 Stress Probe:**
   - Exact FP64 SQNR (dB) on held-out `WT2_eval` (`4 x 2048 = 8,192` tokens) across ALL `28` layers (`L0..L27`) for `K_full`, `K_signal` (`k_sig`), and `V` (both full-sequence `t >= 0` and body `t >= 4`).
   - Adversarial **Sequence-Axis Spike + Walsh-16 Stress Probe** (`g = 128` sequence channels, `512` vectors): `seq_spike_16` (10x single-token spike per 16-tok block), `seq_walsh_16` (10x Walsh-16 mode per 16-tok block), `seq_mixed_spike_walsh` (alternating spike & Walsh-16 blocks), and `real_ksig_plus_token_spike` (live Layer-0 zero-bias `K_sig` channels + 10x single-token spike), comparing `perch_unrot`, plain Sylvester `perch_sylv_h16_ref`, and `perch_had163` (`R_16 = Had.16.3 * D_16^bent * H_16`).

## 4. Strict Kill Gates (`KG-1..KG-4`) & Decision Rule

- **`KG-1 (Cuts S220 Residual PPL Gap by >= 50% at <= 2.25 bpw):`**
  - `cal_selected_primary` exact amortized `L=2048` `bpw <= 2.25` (WT2 full-seq, Passkey `L=2048` live prefill, AND Passkey `L=2060` live final!) and live `L=2048` compression `>= 7.1x`.
  - `cal_selected_primary` BF16 achieves `WT2 L=2048 PPL <= 12.20` (cutting S220's `14.242 - 10.303 = 3.939` gap by `>= 50%`), `Passkey >= 95.0%` (`>= 38/40`), and `ARC-Challenge acc_norm >= 0.410` (`41.0%`).
  - `cal_selected_primary` strictly beats `s220_pertok_had163_kbias` on `WT2 L=2048 PPL` (paired `10,000`-perm sign-flip `p < 0.01`) AND strictly beats BOTH R5 controls (`r5_no_kbias_perch_had163` and `r5_wrong_inv_decoy`) on BOTH `WT2 L=2048 PPL` (`p < 0.01`, both R5 `PPL > 100.0`) AND `Passkey` (exact one-sided McNemar `p < 0.01`, both R5 `Passkey <= 5.0%`).
- **`KG-2 (SiliQwen 2.0 Near-Lossless >= 7.1x KV Composition in < 4.0 GiB VRAM):`**
  - `slqw_bf16_kv` reference check: `Passkey >= 90.0%`.
  - `slqw_cal_selected_primary` achieves `WT2 L=2048 PPL <= 12.80`, `Passkey >= 95.0%` (`>= 38/40`), `ARC-Challenge acc_norm >= 0.405` (`40.5%`), strictly beats `slqw_s220_pertok_anchor` on `WT2 L=2048 PPL` (paired `10,000`-perm `p < 0.01`), and Phase-2 peak VRAM `< 4.0 GiB`.
- **`KG-3 (Real K SQNR & Sequence-Axis Spike/Walsh Stress Advantage):`**
  - `cal_selected_primary` achieves mean AND pooled `K_sig` SQNR `>= 10.0 dB` (`+0.6 dB` over S220's `9.40 dB`).
  - Honestly reports `Per-Channel Had.16.3-Seq K` (Arms `4a/4b`) vs unrotated `Per-Channel K` (Arms `3a/3b`) on real `L0..L27` `K_sig` SQNR AND Adversarial Sequence-Axis Spike/Walsh-16 Stress, verifying `perch_had163` strictly beats `perch_unrot` on `seq_spike_16` (`>= +5.0 dB`), strictly beats `perch_sylv_h16_ref` on `seq_walsh_16` (`>= +10.0 dB`), and strictly beats BOTH on composite stress mean (`>= +3.0 dB`).
- **`KG-4 (VRAM / Live NVML / Clean Teardown / Hygiene):`**
  - Overall peak VRAM `< 6.5 GiB` on RTX 3080, `backprop_bytes == 0`.
  - Post-`__exit__` live NVML telemetry (`nvml_samples >= 10`, `nvml_hz >= 50.0`, `nvml_avg_power_w`, `energy_j_per_tok`, `energy_tok_per_j`, `energy_wh_run`, `UNCONTROLLED_LAPTOP_NOT_CLAIMED`, exact uncontrollable-variables disclaimer).
  - Clean VRAM teardown: `cuda_alloc_after_phase1_bytes == 0`, `cuda_alloc_after_bytes == 0`, clean AST/text hygiene (`0` duplicate defs, bare asserts, backprop calls, home leaks, CRLF, pycache, symlinks, or weight files).
- **Verdict Rule:**
  - `PROMOTE_TO_STAGE2`: `KG-1 and KG-2 and KG-3 and KG-4` (`overall_pass = true`).
  - `PARTIAL_UNLOCK`: `KG-4` and (`cal_selected_primary_wt2_ppl < s220_anchor_wt2_ppl - 1.0` and `cal_selected_primary_passkey_acc >= 0.85`) and NOT all four pass (`overall_pass = false`).
  - `FALSIFIED`: Otherwise (`overall_pass = false`).

## 5. Verification Scope (`gate_verification_scope`)

- `--check` deterministically re-derives `STAGE1_VERDICT.json` and `STAGE1_REPORT.md` from `PREREGISTRATION.md` + `paired_outcomes.json` in pure stdlib (`3x -I` bit-identical SHA-256), verifies exact pure-Q RoPE linearity, exact `4 * R_16 in {-2,-1,0,1,2}` integer orthogonality + `max_walsh_crest = 1.0` + `max_spike_crest = 2.0`, exact `128D` `Had.16.3 * D * H_16` orthogonality, exact `bpw` / byte-packing arithmetic for both `sink=0` and `sink=4`, `WT2_cal` primary selection replay, McNemar + `10,000`-perm paired statistics, `KG-1..KG-4`, and AST/text hygiene.
- Live GPU calibration, `WT2_cal` PPL selection measurements, 28-layer (`L0..L27`) real K/V SQNR, sequence-axis spike/Walsh stress SQNR, `WT2` (`L = 2048`) NLL, incremental live-cache Passkey retrieval, exact-length `ARC-Challenge` (`N = 300`), peak VRAM, `0 B` teardown, and live NVML telemetry are immutable live-GPU measurements recorded in `paired_outcomes.json`.

## 6. Machine-Readable Locked Configuration

```json
{
  "arms": {
    "all": [
      "bf16_kv",
      "s220_pertok_had163_kbias",
      "perch_unrot_k_had163_v_nosink",
      "perch_unrot_k_had163_v_sink4",
      "perch_had163_k_had163_v_nosink",
      "perch_had163_k_had163_v_sink4",
      "r5_no_kbias_perch_had163",
      "r5_wrong_inv_decoy",
      "slqw_bf16_kv",
      "slqw_s220_pertok_anchor",
      "slqw_cal_selected_primary"
    ],
    "bf16_phase": [
      "bf16_kv",
      "s220_pertok_had163_kbias",
      "perch_unrot_k_had163_v_nosink",
      "perch_unrot_k_had163_v_sink4",
      "perch_had163_k_had163_v_nosink",
      "perch_had163_k_had163_v_sink4",
      "r5_no_kbias_perch_had163",
      "r5_wrong_inv_decoy"
    ],
    "cal_candidates": [
      "perch_unrot_k_had163_v_nosink",
      "perch_unrot_k_had163_v_sink4",
      "perch_had163_k_had163_v_nosink",
      "perch_had163_k_had163_v_sink4"
    ],
    "slqw_phase": [
      "slqw_bf16_kv",
      "slqw_s220_pertok_anchor",
      "slqw_cal_selected_primary"
    ]
  },
  "benchmarks": {
    "arc_challenge": {
      "dataset": "allenai/ai2_arc",
      "dataset_revision": "210d026faf9955653af8916fad021475a3f00453",
      "eval_items": 300,
      "eval_seed": 206004,
      "exact_length_batching": true,
      "test_parquet_bytes": 203808,
      "test_parquet_sha256": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
    },
    "passkey_niah": {
      "context_lengths": [
        1024,
        2048
      ],
      "depths_pct": [
        10,
        30,
        50,
        70,
        90
      ],
      "items_per_depth_per_len": 4,
      "max_new_tokens": 12,
      "passkey_digits": 6,
      "seed": 219501,
      "total_items": 40
    },
    "wikitext2": {
      "cal_seed": 219101,
      "cal_seq_len": 1024,
      "cal_seqs": 8,
      "dataset": "Salesforce/wikitext",
      "dataset_revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
      "eval_seed": 219201,
      "eval_seq_len": 2048,
      "eval_seqs": 16,
      "sqnr_eval_seqs": 4,
      "test_parquet_bytes": 732610,
      "test_parquet_sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
      "val_parquet_bytes": 657209,
      "val_parquet_sha256": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
    }
  },
  "experiment": "EXP-Q105d",
  "immutable_anchors": {
    "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
    "explicit_bos_token_id": 151643,
    "nvml_min_hz": 50.0,
    "nvml_min_samples": 10,
    "require_slqw_exact_dequant": true,
    "require_true_2bit_packing": true,
    "require_zero_backprop": true,
    "s220_bf16_ref_wt2_ppl": 10.303,
    "s220_had163_sink4_wt2_ppl": 14.242,
    "slqw_base_bpw": 4.7304,
    "slqw_rot_mode": 1
  },
  "kill_gates": {
    "KG-1": {
      "max_bpw_l2048": 2.25,
      "max_primary_wt2_ppl": 12.2,
      "max_r5_passkey_acc": 0.05,
      "min_compression_l2048": 7.1,
      "min_gap_cut_vs_s220_frac": 0.5,
      "min_primary_arc_acc_norm": 0.41,
      "min_primary_passkey_acc": 0.95,
      "min_r5_wt2_ppl": 100.0,
      "n_perm": 10000,
      "p_threshold": 0.01,
      "perm_seed_base": 221900
    },
    "KG-2": {
      "max_slqw_vram_gib": 4.0,
      "max_slqw_wt2_ppl": 12.8,
      "min_slqw_arc_acc_norm": 0.405,
      "min_slqw_bf16_passkey_anchor": 0.9,
      "min_slqw_passkey_acc": 0.95,
      "p_threshold": 0.01
    },
    "KG-3": {
      "min_composite_stress_gain_db": 3.0,
      "min_primary_ksig_sqnr_db": 10.0,
      "min_spike_gain_vs_unrot_db": 5.0,
      "min_walsh_gain_vs_sylv_h16_db": 10.0
    },
    "KG-4": {
      "max_vram_gib": 6.5,
      "require_nvml_telemetry": true,
      "require_zero_post_teardown_alloc": true
    }
  },
  "kv_quant_config": {
    "bf16_bytes_per_head_vec": 256,
    "bits_per_elem": 2,
    "d_seed_base": 219100,
    "exact_body_bpw": 2.0625,
    "exact_body_bytes_per_head_vec": 33,
    "k_bias_extra_bpw": 0.0,
    "k_group_size": 128,
    "k_seq_block_size": 16,
    "lloyd_max_init": [
      -1.5104176,
      -0.45278,
      0.45278,
      1.5104176
    ],
    "lloyd_max_iters": 16,
    "opt_scale_iters": 2,
    "r5_seed": 221777,
    "ref_context_len": 2048,
    "ref_decode_len": 2060,
    "scale_bits": 8,
    "scale_format": "float8_e5m2",
    "sink_tokens_sink4": 4,
    "stress_n": 512,
    "stress_real_spike_alpha": 10.0,
    "stress_seed": 221601,
    "v_group_size": 128
  },
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "model_snapshot": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
  "safetensors_bytes": 3087467144,
  "safetensors_header_sha256": "eac4d0168b061b8290204e7b5fffebb8a9fc122137656d41bb60d24b95706948",
  "schema": "aletheia.prereg.w26.s221_kv2bit_perch_had16.v1",
  "siliqwen2_slqw_bytes": 912714688,
  "siliqwen2_slqw_filename": "siliqwen_2.0_u1_mxfp8.slqw",
  "siliqwen2_slqw_sha256": "b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564",
  "title": "Track S221 (EXP-Q105d / S220 SOP-22 Forward-Unlock): 0-bpw Linear-RoPE k_bias Separation + Per-Channel / Had.16.3-Seq 2-bit K + Sloane Had.16.3 * D * H_16 2-bit V (<= 2.25 bpw) on Qwen2.5-1.5B & SiliQwen 2.0",
  "track": "S221"
}
```
