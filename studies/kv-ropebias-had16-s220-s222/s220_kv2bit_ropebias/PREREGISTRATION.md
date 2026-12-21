# Track S220 Preregistration (`S219` `SOP-22` Instant Forward-Unlock): Exact `0-bpw` Linear-RoPE `k_bias` Separation + 4-Token Sink + `Sloane Had.16.3 * D * H_16` `2.090 bpw` KV-Cache on `Qwen2.5-1.5B` & `SiliQwen 2.0`

- **Track:** `S220`
- **Experiment ID:** `EXP-Q105c` (`S219` `SOP-22` Forward-Unlock + `S216` `U-1` Anti-Collapse RHT)
- **Status:** `LOCKED_BEFORE_LIVE_GPU`
- **Workspace:** `$HOME/Projects/expedition/track-s220-kv2bit-ropebias-had16/`
- **Methodology Laws:** Laws 1-5, `K-06` Single-Loader Guard (`host_resource_guard.py`), 1-Pass GPU, Strict `cal/eval` Separation (zero peeking at `WT2` test, eval passkeys, or eval ARC), True Bit-Packed KV Verification (`33 B` per `128`-dim body KV head + `4` BF16 sink tokens = `17119/8192 = 2.0897 bpw`, `7.6565x` vs BF16 at `L=2048`), Exact `0-bpw` Linear-RoPE `k_bias` Separation, R5 Wrong-Sign (`-RoPE(b_k)`) + Wrong-Inverse Decoy, Live NVML Telemetry (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`), and Clean VRAM Teardown (`0 B`).

## 1. Scientific Motivation & Exact `0-bpw` Algebraic Cure

1. **Track S219 Diagnosis (`$HOME/Projects/expedition/track-s219-kv2bit-had16-rht/`):**
   - Proved on live RTX 3080 (`3.579 GiB` VRAM) that **`Sloane Had.16.3 * D * H_16`** beat BOTH Sylvester `H_128` (`+13.60 dB` Walsh stress, `-83.8%` WT2 blowup vs unrotated) AND randomized Sylvester RHT `H_128 * D` (`+5.37 dB` Walsh stress).
   - Pinpointed the exact root cause why ALL 2-bit KV arms collapsed (`WT2 PPL >= 23,352`, `Passkey = 0%`): `Qwen2.5-1.5B` has a massive static constant `k_bias` (`L0 ||b_k||_2 = 1,102.73`, `max = 316.0`; `L1 = 155.21`, `max = 101.5`; `L15 = 92.28`, `max = 51.25`; `L7 = 49.05`, `max = 34.0`) PLUS an unshielded BOS/early-token attention sink! Quantizing `RoPE_t(W_k h_t + b_k)` forces the 2-bit dynamic range onto the giant static constant `b_k`, injecting `~375` RMS quantization noise that swamps the token-varying key `W_k h_t` by `> 50x`.
2. **Exact `0-bpw` Linear-RoPE `k_bias` Separation Identity:**
   - Rotary position embedding `RoPE_t` is **strictly linear** in its vector argument. For every layer `l in {0..27}` and every token position `t >= 0`:
     $$\mathrm{RoPE}_t(W_k h_t + b_k) = \mathrm{RoPE}_t(W_k h_t) + \mathrm{RoPE}_t(b_k)$$
   - `b_k` is already stored once in the model weights (`model.layers.{l}.self_attn.k_proj.bias` in BF16 and inside `nb_f32` in `siliqwen_2.0_u1_mxfp8.slqw`) -> **`0.0000 bpw` extra KV-cache storage!**
   - We therefore separate exact `RoPE_t(b_k)` before rotating (`Had.16.3 * D * H_16`) and 2-bit quantizing ONLY the zero-bias token key signal `k_sig = RoPE_t(W_k h_t)`, storing only the packed 2-bit zero-bias codes + FP8 scale in the KV cache, and restoring exact `+RoPE_t(b_k)` on dequantization in FP32 before attention!
3. **4-Token Attention-Sink Shielding & Exact Bitwidth Accounting (`2.0897 bpw`, `7.6565x` at `L=2048`):**
   - Body tokens (`t >= 4`): `g = 128`, `128` 2-bit Lloyd-Max codes packed `4` per `uint8` byte (`32 B`) + `1` `float8_e5m2` scale (`1 B`, with codes finalized against the exact quantized `float8_e5m2` scale) = **`33 B`** per `128`-dim KV head vector -> exact **`33/16 = 2.0625 bpw`**.
   - Attention-sink tokens (`t < 4`, positions `0, 1, 2, 3`): kept in exact BF16 (`256 B` per `128`-dim KV head vector = `16.0 bpw`).
   - Amortized exact bitwidth at `L = 2048` (`4` sink + `2044` body tokens):
     $$\mathrm{bpw}(L=2048) = \frac{4 \times 16 + 2044 \times \frac{33}{16}}{2048} = \frac{17119}{8192} = 2.0897216796875\text{ bpw} \approx 2.090\text{ bpw}$$
     Exact byte storage per `(layer, K/V, head)` at `L = 2048`: `4 * 256 + 2044 * 33 = 68,476 B` vs `2048 * 256 = 524,288 B` BF16 -> exact **`524288/68476 = 7.656522x`** (`~7.66x`) live bit-packed KV compression!
   - All `28/28` layers have `K` and `V` quantized identically. Symmetric 4-level Lloyd-Max centroids are calibrated strictly on `WT2_cal` (`validation-00000-of-00001.parquet`) independently per arm on each arm's exact target distribution (`k_sig` vs `k_full`, `t >= 4` vs `t >= 0`), with zero peeking at `WT2` test, eval passkeys, or eval ARC.

## 2. Locked Experimental Arms (11 Total Across BF16 `Qwen2.5-1.5B` & `SiliQwen 2.0`)

**Phase 1 — `BF16 Qwen2.5-1.5B-Instruct` (`8` arms, loaded once via `SafeTensorsPreReader`, freed to `0 B` VRAM before Phase 2):**
1. `bf16_kv` *(Arm 1 — Reference)*: Uncompressed `BF16` KV cache (`16.0000 bpw`, `1.0000x`).
2. `s219_had163_raw` *(Arm 2 — S219 Baseline)*: `Had.16.3 * D * H_16` 2-bit, NO `k_bias`-sep, NO sink (`2.0625 bpw`, `7.7576x`). Reproduces S219 collapse (`WT2 ~ 23,352`, `Passkey = 0%`).
3. `ablation_a_had163_kbias_only` *(Arm 3 — Ablation A)*: `Had.16.3 * D * H_16` 2-bit + exact `0-bpw` `k_bias`-sep ONLY (`sink = 0`; `2.0625 bpw`, `7.7576x`). Isolates exact `RoPE_t(b_k)` separation contribution.
4. `ablation_b_had163_sink4_only` *(Arm 4 — Ablation B)*: `Had.16.3 * D * H_16` 2-bit + `4`-token BF16 sink ONLY (NO `k_bias`-sep; `2.0897 bpw`, `7.6565x`). Isolates exact sink shielding contribution.
5. `unrot_kbias_sink4` *(Arm 5 — Unrotated + Fix Control)*: Unrotated `2-bit` (`R = I_128`) + `k_bias`-sep + `4`-tok sink (`2.0897 bpw`, `7.6565x`). Proves orthogonal rotation remains load-bearing after `k_bias` & sink are fixed.
6. `sylvester_rht_kbias_sink4` *(Arm 6 — Sylvester RHT Steelman Baseline)*: Randomized Sylvester RHT (`H_128 * D`) `2-bit` + `k_bias`-sep + `4`-tok sink (`2.0897 bpw`, `7.6565x`). Gold-standard `inkling-1m-mlx` / `QuaRot` baseline WITH our exact `0-bpw` `k_bias` fix + 4-tok sink.
7. `had163_kbias_sink4` *(Arm 7 — PRIMARY)*: `Sloane Had.16.3 * D * H_16` `2-bit` + exact `0-bpw` `k_bias`-sep + `4`-tok sink (`2.0897 bpw`, `7.6565x`).
8. `r5_decoy_kbias_sink4` *(Arm 8 — R5 Adversarial Decoy)*: Wrong-sign `-RoPE_t(b_k)` restoration (`bias_restore_sign = -1.0`) + broken non-orthogonal forward & wrong row-permuted inverse rotation + `4`-tok BF16 sink (`2.0897 bpw`, `7.6565x`). Proves BOTH exact `+RoPE_t(b_k)` restoration AND exact inverse rotation are load-bearing and rules out any silent BF16 fallback.

**Phase 2 — `SiliQwen 2.0` (`4.7304 bpw` Weights + `2.0897 bpw` KV-Cache Composition, `3` arms, loaded once after Phase 1 `0 B` teardown):**
9. `slqw_bf16_kv` *(SiliQwen 2.0 Reference)*: `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`) + uncompressed `BF16` KV cache (`16.0000 bpw`).
10. `slqw_unrot_kbias_sink4` *(SiliQwen 2.0 Unrotated Control)*: `SiliQwen 2.0` + Unrotated `2-bit` + `k_bias`-sep + `4`-tok sink (`2.0897 bpw`, `7.6565x`).
11. `slqw_had163_kbias_sink4` *(SiliQwen 2.0 PRIMARY Composition)*: `SiliQwen 2.0` (`4.7304 bpw` weights) + `Sloane Had.16.3 * D * H_16` `2-bit` + `k_bias`-sep + `4`-tok sink (`2.0897 bpw` KV) inside `< 4.5 GiB` VRAM.

## 3. Held-Out Evaluation Suite & Locked `WT2_cal` Diagnostic (`HF_HUB_OFFLINE=1`)

1. **Long-Context WikiText-2 Test PPL (`L = 2048`):** `16` held-out non-overlapping `2048`-token windows (`32,768` tokens, explicit BOS `151643`) from `wikitext-2-raw-v1/test-00000-of-00001.parquet`.
2. **Needle-in-a-Haystack / Passkey Retrieval (`N = 40` held-out 6-digit passkeys):** `20` items at `L = 1024` + `20` items at `L = 2048`, stratified evenly across `5` depths (`10%, 30%, 50%, 70%, 90%`, `4` items per depth per length), executed via TRUE incremental prefill + live bit-packed `PackedKVCache` greedy decode (`max_new_tokens = 12`, strict 6-digit exact match), with live byte verification at `L = 2048` prefill.
3. **Held-Out ARC-Challenge (`N = 300`, exact S206/S219 `eval_seed = 206004`):** `acc_norm` and `L_ans` across all `11` arms (`BF16` + `SiliQwen 2.0`).
4. **Per-Layer `L0..L27` Real K/V SQNR + Adversarial Walsh-Coherent KV Stress Probe:**
   - Exact FP64 SQNR (dB) on held-out `WT2_eval` (`4 x 2048 = 8,192` tokens) across ALL `28` layers (`L0..L27`) for:
     - Full reconstructed `K` (`||k_true||^2 / ||k_true - k_hat||^2`),
     - Zero-bias token-signal `K` (`||k_sig||^2 / ||k_true - k_hat||^2`, exposing the exact Layer-0 `+29 dB` rescue!),
     - Reconstructed `V` (`||v_true||^2 / ||v_true - v_hat||^2`),
     - Both full-sequence (`t >= 0`, reflecting 4-token sink) and body-only (`t >= 4`).
   - Adversarial Walsh-Coherent KV Stress Probe (`global_walsh_128`, `block_walsh_16`, `real_kv_plus_walsh_outlier` built on zero-bias Layer-0 `k_sig`) comparing `unrot_kbias_sink4`, plain `sylvester_h128_ref`, `sylvester_rht_kbias_sink4`, and `had163_kbias_sink4`.
5. **Locked `WT2_cal` Bonus Diagnostic (`per-channel K` vs `per-token K` on `RoPE_t(W_k h_t)`):**
   - Strictly on `WT2_cal` (`8 x 1024`, `t >= 4`, zero eval peeking), logs `L0..L27` & pooled 2-bit SQNR comparing `per_token_unrot`, `per_channel_unrot` (KIVI-style `g=128` across tokens), `per_token_sylvester_rht`, and `per_token_had163`.

## 4. Strict Kill Gates (`KG-1..KG-4`) & Decision Rule

- **`KG-1 (Rescue From S219 Collapse at ~2.09 bpw / 7.66x):`**
  - Exact amortized `L=2048` `bpw <= 2.15` (`17119/8192 = 2.0897 bpw`) and verified live bit-packed `L=2048` compression `>= 7.5x` (`7.6565x`).
  - Primary Arm 7 (`had163_kbias_sink4`) achieves `WT2 L=2048 PPL <= 16.0` AND eliminates `>= 99.9%` of S219 collapse relative to `s219_had163_raw`.
  - Primary Arm 7 achieves Passkey Retrieval `>= 75.0%` (`>= 30/40`) and beats `s219_had163_raw` with exact one-sided McNemar `p < 1e-6`.
  - Primary Arm 7 beats BOTH `unrot_kbias_sink4` (Arm 5) AND `r5_decoy_kbias_sink4` (Arm 8) on BOTH `WT2 L=2048 PPL` (paired `10,000`-perm sign-flip `p < 0.01`, `r5_decoy PPL > 100.0`) AND Passkey Retrieval (exact one-sided McNemar `p < 0.01`, `r5_decoy Passkey <= 5.0%`).
- **`KG-2 (Ablation Separation & Had.16.3 vs Sylvester Parity + Walsh Stress):`**
  - `had163_kbias_sink4` strictly beats `ablation_a_had163_kbias_only` (`WT2 PPL` strictly lower AND `Passkey >=`) AND strictly beats `ablation_b_had163_sink4_only` (`WT2 PPL` strictly lower AND `Passkey` strictly higher with McNemar `p < 0.01`).
  - `had163_kbias_sink4` achieves parity or beats `sylvester_rht_kbias_sink4` on real `Qwen2.5-1.5B` (`WT2 PPL <= sylvester_rht_ppl + 0.20` AND `Passkey >= sylvester_rht_passkey - 0.025`).
  - On Adversarial Walsh-Coherent KV Stress composite mean SQNR, `had163_kbias_sink4` strictly beats `sylvester_rht_kbias_sink4` by `>= +5.0 dB` (and plain `sylvester_h128_ref` by `>= +10.0 dB`).
- **`KG-3 (SiliQwen 2.0 Full Weight + 2.09-bpw KV Composition):`**
  - `slqw_bf16_kv` reference check `Passkey >= 90.0%`.
  - `slqw_had163_kbias_sink4` achieves Passkey Retrieval `>= 70.0%` (`>= 28/40`) AND `WT2 L=2048 PPL <= 18.0`.
  - Phase-2 `SiliQwen 2.0` peak VRAM `< 4.5 GiB`.
- **`KG-4 (VRAM / Live NVML / Clean Teardown / Hygiene):`**
  - Overall peak VRAM `< 6.5 GiB` on RTX 3080, `backprop_bytes == 0`.
  - Post-`__exit__` live NVML telemetry (`nvml_samples >= 10`, `nvml_hz >= 50.0`, `nvml_avg_power_w`, `energy_j_per_tok`, `energy_tok_per_j`, `energy_wh_run`, `UNCONTROLLED_LAPTOP_NOT_CLAIMED`, exact uncontrollable-variables disclaimer).
  - Clean VRAM teardown: `cuda_alloc_after_phase1_bytes == 0`, `cuda_alloc_after_bytes == 0`, clean AST/text hygiene (`0` duplicate defs, bare asserts, backprop calls, home leaks, CRLF, pycache, symlinks, or weight files).
- **Verdict Rule:**
  - `PROMOTE_TO_STAGE2`: `KG-1 and KG-2 and KG-3 and KG-4` (`overall_pass = true`).
  - `PARTIAL_UNLOCK`: `KG-4` and (`KG-1` or (`had163_wt2_ppl <= 25.0` and `had163_passkey_acc >= 0.50`)) and NOT all four pass (`overall_pass = false`).
  - `FALSIFIED`: Otherwise (`overall_pass = false`).

## 5. Verification Scope (`gate_verification_scope`)

- `--check` deterministically re-derives `STAGE1_VERDICT.json` and `STAGE1_REPORT.md` from `PREREGISTRATION.md` + `paired_outcomes.json` in pure stdlib (`3x -I` bit-identical SHA-256), verifies exact RoPE linearity algebra, exact `Had.16.3` integer orthogonality, exact `17119/8192 = 2.0897 bpw` bit-packing arithmetic, McNemar + `10,000`-perm paired statistics, `KG-1..KG-4`, and AST/text hygiene.
- Live GPU KV calibration, `WT2_cal` per-channel vs per-token diagnostic, 28-layer (`L0..L27`) real K/V SQNR, Walsh stress SQNR, `WT2` (`L = 2048`) NLL, incremental Passkey retrieval, `ARC-Challenge` (`N = 300`), peak VRAM, `0 B` teardown, and live NVML telemetry are immutable live-GPU measurements recorded in `paired_outcomes.json`.

## 6. Machine-Readable Locked Configuration

```json
{
  "arms": {
    "all": [
      "bf16_kv",
      "s219_had163_raw",
      "ablation_a_had163_kbias_only",
      "ablation_b_had163_sink4_only",
      "unrot_kbias_sink4",
      "sylvester_rht_kbias_sink4",
      "had163_kbias_sink4",
      "r5_decoy_kbias_sink4",
      "slqw_bf16_kv",
      "slqw_unrot_kbias_sink4",
      "slqw_had163_kbias_sink4"
    ],
    "bf16_phase": [
      "bf16_kv",
      "s219_had163_raw",
      "ablation_a_had163_kbias_only",
      "ablation_b_had163_sink4_only",
      "unrot_kbias_sink4",
      "sylvester_rht_kbias_sink4",
      "had163_kbias_sink4",
      "r5_decoy_kbias_sink4"
    ],
    "slqw_phase": [
      "slqw_bf16_kv",
      "slqw_unrot_kbias_sink4",
      "slqw_had163_kbias_sink4"
    ]
  },
  "benchmarks": {
    "arc_challenge": {
      "dataset": "allenai/ai2_arc",
      "dataset_revision": "210d026faf9955653af8916fad021475a3f00453",
      "eval_items": 300,
      "eval_seed": 206004,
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
  "experiment": "EXP-Q105c",
  "immutable_anchors": {
    "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
    "explicit_bos_token_id": 151643,
    "nvml_min_hz": 50.0,
    "nvml_min_samples": 10,
    "require_slqw_exact_dequant": true,
    "require_true_2bit_packing": true,
    "require_zero_backprop": true,
    "slqw_base_bpw": 4.7304,
    "slqw_rot_mode": 1
  },
  "kill_gates": {
    "KG-1": {
      "max_bpw_l2048": 2.15,
      "max_primary_wt2_ppl": 16.0,
      "max_r5_passkey_acc": 0.05,
      "min_collapse_elim_frac": 0.999,
      "min_compression_l2048": 7.5,
      "min_primary_passkey_acc": 0.75,
      "min_r5_wt2_ppl": 100.0,
      "n_perm": 10000,
      "p_collapse_threshold": 1e-06,
      "p_threshold": 0.01,
      "perm_seed_base": 220900
    },
    "KG-2": {
      "max_ppl_above_sylvester_rht": 0.2,
      "min_passkey_delta_vs_sylvester_rht": -0.025,
      "min_walsh_stress_gain_vs_h128_db": 10.0,
      "min_walsh_stress_gain_vs_rht_db": 5.0,
      "p_ablation_b_threshold": 0.01
    },
    "KG-3": {
      "max_slqw_vram_gib": 4.5,
      "max_slqw_wt2_ppl": 18.0,
      "min_slqw_bf16_passkey_anchor": 0.9,
      "min_slqw_passkey_acc": 0.7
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
    "exact_sink4_l2048_bpw": 2.0897216796875,
    "exact_sink4_l2048_bytes_per_head": 68476,
    "exact_sink4_l2048_compression": 7.656521993107074,
    "group_size": 128,
    "k_bias_extra_bpw": 0.0,
    "lloyd_max_init": [
      -1.5104176,
      -0.45278,
      0.45278,
      1.5104176
    ],
    "lloyd_max_iters": 16,
    "opt_scale_iters": 2,
    "r5_seed": 220777,
    "ref_context_len": 2048,
    "scale_bits": 8,
    "scale_format": "float8_e5m2",
    "sink_tokens": 4,
    "walsh_stress_n": 512,
    "walsh_stress_real_alpha": 2.0,
    "walsh_stress_seed": 219601
  },
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "model_snapshot": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
  "safetensors_bytes": 3087467144,
  "safetensors_header_sha256": "eac4d0168b061b8290204e7b5fffebb8a9fc122137656d41bb60d24b95706948",
  "schema": "aletheia.prereg.w26.s220_kv2bit_ropebias_had16.v1",
  "siliqwen2_slqw_bytes": 912714688,
  "siliqwen2_slqw_filename": "siliqwen_2.0_u1_mxfp8.slqw",
  "siliqwen2_slqw_sha256": "b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564",
  "title": "Track S220 (EXP-Q105c / S219 SOP-22 Forward-Unlock): Exact 0-bpw Linear-RoPE k_bias Separation + 4-Token Sink + Sloane Had.16.3 * D * H_16 2.090 bpw KV-Cache on Qwen2.5-1.5B & SiliQwen 2.0",
  "track": "S220"
}
```
