# Track S222 Preregistration (`S220`/`S221` `SOP-22` Near-Lossless KV Frontier): `0-bpw` Linear-RoPE `k_bias`-Sep + Mean-Centered Asymmetric Per-Channel `2b K` vs Streaming `3b K / 2b V` `Sloane Had.16.3 * D * H_16` (`2.5625 bpw`, `6.24x`) on `Qwen2.5-1.5B` & `SiliQwen 2.0`

- **Track:** `S222`
- **Experiment ID:** `EXP-Q105e` (`S220`/`S221` `SOP-22` Near-Lossless Frontier + `S216` `U-1` Anti-Collapse RHT)
- **Status:** `LOCKED_BEFORE_LIVE_GPU`
- **Workspace:** `$HOME/Projects/expedition/track-s222-kv-asym-k3v2-had16/`
- **Methodology Laws:** Laws 1-5, `K-06` Single-Loader Guard (`host_resource_guard.py`), 1-Pass GPU, Strict `WT2_cal`-Only Centroid Calibration (zero peeking at `WT2_test`, Passkey, or ARC), True Live Bit-Packed `3-bit` & `2-bit` KV Verification (exact `2.5625 bpw` / `6.2439x` streaming with ZERO sink and ZERO residual buffer for Primary Cure B; exact live amortized bytes logged for Cure A), Exact `0-bpw` Linear-RoPE `k_bias` Separation, Exact-Length Zero-Pad ARC Batching, Triple R5 Adversarial Controls (`No k_bias-sep` + `Unrotated 3b/2b` + `Wrong-Sign/Wrong-Inverse Decoy`), Hardened `AUDIT-S220-R1` Verifier Gates from Day 1, Live NVML Telemetry (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`), and Clean VRAM Teardown (`0 B`).

## 1. Scientific Motivation & Exact Formulation (Closing the `S220`/`S221` Frontier)

1. **Prior Empirical Findings (`S220` & `S221`):**
   - **Track S220 (`$HOME/Projects/expedition/track-s220-kv2bit-ropebias-had16/`):** Proved exact `0-bpw` Linear-RoPE `k_bias` separation ($\mathrm{RoPE}_t(W_k h_t + b_k) = \mathrm{RoPE}_t(W_k h_t) + \mathrm{RoPE}_t(b_k)$) + `Sloane Had.16.3 * D * H_16` (`2.0625..2.0897 bpw`, `7.66x..7.76x`) lifts Layer-0 `K_sig` SQNR by `+35.8 dB` (`-27.0 -> +8.73 dB`), rescues `WT2 L=2048` from `21,926 -> 14.24` (`15.13` at `sink=0`), and reaches `92.5%-95%` Passkey on BF16 and `100%` on `SiliQwen 2.0` (`3.56 GiB` VRAM). However, per-token `2-bit` `K` hits the Gaussian 2-bit rate-distortion ceiling (`~9.40 dB`), leaving a `+3.94..+4.83` PPL residual gap vs BF16 (`10.303`).
   - **Track S221 (`$HOME/Projects/expedition/track-s221-kv2bit-perch-had16/`):** Proved symmetric (`zp=0`) per-channel `2-bit` `K` wastes 2 of 4 quantization levels on non-zero-mean low-frequency RoPE channels (`45.0%` Passkey unrotated), whereas dyadic `R_16 = Had.16.3 * D_16^bent * H_16` lifted Passkey `+27.5 pp` (`72.5%`) and pinpointed TWO exact cures:
2. **Two Exact Cures Evaluated Head-to-Head (`ALL 28/28 Layers`, Identical `K` & `V` Quantization):**
   - **Cure A — Mean-Centered Asymmetric Per-Channel `2b K` (`+ R_16`) + `2b Had.16.3 V` + `0-bpw k_bias` (`~2.15 bpw`, `~7.4x`):**
     - For each channel window ($g = 128$ tokens along the sequence axis; variable-length chunks on short contexts), compute channel mean $\mu$, store $\hat{\mu} = \mathrm{FP8\_E4M3FN}(\mathrm{clamp}(\mu, -448, +448))$ (`1 B/ch`), center $x_c = x - \hat{\mu}$, rotate each `16`-token sub-block by exact dyadic $R_{16} = \mathrm{Had.16.3} \cdot D_{16}^{\text{bent}} \cdot H_{16}$ ($4 R_{16} \in \{-2,-1,0,1,2\}$), and pack `2-bit` Lloyd-Max codes (`32 B/ch`) + `1 B` `FP8_E5M2` scale (`34 B/ch` per 128 tokens = `4,352 B/head` = `2.1250 bpw` body `K`). Centering BEFORE $R_{16}$ frees all 4 symmetric Lloyd-Max levels for zero-mean variance AND eliminates DC step-edges on short-context zero-padding. Paired with `sink = 4` (directly comparable to S221's `45%` / `72.5%` `sink=4` arms) and per-token `2b Had.16.3` `V` (`33 B/tok`).
   - **PRIMARY — Cure B — Streaming Asymmetric Bit-Allocation `3b K / 2b V` Per-Token `Sloane Had.16.3 * D * H_16` + `0-bpw k_bias` (`2.5625 bpw`, `6.2439x`, ZERO Sink, ZERO Residual Buffer!):**
     - Keys feed the exponential attention kernel $\mathrm{softmax}(Q K^T / \sqrt{d})$, amplifying `2-bit` Key error (`~9.4 dB`) nonlinearly, whereas Values aggregate linearly ($\sum_j \alpha_{ij} V_j$) and tolerate `2-bit` quantization cleanly.
     - Allocating **`3-bit` Lloyd-Max (`8` symmetric levels) to `K_sig`** (`128 * 3 / 8 = 48 B` packed codes + `1 B` `FP8_E4M3FN` scale = **`49 B/tok/head` = `3.0625 bpw`**) lifts `K_sig` SQNR by `> +5.2 dB` (`~9.4 -> ~14.7 dB`, `~3.4x` lower Key MSE!) while keeping **`2-bit` `Had.16.3` on `V`** (`32 B` packed + `1 B` `FP8_E5M2` scale = **`33 B/tok/head` = `2.0625 bpw`**).
     - Because `3b K / 2b V` is **100% per-token streaming with `sink = 0`**, every single token packs immediately to exact `49 + 33 = 82 B/head` (ZERO sink tokens, ZERO BF16 residual buffer, ZERO sequence-length overhead!).
3. **Exact `bpw` & Live Byte-Packing Accounting (`--cpu-selftest` Pure-Q Verified):**
   - **Streaming `3b K / 2b V` (`sink = 0`, Arms 4, 5, 6, 7a, 7b, 7c):**
     - Per-token per-head: `K = 48 + 1 = 49 B` (`49/16 = 3.0625 bpw`), `V = 32 + 1 = 33 B` (`33/16 = 2.0625 bpw`), **Combined `KV = 82 B` vs `512 B` BF16 = exact `41/16 = 2.5625 bpw` (`256/41 = 6.243902x`)**.
     - `L = 2048` prefill/WT2: `K = 100,352 B`, `V = 67,584 B`, `KV = 167,936 B / 1,048,576 B = 2.5625 bpw` (`6.2439x`).
     - `L = 2059` (`+11` live Passkey decode cache appends for `max_new_tokens = 12`): `K = 100,891 B`, `V = 67,947 B`, `KV = 168,838 B / 1,054,208 B = 2.5625 bpw` (`6.2439x`).
   - **S220 Anchor `2b K / 2b V` (`sink = 0`, Arms 2, 10):**
     - Per-token per-head: `K = 33 B`, `V = 33 B`, `KV = 66 B / 512 B` = exact `33/16 = 2.0625 bpw` (`256/33 = 7.757576x`) at all lengths.
   - **Cure A Mean-Centered Asymmetric Per-Channel `2b K` (`+ R_16`) + `2b Had.16.3 V`:**
     - Pure body (`sink = 0`, `g = 128`): `K = 34/16 = 2.1250 bpw`, `V = 33/16 = 2.0625 bpw` -> **Combined `67/32 = 2.09375 bpw` (`7.641791x`)**.
     - Live `sink = 4` (`WT2 L=2048` full-seq packed tail): `K = 70,912 B`, `V = 68,476 B`, `KV = 139,388 B / 1,048,576 B` = **`2.126892 bpw` (`7.522714x`)**.
     - Live `sink = 4` (`Passkey L=2048` prefill, `12` BF16 residual tokens): `K = 73,216 B`, `V = 68,476 B`, `KV = 141,692 B / 1,048,576 B` = **`2.162048 bpw` (`7.400390x`)**.
     - Live `sink = 4` (`Passkey L=2059` final after `11` decode appends, step-4 16-tok flush leaving `7` BF16 residual): `K = 72,704 B`, `V = 68,839 B`, `KV = 141,543 B / 1,054,208 B` = **`2.148236 bpw` (`7.447969x`)**.

## 2. Locked Experimental Arms (11 Total Across BF16 `Qwen2.5-1.5B` & `SiliQwen 2.0`)

**Phase 1 — `BF16 Qwen2.5-1.5B-Instruct` (`8` arms, loaded once via `SafeTensorsPreReader`, freed to `0 B` VRAM before Phase 2):**
1. `bf16_kv` *(Arm 1 — Reference)*: Uncompressed `BF16` KV cache (`16.0000 bpw`, `1.0000x`).
2. `s220_anchor_k2v2_had163` *(Arm 2 — S220 2b/2b Anchor)*: Streaming `2b K / 2b V` per-token `Had.16.3 * D * H_16` + `0-bpw k_bias`-sep, `sink = 0` (`2.0625 bpw`, `7.7576x`).
3. `cure_a_asym_perch_k2r16_v2` *(Arm 3 — Cure A Diagnosis)*: Mean-centered asymmetric per-channel `2b K` (`g=128` seq, `FP8_E4M3FN` mean + `FP8_E5M2` scale, `R_16 = Had.16.3 * D_16^bent * H_16`, `sink = 4`) + per-token `2b Had.16.3 V` + `0-bpw k_bias`-sep (`2.09375 bpw` body / `2.1269` WT2 / `2.1620` prefill / `2.1482` final `bpw`, `~7.44x`).
4. `primary_k3v2_had163_kbias` *(Arm 4 — PRIMARY Cure B)*: Streaming `3b K / 2b V` per-token `Sloane Had.16.3 * D * H_16` + `0-bpw k_bias`-sep, `sink = 0` (`2.5625 bpw`, `6.2439x`, ZERO sink, ZERO residual!).
5. `sylv_rht_k3v2_kbias` *(Arm 5 — Matched Sylvester 3b/2b Baseline)*: Streaming `3b K / 2b V` per-token `Sylvester RHT (H_128 * D)` + `0-bpw k_bias`-sep, `sink = 0` (`2.5625 bpw`, `6.2439x`).
6. `r5a_k3v2_had163_no_kbias` *(Arm 7a — R5 Control A: No `k_bias`-sep)*: Streaming `3b K / 2b V` `Had.16.3 * D * H_16` with `k_bias_sep = False`, `sink = 0` (`2.5625 bpw`). Proves `0-bpw k_bias` separation remains strictly load-bearing at 3 bits.
7. `r5b_k3v2_unrot_kbias` *(Arm 7b — R5 Control B: Unrotated 3b/2b)*: Unrotated streaming `3b K / 2b V` + `0-bpw k_bias`-sep, `sink = 0` (`2.5625 bpw`). Proves `Had.16.3` rotation remains strictly load-bearing at `3b/2b`.
8. `r5c_k3v2_wrong_inv_decoy` *(Arm 7c — R5 Control C: Wrong-Sign/Wrong-Inverse Decoy)*: `3b K / 2b V` with `bias_sign = -1.0` (`-RoPE_t(b_k)`) and broken non-orthogonal forward + row-permuted wrong inverse (`2.5625 bpw`). Rules out silent BF16 fallback.

**Phase 2 — `SiliQwen 2.0` (`4.7304 bpw` Weights + `6.2439x` Streaming KV Composition, `3` arms, loaded once after Phase 1 `0 B` teardown):**
9. `slqw_bf16_kv` *(SiliQwen 2.0 Reference)*: `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`) + uncompressed `BF16` KV cache (`16.0000 bpw`).
10. `slqw_s220_anchor_k2v2` *(SiliQwen 2.0 S220 Anchor)*: `SiliQwen 2.0` + S220 `2b K / 2b V` per-token `Had.16.3` + `0-bpw k_bias`-sep, `sink = 0` (`2.0625 bpw`).
11. `slqw_primary_k3v2_had163` *(Arm 6 — SiliQwen 2.0 + PRIMARY Cure B)*: `SiliQwen 2.0` (`4.7304 bpw` weights) + Streaming `3b K / 2b V` `Had.16.3 * D * H_16` + `0-bpw k_bias`-sep, `sink = 0` (`2.5625 bpw`, `6.2439x`) inside `< 4.0 GiB` VRAM.

## 3. Held-Out Evaluation Suite (`HF_HUB_OFFLINE=1`)

1. **Strict `WT2_cal` Centroid Calibration:** `8` validation sequences (`1024` tokens each, `validation-00000-of-00001.parquet`) used exclusively to calibrate symmetric 8-level (`3-bit`) and 4-level (`2-bit`) Lloyd-Max centroids per arm (16 iters; zero eval peeking).
2. **Long-Context WikiText-2 Test PPL (`L = 2048`):** `16` held-out non-overlapping `2048`-token windows (`32,768` tokens, explicit BOS `151643`) from `wikitext-2-raw-v1/test-00000-of-00001.parquet`.
3. **Needle-in-a-Haystack / Passkey Retrieval (`N = 40` held-out 6-digit passkeys):** `20` items at `L = 1024` + `20` items at `L = 2048`, stratified evenly across `5` depths (`10%, 30%, 50%, 70%, 90%`), via TRUE incremental prefill + live bit-packed `PackedKVCache` greedy decode (`max_new_tokens = 12`), with byte-exact live cache verification at `L = 2048` prefill AND `L = 2059` final.
4. **Held-Out ARC-Challenge (`N = 300`, exact S206/S219/S220/S221 `eval_seed = 206004`):** `acc_norm` and `L_ans` across all `11` arms grouped by **exact sequence length** (`0` right-padding BOS tokens).
5. **Per-Layer `L0..L27` Real K/V SQNR + Dual-Width Walsh Stress (`3b K` & `2b V`) + Cure A Sequence-Axis Stress:**
   - Exact FP64 SQNR (dB) on held-out `WT2_eval` (`4 x 2048 = 8,192` tokens) across ALL `28` layers (`L0..L27`) for `K_full`, `K_signal` (`k_sig`), and `V` (full `t >= 0` and body `t >= 4`).
   - **Dual-Width Adversarial Walsh-Coherent KV Stress Probe** (`512` vectors: `global_walsh_128`, `block_walsh_16`, `real_kv_plus_walsh_outlier`):
     - `3-bit K` (`FP8_E4M3FN` scale): `r5b_k3v2_unrot_kbias`, plain `sylvester_h128_k3_ref`, `sylv_rht_k3v2_kbias`, `primary_k3v2_had163_kbias`.
     - `2-bit V` (`FP8_E5M2` scale): `r5b_k3v2_unrot_kbias`, plain `sylvester_h128_v2_ref`, `sylv_rht_k3v2_kbias`, `primary_k3v2_had163_kbias`.
   - **Cure A Sequence-Axis Spike/Walsh-16 Stress Probe** (`512` channels, `g=128`, mean-centered asym `2-bit`): `asym_perch_unrot_ref`, `asym_perch_sylv_h16_ref`, `cure_a_asym_perch_k2r16_v2`.

## 4. Strict Kill Gates (`KG-1..KG-4`) & Decision Rule

- **`KG-1 (Near-Lossless Streaming 6.24x KV on BF16):`**
  - `primary_k3v2_had163_kbias` achieves exact live `bpw == 2.5625` (`6.2439x`) at `L=2048` prefill and `L=2059` final (ZERO sink, ZERO residual!).
  - `primary_k3v2_had163_kbias` achieves `WT2 L=2048 PPL <= 11.40` (within `+1.10` of BF16 `10.303`, cutting S220 `2b/2b` `15.128` gap by `> 77%`), `Passkey >= 95.0%` (`>= 38/40`), and `ARC-Challenge acc_norm >= 0.415` (`41.5%`).
  - `primary_k3v2_had163_kbias` strictly beats `s220_anchor_k2v2_had163` on `WT2 L=2048 PPL` (paired `10,000`-perm sign-flip `p < 0.01`) AND strictly beats ALL THREE R5 controls (`r5a_k3v2_had163_no_kbias`, `r5b_k3v2_unrot_kbias`, `r5c_k3v2_wrong_inv_decoy`) on BOTH `WT2 L=2048 PPL` (paired `10,000`-perm `p < 0.01`) AND `Passkey` (exact one-sided McNemar `p < 0.01`), with `r5c_k3v2_wrong_inv_decoy` `WT2 > 100.0` and `Passkey <= 5.0%`.
- **`KG-2 (SiliQwen 2.0 Near-Lossless Full Stack < 4.0 GiB VRAM):`**
  - `slqw_bf16_kv` anchor sanity: `Passkey >= 90.0%`.
  - `slqw_primary_k3v2_had163` achieves exact live `2.5625 bpw` (`6.2439x`), `WT2 L=2048 PPL <= 11.90`, `Passkey >= 95.0%` (`>= 38/40`), `ARC-Challenge acc_norm >= 0.415` (`41.5%`), strictly beats `slqw_s220_anchor_k2v2` on `WT2 L=2048 PPL` (paired `10,000`-perm `p < 0.01`), and Phase-2 peak VRAM `< 4.0 GiB`.
- **`KG-3 (Cure A Diagnosis & Had.16.3 vs Sylvester Walsh-Stress + Real Parity):`**
  - **Honest Cure A Diagnosis (recorded & verified, non-blocking to Primary Cure B):** `cure_a_asym_perch_k2r16_v2` runs full 28-layer live evaluation (`quant_calls > 0`, byte-exact live `bpw` verified) and explicitly reports whether mean-centered asymmetric per-channel `2b K (+ R_16)` rescues S221's `45.0%` Passkey (`>= 85.0%`), alongside its exact `WT2`, `Passkey`, `ARC`, `K_sig/V SQNR`, and sequence-axis spike/Walsh-16 stress.
  - **Had.16.3 vs Sylvester Walsh-Stress Advantage & Real Parity (blocking `KG-3`):**
    - On `3-bit K` Walsh stress: `primary_k3v2_had163_kbias` beats plain `sylvester_h128_k3_ref` by `>= +10.0 dB` composite, AND beats `sylv_rht_k3v2_kbias` (`H_128 * D`) by `>= +5.0 dB` on `block_walsh_16` (`>= +3.0 dB` composite).
    - On `2-bit V` Walsh stress: `primary_k3v2_had163_kbias` beats plain `sylvester_h128_v2_ref` by `>= +10.0 dB` composite AND beats `sylv_rht_k3v2_kbias` (`H_128 * D`) by `>= +5.0 dB` composite.
    - On real held-out benchmarks: `primary_k3v2_had163_kbias` matches `sylv_rht_k3v2_kbias` within `<= +0.15` `WT2 L=2048` PPL AND within `<= 5.0 pp` (`pk_had163 >= pk_sylv_rht - 0.05`) on Passkey.
- **`KG-4 (VRAM / Live NVML / Clean Teardown / Hardened Hygiene):`**
  - Overall peak VRAM `< 6.5 GiB` on RTX 3080, `backprop_bytes == 0`.
  - Post-`__exit__` live NVML telemetry (`nvml_samples >= 10`, `nvml_hz >= 50.0`, `nvml_avg_power_w`, `energy_j_per_tok`, `energy_tok_per_j`, `energy_wh_run`, `UNCONTROLLED_LAPTOP_NOT_CLAIMED`, exact uncontrollable-variables disclaimer, formula consistency verified).
  - Clean VRAM teardown (`cuda_alloc_after_phase1_bytes == 0`, `cuda_alloc_after_bytes == 0`), plus full `AUDIT-S220-R1` hardened AST/text/ELF/symlink/pycache hygiene.
- **Verdict Rule:**
  - `PROMOTE_TO_STAGE2`: `KG-1 and KG-2 and KG-3 and KG-4` (`overall_pass = true`).
  - `PARTIAL_UNLOCK`: `KG-4` and (`primary_wt2_ppl <= 12.50` and `primary_passkey_acc >= 0.90` and `primary_wt2_ppl < s220_anchor_wt2_ppl - 1.5`) and NOT all four pass (`overall_pass = false`).
  - `FALSIFIED`: Otherwise (`overall_pass = false`).

## 5. Verification Scope (`gate_verification_scope`)

- `--check` deterministically re-derives `STAGE1_VERDICT.json` and `STAGE1_REPORT.md` from `PREREGISTRATION.md` + `paired_outcomes.json` in pure stdlib (`3x -I` bit-identical SHA-256), validates schema/anchors/`ARM_CONFIG_TABLE`/all-arm `quant_calls`/live `L=2048` & `L=2059` bytes/raw vectors/SQNR/Walsh/NVML formulas with strict non-bool typing, proves exact pure-Q RoPE linearity, exact `4 * R_16 in {-2,-1,0,1,2}` integer orthogonality + `max_walsh_crest = 1.0` + `max_spike_crest = 2.0`, exact `128D` `Had.16.3 * D * H_16` orthogonality, exact `3-bit` & `2-bit` byte-packing arithmetic, McNemar + `10,000`-perm paired statistics, `KG-1..KG-4`, and compound-AST + recursive/ELF directory hygiene.
- Live GPU calibration, 28-layer (`L0..L27`) real K/V SQNR, dual-width Walsh & sequence-axis stress SQNR, `WT2` (`L = 2048`) NLL, incremental live-cache Passkey retrieval, exact-length `ARC-Challenge` (`N = 300`), peak VRAM, `0 B` teardown, and live NVML telemetry are immutable live-GPU measurements recorded in `paired_outcomes.json`.

## 6. Machine-Readable Locked Configuration

```json
{
  "arms": {
    "all": [
      "bf16_kv",
      "s220_anchor_k2v2_had163",
      "cure_a_asym_perch_k2r16_v2",
      "primary_k3v2_had163_kbias",
      "sylv_rht_k3v2_kbias",
      "r5a_k3v2_had163_no_kbias",
      "r5b_k3v2_unrot_kbias",
      "r5c_k3v2_wrong_inv_decoy",
      "slqw_bf16_kv",
      "slqw_s220_anchor_k2v2",
      "slqw_primary_k3v2_had163"
    ],
    "bf16_phase": [
      "bf16_kv",
      "s220_anchor_k2v2_had163",
      "cure_a_asym_perch_k2r16_v2",
      "primary_k3v2_had163_kbias",
      "sylv_rht_k3v2_kbias",
      "r5a_k3v2_had163_no_kbias",
      "r5b_k3v2_unrot_kbias",
      "r5c_k3v2_wrong_inv_decoy"
    ],
    "slqw_phase": [
      "slqw_bf16_kv",
      "slqw_s220_anchor_k2v2",
      "slqw_primary_k3v2_had163"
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
  "experiment": "EXP-Q105e",
  "immutable_anchors": {
    "energy_power_status": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
    "explicit_bos_token_id": 151643,
    "nvml_min_hz": 50.0,
    "nvml_min_samples": 10,
    "require_slqw_exact_dequant": true,
    "require_true_bit_packing": true,
    "require_zero_backprop": true,
    "s220_bf16_ref_wt2_ppl": 10.303,
    "s220_pertok_nosink_wt2_ppl": 15.128,
    "s221_perch_unrot_s4_pk": 0.45,
    "s221_perch_had163_s4_pk": 0.725,
    "slqw_base_bpw": 4.7304,
    "slqw_rot_mode": 1
  },
  "kill_gates": {
    "KG-1": {
      "exact_primary_bpw": 2.5625,
      "exact_primary_compression": 6.24390243902439,
      "max_primary_wt2_ppl": 11.4,
      "max_r5_decoy_passkey_acc": 0.05,
      "min_primary_arc_acc_norm": 0.415,
      "min_primary_passkey_acc": 0.95,
      "min_r5_decoy_wt2_ppl": 100.0,
      "n_perm": 10000,
      "p_threshold": 0.01,
      "perm_seed_base": 222900
    },
    "KG-2": {
      "max_slqw_vram_gib": 4.0,
      "max_slqw_wt2_ppl": 11.9,
      "min_slqw_arc_acc_norm": 0.415,
      "min_slqw_bf16_passkey_anchor": 0.9,
      "min_slqw_passkey_acc": 0.95,
      "p_threshold": 0.01
    },
    "KG-3": {
      "cure_a_rescue_pk_threshold": 0.85,
      "max_had163_vs_sylv_pk_drop": 0.05,
      "max_had163_vs_sylv_wt2_delta": 0.15,
      "min_k3_bw16_gain_vs_sylv_rht_db": 5.0,
      "min_k3_comp_gain_vs_sylv_h128_db": 10.0,
      "min_k3_comp_gain_vs_sylv_rht_db": 3.0,
      "min_v2_comp_gain_vs_sylv_h128_db": 10.0,
      "min_v2_comp_gain_vs_sylv_rht_db": 5.0
    },
    "KG-4": {
      "max_vram_gib": 6.5,
      "require_nvml_telemetry": true,
      "require_zero_post_teardown_alloc": true
    }
  },
  "kv_quant_config": {
    "bf16_bytes_per_head_vec": 256,
    "cure_a_body_bpw": 2.09375,
    "cure_a_k_block128_bytes_per_head": 4352,
    "cure_a_k_mean_format": "float8_e4m3fn",
    "cure_a_k_scale_format": "float8_e5m2",
    "cure_a_sink_tokens": 4,
    "d_seed_base": 219100,
    "k2_bytes_per_head_vec": 33,
    "k3_bytes_per_head_vec": 49,
    "k3_scale_format": "float8_e4m3fn",
    "k_bias_extra_bpw": 0.0,
    "k_group_size": 128,
    "k_seq_block_size": 16,
    "lloyd_max_2b_init": [
      -1.5104176,
      -0.45278,
      0.45278,
      1.5104176
    ],
    "lloyd_max_3b_init": [
      -2.1519927,
      -1.3439093,
      -0.7560053,
      -0.2450942,
      0.2450942,
      0.7560053,
      1.3439093,
      2.1519927
    ],
    "lloyd_max_iters": 16,
    "opt_scale_iters": 2,
    "primary_kv_bpw": 2.5625,
    "primary_kv_bytes_per_head_tok": 82,
    "r5_seed": 222777,
    "ref_context_len": 2048,
    "ref_decode_appends": 11,
    "s220_kv_bpw": 2.0625,
    "s220_kv_bytes_per_head_tok": 66,
    "scale_bits": 8,
    "stress_n": 512,
    "stress_real_spike_alpha": 10.0,
    "stress_real_walsh_alpha": 2.0,
    "stress_seed": 222601,
    "v2_bytes_per_head_vec": 33,
    "v2_scale_format": "float8_e5m2",
    "v_group_size": 128
  },
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "model_snapshot": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
  "safetensors_bytes": 3087467144,
  "safetensors_header_sha256": "eac4d0168b061b8290204e7b5fffebb8a9fc122137656d41bb60d24b95706948",
  "schema": "aletheia.prereg.w26.s222_kv_asym_k3v2_had16.v1",
  "siliqwen2_slqw_bytes": 912714688,
  "siliqwen2_slqw_filename": "siliqwen_2.0_u1_mxfp8.slqw",
  "siliqwen2_slqw_sha256": "b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564",
  "title": "Track S222 (EXP-Q105e / S220-S221 SOP-22 Near-Lossless Frontier): 0-bpw Linear-RoPE k_bias-Sep + Mean-Centered Asymmetric Per-Channel 2b K vs Streaming 3b K / 2b V Sloane Had.16.3 * D * H_16 (2.5625 bpw, 6.24x) on Qwen2.5-1.5B & SiliQwen 2.0",
  "track": "S222"
}
```
