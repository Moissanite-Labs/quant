# Track S220 Stage-1 Report (`EXP-Q105c` / `S219` `SOP-22` Forward-Unlock): Exact `0-bpw` Linear-RoPE `k_bias` Separation + 4-Token Sink + `Sloane Had.16.3 * D * H_16` `2.090 bpw` KV-Cache

- **Models:** `Qwen/Qwen2.5-1.5B-Instruct` (BF16) & `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`, `4.7304 bpw`, SHA-256 `b3746ebdf3a2bc68...`)
- **PREREGISTRATION.md SHA-256:** `87ffa6ffbf462d22423f7836464cca96f4891ad6a98b019949e6e8937b145db5` | **Paired Outcomes SHA-256:** `0cd57a2406ac56d8949434f7819e0049ec9c3f255e71bdcd55995cc0c91ed5ef`
- **Decision:** `PARTIAL_UNLOCK` (`overall_pass=False`)
- **Kill Gates:** `KG-1=True`, `KG-2=False`, `KG-3=True`, `KG-4=True`
- **Exact Bitwidth Accounting (`L=2048`):** `0.0000 bpw` `k_bias` (already in model weights) + `2044` body tokens @ `33 B` (`2.0625 bpw`) + `4` BF16 sink tokens @ `256 B` (`+0.0272 bpw`) = **`2.0897 bpw`** (**`7.6565x`** verified live bit-packed KV compression; `68476 B` vs `524288 B` BF16 per head).

## 1. Held-Out Benchmark Summary (`WT2 L=2048`, `Passkey N=40`, `ARC-Challenge N=300`, `L0..L27 K/V SQNR`)

| Arm | `bpw` | `WT2 PPL (L=2048)` | `Passkey (N=40)` | `L=1024 / L=2048` | `ARC acc_norm` | `ARC L_ans` | `K_full / K_sig (dB)` | `L0 K_sig (dB)` | `V SQNR (dB)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_kv` | `16.0000` | `10.303` | `100.0% (40/40)` | `100% / 100%` | `0.4300` | `-3.0845` | `--` | `--` | `--` |
| `s219_had163_raw` | `2.0625` | `21926.249` | `0.0% (0/40)` | `0% / 0%` | `0.2733` | `-9.9048` | `8.89 / -10.85` | `-27.04` | `9.36` |
| `ablation_a_had163_kbias_only` | `2.0625` | `15.128` | `95.0% (38/40)` | `95% / 95%` | `0.4033` | `-3.6056` | `29.13 / 9.39` | `8.72` | `9.36` |
| `ablation_b_had163_sink4_only` | `2.0897` | `27286.695` | `0.0% (0/40)` | `0% / 0%` | `0.2400` | `-10.0907` | `8.90 / -10.83` | `-27.02` | `9.37` |
| `unrot_kbias_sink4` | `2.0897` | `3647.387` | `0.0% (0/40)` | `0% / 0%` | `0.2267` | `-8.4414` | `27.19 / 7.46` | `7.25` | `8.39` |
| `sylvester_rht_kbias_sink4` | `2.0897` | `13.977` | `92.5% (37/40)` | `95% / 90%` | `0.4233` | `-3.2746` | `29.13 / 9.40` | `8.73` | `9.40` |
| `**had163_kbias_sink4**` | `2.0897` | `14.242` | `92.5% (37/40)` | `90% / 95%` | `0.3967` | `-3.4413` | `29.13 / 9.40` | `8.73` | `9.37` |
| `r5_decoy_kbias_sink4` | `2.0897` | `1508836.457` | `0.0% (0/40)` | `0% / 0%` | `0.2367` | `-15.0915` | `-5.98 / -25.71` | `-41.92` | `-2.77` |
| `slqw_bf16_kv` | `16.0000` | `10.707` | `100.0% (40/40)` | `100% / 100%` | `0.4333` | `-3.1344` | `--` | `--` | `--` |
| `slqw_unrot_kbias_sink4` | `2.0897` | `3757.210` | `0.0% (0/40)` | `0% / 0%` | `0.2300` | `-8.6040` | `27.19 / 7.46` | `7.27` | `8.40` |
| `**slqw_had163_kbias_sink4**` | `2.0897` | `15.345` | `100.0% (40/40)` | `100% / 100%` | `0.3700` | `-3.7104` | `29.12 / 9.40` | `8.73` | `9.37` |

## 2. Per-Layer `L0..L27` Key & Value SQNR Spotlight (BF16 `Qwen2.5-1.5B`, Held-Out `WT2_eval`)

| Arm | `L0 K_sig` | `L1 K_sig` | `L7 K_sig` | `L15 K_sig` | `L27 K_sig` | `K_sig Min / Mean / Max` | `V Min / Mean / Max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s219_had163_raw` | `-27.04` | `-10.59` | `1.23` | `-2.46` | `7.69` | `-27.04 / 4.62 / 7.98` | `9.12 / 9.36 / 9.46` |
| `ablation_a_had163_kbias_only` | `8.72` | `9.34` | `9.29` | `9.35` | `9.44` | `8.72 / 9.38 / 9.52` | `9.12 / 9.36 / 9.46` |
| `ablation_b_had163_sink4_only` | `-27.02` | `-10.58` | `1.24` | `-2.45` | `7.69` | `-27.02 / 4.63 / 7.98` | `9.13 / 9.36 / 9.46` |
| `unrot_kbias_sink4` | `7.25` | `8.66` | `7.80` | `7.54` | `7.11` | `6.49 / 7.50 / 8.66` | `5.24 / 7.90 / 8.82` |
| `sylvester_rht_kbias_sink4` | `8.73` | `9.31` | `9.42` | `9.41` | `9.34` | `8.73 / 9.39 / 9.57` | `9.36 / 9.43 / 9.77` |
| `had163_kbias_sink4` | `8.73` | `9.35` | `9.29` | `9.36` | `9.45` | `8.73 / 9.39 / 9.53` | `9.13 / 9.36 / 9.46` |
| `r5_decoy_kbias_sink4` | `-41.92` | `-25.33` | `-14.23` | `-18.93` | `-6.30` | `-41.92 / -8.76 / -4.54` | `-2.99 / -2.77 / -2.48` |
| `slqw_had163_kbias_sink4` | `8.73` | `9.35` | `9.29` | `9.35` | `9.44` | `8.73 / 9.39 / 9.53` | `9.16 / 9.36 / 9.46` |

## 3. Adversarial Walsh-Coherent KV Stress Probe (Zero-Bias Layer-0 `k_sig`, `2.0625 bpw` Body)

| Arm | `Global Walsh-128 (dB)` | `Block-16 Walsh (dB)` | `Real-K_sig + Walsh (dB)` | `Composite Mean (dB)` |
|---|---:|---:|---:|---:|
| `unrot_kbias_sink4` | `24.00` (crest `1.14`) | `5.57` (crest `2.92`) | `9.43` (crest `2.29`) | `13.00` |
| `sylvester_h128_ref` | `0.48` (crest `11.30`) | `2.72` (crest `4.07`) | `1.91` (crest `10.12`) | `1.70` |
| `sylvester_rht_kbias_sink4` | `10.06` (crest `2.35`) | `9.90` (crest `2.16`) | `9.71` (crest `2.63`) | `9.89` |
| `had163_kbias_sink4` | `14.66` (crest `1.92`) | `21.54` (crest `1.14`) | `9.82` (crest `2.54`) | `15.34` |

## 4. Locked `WT2_cal` Diagnostic: Per-Channel K (KIVI-Style `g=128`) vs Per-Token K on `RoPE_t(W_k h_t)` (`t >= 4`)

| Quantization Layout (`WT2_cal` only) | `Pooled SQNR (dB)` | `Layer Mean (dB)` | `L0 (dB)` | `Min / Max (dB)` |
|---|---:|---:|---:|---:|
| `per_token_unrot` | `7.54` | `7.59` | `7.85` | `6.64 / 8.68` |
| `per_channel_unrot` | `10.22` | `10.20` | `8.83` | `8.83 / 10.78` |
| `per_token_sylvester_rht` | `9.41` | `9.41` | `9.41` | `9.33 / 9.53` |
| `per_token_had163` | `9.41` | `9.40` | `9.39` | `9.33 / 9.52` |

## 5. Kill-Gate Verification (`KG-1..KG-4`)

- **`KG-1` (`True`, Rescue From S219 Collapse at `~2.09 bpw / 7.66x`):**
  - `had163_kbias_sink4`: `WT2 L=2048 PPL=14.242` (threshold `<= 16.0`, down from S219 raw `21926.249` -> **`99.9820%`** collapse eliminated), Passkey **`92.5%`** (`p=7.28e-12` vs S219 raw `0%`).
  - vs `unrot_kbias_sink4` (`WT2=3647.387`, `PK=0.0%`): WT2 perm `p=0.00010`, Passkey McNemar `p=7.28e-12`.
  - vs `r5_decoy_kbias_sink4` (`WT2=1508836.46`, `PK=0.0%`): WT2 perm `p=0.00010`, Passkey McNemar `p=7.28e-12`.
- **`KG-2` (`False`, Ablation Separation & Had.16.3 vs Sylvester Parity + Stress):**
  - vs `ablation_a_had163_kbias_only` (`WT2=15.128`, `PK=95.0%`): `dWT2=-0.886`, `dPK=-2.5 pp`.
  - vs `ablation_b_had163_sink4_only` (`WT2=27286.695`, `PK=0.0%`): `dWT2=-27272.453`, Passkey McNemar `p=7.28e-12`.
  - vs `sylvester_rht_kbias_sink4` (`WT2=13.977`, `PK=92.5%`): `dWT2=+0.265`, `dPK=+0.0 pp`; Walsh stress gain **`+5.45 dB`** vs `sylvester_rht` (threshold `>= +5.0 dB`) and **`+13.64 dB`** vs plain `H_128`.
- **`KG-3` (`True`, `SiliQwen 2.0` `4.7304 bpw` Weight + `2.090 bpw` KV Composition):**
  - `slqw_had163_kbias_sink4`: `WT2 PPL=15.345` (threshold `<= 18.0`, BF16 KV `10.707`, unrot `3757.210`), Passkey **`100.0%`** (threshold `>= 70.0%`, BF16 KV `100.0%`, unrot `0.0%`), Phase-2 peak VRAM **`3.560 GiB`** (threshold `< 4.500 GiB`).
- **`KG-4` (`True`, VRAM / Live NVML / Clean Teardown / Hygiene):**
  - Overall peak VRAM: **`3.594 GiB`** (`Phase 1 BF16: 3.594 GiB`, `Phase 2 SiliQwen: 3.560 GiB`, `backprop_bytes=0 B`, `cuda_alloc_after_phase1=0 B`, `cuda_alloc_after=0 B`).
  - Live NVML (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`): **`69.39 W`**, **`0.01837 J/tok`**, **`54.45 tok/J`**, **`8.157705 Wh`**, `peak=76.0 C` (`41854` samples @ `98.9 Hz`, `1599047` tokens) -- Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## 6. Passkey Depth Breakdown (`10% / 30% / 50% / 70% / 90%`) & Verification Scope

| Arm | `10%` | `30%` | `50%` | `70%` | `90%` |
|---|---:|---:|---:|---:|---:|
| `bf16_kv` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `s219_had163_raw` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `ablation_a_had163_kbias_only` | `100%` | `100%` | `100%` | `88%` | `88%` |
| `ablation_b_had163_sink4_only` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `unrot_kbias_sink4` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `sylvester_rht_kbias_sink4` | `100%` | `100%` | `88%` | `88%` | `88%` |
| `had163_kbias_sink4` | `100%` | `88%` | `100%` | `75%` | `100%` |
| `r5_decoy_kbias_sink4` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `slqw_bf16_kv` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `slqw_unrot_kbias_sink4` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `slqw_had163_kbias_sink4` | `100%` | `100%` | `100%` | `100%` | `100%` |

- **Verification Scope:** `--check` verifies `PREREGISTRATION.md` SHA-256, exact pure-Q & FP64 RoPE linearity, exact `Had.16.3` / `128D` integer orthogonality, exact `17119/8192 = 2.0897 bpw` (`7.6565x`) bit-packing arithmetic, `paired_outcomes.json` SHA-256, exact McNemar + `10,000`-perm `KG-1..KG-4` re-derivation, `STAGE1_REPORT.md` exact byte parity, and AST/text hygiene offline in pure stdlib; live GPU scores, `L0..L27` SQNR, `WT2_cal` diagnostic, VRAM, teardown, and NVML telemetry are immutable live-GPU measurements.
