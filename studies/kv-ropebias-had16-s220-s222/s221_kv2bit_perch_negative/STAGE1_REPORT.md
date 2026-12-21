# Track S221 Stage-1 Report (`EXP-Q105d` / `S220` `SOP-22` Forward-Unlock): `0-bpw` Linear-RoPE `k_bias`-Sep + Per-Channel / `Had.16.3`-Seq `2-bit` `K` + `Had.16.3` `2-bit` `V`

- **Models:** `Qwen/Qwen2.5-1.5B-Instruct` (BF16) & `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`, `4.7304 bpw`, SHA-256 `b3746ebdf3a2bc68...`)
- **PREREGISTRATION.md SHA-256:** `95634700f714ea35e517d7ab1ce067f1701698cb2eb12e1d213e29653ea280c3` | **Paired Outcomes SHA-256:** `eb10ac00bfcba7877ebd541ddda3a4c4beaba68c3e226219a86cc267327b1f8a`
- **Decision:** `FALSIFIED` (`overall_pass=False`) | **WT2_cal-Selected Primary:** `perch_unrot_k_had163_v_sink4`
- **Kill Gates:** `KG-1=False`, `KG-2=False`, `KG-3=True`, `KG-4=True`
- **Exact Primary Bitwidth Accounting (`sink4`):** `WT2 L=2048` `2.0937 bpw` (`7.6420x`) | `Live Passkey L=2048 prefill` `2.1308 bpw` (`7.5089x`) | `Live Passkey L=2060 final` `2.1186 bpw` (`7.5523x`)

## 1. Locked `WT2_cal` Primary Selection (`8 x 1024`, Zero Eval Peeking)

| Candidate Arm | `K` Rotation | `sink` | `WT2_cal PPL` | `WT2_cal NLL` | Selected |
|---|---|---:|---:|---:|:---:|
| `perch_had163_k_had163_v_nosink` | `had163_seq16` | `0` | `19.2411` | `2.95705` | no |
| `perch_had163_k_had163_v_sink4` | `had163_seq16` | `4` | `15.0917` | `2.71415` | no |
| `perch_unrot_k_had163_v_nosink` | `unrot` | `0` | `19.6000` | `2.97553` | no |
| `perch_unrot_k_had163_v_sink4` | `unrot` | `4` | `14.3918` | `2.66666` | **YES** |

## 2. Held-Out Benchmark Summary (`WT2 L=2048`, `Passkey N=40`, Exact-Len `ARC N=300`, `L0..L27 SQNR`)

| Arm | `WT2 / Live bpw` | `WT2 PPL` | `Passkey (N=40)` | `L1024 / L2048` | `ARC acc_norm` | `ARC L_ans` | `K_sig / L0 (dB)` | `V (dB)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_kv` | `16.0000 / 16.0000` | `10.303` | `100.0% (40/40)` | `100% / 100%` | `0.4300` | `-3.0859` | `--` | `--` |
| `s220_pertok_had163_kbias` | `2.0625 / 2.0625` | `15.128` | `82.5% (33/40)` | `80% / 85%` | `0.3767` | `-3.5621` | `9.39 / 8.72` | `9.36` |
| `perch_unrot_k_had163_v_nosink` | `2.0625 / 2.0625` | `20.450` | `25.0% (10/40)` | `25% / 25%` | `0.3500` | `-3.7120` | `10.28 / 8.18` | `9.36` |
| `**perch_unrot_k_had163_v_sink4**` | `2.0937 / 2.1308` | `15.890` | `45.0% (18/40)` | `45% / 45%` | `0.3800` | `-3.4815` | `10.30 / 8.19` | `9.37` |
| `perch_had163_k_had163_v_nosink` | `2.0625 / 2.0625` | `22.453` | `42.5% (17/40)` | `40% / 45%` | `0.3300` | `-4.0396` | `10.17 / 8.61` | `9.36` |
| `perch_had163_k_had163_v_sink4` | `2.0937 / 2.1308` | `16.372` | `72.5% (29/40)` | `80% / 65%` | `0.4167` | `-3.4958` | `10.19 / 8.62` | `9.37` |
| `r5_no_kbias_perch_had163` | `2.0937 / 2.1308` | `64.947` | `0.0% (0/40)` | `0% / 0%` | `0.2633` | `-7.0698` | `4.05 / -10.56` | `9.37` |
| `r5_wrong_inv_decoy` | `2.0937 / 2.1308` | `802259.856` | `0.0% (0/40)` | `0% / 0%` | `0.2867` | `-14.9865` | `-25.69 / -41.92` | `-2.77` |
| `slqw_bf16_kv` | `16.0000 / 16.0000` | `10.707` | `100.0% (40/40)` | `100% / 100%` | `0.4367` | `-3.1303` | `--` | `--` |
| `slqw_s220_pertok_anchor` | `2.0625 / 2.0625` | `16.334` | `87.5% (35/40)` | `90% / 85%` | `0.3867` | `-3.7729` | `9.39 / 8.72` | `9.36` |
| `**slqw_cal_selected_primary**` | `2.0937 / 2.1308` | `17.161` | `35.0% (14/40)` | `30% / 40%` | `0.4233` | `-3.5898` | `10.29 / 8.18` | `9.37` |

## 3. Per-Layer `L0..L27` Key & Value SQNR Spotlight (BF16 `Qwen2.5-1.5B` & `SiliQwen 2.0`, `WT2_eval`)

| Arm | `L0 K_sig` | `L1 K_sig` | `L7 K_sig` | `L15 K_sig` | `L27 K_sig` | `K_sig Min / Mean / Max` | `V Min / Mean / Max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s220_pertok_had163_kbias` | `8.72` | `9.34` | `9.29` | `9.35` | `9.44` | `8.72 / 9.38 / 9.52` | `9.12 / 9.36 / 9.46` |
| `perch_unrot_k_had163_v_nosink` | `8.18` | `9.72` | `10.57` | `10.45` | `9.99` | `8.18 / 10.26 / 11.01` | `9.12 / 9.36 / 9.46` |
| `perch_unrot_k_had163_v_sink4` | `8.19` | `9.73` | `10.59` | `10.47` | `10.00` | `8.19 / 10.28 / 11.03` | `9.13 / 9.36 / 9.46` |
| `perch_had163_k_had163_v_nosink` | `8.61` | `9.69` | `10.35` | `10.27` | `10.02` | `8.61 / 10.15 / 10.80` | `9.12 / 9.36 / 9.46` |
| `perch_had163_k_had163_v_sink4` | `8.62` | `9.72` | `10.38` | `10.29` | `10.04` | `8.62 / 10.18 / 10.82` | `9.13 / 9.36 / 9.46` |
| `r5_no_kbias_perch_had163` | `-10.56` | `2.69` | `7.94` | `6.47` | `9.18` | `-10.56 / 8.08 / 9.76` | `9.13 / 9.36 / 9.46` |
| `r5_wrong_inv_decoy` | `-41.92` | `-25.32` | `-14.14` | `-18.80` | `-4.83` | `-41.92 / -6.49 / -0.36` | `-2.89 / -2.76 / -2.50` |
| `slqw_s220_pertok_anchor` | `8.72` | `9.34` | `9.28` | `9.35` | `9.43` | `8.72 / 9.38 / 9.53` | `9.15 / 9.36 / 9.45` |
| `slqw_cal_selected_primary` | `8.18` | `9.74` | `10.59` | `10.45` | `10.00` | `8.18 / 10.27 / 11.02` | `9.16 / 9.36 / 9.46` |

## 4. Adversarial Sequence-Axis Spike & Walsh-16 Stress Probe (`g=128` Per-Channel `K`, `16`-Tok Blocks)

| Operator | `seq_spike_16 (dB)` | `seq_walsh_16 (dB)` | `seq_mixed (dB)` | `real_ksig+spike (dB)` | `Composite Mean (dB)` |
|---|---:|---:|---:|---:|---:|
| `perch_unrot` | `2.31` (crest `4.03`) | `32.76` (crest `1.05`) | `4.92` (crest `4.02`) | `4.36` (crest `7.45`) | `11.09` |
| `perch_sylv_h16_ref` | `32.33` (crest `1.05`) | `2.30` (crest `4.03`) | `4.91` (crest `4.02`) | `8.29` (crest `3.21`) | `11.96` |
| `perch_had163` | `11.03` (crest `2.03`) | `32.28` (crest `1.05`) | `14.01` (crest `2.02`) | `7.66` (crest `3.82`) | `16.25` |

## 5. Kill-Gate Verification (`KG-1..KG-4`)

- **`KG-1` (`False`, Cuts S220 Residual PPL Gap by >= 50% at <= 2.25 bpw):**
  - `perch_unrot_k_had163_v_sink4`: `WT2 PPL=15.890` (threshold `<= 12.20`, gap cut **`-41.8%`** vs S220's `14.242 - 10.303 = 3.939`), Passkey **`45.0%`** (`>= 95%`), ARC **`38.00%`** (`>= 41.0%`).
  - vs `s220_pertok_had163_kbias` (`WT2=15.128`): WT2 perm `p=1.00000`; vs `r5_no_kbias` (`WT2=64.95`): `p=0.00010`, PK McNemar `p=3.81e-06`; vs `r5_decoy` (`WT2=802259.86`): `p=0.00020`, PK McNemar `p=3.81e-06`.
- **`KG-2` (`False`, `SiliQwen 2.0` Full Weight + `<= 2.25 bpw` KV Composition in `< 4.0 GiB`):**
  - `slqw_cal_selected_primary`: `WT2 PPL=17.161` (threshold `<= 12.80`, vs S220 anchor `16.334`, perm `p=1.00000`), Passkey **`35.0%`** (`>= 95%`), ARC **`42.33%`** (`>= 40.5%`), Phase-2 peak VRAM **`3.558 GiB`** (`< 4.0 GiB`).
- **`KG-3` (`True`, Real `K_sig` SQNR >= 10.0 dB & Sequence-Axis Spike/Walsh Advantage):**
  - `perch_unrot_k_had163_v_sink4` `K_sig` SQNR: pooled **`10.30 dB`**, layer mean **`10.28 dB`** (threshold `>= 10.0 dB`).
  - `perch_had163` (`R_16 = Had.16.3 * D_16^bent * H_16`) stress gains: `+8.72 dB` vs `perch_unrot` on `seq_spike_16`, `+29.98 dB` vs `perch_sylv_h16_ref` on `seq_walsh_16`, composite `+5.16 dB` vs unrot & `+4.29 dB` vs `H_16`.
  - Honest Real-KV comparison (`had163_seq` vs `unrot_perch`): sink4 WT2 `16.372` vs `15.890` (`p=0.99710`); nosink WT2 `22.453` vs `20.450` (`p=0.96660`).
- **`KG-4` (`True`, VRAM / Live NVML / Clean Teardown / Hygiene):**
  - Overall peak VRAM: **`3.655 GiB`** (`Phase 1 BF16: 3.655 GiB`, `Phase 2 SiliQwen: 3.558 GiB`, `backprop_bytes=0 B`, `alloc_after_p1=0 B`, `alloc_after=0 B`).
  - Live NVML (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`): **`73.63 W`**, **`0.01908 J/tok`**, **`52.41 tok/J`**, **`8.648319 Wh`**, `peak=76.0 C` (`41796` samples @ `98.8 Hz`, `1631815` tokens) -- Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## 6. Passkey Depth Breakdown (`10% / 30% / 50% / 70% / 90%`) & Verification Scope

| Arm | `10%` | `30%` | `50%` | `70%` | `90%` |
|---|---:|---:|---:|---:|---:|
| `bf16_kv` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `s220_pertok_had163_kbias` | `100%` | `100%` | `75%` | `62%` | `75%` |
| `perch_unrot_k_had163_v_nosink` | `38%` | `12%` | `38%` | `12%` | `25%` |
| `perch_unrot_k_had163_v_sink4` | `38%` | `88%` | `25%` | `38%` | `38%` |
| `perch_had163_k_had163_v_nosink` | `62%` | `50%` | `38%` | `12%` | `50%` |
| `perch_had163_k_had163_v_sink4` | `88%` | `62%` | `88%` | `50%` | `75%` |
| `r5_no_kbias_perch_had163` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `r5_wrong_inv_decoy` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `slqw_bf16_kv` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `slqw_s220_pertok_anchor` | `100%` | `75%` | `75%` | `88%` | `100%` |
| `slqw_cal_selected_primary` | `25%` | `38%` | `38%` | `25%` | `50%` |

- **Verification Scope:** `--check` verifies `PREREGISTRATION.md` SHA-256, exact pure-Q & FP64 Linear-RoPE, exact `4*R_16 in {-2,-1,0,1,2}` integer orthogonality + `max_walsh_crest=1.0` + `max_spike_crest=2.0`, exact `128D` integer orthogonality, exact `bpw` / live streaming byte accounting, `WT2_cal` primary selection replay, `paired_outcomes.json` SHA-256, exact McNemar + `10,000`-perm `KG-1..KG-4` re-derivation, `STAGE1_REPORT.md` exact byte parity, and AST/text hygiene offline in pure stdlib; live GPU scores, `L0..L27` SQNR, sequence-axis stress, VRAM, teardown, and NVML telemetry are immutable live-GPU measurements.
