# Track S222 Stage-1 Report (`EXP-Q105e` / `S220`-`S221` Near-Lossless KV Frontier): Mean-Centered Asymmetric Per-Channel `2b K` vs Streaming `3b K / 2b V` `Sloane Had.16.3 * D * H_16` (`2.5625 bpw`, `6.24x`)

- **Models:** `Qwen/Qwen2.5-1.5B-Instruct` (BF16) & `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`, `4.7304 bpw`, SHA-256 `b3746ebdf3a2bc68...`)
- **PREREGISTRATION.md SHA-256:** `68fa49bd9d459ffffd343f63d99837e5ee52e0ece2f145ddfe7a5e5d9e79ed79` | **Paired Outcomes SHA-256:** `cc039d32cff7348a1832ac3eca0bbe2902d1fc2d23007188d0607b1cc3b10e6d`
- **Decision:** `PARTIAL_UNLOCK` (`overall_pass=False`)
- **Kill Gates:** `KG-1=False`, `KG-2=False`, `KG-3=False`, `KG-4=True`
- **Exact Bitwidth Accounting:** Primary `3b K / 2b V` (`sink=0`, ZERO residual): `K=3.0625`, `V=2.0625`, **Combined `2.5625 bpw` (`41/16`, `6.2439x`)** at `L=2048` & `L=2059` | Cure A (`sink=4`): body `2.09375` / WT2 `2.1269` / prefill `2.1620` / final `2.1482 bpw` (`7.45x`).

## 1. Held-Out Benchmark Summary (`WT2 L=2048`, `Passkey N=40`, Exact-Len `ARC N=300`, `L0..L27 SQNR`)

| Arm | `K/V Bits` | `WT2 / Live bpw` | `WT2 PPL` | `Passkey (N=40)` | `L1024 / L2048` | `ARC acc_norm` | `ARC L_ans` | `K_sig / L0 (dB)` | `V (dB)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_kv` | `16b/16b` | `16.0000 / 16.0000` | `10.303` | `100.0% (40/40)` | `100% / 100%` | `0.4300` | `-3.0859` | `--` | `--` |
| `s220_anchor_k2v2_had163` | `2b/2b` | `2.0625 / 2.0625` | `15.030` | `92.5% (37/40)` | `90% / 95%` | `0.3733` | `-3.6177` | `9.39 / 8.72` | `9.36` |
| `cure_a_asym_perch_k2r16_v2` | `2b/2b` | `2.1269 / 2.1620` | `13.267` | `82.5% (33/40)` | `85% / 80%` | `0.4200` | `-3.3714` | `11.67 / 9.10` | `9.37` |
| `**primary_k3v2_had163_kbias**` | `3b/2b` | `2.5625 / 2.5625` | `12.251` | `100.0% (40/40)` | `100% / 100%` | `0.3900` | `-3.4686` | `14.83 / 13.35` | `9.36` |
| `sylv_rht_k3v2_kbias` | `3b/2b` | `2.5625 / 2.5625` | `11.819` | `100.0% (40/40)` | `100% / 100%` | `0.4467` | `-3.2073` | `14.84 / 13.35` | `9.40` |
| `r5a_k3v2_had163_no_kbias` | `3b/2b` | `2.5625 / 2.5625` | `19800.186` | `0.0% (0/40)` | `0% / 0%` | `0.2400` | `-9.3490` | `-4.88 / -21.05` | `9.36` |
| `r5b_k3v2_unrot_kbias` | `3b/2b` | `2.5625 / 2.5625` | `5243.755` | `0.0% (0/40)` | `0% / 0%` | `0.2567` | `-10.5032` | `12.85 / 11.63` | `8.38` |
| `r5c_k3v2_wrong_inv_decoy` | `3b/2b` | `2.5625 / 2.5625` | `1864444.117` | `0.0% (0/40)` | `0% / 0%` | `0.2800` | `-14.6435` | `-25.72 / -41.93` | `-2.75` |
| `slqw_bf16_kv` | `16b/16b` | `16.0000 / 16.0000` | `10.707` | `100.0% (40/40)` | `100% / 100%` | `0.4367` | `-3.1303` | `--` | `--` |
| `slqw_s220_anchor_k2v2` | `2b/2b` | `2.0625 / 2.0625` | `16.270` | `90.0% (36/40)` | `95% / 85%` | `0.3633` | `-3.9646` | `9.39 / 8.72` | `9.36` |
| `**slqw_primary_k3v2_had163**` | `3b/2b` | `2.5625 / 2.5625` | `12.955` | `100.0% (40/40)` | `100% / 100%` | `0.3900` | `-3.6507` | `14.83 / 13.33` | `9.36` |

## 2. Per-Layer `L0..L27` Key & Value SQNR Spotlight (`WT2_eval`)

| Arm | `L0 K_sig` | `L1 K_sig` | `L7 K_sig` | `L15 K_sig` | `L27 K_sig` | `K_sig Min / Mean / Max` | `V Min / Mean / Max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s220_anchor_k2v2_had163` | `8.72` | `9.34` | `9.29` | `9.35` | `9.44` | `8.72 / 9.38 / 9.52` | `9.12 / 9.36 / 9.46` |
| `cure_a_asym_perch_k2r16_v2` | `9.10` | `10.74` | `12.13` | `12.04` | `11.81` | `9.10 / 11.66 / 12.49` | `9.13 / 9.36 / 9.46` |
| `primary_k3v2_had163_kbias` | `13.35` | `14.74` | `14.69` | `14.78` | `14.93` | `13.35 / 14.82 / 15.00` | `9.12 / 9.36 / 9.46` |
| `sylv_rht_k3v2_kbias` | `13.35` | `14.72` | `14.88` | `14.87` | `14.83` | `13.35 / 14.82 / 15.03` | `9.36 / 9.42 / 9.76` |
| `r5a_k3v2_had163_no_kbias` | `-21.05` | `-5.17` | `6.80` | `2.10` | `13.12` | `-21.05 / 10.07 / 13.47` | `9.12 / 9.36 / 9.46` |
| `r5b_k3v2_unrot_kbias` | `11.63` | `13.52` | `13.15` | `12.79` | `12.82` | `11.40 / 12.89 / 13.60` | `5.23 / 7.89 / 8.81` |
| `r5c_k3v2_wrong_inv_decoy` | `-41.93` | `-25.34` | `-14.21` | `-19.01` | `-6.28` | `-41.93 / -8.85 / -4.63` | `-3.06 / -2.78 / -2.60` |
| `slqw_s220_anchor_k2v2` | `8.72` | `9.34` | `9.28` | `9.35` | `9.43` | `8.72 / 9.38 / 9.53` | `9.15 / 9.36 / 9.45` |
| `slqw_primary_k3v2_had163` | `13.33` | `14.75` | `14.68` | `14.78` | `14.91` | `13.33 / 14.81 / 15.01` | `9.15 / 9.36 / 9.45` |

## 3. Dual-Width Adversarial Walsh-Coherent KV Stress (`3-bit K` & `2-bit V`) + Cure-A Sequence-Axis Stress

| Operator (`3-bit K` / `2-bit V`) | `3b W128` | `3b BW16` | `3b Real+W` | `3b Comp (dB)` | `2b W128` | `2b BW16` | `2b Real+W` | `2b Comp (dB)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r5b_k3v2_unrot_kbias` | `22.80` | `15.36` | `13.92` | `17.36` | `9.07` | `5.01` | `9.29` | `7.79` |
| `sylvester_h128_k3v2_ref` | `2.32` | `8.61` | `4.58` | `5.17` | `0.48` | `2.70` | `1.93` | `1.70` |
| `sylv_rht_k3v2_kbias` | `15.64` | `14.20` | `15.23` | `15.02` | `9.79` | `11.66` | `9.45` | `10.30` |
| `primary_k3v2_had163_kbias` | `18.70` | `22.66` | `15.36` | `18.91` | `13.06` | `21.40` | `10.17` | `14.88` |

| Cure-A Sequence-Axis Operator (`2b` Mean-Centered) | `seq_spike_16 (dB)` | `seq_walsh_16 (dB)` | `seq_mixed (dB)` | `real_ksig+spike (dB)` | `Composite (dB)` |
|---|---:|---:|---:|---:|---:|
| `asym_perch_unrot_ref` | `4.74` | `20.80` | `5.61` | `5.70` | `9.21` |
| `asym_perch_sylv_h16_ref` | `13.72` | `2.98` | `4.90` | `11.16` | `8.19` |
| `cure_a_asym_perch_k2r16_v2` | `10.52` | `20.55` | `12.82` | `10.49` | `13.59` |

## 4. Kill-Gate Verification (`KG-1..KG-4`)

- **`KG-1` (`False`, Near-Lossless Streaming `6.24x` KV on BF16):**
  - `primary_k3v2_had163_kbias` (`2.5625 bpw`, `6.2439x`, `sink=0`): `WT2 PPL=12.251` (threshold `<= 11.40`, BF16 `10.303`, S220 `15.030`, gap cut **`58.8%`**), Passkey **`100.0%`**, ARC **`39.00%`**.
  - Paired `p`-values: vs S220 WT2 `p=0.00010`; vs R5a No-k_bias WT2 `p=0.00010` / PK `p=9.09e-13`; vs R5b Unrot WT2 `p=0.00010` / PK `p=9.09e-13`; vs R5c Decoy WT2 `p=0.00010` / PK `p=9.09e-13`.
- **`KG-2` (`False`, `SiliQwen 2.0` Full Stack `< 4.0 GiB` VRAM):**
  - `slqw_primary_k3v2_had163`: `WT2 PPL=12.955` (threshold `<= 11.90`, BF16-KV `10.707`, S220 `16.270`, perm `p=0.00010`), Passkey **`100.0%`**, ARC **`39.00%`**, Phase-2 peak VRAM **`3.560 GiB`** (`< 4.0 GiB`).
- **`KG-3` (`False`, Cure-A Diagnosis & `Had.16.3` vs `Sylvester` Walsh Stress + Real Parity):**
  - Cure A (`cure_a_asym_perch_k2r16_v2`): `WT2 PPL=13.267`, Passkey **`82.5%`** (`+37.5 pp` vs S221 unrot `45%`, `+10.0 pp` vs S221 `R_16` `72.5%`, rescues `>= 85%`: `False`), ARC **`42.00%`**, `K_sig=11.67 dB` (`L0=9.10 dB`), seq stress `+spike=+5.78 dB`, `+walsh=+17.57 dB`.
  - `Had.16.3` vs `Sylvester`: `3b K` composite `+13.73 dB` vs `H_128`, `+3.88 dB` vs `RHT` (`BW16 +8.46 dB`); `2b V` composite `+13.17 dB` vs `H_128`, `+4.58 dB` vs `RHT`; real `WT2` delta `+0.432` (`<= +0.15`), real Passkey delta `+0.0 pp`.
- **`KG-4` (`True`, VRAM / Live NVML / Clean Teardown / Hygiene):**
  - Overall peak VRAM: **`3.636 GiB`** (`Phase 1 BF16: 3.636 GiB`, `Phase 2 SiliQwen: 3.560 GiB`, `backprop_bytes=0 B`, `alloc_after_p1=0 B`, `alloc_after=0 B`).
  - Live NVML (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`): **`69.03 W`**, **`0.02057 J/tok`**, **`48.61 tok/J`**, **`9.138370 Wh`**, `peak=76.0 C` (`47178` samples @ `99.0 Hz`, `1599047` tokens) -- Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

## 5. Passkey Depth Breakdown (`10% / 30% / 50% / 70% / 90%`) & Verification Scope

| Arm | `10%` | `30%` | `50%` | `70%` | `90%` |
|---|---:|---:|---:|---:|---:|
| `bf16_kv` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `s220_anchor_k2v2_had163` | `88%` | `100%` | `88%` | `100%` | `88%` |
| `cure_a_asym_perch_k2r16_v2` | `88%` | `62%` | `75%` | `88%` | `100%` |
| `primary_k3v2_had163_kbias` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `sylv_rht_k3v2_kbias` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `r5a_k3v2_had163_no_kbias` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `r5b_k3v2_unrot_kbias` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `r5c_k3v2_wrong_inv_decoy` | `0%` | `0%` | `0%` | `0%` | `0%` |
| `slqw_bf16_kv` | `100%` | `100%` | `100%` | `100%` | `100%` |
| `slqw_s220_anchor_k2v2` | `100%` | `88%` | `100%` | `75%` | `88%` |
| `slqw_primary_k3v2_had163` | `100%` | `100%` | `100%` | `100%` | `100%` |

- **Verification Scope:** --check verifies PREREGISTRATION.md SHA-256, schema/anchors/ARM_CONFIG_TABLE, pure-Q Linear-RoPE, dyadic 4*R_16 in {-2,-1,0,1,2} + Walsh/spike crests, 128D Had.16.3 ortho, 3-bit & 2-bit bit-packing byte accounting at L=2048 & L=2059, all-arm quant_calls & raw vectors, L0..L27 SQNR + dual-width Walsh/seq stress, NVML formulas, exact McNemar + 10,000-perm KG-1..KG-4, STAGE1_REPORT.md exact byte parity, and compound-AST + recursive/ELF hygiene in pure stdlib; live GPU benchmark outcomes, SQNR, VRAM, teardown, and NVML telemetry are immutable live-GPU measurements.
