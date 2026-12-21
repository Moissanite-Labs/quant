# Exact `0-bpw` Linear-RoPE `k_bias` Separation & `Sloane Had.16.3` 2-Bit / 2.56-Bit KV-Cache (`S220`–`S222`)

On the tested Qwen/Qwen2.5-1.5B-Instruct setup, raw 2-bit KV-cache quantization collapsed (WT2 L=2048 PPL 21,926.249; passkey 0/40). Layer 0 carries a large static key bias, and the bias-separated configuration with sink handling recovered much of the loss. This does not rule out codebook coarseness or isolate every contribution; later stages still miss some registered gates.

Because rotary position embedding $R_t \in SO(d)$ is linear on each head's $2\times 2$ frequency planes, the key bias splits out analytically at **`0.0000 bpw`** (it is already stored in model weights):

$$k_t = R_t(W_k h_t + b_k) = \underbrace{R_t(W_k h_t)}_{k_{t,\mathrm{sig}}} + R_t(b_k), \qquad q_s^\top k_t = q_s^\top k_{t,\mathrm{sig}} + (R_t^\top q_s)^\top b_k.$$

This study ships the complete three-stage preregistered sequence (`S220`–`S222`), preserving both the positive rescues and the honest per-channel falsification, together with their frozen `PREREGISTRATION.md`, `paired_outcomes.json`, `STAGE1_VERDICT.json`, `STAGE1_REPORT.md`, and stdlib-only offline `--check` verifiers.

## Summary of Frozen Live-GPU Results (`Qwen/Qwen2.5-1.5B-Instruct` BF16 & `SiliQwen 2.0` `4.7304 bpw`)

| Track | Configuration | Exact Bitwidth | Compression | `WT2 PPL (L=2048)` | `Passkey (N=40)` | `L0 K_sig SQNR` | `SiliQwen 2.0` Full Stack | Decision |
|---|---|---:|---:|---:|---:|---:|---|---|
| Baseline | `bf16_kv` | `16.0000 bpw` | `1.00×` | `10.303` | `40/40 (100.0%)` | `--` | `PPL 10.707`, `40/40` | Reference |
| Collapse | `s219_had163_raw` (no `k_bias` sep) | `2.0625 bpw` | `7.76×` | `21,926.249` | `0/40 (0.0%)` | `-27.04 dB` | `--` | Collapse baseline |
| **`S220`** | `had163_kbias_sink4` (`0-bpw k_bias` + `sink=4` + `Had.16.3 * D * H_16`) | `17119/8192 = 2.0897 bpw` | `7.66×` | **`14.242`** (`99.98%` collapse cut) | **`37/40 (92.5%)`** | **`+8.73 dB`** | `PPL 15.345`, **`40/40 (100.0%)`**, `3.560 GiB` | `PARTIAL_UNLOCK` (`KG-1,3,4 PASS`, `KG-2 FAIL`) |
| **`S221`** | `perch_unrot_k_had163_v_sink4` (Per-channel 2b `K` without mean centering) | `2.0937 bpw` (WT2) / `2.1308` (live) | `7.64×` | `15.890` (`Had.16.3` seq: `16.372`) | `18/40 (45.0%)` (`Had.16.3`: `72.5%`) | `+8.19 dB` (`+10.30 dB` pooled) | `PPL 17.161`, `14/40 (35.0%)`, `3.558 GiB` | **`FALSIFIED`** (honest negative; `Had.16.3` beats `H_16` by `+29.98 dB` on Walsh-16 stress) |
| **`S222`** | `primary_k3v2_had163_kbias` (`3b K / 2b V`, `sink=0` zero residual) | `41/16 = 2.5625 bpw` | `6.24×` | **`12.251`** (`Sylvester RHT: 11.819`) | **`40/40 (100.0%)`** | **`+13.35 dB`** | `PPL 12.955`, **`40/40 (100.0%)`**, `3.560 GiB` | `PARTIAL_UNLOCK` (`KG-4 PASS`; missed strict `<= 11.40` PPL target); Cure A mean-centered `2b K` lifts Passkey `45% -> 82.5%` (`PPL 13.267`) |

## Honest Scope and Telemetry Disclosure

- **Offline CPU Verification (`verify_s220_s222_offline.py`):** Runs in pure Python stdlib (`CUDA_VISIBLE_DEVICES=""`, zero GPU/PyTorch required, zero weights committed, `WEIGHTS=0`). Re-verifies exact-$\mathbb{Q}$ Linear-RoPE linearity, exact rational bitwidth fractions (`17119/8192`, `41/16`), `PREREGISTRATION.md` and `paired_outcomes.json` SHA-256 digests, `Had.16.3` / `128D` integer orthogonality, exact McNemar and 10,000-permutation kill-gate re-derivations, `STAGE1_REPORT.md` byte parity, and AST/text hygiene across all three tracks.
- **Immutable Prior Live-GPU Measurements:** The `WT2`, `Passkey`, `ARC-Challenge`, per-layer `L0..L27` SQNR, VRAM (`3.560–3.655 GiB`), and NVML telemetry figures inside `paired_outcomes.json` and `STAGE1_VERDICT.json` are immutable records of the original single-GPU RTX 3080 Laptop runs (`2026-11-29`). NVML energy figures are explicitly tagged `UNCONTROLLED_LAPTOP_NOT_CLAIMED` — energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). No new GPU run is claimed in this offline packaging commit.

## Replay

```bash
python3 -I -B studies/kv-ropebias-had16-s220-s222/verify_s220_s222_offline.py
python3 -I -O -B studies/kv-ropebias-had16-s220-s222/verify_s220_s222_offline.py
python3 -I -B -W error studies/kv-ropebias-had16-s220-s222/verify_s220_s222_offline.py
```
