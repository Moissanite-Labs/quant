# Wilkinson Tube Unification and `TubeGuard` Audit

Low-bit quantisation inflates numerical perturbation error by fifteen orders of magnitude relative to IEEE-754 binary64 ($\varepsilon_{\mathrm{mach}} = 2^{-53} \to \varepsilon_{\mathrm{quant}} \approx 0.125\text{–}0.5$), turning microscopic discriminant sign-flip cliffs into macroscopic boundaries inside every quantised transformer: calibration Hessian factorisation (`PC-WSC`), sparse MoE top-$k$ expert routing, autoregressive logit argmax selection, and `NVFP4` block-16 microscaling.

This study pairs zero-float exact-$\mathbb{Q}$ verification of every closed-form bound and structural obstruction (`W1`–`W6`) with pre-registered live GPU experiments on `ahrazzle/SiliGoedel-V3.2` (2.125 bpw), `PrincetonPLI/Goedel-Prover-V3` (8B), and `Qwen/Qwen4-35B-A3B` (35B MoE, 256 experts, top-8), plus a standalone Blackwell `sm_120` fused `MC-FWHT` + `NVFP4` CUDA/PTX benchmark harness. Full cross-domain derivation from electrical power-grid and Kuramoto stability cliffs to quantised neural networks lives in [`docs/WILKINSON_TUBE_ELECTRICAL_TO_NN.md`](../../docs/WILKINSON_TUBE_ELECTRICAL_TO_NN.md).

## Contents

| Path | Purpose |
| :--- | :--- |
| `verify_wilkinson_tubeguard.py` | Pure-stdlib exact-$\mathbb{Q}$ (`fractions.Fraction`, `math.isqrt`, zero bare `assert`s) verifier for all closed-form theorems, rational witnesses `W1`–`W6`, Holm-Bonferroni monotonicity, NVML receipt completeness, and `SHA256SUMS` integrity. |
| `test_mutations.py` | 10-mutant adversarial test suite (`10/10` killed across `-I -B`, `-I -O -B`, and `-I -B -W error`). |
| `scripts/run_tubeguard_1a_siligoedel.py` | Live GPU evaluation script for Study 1A (`PC-WSC` per-layer damping, `NVFP4` naive vs un-centered `FWHT` vs `MC-FWHT`, live `SiliGoedel-V3.2` `TubeGuard`, Tier-1 vs Tier-2 split, and `H5` false-safe audit). |
| `scripts/run_tubeguard_1b_qwen4_moe.py` | Live GPU evaluation script for Study 1B (`Qwen/Qwen4-35B-A3B` 40-layer MoE router top-$k$ cliff across 4 quantisation schemes × quantized vs FP16 routers, norm-stratified L2 jump shock, and live causal forward-hook `Router-TubeGuard`). |
| `receipts/tubeguard_1a_siligoedel_receipt.json` | Full A100-SXM4-80GB empirical receipt with 10 Hz NVML power/energy telemetry. |
| `receipts/tubeguard_1b_qwen4_moe_receipt.json` | Full H200-141GB empirical receipt with 10 Hz NVML power/energy telemetry. |
| `brev_sm120_bench/` | Blackwell `sm_120` fused 16-lane sub-warp register-only `MC-FWHT` + `NVFP4` (`cvt.rn.satfinite.e2m1x2.f32`) CUDA kernel, pure-Python E4M3FN/E2M1 golden reference, and `cuobjdump`/`ncu` profiling script. |
| `SHA256SUMS` | Content integrity manifest verified in CI. |

## Quick CPU Verification (Zero GPU Required)

```bash
STUDY=studies/wilkinson-tubeguard-unification
python3 -I -B "$STUDY/verify_wilkinson_tubeguard.py" --receipts-dir "$STUDY/receipts" --json
python3 -I -O -B "$STUDY/verify_wilkinson_tubeguard.py" --receipts-dir "$STUDY/receipts"
python3 -I -B -W error "$STUDY/verify_wilkinson_tubeguard.py" --receipts-dir "$STUDY/receipts"
python3 -I -B "$STUDY/test_mutations.py"
python3 -I -B "$STUDY/brev_sm120_bench/golden_cpu_ref.py"
(cd "$STUDY" && sha256sum -c SHA256SUMS)
```

## Pre-Registered Hypotheses and Honest Verdicts

Every escalation policy below scores tokens strictly from **inference-observable quantised outputs** (never peeking at BF16 reference logits), with matched nulls and Holm-Bonferroni FWER control ($\alpha = 0.05$).

| Hypothesis | Target & Model | Pre-Registered Kill Gate | Live Result | Honest Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **H1** (`PC-WSC` $a_\ell^*$) | 64-layer `Goedel-Prover-V3` calibration Hessians (16 layers 3-bit LDL) | Beat fixed $a \in \{0.01, 0.15\}$ and 5-seed layer-permuted null on hMSE with `0` Cholesky failures | Layer 0 hits $\kappa = 8.12\times 10^{20}$ and **fails FP64 & FP32 Cholesky at $a=0$**; $a_0^* = 0.0824$ beats $a=0.15$ by `-12.1%` on Layer 0 and cuts raw Frobenius MSE by `41%` on well-conditioned layers, **but over-damps global mean hMSE** (`3.151e-6` vs `3.055e-6` at $0.15$, Holm $p=0.080$; `a=0.01` wins at `2.772e-6`) | **FALSIFIED** on global mean hMSE (**SUPPORTED** on `a=0` Cholesky cliff) |
| **H2** (`TubeGuard` Logit-Margin) | Live 2.125 bpw `SiliGoedel-V3.2` + 3 `NVFP4` arms (`8,192` held-out Lean 4 tokens) | AUROC `>= 0.85` (kill `< 0.75`) and `TG-10% − Rand-10% >= +25 pp` (matching/beating Entropy-10%) | **Live `SiliGoedel-V3.2`:** AUROC `0.9214` `[0.9137, 0.9292]`, `TG-10% = 58.11%` (**`+48.03 pp`** vs Random, Holm $p = 1.21\times 10^{-65}$; **`+21.03 pp`** vs Entropy, Holm $p = 4.13\times 10^{-14}$), 64-tok survival **19.9×** (`0.63% → 12.59%`). **`NVFP4` arms:** AUROC `0.9414–0.9459`, `TG-10% − Rand-10% = +58.31` to `+59.83 pp` (Holm $p \le 3.40\times 10^{-63}$; `+56.65 pp`, raw $p = 5.08\times 10^{-69}$ for un-centered `FWHT`). Tier-1 FP16 `lm_head` alone fixes `31.8%` of caught flips (`60.0%` @ `1%`) | **SUPPORTED** |
| **H3** (`Qwen4-35B-A3B` MoE Router Cliff) | 40-layer `Qwen/Qwen4-35B-A3B` (`327,680` MoE routing events) | Router margin AUROC `>= 0.80`, norm-stratified L2 jump `>= 1.5×`, live causal `Router-TubeGuard-5%` beats Random-5% | Norm-stratified L2 jump clears `>= 1.5×` on all 4-bit & FP16-router arms (**`1.70×–2.07×`** pooled, **`2.62×–3.90×`** for `3+` swaps, **9/9 strata `> 1`**, Holm $p = 0.0025$); keeping all 40 FP16 routers (`41.94 MB`) cuts flips `14–19 pp` and INT3/4 PPL `0.04–0.06`. However, `54.5%–76.9%` of all routing events (`75.7%–80.7%` of all flips) still flip under exact FP16 routers due to upstream $\delta h$ drift, capping router-margin AUROC at `0.66–0.68` (vs entropy `0.45–0.52`) and limiting live 5% local gate recomputation (`70.19%→69.32%` vs `Rand-5%` `69.57%`). Bonus: `nvfp4_mcfwht` cuts `92%` of BF16→NVFP4 PPL loss (`2.9224→2.8842` vs BF16 `2.8809`) | **PARTIAL** (L2 shock & FP16-router **SUPPORTED**; 5% local gate **CAPPED**) |
| **H4** (`NVFP4` Block-16 `MC-FWHT`) | 64-layer `Goedel-Prover-V3` (8B dense) & 40-layer `Qwen4-35B-A3B` (35B MoE) | Lower $\Phi_{16}$, lower MSE, and lower end-to-end flips/NLL than naive and un-centered `NVFP4` | **8B dense:** Weight MSE drops `-6.23%` overall (`-23.2%` in top `\|μ_b\|` decile vs un-centered `FWHT`, which worsens naive MSE `+1.67%` and flips `5.65% → 5.97%` via Walsh-DC re-spike); `MC-FWHT` restores flips (`5.66%`) and boosts `TubeGuard` AUROC (`0.9459`), but weight-only PPL (`2.8987`) does not beat naive (`2.8711`). **35B MoE (`10,240` sparse experts):** `MC-FWHT` erases **`92.0%`** of the BF16→NVFP4 PPL loss (`2.9224 → 2.8842` vs BF16 `2.8809`) and cuts both router flips (`70.2% → 68.5%`) and output flips (`6.82% → 6.20%`) | **PARTIAL** (dense 8B) / **STRONG WIN** (35B MoE) |
| **H5** (Upstream-Drift False-Safe Rate) | Output-head blindspot on dense 8B and sparse 35B MoE | Quantify flips occurring above median quantised margin | **Dense 8B (`SiliGoedel-V3.2`):** `3/623` (`0.48%`, 95% CI `[0.16%, 1.41%]`); `0/2,460` (`0.00%`) above margin `5.625`. **MoE 35B (`Qwen4-35B-A3B`):** `0.00%–0.42%` at 4-bit (`nvfp4`/`int4`), tripling to **`1.30%–1.34%`** (`2.8×` dense 8B) under 3-bit routing saturation (`int3_g64`, `77–95%` router flips) | **CONFIRMED** (nonzero & scales with MoE churn) |

## NVML Power and Energy Telemetry

All GPU runs record 10 Hz hardware board power via `nvidia-ml-py` (`nvmlDeviceGetPowerUsage`, trapezoidal integration). Board-level GPU energy excludes host CPU, DRAM, NIC, storage, and datacenter PUE overhead.

| Study | GPU | Wall Time | `nvml_avg_power_w` | `energy_wh_run` | `energy_j_per_tok` | `energy_tok_per_j` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Study 1A** (`SiliGoedel-V3.2` + `Goedel-Prover-V3`) | NVIDIA A100-SXM4-80GB | `353.2 s` | `155.056 W` | `15.1995 Wh` | `0.017349 J/tok` | `57.6393 tok/J` |
| **Study 1B** (`Qwen/Qwen4-35B-A3B`) | NVIDIA H200-141GB | `617.4 s` | `127.873 W` | `21.9285 Wh` | `0.507187 J/tok` | `1.9717 tok/J` |

## Blackwell `sm_120` Fused `MC-FWHT` + `NVFP4` Benchmark

On an `sm_120` / `sm_120a` host with CUDA 12.8+ and Nsight Compute (`ncu`), run:

```bash
bash studies/wilkinson-tubeguard-unification/brev_sm120_bench/run_brev_sm120_bench.sh
```

This compiles `nvfp4_mcfwht_sm120.cu` (`-arch=sm_120a`), checks `cuobjdump --dump-sass` for native E2M1 conversion and `0` local-memory spills, runs the CPU golden bit-exact cross-check (`golden_cpu_ref.py`), benchmarks naive vs un-centered `FWHT` vs fused register-only `MC-FWHT` on `16384 × 4096` tensors with NVML telemetry, and runs `ncu` to confirm zero shared-memory loads/stores during the 16-lane butterfly.
