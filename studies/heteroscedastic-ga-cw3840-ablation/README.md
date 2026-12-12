# Heteroscedastic `[H_8, D] != 0` Commutator Fix, Top-2% G&A KV Allocator, and `CW(3840, 100)` Regime Study

Rotating weights before applying heteroscedastic column importances breaks the weighted quantization objective because diagonal scaling $D = \operatorname{diag}(d_0, \dots, d_{c-1})$ does not commute with the order-8 Walsh–Hadamard transform $H_8$. This study pairs the live fix in `experiments/model-output-gemma-ball-2026-11-23/run.py` (`group_ball_round`) with exact-$\mathbb{Q}$ CPU ablations and a live NVIDIA H200 evaluation on Gemma-3 12B (`unsloth/gemma-3-12b-it`, BF16, 48 layers, $d_{\mathrm{model}} = 3840$, $d_{\mathrm{ffn}} = 15360$, 384 KV heads, $d_{\mathrm{head}} = 256$).

## Components

1. **Heteroscedastic commutator fix (`experiments/model-output-gemma-ball-2026-11-23/run.py`, `test_commutator_fix.py`, `commutator_core.py`):**
   - `group_ball_round(..., colscale=D, hadamard=True)` previously applied `(W H_8) D` before ball rounding and inverted `D^{-1}` before the inverse `H_8`, minimizing $\|(W - \hat W)(H_8 D H_8)\|_F^2$ instead of $\|(W - \hat W) D\|_F^2$.
   - Scaling before rotation—`(W D) H_8` forward, `(Y_{\mathrm{rot}} H_8) D^{-1}` inverse—preserves the exact isometric weighted Frobenius objective $\|(W - \hat W) D H_8\|_F^2 = \|(W - \hat W) D\|_F^2$ while keeping unweighted `HBG` and isotropic $D = c I$ invariant.
   - Reproduces the machine-checked exact-$\mathbb{Q}$ witnesses from `Foundation-0/math0#82` (`HeteroscedasticCommutator.lean`): $Q_4 = \frac{1}{2}H_4$ Pythagorean variance migration $\|\operatorname{offdiag}(Q_4 D Q_4^\top)\|_F^2 = \sum (d_i - \bar d)^2 = 27651/4$ at $D = \operatorname{diag}(100, 10, 2, 1)$ ($\bar d = 113/4$), exact rational $O(2)$ Cayley retraction $(15/17, -8/17)$ / $(8/17, 15/17)$, and $H_8$ witness $D = \operatorname{diag}(8, 1, \dots, 1)$ where $\|e_0^\top D Q_8\|^2 = 64$ vs legacy $\|e_0^\top Q_8 D\|^2 = 71/8$ (`512/71` loud-column under-weighting).

2. **Top-$\le 2\%$ Gather-and-Aggregate head protection & `0-bpw` linear-RoPE `k_bias` allocator (`ga_budget_allocator.py`):**
   - Exact-$\mathbb{Q}$ (`fractions.Fraction`) mixed-precision allocator protecting at most $\lfloor \frac{1}{50} H \rfloor$ delimiter-aggregation heads (`arXiv:2504.18574`) at `16 bpw` alongside `0-bpw` linear-RoPE `k_bias` quantized KV heads:
     - 2-bit sink-4 (`20897/10000` 4-decimal -> `1183953/500000 = 2.367906 bpw`; exact byte-level `L=2048, d_head=128, sink=4` `17119/8192` -> `969903/409600 = 2.367927 bpw`, `6.7570×` vs BF16; realized `7/384 = 1.8229%` on Gemma-3 12B -> `7371367/3145728 = 2.343294 bpw`).
     - Asymmetric `3b K / 2b V` (`K3V2`, `41/16 = 2.5625 bpw`) -> `453/160 = 2.83125 bpw` (`5.6512×` vs BF16; realized `7/384` -> `17249/6144 = 2.807454 bpw`).
   - Verifies exact hybrid exponential–linear `k_bias` log-mass gauge correction ($+q^\top b_k$ on $\log Z_{\mathrm{exp}}$, `0` error vs `5376/8023` naive-centering corruption, `Foundation-0/math0#82` `KeyBiasGauge.lean`) and the rotary $SO(2)$ linear-branch negative inner-product obstruction (`-394/125 < 0`).

3. **`CW(3840, 100)` vs `I_15 (x) H_256` global-vs-local regime benchmark (`cw3840_transform.py`, `data/pairs_120_100.json`, `bench_gemma3_12b_cloud.py`, `run_gemma3_12b_modal.py`):**
   - Bundles the Apache-2.0 `16 × 11 = 176` verified `(B_i, C_j)` pairs (`Generalised-Superintelligence/Circulant-Weighing-Matrices`, `GSI-R-0023`) lifting to proper circulant weighing matrices `CW(120r, 100)` for all $r \ge 2$ (`r = 32` gives $d = 3840$, `r = 128` gives $d = 15360$, matching Gemma-3 12B natively without padding; $r = 1$ collapses with `6` non-ternary entries).
   - Maps both sides of the regime boundary on CPU (`ablation_results.json`) and on live NVIDIA H200 Gemma-3 12B (`gemma3_12b_h200_results.json`).

## Live NVIDIA H200 Results on Gemma-3 12B (`gemma3_12b_h200_results.json`)

Running all three parts on `unsloth/gemma-3-12b-it` BF16 (`907.6 s` GPU wall time, `28.68 GiB` peak VRAM, `1,135,825` eval tokens, NVML `191.41 W` mean / `609.13 W` peak / `48.24 Wh` run total) sharpened every synthetic prediction into an empirical boundary:

- **`CW(3840, 100)` vs `I_15 (x) H_256` splits cleanly between weights and activations.** On all 240 `d = 3840` weight matrices, `CW(3840, 100)` matches `I_15 (x) H_256` within `0.015 dB` per layer and edges it out end-to-end on WikiText-2 (`BF16 PPL = 11.6357`): `W4-row` KL `0.2127` vs `0.2276` (`PPL 12.2878` vs `12.8097`), `W3-g128` KL `0.4673` vs `0.4851` (`PPL 12.7545` vs `12.9659`), and `W4-g128` KL `0.1289` vs `0.1252`. On real `d = 3840` activations across all 96 layer sites, however, Gemma-3 12B exhibits isolated massive single-channel spikes (up to `3,550×` mean channel energy, mean unrotated crest `24.91`). Although `CW(3840, 100)` flattens cross-block group-128 RMS balance (`1.165` vs `2.008`), `I_15 (x) H_256` wins activation SQNR by `+4.86 dB` (`g128`, `96/96` sites) and `+2.21 dB` (`row`, `94/96` sites) and cuts downstream KL by `2.16×–3.48×` (`W16A4-g128` KL `0.0852` vs `0.2966`; `W4A4-g128` KL `0.1907` vs `0.4125`), directly confirming the `1/256` vs `1/100` isolated-spike peak bound.
- **`0-bpw` linear-RoPE `k_bias` does the heavy lifting on Gemma-3 12B KV caches; Top-2% `G&A` protection improves KL over random-2% yet misses the aggressive `<= 0.019999` KL gate.** Even with `attention_bias = false` and `k_norm`, pre-RoPE keys carry a large calibration static bias (mean norm `25.57`, max `152.66`), and 14/14 top calibration `G&A` heads fall in Gemma-3's 8 global full-attention layers. Separating `0-bpw k_bias` + 4-token sink cuts raw 2-bit WikiText-2 KL by `55.5%` (`0.4804 -> 0.2136`) and lifts 40-trial multi-record NIAH (`20` medium `L ~ 750` + `20` long `L ~ 1,600` past the `1024` sliding window; BF16 `39/40 = 97.5%`) from `35/40 (87.5%)` to `40/40 (100.0%)`. Protecting the top `7/384 (1.8229%)` `G&A` heads in `K3V2` (`2.8075 bpw`) reduces WikiText-2 KL by `4.34%` (`0.1577 -> 0.1508`, beating matched `Random-2%` `0.1587`) and NIAH first-answer KL by `13.34%` (`0.1896 -> 0.1643`), but uniform `K3V2` already saturates NIAH at `40/40` and 2-bit Values across the remaining 377 heads keep WikiText-2 KL well above `0.019999` (uniform `K3V3` at `3.0625 bpw` reaches `0.1113`).
- **Isometric `(W D) H_8` beats legacy `(W H_8) D` by `+34.75 / +40.04 dB`, while undamped `kappa(D) = 6.17M` reveals why `imatrix` damping is mandatory at `g = 128`.** Across 32 real Gemma-3 12B matrices (`mean kappa(D) = 742,071`), `(W D) H_8` beats legacy `(W H_8) D` by `+40.04 dB` (`3b g8`: `25.10` vs `-14.94 dB`, beating unscaled `H_8` `23.58 dB`) and `+34.75 dB` (`4b g128`: `22.73` vs `-12.02 dB`). Symmetric Strang `(W D^{1/2}) H_8 D^{1/2}` trails isometric on both WikiText-2 ID (`-9.30 / -5.63 dB`) and natural MBPP+GSM8K OOD (`-8.15 / -4.99 dB`), yet beats isometric by `+0.44 / +1.13 dB` under adversarial intra-block channel shift. End-to-end across all 336 linears at `4b g128`, raw undamped `D` maintains strict ordering—legacy `KL 33.03` vs Strang `19.16` vs isometric `1.6443`—yet all three lag unscaled `H_8` (`0.1850`) because `1/d_min` explodes when 16 `H_8` blocks share one `g = 128` scale, establishing empirically why bounded/damped `colscale` is essential outside matched `g = 8` blocks.

*NVML disclaimer: Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

## Attribution

- `data/pairs_120_100.json` (`sha256: aef9459d34221ecf5dcfa770fd1638c0a43cf45bdfd80a2d8db4278a083760ad`) is redistributed under Apache-2.0 from `Generalised-Superintelligence/Circulant-Weighing-Matrices` (`checks/gsi-r-0023/data/pairs_120_100.json`).

## Replay

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
python3 -I -B experiments/model-output-gemma-ball-2026-11-23/test_commutator_fix.py -v
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/verify_exact_q_oracle.py
python3 -I -O -B studies/heteroscedastic-ga-cw3840-ablation/verify_exact_q_oracle.py
python3 -I -B -W error studies/heteroscedastic-ga-cw3840-ablation/verify_exact_q_oracle.py
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/run_cpu_ablations.py --check
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/bench_gemma3_12b_cloud.py --dry-run
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/run_gemma3_12b_modal.py --cpu-selftest
```
