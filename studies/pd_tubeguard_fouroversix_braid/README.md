# Adaptive 4/6 NVFP4 × Mean-Centred FWHT-16 and Precision-Disaggregated TubeGuard Serving

Two questions sit underneath low-bit MoE deployment once NVFP4 block quantisation and prefill/decode disaggregation leave toy benchmarks. First, do two orthogonal NVFP4 block-scale mechanisms—adaptive `4/6` block scaling from [`mit-han-lab/fouroversix`](https://github.com/mit-han-lab/fouroversix) (`arXiv:2512.02010`) and mean-centred 16-point Walsh–Hadamard rotation (`MC-FWHT_16`) with a 1-bit per-block bypass gate—compound multiplicatively, or does Hadamard peak equalisation erase the sub-peak spacing that `4/6` relies on? Second, when [`mit-han-lab/EvolvingInfra`](https://github.com/mit-han-lab/EvolvingInfra)'s (`arXiv:2611.12304`) symmetric FP8 prefill/decode architecture meets a precision-disaggregated three-pool topology—FP8 prefill (`P_FP8`), NVFP4 `MC-FWHT` decode (`D_NVFP4`), and a dedicated FP8 escalation pool (`E_TubeEsc`) fed by Wilkinson-tube top-2 logit margin screening over the same shared-L2 RDMA KV fabric—where does strict-SLO goodput genuinely clear a `1.35×` margin, and where do escalation rate, weight asymmetry, and prefill Amdahl walls kill the gain?

Both questions are answered here with bit-exact ISO C11 (`-O2` and ASan/UBSan) against an independent pure-Python IEEE-754 float32 reference (`0` mismatches across `256` blocks × `12` arms), a `22`-mutant strict non-vacuous test suite (`0` bare `assert`s, byte-identical across `-I -B`, `-I -O -B`, and `-I -B -W error`), and a deterministic discrete-event + analytical bottleneck simulator grounded in measured H200 and Blackwell `sm_120a` telemetry. Nothing in this directory claims live multi-node GPU cluster measurements for Leg 2 or end-to-end transformer perplexity sweeps beyond the measured `Qwen/Qwen4-35B-A3B` and dense-8B anchors already logged in this repository; both legs report exact scope and falsification boundaries alongside every positive result.

---

## Leg 1 — Adaptive 4/6 NVFP4 × Gated `MC-FWHT_16` Factorial Study

### Exact Operator Definitions

Standard NVFP4 quantises each 16-element block with signed `E2M1` levels $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$ (round-to-nearest-even at midpoints) and an unsigned `E4M3FN` block scale (`0x7E` max = `448.0`, `0x7F` NaN forbidden) scaled by a tensor-wide float32 factor $g$.

- **Adaptive `4/6` (`mit-han-lab/fouroversix`, `arXiv:2512.02010`):** Caps the `max=6` candidate scale headroom at `256.0` (rather than `448.0`) so that the `max=4` candidate scale $s_4 = 1.5\,s_6 \le 384.0$ never clips in `E4M3FN`. For each 16-element block, both candidates are evaluated and the lower block SSE wins (`sse4 < sse6`). Crucially, `4/6` requires **zero extra metadata bits** (`4.5000 bpw` identical to plain NVFP4) because the choice between `max=4` and `max=6` is encoded directly in the stored `E4M3FN` block scale.
- **Mean-Centred FWHT-16 (`MC-FWHT_16`) & Division-Free 1-Bit Crest Gate:** Subtracts the block mean $\mu = \frac{1}{16}\sum_i x_i$, applies the normalised 16-point Walsh–Hadamard involution $H_{16}$ ($H_{16}^2 = I_{16}$, factor $1/4$), and zeroes the DC bin $h_0 = 0$. The division-free 1-bit crest gate (`silikernels` PR `#33`) bypasses rotation when both $2\,c_{\max}^2 > \sum_i c_i^2$ (sharp zero-centred spike) and $48\,\mu^2 < \sum_i c_i^2$ (small DC component relative to variance), costing `1` metadata bit per 16 elements (`0.0625 bpw`) plus the stored block mean (`+2.0 bpw` in FP32 or `+1.0 bpw` in binary16).
- **Exact Register-Local 1-Bit Loss Gate (`exact_1bit_loss_mcfwht16` & `braid_joint_1bit_mse_x_4_6`):** Any permutation-invariant gate (crest factor, kurtosis, $\ell_p$ norms) is provably blind to coordinate permutations of the same multiset, even when one ordering aligns with Walsh basis functions and another does not. Replacing the crest heuristic with a direct register-local block-MSE comparison $\mathbf{1}[\mathrm{SSE}_{\mathrm{MC\text{-}FWHT}} > \mathrm{SSE}_{\mathrm{raw}}]$ achieves zero gate regret at the identical `0.0625 bpw` gate bit, and braiding that exact 1-bit switch with `4/6` (`braid_joint_1bit_mse_x_4_6`) chooses the best of four candidates—`{raw×6, raw×4, MC-FWHT×6, MC-FWHT×4}`—while still emitting only `1` domain bit plus the `E4M3FN` scale.

### 8-Regime Results (`65,536` Blocks = `1,048,576` Elements/Regime)

Each regime evaluates `4,096` vectors of dimension `256` (`65,536` blocks) on held-out seeds with `10,000`-resample paired bootstrap and Holm–Bonferroni correction across all `m = 64` regime×comparison tests (`rec_rel_l2`, `proj_rel_l2`, and `16`-class linear-projection `argmax_flip_rate`). Let the interaction ratio be
$$\rho = \frac{\mathrm{relL2}(\text{braid})}{\mathrm{relL2}(\text{gate}) \cdot \mathrm{relL2}(4/6) / \mathrm{relL2}(\text{plain})}.$$
Values $\rho < 1$ indicate super-multiplicative synergy; $\rho > 1$ while beating both parents indicates constructive sub-multiplicative stacking; exceeding either parent indicates destructive interference.

| Regime | `plain` (`4.50`) | `4/6` (`4.50`) | `MC-FWHT` (`6.50`) | `MC×4/6` (`6.50`) | `Crest` (`6.56`) | `Crest×4/6` (`6.56` / `5.56` fp16-$\mu$) | `Exact1b` (`6.56`) | `Joint1b×4/6` (`6.56`) | `Null1b` (`6.56`, 3-seed) | $\rho_{\text{crest}\times 4/6}$ & Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gaussian_zero_mean` | `0.0951` | `0.0870` | `0.0913` | `0.0831` | `0.0912` | `0.0832` (`0.0832`) | `0.0826` | **`0.0771`** | `0.0914` | `0.9975` **Super-multiplicative** |
| `laplace_heavy_tail` | `0.0926` | `0.0872` | `0.0922` | `0.0834` | `0.0909` | `0.0838` (`0.0838`) | `0.0819` | **`0.0772`** | `0.0924` | `0.9793` **Super-multiplicative** |
| `student_t3_outliers` | `0.0910` | `0.0873` | `0.0947` | `0.0836` | `0.0901` | `0.0852` (`0.0852`) | `0.0825` | **`0.0778`** | `0.0940` | `0.9853` **Super-multiplicative** |
| `realistic_llm_dc_shifted` | `0.1016` | `0.0866` | `0.0471` | `0.0413` | `0.0458` | `0.0417` (`0.0417`) | `0.0443` | **`0.0402`** | `0.0546` | `1.0674` Constructive stacking |
| `bimodal_dc_cliff` | `0.1088` | `0.0878` | `0.0137` | **`0.0125`** | `0.0137` | **`0.0125`** (`0.0125`) | `0.0137` | **`0.0125`** | `0.0137` | `1.1300` Constructive stacking |
| `attention_sink_1sparse` | `0.0707` | `0.0690` | `0.1104` | `0.0806` | `0.0707` | `0.0690` (`0.0690`) | `0.0703` | **`0.0658`** | `0.0707` | `1.0000` Exact tie recovery (`MC×4/6` **destructively interferes**: `+16.8%` vs `4/6`) |
| `mixed_transformer_layer_50_50` | `0.1024` | `0.0842` | `0.0513` | `0.0380` | `0.0342` | `0.0331` (`0.0331`) | `0.0341` | **`0.0317`** | `0.0806` | `1.1770` Constructive stacking |
| `qwen4_moe_router_narrow_margin` | `0.0972` | `0.0874` | `0.0508` | `0.0457` | `0.0503` | `0.0460` (`0.0460`) | `0.0485` | **`0.0445`** | `0.0544` | `1.0171` Constructive stacking |

Key structural findings from `receipts/leg1_fouroversix_mcfwht_braid.json` and `receipts/leg1_bitexact_parity.json`:

1. **Hadamard peak spreading lifts `4/6` into its sweet spot rather than killing it.** On heavy-tailed blocks (`laplace_heavy_tail`, `student_t3_outliers`), a lone outlier forces `4/6` back onto `max=6` (`frac_select_4` drops to `33.8%` and `30.9%`). Rotating with `MC-FWHT_16` redistributes outlier energy into Gaussian-like coordinates, raising `4/6` activation to `41.1%` (Laplace) and `38.1%` (Student-$t_3$) and yielding super-multiplicative gains ($\rho = 0.9793$ and $0.9853$, Holm-adjusted $p = 0.01280$).
2. **Honest destructive interference on 1-sparse attention sinks, repaired cleanly by gating.** Un-gated `braid_mcfwht16_x_4_6` degrades `attention_sink_1sparse` from `0.0690` (`4/6`) to `0.0806` (`+16.8%` worse; un-gated `mcfwht16_nvfp4` hits `0.1104`). The division-free crest gate detects `100.0%` of 1-sparse sinks (`frac_bypass = 1.000`), recovering an exact bit-for-bit tie with `4/6` (`0.0690`), while `braid_joint_1bit_mse_x_4_6` pushes further down to `0.0658` (`-4.6%` below `4/6`, Holm $p = 0.01280$, `proj_rel_l2 = 0.0655`).
3. **Equal-multiset Walsh permutation blindness verified bit-exactly.** On the equal-multiset pair `(x_walsh, x_perm)` (identical sorted values, opposite Walsh concentration), `crest_gate_bypass` outputs `[0, 0]` (provably blind, combined SSE `3.1851`). At the identical `0.0625 bpw` gate bit, `exact_1bit_loss_mcfwht16` separates them `[0, 1]` with `6.0×` lower SSE (`0.5315`), and `braid_joint_1bit_mse_x_4_6` reaches `0.2811` (`11.3×` lower SSE). Across the 8 full regimes, `braid_joint_1bit_mse_x_4_6` strictly dominates `exact_1bit_loss_mcfwht16` on all `8/8` regimes ($p_{\text{Holm}} = 0.01280$) and beats `braid_adaptive_crest_x_4_6` on `7/8` regimes ($p_{\text{Holm}} = 0.01280$, tying on `bimodal_dc_cliff` where every block rotates).
4. **Honest `bpw` Pareto frontier and downstream flip rates.** At iso-`4.5000 bpw` (no stored block mean $\mu$), `fouroversix_4_6` dominates uncentred `braid_fwht16_unc_x_4_6` across all DC-shifted, sparse, and mixed regimes (`0.0866` vs `0.0900` on `realistic_llm_dc_shifted`, `0.0878` vs `0.0936` on `bimodal_dc_cliff`, `0.0690` vs `0.0837` on `attention_sink_1sparse`). Once block mean $\mu$ is paid, storing $\mu$ in binary16 (`braid_adaptive_crest_x_4_6_fp16mu`, `5.5625 bpw`) matches FP32-$\mu$ (`6.5625 bpw`) to four decimal places across all `8/8` regimes, cutting `argmax_flip_rate` from `0.0981` (`plain`) / `0.0847` (`4/6`) down to `0.0417` (`Crest×4/6`) and `0.0405` (`Joint1b×4/6`) on `realistic_llm_dc_shifted`, and from `0.0928` (`plain`) / `0.0833` (`4/6`) down to `0.0291` / `0.0283` on `mixed_transformer_layer_50_50` (versus `0.0806` reconstruction error for the 3-seed matched-rate random null).

---

## Leg 2 — Three-Pool Precision-Disaggregated Serving (`P_FP8`, `D_NVFP4`, `E_TubeEsc`)

### Analytical Model and Measured Hardware Anchors

Leg 2 couples [`mit-han-lab/EvolvingInfra`](https://github.com/mit-han-lab/EvolvingInfra)'s (`arXiv:2611.12304`) 4-term NNLS prefill model, MoE coupon-collector decode latency
$$T_D(B) = d_0 + \frac{d_1}{\alpha_D}\!\left(1 - \left(1 - \frac{k}{E}\right)^{t_{\mathrm{fwd}} B}\right) + d_2(\mathrm{ctx})\,B,$$
and bottleneck equaliser $\max \min(\sum_{\mathcal{P}} \mu_P, \sum_{\mathcal{D}} \mu_D)$ with measured telemetry for `Qwen/Qwen4-35B-A3B` (`E = 256`, `k = 8`, `12` H200-class workers, `1,048,576`-token GQA FP8 KV budget at `40.96 KB/tok`, strict SLOs `TTFT <= 2.0 s`, `TPOT <= 40 ms`):

- **Measured NVFP4 `MC-FWHT` & Wilkinson-Tube Escalation Calibration (`siliquant` PR `#182`):** Binormal ROC fitted exactly to measured `Qwen4-35B-A3B` NVFP4 `MC-FWHT` (`AUROC = 0.937631`, base token flip rate `q0 = 0.062012`, `TG-10%` recall `0.649606`), with secondary validation against the dense-8B reference (`AUROC = 0.9214`, `q0 = 0.0761`, `TG-10%` recall `0.5811`, reproducing its exact `19.93×` 64-token survival multiplier).
- **Measured `sm_120a` Kernel Overhead (`silikernels` PR `#33`):** `k_tubeguard_top2_margin` costs `7.55 µs` at `B = 1` and `61.58 µs` at `B = 128` (`0.4254 µs/tok` slope), accounted explicitly on every `D_NVFP4` decode step alongside `0.5 ms` shared-L2 RDMA KV delta-sync on escalated tokens.
- **Why NVFP4 Amplifies Decode Capacity Beyond $\alpha_D$:** Because `T_D(B)` is concave in $B$ while the `40 ms` TPOT SLO cuts through the steep KV-linear tail, scaling down the expert weight term $d_1/\alpha_D$ at $\alpha_D = 1.75$ unlocks far more than `1.75×` SLO-feasible batch headroom (`B_slo_fp8 = 49` → `B_slo_nvfp4 = 94` on `steady_state_agentic`), yielding a `1.952×` per-worker decode throughput gain (`7.077` vs `3.625 req/s`) even after reserving `0.92 ms` of TPOT headroom for the `10%` escalation tax.

In the fluid continuum limit, three-pool speedup over symmetric FP8 P/D is
$$G(p_{\mathrm{esc}}) = \frac{\mu_P^{-1} + \mu_{D,\mathrm{FP8}}^{-1}}{\mu_P^{-1} + \mu_{D,\mathrm{NVFP4}}^{-1} + p_{\mathrm{esc}}\,\mu_{E,\mathrm{FP8}}^{-1}},$$
giving exact closed-form break-even ($G = 1$) and `1.35×` threshold ($G = 1.35$) escalation ceilings:
$$p^*_{\text{break-even}} = \mu_{E,\mathrm{FP8}}\!\left(\mu_{D,\mathrm{FP8}}^{-1} - \mu_{D,\mathrm{NVFP4}}^{-1}\right), \qquad p^*_{1.35\times} = \mu_{E,\mathrm{FP8}}\!\left(\frac{1}{1.35}(\mu_P^{-1} + \mu_{D,\mathrm{FP8}}^{-1}) - \mu_P^{-1} - \mu_{D,\mathrm{NVFP4}}^{-1}\right).$$

### Four-Architecture Comparison Across Three Workloads (`p_esc = 0.10`, `alpha_D = 1.75`, `kv_sync = 0.5 ms`)

| Workload Trace | `Static FP8` (`6P/6D`) | `EvolvingInfra Sym FP8` | `ThreePool (P_FP8 / D_NVFP4 / E_TubeEsc)` | `Null Random Esc (3-Pool, 5-seed)` | 3-Pool vs `EvolvingInfra` | 64-Tok Survival (`TG` vs `Null`) | `>=1.35×` Threshold Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `steady_state_agentic` | `6,381.3 tok/s` | `10,603.1 tok/s` (`2P/10D`) | **`14,788.2 tok/s`** (`2P/8D/2E`) | `14,788.2 tok/s` (`2P/8D/2E`) | **`1.3947×`** (`2.317×` vs Static) | `0.2451` vs `0.0256` (**`9.575×`**) | **`PASS`** |
| `bursty_agentic_phase_shift` | `4,759.6 tok/s` | `7,426.4 tok/s` (`6` switches) | `7,571.9 tok/s` (`4` switches, `3P/7D/2E`) | `7,571.9 tok/s` | `1.0196×` (`1.591×` vs Static) | `0.2451` vs `0.0256` (**`9.575×`**) | **`FAIL_OBSTRUCTION_BOUNDARY`** |
| `long_context_prefill_heavy` | `2,266.5 tok/s` | `2,319.3 tok/s` (`7P/5D`) | `2,313.9 tok/s` (`7P/4D/1E`) | `2,313.9 tok/s` | `0.9977×` (`1.021×` vs Static) | `0.2451` vs `0.0256` (**`9.575×`**) | **`FAIL_OBSTRUCTION_BOUNDARY`** |

The `Null_Random_Escalation_3Pool` baseline uses the exact same `3`-pool topology, worker count, RDMA traffic, and `10%` escalation budget, so its queueing goodput and latencies match `ThreePool_P_FP8_D_NVFP4_E_TubeEsc` bit-for-bit (`336.4 ms` p95 TTFT, `39.9 ms` p95 TPOT on `steady_state_agentic`), while its 5-seed empirical flip recall sits at `0.1020` (`64`-tok survival `0.0256`, per-seed `[0.0240, 0.0285, 0.0240, 0.0256, 0.0260]`) versus `TubeGuard`'s `0.6496` recall (`0.2451` survival, **`9.575×`** higher). Every bit of quality retention comes from the Wilkinson-tube top-2 margin signal rather than extra escalation compute.

### Three Honest Obstruction Boundaries (Where 3-Pool Loses Its Edge)

1. **Escalation Crossover ($p_{\mathrm{esc}}$ Sweep on `steady_state_agentic`):** Analytical thresholds predict $p^*_{1.35\times} = 0.205$ and $p^*_{\text{break-even}} = 0.498$ in the fluid limit; with discrete integer workers (`12` GPUs), the measured crossover arrives earlier as `E_TubeEsc` consumes decode GPUs:
   - `p_esc = 0.02` → `16,538.7 tok/s` (`1.560×`, `3P/8D/1E`, `TG` recall `0.141`) — **PASS**
   - `p_esc = 0.05` → `15,551.8 tok/s` (`1.467×`, `3P/8D/1E`, `TG` recall `0.364`) — **PASS**
   - `p_esc = 0.10` → `14,788.2 tok/s` (`1.395×`, `2P/8D/2E`, `TG` recall `0.650`) — **PASS**
   - `p_esc = 0.20` → `11,433.1 tok/s` (`1.078×`, `2P/7D/3E`, `TG` recall `0.916`) — **FAIL**
   - `p_esc = 0.30` → `8,994.5 tok/s` (`0.848×`, `2P/6D/4E`, `TG` recall `0.983`) — **FAIL (slower than symmetric FP8)**
   - `p_esc = 0.40` → `8,018.6 tok/s` (`0.756×`, `2P/6D/4E`, `TG` recall `0.997`) — **FAIL**
2. **Weight-Asymmetry Phase-Shift Obstruction (`bursty_agentic_phase_shift`):** When traffic swings sharply between prefill-burst and decode-heavy phases, symmetric `EvolvingInfra` flips FP8 workers freely across roles (`6` switches, `7,426.4 tok/s`, `1.56×` over static P/D) without reloading weights. In the three-pool system, `P_FP8` and `E_TubeEsc` can trade FP8 capacity (`4` switches), yet `D_NVFP4` workers cannot convert into FP8 prefill workers without paying a `12 s` weight reload (`7,571.9 tok/s`, only `1.0196×` over symmetric FP8—leaving decode slack idle at `27.2 ms` p95 TPOT while prefill hits `1,852 ms` p95 TTFT). Keeping a shared FP8 `P+E` pool helps in steady state (`1.562×` analytical vs `1.538×` dedicated), yet only eliminates the `P↔E` boundary, not the `D_NVFP4 ↔ P_FP8` weight asymmetry.
3. **Amdahl Prefill, Bandwidth, and KV-Sync Ceilings:**
   - **Prefill-bound regimes (`long_context_prefill_heavy`):** Even at zero escalation, the structural fluid ceiling is $G_{\max}(0) = 1.111\times < 1.35\times$ ($p^*_{1.35\times} = -0.357$ infeasible); discrete simulation lands at `0.9977×`.
   - **Decode bandwidth speedup ($\alpha_D$ sweep):** Clearing `1.35×` requires $\alpha_D \ge 1.75$ (`1.50 → 1.173×`, `1.65 → 1.313×`, `1.75 → 1.395×`, `1.90 → 1.519×`). At `alpha_D = 2.0`, integer worker quantisation shifts the minimax split from `2P/8D/2E` to `3P/7D/2E` once `8` decode workers saturate `2` prefill workers (`1.402×`, still passing).
   - **Escalation KV delta-sync (`kv_sync_ms` sweep):** Gain stays flat from `0.0 ms` (`1.400×`) through `5.0 ms` (`1.379×`) and falls below `1.35×` only once escalation RDMA stalls reach `15.0 ms` (`1.339×`). Tightening per-worker KV capacity down to `262,144` tokens (`4×` smaller) still clears the threshold at `1.351×`.

---

## Reproducibility and Verification

Every check runs offline on CPU (`CUDA_VISIBLE_DEVICES=""`, `<35 MiB` peak RSS):

```bash
cd studies/pd_tubeguard_fouroversix_braid

# 1. Verify manifest integrity
sha256sum -c SHA256SUMS

# 2. Build C11 -O2 & ASan/UBSan and verify bit-exact parity against Python float32 reference
make -C csrc all
./csrc/nvfp4_fouroversix_braid --parity-dump /var/tmp/parity_opt.json
./csrc/nvfp4_fouroversix_braid_asan --parity-dump /var/tmp/parity_asan.json
cmp -s /var/tmp/parity_opt.json /var/tmp/parity_asan.json
python3 -I -B scripts/nvfp4_fouroversix_ref.py --verify-parity /var/tmp/parity_opt.json
make -C csrc clean

# 3. 3-mode isolated Python parity on Leg 2 self-test & 22-mutant suite (0 bare asserts)
python3 -I -B scripts/pd_tubeguard_3pool_sim.py --self-test
python3 -I -O -B scripts/pd_tubeguard_3pool_sim.py --self-test
python3 -I -B -W error scripts/pd_tubeguard_3pool_sim.py --self-test

python3 -I -B tests/test_braid_mutations.py
python3 -I -O -B tests/test_braid_mutations.py
python3 -I -B -W error tests/test_braid_mutations.py
```

Full regeneration of both JSON receipts (`receipts/leg1_fouroversix_mcfwht_braid.json` in `~12 s`, `receipts/leg2_3pool_pd_tubeguard_sim.json` in `~180 s`):

```bash
make -C csrc opt
./csrc/nvfp4_fouroversix_braid --benchmark /var/tmp/leg1_raw.json
python3 -I -B scripts/nvfp4_fouroversix_ref.py --enrich-bench /var/tmp/leg1_raw.json --out receipts/leg1_fouroversix_mcfwht_braid.json
make -C csrc clean
python3 -I -B scripts/pd_tubeguard_3pool_sim.py --out receipts/leg2_3pool_pd_tubeguard_sim.json
```

---

## Layout

- `csrc/nvfp4_fouroversix_braid.c`, `csrc/Makefile`: ISO C11 implementation of `E2M1`, `UE4M3FN`, binary16, `FWHT-16`, `4/6`, crest-gated `MC-FWHT_16`, exact 1-bit loss gating, joint `1-bit × 4/6`, 3-seed matched-rate random null, and `10,000`-resample paired bootstrap.
- `scripts/nvfp4_fouroversix_ref.py`: Independent pure-Python IEEE-754 float32 oracle, Holm–Bonferroni step-down adjuster, and equal-multiset Walsh permutation-blindness verifier.
- `scripts/pd_tubeguard_3pool_sim.py`: Deterministic discrete-event + analytical bottleneck equaliser for `Static FP8`, `EvolvingInfra` symmetric FP8 P/D, `ThreePool (P_FP8, D_NVFP4, E_TubeEsc)`, and `Null_Random_Escalation_3Pool`.
- `tests/test_braid_mutations.py`: `22` strict non-vacuous mutations covering Leg 1 quantisation/gating/bootstrap/permutation blindness and Leg 2 queueing/Amdahl/calibration/PRNG/receipt invariants.
- `receipts/`: Machine-readable parity, Leg 1 8-regime factorial, and Leg 2 3-workload + 4-sweep JSON receipts.
- `SHA256SUMS`: SHA-256 manifest of every tracked file in this study.

## Prior Art & Citations

- Jack Cook, Junxian Guo, Guangxuan Xiao, Yujun Lin, and Song Han, *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling*, [`mit-han-lab/fouroversix`](https://github.com/mit-han-lab/fouroversix) (`arXiv:2512.02010`).
- MIT HAN Lab, *EvolvingInfra: Dynamic Prefill/Decode Disaggregation & MoE Serving Simulation*, [`mit-han-lab/EvolvingInfra`](https://github.com/mit-han-lab/EvolvingInfra) (`arXiv:2611.12304`).
