# Proof-Trajectory REM and 4-Bit PC-WSC+DRQ on Goedel-Prover-V2-8B Under an Exact Lean 4.36.0 Oracle

Token-level surrogates and exact formal verification disagree sharply on `Goedel-LM/Goedel-Prover-V2-8B` (`dfd02e6271a58375dfbf3ece0175277cf6b6a89a`, `8.19B` `Qwen3ForCausalLM`, Apache-2.0). Across `2,400` candidate proofs graded locally by `lean` `4.36.0` and `leanchecker --fresh` under a strict `Pure-Init` (`[]` axioms) kernel, plain 4-bit `PC-WSC+DRQ` (`Arm5`) cuts held-out proof-token KL divergence `3.18x` below 4-bit RTN (`0.014879` vs `0.047309`) and strictly supersets full-precision BF16 on greedy `Pass@1` (`9/80` vs `6/80`, `3` gained, `0` lost), whereas global `H`-orthogonal `REM` (`Arm1`, `eps = 0.15`) improves perplexity, `FailAmp`, `AdvAmp`, and tactic-loop counts while monotonically eroding exact Lean `Pass@4` (`10/80 -> 8/80 -> 6/80 -> 5/80`, strict subset nesting `Arm3 ⊂ Arm2 ⊂ Arm1 ⊂ Arm0`).

## Why Surrogates Diverge From the Lean Kernel

The split design isolates cross-family generalisation rather than in-distribution recall. All five splits (`cal_train_128`, `d0_val_32`, `val_mine_64`, `test_ppl_96`, and `test_eval_80`) are packaged from `Foundation-0` `Pure-Init` Lean `4.36.0` proofs with `0` alpha-canonical statement overlap, `0` record-ID overlap, and `0` module-family overlap between calibration, validation, and test (`preregistration.json`, SHA-256 `019be2b95036c1839862fae02067d69a9aeabbdc40d2b799aa1d22de02b15e6b`).

Every model edit obeys the `P1c` architectural constraint: pre-quantisation `WT-NREM` is never placed ahead of `PC-WSC+DRQ`. Instead, `PC-WSC+DRQ` calibrates damped curvature `H_a = H + 0.15 I` on `128` verified `Pure-Init` training proofs (`g = 128`, symmetric 4-bit, `<= 3` DRQ refinement rounds), while `REM` projects `117` compiler-rejected validation trajectories (`d0_val_32` failures, SHA-256 `7a68708b617f154c`) into the `H`-orthogonal complement `U_T^perp` (`rank k = 64`). GPU jobs on Hugging Face Cloud generated compact candidate JSONL strings only; all Lean compilation and `leanchecker --fresh` axiom checks ran locally offline at zero GPU idle cost.

### Preflight Gate (`Stage D0`)

On `d0_val_32` (`a10g-large`, `1187 s`, `$0.4946`), direct proof emission (`mode_direct`, `k = 4`, `max_new_tokens = 384`) cleared the preregistered `15%` preflight floor by `2.7x`:

- `mode_direct`: `Pass@1 = 10/32` (`31.25%`), `Pass@4 = 13/32` (`40.625%`), `36/128` verified attempts, `0` accepted axiom violations.
- `mode_think`: `Pass@1 = 7/32` (`21.875%`), `7/32` verified attempts, `0` accepted axiom violations.
- All `117` compiler-rejected trajectories from `d0_val_32` (`92` from `mode_direct`, `25` from `mode_think`) were sealed into `val_failures_for_rem.jsonl` (`63` calibration / `54` held-out failure evaluation).

## Main Results (`test_ppl_96` and `test_eval_80`, Exact Lean `4.36.0`)

Every row below reflects `80` held-out theorems x `4` deterministic samples (`320` completions per arm, `2,240` test proofs total) graded under `lean` `4.36.0` + `leanchecker --fresh` (`0` accepted axiom violations; `1` disallowed-axiom attempt in `Arm5` and `1` in `Arm5b` were rejected cleanly by the `Pure-Init` axiom gate).

| Arm | Prec / Method | Proof PPL | KLD vs BF16 | FailAmp | AdvAmp | Pass@1 (`n=80`) | Pass@4 (`n=80`) | Verified Att (`n=320`) | Loops (Rej) | Mathlib (Rej) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Arm0_BF16_base` | BF16 baseline | `4.0655` | `0.000000` | `1498.51` | `301.36` | `6/80` (`7.50%`) | `10/80` (`12.50%`) | `28` | `15` | `227` |
| `Arm1_BF16_REM_015` | BF16 + `REM(0.15)` | `4.0620` | `0.000625` | `1456.77` | `262.47` | `4/80` (`5.00%`) | `8/80` (`10.00%`) | `21` | `13` | `235` |
| `Arm2_BF16_REM_030` | BF16 + `REM(0.30)` | `4.0667` | `0.001393` | `1521.95` | `270.64` | `3/80` (`3.75%`) | `6/80` (`7.50%`) | `16` | `9` | `230` |
| `Arm3_BF16_REM_200_overdose` | BF16 + `REM(2.00)` | `4.2218` | `0.046184` | `2159.26` | `257.89` | `2/80` (`2.50%`) | `5/80` (`6.25%`) | `9` | `214` | `55` |
| `Arm4_4b_RTN` | 4-bit RTN (`g=128`) | `4.1637` | `0.047309` | `1614.48` | `280.67` | `6/80` (`7.50%`) | `10/80` (`12.50%`) | `23` | `17` | `248` |
| `Arm5_4b_PCWSC_DRQ` | 4-bit `PC-WSC+DRQ` | `4.1168` | `0.014879` | `1546.52` | `312.56` | **`9/80` (`11.25%`)** | **`11/80` (`13.75%`)** | `27` | `11` | `223` |
| `Arm5b_4b_FWHT_PCWSC_DRQ` | 4-bit FWHT + `PC-WSC+DRQ` | `4.0803` | **`0.007094`** | `1499.71` | `293.99` | `7/80` (`8.75%`) | `7/80` (`8.75%`) | `24` | `7` | `221` |

### 1. Plain 4-Bit `PC-WSC+DRQ` (`Arm5`) Outperforms BF16 on Greedy `Pass@1` Without Rotation Overhead

`Arm5_4b_PCWSC_DRQ` reduces held-out proof KL divergence by `3.18x` relative to 4-bit RTN (`0.014879` vs `0.047309`) with no runtime Hadamard transform. On the exact Lean oracle, `Arm5` solves every theorem that BF16 solves on greedy `Pass@1` plus three additional theorems across three disjoint module families (`int_nonneg_exists_nat` in `VehicleOperators.lean`, `nat_ac_wz` in `IncentreCWCBridge.lean`, and `z_eq_subPair` in `WSCompilerCert.lean`; exact two-sided McNemar `b_only = 3, a_only = 0, p = 0.25`, `n = 80`, Wilson 95% CI `[6.03%, 20.02%]`). On `Pass@4`, `Arm5` reaches `11/80` (`13.75%`, Wilson 95% CI `[7.86%, 22.97%]`, `110%` retention vs BF16), gaining `int_nonneg_exists_nat`, `z_eq_subPair`, and `subNatNat_zero_succ` while losing `rep_negSucc` and `rep_add_common`, and lowering compiler-rejected tactic loops by `26.7%` vs BF16 (`15 -> 11`) and `35.3%` vs RTN (`17 -> 11`). Because 4-bit RTN unexpectedly held `10/80` (`12.50%`) on this `n = 80` split, the preregistered `+4.0 pp` `Pass@4` lift gate over RTN was not cleared (`+1.25 pp`), so `KG_D1` records `PARTIAL_HIGH_RETENTION_LOW_RTN_DROP` even though KL reduction (`3.18x`) and BF16 retention (`110%`) both clear their strict targets.

### 2. Three-GPU Replicated Surrogate Gains vs Exact-Oracle Erosion Under Global `REM` (`Arm1..Arm3`)

The rank-64 `H`-orthogonal failure subspace `V_REM` replicated tightly across three distinct GPU architectures (`NVIDIA H200`, `NVIDIA A100-SXM4-80GB`, and `NVIDIA L4`): `min_k_eff = 64`, `max_orth_leak = 4.26e-8` (H200), `4.21e-8` (A100), `3.73e-8` (L4), `mean_perp_frac = 0.1749`, and `mean_rem_tr64 = 0.4819..0.4820`, with identical pristine weight prefix `2c61ac330d12487d` across all runs.

At the auto-selected therapeutic dose `eps* = 0.15`, `Arm1_BF16_REM_015` beats both matched rank-64 BF16 nulls on `FailAmp` across all three GPUs (`1456.77` vs `null_rand_rem_orth` `1495.94..1496.55` and `null_rand_raw` `1491.74..1492.34`), lowers proof PPL (`4.0655 -> 4.0620`), cuts `AdvAmp` (`301.36 -> 262.47`, `-12.9%`), and trims rejected tactic loops (`15 -> 13`, and `9` at `eps = 0.30`).

Yet the exact Lean `4.36.0` kernel exposes a strict monotonic erosion with zero gains at every dose:

- `Arm1` (`eps = 0.15`): `8/80` (`-2.50 pp`, loses `rep_negSucc`, `rep_add_common`).
- `Arm2` (`eps = 0.30`): `6/80` (`-5.00 pp`, additionally loses `nat_ac_wz`, `nat_sub_succ_eq_of_lt_af`).
- `Arm3` (`eps = 2.00`): `5/80` (`-6.25 pp`, `-50.0%` relative, additionally loses `d_of_ge`; KLD jumps `73.9x` over `eps*`, tactic loops explode `14.3x` from `15` to `214`).

The mechanism is structural rather than noisy. Both proofs lost at `eps = 0.15` (`rep_negSucc`, `rep_add_common`) unfold a custom `Rep` predicate inside `IncentreCWCBridge.lean`, whose module family is disjoint from `cal_train_128`. Projecting `V_REM` into `U_T^perp` of `cal_train_128` protects known calibration syntax while leaving unseen repo-specific definitions exposed inside the damped complement. Baking permanent `cal_train`-orthogonal `REM` into static weights is therefore counter-indicated when cross-repository generalisation matters; any future use belongs on a conditional runtime loop-breaker or multi-corpus-calibrated control plane rather than static weight editing.

### 3. Block-128 FWHT Sharpens Token Fidelity Yet Collapses Stochastic `Pass@4` Diversity (`Arm5b`)

Adding block-128 Hadamard rotation ahead of `PC-WSC+DRQ` (`Arm5b_4b_FWHT_PCWSC_DRQ`) cuts held-out KLD another `2.10x` below plain `PC-WSC+DRQ` (`0.007094`, `6.67x` below RTN), holds perplexity within `+0.36%` of BF16 (`4.0803` vs `4.0655`), halves rejected tactic loops (`15 -> 7`), and beats BF16 on greedy `Pass@1` (`7/80` vs `6/80`, gaining `nat_succ_ne_zero`). Across stochastic samples `s = 1, 2, 3` (`temp = 0.6, top_p = 0.95`), however, `Arm5b` solves `0` additional theorems beyond its greedy set (`Pass@4 = 7/80`, exact equality `Pass@4 == Pass@1`, and a strict subset of `Arm5`). Under `n = 80`, this paired difference is statistically suggestive rather than conclusive (`Arm5b` vs `Arm0` `Pass@4`: `a_only = 3, b_only = 0, p = 0.25`), but it flags a concrete risk when evaluating rotated 4-bit provers on perplexity or greedy decoding alone.

## Kill-Gate Summary, Budget Accounting, and Unexecuted Scope

| Gate | Verdict | Measured Evidence |
| :--- | :--- | :--- |
| `KG_D0_preflight` | **`VERIFIED`** | `mode_direct Pass@4 = 13/32` (`40.625% >= 15%`), `0` axiom violations |
| `KG_D1_4bit_pcwsc_preservation` | **`PARTIAL_HIGH_RETENTION_LOW_RTN_DROP`** | KLD `3.18x < RTN`, `Pass@4` retention `110% >= 95%`, `Pass@1` `+3.75 pp` over BF16; `Pass@4` vs RTN `+1.25 pp < 4.0 pp` |
| `KG_D2_rem_compiler_grounded` | **`VERIFIED_SURROGATE_ONLY_ORACLE_DISSOCIATION`** | `Arm1` beats both BF16 nulls across H200/A100/L4 (`1456.77 < 1491.74..1496.55`), `max_orth_leak = 4.26e-8`; exact Lean `Pass@4` erodes `-2.50 pp` (`Arm3 ⊂ Arm2 ⊂ Arm1 ⊂ Arm0`) |
| `KG_D3_overdose_cliff` | **`VERIFIED`** | `Arm3` (`eps = 2.0`): KLD `73.9x` (`>= 3.0x`) and `Pass@4` `-50.0%` rel (`>= 50%`), loops `14.3x` |
| `KG_D4_oracle_and_integrity` | **`PARTIAL_ORACLE_VERIFIED_TEARDOWN_BUDGET_STOPPED`** | `2,400/2,400` proofs graded via `lean` `4.36.0` + `leanchecker --fresh` (`0` accepted axiom violations); final post-sweep weight hash and board telemetry block were not reached before budget stop |

### Honest Scope Limits and Spend Ledger

Total Hugging Face Cloud spend across all eight runs closed at **`$5.2448`** against the preregistered **`$5.30`** hard cap (`$0.0552` unspent margin; full per-job audit in `receipts/hf_job_execution_metadata.json`). Two clean cancellations (`6b1ef2d2cc12545d6566f7ac` on `h200` after sealing `Arm0..Arm4`, `1893 s`, `$2.6292`; `6b1efaf7cc12545d65670694` on `a100-large` after sealing `Arm5` and `Arm5b`, `2440 s`, `$1.6944`) plus two `l4x1` attempts (`6b1f06c5cc12545d65671f4d` OOM by `192 MiB` at Step 5 before CPU offload was added; `6b1f1034cc12545d65673665` hit the `15 m` scheduling-plus-calibration wall cap) exhausted the budget cleanly before the combined 4-bit + `REM` arms (`Arm6`, `Arm6b`, `Arm7`, `Arm8`) and the end-of-sweep teardown block completed. Those four arms and post-sweep teardown metrics are recorded explicitly as budget-stopped rather than extrapolated. Given that BF16 `REM` already showed monotonic oracle erosion with zero gains on unseen modules, spending further compute to bake static `REM` into 4-bit weights was neither justified nor within budget.

## Offline Verification & Reproducibility

Every sealed receipt, cross-receipt hash chain, 3-GPU REM orthogonality check, exact McNemar / Holm-Bonferroni / Wilson 95% CI calculation, and 13-mutant tamper + AST suite (`10` receipt mutants + `3` AST grader mutants, `100%` killed) runs offline with the Python standard library only (`CUDA_VISIBLE_DEVICES=""`, zero model weights committed):

```bash
bash studies/goedel-prover-v2-8b-rem-pcwsc/check.sh
```

Files in this directory:

- `preregistration.json` — SHA-256 locked experimental specification (`019be2b95036c183...`).
- `receipts/` — sealed `D0` and `D1–D2` arm JSONs, 3-GPU diagnostics, unified `Lean 4.36.0` + `leanchecker --fresh` grade reports, and verified 8-job execution ledger.
- `python/run_d0_preflight.py`, `python/run_d1_d2_goedel_rem_pcwsc.py` — GPU generation, calibration, and quantisation runners.
- `python/grade_lean_candidates.py` — portable offline `Lean 4.36.0` + `leanchecker --fresh` grader (`--selftest` verified in 3 isolated Python modes).
- `python/verify_goedel_rem_pcwsc_receipts.py` — zero-dependency offline receipt verifier (byte-identical across `-I -B`, `-I -O -B`, `-I -B -W error`).
- `python/test_mutants.py` — 13-mutant cryptographic tamper and AST mutation suite (`13/13` killed).
- `check.sh` & `SHA256SUMS` — 5-gate verification runner and integrity manifest.
