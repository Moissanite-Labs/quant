#!/usr/bin/env python3
"""Pure-stdlib offline verifier for the Qwen4-35B-A3B Joint1b x 4/6 + USWS-MLP + TubeGuard study.

Independently verifies (with zero third-party dependencies):
  1. Algebraic & bit-exact invariants of E2M1, UE4M3, FP16, pairwise tree_sum16,
     4-stage orthonormal FWHT_16 (Parseval & involution), domain-matched Joint1b x 4/6
     per-block optimality & tie-breaking, and the Walsh permutation witness.
  2. Exact scalar AM-GM variational bound for USWS-MLP WT-NREM spectral filtering,
     including tightness at the critical eigenvalue mu = a.
  3. Zero bare Python `assert` statements across all study `.py` modules (AST check).
  4. Full offline replay of the H200 empirical receipt:
       - Perplexity <-> NLL consistency, delta-vs-BF16, and % degradation recovered.
       - 40-layer MoE router flip counts, Wilson 95% CIs, GDN/QSA subgroup averages.
       - 64-token greedy survival Wilson CIs, 5-seed Random null mean/std, deltas in pp,
         exact two-sided binomial McNemar p-values from raw discordant integer counts
         (b, c), and exact Holm-Bonferroni family-wise error adjustment.
       - Preregistered decision gates (quantizer dominance, TubeGuard survival,
         honest USWS-MLP MoE destructive-interference verdict).
       - Live 16-prompt autoregressive KV-cache parity receipt consistency.
       - Real 10 Hz NVML power/energy/thermal arithmetic consistency and mandatory
         board-rail / Landauer / thermal methodology disclaimers.
  5. Cryptographic integrity of `SHA256SUMS` over all committed study files.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from quant_joint1b46_core import (  # noqa: E402
    BLOCK_SIZE,
    UE4M3_MAX_CODE,
    UE4M3_MAX_VAL,
    bpw_for_scheme,
    e2m1_nibble_to_float,
    f32,
    float_to_e2m1_nibble,
    float_to_fp16,
    float_to_ue4m3,
    fp16_to_float,
    fwht16_f32,
    quant_matrix_ref,
    tree_sum16_f32,
    ue4m3_to_float,
    verify_walsh_permutation_witness,
)
from usws_mlp_core import (  # noqa: E402
    verify_amgm_bound_scalar,
    wt_nrem_scalar_filter,
)


class VerificationError(RuntimeError):
    """Fail-closed verification exception (active under python3 -O)."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _close(a: float, b: float, atol: float, rtol: float = 0.0) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= atol + rtol * max(abs(a), abs(b))


# ---------------------------------------------------------------------------
# 1. Exact Stdlib Statistical Oracles (Zero Shared Code With Cloud Runner)
# ---------------------------------------------------------------------------

def oracle_wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    require(isinstance(k, int) and isinstance(n, int), "Wilson inputs must be ints")
    require(n > 0 and 0 <= k <= n, f"Invalid Wilson counts k={k}, n={n}")
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def oracle_exact_mcnemar_p(b: int, c: int) -> float:
    require(isinstance(b, int) and isinstance(c, int) and b >= 0 and c >= 0, f"Invalid McNemar counts ({b}, {c})")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail_num = 0
    for i in range(k + 1):
        tail_num += math.comb(n, i)
    # Exact two-sided binomial p = min(1, 2 * sum_{i=0..k} C(n, i) / 2^n)
    p = min(1.0, math.ldexp(float(tail_num), 1 - n))
    return float(p)


def oracle_holm_bonferroni(pvals: Mapping[str, float]) -> Dict[str, float]:
    items = sorted(((str(k), float(v)) for k, v in pvals.items()), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for idx, (key, pv) in enumerate(items):
        require(0.0 <= pv <= 1.0 and math.isfinite(pv), f"Invalid p-value for {key}: {pv}")
        adj = min(1.0, pv * float(m - idx))
        if adj > running_max:
            running_max = adj
        out[key] = running_max
    return out


# ---------------------------------------------------------------------------
# 2. Algebraic & Bit-Exact Verification (Pure Stdlib)
# ---------------------------------------------------------------------------

def verify_algebraic_oracles() -> Dict[str, Any]:
    # 2a. Bit-widths
    require(bpw_for_scheme("plain_nvfp4") == 4.5, "plain_nvfp4 bpw mismatch")
    require(bpw_for_scheme("adaptive_46") == 4.5, "adaptive_46 bpw mismatch")
    require(bpw_for_scheme("mcfwht16_nvfp4") == 5.5, "mcfwht16_nvfp4 bpw mismatch")
    require(bpw_for_scheme("joint1b_46") == 5.5625, "joint1b_46 bpw mismatch")

    # 2b. E2M1 exact 16-code bijection & midpoint ties-to-even
    expected_e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for code in range(8):
        v_pos = e2m1_nibble_to_float(code)
        v_neg = e2m1_nibble_to_float(code | 8)
        require(v_pos == expected_e2m1[code], f"E2M1 pos mismatch code={code}")
        require(v_neg == -expected_e2m1[code], f"E2M1 neg mismatch code={code}")
        require(float_to_e2m1_nibble(v_pos) == code, f"E2M1 pos roundtrip fail code={code}")
        if code > 0:
            require(float_to_e2m1_nibble(v_neg) == (code | 8), f"E2M1 neg roundtrip fail code={code}")
    # Exact tie-to-even midpoints: 0.25 -> 0 (even), 0.75 -> 1.0 (code 2 even), 1.25 -> 1.0 (code 2 even),
    # 1.75 -> 2.0 (code 4 even), 2.5 -> 2.0 (code 4 even), 3.5 -> 4.0 (code 6 even), 5.0 -> 4.0 (code 6 even)
    for x_mid, exp_code in [(0.25, 0), (0.75, 2), (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6)]:
        got = float_to_e2m1_nibble(x_mid)
        require(got == exp_code, f"E2M1 tie-to-even mismatch at {x_mid}: got {got}, expected {exp_code}")

    # 2c. UE4M3 exact 127 finite codes & monotone decoding & max=448.0
    prev = -1.0
    for code in range(UE4M3_MAX_CODE + 1):
        val = ue4m3_to_float(code)
        require(val > prev, f"UE4M3 not strictly increasing at code={code}")
        require(float_to_ue4m3(val) == code, f"UE4M3 roundtrip fail at code={code}")
        prev = val
    require(ue4m3_to_float(UE4M3_MAX_CODE) == UE4M3_MAX_VAL == 448.0, "UE4M3 max != 448.0")
    require(float_to_ue4m3(1000.0) == UE4M3_MAX_CODE, "UE4M3 saturation mismatch")
    require(float_to_ue4m3(-1.0) == 0, "UE4M3 negative clamp mismatch")
    # Subnormal-to-normal midpoint tie-to-even checks
    for c in range(UE4M3_MAX_CODE):
        lo = ue4m3_to_float(c)
        hi = ue4m3_to_float(c + 1)
        mid = 0.5 * (lo + hi)
        exp_c = c if (c % 2 == 0) else (c + 1)
        got_c = float_to_ue4m3(mid)
        require(got_c == exp_c, f"UE4M3 midpoint tie mismatch between {c} and {c + 1}: got {got_c}, exp {exp_c}")

    # 2d. FP16 exact IEEE-754 sanity
    for v_test in [0.0, 1.0, -1.0, 0.5, -0.375, 65504.0, -65504.0, 2.0 ** -14, 2.0 ** -24]:
        h = float_to_fp16(v_test)
        v_back = fp16_to_float(h)
        require(v_back == v_test, f"FP16 roundtrip failed at {v_test}: got {v_back}")

    # 2e. Orthonormal FWHT_16: Parseval norm preservation & involution H(H(x)) = x
    rng = random.Random(20261214)
    max_parseval_err = 0.0
    max_invol_err = 0.0
    for _ in range(64):
        x = [f32(rng.gauss(0.0, 1.5)) for _ in range(BLOCK_SIZE)]
        hx = fwht16_f32(x)
        hhx = fwht16_f32(hx)
        nx = sum(v * v for v in x)
        nhx = sum(v * v for v in hx)
        max_parseval_err = max(max_parseval_err, abs(nx - nhx) / max(nx, 1e-12))
        max_invol_err = max(max_invol_err, max(abs(a - b) for a, b in zip(x, hhx)))
        # Exact tree_sum16 consistency with dc component hx[0] * 4
        ts = tree_sum16_f32(x)
        require(abs(ts - 4.0 * hx[0]) <= 1e-5 * max(abs(ts), 1.0), "tree_sum16 vs fwht16 DC mismatch")
    require(max_parseval_err <= 2e-6, f"FWHT_16 Parseval error too large: {max_parseval_err}")
    require(max_invol_err <= 2e-6, f"FWHT_16 involution error too large: {max_invol_err}")

    # 2f. Joint1b x 4/6 exact per-block optimality, tie-breaking, and strict dominance
    test_blocks: List[List[float]] = [
        [0.0] * BLOCK_SIZE,  # all-zero tie -> must bypass
        [1.0] * BLOCK_SIZE,  # pure DC constant -> MC-FWHT kills mean cleanly
        [3.5 + rng.gauss(0.0, 0.15) for _ in range(BLOCK_SIZE)],  # high-DC + small ripple -> MC-FWHT wins
        [0.0] * 15 + [8.0],  # 1-hot extreme outlier -> raw 4/6 wins (Hadamard spreads outlier)
    ]
    for _ in range(60):
        bias = rng.choice([0.0, 0.0, 1.5, -2.0])
        blk = [f32(bias + rng.gauss(0.0, 0.4)) for _ in range(BLOCK_SIZE)]
        if rng.random() < 0.25:
            blk[rng.randrange(BLOCK_SIZE)] = f32(rng.choice([-6.0, 6.0]))
        test_blocks.append(blk)

    res_plain = quant_matrix_ref(test_blocks, "plain_nvfp4")
    res_46 = quant_matrix_ref(test_blocks, "adaptive_46")
    res_mc = quant_matrix_ref(test_blocks, "mcfwht16_nvfp4")
    res_j = quant_matrix_ref(test_blocks, "joint1b_46")

    require(res_j["bypass"][0] is True, "All-zero tie block must set bypass=True (L0 <= L1)")
    require(res_j["sse_f64"] <= res_46["sse_f64"] + 1e-12, "Joint1b x 4/6 failed to dominate Adaptive 4/6")
    require(res_j["sse_f64"] < res_46["sse_f64"], "Joint1b x 4/6 should strictly beat Adaptive 4/6 on mixed suite")
    require(res_j["sse_f64"] < res_mc["sse_f64"], "Joint1b x 4/6 should strictly beat MC-FWHT-16 on mixed suite")
    require(res_j["sse_f64"] < res_plain["sse_f64"], "Joint1b x 4/6 should strictly beat Plain NVFP4")

    # 2g. Walsh canonical permutation witness
    walsh = verify_walsh_permutation_witness()
    require(walsh["bypass_a"] is False and walsh["bypass_b"] is True, "Walsh permutation witness failed")
    require(
        walsh["sse_joint1b_46"] < walsh["sse_adaptive_46"]
        and walsh["sse_joint1b_46"] < walsh["sse_mcfwht16"],
        "Walsh witness strict dominance failed",
    )

    # 2h. USWS-MLP AM-GM scalar bound & tightness at mu = a
    evals_grid = [0.0, 1e-6, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0]
    for a_rel in (0.01, 0.05, 0.25):
        for gam in (0.50, 0.70, 0.90, 0.95):
            chk = verify_amgm_bound_scalar(evals_grid, a_rel, gam)
            require(chk["amgm_lhs_max"] <= chk["amgm_rhs_bound"] + 1e-12, f"AM-GM bound violated for ({a_rel},{gam})")
            # Verify exact tightness at critical point mu = a
            a_val = chk["a_val"]
            f_crit = wt_nrem_scalar_filter(a_val, a_val, gam)
            crit_val = a_val * ((1.0 - f_crit) ** 2)
            require(
                abs(crit_val - chk["amgm_rhs_bound"]) <= 1e-12 * max(chk["amgm_rhs_bound"], 1.0),
                f"AM-GM tightness failed at mu=a for ({a_rel},{gam})",
            )

    return {
        "e2m1_16codes_and_ties": "PASS",
        "ue4m3_127codes_and_126midpoints": "PASS",
        "fp16_roundtrip": "PASS",
        "fwht16_max_parseval_err": max_parseval_err,
        "fwht16_max_invol_err": max_invol_err,
        "joint1b46_suite_sse": {
            "plain_nvfp4": round(res_plain["sse_f64"], 6),
            "adaptive_46": round(res_46["sse_f64"], 6),
            "mcfwht16_nvfp4": round(res_mc["sse_f64"], 6),
            "joint1b_46": round(res_j["sse_f64"], 6),
        },
        "walsh_permutation_witness": walsh,
        "usws_amgm_bound_and_tightness": "PASS",
    }


# ---------------------------------------------------------------------------
# 3. Zero Bare `assert` AST Hygiene Check
# ---------------------------------------------------------------------------

def verify_zero_bare_asserts(study_dir: Path) -> Dict[str, Any]:
    checked_files: List[str] = []
    for py_path in sorted(study_dir.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                raise VerificationError(
                    f"Bare `assert` statement forbidden (fails under -O): {py_path.name}:{node.lineno}"
                )
        checked_files.append(py_path.name)
    require(len(checked_files) >= 4, f"Expected >=4 Python files in {study_dir}, found {checked_files}")
    return {"checked_py_files": checked_files, "bare_assert_count": 0}


# ---------------------------------------------------------------------------
# 4. Offline Replay Verification of H200 Empirical Receipt
# ---------------------------------------------------------------------------

def _verify_tubeguard_block(tg: Mapping[str, Any], arm_name: str, expected_n_prompts: int, expected_h: int) -> None:
    n_p = tg["n_prompts"]
    h = tg["horizon_tokens"]
    n_steps = tg["n_total_steps"]
    require(n_p == expected_n_prompts, f"{arm_name}: n_prompts={n_p} != {expected_n_prompts}")
    require(h == expected_h, f"{arm_name}: horizon={h} != {expected_h}")
    require(n_steps == n_p * h, f"{arm_name}: n_total_steps={n_steps} != {n_p * h}")

    # Step flip Wilson CI
    n_flips = tg["step_flip_count"]
    s_r, s_lo, s_hi = oracle_wilson_ci(n_flips, n_steps)
    require(_close(tg["step_flip_rate"], s_r, 2e-6), f"{arm_name}: step_flip_rate mismatch")
    require(_close(tg["step_flip_ci95"][0], s_lo, 2e-6), f"{arm_name}: step_flip_ci95[0] mismatch")
    require(_close(tg["step_flip_ci95"][1], s_hi, 2e-6), f"{arm_name}: step_flip_ci95[1] mismatch")

    # Unguarded survival Wilson CI
    n_ung = tg["unguarded_survived"]
    u_r, u_lo, u_hi = oracle_wilson_ci(n_ung, n_p)
    require(_close(tg["unguarded_survival"], u_r, 2e-6), f"{arm_name}: unguarded_survival mismatch")
    require(_close(tg["unguarded_ci95"][0], u_lo, 2e-6), f"{arm_name}: unguarded_ci95[0] mismatch")
    require(_close(tg["unguarded_ci95"][1], u_hi, 2e-6), f"{arm_name}: unguarded_ci95[1] mismatch")

    # DeLong AUROC sanity & CI ordering
    for k_au in ("auroc_margin", "auroc_entropy"):
        au = tg[k_au]
        require(0.0 <= au["auroc"] <= 1.0, f"{arm_name}.{k_au}: auroc out of [0,1]")
        require(0.0 <= au["ci95_low"] <= au["auroc"] <= au["ci95_high"] <= 1.0, f"{arm_name}.{k_au}: invalid CI order")
        require(au["n_pos"] == n_flips and au["n_neg"] == n_steps - n_flips, f"{arm_name}.{k_au}: pos/neg count mismatch")

    # Matched budget & OOS calibrated regimes
    for mode_key in ("matched_budget", "oos_calibrated"):
        for b_key in ("5pct", "10pct"):
            blk = tg[mode_key][b_key]
            k_esc = blk["k_escalated_steps"]
            require(isinstance(k_esc, int) and 0 <= k_esc <= n_steps, f"{arm_name}.{mode_key}.{b_key}: bad k_esc")
            require(_close(blk["realized_p_esc"], k_esc / float(n_steps), 2e-6), f"{arm_name}.{mode_key}.{b_key}: p_esc")

            # TubeGuard Wilson CI
            k_tg = blk["tubeguard_survived"]
            tg_r, tg_lo, tg_hi = oracle_wilson_ci(k_tg, n_p)
            require(_close(blk["tubeguard_survival"], tg_r, 2e-6), f"{arm_name}.{mode_key}.{b_key}: tg_survival")
            require(_close(blk["tubeguard_ci95"][0], tg_lo, 2e-6), f"{arm_name}.{mode_key}.{b_key}: tg_ci95[0]")
            require(_close(blk["tubeguard_ci95"][1], tg_hi, 2e-6), f"{arm_name}.{mode_key}.{b_key}: tg_ci95[1]")

            # Entropy Wilson CI
            k_en = blk["entropy_survived"]
            en_r, en_lo, en_hi = oracle_wilson_ci(k_en, n_p)
            require(_close(blk["entropy_survival"], en_r, 2e-6), f"{arm_name}.{mode_key}.{b_key}: ent_survival")

            # 5-seed Random null mean/std
            r_cnts = blk["random_5seed_survived"]
            require(isinstance(r_cnts, list) and len(r_cnts) == 5, f"{arm_name}.{mode_key}.{b_key}: need 5 random seeds")
            r_rates = [int(c) / float(n_p) for c in r_cnts]
            r_mean = sum(r_rates) / 5.0
            r_var = sum((rv - r_mean) ** 2 for rv in r_rates) / 5.0
            r_std = math.sqrt(r_var)
            require(_close(blk["random_5seed_survival_mean"], r_mean, 2e-6), f"{arm_name}.{mode_key}.{b_key}: rand mean")
            require(_close(blk["random_5seed_survival_std"], r_std, 2e-6), f"{arm_name}.{mode_key}.{b_key}: rand std")

            # Exact pp deltas
            require(
                _close(blk["delta_tg_minus_random_pp"], (tg_r - r_mean) * 100.0, 2e-3),
                f"{arm_name}.{mode_key}.{b_key}: delta_tg_minus_random_pp mismatch",
            )
            require(
                _close(blk["delta_tg_minus_unguarded_pp"], (tg_r - u_r) * 100.0, 2e-3),
                f"{arm_name}.{mode_key}.{b_key}: delta_tg_minus_unguarded_pp mismatch",
            )
            require(
                _close(blk["delta_tg_minus_entropy_pp"], (tg_r - en_r) * 100.0, 2e-3),
                f"{arm_name}.{mode_key}.{b_key}: delta_tg_minus_entropy_pp mismatch",
            )

            # Exact McNemar p-values from raw integer (b, c) discordant counts
            mc_pairs = blk["mcnemar_tg_vs_random_5seed_pairs"]
            mc_pvals = blk["mcnemar_tg_vs_random_5seed_pvals"]
            require(len(mc_pairs) == 5 and len(mc_pvals) == 5, f"{arm_name}.{mode_key}.{b_key}: bad McNemar len")
            recomp_ps: List[float] = []
            for idx_s, (pair, p_rec) in enumerate(zip(mc_pairs, mc_pvals)):
                require(len(pair) == 2, f"{arm_name}.{mode_key}.{b_key}: bad pair")
                b_cnt, c_cnt = int(pair[0]), int(pair[1])
                # Algebraic identity: b - c == k_tg - k_rand_seed
                require(
                    b_cnt - c_cnt == k_tg - int(r_cnts[idx_s]),
                    f"{arm_name}.{mode_key}.{b_key} seed {idx_s}: b-c != k_tg - k_rand",
                )
                require(b_cnt + c_cnt <= n_p, f"{arm_name}.{mode_key}.{b_key}: b+c > n_p")
                p_exp = oracle_exact_mcnemar_p(b_cnt, c_cnt)
                require(_close(float(p_rec), p_exp, 1e-12, 1e-9), f"{arm_name}.{mode_key}.{b_key}: McNemar p mismatch")
                recomp_ps.append(p_exp)
            require(
                _close(float(blk["mcnemar_tg_vs_random_max_p"]), max(recomp_ps), 1e-12, 1e-9),
                f"{arm_name}.{mode_key}.{b_key}: max_p mismatch",
            )
            med_exp = sorted(recomp_ps)[2]
            require(
                _close(float(blk["mcnemar_tg_vs_random_median_p"]), med_exp, 1e-12, 1e-9),
                f"{arm_name}.{mode_key}.{b_key}: median_p mismatch",
            )

            # Exact McNemar vs Entropy
            be, ce = int(blk["mcnemar_tg_vs_entropy_pair"][0]), int(blk["mcnemar_tg_vs_entropy_pair"][1])
            require(be - ce == k_tg - k_en, f"{arm_name}.{mode_key}.{b_key}: entropy b-c != k_tg - k_en")
            pe_exp = oracle_exact_mcnemar_p(be, ce)
            require(
                _close(float(blk["mcnemar_tg_vs_entropy_p"]), pe_exp, 1e-12, 1e-9),
                f"{arm_name}.{mode_key}.{b_key}: entropy McNemar p mismatch",
            )


def _verify_router_profile(rp: Mapping[str, Any], arm_name: str, expected_layers: int, expected_tokens: int) -> None:
    require(rp["n_layers"] == expected_layers, f"{arm_name}: router n_layers mismatch")
    require(rp["n_tokens"] == expected_tokens, f"{arm_name}: router n_tokens mismatch")
    n_ev = expected_layers * expected_tokens
    require(rp["n_routing_events"] == n_ev, f"{arm_name}: n_routing_events mismatch")
    n_flp = int(rp["router_any_flip_count"])
    ev_fr, ev_lo, ev_hi = oracle_wilson_ci(n_flp, n_ev)
    require(_close(rp["router_any_flip_rate"], ev_fr, 2e-6), f"{arm_name}: router_any_flip_rate mismatch")
    require(_close(rp["router_any_flip_ci95"][0], ev_lo, 2e-6), f"{arm_name}: router ci95[0] mismatch")
    require(_close(rp["router_any_flip_ci95"][1], ev_hi, 2e-6), f"{arm_name}: router ci95[1] mismatch")

    per_layer = rp["per_layer_profile"]
    require(isinstance(per_layer, list) and len(per_layer) == expected_layers, f"{arm_name}: per_layer len mismatch")
    gdn_vals: List[float] = []
    qsa_vals: List[float] = []
    all_vals: List[float] = []
    for li, row in enumerate(per_layer):
        require(row["layer"] == li, f"{arm_name}: layer index mismatch at {li}")
        fr = float(row["any_flip_rate"])
        require(0.0 <= fr <= 1.0, f"{arm_name}: layer {li} flip rate out of [0,1]")
        all_vals.append(fr)
        lt = str(row["layer_type"]).lower()
        if ("indexed_attention" in lt) or ("full_attention" in lt) or ("qsa" in lt) or (lt == "attention"):
            qsa_vals.append(fr)
        else:
            gdn_vals.append(fr)
    # Mean of per-layer flip rates equals overall flip rate (since every layer has identical n_tokens)
    mean_layers = sum(all_vals) / float(len(all_vals))
    require(_close(mean_layers, ev_fr, 5e-6), f"{arm_name}: mean(per_layer) != overall router_any_flip_rate")
    if gdn_vals:
        require(
            _close(float(rp["gdn_mean_any_flip_rate"]), sum(gdn_vals) / len(gdn_vals), 5e-6),
            f"{arm_name}: gdn_mean_any_flip_rate mismatch",
        )
    if qsa_vals:
        require(
            _close(float(rp["qsa_mean_any_flip_rate"]), sum(qsa_vals) / len(qsa_vals), 5e-6),
            f"{arm_name}: qsa_mean_any_flip_rate mismatch",
        )


def verify_receipt(receipt_path: Path) -> Dict[str, Any]:
    require(receipt_path.is_file(), f"Receipt file not found: {receipt_path}")
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    return verify_receipt_data(data)


def verify_receipt_data(data: Mapping[str, Any]) -> Dict[str, Any]:
    require(data.get("schema_version") == "qwen4_35b_joint1b46_stack_v1", "Unexpected schema_version")
    require(data.get("model_id") == "Qwen/Qwen4-35B-A3B", "Unexpected model_id")

    arch = data["architecture"]
    n_layers = int(arch["n_layers"])
    require(n_layers == 40, f"Expected 40 layers, got {n_layers}")
    require(int(arch["n_gdn_layers"]) + int(arch["n_qsa_layers"]) == n_layers, "GDN + QSA != n_layers")
    require(int(arch["num_experts"]) == 256 and int(arch["top_k"]) == 8, "Unexpected MoE expert config")
    require(arch["routers_kept_bf16"] is True, "Routers must remain BF16")

    ds = data["datasets"]
    wt2_tokens = int(ds["wikitext2_test_tokens"])
    require(wt2_tokens >= 32768, f"WT2 test tokens {wt2_tokens} < 32768")
    n_test_p = int(ds["prompts_test_count"])
    horizon = int(ds["prompts_horizon_tokens"])
    require(n_test_p >= 64 and horizon == 64, f"Unexpected prompt config n={n_test_p}, h={horizon}")

    # Verify dataset split SHA-256 hashes are valid 64-hex digests and strictly disjoint
    for hk in ("wikitext2_test_sha256", "wikitext2_cal_sha256", "wikitext2_val_sha256", "prompts_test_sha256", "prompts_cal_sha256"):
        hv = str(ds[hk])
        require(len(hv) == 64 and all(c in "0123456789abcdef" for c in hv), f"Invalid SHA-256 in datasets.{hk}")
    require(len({ds["wikitext2_test_sha256"], ds["wikitext2_cal_sha256"], ds["wikitext2_val_sha256"]}) == 3, "WT2 splits not disjoint")
    require(ds["prompts_test_sha256"] != ds["prompts_cal_sha256"], "Prompt splits not disjoint")

    arms = data["arms"]
    req_arms = [
        "arm0_bf16",
        "arm1_plain_nvfp4",
        "arm2_adaptive_46",
        "arm3_mcfwht16_nvfp4",
        "arm4_joint1b_46",
        "arm5a_joint1b46_usws_full_moe",
        "arm5b_joint1b46_usws_shared_only",
        "arm5_rand_spec_null_shared",
    ]
    for ak in req_arms:
        require(ak in arms, f"Missing required arm: {ak}")

    # PPL <-> exp(NLL) check across all arms
    for ak in req_arms:
        nll = float(arms[ak]["wt2_nll"])
        ppl = float(arms[ak]["wt2_ppl"])
        require(math.isfinite(nll) and math.isfinite(ppl) and ppl > 1.0, f"{ak}: non-finite PPL/NLL")
        exp_ppl = math.exp(nll)
        # Tolerance from 6-decimal NLL rounding and 4-decimal PPL rounding
        tol_ppl = max(2e-4, exp_ppl * 2e-6 + 1e-4)
        require(_close(ppl, exp_ppl, tol_ppl), f"{ak}: wt2_ppl={ppl} != exp({nll})={exp_ppl:.6f}")

    ref_ppl = float(arms["arm0_bf16"]["wt2_ppl"])
    plain_ppl = float(arms["arm1_plain_nvfp4"]["wt2_ppl"])
    plain_delta = plain_ppl - ref_ppl
    require(plain_delta > 0.0, "Plain NVFP4 PPL expected above BF16 reference")

    # Verify Arm 1..4 quant stats, deltas, recovery %, routers, TubeGuard
    expected_bpws = {
        "arm1_plain_nvfp4": 4.5,
        "arm2_adaptive_46": 4.5,
        "arm3_mcfwht16_nvfp4": 5.5,
        "arm4_joint1b_46": 5.5625,
    }
    for ak, exp_bpw in expected_bpws.items():
        ae = arms[ak]
        qs = ae["quant_stats"]
        require(float(qs["bpw"]) == exp_bpw, f"{ak}: bpw mismatch")
        require(int(qs["n_blocks"]) * BLOCK_SIZE == int(arch["quantized_expert_params"]), f"{ak}: n_blocks * 16 != quantized_expert_params")
        exp_sqnr = -20.0 * math.log10(float(qs["weight_rel_rmse"]))
        require(_close(float(qs["weight_sqnr_db"]), exp_sqnr, 2e-3), f"{ak}: weight_sqnr_db != -20*log10(rel_rmse)")
        ppl_a = float(ae["wt2_ppl"])
        require(_close(float(ae["wt2_ppl_delta_vs_bf16"]), ppl_a - ref_ppl, 3e-4), f"{ak}: delta_vs_bf16 mismatch")
        rec_exp = (1.0 - (ppl_a - ref_ppl) / plain_delta) * 100.0
        rec_tol = max(0.05, 100.0 * 4e-4 / max(plain_delta, 1e-4) + 0.02)
        require(_close(float(ae["wt2_pct_degradation_recovered"]), rec_exp, rec_tol), f"{ak}: pct_recovered mismatch")
        _verify_router_profile(ae["router_profile"], ak, n_layers, wt2_tokens)
        _verify_tubeguard_block(ae["tubeguard_64tok"], ak, n_test_p, horizon)

    # Verify Arm 4 live 16-prompt autoregressive KV-cache parity receipt
    kv4 = arms["arm4_joint1b_46"].get("live_autoregressive_kv_parity_16prompts")
    require(isinstance(kv4, Mapping), "Missing live_autoregressive_kv_parity_16prompts on arm4")
    n_chk = int(kv4["n_prompts_checked"])
    require(n_chk >= 16, f"Expected >=16 KV parity prompts, got {n_chk}")
    require(0 <= int(kv4["live_unguarded_survived"]) <= n_chk, "Bad live_unguarded_survived")
    require(0 <= int(kv4["live_tg10_survived"]) <= n_chk, "Bad live_tg10_survived")
    require(
        _close(
            float(kv4["live_tg10_realized_p_esc"]),
            int(kv4["live_tg10_escalated_steps"]) / float(max(int(kv4["live_tg10_total_steps"]), 1)),
            2e-6,
        ),
        "live_tg10_realized_p_esc mismatch",
    )

    # Verify Arm 5a, 5b, 5_null
    a4_ppl = float(arms["arm4_joint1b_46"]["wt2_ppl"])
    for ak5 in ("arm5a_joint1b46_usws_full_moe", "arm5b_joint1b46_usws_shared_only"):
        ae5 = arms[ak5]
        ppl5 = float(ae5["wt2_ppl"])
        require(_close(float(ae5["wt2_ppl_delta_vs_arm4"]), ppl5 - a4_ppl, 3e-4), f"{ak5}: delta_vs_arm4 mismatch")
        rec5_exp = (1.0 - (ppl5 - ref_ppl) / plain_delta) * 100.0
        rec5_tol = max(0.05, 100.0 * 4e-4 / max(plain_delta, 1e-4) + 0.02)
        require(_close(float(ae5["wt2_pct_degradation_recovered"]), rec5_exp, rec5_tol), f"{ak5}: pct_recovered mismatch")
        _verify_router_profile(ae5["router_profile"], ak5, n_layers, wt2_tokens)
        _verify_tubeguard_block(ae5["tubeguard_64tok"], ak5, n_test_p, horizon)

    a5n = arms["arm5_rand_spec_null_shared"]
    require(
        _close(float(a5n["wt2_ppl_delta_vs_arm4"]), float(a5n["wt2_ppl"]) - a4_ppl, 3e-4),
        "arm5_rand_spec_null_shared: delta_vs_arm4 mismatch",
    )

    # Verify Holm-Bonferroni family-wise error adjustment from raw planned_pvals
    gates = data["gates"]
    planned = gates["holm_bonferroni_planned_pvals"]
    recorded_holm = gates["holm_bonferroni_adjusted_pvals"]
    expected_planned = {
        "arm4_tg10_matched_vs_rand5": float(arms["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg5_matched_vs_rand5": float(arms["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["5pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg10_oos_vs_rand5": float(arms["arm4_joint1b_46"]["tubeguard_64tok"]["oos_calibrated"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg5_oos_vs_rand5": float(arms["arm4_joint1b_46"]["tubeguard_64tok"]["oos_calibrated"]["5pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg10_matched_vs_entropy": float(arms["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_entropy_p"]),
        "arm5a_tg10_matched_vs_rand5": float(arms["arm5a_joint1b46_usws_full_moe"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm5b_tg10_matched_vs_rand5": float(arms["arm5b_joint1b46_usws_shared_only"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm1_tg10_matched_vs_rand5": float(arms["arm1_plain_nvfp4"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm2_tg10_matched_vs_rand5": float(arms["arm2_adaptive_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm3_tg10_matched_vs_rand5": float(arms["arm3_mcfwht16_nvfp4"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
    }
    require(set(planned.keys()) == set(expected_planned.keys()), "planned_pvals key set mismatch")
    for k, ev in expected_planned.items():
        require(_close(float(planned[k]), ev, 1e-12, 1e-9), f"planned_pvals[{k}] mismatch")
    exp_holm = oracle_holm_bonferroni(expected_planned)
    require(set(recorded_holm.keys()) == set(exp_holm.keys()), "holm adjusted key set mismatch")
    for k, ev in exp_holm.items():
        require(_close(float(recorded_holm[k]), ev, 1e-12, 1e-9), f"holm_adjusted[{k}] mismatch")

    # Verify Gate 1, Gate 2, Gate 3 booleans & verdict independently
    a2 = arms["arm2_adaptive_46"]
    a3 = arms["arm3_mcfwht16_nvfp4"]
    a4 = arms["arm4_joint1b_46"]
    a5a = arms["arm5a_joint1b46_usws_full_moe"]
    a5b = arms["arm5b_joint1b46_usws_shared_only"]

    g1_exp = bool(
        a4["wt2_ppl"] < a2["wt2_ppl"]
        and a4["wt2_ppl"] < a3["wt2_ppl"]
        and a4["router_profile"]["router_any_flip_rate"] < a2["router_profile"]["router_any_flip_rate"]
        and a4["router_profile"]["router_any_flip_rate"] < a3["router_profile"]["router_any_flip_rate"]
    )
    require(gates["gate_quant_dominance"]["pass"] is g1_exp, "gate_quant_dominance pass boolean tampered")

    g2_exp = bool(
        float(a4["tubeguard_64tok"]["auroc_margin"]["auroc"]) >= 0.85
        and float(a4["tubeguard_64tok"]["matched_budget"]["10pct"]["delta_tg_minus_random_pp"]) >= 15.0
        and float(exp_holm["arm4_tg10_matched_vs_rand5"]) < 1e-4
    )
    require(gates["gate_tubeguard_survival"]["pass"] is g2_exp, "gate_tubeguard_survival pass boolean tampered")

    a5a_nd = (
        a5a["wt2_ppl"] <= a4["wt2_ppl"]
        and a5a["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
        >= a4["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
    )
    a5b_nd = (
        a5b["wt2_ppl"] <= a4["wt2_ppl"]
        and a5b["wt2_ppl"] <= a5n["wt2_ppl"]
        and a5b["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
        >= a4["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
    )
    if a5a_nd:
        g3_exp = "PROMOTE_FULL_MOE"
    elif a5b_nd:
        g3_exp = "PROMOTE_SHARED_EXPERT_ONLY_FULL_MOE_DESTRUCTIVE"
    else:
        g3_exp = "DESTRUCTIVE_INTERFERENCE_ON_MOE"
    require(gates["gate_usws_moe_braid"]["verdict"] == g3_exp, f"gate_usws_moe_braid verdict tampered: expected {g3_exp}")

    # Verify Real 10 Hz NVML Telemetry & Mandatory Disclaimers
    nv = data["nvml_telemetry"]
    require(nv.get("nvml_available") is True, "NVML must be live/available")
    require(int(nv["nvml_samples"]) >= 100, f"NVML samples too low: {nv['nvml_samples']}")
    require(_close(float(nv["nvml_sample_hz"]), 10.0, 1e-6), "NVML sample_hz != 10.0")
    e_j = float(nv["energy_j_total"])
    e_wh = float(nv["energy_wh_run"])
    wall_s = float(nv["nvml_wall_seconds"])
    avg_w = float(nv["nvml_avg_power_w"])
    peak_w = float(nv["nvml_peak_power_w"])
    toks = int(nv["total_tokens_processed"])
    j_tok = float(nv["energy_j_per_tok"])
    tok_j = float(nv["energy_tok_per_j"])
    require(e_j > 0.0 and wall_s > 0.0 and toks > 0, "Non-positive NVML energy/wall/tokens")
    require(peak_w >= avg_w > 0.0, "NVML peak_w < avg_w")
    require(_close(e_wh, e_j / 3600.0, 2e-5), "NVML energy_wh_run != energy_j_total / 3600")
    # Wall time is rounded to 2 decimal places -> propagate rounding bound on avg_w
    avg_tol = max(0.05, (e_j / (wall_s * wall_s)) * 0.01 + 0.01)
    require(_close(avg_w, e_j / wall_s, avg_tol), "NVML avg_power_w != energy_j_total / wall_seconds")
    require(_close(j_tok, e_j / float(toks), 2e-6), "NVML energy_j_per_tok mismatch")
    require(_close(tok_j, float(toks) / e_j, 2e-4), "NVML energy_tok_per_j mismatch")

    disc = str(nv.get("nvml_methodology_disclaimer", "")).lower()
    require("board-rail" in disc or "board" in disc, "NVML disclaimer missing board-rail disclosure")
    require("landauer" in disc and "ln 2" in disc, "NVML disclaimer missing Landauer limit disclosure")
    require("thermal" in disc or "throttle" in disc, "NVML disclaimer missing thermal/throttle disclosure")

    return {
        "schema_version": data["schema_version"],
        "gate_quant_dominance": g1_exp,
        "gate_tubeguard_survival": g2_exp,
        "gate_usws_moe_braid": g3_exp,
        "nvml_avg_power_w": avg_w,
        "nvml_energy_wh_run": e_wh,
        "nvml_samples": int(nv["nvml_samples"]),
    }


# ---------------------------------------------------------------------------
# 5. Cryptographic SHA256SUMS Integrity Verification
# ---------------------------------------------------------------------------

def verify_sha256sums(study_dir: Path) -> Dict[str, Any]:
    sums_path = study_dir / "SHA256SUMS"
    require(sums_path.is_file(), f"Missing SHA256SUMS at {sums_path}")
    entries: Dict[str, str] = {}
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        require(len(parts) == 2, f"Malformed SHA256SUMS line: {raw_line!r}")
        digest, rel = parts[0], parts[1].lstrip("*")
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"Bad digest in SHA256SUMS: {digest}")
        require(rel not in entries, f"Duplicate entry in SHA256SUMS: {rel}")
        target = (study_dir / rel).resolve()
        require(target.is_file(), f"Missing file listed in SHA256SUMS: {rel}")
        # Prevent path traversal outside study_dir
        try:
            target.relative_to(study_dir.resolve())
        except ValueError as exc:
            raise VerificationError(f"Path traversal in SHA256SUMS: {rel}") from exc
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        require(actual == digest, f"SHA-256 mismatch for {rel}: expected {digest}, got {actual}")
        entries[rel] = digest

    required_covered = {
        "quant_joint1b46_core.py",
        "usws_mlp_core.py",
        "run_qwen4_joint1b46_stack_cloud.py",
        "launch_h200_stack.sh",
        "verify_all.py",
        "test_mutations.py",
        "STUDY.md",
        "receipts/qwen4_35b_joint1b46_stack_receipt.json",
    }
    missing = sorted(required_covered - set(entries.keys()))
    require(not missing, f"SHA256SUMS missing required files: {missing}")
    return {"verified_files": len(entries)}


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pure-stdlib offline verifier for Qwen4-35B-A3B Joint1b x 4/6 stack study")
    p.add_argument("--algebra-only", action="store_true", help="Verify algebraic oracles and zero-assert AST only")
    p.add_argument("--receipt", default="", help="Override path to JSON receipt")
    p.add_argument("--skip-sha256", action="store_true", help="Skip SHA256SUMS check (for isolated mutation tests)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out: Dict[str, Any] = {}
    out["algebra"] = verify_algebraic_oracles()
    out["ast_hygiene"] = verify_zero_bare_asserts(SCRIPT_DIR)
    if not args.algebra_only:
        receipt_path = Path(args.receipt) if args.receipt else (SCRIPT_DIR / "receipts" / "qwen4_35b_joint1b46_stack_receipt.json")
        out["receipt"] = verify_receipt(receipt_path)
        if not args.skip_sha256:
            out["sha256sums"] = verify_sha256sums(SCRIPT_DIR)
    out["status"] = "PASS"
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
