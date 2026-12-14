#!/usr/bin/env python3
"""Strict non-vacuous mutation & invariant test suite for the FourOverSix x TubeGuard study.

Enforces explicit RuntimeError checks (zero bare ``assert`` statements) so that
``python3 -I -B``, ``python3 -I -O -B``, and ``python3 -I -B -W error`` execute
the exact same verification suite without stripping any check.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

STUDY_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = STUDY_DIR / "scripts"
RECEIPTS_DIR = STUDY_DIR / "receipts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import nvfp4_fouroversix_ref as leg1  # noqa: E402
import pd_tubeguard_3pool_sim as leg2  # noqa: E402


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def expect_mutant_killed(name: str, check_fn: Callable[[], None]) -> None:
    """Verify that running check_fn on a deliberately mutated oracle raises RuntimeError."""
    try:
        check_fn()
    except RuntimeError:
        return
    raise RuntimeError(f"SURVIVING MUTANT (vacuous test): {name} was not caught")


# ============================================================================
# Leg 1 Oracles & Mutants (12 strict non-vacuous mutations)
# ============================================================================
def _verify_e2m1_lut(lut: Sequence[float]) -> None:
    expected = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    require(tuple(lut) == expected, f"E2M1 LUT mismatch: {lut!r} != {expected!r}")


def _verify_e2m1_tie_to_even(quant_fn: Callable[[float], int]) -> None:
    # Midpoint 0.75 sits halfway between 0.5 (code 1, odd) and 1.0 (code 2, even) -> must round to 2.
    # Midpoint 1.25 sits halfway between 1.0 (code 2, even) and 1.5 (code 3, odd) -> must round to 2.
    # Midpoint 5.0 sits halfway between 4.0 (code 6, even) and 6.0 (code 7, odd) -> must round to 6.
    require(quant_fn(0.75) == 2, f"0.75 tie-to-even failed: got {quant_fn(0.75)}")
    require(quant_fn(1.25) == 2, f"1.25 tie-to-even failed: got {quant_fn(1.25)}")
    require(quant_fn(5.0) == 6, f"5.0 tie-to-even failed: got {quant_fn(5.0)}")
    require(quant_fn(-5.0) == (8 | 6), f"-5.0 sign+tie-to-even failed: got {quant_fn(-5.0)}")


def _verify_ue4m3_codec(
    enc_fn: Callable[[float], int], dec_fn: Callable[[int], float]
) -> None:
    # E4M3FN max finite value is 448.0 (code 0x7E); 0x7F is NaN and must never be emitted.
    code_max = enc_fn(448.0)
    require(code_max == 0x7E, f"UE4M3 max code mismatch: {code_max:#x}")
    require(dec_fn(code_max) == 448.0, f"UE4M3 max decode mismatch: {dec_fn(code_max)}")
    require(enc_fn(1000.0) == 0x7E, "UE4M3 saturation must clamp to 0x7E (448.0), never NaN")
    # Smallest subnormal: 2^-9 = 1/512
    require(enc_fn(1.0 / 512.0) == 0x01, f"UE4M3 min subnormal mismatch: {enc_fn(1.0 / 512.0)}")
    require(
        abs(dec_fn(0x01) - (1.0 / 512.0)) < 1e-12,
        f"UE4M3 min subnormal decode mismatch: {dec_fn(0x01)}",
    )


def _verify_46_selector_and_factor(
    block_fn: Callable[[Sequence[float], float], Tuple[int, List[int], int, List[float], float]]
) -> None:
    # Under max=4 (scale = amax / 4 = 1.0), E2M1 levels {0.5, 1.0, 1.5, 3.0, 4.0} represent this
    # block with ZERO error (sse4 == 0). Under max=6 (scale = 4/6), 3.0 maps to 4.5 (sitting in
    # the wide [4, 6] gap) and 1.5 maps to 2.25 (between 2 and 3), giving large sse6 > 0.
    src = [
        4.0, 3.0, -3.0, 3.0,
        -3.0, 3.0, -3.0, 1.5,
        -1.5, 1.5, -1.5, 1.0,
        -1.0, 0.5, -0.5, 0.5,
    ]
    g46 = leg1.f32_div(4.0, 256.0 * 6.0)
    used4, _, sc_u8, dq, sse = block_fn(src, g46)
    _, _, dq6 = leg1.quant_block_static6(src, g46)
    sse6 = sum((a - b) ** 2 for a, b in zip(dq6, src))
    require(used4 == 1, f"4/6 selector failed to select max=4 on max=4-optimal block: used4={used4}")
    require(sse < 1e-6 and sse < sse6, f"4/6 selected SSE {sse} not zero / below static-6 SSE {sse6}")
    require(sc_u8 <= 0x7E, f"Invalid UE4M3 scale code {sc_u8:#x}")
    require(len(dq) == 16, "Output block length must be 16")


def _verify_46_scale_headroom(max_scale_divisor: float) -> None:
    # For global_scale_46 = amax / (max_scale_divisor * 6.0), raw_s4 = 1.5 * raw_s6 = 1.5 * max_scale_divisor
    # must stay strictly <= 448.0 (E4M3FN finite max) so max=4 candidates never clip!
    require(
        1.5 * max_scale_divisor <= 448.0,
        f"4/6 global scale headroom violated: 1.5 * {max_scale_divisor} = {1.5 * max_scale_divisor} > 448.0",
    )


def _verify_fwht16_involution(fwht_fn: Callable[[Sequence[float]], List[float]]) -> None:
    vec = [leg1.f32(float(i - 7) * 0.375) for i in range(16)]
    h = fwht_fn(vec)
    rec = fwht_fn(h)
    max_err = max(abs(a - b) for a, b in zip(vec, rec))
    require(max_err <= 1e-6, f"FWHT-16 involution error too large: {max_err}")
    # Parseval energy preservation: ||H x||_2^2 == ||x||_2^2
    e_in = sum(v * v for v in vec)
    e_out = sum(v * v for v in h)
    require(abs(e_in - e_out) <= 1e-4 * e_in, f"FWHT-16 Parseval mismatch: {e_in} vs {e_out}")


def _verify_crest_gate_invariants(
    gate_fn: Callable[[Sequence[float]], Tuple[int, float]]
) -> None:
    # Case A: 1-sparse attention sink (zero-centered spike): c_amax^2 / c_ss = 15/16 > 0.5 and mu tiny
    # -> MUST bypass (1) so Hadamard doesn't destroy sparsity.
    sink = [12.0] + [0.0] * 15
    byp_sink, _ = gate_fn(sink)
    require(byp_sink == 1, f"Crest gate failed to bypass 1-sparse spike: got {byp_sink}")

    # Case B: DC-shifted spike (huge DC mean mu=100, tiny outlier +0.5): 48*mu^2 >> c_ss
    # -> MUST NOT bypass (0) so mean-centering removes the DC cliff!
    dc_spike = [100.5] + [100.0] * 15
    byp_dc, _ = gate_fn(dc_spike)
    require(byp_dc == 0, f"Crest gate bypassed DC-shifted block (missing 48*mu^2 guard): got {byp_dc}")

    # Case C: Dense flat zero-mean block (crest^2 = 1/16 < 0.5) -> MUST NOT bypass (0).
    dense = [1.0, -1.0] * 8
    byp_dense, _ = gate_fn(dense)
    require(byp_dense == 0, f"Crest gate bypassed flat dense block: got {byp_dense}")


def _verify_fp16_roundtrip(enc_fn: Callable[[float], int], dec_fn: Callable[[int], float]) -> None:
    for val in (0.0, -0.0, 1.0, -3.5, 100.0, 65504.0, 2.0 ** -14):
        code = enc_fn(val)
        rec = dec_fn(code)
        require(abs(rec - val) <= 1e-3 * max(1.0, abs(val)), f"FP16 roundtrip failed on {val}: {rec}")


def _verify_holm_bonferroni(holm_fn: Callable[[Sequence[float]], List[float]]) -> None:
    raw = [0.001, 0.04, 0.015, 0.20]
    adj = holm_fn(raw)
    expected = [0.004, 0.08, 0.045, 0.20]
    for a, e in zip(adj, expected):
        require(abs(a - e) < 1e-12, f"Holm-Bonferroni mismatch: got {adj}, expected {expected}")
    # Step-down monotonicity in sorted raw p-value order
    order = sorted(range(len(raw)), key=lambda i: raw[i])
    for j in range(len(order) - 1):
        require(
            adj[order[j]] <= adj[order[j + 1]] + 1e-15,
            f"Holm-Bonferroni non-monotonicity: {adj}",
        )


def _verify_permutation_blindness_result(res: Dict[str, object]) -> None:
    require(bool(res["verified"]), f"Permutation blindness check failed: {res}")
    require(bool(res["crest_blind"]), "Crest gate must be blind on equal-multiset pair")
    require(bool(res["exact_separates"]), "Exact 1-bit loss gate must separate Walsh vs permuted block")
    require(
        float(res["exact_1bit_total_sse"]) < float(res["crest_total_sse"]),
        "Exact 1-bit loss SSE must be strictly below crest SSE",
    )
    require(
        float(res["joint_46_total_sse"]) <= float(res["exact_1bit_total_sse"]) + 1e-9,
        "Joint 1-bit 4/6 SSE must not exceed exact 1-bit static-6 SSE",
    )


def run_leg1_mutations() -> List[str]:
    killed: List[str] = []

    # Baseline passes
    _verify_e2m1_lut(leg1.E2M1_LUT)
    _verify_e2m1_tie_to_even(leg1.float_to_e2m1_nibble)
    _verify_ue4m3_codec(leg1.float_to_ue4m3, leg1.ue4m3_to_float)
    _verify_46_selector_and_factor(leg1.quant_block_46)
    _verify_46_scale_headroom(256.0)
    _verify_fwht16_involution(leg1.fwht16_f32)
    _verify_crest_gate_invariants(leg1.crest_gate_bypass_f32)
    _verify_fp16_roundtrip(leg1.float_to_fp16, leg1.fp16_to_float)
    _verify_holm_bonferroni(leg1.holm_bonferroni)
    perm_res = leg1.verify_permutation_blindness()
    _verify_permutation_blindness_result(perm_res)

    # M01: Corrupted E2M1 top level (6.0 -> 5.0)
    expect_mutant_killed(
        "M01_corrupted_e2m1_lut",
        lambda: _verify_e2m1_lut((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)),
    )
    killed.append("M01_corrupted_e2m1_lut")

    # M02: Broken E2M1 round-half-away-from-zero instead of tie-to-even
    def mut_e2m1_no_even(x: float) -> int:
        if x == 5.0:
            return 7
        return leg1.float_to_e2m1_nibble(x)

    expect_mutant_killed(
        "M02_e2m1_tie_away_from_zero",
        lambda: _verify_e2m1_tie_to_even(mut_e2m1_no_even),
    )
    killed.append("M02_e2m1_tie_away_from_zero")

    # M03: UE4M3 emitting NaN code 0x7F on overflow instead of saturating to 0x7E
    def mut_ue4m3_nan_overflow(x: float) -> int:
        return 0x7F if x > 448.0 else leg1.float_to_ue4m3(x)

    expect_mutant_killed(
        "M03_ue4m3_nan_overflow",
        lambda: _verify_ue4m3_codec(mut_ue4m3_nan_overflow, leg1.ue4m3_to_float),
    )
    killed.append("M03_ue4m3_nan_overflow")

    # M04: Flipped 4/6 MSE selector (chooses max=4 when sse4 > sse6)
    def mut_46_flipped(src: Sequence[float], g46: float):
        used4, nibs, sc_u8, dq, sse = leg1.quant_block_46(src, g46)
        return (1 - used4), nibs, sc_u8, dq, sse

    expect_mutant_killed(
        "M04_flipped_46_selector",
        lambda: _verify_46_selector_and_factor(mut_46_flipped),
    )
    killed.append("M04_flipped_46_selector")

    # M05: Wrong 4/6 expansion factor (1.25 instead of 1.5)
    def mut_46_wrong_factor(src: Sequence[float], g46: float):
        amax = max(abs(v) for v in src)
        raw_s6 = leg1.f32_mul(amax, leg1.f32_div(1.0, leg1.f32_mul(6.0, g46)))
        raw_s4_bad = leg1.f32_mul(raw_s6, 1.25)
        sc_u8 = leg1.float_to_ue4m3(raw_s4_bad)
        sc = leg1.f32_mul(leg1.ue4m3_to_float(sc_u8), g46)
        inv_sc = leg1.f32_div(1.0, sc) if sc > 0.0 else 0.0
        nibs = [leg1.float_to_e2m1_nibble(leg1.f32_mul(v, inv_sc)) for v in src]
        dq = [leg1.f32_mul(leg1.e2m1_nibble_to_float(n), sc) for n in nibs]
        sse = sum((a - b) ** 2 for a, b in zip(dq, src))
        return 1, nibs, sc_u8, dq, sse

    expect_mutant_killed(
        "M05_46_wrong_expansion_factor",
        lambda: _verify_46_selector_and_factor(mut_46_wrong_factor),
    )
    killed.append("M05_46_wrong_expansion_factor")

    # M06: Wrong global scale divisor (448.0 instead of 256.0 -> 1.5*448 = 672 > 448 clip!)
    expect_mutant_killed(
        "M06_46_global_scale_clipping",
        lambda: _verify_46_scale_headroom(448.0),
    )
    killed.append("M06_46_global_scale_clipping")

    # M07: Broken FWHT-16 normalization (0.5 instead of 0.25)
    expect_mutant_killed(
        "M07_fwht16_broken_norm",
        lambda: _verify_fwht16_involution(lambda v: [2.0 * x for x in leg1.fwht16_f32(v)]),
    )
    killed.append("M07_fwht16_broken_norm")

    # M08: Inverted crest-gate inequality
    def mut_crest_inverted(xb: Sequence[float]) -> Tuple[int, float]:
        byp, mu = leg1.crest_gate_bypass_f32(xb)
        return 1 - byp, mu

    expect_mutant_killed(
        "M08_inverted_crest_gate",
        lambda: _verify_crest_gate_invariants(mut_crest_inverted),
    )
    killed.append("M08_inverted_crest_gate")

    # M09: Crest gate with missing DC-ratio guard (48*mu^2 < c_ss removed)
    def mut_crest_no_dc_guard(xb: Sequence[float]) -> Tuple[int, float]:
        mu = sum(xb) / 16.0
        cs = [x - mu for x in xb]
        c_amax = max(abs(c) for c in cs)
        c_ss = sum(c * c for c in cs)
        return (1 if (2.0 * c_amax * c_amax > c_ss) else 0), mu

    expect_mutant_killed(
        "M09_crest_missing_dc_guard",
        lambda: _verify_crest_gate_invariants(mut_crest_no_dc_guard),
    )
    killed.append("M09_crest_missing_dc_guard")

    # M10: Corrupted FP16 decoder (dropping exponent bias)
    expect_mutant_killed(
        "M10_corrupted_fp16_codec",
        lambda: _verify_fp16_roundtrip(
            leg1.float_to_fp16, lambda h: 2.0 * leg1.fp16_to_float(h)
        ),
    )
    killed.append("M10_corrupted_fp16_codec")

    # M11: Broken Holm-Bonferroni (raw unadjusted p-values returned)
    expect_mutant_killed(
        "M11_holm_unadjusted_passthrough",
        lambda: _verify_holm_bonferroni(lambda ps: list(ps)),
    )
    killed.append("M11_holm_unadjusted_passthrough")

    # M12: Forged permutation blindness report where exact 1-bit fails to beat crest gate
    bad_perm = dict(perm_res)
    bad_perm["exact_1bit_total_sse"] = float(perm_res["crest_total_sse"]) + 0.1
    expect_mutant_killed(
        "M12_forged_permutation_blindness",
        lambda: _verify_permutation_blindness_result(bad_perm),
    )
    killed.append("M12_forged_permutation_blindness")

    return killed


# ============================================================================
# Leg 2 Oracles & Mutants (10 strict non-vacuous mutations)
# ============================================================================
def _verify_coupon_collector_formula(
    cfg: leg2.ClusterConfig, exp_fn: Callable[[float], float]
) -> None:
    p_single = cfg.top_k / cfg.experts
    f1 = exp_fn(1.0)
    f64 = exp_fn(64.0)
    expected_1 = 1.0 - (1.0 - p_single) ** cfg.t_fwd
    expected_64 = 1.0 - (1.0 - p_single) ** (64.0 * cfg.t_fwd)
    require(abs(f1 - expected_1) < 1e-12, f"Coupon-collector B=1 mismatch: {f1} vs {expected_1}")
    require(abs(f64 - expected_64) < 1e-12, f"Coupon-collector B=64 mismatch: {f64} vs {expected_64}")
    require(0.0 < f1 < f64 < 1.0, f"Coupon-collector bounds violated: f1={f1}, f64={f64}")


def _verify_amdahl_decode_scaling(
    cfg: leg2.ClusterConfig, step_fn: Callable[[float, float, float, bool], float]
) -> None:
    # Speeding up NVFP4 weight bandwidth (alpha_d > 1) must scale d1_expert_fp8_s ONLY,
    # leaving d0_fixed_s and d2_kv (KV read + attention) invariant!
    b = 64.0
    ctx = 4000.0
    t_fp8 = step_fn(b, ctx, 1.0, False)
    t_nvfp4 = step_fn(b, ctx, 2.0, False)
    expected_delta = 0.5 * cfg.d1_expert_fp8_s * cfg.expert_fraction(b)
    actual_delta = t_fp8 - t_nvfp4
    require(
        abs(actual_delta - expected_delta) < 1e-12,
        f"Amdahl d1-only scaling violated: delta={actual_delta} vs expected={expected_delta}",
    )
    # TubeGuard kernel overhead must strictly increase decode step time
    t_with_tg = step_fn(b, ctx, 2.0, True)
    expected_tg = cfg.tubeguard_overhead_s(b)
    require(
        abs((t_with_tg - t_nvfp4) - expected_tg) < 1e-12 and expected_tg > 0.0,
        f"TubeGuard latency accounting broken: diff={t_with_tg - t_nvfp4} vs {expected_tg}",
    )


def _verify_tubeguard_calibration(calib: leg2.TubeGuardCalibration, target_recall: float) -> None:
    rec_10 = calib.recall_at_rate(0.10)
    require(
        abs(rec_10 - target_recall) < 1e-4,
        f"TubeGuard anchor recall mismatch: {rec_10} vs {target_recall}",
    )
    surv_tg = calib.trajectory_survival(0.10, seq_len=64, is_random_null=False)
    surv_null = calib.trajectory_survival(0.10, seq_len=64, is_random_null=True)
    require(
        surv_tg > 5.0 * surv_null,
        f"TubeGuard survival {surv_tg} must strictly beat random null {surv_null} by >5x",
    )
    require(calib.auroc > 0.90, f"Calibration AUROC too low: {calib.auroc}")


def _verify_analytical_crossover(eq: Dict[str, object]) -> None:
    p_star = float(eq["p_star_breakeven"])
    p_kg1 = float(eq["p_star_kg1_135x"])
    mu_d_fp8 = float(eq["mu_d_fp8_rps"])
    mu_d_nvfp4 = float(eq["mu_d_nvfp4_rps"])
    require(mu_d_nvfp4 > mu_d_fp8, "NVFP4 decode rate must exceed FP8 decode rate at alpha_d=1.75")
    require(0.0 < p_kg1 < p_star < 1.0, f"Invalid crossover ordering: p_kg1={p_kg1}, p_star={p_star}")


def _verify_slo_accounting(res: Dict[str, object], slo_ttft_ms: float, slo_tpot_ms: float) -> None:
    pass_rate = float(res["slo_pass_rate"])
    require(0.0 <= pass_rate <= 1.0, f"Invalid SLO pass rate: {pass_rate}")
    # If p95 TTFT or p95 TPOT exceeds the SLO budget, strict SLO pass rate cannot be 1.0
    if float(res["ttft_p95_ms"]) > slo_ttft_ms or float(res["tpot_p95_ms"]) > slo_tpot_ms:
        require(
            pass_rate < 0.951,
            f"Broken SLO accounting: pass_rate={pass_rate} despite p95 latency breach",
        )


def _verify_null_prng_independence(res_null: Dict[str, object], p_esc: float) -> None:
    q = res_null["quality"]
    seeds_surv = list(q["null_5seed_survivals"])
    require(len(seeds_surv) == 5, f"Expected 5 null replicate seeds, got {len(seeds_surv)}")
    require(
        len(set(round(v, 9) for v in seeds_surv)) >= 4,
        f"Degenerate null PRNG streams (correlated/identical seeds): {seeds_surv}",
    )
    emp_rec = float(q["flip_recall"])
    require(
        abs(emp_rec - p_esc) < 0.03,
        f"Biased random null recall {emp_rec} deviates >0.03 from p_esc={p_esc}",
    )


def _verify_receipt_integrity(
    parity_receipt: Dict[str, object],
    leg1_receipt: Dict[str, object],
    leg2_receipt: Dict[str, object],
) -> None:
    # Leg 1 parity & permutation-blindness receipt invariants
    require(parity_receipt["status"] == "PASS", f"Parity status not PASS: {parity_receipt['status']}")
    require(
        int(parity_receipt["total_mismatches"]) == 0,
        f"Non-zero C11/Python mismatches: {parity_receipt['total_mismatches']}",
    )
    require(
        bool(parity_receipt["permutation_blindness_check"]["verified"]),
        "Leg 1 parity receipt permutation_blindness_check not verified",
    )
    # Leg 1 benchmark receipt invariants
    regs = leg1_receipt["regimes"]
    require(len(regs) == 8, f"Expected 8 Leg 1 regimes, got {len(regs)}")
    # Honest destructive-interference check on attention_sink_1sparse
    sink = regs["attention_sink_1sparse"]["arms"]
    require(
        float(sink["braid_mcfwht16_x_4_6"]["rec_rel_l2"])
        > float(sink["fouroversix_4_6"]["rec_rel_l2"]),
        "Receipt missing honest un-gated destructive interference on attention_sink_1sparse",
    )
    require(
        float(sink["braid_joint_1bit_mse_x_4_6"]["rec_rel_l2"])
        < float(sink["fouroversix_4_6"]["rec_rel_l2"]),
        "Joint 1-bit 4/6 should beat 4/6 on attention_sink_1sparse",
    )
    # Leg 2 receipt invariants
    steady = leg2_receipt["traces"]["steady_state_agentic"]
    bursty = leg2_receipt["traces"]["bursty_agentic_phase_shift"]
    longctx = leg2_receipt["traces"]["long_context_prefill_heavy"]
    require(
        steady["kg1_verdict"] == "PASS",
        f"Expected steady_state_agentic PASS, got {steady['kg1_verdict']}",
    )
    require(
        bursty["kg1_verdict"] == "FAIL_OBSTRUCTION_BOUNDARY",
        f"Expected bursty obstruction FAIL_OBSTRUCTION_BOUNDARY, got {bursty['kg1_verdict']}",
    )
    require(
        longctx["kg1_verdict"] == "FAIL_OBSTRUCTION_BOUNDARY",
        f"Expected long_context obstruction FAIL_OBSTRUCTION_BOUNDARY, got {longctx['kg1_verdict']}",
    )
    require(
        float(steady["speedup_3pool_vs_evolvinginfra_sym"]) >= 1.35,
        f"Steady-state speedup {steady['speedup_3pool_vs_evolvinginfra_sym']} < 1.35",
    )
    require(
        float(steady["survival_64tok_ratio_tg_vs_null"]) > 5.0,
        f"TubeGuard vs random null survival ratio too small: {steady['survival_64tok_ratio_tg_vs_null']}",
    )


def run_leg2_mutations() -> List[str]:
    killed: List[str] = []
    cfg = leg2.ClusterConfig()

    # Baseline checks
    _verify_coupon_collector_formula(cfg, cfg.expert_fraction)
    _verify_amdahl_decode_scaling(cfg, cfg.decode_step_s)
    _verify_tubeguard_calibration(leg2.QWEN4_MOE_TG, 0.649606)
    _verify_tubeguard_calibration(leg2.DENSE_8B_TG, 0.581100)
    eq = leg2.analytical_equalizer(
        cfg,
        mean_uncached=1454,
        mean_cached=2381,
        mean_output=338,
        p_esc=0.10,
        alpha_d=1.75,
        kv_sync_esc_s=0.0005,
    )
    _verify_analytical_crossover(eq)

    tr_fast = leg2.generate_trace("steady_state_agentic", seed=1001, duration_s=45.0, target_rps=34.0)
    res_null = leg2.simulate_architecture(
        "Null_Random_Escalation_3Pool",
        tr_fast,
        cfg,
        p_esc=0.10,
        alpha_d=1.75,
        kv_sync_esc_s=0.0005,
    )
    _verify_slo_accounting(res_null, cfg.slo_ttft_s * 1000.0, cfg.slo_tpot_s * 1000.0)
    _verify_null_prng_independence(res_null, 0.10)

    # M13: Corrupted MoE coupon-collector sign (+k/E instead of -k/E)
    expect_mutant_killed(
        "M13_coupon_collector_wrong_sign",
        lambda: _verify_coupon_collector_formula(
            cfg, lambda b: 1.0 - (1.0 + cfg.top_k / cfg.experts) ** b
        ),
    )
    killed.append("M13_coupon_collector_wrong_sign")

    # M14: Amdahl violation (scaling d2 KV read by alpha_d alongside d1)
    def mut_scale_d2(b: float, ctx: float, alpha_d: float, inc_tg: bool) -> float:
        d2 = cfg.d2_kv_per_1k_ctx_s * (ctx / 1000.0)
        t = cfg.d0_fixed_s + (cfg.d1_expert_fp8_s * cfg.expert_fraction(b) + d2 * b) / alpha_d
        return t + (cfg.tubeguard_overhead_s(b) if inc_tg else 0.0)

    expect_mutant_killed(
        "M14_amdahl_d2_scaled_by_alpha",
        lambda: _verify_amdahl_decode_scaling(cfg, mut_scale_d2),
    )
    killed.append("M14_amdahl_d2_scaled_by_alpha")

    # M15: Omitted TubeGuard kernel latency overhead
    expect_mutant_killed(
        "M15_omitted_tubeguard_latency",
        lambda: _verify_amdahl_decode_scaling(
            cfg, lambda b, ctx, a, _tg: cfg.decode_step_s(b, ctx, a, False)
        ),
    )
    killed.append("M15_omitted_tubeguard_latency")

    # M16: Forged TubeGuard AUROC / mismatched recall anchor
    forged_tg = dataclasses.replace(leg2.QWEN4_MOE_TG, auroc=0.55, binormal_a=0.1, binormal_b=1.0)
    expect_mutant_killed(
        "M16_forged_tubeguard_auroc",
        lambda: _verify_tubeguard_calibration(forged_tg, 0.649606),
    )
    killed.append("M16_forged_tubeguard_auroc")

    # M17: Random null falsely promoted to TubeGuard survival (collapsed separation)
    mut_no_sep = dataclasses.replace(leg2.QWEN4_MOE_TG, binormal_a=0.0, binormal_b=1.0)
    expect_mutant_killed(
        "M17_collapsed_tg_vs_null_separation",
        lambda: _verify_tubeguard_calibration(mut_no_sep, 0.649606),
    )
    killed.append("M17_collapsed_tg_vs_null_separation")

    # M18: Broken analytical crossover sign (negated p_star)
    bad_eq = dict(eq)
    bad_eq["p_star_breakeven"] = -float(eq["p_star_breakeven"])
    expect_mutant_killed(
        "M18_broken_crossover_sign",
        lambda: _verify_analytical_crossover(bad_eq),
    )
    killed.append("M18_broken_crossover_sign")

    # M19: Broken SLO accounting (reporting pass_rate=1.0 despite TPOT p95 breach)
    bad_slo = dict(res_null)
    bad_slo["tpot_p95_ms"] = cfg.slo_tpot_s * 1000.0 + 15.0
    bad_slo["slo_pass_rate"] = 1.0
    expect_mutant_killed(
        "M19_broken_slo_accounting",
        lambda: _verify_slo_accounting(bad_slo, cfg.slo_ttft_s * 1000.0, cfg.slo_tpot_s * 1000.0),
    )
    killed.append("M19_broken_slo_accounting")

    # M20: Correlated/identical null PRNG streams (catching the Weyl stride regression)
    bad_null_prng = dict(res_null)
    bad_null_prng["quality"] = dict(res_null["quality"])
    bad_null_prng["quality"]["null_5seed_survivals"] = [0.025, 0.025, 0.025, 0.025, 0.025]
    expect_mutant_killed(
        "M20_correlated_null_prng_streams",
        lambda: _verify_null_prng_independence(bad_null_prng, 0.10),
    )
    killed.append("M20_correlated_null_prng_streams")

    # Receipt integrity checks + 2 tampered-receipt mutants (if receipts are present on disk)
    parity_path = RECEIPTS_DIR / "leg1_bitexact_parity.json"
    leg1_path = RECEIPTS_DIR / "leg1_fouroversix_mcfwht_braid.json"
    leg2_path = RECEIPTS_DIR / "leg2_3pool_pd_tubeguard_sim.json"
    if parity_path.exists() and leg1_path.exists() and leg2_path.exists():
        rp = json.loads(parity_path.read_text(encoding="utf-8"))
        r1 = json.loads(leg1_path.read_text(encoding="utf-8"))
        r2 = json.loads(leg2_path.read_text(encoding="utf-8"))
        _verify_receipt_integrity(rp, r1, r2)

        # M21: Tampered Leg 1 receipt hiding un-gated destructive interference
        r1_tampered = json.loads(leg1_path.read_text(encoding="utf-8"))
        r1_tampered["regimes"]["attention_sink_1sparse"]["arms"]["braid_mcfwht16_x_4_6"]["rec_rel_l2"] = 0.050
        expect_mutant_killed(
            "M21_tampered_leg1_hiding_interference",
            lambda: _verify_receipt_integrity(rp, r1_tampered, r2),
        )
        killed.append("M21_tampered_leg1_hiding_interference")

        # M22: Tampered Leg 2 receipt claiming PASS on bursty weight-asymmetry obstruction
        r2_tampered = json.loads(leg2_path.read_text(encoding="utf-8"))
        r2_tampered["traces"]["bursty_agentic_phase_shift"]["kg1_verdict"] = "PASS"
        expect_mutant_killed(
            "M22_tampered_leg2_hiding_obstruction",
            lambda: _verify_receipt_integrity(rp, r1, r2_tampered),
        )
        killed.append("M22_tampered_leg2_hiding_obstruction")

    return killed


def main() -> int:
    killed_1 = run_leg1_mutations()
    killed_2 = run_leg2_mutations()
    all_killed = killed_1 + killed_2
    require(len(all_killed) >= 20, f"Expected >=20 strict mutations killed, got {len(all_killed)}")
    summary = {
        "status": "PASS",
        "leg1_mutants_killed": len(killed_1),
        "leg2_mutants_killed": len(killed_2),
        "total_mutants_killed": len(all_killed),
        "mutants": all_killed,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
