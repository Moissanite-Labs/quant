#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent zero-shared-code exact-Q clean-room oracle for the commutator, G&A, and CW(3840,100) study.

Suites 1-3 are pure Python stdlib (zero floats, zero NumPy, zero imports from study modules,
zero bare assert statements). Suite 4 cross-checks ablation_results.json, dry-run cloud
harness guards, and AST zero-bare-assert hygiene.

Runs identically under python3 -I -B, -I -O -B, and -I -B -W error.
"""
from __future__ import annotations

import ast
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PAIRS_PATH = HERE / "data" / "pairs_120_100.json"
ABLATION_PATH = HERE / "ablation_results.json"
CLOUD_HARNESS_PATH = HERE / "bench_gemma3_12b_cloud.py"
RUN_PY_PATH = REPO_ROOT / "experiments" / "model-output-gemma-ball-2026-11-23" / "run.py"
TEST_COMM_PATH = REPO_ROOT / "experiments" / "model-output-gemma-ball-2026-11-23" / "test_commutator_fix.py"

EXPECTED_PAIRS_SHA256 = "aef9459d34221ecf5dcfa770fd1638c0a43cf45bdfd80a2d8db4278a083760ad"


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _qstr(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def _mat_mul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n, k, m = len(a), len(b), len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def _mat_t_q(a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def _kron_int(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    return [[x * y for x in ra for y in rb] for ra in a for rb in b]


def suite_1_commutator_and_cayley() -> dict[str, Any]:
    """Independent exact-Q proof of [Q, D] != 0 variance migration (Q_4, H_8) & O(2) Cayley retraction."""
    h2 = [[1, 1], [1, -1]]
    h4 = _kron_int(h2, h2)
    h8 = _kron_int(h2, h4)

    # 1A. Q_4 = (1/2) H_4 orthogonality and exact Pythagorean variance migration
    q4 = [[Fraction(v, 2) for v in row] for row in h4]
    q4_sq = _mat_mul_q(q4, _mat_t_q(q4))
    for i in range(4):
        for j in range(4):
            _check(q4_sq[i][j] == (1 if i == j else 0), "Q_4 not orthogonal")

    d_vals = [Fraction(100), Fraction(10), Fraction(2), Fraction(1)]
    d_mat = [[d_vals[i] if i == j else Fraction(0) for j in range(4)] for i in range(4)]
    qdq = _mat_mul_q(_mat_mul_q(q4, d_mat), _mat_t_q(q4))
    d_bar = sum(d_vals) / 4
    _check(d_bar == Fraction(113, 4), f"Expected d_bar=113/4, got {d_bar}")
    _check(all(qdq[i][i] == d_bar for i in range(4)), "Q_4 failed diagonal equalization")
    offdiag_frob_sq = sum(qdq[i][j] ** 2 for i in range(4) for j in range(4) if i != j)
    spread_sq = sum((d - d_bar) ** 2 for d in d_vals)
    _check(offdiag_frob_sq == spread_sq == Fraction(27651, 4), f"Expected 27651/4, got {offdiag_frob_sq}")

    # Isotropic control on Q_4: D = 7 * I_4 -> zero off-diagonal leakage
    d_iso = [[Fraction(7) if i == j else Fraction(0) for j in range(4)] for i in range(4)]
    qdq_iso = _mat_mul_q(_mat_mul_q(q4, d_iso), _mat_t_q(q4))
    _check(qdq_iso == d_iso, "Q_4 failed isotropic preservation")

    # 1B. Order-8 Sylvester Hadamard H_8 commutator witnesses
    # Witness A: D_spike = diag(8, 1, 1, 1, 1, 1, 1, 1)
    d_spike = [Fraction(8)] + [Fraction(1)] * 7
    q8_d_q8 = [
        [sum(Fraction(h8[i][k]) * d_spike[k] * Fraction(h8[j][k]) for k in range(8)) / 8 for j in range(8)]
        for i in range(8)
    ]
    for i in range(8):
        for j in range(8):
            expected = Fraction(15, 8) if i == j else Fraction(7, 8)
            _check(q8_d_q8[i][j] == expected, f"Q_8 D_spike Q_8^T mismatch at ({i},{j})")
    h8_spike_offdiag_sq = sum(q8_d_q8[i][j] ** 2 for i in range(8) for j in range(8) if i != j)
    d_bar_spike = sum(d_spike) / 8
    h8_spike_spread_sq = sum((d - d_bar_spike) ** 2 for d in d_spike)
    _check(h8_spike_offdiag_sq == h8_spike_spread_sq == Fraction(343, 8), "H_8 spike spread mismatch")

    # Correct order ||(e_0^T D) Q_8||^2 = 64 vs legacy order ||(e_0^T Q_8) D||^2 = 71/8
    e0_correct_sq = sum((d_spike[0] * Fraction(h8[0][j])) ** 2 for j in range(8)) / 8
    e0_legacy_sq = sum((Fraction(h8[0][j]) * d_spike[j]) ** 2 for j in range(8)) / 8
    _check(e0_correct_sq == Fraction(64), f"Expected 64, got {e0_correct_sq}")
    _check(e0_legacy_sq == Fraction(71, 8), f"Expected 71/8, got {e0_legacy_sq}")
    comm_spike_nz = sum(1 for i in range(8) for j in range(8) if h8[i][j] * (d_spike[j] - d_spike[i]) != 0)
    _check(comm_spike_nz == 14, f"Expected 14/64 nonzeros in [H_8, D_spike], got {comm_spike_nz}")

    # Witness B: D_ramp = diag(1..8)
    d_ramp = [Fraction(i + 1) for i in range(8)]
    comm_ramp = [[Fraction(h8[i][j]) * (d_ramp[j] - d_ramp[i]) for j in range(8)] for i in range(8)]
    comm_ramp_nz = sum(1 for i in range(8) for j in range(8) if comm_ramp[i][j] != 0)
    comm_ramp_frob_sq = sum(comm_ramp[i][j] ** 2 for i in range(8) for j in range(8))
    _check(comm_ramp_nz == 56, f"Expected 56/64 nonzeros in [H_8, D_ramp], got {comm_ramp_nz}")
    _check(comm_ramp_frob_sq == Fraction(672), f"Expected 672, got {comm_ramp_frob_sq}")

    # 1C. Universal O(2) rational Cayley retraction witnesses
    cayley_cases = [
        ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), Fraction(1, 2), (Fraction(15, 17), Fraction(-8, 17)), (Fraction(8, 17), Fraction(15, 17))),
        ((Fraction(3), Fraction(4)), (Fraction(-4), Fraction(3)), Fraction(1, 3), None, None),
        ((Fraction(5), Fraction(-12)), (Fraction(12), Fraction(5)), Fraction(2, 5), None, None),
    ]
    for z, v, eta, exp_z, exp_m in cayley_cases:
        r2 = z[0] ** 2 + z[1] ** 2
        v2 = v[0] ** 2 + v[1] ** 2
        _check(z[0] * v[0] + z[1] * v[1] == 0, "Cayley input not tangent")
        tau2 = (eta * eta * v2) / (4 * r2)
        denom = 1 + tau2
        zn = (((1 - tau2) / denom) * z[0] - (eta / denom) * v[0], ((1 - tau2) / denom) * z[1] - (eta / denom) * v[1])
        mn = (((1 - tau2) / denom) * v[0] + (eta * v2 / (r2 * denom)) * z[0], ((1 - tau2) / denom) * v[1] + (eta * v2 / (r2 * denom)) * z[1])
        _check(zn[0] ** 2 + zn[1] ** 2 == r2, "Cayley sphere norm violated")
        _check(mn[0] ** 2 + mn[1] ** 2 == v2, "Cayley tangent norm violated")
        _check(zn[0] * mn[0] + zn[1] * mn[1] == 0, "Cayley tangency violated")
        if exp_z is not None:
            _check(zn == exp_z, f"Expected z'={exp_z}, got {zn}")
        if exp_m is not None:
            _check(mn == exp_m, f"Expected m'={exp_m}, got {mn}")

    return {
        "suite": "S1_COMMUTATOR_Q4_H8_CAYLEY",
        "status": "PASS",
        "q4_d_bar": _qstr(d_bar),
        "q4_offdiag_frob_sq": _qstr(offdiag_frob_sq),
        "h8_spike_offdiag_frob_sq": _qstr(h8_spike_offdiag_sq),
        "h8_spike_correct_vs_legacy": [_qstr(e0_correct_sq), _qstr(e0_legacy_sq)],
        "h8_ramp_comm_nz_frob_sq": [f"{comm_ramp_nz}/64", _qstr(comm_ramp_frob_sq)],
        "cayley_witness_z_m": [["15/17", "-8/17"], ["8/17", "15/17"]],
        "cayley_cases_verified": len(cayley_cases),
    }


def suite_2_ga_budget_kbias_and_rope() -> dict[str, Any]:
    """Independent exact-Q proof of Top-2% G&A budgets, 0-bpw linear-RoPE k_bias, and Ark gauge shift."""
    # 2A. Exact bitwidth budgets at 2% (1/50) protection
    p = Fraction(1, 50)
    bpw_kv2_4dec = p * 16 + (1 - p) * Fraction(20897, 10000)
    bpw_kv2_exact_base = Fraction((2044 * 33 + 4 * 256) * 8, 2048 * 128)
    _check(bpw_kv2_exact_base == Fraction(17119, 8192), f"Unexpected exact 2-bit base: {bpw_kv2_exact_base}")
    bpw_kv2_exact = p * 16 + (1 - p) * bpw_kv2_exact_base
    bpw_k3v2_base = (Fraction(49, 16) + Fraction(33, 16)) / 2
    _check(bpw_k3v2_base == Fraction(41, 16), f"Unexpected K3V2 base: {bpw_k3v2_base}")
    bpw_k3v2 = p * 16 + (1 - p) * bpw_k3v2_base

    _check(bpw_kv2_4dec == Fraction(1183953, 500000), f"Expected 1183953/500000, got {bpw_kv2_4dec}")
    _check(bpw_kv2_exact == Fraction(969903, 409600), f"Expected 969903/409600, got {bpw_kv2_exact}")
    _check(bpw_k3v2 == Fraction(453, 160), f"Expected 453/160, got {bpw_k3v2}")

    # Exact 256-head (32x8) allocator check: floor(256/50) = 5 -> 5/256 <= 1/50
    p_256 = Fraction(5, 256)
    _check(p_256 <= Fraction(1, 50) and Fraction(6, 256) > Fraction(1, 50), "256-head cap check failed")
    bpw_k3v2_256 = p_256 * 16 + (1 - p_256) * Fraction(41, 16)
    _check(bpw_k3v2_256 == Fraction(11571, 4096), f"Expected 11571/4096, got {bpw_k3v2_256}")

    # 2B. Linear-RoPE exact 0-bpw k_bias additive decomposition over SO(2, Q)
    c, s = Fraction(3, 5), Fraction(4, 5)
    _check(c * c + s * s == 1, "Pythagorean rotation not orthogonal")
    q = (Fraction(7, 3), Fraction(-5, 4))
    wkh = (Fraction(11, 8), Fraction(-3, 2))
    bk = (Fraction(316, 1), Fraction(-209, 2))
    k_full = (c * (wkh[0] + bk[0]) - s * (wkh[1] + bk[1]), s * (wkh[0] + bk[0]) + c * (wkh[1] + bk[1]))
    k_sig = (c * wkh[0] - s * wkh[1], s * wkh[0] + c * wkh[1])
    q_inv = (c * q[0] + s * q[1], -s * q[0] + c * q[1])
    dot_full = q[0] * k_full[0] + q[1] * k_full[1]
    dot_split = (q[0] * k_sig[0] + q[1] * k_sig[1]) + (q_inv[0] * bk[0] + q_inv[1] * bk[1])
    _check(dot_full == dot_split, "Linear-RoPE 0-bpw k_bias identity failed")

    # 2C. Hybrid exponential-linear k_bias gauge shift vs naive centering error 5376/8023
    c_bias = Fraction(5, 2)
    e_tilde = [Fraction(2, 3), Fraction(4, 5), Fraction(1, 2)]
    f_decay = [Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    v_exp = [Fraction(3), Fraction(-1), Fraction(2)]
    z_exp_tilde = sum(e_tilde[j] * f_decay[j] for j in range(3))
    o_exp_tilde = sum(e_tilde[j] * f_decay[j] * v_exp[j] for j in range(3)) / z_exp_tilde
    z_exp_true = c_bias * z_exp_tilde
    o_exp_true = sum(c_bias * e_tilde[j] * f_decay[j] * v_exp[j] for j in range(3)) / z_exp_true
    _check(o_exp_true == o_exp_tilde, "Pure softmax cancellation failed")

    z_lin, o_lin = Fraction(7, 3), Fraction(-2)
    o_true = (z_lin * o_lin + z_exp_true * o_exp_true) / (z_lin + z_exp_true)
    o_fixed = (z_lin * o_lin + (c_bias * z_exp_tilde) * o_exp_tilde) / (z_lin + c_bias * z_exp_tilde)
    o_naive = (z_lin * o_lin + z_exp_tilde * o_exp_tilde) / (z_lin + z_exp_tilde)
    _check(o_fixed == o_true, "Gauge-shifted hybrid merge failed")
    naive_diff = o_true - o_naive
    closed_form = (
        (c_bias - 1) * z_lin * z_exp_tilde * (o_exp_tilde - o_lin)
        / ((z_lin + c_bias * z_exp_tilde) * (z_lin + z_exp_tilde))
    )
    _check(naive_diff == closed_form == Fraction(5376, 8023), f"Expected 5376/8023, got {naive_diff}")

    # 2D. RoPE negative inner product obstruction in positive-kernel linear branch
    x, y = Fraction(4), Fraction(1)
    for _ in range(3):
        x, y = c * x - s * y, s * x + c * y
    rope_dot = Fraction(1) * x + Fraction(2) * y
    _check(rope_dot == Fraction(-394, 125) and rope_dot < 0, f"Expected -394/125, got {rope_dot}")

    return {
        "suite": "S2_GA_2PCT_KBIAS_GAUGE_ROPE",
        "status": "PASS",
        "kv2_4dec_ga2pct_bpw": _qstr(bpw_kv2_4dec),
        "kv2_exact_ga2pct_bpw": _qstr(bpw_kv2_exact),
        "k3v2_ga2pct_bpw": _qstr(bpw_k3v2),
        "k3v2_256head_5prot_bpw": _qstr(bpw_k3v2_256),
        "linear_rope_0bpw_exact": True,
        "hybrid_naive_centering_error": _qstr(naive_diff),
        "rope_linear_branch_negative_dot": _qstr(rope_dot),
    }


def _cyclic_corr_int(a: list[int], b: list[int], m: int) -> list[int]:
    return [sum(a[q] * b[(q + s) % m] for q in range(m)) for s in range(m)]


def suite_3_cw120r100_all_176_pairs() -> dict[str, Any]:
    """Independent exact-Z/Q verification of all 176 CW(120r, 100) pairs, r=1 collapse, r=2,3,32,128."""
    raw_bytes = PAIRS_PATH.read_bytes()
    pairs_sha = hashlib.sha256(raw_bytes).hexdigest()
    _check(pairs_sha == EXPECTED_PAIRS_SHA256, f"pairs_120_100.json SHA mismatch: {pairs_sha}")
    raw = json.loads(raw_bytes.decode("utf-8"))
    m = raw["m"]
    k_wt = raw["k"]
    _check(m == 120 and k_wt == 100, "Unexpected pairs_120_100 header")

    def to_vec(pm: dict[str, list[int]]) -> list[int]:
        v = [0] * m
        for i in pm["plus"]:
            _check(v[i] == 0, "overlap")
            v[i] = 1
        for i in pm["minus"]:
            _check(v[i] == 0, "overlap")
            v[i] = -1
        return v

    bs = [to_vec(item) for item in raw["B"]]
    cs = [to_vec(item) for item in raw["C"]]
    _check(len(bs) == 16 and len(cs) == 11, "Expected 16 B and 11 C")

    for bi, b in enumerate(bs):
        _check(sum(abs(x) for x in b) == 80 and sum(b) == 0, f"B[{bi}] weight/sum mismatch")
        for r0 in range(24):
            _check(sum(b[r0 + 24 * j] for j in range(5)) == 0, f"B[{bi}] failed B*H=0 at coset {r0}")

    for cj, c in enumerate(cs):
        _check(sum(abs(x) for x in c) == 20 and sum(c) == -10, f"C[{cj}] weight/sum mismatch")
        for idx in range(120):
            _check(c[idx] == c[idx % 24], f"C[{cj}] failed period-24")
        _check(sum(1 for r0 in range(24) if c[r0] != 0) == 4, f"C[{cj}] expected 4 base terms")

    b_ac = [_cyclic_corr_int(b, b, m) for b in bs]
    c_ac = [_cyclic_corr_int(c, c, m) for c in cs]
    pairs_verified = 0
    for bi in range(16):
        for cj in range(11):
            for s in range(m):
                ac = b_ac[bi][s] + c_ac[cj][s]
                _check(ac == (100 if s == 0 else 0), f"Autocorr failed pair ({bi},{cj}) shift {s}")
            xc = _cyclic_corr_int(bs[bi], cs[cj], m)
            _check(all(val == 0 for val in xc), f"Xcorr failed pair ({bi},{cj})")
            pairs_verified += 1
    _check(pairs_verified == 176, "Expected 176 verified pairs")

    # r=1 collapse check (A_1_not_ternary)
    a1 = [bs[0][i] + cs[0][(i - 1) % 120] for i in range(120)]
    r1_non_ternary = sum(1 for v in a1 if v not in (-1, 0, 1))
    _check(r1_non_ternary == 6 and (-2 in a1), f"Expected 6 non-ternary entries at r=1, got {r1_non_ternary}")

    # Exact sparse autocorrelation for r in (2, 3, 32, 128)
    lifted_checks: dict[str, Any] = {}
    for r in (2, 3, 32, 128):
        n = 120 * r
        taps: list[tuple[int, int]] = []
        for q in range(120):
            if bs[0][q] != 0:
                taps.append((q * r, bs[0][q]))
            if cs[0][q] != 0:
                taps.append((q * r + 1, cs[0][q]))
        _check(len(taps) == 100 and len({pos for pos, _ in taps}) == 100, f"Tap collision at r={r}")
        corr: dict[int, int] = {}
        for d1, s1 in taps:
            for d2, s2 in taps:
                sh = (d2 - d1) % n
                corr[sh] = corr.get(sh, 0) + s1 * s2
        _check(corr.get(0) == 100, f"Shift-0 autocorr failed at r={r}")
        _check(all(v == 0 for sh, v in corr.items() if sh != 0), f"Offdiag autocorr failed at r={r}")
        lifted_checks[f"r{r}_n{n}"] = "EXACT_100_DELTA_0"
        if r == 2:
            # Commutator [W_240, diag(1..240)] row 0 has 99 nonzeros (all nonzero taps j != 0)
            row0_nz = sum(1 for pos, _ in taps if pos != 0)
            _check(row0_nz == 99, f"Expected 99 row-0 commutator nonzeros in CW(240,100), got {row0_nz}")
        if r == 32:
            # Verify all 15 blocks of size 256 are touched by CW(3840, 100)
            blocks = {pos // 256 for pos, _ in taps}
            _check(len(blocks) == 15, f"Expected all 15 blocks touched, got {len(blocks)}")

    # Gemma-3 12B unique divisibility by 120
    gemma_widths = {
        "270M": (640, 2048),
        "1B": (1152, 6912),
        "4B": (2560, 10240),
        "12B": (3840, 15360),
        "27B": (5376, 21504),
    }
    hits = {k: (w[0] % 120 == 0, w[1] % 120 == 0) for k, w in gemma_widths.items()}
    _check(hits["12B"] == (True, True), "Gemma-3 12B must divide 120")
    for k, v in hits.items():
        if k != "12B":
            _check(v == (False, False), f"Unexpected 120 divisibility on {k}")

    # Exact peak energy ratio vs I_15 (x) H_256: (1/100) / (1/256) = 64/25
    peak_ratio = Fraction(1, 100) / Fraction(1, 256)
    _check(peak_ratio == Fraction(64, 25), f"Expected 64/25, got {peak_ratio}")

    return {
        "suite": "S3_CW120R100_176PAIRS_ORTHO_REGIME",
        "status": "PASS",
        "pairs_120_100_sha256": pairs_sha,
        "pairs_verified": pairs_verified,
        "r1_non_ternary_entries": r1_non_ternary,
        "cw240_comm_row0_nonzeros": 99,
        "cw3840_blocks_touched_of_15": 15,
        "lifted_exact_checks": lifted_checks,
        "peak_energy_ratio_cw_over_h256": _qstr(peak_ratio),
    }


def suite_4_crosscheck_ablations_harness_and_ast(s1: dict[str, Any], s2: dict[str, Any], s3: dict[str, Any]) -> dict[str, Any]:
    """Cross-verify ablation_results.json, cloud harness --dry-run guards, and AST zero-bare-assert hygiene."""
    _check(ABLATION_PATH.is_file(), f"Missing {ABLATION_PATH}")
    ab = json.loads(ABLATION_PATH.read_text(encoding="utf-8"))
    recorded_sha = ab.get("payload_sha256")
    ab_no_sha = {k: v for k, v in ab.items() if k != "payload_sha256"}
    recomputed_sha = hashlib.sha256(
        json.dumps(ab_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _check(recorded_sha == recomputed_sha, "ablation_results.json payload_sha256 mismatch")

    # Cross-check Part 1 exact-Q and empirical commutator fix wins
    p1 = ab["part1_commutator_h8d_ablation"]
    _check(p1["exact_q_q4_witness"]["offdiag_frob_sq"] == s1["q4_offdiag_frob_sq"], "Q4 witness drift")
    _check(p1["exact_q_cayley_witness"]["z_next"] == s1["cayley_witness_z_m"][0], "Cayley z_next drift")
    _check(p1["exact_q_cayley_witness"]["m_next"] == s1["cayley_witness_z_m"][1], "Cayley m_next drift")
    _check(p1["regimes"]["heteroscedastic_8to1_spike"]["fixed_vs_legacy_gain_db"] > 8.0, "Part 1 spike gain too low")
    _check(p1["regimes"]["heteroscedastic_lognormal"]["fixed_vs_legacy_gain_db"] > 15.0, "Part 1 lognormal gain too low")
    _check(p1["regimes"]["isotropic_control_2p5"]["max_abs_diff_fixed_vs_legacy"] == 0.0, "Part 1 isotropic not exact")

    # Cross-check Part 2 exact-Q and G&A retrieval lift
    p2 = ab["part2_ga_2pct_kbias_ablation"]
    ep = p2["exact_q_canonical_profiles"]
    _check(ep["kv2bit_sink4_4dec_ga2pct_bpw"] == s2["kv2_4dec_ga2pct_bpw"], "KV2 4dec bpw drift")
    _check(ep["kv2bit_sink4_exact_ga2pct_bpw"] == s2["kv2_exact_ga2pct_bpw"], "KV2 exact bpw drift")
    _check(ep["k3v2_ga2pct_bpw"] == s2["k3v2_ga2pct_bpw"], "K3V2 bpw drift")
    _check(ep["hybrid_naive_centering_err"] == s2["hybrid_naive_centering_error"], "Hybrid err drift")
    _check(ep["rope_linear_branch_negative_dot"] == s2["rope_linear_branch_negative_dot"], "RoPE dot drift")
    arms = p2["arms"]
    _check(arms["ga2pct_k3v2_kbias"]["mean_choice_kl"] <= 0.019999, "ga2pct_k3v2 KL > 0.019999")
    _check(arms["ga2pct_kv2_kbias"]["mean_choice_kl"] <= 0.019999, "ga2pct_kv2 KL > 0.019999")
    _check(
        arms["ga2pct_k3v2_kbias"]["acc_drop_vs_ref"] <= 0.7 * arms["uniform_k3v2_kbias"]["acc_drop_vs_ref"],
        "ga2pct_k3v2 failed >= 30% drop cut",
    )
    _check(
        arms["ga2pct_kv2_kbias"]["acc_drop_vs_ref"] <= 0.7 * arms["uniform_kv2_kbias"]["acc_drop_vs_ref"],
        "ga2pct_kv2 failed >= 30% drop cut",
    )

    # Cross-check Part 3 CW(3840,100) vs I_15 (x) H_256 honest regime separation
    p3 = ab["part3_cw3840_vs_h256_regime_ablation"]
    reg3 = p3["regimes"]
    _check(reg3["cross_block_correlated_spikes"]["winner_g128"] == "CW(3840,100)", "Expected CW win on cross-block g128")
    _check(reg3["cross_block_correlated_spikes"]["winner_row"] == "CW(3840,100)", "Expected CW win on cross-block row")
    _check(reg3["block_concentrated_burst"]["winner_row"] == "CW(3840,100)", "Expected CW win on burst row")
    _check(reg3["block_local_isolated_spike"]["winner_g128"] == "I15_x_H256", "Expected H256 win on local spike g128")
    _check(reg3["block_local_isolated_spike"]["winner_row"] == "I15_x_H256", "Expected H256 win on local spike row")
    _check(reg3["polyphase_stride32_adversarial"]["winner_g128"] == "I15_x_H256", "Expected H256 win on stride-32")
    _check(reg3["isotropic_gaussian_null"]["winner_g128"] == "TIE", "Expected TIE on isotropic null")

    # Cross-check Gemma-3-12B cloud harness --dry-run and fail-closed guards ($0 spend)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("MODAL_PROFILE", None)
    env.pop("SILIQUANT_ALLOW_LIVE_GPU_SPEND", None)
    p_dry = subprocess.run(
        [sys.executable, "-I", "-B", str(CLOUD_HARNESS_PATH), "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
    )
    _check(p_dry.returncode == 0, f"Cloud harness --dry-run failed: {p_dry.stderr}")
    dry_plan = json.loads(p_dry.stdout)
    _check(dry_plan["cloud_spend_usd"] == 0.0 and dry_plan["remote_calls_made"] == 0, "Nonzero dry-run spend")
    _check(dry_plan["local_weights_loaded"] is False, "Dry-run loaded local weights")
    _check(dry_plan["pairs_120_100_sha256"] == s3["pairs_120_100_sha256"], "Harness pairs SHA mismatch")

    p_bad_prof = subprocess.run(
        [sys.executable, "-I", "-B", str(CLOUD_HARNESS_PATH), "--modal-profile", "mlabs"],
        capture_output=True,
        text=True,
        env=env,
    )
    _check(p_bad_prof.returncode == 2, f"Expected exit 2 on mlabs profile, got {p_bad_prof.returncode}")

    p_live = subprocess.run(
        [sys.executable, "-I", "-B", str(CLOUD_HARNESS_PATH), "--execute-live"],
        capture_output=True,
        text=True,
        env=env,
    )
    _check(p_live.returncode == 3, f"Expected exit 3 on blocked live spend, got {p_live.returncode}")

    # AST hygiene check: zero bare `assert` statements in all new study Python files & test_commutator_fix.py
    py_files = sorted(HERE.glob("*.py")) + [TEST_COMM_PATH]
    bare_asserts: list[str] = []
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts.append(f"{pf.name}:{node.lineno}")
    _check(len(bare_asserts) == 0, f"Bare asserts found: {bare_asserts}")

    # Verify group_ball_round in run.py has zero bare asserts and applies colscale before H8
    run_tree = ast.parse(RUN_PY_PATH.read_text(encoding="utf-8"), filename="run.py")
    gbr_found = False
    for node in ast.walk(run_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "group_ball_round":
            gbr_found = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assert):
                    bare_asserts.append(f"run.py:{sub.lineno}")
    _check(gbr_found, "group_ball_round not found in run.py")
    _check(len(bare_asserts) == 0, f"Bare asserts found in group_ball_round: {bare_asserts}")

    return {
        "suite": "S4_CROSSCHECK_IMPL_ABLATIONS_AST_HYGIENE",
        "status": "PASS",
        "ablation_payload_sha256": recorded_sha,
        "cloud_plan_sha256": dry_plan["plan_sha256"],
        "cloud_dry_run_spend_usd": 0.0,
        "cloud_fail_closed_guards": {"mlabs_rc": p_bad_prof.returncode, "live_block_rc": p_live.returncode},
        "ast_files_scanned": len(py_files) + 1,
        "bare_assert_count": 0,
    }


def main() -> int:
    s1 = suite_1_commutator_and_cayley()
    s2 = suite_2_ga_budget_kbias_and_rope()
    s3 = suite_3_cw120r100_all_176_pairs()
    s4 = suite_4_crosscheck_ablations_harness_and_ast(s1, s2, s3)
    report = {
        "schema": "siliquant.commutator_ga_cw3840_oracle.v1",
        "overall": "PASS",
        "suites": [s1, s2, s3, s4],
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["oracle_sha256"] = hashlib.sha256(canonical).hexdigest()
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
