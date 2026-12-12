#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Heteroscedastic diagonal-orthogonal commutator analysis ([Q, D] != 0) and Cayley retraction.

Provides:
  1. Exact-Q (fractions.Fraction) Pythagorean variance-migration computation for Q_4 = (1/2) H_4
     and order-8 Sylvester Hadamard conjugation Q_8 D Q_8^T, matching the machine-checked
     identities in Foundation-0/math0#82 (HeteroscedasticCommutator.lean).
  2. Exact rational O(2) Cayley retraction preserving ||z'||^2 = R^2.
  3. Controlled NumPy ablation comparing the fixed pre-rotation scaling order ((W D) H_8)
     against the legacy non-commuting order ((W H_8) D) on group_ball_round.
"""
from __future__ import annotations

from fractions import Fraction
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def sylvester_hadamard_int(order: int) -> list[list[int]]:
    """Construct unscaled Sylvester Hadamard matrix H_order with entries in {-1, +1}."""
    _require(order >= 1 and (order & (order - 1)) == 0, f"order must be a power of 2, got {order}")
    h: list[list[int]] = [[1]]
    while len(h) < order:
        h = [row + row for row in h] + [row + [-v for v in row] for row in h]
    return h


def q4_conjugation_exact(d_vals: tuple[Fraction, Fraction, Fraction, Fraction]) -> dict[str, Any]:
    """Exact-Q conjugation Q_4 D Q_4^T for Q_4 = (1/2) H_4 and diagonal D = diag(d_vals)."""
    _require(len(d_vals) == 4, "d_vals must have length 4")
    h4 = sylvester_hadamard_int(4)
    q4 = [[Fraction(v, 2) for v in row] for row in h4]
    qdq = [
        [sum(q4[i][k] * d_vals[k] * q4[j][k] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]
    d_bar = sum(d_vals) / 4
    diag_entries = [qdq[i][i] for i in range(4)]
    offdiag_frob_sq = sum(qdq[i][j] * qdq[i][j] for i in range(4) for j in range(4) if i != j)
    diag_spread_sq = sum((d - d_bar) * (d - d_bar) for d in d_vals)
    _require(all(v == d_bar for v in diag_entries), "Q_4 diagonal equalization failed")
    _require(offdiag_frob_sq == diag_spread_sq, "Pythagorean variance-migration identity failed")
    return {
        "d_vals": [frac_str(d) for d in d_vals],
        "d_bar": frac_str(d_bar),
        "diag_all_equal_d_bar": True,
        "offdiag_frob_sq": frac_str(offdiag_frob_sq),
        "diag_spread_sq": frac_str(diag_spread_sq),
        "pythagorean_identity_exact": offdiag_frob_sq == diag_spread_sq,
    }


def h8_commutator_witness_exact() -> dict[str, Any]:
    """Exact-Q commutator witnesses for order-8 Sylvester Hadamard H_8 (Q_8 = H_8 / sqrt(8)).

    Witness A (one loud column): D = diag(8, 1, 1, 1, 1, 1, 1, 1).
      - Q_8 D Q_8^T = I_8 + (7/8) J_8 (every off-diagonal entry is 7/8; 56/64 off-diagonal nonzeros).
      - True D-weighted squared norm of e_0^T under correct order (e_0^T D) Q_8: ||e_0^T D Q_8||^2 = 64.
      - Corrupted squared norm of e_0^T under legacy order (e_0^T Q_8) D: ||e_0^T Q_8 D||^2 = 71/8.
      - Off-diagonal Frobenius norm squared of Q_8 D Q_8^T: 56 * (7/8)^2 = 343/8 == sum (d_i - d_bar)^2.
    Witness B (monotone ramp): D_ramp = diag(1, 2, 3, 4, 5, 6, 7, 8) with unscaled H_8.
      - Commutator [H_8, D_ramp] = H_8 D_ramp - D_ramp H_8 has 56/64 nonzeros and ||[H_8, D_ramp]||_F^2 = 672.
    """
    h8 = sylvester_hadamard_int(8)
    d_spike = [Fraction(8)] + [Fraction(1)] * 7
    # Q_8 D Q_8^T = (1/8) H_8 D H_8^T (exact in Q because sqrt(8)^2 = 8)
    qdq_spike = [
        [sum(Fraction(h8[i][k]) * d_spike[k] * Fraction(h8[j][k]) for k in range(8)) / 8 for j in range(8)]
        for i in range(8)
    ]
    d_bar_spike = sum(d_spike) / 8
    offdiag_nz_spike = sum(1 for i in range(8) for j in range(8) if i != j and qdq_spike[i][j] != 0)
    offdiag_frob_sq_spike = sum(
        qdq_spike[i][j] * qdq_spike[i][j] for i in range(8) for j in range(8) if i != j
    )
    spread_sq_spike = sum((d - d_bar_spike) ** 2 for d in d_spike)
    _require(offdiag_frob_sq_spike == spread_sq_spike, "H_8 Pythagorean variance migration failed")

    # ||e_0^T D Q_8||^2 = (1/8) * sum_j ((e_0^T D H_8)_j)^2 = d_0^2 = 64
    correct_e0_norm_sq = sum((d_spike[0] * Fraction(h8[0][j])) ** 2 for j in range(8)) / 8
    # ||e_0^T Q_8 D||^2 = (1/8) * sum_j (h8[0][j] * d_j)^2 = (64 + 7) / 8 = 71/8
    legacy_e0_norm_sq = sum((Fraction(h8[0][j]) * d_spike[j]) ** 2 for j in range(8)) / 8
    # [H_8, D_spike] nonzeros
    comm_spike_nz = sum(
        1 for i in range(8) for j in range(8) if h8[i][j] * (d_spike[j] - d_spike[i]) != 0
    )

    # Witness B: D_ramp = diag(1..8)
    d_ramp = [Fraction(i + 1) for i in range(8)]
    comm_ramp = [
        [Fraction(h8[i][j]) * (d_ramp[j] - d_ramp[i]) for j in range(8)]
        for i in range(8)
    ]
    comm_ramp_nz = sum(1 for i in range(8) for j in range(8) if comm_ramp[i][j] != 0)
    comm_ramp_frob_sq = sum(comm_ramp[i][j] ** 2 for i in range(8) for j in range(8))

    return {
        "spike_d_bar": frac_str(d_bar_spike),
        "spike_qdq_offdiag_nonzeros": f"{offdiag_nz_spike}/64",
        "spike_qdq_offdiag_frob_sq": frac_str(offdiag_frob_sq_spike),
        "spike_comm_h8_d_nonzeros": f"{comm_spike_nz}/64",
        "spike_correct_order_e0_norm_sq": frac_str(correct_e0_norm_sq),
        "spike_legacy_order_e0_norm_sq": frac_str(legacy_e0_norm_sq),
        "spike_loud_underweight_ratio": frac_str(correct_e0_norm_sq / legacy_e0_norm_sq),
        "ramp_comm_h8_d_nonzeros": f"{comm_ramp_nz}/64",
        "ramp_comm_h8_d_frob_sq": frac_str(comm_ramp_frob_sq),
    }


def cayley_retraction_o2_exact(
    z: tuple[Fraction, Fraction],
    v: tuple[Fraction, Fraction],
    eta: Fraction,
) -> dict[str, Any]:
    """Exact rational O(2) Cayley retraction preserving ||z'||^2 == ||z||^2.

    Given z on the sphere R^2 = z_0^2 + z_1^2 and tangent vector v with z . v = 0,
    computes tau^2 = (eta^2 ||v||^2) / (4 R^2) and
      z' = ((1 - tau^2) / (1 + tau^2)) * z - (eta / (1 + tau^2)) * v,
    plus isometric parallel transport of m = v / ||v|| (here tangent vector m_0 = v).
    """
    r2 = z[0] * z[0] + z[1] * z[1]
    _require(r2 > 0, "z must be nonzero")
    dot_zv = z[0] * v[0] + z[1] * v[1]
    _require(dot_zv == 0, f"v must be tangent to z (z.v == 0), got {dot_zv}")
    v2 = v[0] * v[0] + v[1] * v[1]
    tau2 = (eta * eta * v2) / (4 * r2)
    denom = 1 + tau2
    c_rot = (1 - tau2) / denom
    s_rot = eta / denom
    z_next = (c_rot * z[0] - s_rot * v[0], c_rot * z[1] - s_rot * v[1])
    # Parallel transport of v along geodesic: m' = v - (eta / (2 R^2 (1 + tau^2))) * v2 ...
    # In O(2) where v = (-z_1, z_0) * scale, the rotated tangent vector is:
    # m' = ((1 - tau^2)/(1 + tau^2)) * v + (eta * v2 / (R^2 * (1 + tau^2))) * z
    m_next = (
        c_rot * v[0] + (eta * v2 / (r2 * denom)) * z[0],
        c_rot * v[1] + (eta * v2 / (r2 * denom)) * z[1],
    )
    r2_next = z_next[0] * z_next[0] + z_next[1] * z_next[1]
    m2_next = m_next[0] * m_next[0] + m_next[1] * m_next[1]
    orth_next = z_next[0] * m_next[0] + z_next[1] * m_next[1]
    _require(r2_next == r2, "Cayley retraction broke sphere norm")
    _require(m2_next == v2, "Cayley transport broke tangent norm")
    _require(orth_next == 0, "Cayley transport broke tangency")
    return {
        "z": [frac_str(z[0]), frac_str(z[1])],
        "v": [frac_str(v[0]), frac_str(v[1])],
        "eta": frac_str(eta),
        "r2": frac_str(r2),
        "z_next": [frac_str(z_next[0]), frac_str(z_next[1])],
        "m_next": [frac_str(m_next[0]), frac_str(m_next[1])],
        "sphere_preserved": r2_next == r2,
        "tangent_norm_preserved": m2_next == v2,
        "tangency_preserved": orth_next == 0,
    }


def _load_gemma_ball_run_module() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    run_path = repo_root / "experiments" / "model-output-gemma-ball-2026-11-23" / "run.py"
    spec = importlib.util.spec_from_file_location("gemma_ball_run_commutator", run_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {run_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _legacy_buggy_group_ball_hadamard(
    run_mod: Any,
    W: np.ndarray,
    lattice: str,
    n: int,
    block_bits: int,
    scale_bits: int,
    colscale: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Reference reproduction of the pre-fix buggy order: ((W @ H8) * D) -> quantize -> / D -> @ H8."""
    W64 = np.asarray(W, dtype=np.float64)
    rows, cols = W64.shape
    W_in = (W64.reshape(-1, 8) @ run_mod.H8).reshape(rows, cols)
    Y_rot, bits, shrunk = run_mod._group_ball_core(
        W_in, lattice, n, block_bits, scale_bits, colscale=colscale
    )
    Y64 = (Y_rot.reshape(-1, 8) @ run_mod.H8).reshape(rows, cols)
    return run_mod.finish(W, Y64, bits, shrunk)


def weighted_rel_err_db(W: np.ndarray, Wh: np.ndarray, colscale: np.ndarray) -> float:
    """Weighted relative Frobenius error 10 log10(||(W - Wh) D||_F^2 / ||W D||_F^2) in dB."""
    W64 = np.asarray(W, dtype=np.float64)
    Wh64 = np.asarray(Wh, dtype=np.float64)
    cs = np.asarray(colscale, dtype=np.float64)[None, :]
    num = float(np.sum(((W64 - Wh64) * cs) ** 2))
    den = float(np.sum((W64 * cs) ** 2))
    if den <= 0.0:
        raise ValueError("Zero weighted signal energy")
    return float(10.0 * np.log10(max(num / den, 1e-30)))


def run_h8d_commutator_ablation(seed: int = 20261208) -> dict[str, Any]:
    """Controlled CPU ablation comparing fixed (W D) H_8 vs legacy (W H_8) D on group_ball_round."""
    run_mod = _load_gemma_ball_run_module()
    rng = np.random.default_rng(seed)
    rows, cols = 64, 256
    W = (rng.standard_normal((rows, cols)) * 0.04).astype(np.float32)

    # Regime 1: Strongly heteroscedastic column importance (1 loud column per 8-block: 8x scale)
    cs_spike = np.tile(np.array([8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64), cols // 8)
    # Regime 2: Smooth heavy-tail log-normal importance (realistic activation-outlier distribution)
    cs_lognorm = np.exp(rng.standard_normal(cols) * 1.1)
    cs_lognorm = np.clip(cs_lognorm / np.mean(cs_lognorm), 0.05, 16.0)
    # Regime 3: Isotropic control (D = 2.5 * I -> [H_8, D] == 0)
    cs_iso = np.full(cols, 2.5, dtype=np.float64)

    regimes = {
        "heteroscedastic_8to1_spike": cs_spike,
        "heteroscedastic_lognormal": cs_lognorm,
        "isotropic_control_2p5": cs_iso,
    }

    results: dict[str, Any] = {}
    for name, cs in regimes.items():
        Wh_fixed, info_fixed = run_mod.group_ball_round(
            W, "E8", 128, 560, 16, colscale=cs, hadamard=True
        )
        Wh_legacy, info_legacy = _legacy_buggy_group_ball_hadamard(
            run_mod, W, "E8", 128, 560, 16, colscale=cs
        )
        Wh_unrot, info_unrot = run_mod.group_ball_round(
            W, "E8", 128, 560, 16, colscale=cs, hadamard=False
        )
        werr_fixed = weighted_rel_err_db(W, Wh_fixed, cs)
        werr_legacy = weighted_rel_err_db(W, Wh_legacy, cs)
        werr_unrot = weighted_rel_err_db(W, Wh_unrot, cs)
        max_abs_diff = float(np.max(np.abs(Wh_fixed.astype(np.float64) - Wh_legacy.astype(np.float64))))
        results[name] = {
            "weighted_err_db_fixed": round(werr_fixed, 4),
            "weighted_err_db_legacy": round(werr_legacy, 4),
            "weighted_err_db_unrot_hEBG": round(werr_unrot, 4),
            "fixed_vs_legacy_gain_db": round(werr_legacy - werr_fixed, 4),
            "unweighted_rel_err_fixed": round(float(info_fixed["rel_err"]), 8),
            "unweighted_rel_err_legacy": round(float(info_legacy["rel_err"]), 8),
            "bits_fixed": round(float(info_fixed["bits"]), 6),
            "bits_legacy": round(float(info_legacy["bits"]), 6),
            "bits_unrot": round(float(info_unrot["bits"]), 6),
            "max_abs_diff_fixed_vs_legacy": round(max_abs_diff, 8),
        }

    return {
        "seed": seed,
        "shape": [rows, cols],
        "lattice": "E8",
        "group_size": 128,
        "block_bits": 560,
        "scale_bits": 16,
        "exact_q_q4_witness": q4_conjugation_exact((Fraction(100), Fraction(10), Fraction(2), Fraction(1))),
        "exact_q_h8_witness": h8_commutator_witness_exact(),
        "exact_q_cayley_witness": cayley_retraction_o2_exact(
            (Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), Fraction(1, 2)
        ),
        "regimes": results,
    }
