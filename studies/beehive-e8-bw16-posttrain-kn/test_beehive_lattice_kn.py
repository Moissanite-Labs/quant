"""Standalone deterministic CPU verification suite for Beehive E8+H64, RM(1,4)->BW16, PostTrain-KN, and bent_4.

Pure Python standard library, zero bare asserts, bit-identical across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys

_STUDY_DIR = Path(__file__).resolve().parent
if str(_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDY_DIR))

from beehive_lattice_kn import (  # noqa: E402
    _scalar_z1_quantize_row,
    benchmark_beehive_e8_vs_z1,
    benchmark_bent4_nvfp4_int4,
    decode_e8,
    fwht_orth,
    kempf_ness_diag_balance,
    kempf_ness_gl_balance,
    quantize_int4_blocks16,
    verify_rm14_e8_bw16_chain,
    voronoi_e8_quantize_blocks,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"BEEHIVE_KN_CHECK_FAILED: {msg}")


def test_exact_rm14_e8_bw16_chain() -> dict[str, object]:
    res = verify_rm14_e8_bw16_chain()
    _check(res["rm14_codewords"] == 32 and res["rm14_d_min"] == 8, "RM(1,4) invariant failed")
    _check(res["e8_det"] == "1" and res["e8_kissing_number"] == 240, "E8 invariant failed")
    _check(res["lambda_a_d_min_sq"] == 4 and res["lambda_a_kissing_number"] == 32, "Lambda_A invariant failed")
    _check(res["bw16_d_min_sq"] == 8 and res["bw16_kissing_number"] == 4320, "BW16 kissing invariant failed")
    _check(res["bw16_over_lambda_a_density_ratio"] == "128", "BW16/Lambda_A 128x density gain failed")
    return {"pass": True, **res}


def test_beehive_e8_h64_quantizer() -> dict[str, object]:
    # Verify H64 involution H^2 = I
    rng = random.Random(77)
    v = [rng.gauss(0.0, 1.0) for _ in range(64)]
    vv = fwht_orth(fwht_orth(v))
    h_err = max(abs(a - b) for a, b in zip(v, vv))
    _check(h_err < 1e-13, f"H64 involution error too large: {h_err}")

    # Verify E8 decoder exact lattice membership & Voronoi roundtrip
    sample_blocks = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(16)]
    for blk in sample_blocks:
        c = decode_e8(blk)
        # Coordinates must be all integer or all half-integer, and sum even
        doubled = [int(round(2.0 * x)) for x in c]
        parities = {d & 1 for d in doubled}
        _check(len(parities) == 1, "decoded E8 point mixed parity")
        _check(sum(doubled) % 4 == 0, "decoded E8 point sum parity invalid")

    _, codes4, rt4 = voronoi_e8_quantize_blocks(sample_blocks, m_mod=16, scale=0.45)
    _, codes2, rt2 = voronoi_e8_quantize_blocks(sample_blocks, m_mod=4, scale=1.2)
    _check(rt4 < 1e-10 and rt2 < 1e-10, f"Voronoi roundtrip error exceeded tolerance: {rt4}, {rt2}")
    _check(all(0 <= k < 16 for row in codes4 for k in row), "4-bpw code index out of bounds")
    _check(all(0 <= k < 4 for row in codes2 for k in row), "2-bpw code index out of bounds")

    # Verify scalar Z1 baseline emits exact M=4 (2-bit) and M=16 (4-bit) symmetric uniform levels
    ramp = [-1.0 + (2.0 * i) / 255.0 for i in range(256)]
    z1_levels_2bit = sorted(set(_scalar_z1_quantize_row(ramp, 4)))
    z1_levels_4bit = sorted(set(_scalar_z1_quantize_row(ramp, 16)))
    _check(len(z1_levels_2bit) == 4, f"expected exact 4 unique Z1 2-bit levels, got {len(z1_levels_2bit)}")
    _check(len(z1_levels_4bit) == 16, f"expected exact 16 unique Z1 4-bit levels, got {len(z1_levels_4bit)}")
    for levels, expected_m in ((z1_levels_2bit, 4), (z1_levels_4bit, 16)):
        sym_err = max(abs(levels[i] + levels[expected_m - 1 - i]) for i in range(expected_m))
        _check(sym_err < 1e-12, f"Z1 M={expected_m} levels not symmetric: err={sym_err}")
        diffs = [levels[i + 1] - levels[i] for i in range(expected_m - 1)]
        step_err = max(abs(d - diffs[0]) for d in diffs)
        _check(diffs[0] > 0.0 and step_err < 1e-12, f"Z1 M={expected_m} levels not uniformly spaced")

    b4 = benchmark_beehive_e8_vs_z1(seed=2026, n_rows=12, bpw=4)
    b2 = benchmark_beehive_e8_vs_z1(seed=2026, n_rows=12, bpw=2)
    _check(float(b4["mse_beehive_e8_h64"]) < float(b4["mse_z1_h64"]), "4-bpw E8+H64 must beat Z1+H64")
    _check(float(b2["mse_beehive_e8_h64"]) < float(b2["mse_z1_h64"]), "2-bpw E8+H64 must beat Z1+H64")
    return {
        "pass": True,
        "h64_involution_err": h_err,
        "z1_2bit_unique_levels": len(z1_levels_2bit),
        "z1_4bit_unique_levels": len(z1_levels_4bit),
        "bpw4": b4,
        "bpw2": b2,
    }


def _mat_quant_int4(mat: list[list[float]]) -> list[list[float]]:
    return [quantize_int4_blocks16(row) for row in mat]


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m, k, n = len(a), len(a[0]), len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for t in range(k):
            ait = a[i][t]
            bt = b[t]
            for j in range(n):
                out[i][j] += ait * bt[j]
    return out


def test_posttrain_kn_balancer() -> dict[str, object]:
    """Verify diagonal & GL(k) PostTrain-KN exact invariance, energy reduction, and PTQ4 improvement."""
    rng = random.Random(404)
    k_dim, d_in, d_out = 16, 16, 16
    # Construct deliberately gauge-imbalanced pair (W1, W2) preserving clean product
    base_w1 = [[rng.gauss(0.0, 0.6) for _ in range(d_in)] for _ in range(k_dim)]
    base_w2 = [[rng.gauss(0.0, 0.6) for _ in range(k_dim)] for _ in range(d_out)]
    skew = [8.0 if (i % 2 == 0) else 0.125 for i in range(k_dim)]
    w1 = [[skew[i] * base_w1[i][j] for j in range(d_in)] for i in range(k_dim)]
    w2 = [[base_w2[r][i] / skew[i] for i in range(k_dim)] for r in range(d_out)]

    diag_res = kempf_ness_diag_balance(w1, w2)
    gl_res = kempf_ness_gl_balance(w1, w2)

    _check(float(diag_res["product_max_abs_err"]) < 1e-13, "diag PostTrain-KN broke exact product invariance")
    _check(float(gl_res["product_max_abs_err"]) < 1e-10, "GL(k) PostTrain-KN broke exact product invariance")
    _check(float(diag_res["energy_after"]) < 0.25 * float(diag_res["energy_before"]), "diag KN energy drop too small")
    _check(float(gl_res["energy_after"]) <= float(diag_res["energy_after"]) + 1e-6, "GL(k) KN must match/beat diag")

    # Verify boundary PostTrain-KN strictly reduces 4-bit PTQ product reconstruction error!
    prod_true = _mat_mul(w2, w1)
    prod_q_before = _mat_mul(_mat_quant_int4(w2), _mat_quant_int4(w1))
    w1_b = diag_res["w1_balanced"]
    w2_b = diag_res["w2_balanced"]
    _check(isinstance(w1_b, list) and isinstance(w2_b, list), "balanced weights missing")
    prod_q_after = _mat_mul(_mat_quant_int4(w2_b), _mat_quant_int4(w1_b))

    mse_before = sum(
        (prod_true[i][j] - prod_q_before[i][j]) ** 2 for i in range(d_out) for j in range(d_in)
    ) / float(d_out * d_in)
    mse_after = sum(
        (prod_true[i][j] - prod_q_after[i][j]) ** 2 for i in range(d_out) for j in range(d_in)
    ) / float(d_out * d_in)
    _check(mse_after < 0.5 * mse_before, f"PostTrain-KN PTQ4 MSE did not drop >2x: {mse_before} -> {mse_after}")

    return {
        "pass": True,
        "diag_energy_before": round(float(diag_res["energy_before"]), 4),
        "diag_energy_after": round(float(diag_res["energy_after"]), 4),
        "diag_product_err": float(diag_res["product_max_abs_err"]),
        "gl_energy_after": round(float(gl_res["energy_after"]), 4),
        "gl_product_err": float(gl_res["product_max_abs_err"]),
        "ptq4_prod_mse_before": round(mse_before, 6),
        "ptq4_prod_mse_after": round(mse_after, 6),
        "ptq4_reduction_pct": round(100.0 * (mse_before - mse_after) / mse_before, 3),
    }


def test_bent4_nvfp4_int4_benchmark() -> dict[str, object]:
    res = benchmark_bent4_nvfp4_int4(seed=2026, n_rows=24)
    _check(float(res["orthogonality_err"]) < 1e-14, "bent_4 orthogonality check failed")
    gap = res["multi_outlier_gap_regime"]
    spk = res["single_spike_regime"]
    _check(isinstance(gap, dict) and isinstance(spk, dict), "regime dicts missing")
    _check(float(gap["nvfp4_reduction_pct"]) > 40.0, "bent_4 multi-outlier NVFP4 gain below threshold")
    _check(float(gap["int4_reduction_pct"]) > 0.0, "bent_4 multi-outlier INT4 must be positive")
    _check(float(spk["int4_reduction_pct"]) > 60.0, "bent_4 single-spike INT4 gain below threshold")
    return {"pass": True, **res}


def test_fail_closed_controls() -> dict[str, object]:
    caught = 0
    bad_calls = (
        lambda: decode_e8([1.0] * 7),
        lambda: fwht_orth([1.0] * 12),
        lambda: quantize_int4_blocks16([1.0] * 15),
        lambda: decode_e8([float("nan")] + [0.0] * 7),
        lambda: voronoi_e8_quantize_blocks([[0.0] * 8], m_mod=3, scale=1.0),
        lambda: _scalar_z1_quantize_row([], 4),
        lambda: _scalar_z1_quantize_row([1.0], 1),
    )
    for fn in bad_calls:
        try:
            fn()
        except (ValueError, TypeError):
            caught += 1
    _check(caught == len(bad_calls), f"expected {len(bad_calls)} fail-closed rejections, got {caught}")
    return {"pass": True, "rejected_controls": caught}


def run_all() -> dict[str, object]:
    checks = {
        "exact_rm14_e8_bw16_chain": test_exact_rm14_e8_bw16_chain(),
        "beehive_e8_h64_quantizer": test_beehive_e8_h64_quantizer(),
        "posttrain_kn_balancer": test_posttrain_kn_balancer(),
        "bent4_nvfp4_int4_benchmark": test_bent4_nvfp4_int4_benchmark(),
        "fail_closed_controls": test_fail_closed_controls(),
    }
    overall = all(bool(v.get("pass")) for v in checks.values())
    _check(overall, "one or more checks failed")
    return {"schema": "beehive_e8_bw16_posttrain_kn.v1", "overall_pass": overall, "checks": checks}


def main() -> int:
    report = run_all()
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
