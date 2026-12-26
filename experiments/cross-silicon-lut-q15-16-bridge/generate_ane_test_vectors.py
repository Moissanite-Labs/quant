#!/usr/bin/env python3
"""Deterministic Cross-Silicon ANE Q15.16 + SphereMap-LUT4/LUT2-g64 Test Vector Generator.

Pure Python stdlib (zero torch/numpy deps, zero GPU execution, zero HF downloads,
zero bare asserts). Safe under `python3 -I -B`, `-I -O -B`, and `-I -B -W error`.

Generates `ane_q15_16_and_lut_vectors.json` containing:
  1. Exact IEEE binary16 codebooks (`spheremap_s63_lut4`, `spheremap_s63_lut2`,
     `lloyd_t3_lut4`) as both float values and little-endian uint16 hex bit patterns.
  2. Exact-Q ANE Q15.16 RNA safety counterexamples and cures (CE1-CE4 + a K=12288
     Dory-L6.down_proj-matched SwiGLU activation spike vector CE5).
  3. Five deterministic 64x128 weight tiles (including an unrotated extreme-outlier
     tile and its exact orthogonal H_64 Walsh-Hadamard pre-rotated twin) packed in
     bit-identical CoreML `constexpr_lut_to_dense` uint8 / NVIDIA sm_86 uint32
     format, with FP32 and exact Q15.16 RNA reference GEMV outputs.
"""
from __future__ import annotations

import argparse
import base64
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import struct
from typing import Any


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VECTOR_GEN_FAIL: {msg}")


def load_verifier_module() -> Any:
    vpath = Path(__file__).resolve().parent / "verify_cross_silicon_lut.py"
    spec = importlib.util.spec_from_file_location("verify_cross_silicon_lut", vpath)
    require(spec is not None and spec.loader is not None, f"cannot load {vpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_hex(val: float) -> str:
    return f"0x{f16_bits(val):04x}"


def pack_f16_b64(vals: list[float]) -> str:
    raw = b"".join(struct.pack("<e", v) for v in vals)
    return base64.b64encode(raw).decode("ascii")


def fwht_64_normalized(vec: list[float]) -> list[float]:
    """Exact orthogonal 64-point normalized Walsh-Hadamard transform (H_64 / 8)."""
    require(len(vec) == 64, "FWHT-64 requires length 64")
    a = list(vec)
    h = 1
    while h < 64:
        step = h << 1
        for i in range(0, 64, step):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step
    inv = 1.0 / 8.0
    return [v * inv for v in a]


def apply_group_h64(rows: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for row in rows:
        require(len(row) % 64 == 0, "row length must be multiple of 64")
        r_out: list[float] = []
        for c0 in range(0, len(row), 64):
            r_out.extend(fwht_64_normalized(row[c0:c0 + 64]))
        out.append(r_out)
    return out


def pack_lut_tile(
    mod: Any,
    rows: list[list[float]],
    unit_lut: list[float],
    bits: int,
    g: int = 64,
) -> dict[str, Any]:
    """Quantize a [N, K] matrix with per-g=64 RMS scaling and pack to CoreML/sm_86 bytes."""
    require(bits in (2, 4), "bits must be 2 or 4")
    n_levels = 1 << bits
    require(len(unit_lut) == n_levels, "unit_lut length mismatch")
    lut_f16 = [mod.snap_f16(v) for v in unit_lut]
    th = [0.5 * (lut_f16[k] + lut_f16[k + 1]) for k in range(n_levels - 1)]

    packed_bytes = bytearray()
    scales_f16: list[float] = []
    dequant_rows: list[list[float]] = []
    sig_sq = 0.0
    err_sq = 0.0

    for row in rows:
        require(len(row) % g == 0, "K must be multiple of g")
        dq_row: list[float] = []
        row_idx: list[int] = []
        for c0 in range(0, len(row), g):
            grp = row[c0:c0 + g]
            rms = math.sqrt(sum(v * v for v in grp) / g)
            sc = mod.snap_f16(rms) if rms > 1e-12 else 0.0
            scales_f16.append(sc)
            for v in grp:
                sig_sq += v * v
                if sc == 0.0:
                    idx = n_levels // 2
                    dq = 0.0
                else:
                    zn = v / sc
                    idx = 0
                    while idx < n_levels - 1 and zn > th[idx]:
                        idx += 1
                    dq = mod.snap_f16(lut_f16[idx] * sc)
                row_idx.append(idx)
                dq_row.append(dq)
                d = v - dq
                err_sq += d * d
        if bits == 4:
            for i in range(0, len(row_idx), 2):
                packed_bytes.append(row_idx[i] | (row_idx[i + 1] << 4))
        else:
            for i in range(0, len(row_idx), 4):
                packed_bytes.append(
                    row_idx[i]
                    | (row_idx[i + 1] << 2)
                    | (row_idx[i + 2] << 4)
                    | (row_idx[i + 3] << 6)
                )
        dequant_rows.append(dq_row)

    # Verify zero-repack CoreML uint8 <-> sm_86 little-endian uint32 identity
    raw = bytes(packed_bytes)
    require(len(raw) % 4 == 0, "packed byte length must be multiple of 4")
    u32_words = struct.unpack(f"<{len(raw) // 4}I", raw)
    # Cross-check first row unpack from little-endian uint32 words
    k_in = len(rows[0])
    elems_per_u32 = 32 // bits
    mask = (1 << bits) - 1
    row0_u32_count = k_in // elems_per_u32
    row0_re = [
        mod.snap_f16(lut_f16[(u32_words[j // elems_per_u32] >> ((j % elems_per_u32) * bits)) & mask]
                     * scales_f16[j // g])
        for j in range(k_in)
    ]
    require(row0_re == dequant_rows[0], f"zero-repack uint32 mismatch for {bits}-bit")

    sqnr_db = 10.0 * math.log10(sig_sq / max(err_sq, 1e-30))
    return {
        "bits": bits,
        "group_size": g,
        "sqnr_db": round(sqnr_db, 3),
        "packed_u8_len": len(raw),
        "packed_u8_sha256": hashlib.sha256(raw).hexdigest(),
        "packed_u8_b64": base64.b64encode(raw).decode("ascii"),
        "first4_u32_le_hex": [f"0x{w:08x}" for w in u32_words[:4]],
        "scales_f16_u16_b64": pack_f16_b64(scales_f16),
        "dequant_rows": dequant_rows,
    }


def build_q15_16_vectors(mod: Any) -> dict[str, Any]:
    # CE1: exact boundary safe vs overflow at 32768
    w_ce1 = [Fraction(1)] * 64
    x_ce1_safe = [Fraction(51175, 100)] * 64  # 511.75 exact binary16 -> sum = 32752 < 32768
    x_ce1_over = [Fraction(512)] * 64         # 512.0 exact binary16 -> sum = 32768 -> POS_INF
    st_s, acc_s, _ = mod.simulate_ane_q15_16_dot(w_ce1, x_ce1_safe)
    st_o, _, _ = mod.simulate_ane_q15_16_dot(w_ce1, x_ce1_over)
    require(st_s == "FINITE" and acc_s == Fraction(32752), "CE1 safe mismatch")
    require(st_o == "POS_INF", "CE1 overflow mismatch")

    # CE2: real dot product == 0 yet +Inf + (-Inf) triggers WATCHDOG_HANG
    w_ce2 = [Fraction(128), Fraction(-128)] + [Fraction(0)] * 62
    x_ce2 = [Fraction(256), Fraction(256)] + [Fraction(0)] * 62
    st_ce2, _, _ = mod.simulate_ane_q15_16_dot(w_ce2, x_ce2)
    cert_ce2 = mod.certify_row_q15_16_exact(w_ce2, a_max=Fraction(256), group_size=64)
    require(st_ce2 == "WATCHDOG_HANG" and not cert_ce2["safe_l1"], "CE2 check failed")

    # CE3: exact RNA drift trap (64 terms of 512 - 2^-17 sum < 32768 yet RNA overflows)
    term_ce3 = Fraction(512) - Fraction(1, 1 << 17)
    w_ce3 = [Fraction(1)] * 64
    x_ce3 = [term_ce3] * 64
    st_ce3, _, _ = mod.simulate_ane_q15_16_dot(w_ce3, x_ce3)
    cert_ce3 = mod.certify_row_q15_16_exact(w_ce3, a_max=term_ce3, group_size=64)
    require(sum(x_ce3, Fraction(0)) < Fraction(32768), "CE3 real sum must be < 32768")
    require(st_ce3 == "POS_INF" and not cert_ce3["safe_l1"], "CE3 drift check failed")

    # CE4: pre-scale cure of CE2 with binary16-exact alpha_r <= exact bound
    alpha_exact = cert_ce2["alpha_prescale_l1"]
    # Round DOWN to largest binary16 <= alpha_exact so ANE FP16 storage stays strictly certified
    alpha_f16 = mod.snap_f16(float(alpha_exact))
    while mod.float_to_exact_f16_fraction(alpha_f16) > alpha_exact:
        bits = f16_bits(alpha_f16) - 1
        alpha_f16 = struct.unpack("<e", struct.pack("<H", bits))[0]
    alpha_q = mod.float_to_exact_f16_fraction(alpha_f16)
    w_ce4 = [v * alpha_q for v in w_ce2]
    st_ce4, acc_ce4, max_ce4 = mod.simulate_ane_q15_16_dot(w_ce4, x_ce2)
    cert_ce4 = mod.certify_row_q15_16_exact(w_ce4, a_max=Fraction(256), group_size=64)
    require(st_ce4 == "FINITE" and acc_ce4 == 0 and cert_ce4["safe_l1"], "CE4 cure failed")

    # CE5: K=12288 Dory L6.down_proj-matched SwiGLU spike vector (w_l1 ~= 240.30)
    rng = random.Random(2026122605)
    raw_row = [rng.gauss(0.0, 0.0245) for _ in range(12288)]
    # Rescale so L1 norm closely matches real Dory L6.down_proj worst slice row (~240.30)
    cur_l1 = sum(abs(v) for v in raw_row)
    scale_to_dory = 240.303 / cur_l1
    row_f16 = [mod.snap_f16(v * scale_to_dory) for v in raw_row]
    row_q = [mod.float_to_exact_f16_fraction(v) for v in row_f16]
    cert_80 = mod.certify_row_q15_16_exact(row_q, a_max=Fraction(80), group_size=64)
    cert_160 = mod.certify_row_q15_16_exact(row_q, a_max=Fraction(160), group_size=64)
    require(cert_80["safe_l1"] and not cert_160["safe_l1"], "CE5 down_proj regime mismatch")
    alpha_160 = mod.snap_f16(float(cert_160["alpha_prescale_l1"]))
    while mod.float_to_exact_f16_fraction(alpha_160) > cert_160["alpha_prescale_l1"]:
        alpha_160 = struct.unpack("<e", struct.pack("<H", f16_bits(alpha_160) - 1))[0]
    row_cured_q = [mod.float_to_exact_f16_fraction(mod.snap_f16(v * alpha_160)) for v in row_f16]
    cert_160_cured = mod.certify_row_q15_16_exact(row_cured_q, a_max=Fraction(160), group_size=64)
    require(cert_160_cured["safe_l1"], "CE5 cured row must pass exact Q15.16 L1 cert at A_max=160")
    row_f16_raw = b"".join(struct.pack("<e", v) for v in row_f16)

    return {
        "CE1_boundary_safe": {
            "K": 64,
            "w_uniform": 1.0,
            "x_uniform": 511.75,
            "expected_ane_status": st_s,
            "expected_q15_16_sum": float(acc_s),
        },
        "CE1_boundary_overflow": {
            "K": 64,
            "w_uniform": 1.0,
            "x_uniform": 512.0,
            "expected_ane_status": st_o,
        },
        "CE2_watchdog_hang_zero_dot": {
            "K": 64,
            "w_prefix": [128.0, -128.0],
            "x_prefix": [256.0, 256.0],
            "remaining_elements": 0.0,
            "exact_real_dot": 0.0,
            "expected_ane_status": st_ce2,
            "cert_safe_l1": cert_ce2["safe_l1"],
            "cert_s_l1": round(float(cert_ce2["s_l1"]), 6),
        },
        "CE3_rna_drift_overflow": {
            "K": 64,
            "w_exact_rational": "1/1",
            "x_exact_rational": f"{term_ce3.numerator}/{term_ce3.denominator}",
            "exact_real_sum_less_than_32768": True,
            "expected_ane_status": st_ce3,
            "cert_safe_l1": cert_ce3["safe_l1"],
        },
        "CE4_prescale_cure_of_CE2": {
            "K": 64,
            "alpha_exact_rational": f"{alpha_exact.numerator}/{alpha_exact.denominator}",
            "alpha_f16_safe": alpha_f16,
            "alpha_f16_hex": f16_hex(alpha_f16),
            "w_scaled_prefix": [float(w_ce4[0]), float(w_ce4[1])],
            "x_prefix": [256.0, 256.0],
            "expected_ane_status": st_ce4,
            "expected_q15_16_sum": float(acc_ce4),
            "max_abs_partial_sum": float(max_ce4),
            "cert_safe_l1": cert_ce4["safe_l1"],
        },
        "CE5_down_proj_swiglu_spike": {
            "K": 12288,
            "seed": 2026122605,
            "row_f16_sha256": hashlib.sha256(row_f16_raw).hexdigest(),
            "row_f16_first16": row_f16[:16],
            "w_l1": round(float(cert_80["w_l1"]), 3),
            "a_max_ceil_l1": round(float(cert_80["a_max_ceil_l1"]), 2),
            "at_amax_80": {"safe_l1": cert_80["safe_l1"], "s_l1": round(float(cert_80["s_l1"]), 3)},
            "at_amax_160_uncured": {
                "safe_l1": cert_160["safe_l1"],
                "s_l1": round(float(cert_160["s_l1"]), 3),
            },
            "at_amax_160_cured": {
                "alpha_f16_safe": alpha_160,
                "alpha_f16_hex": f16_hex(alpha_160),
                "safe_l1": cert_160_cured["safe_l1"],
                "s_l1": round(float(cert_160_cured["s_l1"]), 3),
            },
        },
    }


def build_lut_tiles(mod: Any, sm4: list[float], sm2: list[float], t3_4: list[float]) -> list[dict[str, Any]]:
    rng_x = random.Random(2026122699)
    x_base = [mod.snap_f16(rng_x.gauss(0.0, 1.5)) for _ in range(128)]
    x_rot = [mod.snap_f16(v) for v in (fwht_64_normalized(x_base[:64]) + fwht_64_normalized(x_base[64:]))]

    m_gauss = mod.gen_synthetic_matrix("gaussian", n_rows=64, k_in=128, seed=2026122611)
    m_t3 = mod.gen_synthetic_matrix("student_t3", n_rows=64, k_in=128, seed=2026122622)
    m_outlier = mod.gen_synthetic_matrix("dory_like_outlier", n_rows=64, k_in=128, seed=2026122633)
    m_outlier_h64 = apply_group_h64(m_outlier)
    m_unif = mod.gen_synthetic_matrix("uniform_null", n_rows=64, k_in=128, seed=2026122644)

    # Verify exact orthogonal inner-product invariance of H_64 on real floats before FP16 snap
    x_exact_rot = fwht_64_normalized(x_base[:64]) + fwht_64_normalized(x_base[64:])
    max_orth_diff = max(
        abs(
            sum(w * xv for w, xv in zip(m_outlier[r], x_base))
            - sum(w * xv for w, xv in zip(m_outlier_h64[r], x_exact_rot))
        )
        for r in range(64)
    )
    require(max_orth_diff < 1e-12, f"H_64 inner-product invariance failed: {max_orth_diff}")

    specs = [
        ("dory_mlp_gaussian_like", m_gauss, sm4, "spheremap_s63_lut4", x_base),
        ("dory_q_heavy_tail_like", m_t3, t3_4, "lloyd_t3_lut4", x_base),
        ("dory_k_extreme_outlier_unrotated", m_outlier, sm4, "spheremap_s63_lut4", x_base),
        ("dory_k_extreme_outlier_h64_rotated", m_outlier_h64, sm4, "spheremap_s63_lut4", x_rot),
        ("uniform_null_control", m_unif, sm4, "spheremap_s63_lut4", x_base),
    ]

    tiles: list[dict[str, Any]] = []
    sqnr_by_name: dict[str, dict[str, float]] = {}

    for name, mat, lut4_cb, lut4_cb_name, x_vec in specs:
        u_i4 = mod.eval_uniform_group(mat, 4, g=64, asymmetric=False)
        u_u4 = mod.eval_uniform_group(mat, 4, g=64, asymmetric=True)
        sm_4 = mod.eval_scaled_lut_group(mat, sm4, g=64)
        t3_4_db = mod.eval_scaled_lut_group(mat, t3_4, g=64)
        cm_4, cm4_luts = mod.eval_coreml_tile_lut(mat, 16, tile_out=64, g_in=64)
        u_u2 = mod.eval_uniform_group(mat, 2, g=64, asymmetric=True)
        sm_2 = mod.eval_scaled_lut_group(mat, sm2, g=64)
        cm_2, _ = mod.eval_coreml_tile_lut(mat, 4, tile_out=64, g_in=64)

        pk4 = pack_lut_tile(mod, mat, lut4_cb, bits=4, g=64)
        pk2 = pack_lut_tile(mod, mat, sm2, bits=2, g=64)

        # Compute FP32 reference AND exact Q15.16 RNA GEMV outputs on quantized LUT4 weights
        x_q = [mod.float_to_exact_f16_fraction(v) for v in x_vec]
        y_fp32_lut4: list[float] = []
        y_q15_lut4: list[float] = []
        y_fp32_lut2: list[float] = []
        worst_cert: dict[str, Any] | None = None
        worst_l1 = Fraction(-1)
        for r in range(64):
            dq4 = pk4["dequant_rows"][r]
            dq2 = pk2["dequant_rows"][r]
            y_fp32_lut4.append(round(sum(w * xv for w, xv in zip(dq4, x_vec)), 6))
            y_fp32_lut2.append(round(sum(w * xv for w, xv in zip(dq2, x_vec)), 6))
            w_q = [mod.float_to_exact_f16_fraction(v) for v in dq4]
            st, acc, _ = mod.simulate_ane_q15_16_dot(w_q, x_q)
            require(st == "FINITE", f"tile {name} row {r} unexpectedly overflowed Q15.16")
            y_q15_lut4.append(round(float(acc), 6))
            c = mod.certify_row_q15_16_exact(w_q, a_max=Fraction(64), group_size=64)
            if c["w_l1"] > worst_l1:
                worst_l1 = c["w_l1"]
                worst_cert = c

        require(worst_cert is not None and worst_cert["safe_l1"], f"tile {name} failed Q15.16 cert")
        max_ane_vs_fp32 = max(abs(a - b) for a, b in zip(y_q15_lut4, y_fp32_lut4))
        sqnr_summary = {
            "uniform_int4_g64": round(u_i4, 3),
            "uniform_uint4_g64": round(u_u4, 3),
            "spheremap_s63_lut4_g64": round(sm_4, 3),
            "lloyd_t3_lut4_g64": round(t3_4_db, 3),
            "coreml_tile_lut4_64x64": round(cm_4, 3),
            "uniform_uint2_g64": round(u_u2, 3),
            "spheremap_s63_lut2_g64": round(sm_2, 3),
            "coreml_tile_lut2_64x64": round(cm_2, 3),
        }
        sqnr_by_name[name] = sqnr_summary

        # Drop raw dequant_rows before serializing JSON
        pk4_ser = {k: v for k, v in pk4.items() if k != "dequant_rows"}
        pk2_ser = {k: v for k, v in pk2.items() if k != "dequant_rows"}
        tiles.append({
            "name": name,
            "shape": [64, 128],
            "group_size": 64,
            "packed_lut4_codebook_name": lut4_cb_name,
            "sqnr_db": sqnr_summary,
            "coreml_tile_lut4_64x64_codebooks_f16": [[round(v, 6) for v in cb] for cb in cm4_luts],
            "packed_lut4": pk4_ser,
            "packed_lut2": pk2_ser,
            "x_fp16_u16_b64": pack_f16_b64(x_vec),
            "y_fp32_ref_lut4": y_fp32_lut4,
            "y_q15_16_ane_lut4": y_q15_lut4,
            "y_fp32_ref_lut2": y_fp32_lut2,
            "max_abs_err_ane_vs_fp32_lut4": round(max_ane_vs_fp32, 6),
            "q15_16_worst_row_cert": {
                "w_l1": round(float(worst_cert["w_l1"]), 4),
                "a_max_ceil_l1": round(float(worst_cert["a_max_ceil_l1"]), 2),
                "safe_l1_at_64": worst_cert["safe_l1"],
            },
        })

    # Verify that H_64 Walsh-Hadamard pre-rotation dramatically rescues outlier-heavy SphereMap & CoreML tile-LUT!
    unrot = sqnr_by_name["dory_k_extreme_outlier_unrotated"]
    rot = sqnr_by_name["dory_k_extreme_outlier_h64_rotated"]
    require(
        rot["spheremap_s63_lut4_g64"] - unrot["spheremap_s63_lut4_g64"] > 4.0,
        f"H_64 must rescue SphereMap-S63 on outlier tile: {unrot} -> {rot}",
    )
    require(
        rot["coreml_tile_lut4_64x64"] - unrot["coreml_tile_lut4_64x64"] > 4.0,
        f"H_64 must rescue CoreML 64x64 tile-LUT on outlier tile: {unrot} -> {rot}",
    )
    return tiles


def build_bundle() -> dict[str, Any]:
    mod = load_verifier_module()
    sm4 = [mod.snap_f16(v) for v in mod.build_spheremap_s63_codebook(16, g=64)]
    sm2 = [mod.snap_f16(v) for v in mod.build_spheremap_s63_codebook(4, g=64)]
    t3_4 = [mod.snap_f16(v) for v in mod.build_student_t_codebook(16, nu=3.0)]

    return {
        "schema": "cross_silicon_ane_lut_vectors_v1",
        "meta": {
            "group_size": 64,
            "q15_16_overflow_limit": 32768,
            "q15_16_rna_half_ulp_pow2": -17,
            "pack_layout_4bit": "uint8 low-nibble-first (i0 | (i1<<4)) == little-endian uint32",
            "pack_layout_2bit": "uint8 LSB-first (i0|(i1<<2)|(i2<<4)|(i3<<6)) == little-endian uint32",
        },
        "codebooks_fp16": {
            "spheremap_s63_lut4": {"float": [round(v, 6) for v in sm4], "u16_hex": [f16_hex(v) for v in sm4]},
            "spheremap_s63_lut2": {"float": [round(v, 6) for v in sm2], "u16_hex": [f16_hex(v) for v in sm2]},
            "lloyd_t3_lut4": {"float": [round(v, 6) for v in t3_4], "u16_hex": [f16_hex(v) for v in t3_4]},
        },
        "q15_16_ane_safety_vectors": build_q15_16_vectors(mod),
        "lut_benchmark_tiles": build_lut_tiles(mod, sm4, sm2, t3_4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify cross-silicon ANE/sm_86 LUT test vectors.")
    parser.add_argument("--out", type=Path, default=None, help="Write canonical JSON vector bundle to path.")
    parser.add_argument("--check", type=Path, default=None, help="Verify existing JSON file is byte-identical.")
    args = parser.parse_args(argv)

    bundle = build_bundle()
    canon = json.dumps(bundle, indent=2, sort_keys=True) + "\n"
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()

    if args.out is not None:
        args.out.write_text(canon, encoding="utf-8")
    if args.check is not None:
        existing = args.check.read_text(encoding="utf-8")
        require(existing == canon, f"{args.check} does not match freshly generated canonical vectors")

    summary = {
        "schema": bundle["schema"],
        "q15_16_vectors": sorted(bundle["q15_16_ane_safety_vectors"].keys()),
        "tiles": [
            {"name": t["name"], "sqnr_db": t["sqnr_db"], "max_abs_err_ane_vs_fp32_lut4": t["max_abs_err_ane_vs_fp32_lut4"]}
            for t in bundle["lut_benchmark_tiles"]
        ],
        "vectors_bytes": len(canon.encode("utf-8")),
        "vectors_sha256": digest,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"VECTORS_SHA256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
