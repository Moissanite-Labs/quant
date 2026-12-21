#!/usr/bin/env python3
"""Independent pure-stdlib Python reference for NVFP4 + adaptive 4/6 + MC-FWHT-16.

Verifies bit-exact parity (nibbles, E4M3 scales, bypass/select_4 decisions, and
IEEE-754 binary32 dequantized hex outputs) against the ISO C11 implementation,
applies Holm-Bonferroni step-down correction to paired-bootstrap p-values, and
emits structured Leg 1 receipts.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BLOCK_SIZE = 16
E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_hex(x: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', x))[0]:08x}"


def hex_to_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(a + b)


def f32_sub(a: float, b: float) -> float:
    return f32(a - b)


def f32_mul(a: float, b: float) -> float:
    return f32(a * b)


def f32_div(a: float, b: float) -> float:
    return f32(a / b)


def float_to_e2m1_nibble(x: float) -> int:
    sign = 8 if x < 0.0 else 0
    ax = abs(x)
    if ax <= 0.25:
        mag = 0
    elif ax < 0.75:
        mag = 1
    elif ax <= 1.25:
        mag = 2
    elif ax < 1.75:
        mag = 3
    elif ax <= 2.5:
        mag = 4
    elif ax < 3.5:
        mag = 5
    elif ax <= 5.0:
        mag = 6
    else:
        mag = 7
    return sign | mag


def e2m1_nibble_to_float(nib: int) -> float:
    v = E2M1_LUT[nib & 7]
    return -v if (nib & 8) else v


def float_to_ue4m3(x: float) -> int:
    if not (x > 0.0):
        return 0
    if x >= 448.0:
        return 0x7E
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    exp_e4 = exp_f32 + 7
    if exp_e4 <= 0:
        scaled = float(x) * 512.0
        fl = math.floor(scaled)
        frac = scaled - fl
        q = int(fl)
        if frac > 0.5 or (frac == 0.5 and (q & 1)):
            q += 1
        if q <= 0:
            return 0
        if q >= 8:
            return 0x08
        return q
    mant = frac_f32 >> 20
    rem = frac_f32 & 0xFFFFF
    half = 0x80000
    if rem > half or (rem == half and (mant & 1)):
        mant += 1
        if mant == 8:
            mant = 0
            exp_e4 += 1
    if exp_e4 > 15 or (exp_e4 == 15 and mant >= 7):
        return 0x7E
    return (exp_e4 << 3) | (mant & 7)


def ue4m3_to_float(code: int) -> float:
    c = code & 0x7F
    if c == 0:
        return 0.0
    if c == 0x7F:
        return 448.0
    exp_e4 = c >> 3
    mant = c & 7
    if exp_e4 == 0:
        return f32(math.ldexp(float(mant), -9))
    return f32(math.ldexp(float(8 + mant), exp_e4 - 10))


def float_to_fp16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = (bits >> 16) & 0x8000
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    if exp_f32 == 128:
        return sign | 0x7BFF
    exp_h = exp_f32 + 15
    if exp_h >= 31:
        return sign | 0x7BFF
    if exp_h <= 0:
        if exp_h < -10:
            return sign
        sig = 0x800000 | frac_f32
        shift = 14 - exp_h
        mant = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (mant & 1)):
            mant += 1
        return sign | (mant & 0xFFFF)
    mant = frac_f32 >> 13
    rem = frac_f32 & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (mant & 1)):
        mant += 1
        if mant == 1024:
            mant = 0
            exp_h += 1
            if exp_h >= 31:
                return sign | 0x7BFF
    return sign | (exp_h << 10) | mant


def fp16_to_float(h: int) -> float:
    sign = (h & 0x8000) != 0
    exp_h = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp_h == 0:
        val = f32(math.ldexp(float(mant), -24))
    elif exp_h == 31:
        val = 65504.0
    else:
        val = f32(math.ldexp(float(1024 + mant), exp_h - 25))
    return f32(-val) if sign else val


def fwht16_f32(vec: Sequence[float]) -> List[float]:
    v = [f32(x) for x in vec]
    step = 1
    while step < BLOCK_SIZE:
        for i in range(0, BLOCK_SIZE, step << 1):
            for j in range(step):
                a = v[i + j]
                b = v[i + j + step]
                v[i + j] = f32_add(a, b)
                v[i + j + step] = f32_sub(a, b)
        step <<= 1
    return [f32_mul(x, 0.25) for x in v]


def crest_gate_bypass_f32(xb: Sequence[float]) -> Tuple[int, float]:
    s = 0.0
    for x in xb:
        s = f32_add(s, x)
    mu = f32_mul(s, 0.0625)
    c_amax = 0.0
    c_ss = 0.0
    for x in xb:
        c = f32_sub(x, mu)
        ac = abs(c)
        if ac > c_amax:
            c_amax = ac
        c_ss = f32_add(c_ss, f32_mul(c, c))
    lhs1 = f32_mul(f32_mul(2.0, c_amax), c_amax)
    lhs2 = f32_mul(f32_mul(48.0, mu), mu)
    return (1 if (lhs1 > c_ss and lhs2 < c_ss) else 0), mu


def quant_block_static6(
    src: Sequence[float], global_scale: float
) -> Tuple[List[int], int, List[float]]:
    amax = 0.0
    for v in src:
        av = abs(v)
        if av > amax:
            amax = av
    inv_g6 = f32_div(1.0, f32_mul(6.0, global_scale)) if global_scale > 0.0 else 0.0
    sc_u8 = float_to_ue4m3(f32_mul(amax, inv_g6))
    sc = f32_mul(ue4m3_to_float(sc_u8), global_scale)
    inv_sc = f32_div(1.0, sc) if sc > 0.0 else 0.0
    nibs: List[int] = []
    dq: List[float] = []
    for v in src:
        nib = float_to_e2m1_nibble(f32_mul(v, inv_sc))
        nibs.append(nib)
        dq.append(f32_mul(e2m1_nibble_to_float(nib), sc))
    return nibs, sc_u8, dq


def quant_block_46(
    src: Sequence[float], global_scale_46: float
) -> Tuple[int, List[int], int, List[float], float]:
    amax = 0.0
    for v in src:
        av = abs(v)
        if av > amax:
            amax = av
    inv_g6 = f32_div(1.0, f32_mul(6.0, global_scale_46)) if global_scale_46 > 0.0 else 0.0
    raw_s6 = f32_mul(amax, inv_g6)
    raw_s4 = f32_mul(raw_s6, 1.5)
    sc6_u8 = float_to_ue4m3(raw_s6)
    sc4_u8 = float_to_ue4m3(raw_s4)
    sc6 = f32_mul(ue4m3_to_float(sc6_u8), global_scale_46)
    sc4 = f32_mul(ue4m3_to_float(sc4_u8), global_scale_46)
    inv_sc6 = f32_div(1.0, sc6) if sc6 > 0.0 else 0.0
    inv_sc4 = f32_div(1.0, sc4) if sc4 > 0.0 else 0.0

    nib6: List[int] = []
    nib4: List[int] = []
    dq6: List[float] = []
    dq4: List[float] = []
    sse6 = 0.0
    sse4 = 0.0
    for v in src:
        n6 = float_to_e2m1_nibble(f32_mul(v, inv_sc6))
        q6 = f32_mul(e2m1_nibble_to_float(n6), sc6)
        d6 = f32_sub(q6, v)
        sse6 = f32_add(sse6, f32_mul(d6, d6))
        nib6.append(n6)
        dq6.append(q6)

        n4 = float_to_e2m1_nibble(f32_mul(v, inv_sc4))
        q4 = f32_mul(e2m1_nibble_to_float(n4), sc4)
        d4 = f32_sub(q4, v)
        sse4 = f32_add(sse4, f32_mul(d4, d4))
        nib4.append(n4)
        dq4.append(q4)

    if sse4 < sse6:
        return 1, nib4, sc4_u8, dq4, sse4
    return 0, nib6, sc6_u8, dq6, sse6


def run_arm_python(
    arm: str,
    blocks: Sequence[Sequence[float]],
    null_bypass: Optional[Sequence[int]] = None,
) -> Dict[str, List]:
    is_46 = arm in {
        "fouroversix_4_6",
        "braid_fwht16_unc_x_4_6",
        "braid_mcfwht16_x_4_6",
        "braid_adaptive_crest_x_4_6",
        "braid_adaptive_crest_x_4_6_fp16mu",
        "braid_joint_1bit_mse_x_4_6",
    }
    global_amax = 0.0
    global_amax_raw = 0.0
    global_amax_mc = 0.0

    for b, xb in enumerate(blocks):
        if arm in {"plain_nvfp4", "fouroversix_4_6"}:
            for v in xb:
                av = abs(v)
                if av > global_amax:
                    global_amax = av
        elif arm in {"fwht16_uncentered", "braid_fwht16_unc_x_4_6"}:
            for v in fwht16_f32(xb):
                av = abs(v)
                if av > global_amax:
                    global_amax = av
        elif arm in {"mcfwht16_nvfp4", "braid_mcfwht16_x_4_6"}:
            s = 0.0
            for v in xb:
                s = f32_add(s, v)
            mu = f32_mul(s, 0.0625)
            h = fwht16_f32([f32_sub(v, mu) for v in xb])
            h[0] = 0.0
            for v in h:
                av = abs(v)
                if av > global_amax:
                    global_amax = av
        elif arm in {
            "adaptive_crest_mcfwht16",
            "braid_adaptive_crest_x_4_6",
            "braid_adaptive_crest_x_4_6_fp16mu",
            "random_null_1bit_s0",
        }:
            if arm == "random_null_1bit_s0":
                if null_bypass is None:
                    raise ValueError("null_bypass required for random_null_1bit_s0")
                byp = int(null_bypass[b])
                s = 0.0
                for v in xb:
                    s = f32_add(s, v)
                mu = f32_mul(s, 0.0625)
            else:
                byp, mu = crest_gate_bypass_f32(xb)
            if byp:
                for v in xb:
                    av = abs(v)
                    if av > global_amax:
                        global_amax = av
            else:
                if arm == "braid_adaptive_crest_x_4_6_fp16mu":
                    mu = fp16_to_float(float_to_fp16(mu))
                h = fwht16_f32([f32_sub(v, mu) for v in xb])
                h[0] = 0.0
                for v in h:
                    av = abs(v)
                    if av > global_amax:
                        global_amax = av
        elif arm in {"exact_1bit_loss_mcfwht16", "braid_joint_1bit_mse_x_4_6"}:
            s = 0.0
            for v in xb:
                av = abs(v)
                if av > global_amax_raw:
                    global_amax_raw = av
                s = f32_add(s, v)
            mu = f32_mul(s, 0.0625)
            h = fwht16_f32([f32_sub(v, mu) for v in xb])
            h[0] = 0.0
            for v in h:
                av = abs(v)
                if av > global_amax_mc:
                    global_amax_mc = av
        else:
            raise ValueError(f"Unknown arm: {arm}")

    if arm in {"exact_1bit_loss_mcfwht16", "braid_joint_1bit_mse_x_4_6"}:
        global_amax = max(global_amax_raw, global_amax_mc)

    e4m3_cap = 256.0 if is_46 else 448.0
    global_scale = f32_div(global_amax, f32_mul(6.0, e4m3_cap)) if global_amax > 0.0 else 1.0

    scales: List[int] = []
    bypasses: List[int] = []
    select4s: List[int] = []
    nibbles: List[int] = []
    dq_hex: List[str] = []

    for b, xb in enumerate(blocks):
        if arm == "plain_nvfp4":
            nibs, sc, dq = quant_block_static6(xb, global_scale)
            byp, sel4 = 1, 0
        elif arm == "fouroversix_4_6":
            sel4, nibs, sc, dq, _ = quant_block_46(xb, global_scale)
            byp = 1
        elif arm in {"fwht16_uncentered", "braid_fwht16_unc_x_4_6"}:
            h = fwht16_f32(xb)
            if arm == "fwht16_uncentered":
                nibs, sc, dq_h = quant_block_static6(h, global_scale)
                sel4 = 0
            else:
                sel4, nibs, sc, dq_h, _ = quant_block_46(h, global_scale)
            dq = fwht16_f32(dq_h)
            byp = 0
        elif arm in {"mcfwht16_nvfp4", "braid_mcfwht16_x_4_6"}:
            s = 0.0
            for v in xb:
                s = f32_add(s, v)
            mu = f32_mul(s, 0.0625)
            h = fwht16_f32([f32_sub(v, mu) for v in xb])
            h[0] = 0.0
            if arm == "mcfwht16_nvfp4":
                nibs, sc, dq_h = quant_block_static6(h, global_scale)
                sel4 = 0
            else:
                sel4, nibs, sc, dq_h, _ = quant_block_46(h, global_scale)
            inv_h = fwht16_f32(dq_h)
            dq = [f32_add(v, mu) for v in inv_h]
            byp = 0
        elif arm in {
            "adaptive_crest_mcfwht16",
            "braid_adaptive_crest_x_4_6",
            "braid_adaptive_crest_x_4_6_fp16mu",
            "random_null_1bit_s0",
        }:
            if arm == "random_null_1bit_s0":
                if null_bypass is None:
                    raise ValueError("null_bypass required for random_null_1bit_s0")
                byp = int(null_bypass[b])
                s = 0.0
                for v in xb:
                    s = f32_add(s, v)
                mu = f32_mul(s, 0.0625)
            else:
                byp, mu = crest_gate_bypass_f32(xb)
            if byp:
                if is_46:
                    sel4, nibs, sc, dq, _ = quant_block_46(xb, global_scale)
                else:
                    nibs, sc, dq = quant_block_static6(xb, global_scale)
                    sel4 = 0
            else:
                if arm == "braid_adaptive_crest_x_4_6_fp16mu":
                    mu = fp16_to_float(float_to_fp16(mu))
                h = fwht16_f32([f32_sub(v, mu) for v in xb])
                h[0] = 0.0
                if is_46:
                    sel4, nibs, sc, dq_h, _ = quant_block_46(h, global_scale)
                else:
                    nibs, sc, dq_h = quant_block_static6(h, global_scale)
                    sel4 = 0
                inv_h = fwht16_f32(dq_h)
                dq = [f32_add(v, mu) for v in inv_h]
        elif arm in {"exact_1bit_loss_mcfwht16", "braid_joint_1bit_mse_x_4_6"}:
            if is_46:
                sel4_r, nib_r, sc_r, dq_r, sse_r = quant_block_46(xb, global_scale)
            else:
                nib_r, sc_r, dq_r = quant_block_static6(xb, global_scale)
                sel4_r = 0
                sse_r = 0.0
                for i in range(BLOCK_SIZE):
                    d = f32_sub(dq_r[i], xb[i])
                    sse_r = f32_add(sse_r, f32_mul(d, d))
            s = 0.0
            for v in xb:
                s = f32_add(s, v)
            mu = f32_mul(s, 0.0625)
            h = fwht16_f32([f32_sub(v, mu) for v in xb])
            h[0] = 0.0
            if is_46:
                sel4_m, nib_m, sc_m, dq_mh, _ = quant_block_46(h, global_scale)
            else:
                nib_m, sc_m, dq_mh = quant_block_static6(h, global_scale)
                sel4_m = 0
            inv_h = fwht16_f32(dq_mh)
            dq_m = [f32_add(v, mu) for v in inv_h]
            sse_m = 0.0
            for i in range(BLOCK_SIZE):
                d = f32_sub(dq_m[i], xb[i])
                sse_m = f32_add(sse_m, f32_mul(d, d))
            if sse_r <= sse_m:
                byp, sel4, sc, nibs, dq = 1, sel4_r, sc_r, nib_r, dq_r
            else:
                byp, sel4, sc, nibs, dq = 0, sel4_m, sc_m, nib_m, dq_m
        else:
            raise ValueError(f"Unknown arm: {arm}")

        scales.append(sc)
        bypasses.append(byp)
        select4s.append(sel4)
        nibbles.extend(nibs)
        dq_hex.extend(f32_to_hex(v) for v in dq)

    return {
        "scales": scales,
        "bypass": bypasses,
        "select4": select4s,
        "nibbles": nibbles,
        "dq_hex": dq_hex,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, p_values[idx] * (m - rank))
        if cand > running_max:
            running_max = cand
        adjusted[idx] = running_max
    return adjusted


def verify_parity(parity_json_path: Path) -> Dict[str, object]:
    data = json.loads(parity_json_path.read_text(encoding="utf-8"))
    n_blocks = int(data["n_blocks"])
    raw_floats = [hex_to_f32(h) for h in data["input_hex"]]
    if len(raw_floats) != n_blocks * BLOCK_SIZE:
        raise ValueError("Input hex length mismatch")
    blocks = [
        raw_floats[b * BLOCK_SIZE : (b + 1) * BLOCK_SIZE] for b in range(n_blocks)
    ]
    null_bypass = [int(v) for v in data["null_bypass"]]

    total_mismatches = 0
    per_arm: Dict[str, Dict[str, int]] = {}
    for arm_name, c_out in data["arms"].items():
        py_out = run_arm_python(arm_name, blocks, null_bypass)
        m_sc = sum(a != b for a, b in zip(c_out["scales"], py_out["scales"]))
        m_byp = sum(a != b for a, b in zip(c_out["bypass"], py_out["bypass"]))
        m_sel4 = sum(a != b for a, b in zip(c_out["select4"], py_out["select4"]))
        m_nib = sum(a != b for a, b in zip(c_out["nibbles"], py_out["nibbles"]))
        m_dq = sum(a != b for a, b in zip(c_out["dq_hex"], py_out["dq_hex"]))
        arm_tot = m_sc + m_byp + m_sel4 + m_nib + m_dq
        total_mismatches += arm_tot
        per_arm[arm_name] = {
            "scale_mismatches": m_sc,
            "bypass_mismatches": m_byp,
            "select4_mismatches": m_sel4,
            "nibble_mismatches": m_nib,
            "dq_hex_mismatches": m_dq,
        }

    # Independent involution check on FWHT-16 (H^2 = I)
    probe = [f32(float(i - 7) * 0.375) for i in range(BLOCK_SIZE)]
    inv_err = max(abs(a - b) for a, b in zip(probe, fwht16_f32(fwht16_f32(probe))))

    # Equal-multiset permutation blindness check:
    # A Walsh-aligned block and a coordinate permutation of the exact same multiset
    # force any permutation-invariant gate (crest factor) to emit identical decisions,
    # whereas exact 1-bit block-loss selection separates them with zero regret.
    perm_check = verify_permutation_blindness()

    return {
        "n_blocks": n_blocks,
        "n_arms": len(per_arm),
        "total_mismatches": total_mismatches,
        "fwht16_involution_max_err": inv_err,
        "permutation_blindness_check": perm_check,
        "per_arm": per_arm,
        "status": (
            "PASS"
            if total_mismatches == 0 and inv_err <= 1e-6 and perm_check["verified"]
            else "FAIL"
        ),
    }


def verify_permutation_blindness() -> Dict[str, object]:
    """Verify equal-multiset permutation blindness of crest gate vs exact 1-bit loss gate."""
    # Block A: Walsh-structured 2-level multiset (concentrated in Walsh spectrum -> raw beats FWHT)
    # Block B: Coordinate permutation of exact same multiset (flat Walsh spectrum -> FWHT beats raw)
    x_walsh = [
        f32(v)
        for v in (
            5.0, 5.0, 5.0, 5.0,
            -5.0, -5.0, -5.0, -5.0,
            1.1, 1.1, 1.1, 1.1,
            -1.1, -1.1, -1.1, -1.1,
        )
    ]
    perm = [0, 8, 4, 12, 1, 5, 9, 13, 2, 14, 6, 10, 15, 3, 11, 7]
    x_perm = [x_walsh[i] for i in perm]
    if sorted(x_walsh) != sorted(x_perm):
        raise RuntimeError("Permutation check failed: multisets differ")

    byp_a, _ = crest_gate_bypass_f32(x_walsh)
    byp_b, _ = crest_gate_bypass_f32(x_perm)

    out_ex = run_arm_python("exact_1bit_loss_mcfwht16", [x_walsh, x_perm])
    out_j46 = run_arm_python("braid_joint_1bit_mse_x_4_6", [x_walsh, x_perm])
    out_cr = run_arm_python("adaptive_crest_mcfwht16", [x_walsh, x_perm])

    def block_sse(dq_hex: Sequence[str], x_ref: Sequence[float]) -> float:
        dq = [hex_to_f32(h) for h in dq_hex]
        return sum((a - b) * (a - b) for a, b in zip(dq, x_ref))

    sse_cr_a = block_sse(out_cr["dq_hex"][:16], x_walsh)
    sse_cr_b = block_sse(out_cr["dq_hex"][16:], x_perm)
    sse_ex_a = block_sse(out_ex["dq_hex"][:16], x_walsh)
    sse_ex_b = block_sse(out_ex["dq_hex"][16:], x_perm)
    sse_j46_a = block_sse(out_j46["dq_hex"][:16], x_walsh)
    sse_j46_b = block_sse(out_j46["dq_hex"][16:], x_perm)

    crest_blind = byp_a == byp_b
    exact_separates = out_ex["bypass"][0] != out_ex["bypass"][1]
    exact_strictly_better = (sse_ex_a + sse_ex_b) < (sse_cr_a + sse_cr_b)
    return {
        "crest_bypass_pair": [byp_a, byp_b],
        "exact_1bit_bypass_pair": out_ex["bypass"],
        "joint_46_bypass_pair": out_j46["bypass"],
        "crest_total_sse": sse_cr_a + sse_cr_b,
        "exact_1bit_total_sse": sse_ex_a + sse_ex_b,
        "joint_46_total_sse": sse_j46_a + sse_j46_b,
        "crest_blind": crest_blind,
        "exact_separates": exact_separates,
        "exact_strictly_better": exact_strictly_better,
        "verified": bool(crest_blind and exact_separates and exact_strictly_better),
    }


def enrich_benchmark_with_holm(bench_json_path: Path, out_json_path: Path) -> Dict[str, object]:
    data = json.loads(bench_json_path.read_text(encoding="utf-8"))
    regimes = data["regimes"]

    # Collect family-wise Holm-Bonferroni across all 8 regimes x 8 contrasts = 64 tests per metric
    keys: List[Tuple[str, str]] = []
    p_rec: List[float] = []
    p_proj: List[float] = []
    p_flip: List[float] = []
    for reg_name, rdata in regimes.items():
        for cname, cdata in rdata["paired_bootstrap"].items():
            keys.append((reg_name, cname))
            p_rec.append(float(cdata["rec_p_raw"]))
            p_proj.append(float(cdata["proj_p_raw"]))
            p_flip.append(float(cdata["flip_p_raw"]))

    adj_rec = holm_bonferroni(p_rec)
    adj_proj = holm_bonferroni(p_proj)
    adj_flip = holm_bonferroni(p_flip)

    for (reg_name, cname), ar, ap, af in zip(keys, adj_rec, adj_proj, adj_flip):
        cdata = regimes[reg_name]["paired_bootstrap"][cname]
        cdata["rec_p_holm"] = ar
        cdata["proj_p_holm"] = ap
        cdata["flip_p_holm"] = af

    # Aggregate 3-seed matched-rate random null and classify each regime's interaction verdict
    summary_rows: List[Dict[str, object]] = []
    for reg_name, rdata in regimes.items():
        arms = rdata["arms"]
        null_rec = sum(
            arms[f"random_null_1bit_s{s}"]["rec_rel_l2"] for s in range(3)
        ) / 3.0
        null_proj = sum(
            arms[f"random_null_1bit_s{s}"]["proj_rel_l2"] for s in range(3)
        ) / 3.0
        null_flip = sum(
            arms[f"random_null_1bit_s{s}"]["argmax_flip_rate"] for s in range(3)
        ) / 3.0
        rdata["random_null_3seed_mean"] = {
            "rec_rel_l2": null_rec,
            "proj_rel_l2": null_proj,
            "argmax_flip_rate": null_flip,
        }

        ic = rdata["interaction"]["crest_x_4_6"]
        im = rdata["interaction"]["mcfwht_x_4_6"]
        e_crest_46 = arms["braid_adaptive_crest_x_4_6"]["rec_rel_l2"]
        e_crest = arms["adaptive_crest_mcfwht16"]["rec_rel_l2"]
        e_46 = arms["fouroversix_4_6"]["rec_rel_l2"]
        e_mc_46 = arms["braid_mcfwht16_x_4_6"]["rec_rel_l2"]
        e_mc = arms["mcfwht16_nvfp4"]["rec_rel_l2"]

        best_parent_crest = min(e_crest, e_46)
        if e_crest_46 < best_parent_crest - 1e-12:
            if ic["interaction_ratio_rho"] <= 1.0:
                verdict = "SYNERGISTIC_SUPER_MULTIPLICATIVE"
            else:
                verdict = "CONSTRUCTIVE_SUB_MULTIPLICATIVE"
        elif abs(e_crest_46 - best_parent_crest) <= 1e-12:
            verdict = "BOUNDARY_EXACT_TIE_RECOVERY"
        else:
            verdict = "DESTRUCTIVE_INTERFERENCE"

        best_parent_mc = min(e_mc, e_46)
        if e_mc_46 < best_parent_mc - 1e-12:
            mc_verdict = (
                "SYNERGISTIC_SUPER_MULTIPLICATIVE"
                if im["interaction_ratio_rho"] <= 1.0
                else "CONSTRUCTIVE_SUB_MULTIPLICATIVE"
            )
        else:
            mc_verdict = "DESTRUCTIVE_INTERFERENCE"

        rdata["interaction"]["crest_x_4_6"]["verdict"] = verdict
        rdata["interaction"]["mcfwht_x_4_6"]["verdict"] = mc_verdict
        summary_rows.append(
            {
                "regime": reg_name,
                "plain_rec_l2": arms["plain_nvfp4"]["rec_rel_l2"],
                "fouroversix_rec_l2": e_46,
                "mcfwht_rec_l2": arms["mcfwht16_nvfp4"]["rec_rel_l2"],
                "crest_rec_l2": e_crest,
                "exact_1bit_loss_rec_l2": arms["exact_1bit_loss_mcfwht16"]["rec_rel_l2"],
                "braid_mc_46_rec_l2": arms["braid_mcfwht16_x_4_6"]["rec_rel_l2"],
                "braid_crest_46_rec_l2": e_crest_46,
                "braid_crest_46_fp16mu_rec_l2": arms["braid_adaptive_crest_x_4_6_fp16mu"]["rec_rel_l2"],
                "braid_joint_1bit_rec_l2": arms["braid_joint_1bit_mse_x_4_6"]["rec_rel_l2"],
                "null_3seed_rec_l2": null_rec,
                "incr_46_on_crest_pct": ic["incr_46_on_crest_pct"],
                "rho_crest_x_46": ic["interaction_ratio_rho"],
                "rho_mc_x_46": im["interaction_ratio_rho"],
                "verdict": verdict,
                "braid_crest_46_flip": arms["braid_adaptive_crest_x_4_6"]["argmax_flip_rate"],
                "plain_flip": arms["plain_nvfp4"]["argmax_flip_rate"],
                "fouroversix_flip": arms["fouroversix_4_6"]["argmax_flip_rate"],
            }
        )

    data["summary_table"] = summary_rows
    out_json_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Leg 1 NVFP4 x 4/6 x MC-FWHT Python reference")
    parser.add_argument("--verify-parity", type=Path, default=None)
    parser.add_argument("--enrich-bench", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_parity is not None:
        res = verify_parity(args.verify_parity)
        payload = json.dumps(res, indent=2, sort_keys=True) + "\n"
        if args.out is not None:
            args.out.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
        return 0 if res["status"] == "PASS" else 1

    if args.enrich_bench is not None:
        out_path = args.out if args.out is not None else args.enrich_bench
        data = enrich_benchmark_with_holm(args.enrich_bench, out_path)
        sys.stdout.write(json.dumps({"regimes": len(data["summary_table"]), "status": "OK"}) + "\n")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
