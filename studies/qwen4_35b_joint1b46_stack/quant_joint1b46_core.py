#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact NVFP4 block-16 quantization operators: Plain, Adaptive 4/6, MC-FWHT-16, and Joint1b x 4/6.

Provides two completely independent implementations verified for 0-mismatch IEEE-754
binary32 parity across edge cases, Walsh equal-multiset traps, and random regimes:
  1. Pure-stdlib Python reference oracle (zero third-party imports) suitable for
     offline CPU verification and bit-level receipt replay.
  2. Vectorized PyTorch implementation with chunk-size-invariant per-matrix
     domain-matched global scales for GPU evaluation on large MoE models.

Zero bare assert statements; explicit runtime validation via require().
"""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Sequence, Tuple

BLOCK_SIZE = 16
E2M1_LUT: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
UE4M3_MAX_CODE = 0x7E
UE4M3_MAX_VAL = 448.0
FOUR_SIX_SCALE_DENOM = 256.0

SCHEME_BPW: Dict[str, float] = {
    "plain_nvfp4": 4.5,
    "adaptive_46": 4.5,
    "mcfwht16_nvfp4": 5.5,
    "joint1b_46": 5.5625,
}

# Canonical Walsh equal-multiset permutation witness:
# WALSH_CANONICAL_A and its permutation B have identical sorted magnitudes, mean,
# variance, kurtosis, and crest factor, yet differ sharply in Hadamard concentration.
WALSH_CANONICAL_A: Tuple[float, ...] = (
    5.0, 5.0, 5.0, 5.0,
    -5.0, -5.0, -5.0, -5.0,
    1.1, 1.1, 1.1, 1.1,
    -1.1, -1.1, -1.1, -1.1,
)
WALSH_PERM: Tuple[int, ...] = (
    0, 8, 4, 12, 1, 5, 9, 13, 2, 14, 6, 10, 15, 3, 11, 7,
)


def require(cond: bool, msg: str) -> None:
    """Explicit invariant check preserved under python3 -O."""
    if not cond:
        raise RuntimeError(msg)


def bpw_for_scheme(scheme: str) -> float:
    """Return exact effective bits per weight for a block-16 NVFP4 scheme."""
    if scheme not in SCHEME_BPW:
        raise ValueError(f"Unsupported quantization scheme: {scheme!r}")
    return SCHEME_BPW[scheme]


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib IEEE-754 Binary32 / Binary16 / UE4M3 / E2M1 Reference Oracle
# ---------------------------------------------------------------------------


def f32(x: float) -> float:
    """Round Python float to exact IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_to_hex(x: float) -> str:
    """Format IEEE-754 binary32 bit pattern as lowercase 8-char hex."""
    return f"{struct.unpack('<I', struct.pack('<f', float(x)))[0]:08x}"


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_sub(a: float, b: float) -> float:
    return f32(f32(a) - f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def tree_sum16_f32(v: Sequence[float]) -> float:
    """Exact pairwise binary tree reduction matching warp/SIMD block-16 sum."""
    require(len(v) == BLOCK_SIZE, f"Expected 16 elements, got {len(v)}")
    l0 = f32_add(f32_add(v[0], v[1]), f32_add(v[2], v[3]))
    l1 = f32_add(f32_add(v[4], v[5]), f32_add(v[6], v[7]))
    l2 = f32_add(f32_add(v[8], v[9]), f32_add(v[10], v[11]))
    l3 = f32_add(f32_add(v[12], v[13]), f32_add(v[14], v[15]))
    return f32_add(f32_add(l0, l1), f32_add(l2, l3))


def float_to_e2m1_nibble(x: float) -> int:
    """Quantize scalar float32 to signed E2M1 4-bit nibble (tie-to-even)."""
    xf = f32(x)
    sign = 8 if xf < 0.0 else 0
    ax = abs(xf)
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
    """Decode signed E2M1 4-bit nibble to exact float32 value."""
    v = E2M1_LUT[nib & 7]
    return f32(-v) if (nib & 8) else f32(v)


def float_to_ue4m3(x: float) -> int:
    """Quantize positive float32 scale to unsigned E4M3FN code in [0x00, 0x7E] (tie-to-even)."""
    xf = f32(x)
    if not (xf > 0.0):
        return 0
    if xf >= UE4M3_MAX_VAL:
        return UE4M3_MAX_CODE
    bits = struct.unpack("<I", struct.pack("<f", xf))[0]
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    exp_e4 = exp_f32 + 7
    if exp_e4 <= 0:
        scaled = float(xf) * 512.0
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
        return UE4M3_MAX_CODE
    return (exp_e4 << 3) | (mant & 7)


def ue4m3_to_float(code: int) -> float:
    """Decode unsigned E4M3FN code to exact IEEE-754 float32."""
    c = code & 0x7F
    if c == 0:
        return 0.0
    if c == 0x7F:
        return UE4M3_MAX_VAL
    exp_e4 = c >> 3
    mant = c & 7
    if exp_e4 == 0:
        return f32(math.ldexp(float(mant), -9))
    return f32(math.ldexp(float(8 + mant), exp_e4 - 10))


def float_to_fp16(x: float) -> int:
    """Encode finite float32 to IEEE-754 binary16 uint16 (tie-to-even, saturating at +-65504)."""
    xf = f32(x)
    bits = struct.unpack("<I", struct.pack("<f", xf))[0]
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
    """Decode IEEE-754 binary16 uint16 to exact float32."""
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
    """Exact 4-stage orthonormal Sylvester FWHT_16 in IEEE-754 float32."""
    require(len(vec) == BLOCK_SIZE, f"Expected 16 elements, got {len(vec)}")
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


def quant_block_static6_ref(
    src: Sequence[float], global_scale: float
) -> Tuple[List[int], int, List[float], float]:
    """Reference static-6 NVFP4 block-16 quantizer with tree-summed float32 SSE."""
    amax = 0.0
    for v in src:
        av = abs(f32(v))
        if av > amax:
            amax = av
    inv_g6 = f32_div(1.0, f32_mul(6.0, global_scale)) if global_scale > 0.0 else 0.0
    sc_u8 = float_to_ue4m3(f32_mul(amax, inv_g6))
    sc = f32_mul(ue4m3_to_float(sc_u8), global_scale)
    inv_sc = f32_div(1.0, sc) if sc > 0.0 else 0.0
    nibs: List[int] = []
    dq: List[float] = []
    errs: List[float] = []
    for v in src:
        vf = f32(v)
        nib = float_to_e2m1_nibble(f32_mul(vf, inv_sc))
        qv = f32_mul(e2m1_nibble_to_float(nib), sc)
        dv = f32_sub(qv, vf)
        nibs.append(nib)
        dq.append(qv)
        errs.append(f32_mul(dv, dv))
    return nibs, sc_u8, dq, tree_sum16_f32(errs)


def quant_block_46_ref(
    src: Sequence[float], global_scale_46: float
) -> Tuple[bool, List[int], int, List[float], float]:
    """Reference adaptive 4/6 NVFP4 block-16 quantizer with tree-summed float32 SSE."""
    amax = 0.0
    for v in src:
        av = abs(f32(v))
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
    e6: List[float] = []
    e4: List[float] = []
    for v in src:
        vf = f32(v)
        n6 = float_to_e2m1_nibble(f32_mul(vf, inv_sc6))
        q6 = f32_mul(e2m1_nibble_to_float(n6), sc6)
        d6 = f32_sub(q6, vf)
        nib6.append(n6)
        dq6.append(q6)
        e6.append(f32_mul(d6, d6))

        n4 = float_to_e2m1_nibble(f32_mul(vf, inv_sc4))
        q4 = f32_mul(e2m1_nibble_to_float(n4), sc4)
        d4 = f32_sub(q4, vf)
        nib4.append(n4)
        dq4.append(q4)
        e4.append(f32_mul(d4, d4))

    sse6 = tree_sum16_f32(e6)
    sse4 = tree_sum16_f32(e4)
    if sse4 < sse6:
        return True, nib4, sc4_u8, dq4, sse4
    return False, nib6, sc6_u8, dq6, sse6


def compute_domain_amaxes_ref(blocks: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """Compute exact (amax_raw, amax_mc) across all 16-element blocks of a matrix."""
    amax_raw = 0.0
    amax_mc = 0.0
    for xb in blocks:
        xf = [f32(v) for v in xb]
        for v in xf:
            av = abs(v)
            if av > amax_raw:
                amax_raw = av
        mu_raw = f32_mul(tree_sum16_f32(xf), 0.0625)
        mu_h = float_to_fp16(mu_raw)
        mu_f = fp16_to_float(mu_h)
        h = fwht16_f32([f32_sub(v, mu_f) for v in xf])
        h[0] = 0.0
        for v in h:
            av = abs(v)
            if av > amax_mc:
                amax_mc = av
    return amax_raw, amax_mc


def quant_matrix_ref(blocks: Sequence[Sequence[float]], scheme: str) -> Dict[str, Any]:
    """Pure-stdlib reference quantizer + dequantizer for a single matrix of 16-blocks."""
    require(scheme in SCHEME_BPW, f"Unsupported scheme: {scheme!r}")
    amax_raw, amax_mc = compute_domain_amaxes_ref(blocks)
    gs_raw_6 = f32_div(amax_raw, f32_mul(6.0, UE4M3_MAX_VAL))
    gs_raw_46 = f32_div(amax_raw, f32_mul(6.0, FOUR_SIX_SCALE_DENOM))
    gs_mc_6 = f32_div(amax_mc, f32_mul(6.0, UE4M3_MAX_VAL))
    gs_mc_46 = f32_div(amax_mc, f32_mul(6.0, FOUR_SIX_SCALE_DENOM))

    dq_blocks: List[List[float]] = []
    nibs_out: List[List[int]] = []
    scales_out: List[int] = []
    mu_out: List[int] = []
    bypass_out: List[bool] = []
    sel4_out: List[bool] = []
    sse_f64 = 0.0
    energy_f64 = 0.0

    for xb in blocks:
        xf = [f32(v) for v in xb]
        for v in xf:
            energy_f64 += float(v) * float(v)

        if scheme == "plain_nvfp4":
            nibs, sc_u8, dq, _ = quant_block_static6_ref(xf, gs_raw_6)
            sel4 = False
            byp = True
            mu_h = 0
        elif scheme == "adaptive_46":
            sel4, nibs, sc_u8, dq, _ = quant_block_46_ref(xf, gs_raw_46)
            byp = True
            mu_h = 0
        elif scheme == "mcfwht16_nvfp4":
            mu_raw = f32_mul(tree_sum16_f32(xf), 0.0625)
            mu_h = float_to_fp16(mu_raw)
            mu_f = fp16_to_float(mu_h)
            h = fwht16_f32([f32_sub(v, mu_f) for v in xf])
            h[0] = 0.0
            nibs, sc_u8, dq_h, _ = quant_block_static6_ref(h, gs_mc_6)
            dq = [f32_add(v, mu_f) for v in fwht16_f32(dq_h)]
            sel4 = False
            byp = False
        else:  # joint1b_46
            sel4_raw, nibs_raw, sc_raw, dq_raw, l0 = quant_block_46_ref(xf, gs_raw_46)
            mu_raw = f32_mul(tree_sum16_f32(xf), 0.0625)
            mu_h_cand = float_to_fp16(mu_raw)
            mu_f = fp16_to_float(mu_h_cand)
            h = fwht16_f32([f32_sub(v, mu_f) for v in xf])
            dc_err = f32_mul(h[0], h[0])
            h[0] = 0.0
            sel4_mc, nibs_mc, sc_mc, dq_h, sse_mc = quant_block_46_ref(h, gs_mc_46)
            l1 = f32_add(sse_mc, dc_err)
            byp = l0 <= l1
            if byp:
                nibs = nibs_raw
                sc_u8 = sc_raw
                mu_h = 0
                sel4 = sel4_raw
                dq = dq_raw
            else:
                nibs = nibs_mc
                sc_u8 = sc_mc
                mu_h = mu_h_cand
                sel4 = sel4_mc
                dq = [f32_add(v, mu_f) for v in fwht16_f32(dq_h)]

        for a, b in zip(dq, xf):
            d = float(a) - float(b)
            sse_f64 += d * d
        dq_blocks.append(dq)
        nibs_out.append(nibs)
        scales_out.append(sc_u8)
        mu_out.append(mu_h)
        bypass_out.append(byp)
        sel4_out.append(sel4)

    return {
        "scheme": scheme,
        "bpw": bpw_for_scheme(scheme),
        "n_blocks": len(blocks),
        "n_bypass": sum(1 for b in bypass_out if b),
        "n_sel4": sum(1 for s in sel4_out if s),
        "amax_raw": amax_raw,
        "amax_mc": amax_mc,
        "dq_blocks": dq_blocks,
        "nibbles": nibs_out,
        "scales_u8": scales_out,
        "mu_fp16": mu_out,
        "bypass": bypass_out,
        "sel4": sel4_out,
        "sse_f64": sse_f64,
        "energy_f64": energy_f64,
    }


def verify_walsh_permutation_witness() -> Dict[str, Any]:
    """Verify exact Walsh permutation witness: identical multiset, distinct Joint1b bypass."""
    blk_a = list(WALSH_CANONICAL_A)
    blk_b = [WALSH_CANONICAL_A[idx] for idx in WALSH_PERM]
    require(sorted(blk_a) == sorted(blk_b), "Walsh witness multiset mismatch")
    res = quant_matrix_ref([blk_a, blk_b], "joint1b_46")
    # Block A concentrates onto a single Walsh coordinate -> MC-FWHT wins (bypass=False)
    # Block B spreads across Walsh coordinates -> raw 4/6 wins (bypass=True)
    require(
        res["bypass"][0] is False and res["bypass"][1] is True,
        f"Walsh witness bypass unexpected: {res['bypass']}",
    )
    res_plain46 = quant_matrix_ref([blk_a, blk_b], "adaptive_46")
    res_mc = quant_matrix_ref([blk_a, blk_b], "mcfwht16_nvfp4")
    require(
        res["sse_f64"] < res_plain46["sse_f64"] and res["sse_f64"] < res_mc["sse_f64"],
        "Joint1b x 4/6 must strictly beat both 4/6 and MC-FWHT-16 on Walsh witness",
    )
    return {
        "bypass_a": res["bypass"][0],
        "bypass_b": res["bypass"][1],
        "sse_joint1b_46": res["sse_f64"],
        "sse_adaptive_46": res_plain46["sse_f64"],
        "sse_mcfwht16": res_mc["sse_f64"],
    }


# ---------------------------------------------------------------------------
# 2. Vectorized Bit-Exact PyTorch Implementation (Chunk-Size Invariant)
# ---------------------------------------------------------------------------


def _build_ue4m3_decode_lut_torch(device: Any) -> Any:
    import torch

    vals = [ue4m3_to_float(c) for c in range(128)]
    return torch.tensor(vals, dtype=torch.float32, device=device)


def float_to_ue4m3_torch(x: Any) -> Any:
    """Bit-exact vectorized IEEE-754 float32 -> UE4M3FN uint8/int64 code (0..126)."""
    import torch

    xf = x.to(torch.float32).contiguous()
    bits = xf.view(torch.int32)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    exp_e4 = exp_f32 + 7

    # Normal range (exp_e4 >= 1)
    mant = frac_f32 >> 20
    rem = frac_f32 & 0xFFFFF
    round_up = (rem > 0x80000) | ((rem == 0x80000) & ((mant & 1) != 0))
    mant_r = mant + round_up.to(torch.int32)
    carry = mant_r == 8
    mant_f = torch.where(carry, torch.zeros_like(mant_r), mant_r)
    exp_f = exp_e4 + carry.to(torch.int32)
    norm_code = (exp_f << 3) | (mant_f & 7)
    sat_norm = (exp_f > 15) | ((exp_f == 15) & (mant_f >= 7))
    norm_code = torch.where(sat_norm, torch.full_like(norm_code, UE4M3_MAX_CODE), norm_code)

    # Subnormal range (exp_e4 <= 0): scaled = x * 512.0, tie-to-even integer in [0, 8]
    scaled = xf * 512.0
    fl = torch.floor(scaled)
    frac = scaled - fl
    q = fl.to(torch.int32)
    sub_up = (frac > 0.5) | ((frac == 0.5) & ((q & 1) != 0))
    q = q + sub_up.to(torch.int32)
    sub_code = q.clamp(min=0, max=8)

    code = torch.where(exp_e4 <= 0, sub_code, norm_code)
    code = torch.where(xf > 0.0, code, torch.zeros_like(code))
    code = torch.where(xf >= UE4M3_MAX_VAL, torch.full_like(code, UE4M3_MAX_CODE), code)
    return code.to(torch.int64)


def tree_sum16_torch(v: Any) -> Any:
    """Exact IEEE-754 float32 pairwise reduction tree over last dim of size 16."""
    s8 = v[..., 0::2] + v[..., 1::2]
    s4 = s8[..., 0::2] + s8[..., 1::2]
    s2 = s4[..., 0::2] + s4[..., 1::2]
    return s2[..., 0] + s2[..., 1]


def fwht16_torch(v: Any) -> Any:
    """Exact 4-stage IEEE-754 float32 butterfly matching fwht16_f32 bit-for-bit."""
    import torch

    prefix = v.shape[:-1]
    x = v.reshape(*prefix, 8, 2)
    x = torch.stack((x[..., 0] + x[..., 1], x[..., 0] - x[..., 1]), dim=-1)
    x = x.reshape(*prefix, 4, 2, 2)
    x = torch.cat((x[..., 0:1, :] + x[..., 1:2, :], x[..., 0:1, :] - x[..., 1:2, :]), dim=-2)
    x = x.reshape(*prefix, 2, 2, 4)
    x = torch.cat((x[..., 0:1, :] + x[..., 1:2, :], x[..., 0:1, :] - x[..., 1:2, :]), dim=-2)
    x = x.reshape(*prefix, 2, 8)
    x = torch.cat((x[..., 0:1, :] + x[..., 1:2, :], x[..., 0:1, :] - x[..., 1:2, :]), dim=-2)
    return x.reshape_as(v) * 0.25


def _quant_e2m1_dq_torch(scaled: Any, e2m1_lut: Any) -> Any:
    import torch

    ax = scaled.abs()
    mag = (
        (ax > 0.25).to(torch.int64)
        + (ax >= 0.75).to(torch.int64)
        + (ax > 1.25).to(torch.int64)
        + (ax >= 1.75).to(torch.int64)
        + (ax > 2.5).to(torch.int64)
        + (ax >= 3.5).to(torch.int64)
        + (ax > 5.0).to(torch.int64)
    )
    dq_abs = e2m1_lut[mag]
    return torch.where(scaled < 0.0, -dq_abs, dq_abs)


def _quant_block_static6_torch(
    src: Any, gs: Any, ue4m3_lut: Any, e2m1_lut: Any
) -> Any:
    import torch

    amax = src.abs().amax(dim=-1)
    inv_g6 = torch.where(gs > 0.0, 1.0 / (6.0 * gs), torch.zeros_like(gs))
    sc_u8 = float_to_ue4m3_torch(amax * inv_g6)
    sc = ue4m3_lut[sc_u8] * gs
    inv_sc = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))
    return _quant_e2m1_dq_torch(src * inv_sc.unsqueeze(-1), e2m1_lut) * sc.unsqueeze(-1)


def _quant_block_46_torch(
    src: Any, gs_46: Any, ue4m3_lut: Any, e2m1_lut: Any
) -> Tuple[Any, Any, Any]:
    import torch

    amax = src.abs().amax(dim=-1)
    inv_g6 = torch.where(gs_46 > 0.0, 1.0 / (6.0 * gs_46), torch.zeros_like(gs_46))
    raw_s6 = amax * inv_g6
    raw_s4 = raw_s6 * 1.5

    sc6 = ue4m3_lut[float_to_ue4m3_torch(raw_s6)] * gs_46
    sc4 = ue4m3_lut[float_to_ue4m3_torch(raw_s4)] * gs_46
    inv_sc6 = torch.where(sc6 > 0.0, 1.0 / sc6, torch.zeros_like(sc6))
    inv_sc4 = torch.where(sc4 > 0.0, 1.0 / sc4, torch.zeros_like(sc4))

    dq6 = _quant_e2m1_dq_torch(src * inv_sc6.unsqueeze(-1), e2m1_lut) * sc6.unsqueeze(-1)
    d6 = dq6 - src
    sse6 = tree_sum16_torch(d6 * d6)

    dq4 = _quant_e2m1_dq_torch(src * inv_sc4.unsqueeze(-1), e2m1_lut) * sc4.unsqueeze(-1)
    d4 = dq4 - src
    sse4 = tree_sum16_torch(d4 * d4)

    sel4 = sse4 < sse6
    dq = torch.where(sel4.unsqueeze(-1), dq4, dq6)
    sse = torch.where(sel4, sse4, sse6)
    return dq, sse, sel4


def quant_dequant_tensor_torch(
    w: Any,
    scheme: str,
    *,
    ue4m3_lut: Any = None,
    e2m1_lut: Any = None,
    compute_sqnr: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Bit-exact per-matrix quantized-dequantized tensor for 2D [M, K] or 3D [E, M, K].

    Global scales are computed strictly per individual matrix (dim=0 is independent
    expert batch for 3D tensors), guaranteeing exact chunk-size invariance.
    """
    import torch

    require(scheme in SCHEME_BPW, f"Unsupported scheme: {scheme!r}")
    require(w.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(w.shape)}")
    require(int(w.shape[-1]) % BLOCK_SIZE == 0, f"Last dim {w.shape[-1]} not divisible by 16")

    orig_dtype = w.dtype
    orig_shape = w.shape
    dev = w.device
    if ue4m3_lut is None:
        ue4m3_lut = _build_ue4m3_decode_lut_torch(dev)
    if e2m1_lut is None:
        e2m1_lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)

    if w.ndim == 2:
        wf = w.to(torch.float32).reshape(1, -1, BLOCK_SIZE)
    else:
        wf = w.to(torch.float32).reshape(int(w.shape[0]), -1, BLOCK_SIZE)

    n_blocks = int(wf.shape[0] * wf.shape[1])
    amax_raw = wf.abs().amax(dim=(1, 2), keepdim=False).unsqueeze(-1)  # [E, 1]

    if scheme == "plain_nvfp4":
        gs_raw_6 = amax_raw / (6.0 * UE4M3_MAX_VAL)
        dq = _quant_block_static6_torch(wf, gs_raw_6, ue4m3_lut, e2m1_lut)
        n_bypass = n_blocks
        n_sel4 = 0
    elif scheme == "adaptive_46":
        gs_raw_46 = amax_raw / (6.0 * FOUR_SIX_SCALE_DENOM)
        dq, _, sel4 = _quant_block_46_torch(wf, gs_raw_46, ue4m3_lut, e2m1_lut)
        n_bypass = n_blocks
        n_sel4 = int(sel4.sum().item())
    elif scheme == "mcfwht16_nvfp4":
        mu_raw = tree_sum16_torch(wf) * 0.0625
        mu_f = mu_raw.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
        h = fwht16_torch(wf - mu_f.unsqueeze(-1))
        h = h.clone()
        h[..., 0] = 0.0
        amax_mc = h.abs().amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
        gs_mc_6 = amax_mc / (6.0 * UE4M3_MAX_VAL)
        dq_h = _quant_block_static6_torch(h, gs_mc_6, ue4m3_lut, e2m1_lut)
        dq = fwht16_torch(dq_h) + mu_f.unsqueeze(-1)
        n_bypass = 0
        n_sel4 = 0
    else:  # joint1b_46
        gs_raw_46 = amax_raw / (6.0 * FOUR_SIX_SCALE_DENOM)
        dq_raw, l0, sel4_raw = _quant_block_46_torch(wf, gs_raw_46, ue4m3_lut, e2m1_lut)

        mu_raw = tree_sum16_torch(wf) * 0.0625
        mu_f = mu_raw.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
        h = fwht16_torch(wf - mu_f.unsqueeze(-1))
        dc_err = h[..., 0] * h[..., 0]
        h = h.clone()
        h[..., 0] = 0.0
        amax_mc = h.abs().amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
        gs_mc_46 = amax_mc / (6.0 * FOUR_SIX_SCALE_DENOM)

        dq_h, sse_mc, sel4_mc = _quant_block_46_torch(h, gs_mc_46, ue4m3_lut, e2m1_lut)
        l1 = sse_mc + dc_err
        bypass = l0 <= l1

        dq_mc = fwht16_torch(dq_h) + mu_f.unsqueeze(-1)
        dq = torch.where(bypass.unsqueeze(-1), dq_raw, dq_mc)
        sel4 = torch.where(bypass, sel4_raw, sel4_mc)
        n_bypass = int(bypass.sum().item())
        n_sel4 = int(sel4.sum().item())

    sse_f64 = 0.0
    energy_f64 = 0.0
    if compute_sqnr:
        diff = dq - wf
        sse_f64 = float(diff.to(torch.float64).pow(2).sum().item())
        energy_f64 = float(wf.to(torch.float64).pow(2).sum().item())

    stats = {
        "scheme": scheme,
        "bpw": bpw_for_scheme(scheme),
        "n_blocks": n_blocks,
        "n_bypass": n_bypass,
        "n_sel4": n_sel4,
        "sse_f64": sse_f64,
        "energy_f64": energy_f64,
    }
    return dq.reshape(orig_shape).to(orig_dtype), stats


def verify_torch_vs_stdlib_parity(n_random_blocks: int = 256, seed: int = 20261214) -> Dict[str, Any]:
    """Verify 0-mismatch bit-for-bit IEEE-754 float32 parity between PyTorch and stdlib oracle."""
    import random
    import torch

    rng = random.Random(seed)
    blocks: List[List[float]] = [
        # Edge 0: exact E2M1 tie boundaries
        [0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -6.0],
        # Edge 1: all zeros
        [0.0] * 16,
        # Edge 2: pure constant DC
        [7.5] * 16,
        # Edge 3: 1-sparse spike
        [0.0, 0.0, 0.0, 24.0] + [0.0] * 12,
        # Edge 4 & 5: Walsh permutation witness
        list(WALSH_CANONICAL_A),
        [WALSH_CANONICAL_A[idx] for idx in WALSH_PERM],
        # Edge 6: subnormal UE4M3 scale regime
        [(i - 8) * 1.0e-4 for i in range(16)],
        # Edge 7: DC-dominated spike
        [12.0 + (1.5 if i == 0 else 0.0) for i in range(16)],
    ]
    for b in range(n_random_blocks):
        mode = b % 4
        if mode == 0:
            blocks.append([f32(rng.gauss(0.0, 1.0)) for _ in range(16)])
        elif mode == 1:
            mu = rng.gauss(0.0, 2.5)
            blocks.append([f32(mu + rng.gauss(0.0, 0.6)) for _ in range(16)])
        elif mode == 2:
            row = [f32(rng.gauss(0.0, 0.15)) for _ in range(16)]
            row[b % 16] = f32((1.0 if (b & 1) else -1.0) * (5.0 + rng.expovariate(0.4)))
            blocks.append(row)
        else:
            blocks.append([f32(rng.uniform(-0.08, 0.08)) for _ in range(16)])

    # Check UE4M3 exact midpoint parity first
    test_scales = [0.0, -1.0, 1e-9, 1.0 / 1024.0, 3.0 / 1024.0, 15.0 / 1024.0, 15.5 / 512.0, 17.0 / 512.0, 447.0, 448.0, 500.0]
    for c in range(126):
        v0 = ue4m3_to_float(c)
        v1 = ue4m3_to_float(c + 1)
        test_scales.extend([v0, f32(0.5 * (v0 + v1)), v1])
    t_sc = torch.tensor(test_scales, dtype=torch.float32)
    got_sc = float_to_ue4m3_torch(t_sc).tolist()
    exp_sc = [float_to_ue4m3(v) for v in test_scales]
    require(got_sc == exp_sc, f"UE4M3 midpoint parity mismatch: {sum(a != b for a, b in zip(got_sc, exp_sc))} diffs")

    # End-to-end 4-scheme exact hex parity
    w_t = torch.tensor(blocks, dtype=torch.float32)
    mismatches: Dict[str, int] = {}
    for scheme in ("plain_nvfp4", "adaptive_46", "mcfwht16_nvfp4", "joint1b_46"):
        ref = quant_matrix_ref(blocks, scheme)
        dq_t, st_t = quant_dequant_tensor_torch(w_t, scheme)
        dq_list = dq_t.tolist()
        mm = 0
        for r_blk, t_blk in zip(ref["dq_blocks"], dq_list):
            for rv, tv in zip(r_blk, t_blk):
                if f32_to_hex(rv) != f32_to_hex(tv):
                    mm += 1
        require(mm == 0, f"Bit-exact parity failed for {scheme}: {mm} element mismatches")
        require(st_t["n_bypass"] == ref["n_bypass"], f"bypass count mismatch for {scheme}")
        require(st_t["n_sel4"] == ref["n_sel4"], f"sel4 count mismatch for {scheme}")
        mismatches[scheme] = mm

    # Verify 3D chunk-size invariance across experts
    w_3d = w_t[:64].reshape(4, 16, 16).clone()
    dq_all, _ = quant_dequant_tensor_torch(w_3d, "joint1b_46")
    dq_parts = torch.cat(
        [quant_dequant_tensor_torch(w_3d[i : i + 1], "joint1b_46")[0] for i in range(4)],
        dim=0,
    )
    require(torch.equal(dq_all, dq_parts), "3D per-expert chunk-size invariance failed")

    return {
        "n_blocks_checked": len(blocks),
        "n_ue4m3_midpoints_checked": len(test_scales),
        "mismatches_by_scheme": mismatches,
        "chunk_invariance_exact": True,
        "walsh_witness": verify_walsh_permutation_witness(),
    }
