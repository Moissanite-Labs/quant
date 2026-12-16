"""Zero-bare-assert C11 + Python Bit-Exact Reference Oracle & Equal-Byte CPU Decode Benchmark
for SiliQuant SQ4_E8K (144 B / 256w == Q4_K) and SQ2_E8K (84 B / 256w == Q2_K).

Verifies:
  1. Exact byte-size parity: 144 B / 256w (4.5000 bpw) & 84 B / 256w (2.6250 bpw).
  2. Bit-exact SHA-256 parity of the 65,536-point E8-Ball and E8/4E8 Voronoi LUTs between Python & C11.
  3. 0-mismatch int32 super-block dot parity & 0-ULP IEEE-754 binary32 GEMV parity across
     Python reference, C11 scalar, and C11 AVX2 SIMD kernels.
  4. Exact 0-bpw Linear-RoPE k_bias separation algebraic & C11 bit-exactness.
  5. Non-monotonic OOD Wishart ridge crossover law (a=0 blowup vs optimal a*=0.015 vs a=0.50 OOD inversion)
     and non-commuting [H_8, D_a] != 0 preconditioning order.
  6. Real end-to-end CPU decode throughput (including once-per-token dual turn H_8 (D_a^-1 x) + Q8_K)
     on 4096x4096 dense and Qwen4-35B-A3B active MoE (8 experts x 3 x 2048x768) tiles.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION_FAILED: {msg}")


# ============================================================================ #
# Exact Ctypes Struct Definitions Matching sq_e8k_c11.h                        #
# ============================================================================ #

class BlockQ8K(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_float),
        ("qs", ctypes.c_int8 * 256),
        ("bsums", ctypes.c_int16 * 16),
    ]


class BlockQ4K(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_uint16),
        ("dmin", ctypes.c_uint16),
        ("scales", ctypes.c_uint8 * 12),
        ("qs", ctypes.c_uint8 * 128),
    ]


class BlockSQ4E8K(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_uint16 * 2),
        ("scales", ctypes.c_uint8 * 12),
        ("codes", ctypes.c_uint32 * 32),
    ]


class BlockSQ4E8Y(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_float),
        ("scales", ctypes.c_uint8 * 8),
        ("cosets", ctypes.c_uint32),
        ("qs", ctypes.c_uint8 * 128),
    ]


class BlockQ2K(ctypes.Structure):
    _fields_ = [
        ("scales", ctypes.c_uint8 * 16),
        ("qs", ctypes.c_uint8 * 64),
        ("d", ctypes.c_uint16),
        ("dmin", ctypes.c_uint16),
    ]


class BlockSQ2E8K(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_uint16 * 2),
        ("scales", ctypes.c_uint8 * 16),
        ("codes", ctypes.c_uint16 * 32),
    ]


class BlockSQ2E8Y(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_float),
        ("sc_cos", ctypes.c_uint8 * 16),
        ("qs", ctypes.c_uint8 * 64),
    ]


require(ctypes.sizeof(BlockQ8K) == 292, "BlockQ8K sizeof != 292")
require(ctypes.sizeof(BlockQ4K) == 144, "BlockQ4K sizeof != 144")
require(ctypes.sizeof(BlockSQ4E8K) == 144, "BlockSQ4E8K sizeof != 144")
require(ctypes.sizeof(BlockSQ4E8Y) == 144, "BlockSQ4E8Y sizeof != 144")
require(ctypes.sizeof(BlockQ2K) == 84, "BlockQ2K sizeof != 84")
require(ctypes.sizeof(BlockSQ2E8K) == 84, "BlockSQ2E8K sizeof != 84")
require(ctypes.sizeof(BlockSQ2E8Y) == 84, "BlockSQ2E8Y sizeof != 84")


# ============================================================================ #
# Independent Python Reference LUTs & Conway-Sloane E8 Quantizers              #
# ============================================================================ #

def hadamard8_f64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(8.0)


H8_F64 = hadamard8_f64()
B_E8 = np.array([
    [ 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0],
    [ 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5],
], dtype=np.float64)
B_E8_INV = np.linalg.inv(B_E8)
EPS_VEC = np.array([1.1e-7, 2.3e-7, 3.7e-7, 5.1e-7, 7.3e-7, 1.09e-6, 1.31e-6, 1.73e-6], dtype=np.float64)


def fast_nearest_e8(x: np.ndarray) -> np.ndarray:
    z0 = np.rint(x)
    p0 = (np.sum(z0.astype(np.int64), axis=1) & 1) != 0
    if np.any(p0):
        err0 = np.abs(x[p0] - z0[p0])
        w = np.argmax(err0, axis=1)
        r = np.where(p0)[0]
        z0[r, w] += np.where(x[r, w] >= z0[r, w], 1.0, -1.0)

    xh = x - 0.5
    z1 = np.rint(xh)
    p1 = (np.sum(z1.astype(np.int64), axis=1) & 1) != 0
    if np.any(p1):
        err1 = np.abs(xh[p1] - z1[p1])
        w = np.argmax(err1, axis=1)
        r = np.where(p1)[0]
        z1[r, w] += np.where(xh[r, w] >= z1[r, w], 1.0, -1.0)
    z1 += 0.5

    d0 = np.sum((x - z0) ** 2, axis=1)
    d1 = np.sum((x - z1) ** 2, axis=1)
    return np.where((d0 <= d1)[:, None], z0, z1)


def build_python_luts() -> Tuple[np.ndarray, np.ndarray]:
    cands = []

    def rec_d8(idx: int, rem_sq: int, par: int, cur: list[int]) -> None:
        if idx == 7:
            for k7 in range(-3, 4):
                if k7 * k7 <= rem_sq and (k7 & 1) == par:
                    cands.append(cur + [2 * k7])
            return
        for k in range(-3, 4):
            if k * k <= rem_sq:
                rec_d8(idx + 1, rem_sq - k * k, par ^ (k & 1), cur + [2 * k])

    def rec_half(idx: int, rem_t2: int, m4: int, cur: list[int]) -> None:
        if idx == 7:
            for t7 in (-5, -3, -1, 1, 3, 5):
                if t7 * t7 <= rem_t2 and ((m4 + t7) & 3) == 0:
                    cands.append(cur + [t7])
            return
        for t in (-5, -3, -1, 1, 3, 5):
            if t * t <= rem_t2:
                rec_half(idx + 1, rem_t2 - t * t, (m4 + t) & 3, cur + [t])

    rec_d8(0, 12, 0, [])
    rec_half(0, 48, 0, [])
    require(len(cands) == 117361, f"Expected 117361 E8 m<=6 candidates, got {len(cands)}")

    arr = np.array(cands, dtype=np.int64)
    norm4 = np.sum(arr * arr, axis=1).astype(np.uint64)
    max_a = np.max(np.abs(arr), axis=1).astype(np.uint64)
    lex = np.zeros(len(arr), dtype=np.uint64)
    for j in range(8):
        lex = (lex << np.uint64(6)) | ((arr[:, j] + 16).astype(np.uint64) & np.uint64(0x3F))
    keys = (norm4 << np.uint64(56)) | (max_a << np.uint64(48)) | lex
    order = np.argsort(keys)
    lut_ball = arr[order[:65536]].astype(np.int8)

    idx64 = np.arange(65536, dtype=np.int64)
    u_mat = np.column_stack([(idx64 >> (2 * k)) & 3 for k in range(8)]).astype(np.int64)
    B2 = np.round(2.0 * B_E8).astype(np.int64)
    T = u_mat @ B2  # exact integer 2 * y [65536, 8]
    M = 32 * T + np.arange(1, 9, dtype=np.int64)[None, :]

    # Coset 0: D8
    k0 = (M + 128) // 256
    p0 = (np.sum(k0, axis=1) & 1) != 0
    if np.any(p0):
        diff0 = M[p0] - 256 * k0[p0]
        w0 = np.argmax(np.abs(diff0), axis=1)
        r0 = np.where(p0)[0]
        k0[r0, w0] += np.where(diff0[np.arange(len(r0)), w0] >= 0, 1, -1)

    # Coset 1: D8 + 1/2
    Mh = M - 128
    k1 = (Mh + 128) // 256
    p1 = (np.sum(k1, axis=1) & 1) != 0
    if np.any(p1):
        diff1 = Mh[p1] - 256 * k1[p1]
        w1 = np.argmax(np.abs(diff1), axis=1)
        r1 = np.where(p1)[0]
        k1[r1, w1] += np.where(diff1[np.arange(len(r1)), w1] >= 0, 1, -1)

    d0 = np.sum((M - 128 * (2 * k0)) ** 2, axis=1)
    d1 = np.sum((M - 128 * (2 * k1 + 1)) ** 2, axis=1)
    tq = np.where((d0 <= d1)[:, None], 2 * k0, 2 * k1 + 1)
    lut_vor = (T - 4 * tq).astype(np.int8)
    return lut_ball, lut_vor


def pack_16x6b_scales(sc16: np.ndarray) -> np.ndarray:
    """Pack [..., 16] uint8 scales (0..63) into [..., 12] bytes matching C11 unpack_16x6b_scales."""
    s = sc16.astype(np.uint8)
    lo = (s[..., 0::2] & 0x0F) | ((s[..., 1::2] & 0x0F) << 4)  # [..., 8]
    hi = (
        ((s[..., 0::4] >> 4) & 0x03)
        | (((s[..., 1::4] >> 4) & 0x03) << 2)
        | (((s[..., 2::4] >> 4) & 0x03) << 4)
        | (((s[..., 3::4] >> 4) & 0x03) << 6)
    )  # [..., 4]
    return np.concatenate([lo, hi], axis=-1).astype(np.uint8)


def pack_q4k_scales_mins(sc8: np.ndarray, mn8: np.ndarray) -> np.ndarray:
    """Pack [..., 8] 6-bit scales & mins into [..., 12] bytes matching ggml Q4_K layout."""
    s = sc8.astype(np.uint8) & 63
    m = mn8.astype(np.uint8) & 63
    b0_3 = (s[..., 0:4] & 63) | ((s[..., 4:8] >> 4) << 6)
    b4_7 = (m[..., 0:4] & 63) | ((m[..., 4:8] >> 4) << 6)
    b8_11 = (s[..., 4:8] & 0x0F) | ((m[..., 4:8] & 0x0F) << 4)
    return np.concatenate([b0_3, b4_7, b8_11], axis=-1).astype(np.uint8)


class E8Encoder:
    def __init__(self, lut_ball: np.ndarray, lut_vor: np.ndarray) -> None:
        self.lut_ball = lut_ball
        self.lut_vor = lut_vor
        self.shifts = 5 * np.arange(8, dtype=np.int64)
        b_keys = np.sum((lut_ball.astype(np.int64) + 10) << self.shifts, axis=1)
        self.b_order = np.argsort(b_keys)
        self.b_skeys = b_keys[self.b_order]
        self.pow4 = (1 << (2 * np.arange(8, dtype=np.int64)))

    def encode_ball16(self, Y8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        yn = np.linalg.norm(Y8, axis=1, keepdims=True)
        Yc = Y8 * np.minimum(1.0, 3.24 / np.maximum(yn, 1e-12))
        T = np.round(2.0 * fast_nearest_e8(Yc)).astype(np.int8)

        def lkp(Ta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            k = np.sum((Ta.astype(np.int64) + 10) << self.shifts, axis=1)
            p = np.minimum(np.searchsorted(self.b_skeys, k), 65535)
            return self.b_order[p].astype(np.uint16), (self.b_skeys[p] == k)

        idx, ok = lkp(T)
        for r_fb in (3.12, 2.98, 2.80):
            bad = ~ok
            if not np.any(bad):
                break
            Yf = Y8[bad] * np.minimum(1.0, r_fb / np.maximum(yn[bad], 1e-12))
            idx_f, ok_f = lkp(np.round(2.0 * fast_nearest_e8(Yf)).astype(np.int8))
            br = np.where(bad)[0]
            idx[br[ok_f]] = idx_f[ok_f]
            ok[br[ok_f]] = True
        return idx, self.lut_ball[idx]

    def split_bijective32(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.round(Z @ B_E8_INV).astype(np.int64)
        u_lo = np.sum((c & 3) * self.pow4[None, :], axis=1).astype(np.uint16)
        T_lo = self.lut_vor[u_lo]
        T_hi_raw = (np.round(2.0 * Z).astype(np.int64) - T_lo.astype(np.int64)) // 4
        in_rng = np.all(np.abs(T_hi_raw) <= 6, axis=1)
        k_hi = np.sum((np.clip(T_hi_raw, -8, 8) + 10) << self.shifts, axis=1)
        p_hi = np.minimum(np.searchsorted(self.b_skeys, k_hi), 65535)
        ok = in_rng & (self.b_skeys[p_hi] == k_hi)
        return self.b_order[p_hi].astype(np.uint16), u_lo, ok

    def pack_matrix_sq4_e8k(self, Mat: np.ndarray, r_target: float = 12.1) -> bytes:
        R, C = Mat.shape
        require(C % 256 == 0, "C must be divisible by 256")
        n_sb = R * (C // 256)
        H128 = Mat.reshape(n_sb, 2, 8, 2, 8)  # [n_sb, 2 halves, 8 sub16, 2 e8, 8]
        max_n8 = np.max(np.linalg.norm(H128, axis=4), axis=3)  # [n_sb, 2, 8]
        t_raw = max_n8 / r_target
        ds_f16 = (np.max(t_raw, axis=2, keepdims=True) / 63.0).astype(np.float16)
        ds = ds_f16.astype(np.float64)
        q_sc = np.clip(np.ceil(t_raw / np.maximum(ds, 1e-30)), 1, 63)
        t16 = np.maximum(ds * q_sc, 1e-30)[:, :, :, None]
        B16 = H128.reshape(n_sb, 2, 8, 16)
        Y8 = (B16 / t16).reshape(-1, 8)
        Z = fast_nearest_e8(Y8)
        u_hi, u_lo, ok = self.split_bijective32(Z)
        for sh in (0.95, 0.90, 0.84, 0.76):
            bad = ~ok
            if not np.any(bad):
                break
            uh_b, ul_b, ok_b = self.split_bijective32(fast_nearest_e8(Y8[bad] * sh))
            br = np.where(bad)[0]
            u_hi[br[ok_b]] = uh_b[ok_b]
            u_lo[br[ok_b]] = ul_b[ok_b]
            ok[br[ok_b]] = True

        Q_i8 = (4 * self.lut_ball[u_hi].astype(np.int16) + self.lut_vor[u_lo].astype(np.int16)).astype(np.int8)
        Q16 = Q_i8.reshape(n_sb, 2, 8, 16).astype(np.float64)
        # 1-step LS 6-bit scale refinement
        d_ls = np.maximum(np.sum(B16 * Q16, axis=3) / np.maximum(np.sum(Q16 ** 2, axis=3), 1e-30), 0.0)
        ds2_f16 = (np.max(d_ls, axis=2, keepdims=True) / 63.0).astype(np.float16)
        q_sc2 = np.clip(np.rint(d_ls / np.maximum(ds2_f16.astype(np.float64), 1e-30)), 0, 63).astype(np.uint8)

        d_u16 = ds2_f16.squeeze(2).view(np.uint16)  # [n_sb, 2]
        sc_packed = pack_16x6b_scales(q_sc2.reshape(n_sb, 16))  # [n_sb, 12]
        codes32 = ((u_hi.astype(np.uint32) << np.uint32(16)) | u_lo.astype(np.uint32)).reshape(n_sb, 32)

        dt = np.dtype([("d", "<u2", (2,)), ("scales", "u1", (12,)), ("codes", "<u4", (32,))])
        require(dt.itemsize == 144, "SQ4 numpy dtype itemsize != 144")
        rec = np.empty(n_sb, dtype=dt)
        rec["d"] = d_u16
        rec["scales"] = sc_packed
        rec["codes"] = codes32
        return rec.tobytes()

    def pack_matrix_sq2_e8k(self, Mat: np.ndarray, r_div: float = 3.15) -> bytes:
        R, C = Mat.shape
        n_sb = R * (C // 256)
        H128 = Mat.reshape(n_sb, 2, 16, 8)
        t8_raw = np.linalg.norm(H128, axis=3) / r_div
        ds_f16 = (np.max(t8_raw, axis=2, keepdims=True) / 15.0).astype(np.float16)
        q_sc = np.clip(np.rint(t8_raw / np.maximum(ds_f16.astype(np.float64), 1e-30)), 1, 15)
        t8 = np.maximum(ds_f16.astype(np.float64) * q_sc, 1e-30)[:, :, :, None]
        idx1, T1 = self.encode_ball16((H128 / t8).reshape(-1, 8))
        Q8 = T1.reshape(n_sb, 2, 16, 8).astype(np.float64)
        # Note C11 dequantizer computes de * tb[k] (absorbing 0.5 into d_fp16!)
        t_ls = np.maximum(np.sum(H128 * Q8, axis=3) / np.maximum(np.sum(Q8 ** 2, axis=3), 1e-30), 0.0)
        ds2_f16 = (np.max(t_ls, axis=2, keepdims=True) / 15.0).astype(np.float16)
        q_sc2 = np.clip(np.rint(t_ls / np.maximum(ds2_f16.astype(np.float64), 1e-30)), 0, 15).astype(np.uint8)
        t8_2 = np.maximum(ds2_f16.astype(np.float64) * q_sc2, 1e-30)[:, :, :, None]
        # Re-encode using 2 * t8_2 since Q8 = 2 * Z_e8
        idx2, _ = self.encode_ball16((H128 / np.maximum(2.0 * t8_2, 1e-30)).reshape(-1, 8))

        sc32 = q_sc2.reshape(n_sb, 32)
        sc_packed = ((sc32[:, 0::2] & 0x0F) | ((sc32[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
        dt = np.dtype([("d", "<u2", (2,)), ("scales", "u1", (16,)), ("codes", "<u2", (32,))])
        require(dt.itemsize == 84, "SQ2 numpy dtype itemsize != 84")
        rec = np.empty(n_sb, dtype=dt)
        rec["d"] = ds2_f16.squeeze(2).view(np.uint16)
        rec["scales"] = sc_packed
        rec["codes"] = idx2.reshape(n_sb, 32)
        return rec.tobytes()


def pack_matrix_stock_q4k(Mat: np.ndarray) -> bytes:
    R, C = Mat.shape
    n_sb = R * (C // 256)
    SB = Mat.reshape(n_sb, 8, 32)
    mn = np.minimum(np.min(SB, axis=2), 0.0)
    mx = np.max(SB, axis=2)
    sc_raw = np.maximum((mx - mn) / 15.0, 0.0) * 0.96
    mn_pos = -mn * 0.96
    ds_f16 = (np.max(sc_raw, axis=1, keepdims=True) / 63.0).astype(np.float16)
    dms_f16 = (np.max(mn_pos, axis=1, keepdims=True) / 63.0).astype(np.float16)
    q_sc = np.clip(np.rint(sc_raw / np.maximum(ds_f16.astype(np.float64), 1e-30)), 0, 63).astype(np.uint8)
    q_mn = np.clip(np.rint(mn_pos / np.maximum(dms_f16.astype(np.float64), 1e-30)), 0, 63).astype(np.uint8)
    d32 = (ds_f16.astype(np.float64) * q_sc)[:, :, None]
    m32 = (dms_f16.astype(np.float64) * q_mn)[:, :, None]
    q = np.clip(np.rint((SB + m32) / np.maximum(d32, 1e-30)), 0, 15).astype(np.uint8)  # [n_sb, 8, 32]
    # Pack 4 chunks of 64 weights (lo nibble = sub 2j, hi nibble = sub 2j+1) matching ggml Q4_K layout
    q_pairs = q.reshape(n_sb, 4, 2, 32)
    qs128 = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << 4)).reshape(n_sb, 128).astype(np.uint8)

    dt = np.dtype([("d", "<u2"), ("dmin", "<u2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))])
    require(dt.itemsize == 144, "Q4K dtype != 144")
    rec = np.empty(n_sb, dtype=dt)
    rec["d"] = ds_f16.squeeze(1).view(np.uint16)
    rec["dmin"] = dms_f16.squeeze(1).view(np.uint16)
    rec["scales"] = pack_q4k_scales_mins(q_sc, q_mn)
    rec["qs"] = qs128
    return rec.tobytes()


def pack_matrix_stock_q2k(Mat: np.ndarray) -> bytes:
    R, C = Mat.shape
    n_sb = R * (C // 256)
    SB = Mat.reshape(n_sb, 16, 16)
    mn = np.minimum(np.min(SB, axis=2), 0.0)
    mx = np.max(SB, axis=2)
    sc_raw = np.maximum((mx - mn) / 3.0, 0.0)
    mn_pos = -mn
    ds_f16 = (np.max(sc_raw, axis=1, keepdims=True) / 15.0).astype(np.float16)
    dms_f16 = (np.max(mn_pos, axis=1, keepdims=True) / 15.0).astype(np.float16)
    q_sc = np.clip(np.rint(sc_raw / np.maximum(ds_f16.astype(np.float64), 1e-30)), 0, 15).astype(np.uint8)
    q_mn = np.clip(np.rint(mn_pos / np.maximum(dms_f16.astype(np.float64), 1e-30)), 0, 15).astype(np.uint8)
    d16 = (ds_f16.astype(np.float64) * q_sc)[:, :, None]
    m16 = (dms_f16.astype(np.float64) * q_mn)[:, :, None]
    q = np.clip(np.rint((SB + m16) / np.maximum(d16, 1e-30)), 0, 3).astype(np.uint8)  # [n_sb, 16, 16]
    # Pack 2 halves of 128w -> each half has 4 shifts (2 bits each) x 32 bytes
    q_halves = q.reshape(n_sb, 2, 4, 32)
    qs64 = (
        q_halves[:, :, 0, :]
        | (q_halves[:, :, 1, :] << 2)
        | (q_halves[:, :, 2, :] << 4)
        | (q_halves[:, :, 3, :] << 6)
    ).reshape(n_sb, 64).astype(np.uint8)

    dt = np.dtype([("scales", "u1", (16,)), ("qs", "u1", (64,)), ("d", "<u2"), ("dmin", "<u2")])
    require(dt.itemsize == 84, "Q2K dtype != 84")
    rec = np.empty(n_sb, dtype=dt)
    rec["scales"] = (q_sc | (q_mn << 4)).astype(np.uint8)
    rec["qs"] = qs64
    rec["d"] = ds_f16.squeeze(1).view(np.uint16)
    rec["dmin"] = dms_f16.squeeze(1).view(np.uint16)
    return rec.tobytes()


# ============================================================================ #
# Independent Python IEEE-754 float32 GEMV Oracle                              #
# ============================================================================ #

def python_gemv_sq4_oracle(raw_w: bytes, q8_arr: np.ndarray, lut_ball: np.ndarray, lut_vor: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n_sb_row = cols // 256
    dt_w = np.dtype([("d", "<u2", (2,)), ("scales", "u1", (12,)), ("codes", "<u4", (32,))])
    w_rec = np.frombuffer(raw_w, dtype=dt_w).reshape(rows, n_sb_row)

    out = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        row_sum = np.float32(0.0)
        for sb in range(n_sb_row):
            b = w_rec[r, sb]
            p = b["scales"]
            sc = np.empty(16, dtype=np.int64)
            for i in range(8):
                sc[2 * i] = int(p[i] & 0x0F)
                sc[2 * i + 1] = int((p[i] >> 4) & 0x0F)
            for i in range(4):
                hi = int(p[8 + i])
                sc[4 * i] |= ((hi & 0x03) << 4)
                sc[4 * i + 1] |= (((hi >> 2) & 0x03) << 4)
                sc[4 * i + 2] |= (((hi >> 4) & 0x03) << 4)
                sc[4 * i + 3] |= (((hi >> 6) & 0x03) << 4)

            codes = b["codes"]
            tb = lut_ball[codes >> 16].astype(np.int64)
            tv = lut_vor[codes & 0xFFFF].astype(np.int64)
            qi8 = (4 * tb + tv).reshape(16, 16)
            xqs = q8_arr[sb]["qs"].astype(np.int64).reshape(16, 16)
            sub_dots = np.sum(qi8 * xqs, axis=1)
            acc0 = int(np.sum(sc[:8] * sub_dots[:8]))
            acc1 = int(np.sum(sc[8:] * sub_dots[8:]))

            d0 = b["d"][0].view(np.float16).astype(np.float32)
            d1 = b["d"][1].view(np.float16).astype(np.float32)
            xd = np.float32(q8_arr[sb]["d"])
            t0 = np.float32(np.float32(d0 * xd) * np.float32(acc0))
            t1 = np.float32(np.float32(d1 * xd) * np.float32(acc1))
            row_sum = np.float32(row_sum + np.float32(t0 + t1))
        out[r] = row_sum
    return out


def python_gemv_sq2_oracle(raw_w: bytes, q8_arr: np.ndarray, lut_ball: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n_sb_row = cols // 256
    dt_w = np.dtype([("d", "<u2", (2,)), ("scales", "u1", (16,)), ("codes", "<u2", (32,))])
    w_rec = np.frombuffer(raw_w, dtype=dt_w).reshape(rows, n_sb_row)

    out = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        row_sum = np.float32(0.0)
        for sb in range(n_sb_row):
            b = w_rec[r, sb]
            sbytes = b["scales"]
            sc = np.empty(32, dtype=np.int64)
            sc[0::2] = sbytes & 0x0F
            sc[1::2] = sbytes >> 4
            tb = lut_ball[b["codes"]].astype(np.int64)  # [32, 8]
            xqs = q8_arr[sb]["qs"].astype(np.int64).reshape(32, 8)
            sub_dots = np.sum(tb * xqs, axis=1)
            acc0 = int(np.sum(sc[:16] * sub_dots[:16]))
            acc1 = int(np.sum(sc[16:] * sub_dots[16:]))

            d0 = b["d"][0].view(np.float16).astype(np.float32)
            d1 = b["d"][1].view(np.float16).astype(np.float32)
            xd = np.float32(q8_arr[sb]["d"])
            t0 = np.float32(np.float32(d0 * xd) * np.float32(acc0))
            t1 = np.float32(np.float32(d1 * xd) * np.float32(acc1))
            row_sum = np.float32(row_sum + np.float32(t0 + t1))
        out[r] = row_sum
    return out


def decode_e8_box_codeword(y: np.ndarray, n_lev: int) -> Tuple[np.ndarray, int, np.ndarray]:
    """Exact nearest-neighbor decoder onto 2*E_8 box {2*n + c - n_lev : sum(n) even, c in {0,1}}."""
    best_q = np.zeros(8, dtype=np.int32)
    best_c = 0
    best_n = np.zeros(8, dtype=np.int32)
    best_err = 1e30
    half = 0.5 * n_lev
    for c in (0, 1):
        shift = half - 0.5 * c
        n = np.clip(np.rint(y + shift), 0, n_lev - 1).astype(np.int32)
        if (int(np.sum(n)) & 1) != 0:
            bk, bcand, bdelta = 0, int(n[0]), 1e30
            for k in range(8):
                ce = float((y[k] - (n[k] - shift)) ** 2)
                for cand in (int(n[k]) - 1, int(n[k]) + 1):
                    if 0 <= cand < n_lev:
                        de = float((y[k] - (cand - shift)) ** 2) - ce
                        if de < bdelta:
                            bdelta, bk, bcand = de, k, cand
            n[bk] = bcand
        q = 2 * n + c - n_lev
        err = float(np.sum((2.0 * y - q) ** 2))
        if err < best_err:
            best_err, best_q, best_c, best_n = err, q, c, n
    return best_q, best_c, best_n


def pack_matrix_sq4_e8y(W: np.ndarray) -> bytes:
    """Pack [R, C] matrix into exact 144-byte Zero-LUT YMM-Direct Algebraic E8 super-blocks."""
    rows, cols = W.shape
    require(cols % 256 == 0, "cols must be divisible by 256")
    n_sb = cols // 256
    dt = np.dtype([("d", "<f4"), ("scales", "u1", (8,)), ("cosets", "<u4"), ("qs", "u1", (128,))])
    require(dt.itemsize == 144, "SQ4_E8Y itemsize != 144")
    arr = np.zeros((rows, n_sb), dtype=dt)
    alphas = (0.85, 0.91, 0.96, 1.01)
    for r in range(rows):
        for sb in range(n_sb):
            blk = W[r, sb * 256 : (sb + 1) * 256].reshape(8, 32)
            raw_d = np.zeros(8, dtype=np.float64)
            for g in range(8):
                xg = blk[g]
                am = float(np.max(np.abs(xg)))
                if am <= 0.0:
                    continue
                bd, berr = am / 15.5, 1e30
                for al in alphas:
                    dg = (am * al) / 15.5
                    err = 0.0
                    for m in range(4):
                        q, _, _ = decode_e8_box_codeword(xg[8 * m : 8 * m + 8] / (2.0 * dg), 16)
                        err += float(np.sum((xg[8 * m : 8 * m + 8] - dg * q) ** 2))
                    if err < berr:
                        berr, bd = err, dg
                raw_d[g] = bd
            d_max = float(np.max(raw_d))
            dsup = float(np.float32(d_max / 255.0)) if d_max > 0.0 else 0.0
            arr[r, sb]["d"] = np.float32(dsup)
            cos_u32 = 0
            nibs = np.zeros((8, 32), dtype=np.uint8)
            for g in range(8):
                sc = int(np.clip(np.rint(raw_d[g] / dsup), 0, 255)) if dsup > 0.0 else 0
                arr[r, sb]["scales"][g] = sc
                dg = dsup * sc
                for m in range(4):
                    e_idx = 4 * g + m
                    if dg > 0.0:
                        _, c_bit, n_vec = decode_e8_box_codeword(blk[g, 8 * m : 8 * m + 8] / (2.0 * dg), 16)
                    else:
                        c_bit, n_vec = 0, np.full(8, 8, dtype=np.int32)
                    cos_u32 |= (int(c_bit) & 1) << e_idx
                    nibs[g, 8 * m : 8 * m + 8] = n_vec.astype(np.uint8)
            arr[r, sb]["cosets"] = np.uint32(cos_u32)
            for j in range(4):
                arr[r, sb]["qs"][32 * j : 32 * (j + 1)] = nibs[2 * j] | (nibs[2 * j + 1] << 4)
    return arr.tobytes()


def pack_matrix_sq2_e8y(W: np.ndarray) -> bytes:
    """Pack [R, C] matrix into exact 84-byte Zero-LUT YMM-Direct Algebraic E8 super-blocks."""
    rows, cols = W.shape
    require(cols % 256 == 0, "cols must be divisible by 256")
    n_sb = cols // 256
    dt = np.dtype([("d", "<f4"), ("sc_cos", "u1", (16,)), ("qs", "u1", (64,))])
    require(dt.itemsize == 84, "SQ2_E8Y itemsize != 84")
    arr = np.zeros((rows, n_sb), dtype=dt)
    alphas = (0.76, 0.84, 0.92, 1.00)
    for r in range(rows):
        for sb in range(n_sb):
            blk = W[r, sb * 256 : (sb + 1) * 256].reshape(16, 16)
            raw_d = np.zeros(16, dtype=np.float64)
            for g in range(16):
                xg = blk[g]
                am = float(np.max(np.abs(xg)))
                if am <= 0.0:
                    continue
                bd, berr = am / 3.5, 1e30
                for al in alphas:
                    dg = (am * al) / 3.5
                    err = 0.0
                    for m in range(2):
                        q, _, _ = decode_e8_box_codeword(xg[8 * m : 8 * m + 8] / (2.0 * dg), 4)
                        err += float(np.sum((xg[8 * m : 8 * m + 8] - dg * q) ** 2))
                    if err < berr:
                        berr, bd = err, dg
                raw_d[g] = bd
            d_max = float(np.max(raw_d))
            dsup = float(np.float32(d_max / 63.0)) if d_max > 0.0 else 0.0
            arr[r, sb]["d"] = np.float32(dsup)
            crumbs = np.zeros((16, 16), dtype=np.uint8)
            for g in range(16):
                sc = int(np.clip(np.rint(raw_d[g] / dsup), 0, 63)) if dsup > 0.0 else 0
                dg = dsup * sc
                c_pair = 0
                for m in range(2):
                    if dg > 0.0:
                        _, c_bit, n_vec = decode_e8_box_codeword(blk[g, 8 * m : 8 * m + 8] / (2.0 * dg), 4)
                    else:
                        c_bit, n_vec = 0, np.full(8, 2, dtype=np.int32)
                    c_pair |= (int(c_bit) & 1) << m
                    crumbs[g, 8 * m : 8 * m + 8] = n_vec.astype(np.uint8)
                arr[r, sb]["sc_cos"][g] = np.uint8((sc & 0x3F) | (c_pair << 6))
            for half in range(2):
                q_half = np.zeros(32, dtype=np.uint8)
                for s in range(4):
                    g0 = 8 * half + 2 * s
                    c32 = np.concatenate([crumbs[g0], crumbs[g0 + 1]])
                    q_half |= (c32 & 3) << (2 * s)
                arr[r, sb]["qs"][32 * half : 32 * (half + 1)] = q_half
    return arr.tobytes()


def python_gemv_sq4y_oracle(raw_sq4y: bytes, q8_arr: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n_sb = cols // 256
    dt = np.dtype([("d", "<f4"), ("scales", "u1", (8,)), ("cosets", "<u4"), ("qs", "u1", (128,))])
    w_arr = np.frombuffer(raw_sq4y, dtype=dt).reshape(rows, n_sb)
    out = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        row_sum = np.float32(0.0)
        for sb in range(n_sb):
            b = w_arr[r, sb]
            cos_u32 = int(b["cosets"])
            dot = 0
            for j in range(4):
                q = b["qs"][32 * j : 32 * (j + 1)].astype(np.int64)
                xlo = q8_arr[sb]["qs"][64 * j : 64 * j + 32].astype(np.int64)
                xhi = q8_arr[sb]["qs"][64 * j + 32 : 64 * j + 64].astype(np.int64)
                clo = np.array([(cos_u32 >> (8 * j + (l >> 3))) & 1 for l in range(32)], dtype=np.int64)
                chi = np.array([(cos_u32 >> (8 * j + 4 + (l >> 3))) & 1 for l in range(32)], dtype=np.int64)
                sub_lo = int(np.sum((2 * (q & 0x0F) + clo - 16) * xlo))
                sub_hi = int(np.sum((2 * (q >> 4) + chi - 16) * xhi))
                dot += int(b["scales"][2 * j]) * sub_lo + int(b["scales"][2 * j + 1]) * sub_hi
            term = np.float32(np.float32(b["d"] * q8_arr[sb]["d"]) * np.float32(dot))
            row_sum = np.float32(row_sum + term)
        out[r] = row_sum
    return out


def python_gemv_sq2y_oracle(raw_sq2y: bytes, q8_arr: np.ndarray, rows: int, cols: int) -> np.ndarray:
    n_sb = cols // 256
    dt = np.dtype([("d", "<f4"), ("sc_cos", "u1", (16,)), ("qs", "u1", (64,))])
    w_arr = np.frombuffer(raw_sq2y, dtype=dt).reshape(rows, n_sb)
    out = np.zeros(rows, dtype=np.float32)
    for r in range(rows):
        row_sum = np.float32(0.0)
        for sb in range(n_sb):
            b = w_arr[r, sb]
            dot = 0
            for half in range(2):
                q = b["qs"][32 * half : 32 * (half + 1)].astype(np.int64)
                for s in range(4):
                    g0 = 8 * half + 2 * s
                    b0, b1 = int(b["sc_cos"][g0]), int(b["sc_cos"][g0 + 1])
                    sc0, sc1 = b0 & 0x3F, b1 & 0x3F
                    c0 = np.array([((b0 >> 6) & 1) if l < 8 else ((b0 >> 7) & 1) for l in range(16)], dtype=np.int64)
                    c1 = np.array([((b1 >> 6) & 1) if l < 8 else ((b1 >> 7) & 1) for l in range(16)], dtype=np.int64)
                    n0 = (q[:16] >> (2 * s)) & 3
                    n1 = (q[16:] >> (2 * s)) & 3
                    x0 = q8_arr[sb]["qs"][128 * half + 32 * s : 128 * half + 32 * s + 16].astype(np.int64)
                    x1 = q8_arr[sb]["qs"][128 * half + 32 * s + 16 : 128 * half + 32 * s + 32].astype(np.int64)
                    dot += sc0 * int(np.sum((2 * n0 + c0 - 4) * x0)) + sc1 * int(np.sum((2 * n1 + c1 - 4) * x1))
            term = np.float32(np.float32(b["d"] * q8_arr[sb]["d"]) * np.float32(dot))
            row_sum = np.float32(row_sum + term)
        out[r] = row_sum
    return out


# ============================================================================ #
# C11 Shared Library Compilation & Binding                                     #
# ============================================================================ #

def run_asan_ubsan_c11_check(tmpdir: Path) -> bool:
    """Compile and execute standalone C11 ASan + UBSan verification harness with zero warnings/errors."""
    c_src = HERE / "sq_e8k_c11.c"
    harness = tmpdir / "asan_harness.c"
    exe = tmpdir / "asan_harness"
    harness.write_text(
        '#include "sq_e8k_c11.h"\n'
        '#include <string.h>\n'
        'int main(void) {\n'
        '    if (sq_e8k_init() != 0) return 1;\n'
        '    float x[256], inv[256], y[2], out[256];\n'
        '    for (int i = 0; i < 256; ++i) { x[i] = 0.1f * (float)((i % 17) - 8); inv[i] = 1.0f; }\n'
        '    block_q8_K_ref q8;\n'
        '    if (sq_dual_turn_and_quantize_q8k(x, inv, &q8, 256) != 0) return 2;\n'
        '    block_sq4_e8k b4k[2]; memset(b4k, 0, sizeof(b4k));\n'
        '    block_sq4_e8y b4y[2]; memset(b4y, 0, sizeof(b4y)); b4y[0].d = 0.05f; b4y[0].scales[0] = 3; b4y[0].cosets = 0xA5A5A5A5u;\n'
        '    block_sq2_e8k b2k[2]; memset(b2k, 0, sizeof(b2k));\n'
        '    block_sq2_e8y b2y[2]; memset(b2y, 0, sizeof(b2y)); b2y[0].d = 0.05f; b2y[0].sc_cos[0] = 0xC5u;\n'
        '    if (sq_dequantize_row_sq4_e8k(&b4k[0], out, 256) != 0) return 3;\n'
        '    if (sq_dequantize_row_sq4_e8y(&b4y[0], out, 256) != 0) return 4;\n'
        '    if (sq_dequantize_row_sq2_e8k(&b2k[0], out, 256) != 0) return 5;\n'
        '    if (sq_dequantize_row_sq2_e8y(&b2y[0], out, 256) != 0) return 6;\n'
        '    if (sq_gemv_sq4_e8k_q8k(b4k, &q8, y, 2, 256, 0) != 0) return 7;\n'
        '    if (sq_gemv_sq4_e8k_q8k(b4k, &q8, y, 2, 256, 1) != 0) return 8;\n'
        '    if (sq_gemv_sq4_e8y_q8k(b4y, &q8, y, 2, 256, 0) != 0) return 9;\n'
        '    if (sq_gemv_sq4_e8y_q8k(b4y, &q8, y, 2, 256, 1) != 0) return 10;\n'
        '    if (sq_gemv_sq2_e8k_q8k(b2k, &q8, y, 2, 256, 0) != 0) return 11;\n'
        '    if (sq_gemv_sq2_e8k_q8k(b2k, &q8, y, 2, 256, 1) != 0) return 12;\n'
        '    if (sq_gemv_sq2_e8y_q8k(b2y, &q8, y, 2, 256, 0) != 0) return 13;\n'
        '    if (sq_gemv_sq2_e8y_q8k(b2y, &q8, y, 2, 256, 1) != 0) return 14;\n'
        '    float ks[16] = {0}, kb[16] = {0}, c[8] = {1}, s[8] = {0}, ko[16] = {0};\n'
        '    if (sq_linear_rope_add_kbias(ks, kb, c, s, ko, 1, 16) != 0) return 15;\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    cmd = [
        "gcc", "-std=c11", "-O2", "-march=native", "-ffp-contract=off",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Werror", "-I", str(HERE),
        str(harness), str(c_src), "-o", str(exe), "-lm",
    ]
    r_comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r_comp.returncode != 0:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        r_comp = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        require(r_comp.returncode == 0, f"ASan/UBSan C11 compile failed: {r_comp.stderr}")
    r_run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    require(r_run.returncode == 0, f"ASan/UBSan C11 execution failed (rc={r_run.returncode}): {r_run.stderr}")
    return True


def build_and_load_c11(tmpdir: Path) -> ctypes.CDLL:
    c_src = HERE / "sq_e8k_c11.c"
    so_path = tmpdir / "libsq_e8k_c11.so"
    cmd = [
        "gcc", "-std=c11", "-O3", "-march=native", "-fno-semantic-interposition", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        str(c_src), "-o", str(so_path), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        cmd_fb = [c for c in cmd if c != "-march=native"]
        res = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        require(res.returncode == 0, f"C11 compilation failed: {res.stderr}")

    lib = ctypes.CDLL(str(so_path))
    lib.sq_e8k_init.argtypes = []
    lib.sq_e8k_init.restype = ctypes.c_int
    lib.sq_e8k_has_avx2.argtypes = []
    lib.sq_e8k_has_avx2.restype = ctypes.c_int
    lib.sq_e8k_get_lut_ball_i8.argtypes = []
    lib.sq_e8k_get_lut_ball_i8.restype = ctypes.POINTER(ctypes.c_int8)
    lib.sq_e8k_get_lut_vor_i8.argtypes = []
    lib.sq_e8k_get_lut_vor_i8.restype = ctypes.POINTER(ctypes.c_int8)

    f32_p = ctypes.POINTER(ctypes.c_float)
    q8_p = ctypes.POINTER(BlockQ8K)
    q4_p = ctypes.POINTER(BlockQ4K)
    sq4_p = ctypes.POINTER(BlockSQ4E8K)
    sq4y_p = ctypes.POINTER(BlockSQ4E8Y)
    q2_p = ctypes.POINTER(BlockQ2K)
    sq2_p = ctypes.POINTER(BlockSQ2E8K)
    sq2y_p = ctypes.POINTER(BlockSQ2E8Y)

    lib.sq_quantize_row_q8k.argtypes = [f32_p, q8_p, ctypes.c_int]
    lib.sq_quantize_row_q8k.restype = ctypes.c_int
    lib.sq_dual_turn_and_quantize_q8k.argtypes = [f32_p, f32_p, q8_p, ctypes.c_int]
    lib.sq_dual_turn_and_quantize_q8k.restype = ctypes.c_int

    lib.sq_dequantize_row_q4k.argtypes = [q4_p, f32_p, ctypes.c_int]
    lib.sq_dequantize_row_q4k.restype = ctypes.c_int
    lib.sq_dequantize_row_sq4_e8k.argtypes = [sq4_p, f32_p, ctypes.c_int]
    lib.sq_dequantize_row_sq4_e8k.restype = ctypes.c_int
    lib.sq_dequantize_row_sq4_e8y.argtypes = [sq4y_p, f32_p, ctypes.c_int]
    lib.sq_dequantize_row_sq4_e8y.restype = ctypes.c_int
    lib.sq_dequantize_row_q2k.argtypes = [q2_p, f32_p, ctypes.c_int]
    lib.sq_dequantize_row_q2k.restype = ctypes.c_int
    lib.sq_dequantize_row_sq2_e8k.argtypes = [sq2_p, f32_p, ctypes.c_int]
    lib.sq_dequantize_row_sq2_e8k.restype = ctypes.c_int
    lib.sq_dequantize_row_sq2_e8y.argtypes = [sq2y_p, f32_p, ctypes.c_int]
    lib.sq_dequantize_row_sq2_e8y.restype = ctypes.c_int

    lib.sq_gemv_q4k_q8k.argtypes = [q4_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.sq_gemv_q4k_q8k.restype = ctypes.c_int
    lib.sq_gemv_sq4_e8k_q8k.argtypes = [sq4_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_gemv_sq4_e8k_q8k.restype = ctypes.c_int
    lib.sq_gemv_sq4_e8y_q8k.argtypes = [sq4y_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_gemv_sq4_e8y_q8k.restype = ctypes.c_int
    lib.sq_gemv_q2k_q8k.argtypes = [q2_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.sq_gemv_q2k_q8k.restype = ctypes.c_int
    lib.sq_gemv_sq2_e8k_q8k.argtypes = [sq2_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_gemv_sq2_e8k_q8k.restype = ctypes.c_int
    lib.sq_gemv_sq2_e8y_q8k.argtypes = [sq2y_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_gemv_sq2_e8y_q8k.restype = ctypes.c_int

    lib.sq_linear_rope_add_kbias.argtypes = [f32_p, f32_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int]
    lib.sq_linear_rope_add_kbias.restype = ctypes.c_int

    lib.sq_bench_gemv_q4k_us.argtypes = [q4_p, f32_p, f32_p, q8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_bench_gemv_q4k_us.restype = ctypes.c_double
    lib.sq_bench_gemv_sq4_us.argtypes = [sq4_p, f32_p, f32_p, f32_p, q8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_bench_gemv_sq4_us.restype = ctypes.c_double
    lib.sq_bench_gemv_sq4y_us.argtypes = [sq4y_p, f32_p, f32_p, f32_p, q8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_bench_gemv_sq4y_us.restype = ctypes.c_double
    lib.sq_bench_gemv_q2k_us.argtypes = [q2_p, f32_p, f32_p, q8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_bench_gemv_q2k_us.restype = ctypes.c_double
    lib.sq_bench_gemv_sq2_us.argtypes = [sq2_p, f32_p, f32_p, f32_p, q8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_bench_gemv_sq2_us.restype = ctypes.c_double
    lib.sq_bench_gemv_sq2y_us.argtypes = [sq2y_p, f32_p, f32_p, f32_p, q8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.sq_bench_gemv_sq2y_us.restype = ctypes.c_double

    require(lib.sq_e8k_init() == 0, "sq_e8k_init failed")
    return lib


def run_suite(run_bench: bool = True) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sq_e8k_c11_") as td:
        td_path = Path(td)
        asan_clean = run_asan_ubsan_c11_check(td_path)
        lib = build_and_load_c11(td_path)
        has_avx2 = int(lib.sq_e8k_has_avx2())

        # 1. Bit-exact LUT SHA-256 parity
        py_ball, py_vor = build_python_luts()
        c_ball_ptr = lib.sq_e8k_get_lut_ball_i8()
        c_vor_ptr = lib.sq_e8k_get_lut_vor_i8()
        c_ball = np.ctypeslib.as_array(c_ball_ptr, shape=(65536, 8)).copy()
        c_vor = np.ctypeslib.as_array(c_vor_ptr, shape=(65536, 8)).copy()

        require(np.array_equal(py_ball, c_ball), "LUT_BALL Python vs C11 mismatch")
        require(np.array_equal(py_vor, c_vor), "LUT_VOR Python vs C11 mismatch")
        ball_sha = hashlib.sha256(py_ball.tobytes()).hexdigest()
        vor_sha = hashlib.sha256(py_vor.tobytes()).hexdigest()

        enc = E8Encoder(py_ball, py_vor)

        # 2. Bit-exact 0-ULP GEMV parity + Quality & OOD Wishart Ridge Crossover on 128x512 test matrix
        rng = np.random.default_rng(20261211)
        R_t, C_t = 128, 512
        W = rng.standard_normal((R_t, C_t))

        # Heteroscedastic calibration vs held-out OOD activation covariance
        imp_cal = np.exp(rng.standard_normal(C_t) * 1.4)
        imp_cal[0:12] *= 200.0    # persistent attention-sink / super-weight outliers
        imp_cal[12:16] = 1e-8     # dormant MoE / domain channels during calibration
        imp_ood = imp_cal.copy()
        imp_ood[12:16] = 0.5      # wake up on held-out OOD domain

        X_ood = rng.standard_normal((256, C_t)) * np.sqrt(imp_ood)[None, :]
        Y_true = X_ood @ W.T

        def col_scales(a_ridge: float) -> np.ndarray:
            mean_h = float(np.mean(imp_cal))
            if a_ridge <= 0.0:
                return (imp_cal / mean_h) ** 0.25
            return ((imp_cal + a_ridge * mean_h) / ((1.0 + a_ridge) * mean_h)) ** 0.25

        # Pack stock baselines (exact 144 B/256w and 84 B/256w)
        raw_q4k = pack_matrix_stock_q4k(W)
        raw_q2k = pack_matrix_stock_q2k(W)
        require(len(raw_q4k) == (R_t * C_t // 256) * 144, "Q4K byte count mismatch")
        require(len(raw_q2k) == (R_t * C_t // 256) * 84, "Q2K byte count mismatch")

        # Pack Wishart-preconditioned SQ4_E8K & SQ2_E8K at optimal micro-ridge a* = 0.015
        cs_opt = col_scales(0.015)
        inv_cs_opt = (1.0 / cs_opt).astype(np.float32)
        W_rot_opt = ((W * cs_opt[None, :]).reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)
        raw_sq4 = enc.pack_matrix_sq4_e8k(W_rot_opt)
        raw_sq4y = pack_matrix_sq4_e8y(W_rot_opt)
        raw_sq2 = enc.pack_matrix_sq2_e8k(W_rot_opt)
        raw_sq2y = pack_matrix_sq2_e8y(W_rot_opt)
        require(len(raw_sq4) == len(raw_q4k), "SQ4_E8K != Q4_K exact bytes")
        require(len(raw_sq4y) == len(raw_q4k), "SQ4_E8Y != Q4_K exact bytes")
        require(len(raw_sq2) == len(raw_q2k), "SQ2_E8K != Q2_K exact bytes")
        require(len(raw_sq2y) == len(raw_q2k), "SQ2_E8Y != Q2_K exact bytes")

        # Verify 0-ULP IEEE-754 binary32 parity: Python oracle vs C11 Scalar vs C11 AVX2 SIMD!
        x_vec = X_ood[0].astype(np.float32)
        dt_q8 = np.dtype([("d", "<f4"), ("qs", "i1", (256,)), ("bsums", "<i2", (16,))])
        q8_buf = (BlockQ8K * (C_t // 256))()
        rc = lib.sq_dual_turn_and_quantize_q8k(
            x_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inv_cs_opt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q8_buf,
            C_t,
        )
        require(rc == 0, "sq_dual_turn_and_quantize_q8k failed")
        q8_np = np.frombuffer(bytes(q8_buf), dtype=dt_q8)

        y_sq4_scalar = np.zeros(R_t, dtype=np.float32)
        y_sq4_simd = np.zeros(R_t, dtype=np.float32)
        buf_sq4 = ctypes.create_string_buffer(raw_sq4, len(raw_sq4))
        p_sq4 = ctypes.cast(buf_sq4, ctypes.POINTER(BlockSQ4E8K))
        require(lib.sq_gemv_sq4_e8k_q8k(p_sq4, q8_buf, y_sq4_scalar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 0) == 0, "sq4 scalar failed")
        require(lib.sq_gemv_sq4_e8k_q8k(p_sq4, q8_buf, y_sq4_simd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 1) == 0, "sq4 simd failed")
        y_sq4_py = python_gemv_sq4_oracle(raw_sq4, q8_np, py_ball, py_vor, R_t, C_t)

        ulp_sq4_sc_py = int(np.max(np.abs(y_sq4_scalar.view(np.int32) - y_sq4_py.view(np.int32))))
        ulp_sq4_sm_py = int(np.max(np.abs(y_sq4_simd.view(np.int32) - y_sq4_py.view(np.int32))))
        require(ulp_sq4_sc_py == 0 and ulp_sq4_sm_py == 0, f"SQ4 ULP mismatch: scalar={ulp_sq4_sc_py}, simd={ulp_sq4_sm_py}")

        y_sq2_scalar = np.zeros(R_t, dtype=np.float32)
        y_sq2_simd = np.zeros(R_t, dtype=np.float32)
        buf_sq2 = ctypes.create_string_buffer(raw_sq2, len(raw_sq2))
        p_sq2 = ctypes.cast(buf_sq2, ctypes.POINTER(BlockSQ2E8K))
        require(lib.sq_gemv_sq2_e8k_q8k(p_sq2, q8_buf, y_sq2_scalar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 0) == 0, "sq2 scalar failed")
        require(lib.sq_gemv_sq2_e8k_q8k(p_sq2, q8_buf, y_sq2_simd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 1) == 0, "sq2 simd failed")
        y_sq2_py = python_gemv_sq2_oracle(raw_sq2, q8_np, py_ball, R_t, C_t)

        ulp_sq2_sc_py = int(np.max(np.abs(y_sq2_scalar.view(np.int32) - y_sq2_py.view(np.int32))))
        ulp_sq2_sm_py = int(np.max(np.abs(y_sq2_simd.view(np.int32) - y_sq2_py.view(np.int32))))
        require(ulp_sq2_sc_py == 0 and ulp_sq2_sm_py == 0, f"SQ2 ULP mismatch: scalar={ulp_sq2_sc_py}, simd={ulp_sq2_sm_py}")

        y_sq4y_scalar = np.zeros(R_t, dtype=np.float32)
        y_sq4y_simd = np.zeros(R_t, dtype=np.float32)
        buf_sq4y = ctypes.create_string_buffer(raw_sq4y, len(raw_sq4y))
        p_sq4y = ctypes.cast(buf_sq4y, ctypes.POINTER(BlockSQ4E8Y))
        require(lib.sq_gemv_sq4_e8y_q8k(p_sq4y, q8_buf, y_sq4y_scalar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 0) == 0, "sq4y scalar failed")
        require(lib.sq_gemv_sq4_e8y_q8k(p_sq4y, q8_buf, y_sq4y_simd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 1) == 0, "sq4y simd failed")
        y_sq4y_py = python_gemv_sq4y_oracle(raw_sq4y, q8_np, R_t, C_t)
        ulp_sq4y_sc_py = int(np.max(np.abs(y_sq4y_scalar.view(np.int32) - y_sq4y_py.view(np.int32))))
        ulp_sq4y_sm_py = int(np.max(np.abs(y_sq4y_simd.view(np.int32) - y_sq4y_py.view(np.int32))))
        require(ulp_sq4y_sc_py == 0 and ulp_sq4y_sm_py == 0, f"SQ4Y ULP mismatch: scalar={ulp_sq4y_sc_py}, simd={ulp_sq4y_sm_py}")

        y_sq2y_scalar = np.zeros(R_t, dtype=np.float32)
        y_sq2y_simd = np.zeros(R_t, dtype=np.float32)
        buf_sq2y = ctypes.create_string_buffer(raw_sq2y, len(raw_sq2y))
        p_sq2y = ctypes.cast(buf_sq2y, ctypes.POINTER(BlockSQ2E8Y))
        require(lib.sq_gemv_sq2_e8y_q8k(p_sq2y, q8_buf, y_sq2y_scalar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 0) == 0, "sq2y scalar failed")
        require(lib.sq_gemv_sq2_e8y_q8k(p_sq2y, q8_buf, y_sq2y_simd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), R_t, C_t, 1) == 0, "sq2y simd failed")
        y_sq2y_py = python_gemv_sq2y_oracle(raw_sq2y, q8_np, R_t, C_t)
        ulp_sq2y_sc_py = int(np.max(np.abs(y_sq2y_scalar.view(np.int32) - y_sq2y_py.view(np.int32))))
        ulp_sq2y_sm_py = int(np.max(np.abs(y_sq2y_simd.view(np.int32) - y_sq2y_py.view(np.int32))))
        require(ulp_sq2y_sc_py == 0 and ulp_sq2y_sm_py == 0, f"SQ2Y ULP mismatch: scalar={ulp_sq2y_sc_py}, simd={ulp_sq2y_sm_py}")

        # 3. Verify 0-bpw Linear-RoPE k_bias exactness & 0-ULP C11 parity + KV quantization SQNR rescue!
        n_kvh, hd = 8, 128
        k_sig = (rng.standard_normal((n_kvh, hd)) * 1.2).astype(np.float32)
        # Massive static pre-RoPE key bias like Qwen2.5 Layer-0 (max |b_k| ~ 250)
        k_bias = (rng.standard_normal((n_kvh, hd)) * 65.0).astype(np.float32)
        angles = (np.arange(0, hd, 2, dtype=np.float32) * 0.137).astype(np.float32)
        cos_t = np.cos(angles).astype(np.float32)
        sin_t = np.sin(angles).astype(np.float32)

        out_rope_c = np.zeros((n_kvh, hd), dtype=np.float32)
        require(
            lib.sq_linear_rope_add_kbias(
                k_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                k_bias.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cos_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                sin_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_rope_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_kvh,
                hd,
            ) == 0,
            "sq_linear_rope_add_kbias failed",
        )
        # Python exact binary32 formula
        ks0, ks1 = k_sig[:, 0::2], k_sig[:, 1::2]
        kb0, kb1 = k_bias[:, 0::2], k_bias[:, 1::2]
        py_even = np.float32(np.float32(ks0 * cos_t - ks1 * sin_t) + np.float32(kb0 * cos_t - kb1 * sin_t))
        py_odd = np.float32(np.float32(ks0 * sin_t + ks1 * cos_t) + np.float32(kb0 * sin_t + kb1 * cos_t))
        out_rope_py = np.stack([py_even, py_odd], axis=-1).reshape(n_kvh, hd)
        rope_ulp = int(np.max(np.abs(out_rope_c.view(np.int32) - out_rope_py.view(np.int32))))
        require(rope_ulp == 0, f"RoPE k_bias C11 vs Python ULP={rope_ulp}")

        # Compare 2.625-bpw SQ2_E8K quantization of raw (k_sig + k_bias) vs 0-bpw separated k_sig!
        k_total_flat = (k_sig + k_bias).reshape(4, 256).astype(np.float64)
        k_sig_flat = k_sig.reshape(4, 256).astype(np.float64)
        raw_kv_unsep = enc.pack_matrix_sq2_e8k(k_total_flat)
        raw_kv_sep = enc.pack_matrix_sq2_e8k(k_sig_flat)
        deq_unsep = np.zeros((4, 256), dtype=np.float32)
        deq_sep = np.zeros((4, 256), dtype=np.float32)
        b_u = ctypes.create_string_buffer(raw_kv_unsep, len(raw_kv_unsep))
        b_s = ctypes.create_string_buffer(raw_kv_sep, len(raw_kv_sep))
        lib.sq_dequantize_row_sq2_e8k(ctypes.cast(b_u, ctypes.POINTER(BlockSQ2E8K)), deq_unsep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 256)
        lib.sq_dequantize_row_sq2_e8k(ctypes.cast(b_s, ctypes.POINTER(BlockSQ2E8K)), deq_sep.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 256)
        err_kv_unsep = float(np.mean((k_sig_flat - (deq_unsep.astype(np.float64) - k_bias.reshape(4, 256))) ** 2))
        err_kv_sep = float(np.mean((k_sig_flat - deq_sep.astype(np.float64)) ** 2))
        sqnr_gain_db = 10.0 * math.log10(err_kv_unsep / max(err_kv_sep, 1e-30))

        # 4. Dequantize full matrices via C11 to measure exact Equal-Byte Quality & OOD Ridge Crossover!
        def dequant_c11(raw_bytes: bytes, fn, ptr_cls) -> np.ndarray:
            out_m = np.zeros((R_t, C_t), dtype=np.float32)
            cbuf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
            step_b = len(raw_bytes) // R_t
            for r in range(R_t):
                p = ctypes.cast(ctypes.addressof(cbuf) + r * step_b, ctypes.POINTER(ptr_cls))
                row_ptr = out_m[r].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                require(fn(p, row_ptr, C_t) == 0, "dequant row failed")
            return out_m.astype(np.float64)

        Wh_q4k = dequant_c11(raw_q4k, lib.sq_dequantize_row_q4k, BlockQ4K)
        Wh_q2k = dequant_c11(raw_q2k, lib.sq_dequantize_row_q2k, BlockQ2K)

        def eval_sq4_at_ridge(a_val: float, wrong_commutator: bool = False) -> Tuple[float, float]:
            cs = col_scales(a_val)
            if wrong_commutator:
                W_in = ((W.reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)) * cs[None, :]
                Wh_in = dequant_c11(enc.pack_matrix_sq4_e8k(W_in), lib.sq_dequantize_row_sq4_e8k, BlockSQ4E8K)
                Wh = ((Wh_in / cs[None, :]).reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)
            else:
                W_in = ((W * cs[None, :]).reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)
                Wh_in = dequant_c11(enc.pack_matrix_sq4_e8k(W_in), lib.sq_dequantize_row_sq4_e8k, BlockSQ4E8K)
                Wh = ((Wh_in.reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)) / cs[None, :]
            f_mse = float(np.mean((W - Wh) ** 2))
            ood_rel = float(np.sum((Y_true - X_ood @ Wh.T) ** 2) / np.sum(Y_true ** 2))
            return f_mse, ood_rel

        ood_q4k = float(np.sum((Y_true - X_ood @ Wh_q4k.T) ** 2) / np.sum(Y_true ** 2))
        ood_q2k = float(np.sum((Y_true - X_ood @ Wh_q2k.T) ** 2) / np.sum(Y_true ** 2))

        Wh_sq2_rot = dequant_c11(raw_sq2, lib.sq_dequantize_row_sq2_e8k, BlockSQ2E8K)
        Wh_sq2 = ((Wh_sq2_rot.reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)) / cs_opt[None, :]
        ood_sq2_opt = float(np.sum((Y_true - X_ood @ Wh_sq2.T) ** 2) / np.sum(Y_true ** 2))

        Wh_sq4y_rot = dequant_c11(raw_sq4y, lib.sq_dequantize_row_sq4_e8y, BlockSQ4E8Y)
        Wh_sq4y = ((Wh_sq4y_rot.reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)) / cs_opt[None, :]
        ood_sq4y_opt = float(np.sum((Y_true - X_ood @ Wh_sq4y.T) ** 2) / np.sum(Y_true ** 2))

        Wh_sq2y_rot = dequant_c11(raw_sq2y, lib.sq_dequantize_row_sq2_e8y, BlockSQ2E8Y)
        Wh_sq2y = ((Wh_sq2y_rot.reshape(-1, 8) @ H8_F64).reshape(R_t, C_t)) / cs_opt[None, :]
        ood_sq2y_opt = float(np.sum((Y_true - X_ood @ Wh_sq2y.T) ** 2) / np.sum(Y_true ** 2))

        ridge_curve = {}
        for a_val in (0.0, 0.015, 0.15, 0.50, 10.0):
            fm, om = eval_sq4_at_ridge(a_val, wrong_commutator=False)
            ridge_curve[str(a_val)] = {"f_mse": fm, "ood_rel_err": om}
        _, ood_wrong_comm = eval_sq4_at_ridge(0.015, wrong_commutator=True)

        # Verify non-monotonic U-shaped OOD crossover: a=0.015 beats BOTH a=0.0 AND a=0.50 on OOD!
        require(ridge_curve["0.015"]["ood_rel_err"] < ridge_curve["0.0"]["ood_rel_err"], "a=0.015 must beat undamped a=0.0")
        require(ridge_curve["0.015"]["ood_rel_err"] < ridge_curve["0.5"]["ood_rel_err"], "a=0.015 must beat over-damped a=0.50")
        require(ridge_curve["0.5"]["f_mse"] < ridge_curve["0.015"]["f_mse"], "Stronger ridge cuts unweighted F-MSE while raising OOD error!")
        require(ridge_curve["0.015"]["ood_rel_err"] < ood_q4k, "SQ4_E8K must beat stock Q4_K at equal bytes")
        require(ood_sq4y_opt < ood_q4k, "SQ4_E8Y must beat stock Q4_K at equal bytes")
        require(ood_sq2_opt < ood_q2k, "SQ2_E8K must beat stock Q2_K at equal bytes")
        require(ood_sq2y_opt < ood_q2k, "SQ2_E8Y must beat stock Q2_K at equal bytes")

        # 5. Real CPU Decode Throughput Benchmark on 4096x4096 Dense & Qwen4-35B-A3B Active MoE Tiles!
        bench_results = {}
        if run_bench:
            for tile_name, rows_b, cols_b, mult_tiles, warmup, trials in [
                ("dense_4096x4096", 4096, 4096, 1, 6, 21),
                ("qwen4_a3b_moe_expert_2048x768", 2048, 768, 24, 12, 35),
            ]:
                n_sb_b = rows_b * (cols_b // 256)
                # Deterministic pseudo-random packed tile buffers (exact byte counts, <12 MiB RAM!)
                rng_b = np.random.default_rng(100 + rows_b)
                W_sub = rng_b.standard_normal((64, cols_b))
                b_q4_64 = pack_matrix_stock_q4k(W_sub)
                b_sq4_64 = enc.pack_matrix_sq4_e8k(W_sub)
                b_sq4y_64 = pack_matrix_sq4_e8y(W_sub)
                b_q2_64 = pack_matrix_stock_q2k(W_sub)
                b_sq2_64 = enc.pack_matrix_sq2_e8k(W_sub)
                b_sq2y_64 = pack_matrix_sq2_e8y(W_sub)
                reps = rows_b // 64

                buf_q4_b = ctypes.create_string_buffer(b_q4_64 * reps, n_sb_b * 144)
                buf_sq4_b = ctypes.create_string_buffer(b_sq4_64 * reps, n_sb_b * 144)
                buf_sq4y_b = ctypes.create_string_buffer(b_sq4y_64 * reps, n_sb_b * 144)
                buf_q2_b = ctypes.create_string_buffer(b_q2_64 * reps, n_sb_b * 84)
                buf_sq2_b = ctypes.create_string_buffer(b_sq2_64 * reps, n_sb_b * 84)
                buf_sq2y_b = ctypes.create_string_buffer(b_sq2y_64 * reps, n_sb_b * 84)

                xb = rng_b.standard_normal(cols_b).astype(np.float32)
                inv_b = np.ones(cols_b, dtype=np.float32) * 0.97
                yb = np.zeros(rows_b, dtype=np.float32)
                q8_sc = (BlockQ8K * (cols_b // 256))()

                us_q4 = float(lib.sq_bench_gemv_q4k_us(
                    ctypes.cast(buf_q4_b, ctypes.POINTER(BlockQ4K)),
                    xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    yb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    q8_sc, rows_b, cols_b, warmup, trials,
                ))
                us_sq4 = float(lib.sq_bench_gemv_sq4_us(
                    ctypes.cast(buf_sq4_b, ctypes.POINTER(BlockSQ4E8K)),
                    xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    yb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    q8_sc, rows_b, cols_b, warmup, trials,
                ))
                us_sq4y = float(lib.sq_bench_gemv_sq4y_us(
                    ctypes.cast(buf_sq4y_b, ctypes.POINTER(BlockSQ4E8Y)),
                    xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    yb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    q8_sc, rows_b, cols_b, warmup, trials,
                ))
                us_q2 = float(lib.sq_bench_gemv_q2k_us(
                    ctypes.cast(buf_q2_b, ctypes.POINTER(BlockQ2K)),
                    xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    yb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    q8_sc, rows_b, cols_b, warmup, trials,
                ))
                us_sq2 = float(lib.sq_bench_gemv_sq2_us(
                    ctypes.cast(buf_sq2_b, ctypes.POINTER(BlockSQ2E8K)),
                    xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    yb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    q8_sc, rows_b, cols_b, warmup, trials,
                ))
                us_sq2y = float(lib.sq_bench_gemv_sq2y_us(
                    ctypes.cast(buf_sq2y_b, ctypes.POINTER(BlockSQ2E8Y)),
                    xb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    inv_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    yb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    q8_sc, rows_b, cols_b, warmup, trials,
                ))

                d_sq4y_pct = (us_sq4y / us_q4 - 1.0) * 100.0
                d_sq2y_pct = (us_sq2y / us_q2 - 1.0) * 100.0
                require(d_sq4y_pct <= 5.0, f"SQ4_E8Y exceeded +5% decode latency gate on {tile_name}: {d_sq4y_pct:+.2f}%")
                require(d_sq2y_pct <= 5.0, f"SQ2_E8Y exceeded +5% decode latency gate on {tile_name}: {d_sq2y_pct:+.2f}%")

                bench_results[tile_name] = {
                    "rows": rows_b,
                    "cols": cols_b,
                    "layer_tile_multiplier": mult_tiles,
                    "exact_bytes_4p5bpw": n_sb_b * 144 * mult_tiles,
                    "exact_bytes_2p625bpw": n_sb_b * 84 * mult_tiles,
                    "q4_K_median_us": round(us_q4 * mult_tiles, 2),
                    "sq4_e8y_zero_lut_median_us": round(us_sq4y * mult_tiles, 2),
                    "sq4_e8y_vs_q4k_latency_delta_pct": round(d_sq4y_pct, 2),
                    "sq4_e8k_1mib_lut_median_us": round(us_sq4 * mult_tiles, 2),
                    "sq4_e8k_vs_q4k_latency_delta_pct": round((us_sq4 / us_q4 - 1.0) * 100.0, 2),
                    "q2_K_median_us": round(us_q2 * mult_tiles, 2),
                    "sq2_e8y_zero_lut_median_us": round(us_sq2y * mult_tiles, 2),
                    "sq2_e8y_vs_q2k_latency_delta_pct": round(d_sq2y_pct, 2),
                    "sq2_e8k_512kib_lut_median_us": round(us_sq2 * mult_tiles, 2),
                    "sq2_e8k_vs_q2k_latency_delta_pct": round((us_sq2 / us_q2 - 1.0) * 100.0, 2),
                }

        return {
            "status": "PASS",
            "asan_ubsan_clean": asan_clean,
            "has_avx2": has_avx2,
            "byte_parity": {
                "block_q8_K_bytes": 292,
                "block_q4_K_bytes": 144,
                "block_sq4_e8k_bytes": 144,
                "block_sq4_e8y_bytes": 144,
                "block_q2_K_bytes": 84,
                "block_sq2_e8k_bytes": 84,
                "block_sq2_e8y_bytes": 84,
            },
            "lut_sha256": {
                "lut_ball_65536x8_i8": ball_sha,
                "lut_vor_65536x8_i8": vor_sha,
            },
            "bit_exact_ulp_diffs": {
                "sq4_e8k_c11_scalar_vs_python_ulp": ulp_sq4_sc_py,
                "sq4_e8k_c11_simd_vs_python_ulp": ulp_sq4_sm_py,
                "sq4_e8y_c11_scalar_vs_python_ulp": ulp_sq4y_sc_py,
                "sq4_e8y_c11_simd_vs_python_ulp": ulp_sq4y_sm_py,
                "sq2_e8k_c11_scalar_vs_python_ulp": ulp_sq2_sc_py,
                "sq2_e8k_c11_simd_vs_python_ulp": ulp_sq2_sm_py,
                "sq2_e8y_c11_scalar_vs_python_ulp": ulp_sq2y_sc_py,
                "sq2_e8y_c11_simd_vs_python_ulp": ulp_sq2y_sm_py,
                "linear_rope_kbias_c11_vs_python_ulp": rope_ulp,
            },
            "linear_rope_0bpw_kbias_rescue": {
                "unseparated_kv_mse": round(err_kv_unsep, 6),
                "separated_0bpw_kv_mse": round(err_kv_sep, 6),
                "sqnr_gain_db": round(sqnr_gain_db, 2),
            },
            "equal_byte_quality_and_ood_ridge_crossover": {
                "stock_q4_K_144B_ood_rel_err": round(ood_q4k, 6),
                "sq4_e8k_144B_wrong_commutator_ood_rel_err": round(ood_wrong_comm, 6),
                "sq4_e8k_144B_ridge_curve": {
                    k: {"f_mse": round(v["f_mse"], 6), "ood_rel_err": round(v["ood_rel_err"], 6)}
                    for k, v in ridge_curve.items()
                },
                "sq4_e8k_vs_q4_K_ood_reduction_pct": round((ridge_curve["0.015"]["ood_rel_err"] / ood_q4k - 1.0) * 100.0, 2),
                "sq4_e8y_144B_opt_ood_rel_err": round(ood_sq4y_opt, 6),
                "sq4_e8y_vs_q4_K_ood_reduction_pct": round((ood_sq4y_opt / ood_q4k - 1.0) * 100.0, 2),
                "stock_q2_K_84B_ood_rel_err": round(ood_q2k, 6),
                "sq2_e8k_84B_opt_ood_rel_err": round(ood_sq2_opt, 6),
                "sq2_e8k_vs_q2_K_ood_reduction_pct": round((ood_sq2_opt / ood_q2k - 1.0) * 100.0, 2),
                "sq2_e8y_84B_opt_ood_rel_err": round(ood_sq2y_opt, 6),
                "sq2_e8y_vs_q2_K_ood_reduction_pct": round((ood_sq2y_opt / ood_q2k - 1.0) * 100.0, 2),
            },
            "cpu_decode_benchmarks": bench_results,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & benchmark Equal-Byte SQ4_E8K / SQ2_E8K C11 + Python oracle.")
    ap.add_argument("--deterministic-cert", action="store_true", help="Skip wall-clock timing for 3x bit-identical cert check")
    ap.add_argument("--write-json", type=str, default="", help="Optional output JSON receipt path")
    args = ap.parse_args()

    res = run_suite(run_bench=not args.deterministic_cert)
    text = json.dumps(res, indent=2, sort_keys=True)
    print(text)
    if args.write_json:
        out_p = Path(args.write_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
