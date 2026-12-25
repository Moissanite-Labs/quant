"""Independent Pure-Python / NumPy Reference Oracle & Ctypes Bindings for
Zero-LUT Register-Direct Gosset E8 (SQ2_E8Y 84 B == Q2_K, SQ4_E8Y 144 B == Q4_K).

Zero bare `assert` statements. The reference transformer oracle calls zero C
GEMV, zero C FWHT, and zero C unpackers so 0-ULP parity checks are genuinely
two-implementation independent.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent

ZL_FMT_INT2_WS = 1
ZL_FMT_Q2_K    = 2
ZL_FMT_SQ2_E8Y = 3
ZL_FMT_Q4_K    = 4
ZL_FMT_SQ4_E8Y = 5

ZL_TURN_NONE   = 0
ZL_TURN_DA_H8  = 1
ZL_TURN_RHT128 = 2

PROJS = ("q", "k", "v", "o", "gate", "up", "down")
SOURCES = {"q": "q", "k": "q", "v": "q", "o": "o", "gate": "gate", "up": "gate", "down": "down"}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION_FAILED: {msg}")


# ============================================================================ #
# Ctypes Struct Definitions Matching zero_lut_e8_engine.h                      #
# ============================================================================ #

class BlockQ8K(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_float),
        ("qs", ctypes.c_int8 * 256),
        ("bsums", ctypes.c_int16 * 16),
    ]


class ZLMatrixDesc(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("fmt", ctypes.c_int),
        ("row_bytes", ctypes.c_size_t),
        ("data", ctypes.c_void_p),
    ]


class ZLTransformerModel(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_int),
        ("d_model", ctypes.c_int),
        ("d_kv", ctypes.c_int),
        ("d_ff", ctypes.c_int),
        ("vocab_size", ctypes.c_int),
        ("max_seq", ctypes.c_int),
        ("head_dim", ctypes.c_int),
        ("turn_mode", ctypes.c_int),
        ("embed_table", ctypes.c_void_p),
        ("norms", ctypes.c_void_p),
        ("rope_trig", ctypes.c_void_p),
        ("weights", ctypes.POINTER(ZLMatrixDesc)),
        ("turn_scales", ctypes.c_void_p),
    ]


require(ctypes.sizeof(BlockQ8K) == 292, "BlockQ8K size != 292")


def build_c11_shared_lib(
    out_so: Path,
    c_source: Optional[Path] = None,
    sanitize: bool = False,
    opt_flag: Optional[str] = None,
) -> ctypes.CDLL:
    src = c_source if c_source is not None else (HERE / "zero_lut_e8_engine.c")
    opt = opt_flag if opt_flag is not None else ("-O2" if sanitize else "-O3")
    flags = [
        "gcc", "-std=c11",
        opt,
        "-march=native", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-pthread",
        "-shared", "-fPIC", "-I", str(HERE),
    ]
    if sanitize:
        flags.extend(["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"])
    cmd = flags + [str(src), "-o", str(out_so), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        res = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        require(res.returncode == 0, f"C11 compile failed: {res.stderr}")
    return bind_c11_lib(out_so)


def bind_c11_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    q8_p = ctypes.POINTER(BlockQ8K)

    lib.zl_has_avx512_vnni.argtypes = []
    lib.zl_has_avx512_vnni.restype = ctypes.c_int
    lib.zl_row_stride_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.zl_row_stride_bytes.restype = ctypes.c_size_t

    lib.zl_turn_and_quantize_q8k.argtypes = [f32_p, f32_p, ctypes.c_int, ctypes.c_int, q8_p, f32_p]
    lib.zl_turn_and_quantize_q8k.restype = ctypes.c_int

    lib.zl_dequantize_matrix.argtypes = [ctypes.c_int, u8_p, ctypes.c_int, ctypes.c_int, f32_p]
    lib.zl_dequantize_matrix.restype = ctypes.c_int

    lib.zl_verify_e8_parity.argtypes = [ctypes.c_int, u8_p, ctypes.c_int, ctypes.c_int]
    lib.zl_verify_e8_parity.restype = ctypes.c_int

    for fn_name in (
        "zl_quantize_q2k_ls",
        "zl_quantize_q4k_ls",
        "zl_quantize_sq2_e8y_direct",
        "zl_quantize_sq4_e8y_direct",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [f32_p, ctypes.c_int, ctypes.c_int, u8_p]
        fn.restype = ctypes.c_int

    for fn_name in ("zl_quantize_sq2_e8y_ldlq", "zl_quantize_sq4_e8y_ldlq"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, u8_p]
        fn.restype = ctypes.c_int

    lib.zl_gemv_q8k.argtypes = [ctypes.c_int, u8_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.zl_gemv_q8k.restype = ctypes.c_int

    lib.zl_transformer_generate.argtypes = [
        ctypes.POINTER(ZLTransformerModel),
        i32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32_p, f32_p, i32_p, u64_p,
    ]
    lib.zl_transformer_generate.restype = ctypes.c_int
    return lib


# ============================================================================ #
# Deterministic RHT128 / H8 Preconditioners & Block-Cholesky LDLQ Feedback     #
# ============================================================================ #

def rht_signs(layer: int, proj_name: str, cols: int) -> np.ndarray:
    src = SOURCES[proj_name]
    seed = 20261211 + 16 * layer + PROJS.index(src)
    rng = np.random.Generator(np.random.PCG64(seed))
    v = (2 * rng.integers(2, size=cols) - 1).astype(np.float32)
    v.setflags(write=False)
    return v


def py_fwht8_f32(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 float32 8-point Walsh-Hadamard butterfly."""
    orig_shape = x.shape
    v = x.astype(np.float32, copy=True).reshape(-1, 8)
    inv_s8 = np.float32(0.35355339059327379)
    a0 = np.float32(v[:, 0] + v[:, 1])
    a1 = np.float32(v[:, 0] - v[:, 1])
    a2 = np.float32(v[:, 2] + v[:, 3])
    a3 = np.float32(v[:, 2] - v[:, 3])
    a4 = np.float32(v[:, 4] + v[:, 5])
    a5 = np.float32(v[:, 4] - v[:, 5])
    a6 = np.float32(v[:, 6] + v[:, 7])
    a7 = np.float32(v[:, 6] - v[:, 7])

    b0 = np.float32(a0 + a2)
    b1 = np.float32(a1 + a3)
    b2 = np.float32(a0 - a2)
    b3 = np.float32(a1 - a3)
    b4 = np.float32(a4 + a6)
    b5 = np.float32(a5 + a7)
    b6 = np.float32(a4 - a6)
    b7 = np.float32(a5 - a7)

    out = np.empty_like(v)
    out[:, 0] = np.float32(np.float32(b0 + b4) * inv_s8)
    out[:, 1] = np.float32(np.float32(b1 + b5) * inv_s8)
    out[:, 2] = np.float32(np.float32(b2 + b6) * inv_s8)
    out[:, 3] = np.float32(np.float32(b3 + b7) * inv_s8)
    out[:, 4] = np.float32(np.float32(b0 - b4) * inv_s8)
    out[:, 5] = np.float32(np.float32(b1 - b5) * inv_s8)
    out[:, 6] = np.float32(np.float32(b2 - b6) * inv_s8)
    out[:, 7] = np.float32(np.float32(b3 - b7) * inv_s8)
    return out.reshape(orig_shape)


def py_rht128_tail64_f32(x: np.ndarray, signs: Optional[np.ndarray], inverse: bool = False) -> np.ndarray:
    """Bit-exact IEEE-754 float32 Right-H128 (with H64 odd tail) matching rht128_tail64_f32."""
    cols = x.shape[-1]
    require(cols % 64 == 0, "RHT128 requires cols % 64 == 0")
    y = x.astype(np.float32, copy=True).reshape(-1, cols)
    if not inverse and signs is not None:
        y = np.float32(y * signs.astype(np.float32)[None, :])

    for base in range(0, cols, 64):
        blk = y[:, base : base + 64]
        d = 1
        while d < 64:
            z = blk.reshape(len(y), -1, 2, d)
            u = z[:, :, 0, :].copy()
            v = z[:, :, 1, :].copy()
            z[:, :, 0, :] = np.float32(u + v)
            z[:, :, 1, :] = np.float32(u - v)
            d <<= 1

    norm128 = np.float32(0.08838834764831845)
    norm64 = np.float32(0.125)
    full128 = (cols // 128) * 128
    for base in range(0, full128, 128):
        u = y[:, base : base + 64].copy()
        v = y[:, base + 64 : base + 128].copy()
        y[:, base : base + 64] = np.float32(np.float32(u + v) * norm128)
        y[:, base + 64 : base + 128] = np.float32(np.float32(u - v) * norm128)
    if full128 < cols:
        y[:, full128:] = np.float32(y[:, full128:] * norm64)

    if inverse and signs is not None:
        y = np.float32(y * signs.astype(np.float32)[None, :])
    return y.reshape(x.shape)


def wishart_col_scales(diag_gram: np.ndarray, a_ridge: float = 0.015) -> np.ndarray:
    imp = np.maximum(diag_gram.astype(np.float64), 0.0)
    mean_h = float(np.mean(imp))
    require(mean_h > 0.0, "calibration Gram diagonal mean must be positive")
    if a_ridge <= 0.0:
        return (np.maximum(imp, 1e-30) / mean_h) ** 0.25
    return ((imp + a_ridge * mean_h) / ((1.0 + a_ridge) * mean_h)) ** 0.25


def compute_8col_ldlq_factors(gram_rot_f64: np.ndarray, rel_ridge: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strict lower 8-column block-Cholesky feedback F_blocks [k//8, k, 8] and L_diag [k//8, 8, 8]."""
    k = len(gram_rot_f64)
    require(k % 8 == 0, "Gram width must divide 8")
    h = 0.5 * (gram_rot_f64 + gram_rot_f64.T).astype(np.float64, copy=True)
    mean_diag = float(np.mean(np.diag(h)))
    require(mean_diag > 0.0, "rotated Gram mean diagonal must be positive")
    h.flat[:: k + 1] += rel_ridge * mean_diag

    chol = np.linalg.cholesky(h)  # lower triangular: h = chol @ chol.T
    n_blk = k // 8
    f_blocks = np.zeros((n_blk, k, 8), dtype=np.float32)
    l_diag = np.zeros((n_blk, 8, 8), dtype=np.float32)
    for b in range(n_blk):
        c_bb = chol[8 * b : 8 * (b + 1), 8 * b : 8 * (b + 1)]
        l_diag[b] = c_bb.astype(np.float32)
        inv_bb = np.linalg.inv(c_bb)
        after = 8 * (b + 1)
        if after < k:
            f_blocks[b, after:, :] = (chol[after:, 8 * b : 8 * (b + 1)] @ inv_bb).astype(np.float32)
    return f_blocks, l_diag


# ============================================================================ #
# Independent Pure-Python Q8_K + GEMV + Full Transformer Decode Oracle         #
# ============================================================================ #

DT_Q8K = np.dtype([("d", "<f4"), ("qs", "i1", (256,)), ("bsums", "<i2", (16,))])
DT_Q2K = np.dtype([("scales", "u1", (16,)), ("qs", "u1", (64,)), ("d", "<u2"), ("dmin", "<u2")])
DT_SQ2Y = np.dtype([("d", "<f4"), ("sc_cos", "u1", (16,)), ("qs", "u1", (64,))])
DT_Q4K = np.dtype([("d", "<u2"), ("dmin", "<u2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))])
DT_SQ4Y = np.dtype([("d", "<f4"), ("scales", "u1", (8,)), ("cosets", "<u4"), ("qs", "u1", (128,))])


def py_turn_and_quantize_q8k(x: np.ndarray, aux: Optional[np.ndarray], turn_mode: int) -> np.ndarray:
    cols = len(x)
    nb = (cols + 255) // 256
    if turn_mode == ZL_TURN_NONE:
        rot = x.astype(np.float32, copy=True)
    elif turn_mode == ZL_TURN_DA_H8:
        scaled = np.float32(x.astype(np.float32) * aux.astype(np.float32)) if aux is not None else x.astype(np.float32)
        rot = py_fwht8_f32(scaled)
    elif turn_mode == ZL_TURN_RHT128:
        rot = py_rht128_tail64_f32(x.astype(np.float32), aux, inverse=False)
    else:
        raise ValueError(f"unknown turn_mode {turn_mode}")

    pad = np.zeros(nb * 256, dtype=np.float32)
    pad[:cols] = rot
    q8 = np.zeros(nb, dtype=DT_Q8K)
    for sb in range(nb):
        blk = pad[256 * sb : 256 * (sb + 1)]
        amax = float(np.max(np.abs(blk)))
        if amax <= 0.0:
            continue
        step = np.float64(np.float32(amax)) / 127.0
        q8[sb]["d"] = np.float32(np.float32(amax) / np.float32(127.0))
        qs = np.clip(np.rint(blk.astype(np.float64) / step), -127, 127).astype(np.int8)
        q8[sb]["qs"] = qs
        q8[sb]["bsums"] = np.sum(qs.astype(np.int16).reshape(16, 16), axis=1).astype(np.int16)
    return q8


def py_gemv_q8k_oracle(fmt: int, raw_w: bytes, rows: int, cols: int, q8: np.ndarray) -> np.ndarray:
    nb = (cols + 255) // 256
    out = np.zeros(rows, dtype=np.float32)

    if fmt == ZL_FMT_INT2_WS:
        row_b = (cols // 4) + 4
        arr = np.frombuffer(raw_w, dtype=np.uint8).reshape(rows, row_b)
        q_bytes = arr[:, : cols // 4]
        scales = arr[:, cols // 4 :].copy().view("<f4").squeeze(1)
        q2 = ((q_bytes[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(rows, cols).astype(np.int64)
        for r in range(rows):
            acc = np.float32(0.0)
            rsc = np.float32(scales[r])
            for sb in range(nb):
                valid = min(256, cols - 256 * sb)
                xv = q8[sb]["qs"][:valid].astype(np.int64)
                qv = q2[r, 256 * sb : 256 * sb + valid]
                dot = int(2 * np.sum(qv * xv) - 3 * np.sum(xv))
                acc = np.float32(acc + np.float32(np.float32(rsc * q8[sb]["d"]) * np.float32(dot)))
            out[r] = acc
        return out

    if fmt == ZL_FMT_Q2_K:
        w = np.frombuffer(raw_w, dtype=DT_Q2K).reshape(rows, nb)
        j_idx = np.arange(256)
        stripe_off = (j_idx // 128) * 32 + (j_idx % 32)
        shifts = (2 * ((j_idx // 32) % 4)).astype(np.uint8)
        for sb in range(nb):
            bs = w[:, sb]
            sc = (bs["scales"] & 0x0F).astype(np.int64)
            mn = (bs["scales"] >> 4).astype(np.int64)
            codes = ((bs["qs"][:, stripe_off] >> shifts[None, :]) & 3).reshape(rows, 16, 16).astype(np.int64)
            x16 = q8[sb]["qs"].astype(np.int64).reshape(16, 16)
            sub_dots = np.sum(codes * x16[None, :, :], axis=2)
            dots = np.sum(sc * sub_dots, axis=1)
            min_dots = np.sum(mn * q8[sb]["bsums"].astype(np.int64)[None, :], axis=1)
            d = bs["d"].view(np.float16).astype(np.float32)
            dm = bs["dmin"].view(np.float16).astype(np.float32)
            xd = np.float32(q8[sb]["d"])
            pos_t = np.float32(np.float32(d * xd) * dots.astype(np.float32))
            min_t = np.float32(np.float32(dm * xd) * min_dots.astype(np.float32))
            out = np.float32(out + np.float32(pos_t - min_t))
        return out

    if fmt == ZL_FMT_SQ2_E8Y:
        w = np.frombuffer(raw_w, dtype=DT_SQ2Y).reshape(rows, nb)
        j_idx = np.arange(256)
        stripe_off = (j_idx // 128) * 32 + (j_idx % 32)
        shifts = (2 * ((j_idx // 32) % 4)).astype(np.uint8)
        bs8 = np.sum(q8["qs"].astype(np.int64).reshape(nb, 32, 8), axis=2)
        for sb in range(nb):
            bs = w[:, sb]
            raw_sc = bs["sc_cos"]
            sc = (raw_sc & 0x3F).astype(np.int64)
            c0 = ((raw_sc >> 6) & 1).astype(np.int64)
            c1 = ((raw_sc >> 7) & 1).astype(np.int64)
            c32 = np.stack([c0, c1], axis=2).reshape(rows, 32)
            sc32 = np.repeat(sc, 2, axis=1)
            crumbs = ((bs["qs"][:, stripe_off] >> shifts[None, :]) & 3).reshape(rows, 16, 16).astype(np.int64)
            x16 = q8[sb]["qs"].astype(np.int64).reshape(16, 16)
            main_dots = np.sum(sc * np.sum(crumbs * x16[None, :, :], axis=2), axis=1)
            cos_dots = np.sum(sc32 * (c32 - 4) * bs8[sb][None, :], axis=1)
            dots = 2 * main_dots + cos_dots
            xd = np.float32(q8[sb]["d"])
            term = np.float32(np.float32(bs["d"] * xd) * dots.astype(np.float32))
            out = np.float32(out + term)
        return out

    if fmt == ZL_FMT_Q4_K:
        w = np.frombuffer(raw_w, dtype=DT_Q4K).reshape(rows, nb)
        for sb in range(nb):
            bs = w[:, sb]
            p = bs["scales"]
            sc = np.zeros((rows, 8), dtype=np.int64)
            mn = np.zeros((rows, 8), dtype=np.int64)
            sc[:, 0:4] = p[:, 0:4] & 63
            mn[:, 0:4] = p[:, 4:8] & 63
            sc[:, 4:8] = (p[:, 8:12] & 0x0F) | ((p[:, 0:4] >> 6) << 4)
            mn[:, 4:8] = (p[:, 8:12] >> 4) | ((p[:, 4:8] >> 6) << 4)

            q_pairs = bs["qs"].reshape(rows, 4, 32)
            nibs = np.stack([q_pairs & 0x0F, q_pairs >> 4], axis=2).reshape(rows, 8, 32).astype(np.int64)
            x32 = q8[sb]["qs"].astype(np.int64).reshape(8, 32)
            dots = np.sum(sc * np.sum(nibs * x32[None, :, :], axis=2), axis=1)
            bs32 = np.sum(q8[sb]["bsums"].astype(np.int64).reshape(8, 2), axis=1)
            min_dots = np.sum(mn * bs32[None, :], axis=1)
            d = bs["d"].view(np.float16).astype(np.float32)
            dm = bs["dmin"].view(np.float16).astype(np.float32)
            xd = np.float32(q8[sb]["d"])
            pos_t = np.float32(np.float32(d * xd) * dots.astype(np.float32))
            min_t = np.float32(np.float32(dm * xd) * min_dots.astype(np.float32))
            out = np.float32(out + np.float32(pos_t - min_t))
        return out

    if fmt == ZL_FMT_SQ4_E8Y:
        w = np.frombuffer(raw_w, dtype=DT_SQ4Y).reshape(rows, nb)
        bs8 = np.sum(q8["qs"].astype(np.int64).reshape(nb, 32, 8), axis=2)
        bit_pos = np.arange(32, dtype=np.uint32)[None, :]
        for sb in range(nb):
            bs = w[:, sb]
            sc = bs["scales"].astype(np.int64)
            c32 = ((bs["cosets"][:, None] >> bit_pos) & 1).astype(np.int64)
            sc32 = np.repeat(sc, 4, axis=1)
            q_pairs = bs["qs"].reshape(rows, 4, 32)
            nibs = np.stack([q_pairs & 0x0F, q_pairs >> 4], axis=2).reshape(rows, 8, 32).astype(np.int64)
            x32 = q8[sb]["qs"].astype(np.int64).reshape(8, 32)
            main_dots = np.sum(sc * np.sum(nibs * x32[None, :, :], axis=2), axis=1)
            cos_dots = np.sum(sc32 * (c32 - 16) * bs8[sb][None, :], axis=1)
            dots = 2 * main_dots + cos_dots
            xd = np.float32(q8[sb]["d"])
            term = np.float32(np.float32(bs["d"] * xd) * dots.astype(np.float32))
            out = np.float32(out + term)
        return out

    raise ValueError(f"unsupported fmt {fmt}")


def py_rms_norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    d = len(x)
    acc = 0.0
    for i in range(d):
        v = float(x[i])
        acc += v * v
    inv = np.float32(1.0 / math.sqrt(acc / float(d) + 1e-5))
    return np.float32(np.float32(x * inv) * weight)


def py_head_tree16(table: np.ndarray, x: np.ndarray) -> np.ndarray:
    v, d = table.shape
    out = np.empty(v, dtype=np.float32)
    for start in range(0, v, 1024):
        end = min(v, start + 1024)
        prod = np.float32(table[start:end] * x[None, :]).reshape(end - start, d // 16, 16)
        lanes = np.zeros((end - start, 16), dtype=np.float32)
        for blk in range(d // 16):
            lanes = np.float32(lanes + prod[:, blk, :])
        while lanes.shape[1] > 1:
            half = lanes.shape[1] // 2
            lanes = np.float32(lanes[:, :half] + lanes[:, half:])
        out[start:end] = lanes[:, 0]
    return out


def py_transformer_reference_decode(
    n_layers: int,
    d_model: int,
    d_kv: int,
    d_ff: int,
    head_dim: int,
    turn_mode: int,
    embed_table: np.ndarray,
    norms: np.ndarray,
    rope_trig: np.ndarray,
    layer_weights: List[Dict[str, Tuple[int, bytes, int, int]]],
    turn_scales: Optional[np.ndarray],
    prompt_ids: np.ndarray,
    total_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Independent scalar-order Python transformer greedy decode oracle."""
    vocab_size = embed_table.shape[0]
    logits = np.empty((total_steps, vocab_size), dtype=np.float32)
    next_ids = np.empty(total_steps, dtype=np.int32)
    k_caches = [np.zeros((total_steps, d_kv), dtype=np.float32) for _ in range(n_layers)]
    v_caches = [np.zeros((total_steps, d_kv), dtype=np.float32) for _ in range(n_layers)]

    n_heads = d_model // head_dim
    n_kv_heads = d_kv // head_dim
    group_rep = n_heads // n_kv_heads
    half_hd = head_dim // 2
    attn_scale = 1.0 / math.sqrt(float(head_dim))
    turn_stride = 3 * d_model + d_ff

    def apply_rope(vec: np.ndarray, trig_t: np.ndarray) -> np.ndarray:
        c = trig_t[:half_hd]
        s = trig_t[half_hd:]
        reshaped = vec.reshape(-1, head_dim)
        a = reshaped[:, :half_hd]
        b = reshaped[:, half_hd:]
        lo = np.float32(np.float32(a * c[None, :]) - np.float32(b * s[None, :]))
        hi = np.float32(np.float32(a * s[None, :]) + np.float32(b * c[None, :]))
        return np.concatenate([lo, hi], axis=1).reshape(-1)

    for t in range(total_steps):
        tok = int(prompt_ids[t]) if t < len(prompt_ids) else int(next_ids[t - 1])
        h = embed_table[tok].copy()
        trig_t = rope_trig[t]

        for l in range(n_layers):
            lw = layer_weights[l]
            ts_base = l * turn_stride

            x = py_rms_norm(h, norms[2 * l])
            aux_q = turn_scales[ts_base : ts_base + d_model] if turn_scales is not None else None
            q8_qkv = py_turn_and_quantize_q8k(x, aux_q, turn_mode)
            q_vec = py_gemv_q8k_oracle(*lw["q"], q8_qkv)
            k_vec = py_gemv_q8k_oracle(*lw["k"], q8_qkv)
            v_vec = py_gemv_q8k_oracle(*lw["v"], q8_qkv)

            q_rot = apply_rope(q_vec, trig_t)
            k_caches[l][t] = apply_rope(k_vec, trig_t)
            v_caches[l][t] = v_vec

            attn_out = np.empty(d_model, dtype=np.float32)
            for head_i in range(n_heads):
                kv_off = (head_i // group_rep) * head_dim
                qh = q_rot[head_i * head_dim : (head_i + 1) * head_dim]
                scores = np.empty(t + 1, dtype=np.float64)
                for a in range(t + 1):
                    ka = k_caches[l][a, kv_off : kv_off + head_dim]
                    dot = 0.0
                    for j in range(head_dim):
                        dot += float(qh[j]) * float(ka[j])
                    scores[a] = dot * attn_scale
                peak = float(np.max(scores))
                acc = np.zeros(head_dim, dtype=np.float64)
                den = 0.0
                for a in range(t + 1):
                    w = math.exp(float(scores[a]) - peak)
                    den += w
                    va = v_caches[l][a, kv_off : kv_off + head_dim]
                    for j in range(head_dim):
                        acc[j] += w * float(va[j])
                attn_out[head_i * head_dim : (head_i + 1) * head_dim] = (acc / den).astype(np.float32)

            aux_o = turn_scales[ts_base + d_model : ts_base + 2 * d_model] if turn_scales is not None else None
            q8_o = py_turn_and_quantize_q8k(attn_out, aux_o, turn_mode)
            h = np.float32(h + py_gemv_q8k_oracle(*lw["o"], q8_o))

            x = py_rms_norm(h, norms[2 * l + 1])
            aux_g = turn_scales[ts_base + 2 * d_model : ts_base + 3 * d_model] if turn_scales is not None else None
            q8_gu = py_turn_and_quantize_q8k(x, aux_g, turn_mode)
            gate = py_gemv_q8k_oracle(*lw["gate"], q8_gu)
            up = py_gemv_q8k_oracle(*lw["up"], q8_gu)
            silu = np.array([float(g) / (1.0 + math.exp(-float(g))) for g in gate], dtype=np.float32)
            mlp_in = np.float32(silu * up)

            aux_d = turn_scales[ts_base + 3 * d_model : ts_base + 3 * d_model + d_ff] if turn_scales is not None else None
            q8_d = py_turn_and_quantize_q8k(mlp_in, aux_d, turn_mode)
            h = np.float32(h + py_gemv_q8k_oracle(*lw["down"], q8_d))

        final_h = py_rms_norm(h, norms[2 * n_layers])
        logits[t] = py_head_tree16(embed_table, final_h)
        next_ids[t] = int(np.argmax(logits[t]))

    return logits, next_ids


def max_ulp_f32(a: np.ndarray, b: np.ndarray) -> int:
    require(a.shape == b.shape and a.dtype == np.float32 and b.dtype == np.float32, "float32 shape/dtype mismatch")
    require(bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b))), "non-finite float32 values")
    ua = a.view(np.uint32)
    ub = b.view(np.uint32)
    diff = np.abs(ua.astype(np.int64) - ub.astype(np.int64))
    # Handle +0.0 vs -0.0 if both zero
    both_zero = (a == 0.0) & (b == 0.0)
    diff = np.where(both_zero, 0, diff)
    return int(np.max(diff))
