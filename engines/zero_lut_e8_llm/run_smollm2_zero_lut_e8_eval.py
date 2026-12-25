"""End-to-End Real-LLM SmolLM2-135M (210 Projections) Evaluation & 1T/4T/8T C11
AVX-512 VNNI Decode Benchmark for Zero-LUT Register-Direct E8 (SQ2_E8Y / SQ4_E8Y).

Protocol:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`), zero downloads.
  - Strictly disjoint split of `cal.npy` (32x128, 3ad26b10...) into `cal_fit`
    (24x128) for Gram capture and `cal_val` (8x128) for hyperparameter selection.
  - Single locked evaluation pass on held-out `eval.npy` (32x128, 1d570a1d...,
    FP32 = 37.896822158 PPL).
  - Real 30-layer multi-token 0-ULP parity (C11 1T/4T/8T vs independent Python
    oracle) + randomized interleaved 1T/4T/8T full-transformer decode benchmark.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import resource
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from zero_lut_e8_oracle import (
    HERE,
    PROJS,
    SOURCES,
    ZL_FMT_INT2_WS,
    ZL_FMT_Q2_K,
    ZL_FMT_Q4_K,
    ZL_FMT_SQ2_E8Y,
    ZL_FMT_SQ4_E8Y,
    ZL_TURN_DA_H8,
    ZL_TURN_NONE,
    ZL_TURN_RHT128,
    ZLMatrixDesc,
    ZLTransformerModel,
    build_c11_shared_lib,
    compute_8col_ldlq_factors,
    max_ulp_f32,
    py_fwht8_f32,
    py_rht128_tail64_f32,
    py_transformer_reference_decode,
    require,
    rht_signs,
    wishart_col_scales,
)


EXPECTED_WEIGHTS_SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
EXPECTED_CAL_TOK_SHA = "3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac"
EXPECTED_EVAL_TOK_SHA = "1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97"

N_LAYERS = 30
D_MODEL = 576
D_KV = 192
D_FF = 1536
VOCAB_SIZE = 49152
HEAD_DIM = 64
SEQ_LEN = 128

SHAPES: Dict[str, Tuple[int, int]] = {
    "q": (576, 576),
    "k": (192, 576),
    "v": (192, 576),
    "o": (576, 576),
    "gate": (1536, 576),
    "up": (1536, 576),
    "down": (576, 1536),
}


def peak_rss_kib() -> int:
    rss = 0
    status_p = Path("/proc/self/status")
    if status_p.exists():
        for line in status_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                rss = int(line.split()[1])
                break
    if rss <= 0:
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    require(rss < 1258291, f"Peak VmHWM RSS {rss} KiB exceeded 1.2 GiB cap")
    return rss


def file_sha256(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SafetensorsReader:
    def __init__(self, model_path: Path) -> None:
        require(file_sha256(model_path) == EXPECTED_WEIGHTS_SHA, "SmolLM2-135M safetensors SHA-256 mismatch")
        self.path = model_path
        with model_path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len))
            self.data_offset = f.tell()

    def load_bf16_as_f32(self, key: str) -> np.ndarray:
        meta = self.header[key]
        require(meta["dtype"] == "BF16", f"expected BF16 for {key}")
        shape = tuple(meta["shape"])
        count = int(np.prod(shape))
        out = np.empty(shape, dtype=np.uint32)
        with self.path.open("rb") as f:
            f.seek(self.data_offset + meta["data_offsets"][0])
            flat = out.reshape(-1)
            step = 262144
            for off in range(0, count, step):
                chunk = np.fromfile(f, dtype="<u2", count=min(step, count - off))
                flat[off : off + len(chunk)] = chunk
        out <<= np.uint32(16)
        return out.view("<f4")

    def proj_weight(self, layer: int, name: str) -> np.ndarray:
        grp = "self_attn" if name in ("q", "k", "v", "o") else "mlp"
        return self.load_bf16_as_f32(f"model.layers.{layer}.{grp}.{name}_proj.weight")


# ============================================================================ #
# Teacher-Forced Batch Forward & Perplexity Scorer (Exact model.py Parity)     #
# ============================================================================ #

def batch_rms_norm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(1e-5))) * w


def batch_gqa_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, seq_len: int) -> np.ndarray:
    theta = np.float32(1.0) / (np.float32(100000.0) ** (np.arange(0, 64, 2, dtype=np.float32) / np.float32(64.0)))
    angles = np.arange(seq_len, dtype=np.float32)[:, None] * theta[None, :]
    c, s = np.cos(angles), np.sin(angles)

    def heads(t: np.ndarray, nh: int) -> np.ndarray:
        return t.reshape(-1, seq_len, nh, 64).transpose(0, 2, 1, 3)

    def rope(t: np.ndarray) -> np.ndarray:
        a, b = t[:, :, :, :32], t[:, :, :, 32:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)

    qh = rope(heads(q, 9))
    kh = np.repeat(rope(heads(k, 3)), 3, axis=1)
    vh = np.repeat(heads(v, 3), 3, axis=1)

    z = qh @ kh.swapaxes(-1, -2)
    z *= np.float32(0.125)
    z += np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), 1)
    z -= z.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=-1, keepdims=True)
    return (z @ vh).transpose(0, 2, 1, 3).reshape(-1, D_MODEL)


def score_teacher_forced(h: np.ndarray, ids: np.ndarray, embed: np.ndarray) -> Dict[str, Any]:
    n_seq, seq_len = ids.shape
    losses = []
    for i in range(n_seq):
        logits = h[i * seq_len : (i + 1) * seq_len] @ embed.T
        z = logits[:-1].copy()
        z -= z.max(axis=1, keepdims=True)
        targets = ids[i, 1:]
        true_logits = z[np.arange(seq_len - 1), targets].astype(np.float64)
        np.exp(z, out=z)
        nll_row = np.log(z.sum(axis=1, dtype=np.float64)) - true_logits
        losses.append(nll_row)
    loss_arr = np.array(losses, dtype=np.float64)
    require(bool(np.all(np.isfinite(loss_arr))), "non-finite NLL encountered")
    mean_nll = float(loss_arr.mean())
    return {
        "nll": round(mean_nll, 8),
        "ppl": round(math.exp(mean_nll), 5),
        "ppl_exact": math.exp(mean_nll),
        "tokens": int(loss_arr.size),
        "seq_nll": [round(float(v), 8) for v in loss_arr.mean(axis=1)],
        "token_loss_sha256": hashlib.sha256(loss_arr.tobytes()).hexdigest(),
    }


def simulate_q8k_batch_activations(x: np.ndarray) -> np.ndarray:
    """Quantize-dequantize batch activations [B, C] using exact 256-wide Q8_K superblocks."""
    bsz, cols = x.shape
    nb = (cols + 255) // 256
    pad = np.zeros((bsz, nb * 256), dtype=np.float32)
    pad[:, :cols] = x
    blks = pad.reshape(bsz, nb, 256)
    amax = np.max(np.abs(blks), axis=2, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float32)
    step = np.where(amax > 0.0, amax.astype(np.float64) / 127.0, 1.0)
    qs = np.where(amax > 0.0, np.clip(np.rint(blks.astype(np.float64) / step), -127, 127), 0.0).astype(np.float32)
    deq = (qs * d).reshape(bsz, nb * 256)[:, :cols]
    return deq


class DiskGramStore:
    """Layer-streaming float64 Gram matrix store keeping RAM usage at 26.8 MiB instead of 805.3 MiB."""

    SITE_SHAPES: Tuple[Tuple[str, int], ...] = (("q", D_MODEL), ("o", D_MODEL), ("gate", D_MODEL), ("down", D_FF))
    LAYER_FLOATS: int = 3 * (D_MODEL * D_MODEL) + (D_FF * D_FF)
    LAYER_BYTES: int = LAYER_FLOATS * 8

    def __init__(self, path: Path) -> None:
        self.path = path
        if self.path.exists():
            self.path.unlink()

    def append_layer(self, g_layer: Dict[str, np.ndarray]) -> None:
        with self.path.open("ab") as f:
            for site, width in self.SITE_SHAPES:
                arr = np.ascontiguousarray(g_layer[site], dtype="<f8")
                require(arr.shape == (width, width), f"Gram shape mismatch for {site}")
                f.write(arr.tobytes())

    def __len__(self) -> int:
        if not self.path.exists():
            return 0
        return int(self.path.stat().st_size // self.LAYER_BYTES)

    def __getitem__(self, layer: int) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        with self.path.open("rb") as f:
            f.seek(layer * self.LAYER_BYTES)
            for site, width in self.SITE_SHAPES:
                arr = np.fromfile(f, dtype="<f8", count=width * width).reshape(width, width)
                require(arr.size == width * width, f"Short Gram read at layer={layer} site={site}")
                out[site] = arr
        return out


def forward_fp32_and_capture_grams(
    reader: SafetensorsReader,
    norms: np.ndarray,
    embed: np.ndarray,
    ids: np.ndarray,
    gram_store_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Optional[DiskGramStore]]:
    seq_len = ids.shape[1]
    x = embed[ids.reshape(-1)].copy()
    grams: Optional[DiskGramStore] = DiskGramStore(gram_store_path) if gram_store_path is not None else None

    for l in range(N_LAYERS):
        g_layer: Dict[str, np.ndarray] = {}
        h_in = batch_rms_norm(x, norms[2 * l])
        if grams is not None:
            g_q = (h_in.T.astype(np.float64) @ h_in.astype(np.float64)) / float(len(h_in))
            g_layer["q"] = 0.5 * (g_q + g_q.T)

        q = h_in @ reader.proj_weight(l, "q").T
        k = h_in @ reader.proj_weight(l, "k").T
        v = h_in @ reader.proj_weight(l, "v").T
        a = batch_gqa_attention(q, k, v, seq_len)

        if grams is not None:
            g_o = (a.T.astype(np.float64) @ a.astype(np.float64)) / float(len(a))
            g_layer["o"] = 0.5 * (g_o + g_o.T)
        x = x + (a @ reader.proj_weight(l, "o").T)

        h_post = batch_rms_norm(x, norms[2 * l + 1])
        if grams is not None:
            g_g = (h_post.T.astype(np.float64) @ h_post.astype(np.float64)) / float(len(h_post))
            g_layer["gate"] = 0.5 * (g_g + g_g.T)

        gate = h_post @ reader.proj_weight(l, "gate").T
        with np.errstate(over="ignore"):
            silu = gate / (np.float32(1.0) + np.exp(-gate))
        mlp_act = silu * (h_post @ reader.proj_weight(l, "up").T)

        if grams is not None:
            g_d = (mlp_act.T.astype(np.float64) @ mlp_act.astype(np.float64)) / float(len(mlp_act))
            g_layer["down"] = 0.5 * (g_d + g_d.T)
        x = x + (mlp_act @ reader.proj_weight(l, "down").T)

        if grams is not None:
            grams.append_layer(g_layer)
            g_layer.clear()

    return batch_rms_norm(x, norms[2 * N_LAYERS]), grams


# ============================================================================ #
# Streaming 210-Projection Packager, Dequantizer & Teacher-Forced Evaluator    #
# ============================================================================ #

def pack_int2_ws_matrix(w: np.ndarray, legacy_int2ws_path: Optional[Path], file_offset: int) -> Tuple[bytes, int]:
    rows, cols = w.shape
    data_b = rows * (cols // 4)
    sc_b = rows * 4
    if legacy_int2ws_path is not None and legacy_int2ws_path.exists():
        with legacy_int2ws_path.open("rb") as f:
            f.seek(file_offset)
            q_part = np.fromfile(f, dtype=np.uint8, count=data_b).reshape(rows, cols // 4)
            s_part = np.fromfile(f, dtype="<f4", count=rows)
        # Legacy int2ws format stores scale * 32; our engine stores direct row scale `sc`
        true_sc = (s_part / np.float32(32.0)).astype(np.float32)
        packed = np.hstack([q_part, true_sc.view(np.uint8).reshape(rows, 4)]).tobytes()
        return packed, file_offset + data_b + sc_b
    rms = np.sqrt(np.mean(w.astype(np.float64) ** 2, axis=1))
    sc = np.maximum(rms * 0.8, 1e-12).astype(np.float32)
    t = (w / sc[:, None]).astype(np.float64)
    q = np.where(t < -2.0, 0, np.where(t < 0.0, 1, np.where(t <= 2.0, 2, 3))).astype(np.uint8)
    q4 = q.reshape(rows, cols // 4, 4)
    p = (q4[:, :, 0] | (q4[:, :, 1] << 2) | (q4[:, :, 2] << 4) | (q4[:, :, 3] << 6)).astype(np.uint8)
    return np.hstack([p, sc.view(np.uint8).reshape(rows, 4)]).tobytes(), 0


def quantize_all_210_projections(
    lib: ctypes.CDLL,
    reader: SafetensorsReader,
    arm_kind: str,
    fmt: int,
    out_bin_path: Path,
    grams_fit: Any,
    param_val: float = 0.0,
    legacy_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    total_linear_bytes = 0
    turn_chunks: List[np.ndarray] = []
    turn_mode = ZL_TURN_NONE
    aux_bytes_unfolded = 0
    aux_bytes_norm_folded = 0
    e8_blocks_verified = 0

    legacy_q2k = (legacy_cache_dir / "q2k.bin") if legacy_cache_dir is not None else None
    legacy_int2 = (legacy_cache_dir / "int2ws.bin") if legacy_cache_dir is not None else None
    legacy_off = 0

    with out_bin_path.open("wb") as fout:
        for l in range(N_LAYERS):
            cs_map: Dict[str, np.ndarray] = {}
            ldlq_map: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = {}
            g_fit_layer = grams_fit[l] if arm_kind in ("da_h8", "r128_ldlq") else None

            if arm_kind == "da_h8":
                turn_mode = ZL_TURN_DA_H8
                require(g_fit_layer is not None, "missing g_fit_layer")
                for site in ("q", "o", "gate", "down"):
                    cs = wishart_col_scales(np.diag(g_fit_layer[site]), a_ridge=param_val)
                    cs_map[site] = cs
                    inv_cs = (1.0 / cs).astype(np.float32)
                    turn_chunks.append(inv_cs)
                    aux_bytes_unfolded += inv_cs.nbytes
                    if site in ("o", "down"):
                        aux_bytes_norm_folded += inv_cs.nbytes
            elif arm_kind in ("r128_nearest", "r128_ldlq"):
                turn_mode = ZL_TURN_RHT128
                for site, width in (("q", D_MODEL), ("o", D_MODEL), ("gate", D_MODEL), ("down", D_FF)):
                    sgn = rht_signs(l, site, width)
                    turn_chunks.append(sgn)
                    if arm_kind == "r128_ldlq":
                        require(g_fit_layer is not None, "missing g_fit_layer")
                        g_raw = g_fit_layer[site].astype(np.float32)
                        g_rot = py_rht128_tail64_f32(py_rht128_tail64_f32(g_raw, sgn).T, sgn).T.astype(np.float64)
                        f_blk, l_dg = compute_8col_ldlq_factors(g_rot, rel_ridge=param_val)
                        ldlq_map[site] = (sgn, f_blk, l_dg)
                    else:
                        ldlq_map[site] = (sgn, None, None)

            for p in PROJS:
                rows, cols = SHAPES[p]
                stride = int(lib.zl_row_stride_bytes(fmt, cols))
                nbytes = rows * stride
                w = reader.proj_weight(l, p)

                if arm_kind == "int2_ws":
                    raw_b, legacy_off = pack_int2_ws_matrix(w, legacy_int2, legacy_off)
                    require(len(raw_b) == nbytes, "INT2_WS byte length mismatch")
                elif arm_kind == "q2_k" and legacy_q2k is not None and legacy_q2k.exists():
                    with legacy_q2k.open("rb") as fq:
                        fq.seek(legacy_off)
                        raw_b = fq.read(nbytes)
                    legacy_off += nbytes
                    require(len(raw_b) == nbytes, "legacy Q2_K short read")
                else:
                    out_buf = np.empty(nbytes, dtype=np.uint8)
                    u8_ptr = out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    if arm_kind == "q2_k":
                        w_c = np.ascontiguousarray(w, dtype=np.float32)
                        rc = lib.zl_quantize_q2k_ls(w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, u8_ptr)
                        require(rc == 0, "zl_quantize_q2k_ls failed")
                    elif arm_kind == "q4_k":
                        w_c = np.ascontiguousarray(w, dtype=np.float32)
                        rc = lib.zl_quantize_q4k_ls(w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, u8_ptr)
                        require(rc == 0, "zl_quantize_q4k_ls failed")
                    elif arm_kind == "da_h8":
                        cs = cs_map[SOURCES[p]].astype(np.float32)
                        w_rot = np.ascontiguousarray(py_fwht8_f32(np.float32(w * cs[None, :])), dtype=np.float32)
                        fn = lib.zl_quantize_sq2_e8y_direct if fmt == ZL_FMT_SQ2_E8Y else lib.zl_quantize_sq4_e8y_direct
                        rc = fn(w_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, u8_ptr)
                        require(rc == 0, "direct E8Y quantize failed")
                    elif arm_kind == "r128_nearest":
                        sgn, _, _ = ldlq_map[SOURCES[p]]
                        w_rot = np.ascontiguousarray(py_rht128_tail64_f32(w, sgn), dtype=np.float32)
                        fn = lib.zl_quantize_sq2_e8y_direct if fmt == ZL_FMT_SQ2_E8Y else lib.zl_quantize_sq4_e8y_direct
                        rc = fn(w_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, u8_ptr)
                        require(rc == 0, "RHT128 nearest E8Y quantize failed")
                    elif arm_kind == "r128_ldlq":
                        sgn, f_blk, l_dg = ldlq_map[SOURCES[p]]
                        require(f_blk is not None and l_dg is not None, "missing LDLQ factors")
                        w_rot = np.ascontiguousarray(py_rht128_tail64_f32(w, sgn), dtype=np.float32)
                        fn = lib.zl_quantize_sq2_e8y_ldlq if fmt == ZL_FMT_SQ2_E8Y else lib.zl_quantize_sq4_e8y_ldlq
                        rc = fn(
                            w_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            f_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            l_dg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            rows, cols, u8_ptr,
                        )
                        require(rc == 0, "RHT128 LDLQ E8Y quantize failed")
                    else:
                        raise ValueError(f"unknown arm_kind {arm_kind}")

                    if fmt in (ZL_FMT_SQ2_E8Y, ZL_FMT_SQ4_E8Y):
                        rc_p = lib.zl_verify_e8_parity(fmt, u8_ptr, rows, cols)
                        require(rc_p == 0, f"Gosset 2E_8 parity invariant failed at layer={l} proj={p}")
                        e8_blocks_verified += rows * ((cols + 255) // 256) * 32
                    raw_b = out_buf.tobytes()

                fout.write(raw_b)
                total_linear_bytes += len(raw_b)

    turn_arr = np.concatenate(turn_chunks).astype(np.float32) if turn_chunks else None
    return {
        "bin_path": out_bin_path,
        "fmt": fmt,
        "turn_mode": turn_mode,
        "turn_scales": turn_arr,
        "linear_bytes": total_linear_bytes,
        "aux_bytes": aux_bytes_unfolded,
        "aux_bytes_norm_folded": aux_bytes_norm_folded,
        "payload_sha256": file_sha256(out_bin_path),
        "e8_blocks_verified": e8_blocks_verified,
        "fit_seconds": round(time.monotonic() - t0, 3),
    }


def evaluate_packed_arm(
    lib: ctypes.CDLL,
    reader: SafetensorsReader,
    norms: np.ndarray,
    embed: np.ndarray,
    ids: np.ndarray,
    pack_meta: Dict[str, Any],
    grams_ood: Any = None,
    eval_q8k_ppl: bool = True,
) -> Dict[str, Any]:
    seq_len = ids.shape[1]
    x_fp = embed[ids.reshape(-1)].copy()
    x_q8 = embed[ids.reshape(-1)].copy() if eval_q8k_ppl else None

    fmt = pack_meta["fmt"]
    turn_mode = pack_meta["turn_mode"]
    ts = pack_meta["turn_scales"]
    turn_stride = 3 * D_MODEL + D_FF

    sum_w_err2 = 0.0
    sum_w_count = 0
    sum_ood_err = 0.0
    sum_ood_sig = 0.0

    with pack_meta["bin_path"].open("rb") as fbin:
        for l in range(N_LAYERS):
            g_ood_layer = grams_ood[l] if grams_ood is not None else None
            ts_base = l * turn_stride
            aux_map = {
                "q": ts[ts_base : ts_base + D_MODEL] if ts is not None else None,
                "o": ts[ts_base + D_MODEL : ts_base + 2 * D_MODEL] if ts is not None else None,
                "gate": ts[ts_base + 2 * D_MODEL : ts_base + 3 * D_MODEL] if ts is not None else None,
                "down": ts[ts_base + 3 * D_MODEL : ts_base + 3 * D_MODEL + D_FF] if ts is not None else None,
            }

            deq_rot_layer: Dict[str, np.ndarray] = {}
            deq_eff_layer: Dict[str, np.ndarray] = {}
            for p in PROJS:
                rows, cols = SHAPES[p]
                stride = int(lib.zl_row_stride_bytes(fmt, cols))
                raw_b = fbin.read(rows * stride)
                require(len(raw_b) == rows * stride, "short read in packed binary")
                cbuf = ctypes.create_string_buffer(raw_b, len(raw_b))
                w_hat_rot = np.empty((rows, cols), dtype=np.float32)
                rc = lib.zl_dequantize_matrix(
                    fmt,
                    ctypes.cast(cbuf, ctypes.POINTER(ctypes.c_uint8)),
                    rows, cols,
                    w_hat_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                require(rc == 0, "zl_dequantize_matrix failed")
                deq_rot_layer[p] = w_hat_rot

                aux_v = aux_map[SOURCES[p]]
                if turn_mode == ZL_TURN_NONE:
                    w_eff = w_hat_rot
                elif turn_mode == ZL_TURN_DA_H8:
                    require(aux_v is not None, "missing D_a^-1")
                    w_eff = np.float32(py_fwht8_f32(w_hat_rot) * aux_v[None, :])
                elif turn_mode == ZL_TURN_RHT128:
                    w_eff = py_rht128_tail64_f32(w_hat_rot, aux_v, inverse=True)
                else:
                    raise ValueError(f"invalid turn_mode {turn_mode}")
                deq_eff_layer[p] = w_eff

                if g_ood_layer is not None:
                    w_orig = reader.proj_weight(l, p).astype(np.float64)
                    dw = w_orig - w_eff.astype(np.float64)
                    sum_w_err2 += float(np.sum(dw * dw))
                    sum_w_count += int(dw.size)
                    g_eval = g_ood_layer[SOURCES[p]]
                    sum_ood_err += float(np.sum((dw @ g_eval) * dw))
                    sum_ood_sig += float(np.sum((w_orig @ g_eval) * w_orig))

            # 1. FP32-activation forward step
            h_in = batch_rms_norm(x_fp, norms[2 * l])
            a_fp = batch_gqa_attention(
                h_in @ deq_eff_layer["q"].T,
                h_in @ deq_eff_layer["k"].T,
                h_in @ deq_eff_layer["v"].T,
                seq_len,
            )
            x_fp = x_fp + (a_fp @ deq_eff_layer["o"].T)
            h_post = batch_rms_norm(x_fp, norms[2 * l + 1])
            g_fp = h_post @ deq_eff_layer["gate"].T
            with np.errstate(over="ignore"):
                g_fp = g_fp / (np.float32(1.0) + np.exp(-g_fp))
            m_fp = g_fp * (h_post @ deq_eff_layer["up"].T)
            x_fp = x_fp + (m_fp @ deq_eff_layer["down"].T)

            # 2. Native Q8_K-activation forward step (exact turned + 256-block Q8_K activations)
            if x_q8 is not None:
                def apply_q8_turn(u: np.ndarray, site: str) -> np.ndarray:
                    av = aux_map[site]
                    if turn_mode == ZL_TURN_NONE:
                        u_rot = u
                    elif turn_mode == ZL_TURN_DA_H8:
                        u_rot = py_fwht8_f32(np.float32(u * av[None, :]))
                    else:
                        u_rot = py_rht128_tail64_f32(u, av, inverse=False)
                    return simulate_q8k_batch_activations(u_rot)

                h_in_q = batch_rms_norm(x_q8, norms[2 * l])
                u_qkv = apply_q8_turn(h_in_q, "q")
                a_q8 = batch_gqa_attention(
                    u_qkv @ deq_rot_layer["q"].T,
                    u_qkv @ deq_rot_layer["k"].T,
                    u_qkv @ deq_rot_layer["v"].T,
                    seq_len,
                )
                u_o = apply_q8_turn(a_q8, "o")
                x_q8 = x_q8 + (u_o @ deq_rot_layer["o"].T)

                h_post_q = batch_rms_norm(x_q8, norms[2 * l + 1])
                u_gu = apply_q8_turn(h_post_q, "gate")
                g_q8 = u_gu @ deq_rot_layer["gate"].T
                with np.errstate(over="ignore"):
                    g_q8 = g_q8 / (np.float32(1.0) + np.exp(-g_q8))
                m_q8 = g_q8 * (u_gu @ deq_rot_layer["up"].T)
                u_d = apply_q8_turn(m_q8, "down")
                x_q8 = x_q8 + (u_d @ deq_rot_layer["down"].T)

    fp_score = score_teacher_forced(batch_rms_norm(x_fp, norms[2 * N_LAYERS]), ids, embed)
    out: Dict[str, Any] = {
        "linear_bytes": pack_meta["linear_bytes"],
        "aux_bytes": pack_meta["aux_bytes"],
        "aux_bytes_norm_folded": pack_meta["aux_bytes_norm_folded"],
        "linear_bpw": round((pack_meta["linear_bytes"] * 8.0) / 106168320.0, 6),
        "superblock_bpw": round((pack_meta["linear_bytes"] * 8.0) / 132710400.0, 6),
        "payload_sha256": pack_meta["payload_sha256"],
        "e8_blocks_verified": pack_meta["e8_blocks_verified"],
        "fp32_act_ppl": fp_score["ppl"],
        "fp32_act_nll": fp_score["nll"],
        "fp32_act_token_loss_sha256": fp_score["token_loss_sha256"],
        "seq_nll": fp_score["seq_nll"],
    }
    if x_q8 is not None:
        q8_score = score_teacher_forced(batch_rms_norm(x_q8, norms[2 * N_LAYERS]), ids, embed)
        out["q8k_act_ppl"] = q8_score["ppl"]
        out["q8k_act_nll"] = q8_score["nll"]
        out["q8k_act_token_loss_sha256"] = q8_score["token_loss_sha256"]
    if grams_ood is not None and sum_w_count > 0:
        out["f_mse"] = round(sum_w_err2 / float(sum_w_count), 9)
        out["ood_mse_per_proj"] = round(sum_ood_err / 210.0, 8)
        out["ood_rel_err"] = round(sum_ood_err / max(sum_ood_sig, 1e-30), 8)
    return out


# ============================================================================ #
# Real 30-Layer Multi-Token 0-ULP Trace Parity & 1T/4T/8T Decode Benchmark     #
# ============================================================================ #

class LoadedC11Model:
    def __init__(
        self,
        lib: ctypes.CDLL,
        pack_meta: Dict[str, Any],
        embed: np.ndarray,
        norms: np.ndarray,
        trig: np.ndarray,
        max_seq: int,
    ) -> None:
        self.raw_blob = np.fromfile(pack_meta["bin_path"], dtype=np.uint8)
        self.descs = (ZLMatrixDesc * (N_LAYERS * 7))()
        self.lib = lib
        self.fmt = pack_meta["fmt"]

        fmt = self.fmt
        off = 0
        base_addr = self.raw_blob.ctypes.data
        for l in range(N_LAYERS):
            for j, p in enumerate(PROJS):
                rows, cols = SHAPES[p]
                stride = int(lib.zl_row_stride_bytes(fmt, cols))
                nb_bytes = rows * stride
                self.descs[7 * l + j] = ZLMatrixDesc(
                    rows, cols, fmt,
                    ctypes.c_size_t(stride),
                    ctypes.c_void_p(base_addr + off),
                )
                off += nb_bytes
        require(off == len(self.raw_blob), "loaded binary size mismatch")

        self.ts = pack_meta["turn_scales"]
        ts_ptr = self.ts.ctypes.data_as(ctypes.c_void_p) if self.ts is not None else ctypes.c_void_p(0)
        self.c_model = ZLTransformerModel(
            N_LAYERS, D_MODEL, D_KV, D_FF, VOCAB_SIZE, max_seq, HEAD_DIM,
            pack_meta["turn_mode"],
            embed.ctypes.data_as(ctypes.c_void_p),
            norms.ctypes.data_as(ctypes.c_void_p),
            trig.ctypes.data_as(ctypes.c_void_p),
            self.descs,
            ts_ptr,
        )
        self.turn_mode = pack_meta["turn_mode"]

    def build_py_layers(self) -> List[Dict[str, Tuple[int, bytes, int, int]]]:
        py_layers: List[Dict[str, Tuple[int, bytes, int, int]]] = []
        off = 0
        for _ in range(N_LAYERS):
            lw_py = {}
            for p in PROJS:
                rows, cols = SHAPES[p]
                stride = int(self.lib.zl_row_stride_bytes(self.fmt, cols))
                nb_bytes = rows * stride
                lw_py[p] = (self.fmt, self.raw_blob[off : off + nb_bytes].tobytes(), rows, cols)
                off += nb_bytes
            py_layers.append(lw_py)
        return py_layers


def run_c11_real_generate(
    lib: ctypes.CDLL,
    loaded: LoadedC11Model,
    prompt: np.ndarray,
    steps: int,
    max_seq: int,
    nth: int,
    kv_buf: np.ndarray,
    logits_buf: np.ndarray,
    ids_buf: np.ndarray,
    times_buf: np.ndarray,
) -> None:
    rc = lib.zl_transformer_generate(
        ctypes.byref(loaded.c_model),
        prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(prompt),
        steps,
        nth,
        1,
        kv_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ids_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        times_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    require(rc == 0, f"real SmolLM2 C11 generate failed rc={rc} nth={nth}")


def summarize_tok_s(ns_per_tok: np.ndarray) -> Dict[str, float]:
    ms = ns_per_tok / 1e6
    tok_s = 1000.0 / ms
    q25, med, q75 = np.percentile(tok_s, [25, 50, 75])
    return {
        "median_tok_s": round(float(med), 2),
        "iqr_tok_s": round(float(q75 - q25), 2),
        "median_ms_per_tok": round(float(np.median(ms)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end SmolLM2-135M Zero-LUT E8 evaluator & 1T/4T/8T benchmark.")
    ap.add_argument("--cache-dir", type=str, required=True, help="Directory with model.safetensors, cal.npy, eval.npy")
    ap.add_argument("--work-dir", type=str, required=True, help="Scratch directory for packed binaries")
    ap.add_argument("--out-json", type=str, default=str(HERE / "results_smollm2_135m_zero_lut_e8.json"))
    ap.add_argument("--bench-rounds", type=int, default=7)
    ap.add_argument("--bench-tokens", type=int, default=16)
    args = ap.parse_args()

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", 'CPU-only protocol requires CUDA_VISIBLE_DEVICES=""')

    cache_dir = Path(args.cache_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    cal_ids = np.load(cache_dir / "cal.npy")
    eval_ids = np.load(cache_dir / "eval.npy")
    cal_sha = hashlib.sha256(cal_ids.astype("<u4").tobytes()).hexdigest()
    eval_sha = hashlib.sha256(eval_ids.astype("<u4").tobytes()).hexdigest()
    require(cal_ids.shape == (32, 128) and cal_sha == EXPECTED_CAL_TOK_SHA, "cal.npy hash mismatch")
    require(eval_ids.shape == (32, 128) and eval_sha == EXPECTED_EVAL_TOK_SHA, "eval.npy hash mismatch")

    # Strict disjoint calibration split: cal_fit = cal[:24] (3,072 tok), cal_val = cal[24:] (1,024 tok)
    cal_fit_ids = cal_ids[:24].copy()
    cal_val_ids = cal_ids[24:].copy()

    reader = SafetensorsReader(cache_dir / "model.safetensors")
    embed = reader.load_bf16_as_f32("model.embed_tokens.weight")
    norms = np.stack(
        [
            reader.load_bf16_as_f32(f"model.layers.{l}.{nm}.weight")
            for l in range(N_LAYERS)
            for nm in ("input_layernorm", "post_attention_layernorm")
        ]
        + [reader.load_bf16_as_f32("model.norm.weight")]
    )

    with tempfile.TemporaryDirectory(prefix="zl_e8_build_") as td:
        lib = build_c11_shared_lib(Path(td) / "libzero_lut_e8.so", sanitize=False)
        has_avx512 = int(lib.zl_has_avx512_vnni())
        print(f"[Init] AVX-512 VNNI active={has_avx512}, RSS={peak_rss_kib()} KiB", flush=True)

        # Step 1: Capture 120 input Grams ONLY on cal_fit (24x128) & evaluate FP32 on cal_val (8x128)
        _, grams_fit = forward_fp32_and_capture_grams(
            reader, norms, embed, cal_fit_ids, gram_store_path=work_dir / "grams_fit.f64"
        )
        require(grams_fit is not None and len(grams_fit) == N_LAYERS, "failed to capture cal_fit Grams")
        h_val_fp32, _ = forward_fp32_and_capture_grams(reader, norms, embed, cal_val_ids, gram_store_path=None)
        val_fp32 = score_teacher_forced(h_val_fp32, cal_val_ids, embed)
        print(f"[Val 8x128] FP32 PPL = {val_fp32['ppl']}", flush=True)

        # Step 2: Disjoint validation check on cal_val (8x128) — ZERO eval.npy access!
        validation_sweep: Dict[str, Any] = {"fp32_val_ppl": val_fp32["ppl"], "da_h8_check": {}, "r128_ldlq_ridge_check": {}}

        for a_val in (0.0, 0.015):
            pm2 = quantize_all_210_projections(
                lib, reader, "da_h8", ZL_FMT_SQ2_E8Y, work_dir / f"val_sq2_da_{a_val}.bin", grams_fit, param_val=a_val
            )
            ev2 = evaluate_packed_arm(lib, reader, norms, embed, cal_val_ids, pm2, eval_q8k_ppl=False)
            pm4 = quantize_all_210_projections(
                lib, reader, "da_h8", ZL_FMT_SQ4_E8Y, work_dir / f"val_sq4_da_{a_val}.bin", grams_fit, param_val=a_val
            )
            ev4 = evaluate_packed_arm(lib, reader, norms, embed, cal_val_ids, pm4, eval_q8k_ppl=False)
            validation_sweep["da_h8_check"][str(a_val)] = {
                "sq2_e8y_val_ppl": ev2["fp32_act_ppl"],
                "sq4_e8y_val_ppl": ev4["fp32_act_ppl"],
            }
            pm2["bin_path"].unlink(missing_ok=True)
            pm4["bin_path"].unlink(missing_ok=True)
            print(f"[Val DA_H8 a={a_val}] SQ2={ev2['fp32_act_ppl']} | SQ4={ev4['fp32_act_ppl']}", flush=True)

        best_ldlq_sq2 = (1e30, 0.001)
        best_ldlq_sq4 = (1e30, 0.001)
        for lam in (1e-4, 1e-3, 0.015):
            pm2 = quantize_all_210_projections(
                lib, reader, "r128_ldlq", ZL_FMT_SQ2_E8Y, work_dir / f"val_sq2_ldlq_{lam}.bin", grams_fit, param_val=lam
            )
            ev2 = evaluate_packed_arm(lib, reader, norms, embed, cal_val_ids, pm2, eval_q8k_ppl=False)
            pm4 = quantize_all_210_projections(
                lib, reader, "r128_ldlq", ZL_FMT_SQ4_E8Y, work_dir / f"val_sq4_ldlq_{lam}.bin", grams_fit, param_val=lam
            )
            ev4 = evaluate_packed_arm(lib, reader, norms, embed, cal_val_ids, pm4, eval_q8k_ppl=False)
            validation_sweep["r128_ldlq_ridge_check"][str(lam)] = {
                "sq2_e8y_val_ppl": ev2["fp32_act_ppl"],
                "sq4_e8y_val_ppl": ev4["fp32_act_ppl"],
            }
            if ev2["fp32_act_ppl"] < best_ldlq_sq2[0]:
                best_ldlq_sq2 = (ev2["fp32_act_ppl"], lam)
            if ev4["fp32_act_ppl"] < best_ldlq_sq4[0]:
                best_ldlq_sq4 = (ev4["fp32_act_ppl"], lam)
            pm2["bin_path"].unlink(missing_ok=True)
            pm4["bin_path"].unlink(missing_ok=True)
            print(f"[Val R128+LDLQ lam={lam}] SQ2={ev2['fp32_act_ppl']} | SQ4={ev4['fp32_act_ppl']}", flush=True)

        lam_sq2_locked = best_ldlq_sq2[1]
        lam_sq4_locked = best_ldlq_sq4[1]
        validation_sweep["locked_ldlq_rel_ridge_sq2"] = lam_sq2_locked
        validation_sweep["locked_ldlq_rel_ridge_sq4"] = lam_sq4_locked

        # Step 3: Freeze and quantize all pre-registered arms using cal_fit ONLY
        prereg_specs = [
            ("int2_ws", "int2_ws", ZL_FMT_INT2_WS, 0.0),
            ("q2_k", "q2_k", ZL_FMT_Q2_K, 0.0),
            ("sq2_e8y_da_h8", "da_h8", ZL_FMT_SQ2_E8Y, 0.015),
            ("sq2_e8y_r128_nearest", "r128_nearest", ZL_FMT_SQ2_E8Y, 0.0),
            ("sq2_e8y_r128_ldlq", "r128_ldlq", ZL_FMT_SQ2_E8Y, lam_sq2_locked),
            ("q4_k", "q4_k", ZL_FMT_Q4_K, 0.0),
            ("sq4_e8y_da_h8", "da_h8", ZL_FMT_SQ4_E8Y, 0.015),
            ("sq4_e8y_r128_nearest", "r128_nearest", ZL_FMT_SQ4_E8Y, 0.0),
            ("sq4_e8y_r128_ldlq", "r128_ldlq", ZL_FMT_SQ4_E8Y, lam_sq4_locked),
        ]
        packed_arms: Dict[str, Dict[str, Any]] = {}
        for arm_name, kind, fmt, pval in prereg_specs:
            pm = quantize_all_210_projections(
                lib, reader, kind, fmt, work_dir / f"{arm_name}.bin",
                grams_fit, param_val=pval, legacy_cache_dir=cache_dir,
            )
            packed_arms[arm_name] = pm
            print(f"[Packed {arm_name}] {pm['linear_bytes']} B in {pm['fit_seconds']}s (sha256={pm['payload_sha256'][:12]})", flush=True)

        if grams_fit is not None and grams_fit.path.exists():
            grams_fit.path.unlink()
        del grams_fit
        gc.collect()

        # Step 4: Single Locked Held-Out Evaluation on eval.npy (32 x 128)
        h_eval_fp32, grams_eval = forward_fp32_and_capture_grams(
            reader, norms, embed, eval_ids, gram_store_path=work_dir / "grams_eval.f64"
        )
        fp32_eval = score_teacher_forced(h_eval_fp32, eval_ids, embed)
        require(abs(fp32_eval["ppl_exact"] - 37.896822158) < 1e-4, f"FP32 PPL drift: {fp32_eval['ppl_exact']}")
        print(f"[Held-Out Eval 32x128] FP32 PPL = {fp32_eval['ppl']}", flush=True)

        heldout_results: Dict[str, Any] = {
            "fp32": {
                "linear_bytes": 424673280,
                "aux_bytes": 0,
                "linear_bpw": 32.0,
                "fp32_act_ppl": fp32_eval["ppl"],
                "fp32_act_nll": fp32_eval["nll"],
                "f_mse": 0.0,
                "ood_mse_per_proj": 0.0,
                "ood_rel_err": 0.0,
            }
        }
        seq_nll_by_arm: Dict[str, List[float]] = {"fp32": fp32_eval["seq_nll"]}

        for arm_name, pm in packed_arms.items():
            ev = evaluate_packed_arm(lib, reader, norms, embed, eval_ids, pm, grams_ood=grams_eval, eval_q8k_ppl=True)
            seq_nll_by_arm[arm_name] = ev.pop("seq_nll")
            heldout_results[arm_name] = ev
            print(
                f"[Held-Out {arm_name}] FP32-act PPL={ev['fp32_act_ppl']} | Q8K-act PPL={ev['q8k_act_ppl']} "
                f"| OOD-rel={ev['ood_rel_err']} | RSS={peak_rss_kib()} KiB",
                flush=True,
            )

        if grams_eval is not None and grams_eval.path.exists():
            grams_eval.path.unlink()
        del grams_eval, h_eval_fp32
        gc.collect()

        # Paired 32-window win counts
        def win_count(arm_a: str, arm_b: str) -> int:
            na = np.array(seq_nll_by_arm[arm_a])
            nb = np.array(seq_nll_by_arm[arm_b])
            return int(np.sum(na < nb))

        paired_wins = {
            "sq2_e8y_da_h8_beats_q2_k_out_of_32": win_count("sq2_e8y_da_h8", "q2_k"),
            "sq2_e8y_r128_ldlq_beats_q2_k_out_of_32": win_count("sq2_e8y_r128_ldlq", "q2_k"),
            "sq2_e8y_r128_ldlq_beats_sq2_nearest_out_of_32": win_count("sq2_e8y_r128_ldlq", "sq2_e8y_r128_nearest"),
            "sq4_e8y_da_h8_beats_q4_k_out_of_32": win_count("sq4_e8y_da_h8", "q4_k"),
            "sq4_e8y_r128_ldlq_beats_q4_k_out_of_32": win_count("sq4_e8y_r128_ldlq", "q4_k"),
            "sq4_e8y_r128_ldlq_beats_sq4_nearest_out_of_32": win_count("sq4_e8y_r128_ldlq", "sq4_e8y_r128_nearest"),
        }

        # Step 5: Real 30-Layer Multi-Token 0-ULP C11 vs Independent Python Parity + Interleaved 1T/4T/8T Benchmark!
        max_seq_bench = 32
        theta = np.outer(np.arange(max_seq_bench, dtype=np.float64), 100000.0 ** (-np.arange(32, dtype=np.float64) / 32.0))
        trig = np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float32)
        prompt = eval_ids[0, :2].astype(np.int32).copy()

        bench_arms = [
            "int2_ws",
            "q2_k",
            "sq2_e8y_da_h8",
            "sq2_e8y_r128_ldlq",
            "q4_k",
            "sq4_e8y_da_h8",
            "sq4_e8y_r128_ldlq",
        ]
        loaded_models = {
            m: LoadedC11Model(lib, packed_arms[m], embed, norms, trig, max_seq_bench)
            for m in bench_arms
        }

        # 5a. 4-token (2 prompt + 2 generated) 0-ULP C11 1T/4T/8T vs Python reference oracle
        parity_steps = 4
        real_trace_parity: Dict[str, Any] = {}
        kv_p = np.zeros((N_LAYERS, 2, max_seq_bench, D_KV), dtype=np.float32)
        lg_p = np.zeros((parity_steps, VOCAB_SIZE), dtype=np.float32)
        id_p = np.zeros(parity_steps, dtype=np.int32)
        tm_p = np.zeros((parity_steps, 2), dtype=np.uint64)

        for m in bench_arms:
            lm = loaded_models[m]
            py_layers_tmp = lm.build_py_layers()
            py_lg, py_id = py_transformer_reference_decode(
                n_layers=N_LAYERS,
                d_model=D_MODEL,
                d_kv=D_KV,
                d_ff=D_FF,
                head_dim=HEAD_DIM,
                turn_mode=lm.turn_mode,
                embed_table=embed,
                norms=norms,
                rope_trig=trig,
                layer_weights=py_layers_tmp,
                turn_scales=lm.ts,
                prompt_ids=prompt,
                total_steps=parity_steps,
            )
            del py_layers_tmp
            gc.collect()
            ulps_t = {}
            for nth in (1, 4, 8):
                run_c11_real_generate(lib, lm, prompt, parity_steps, max_seq_bench, nth, kv_p, lg_p, id_p, tm_p)
                u = max_ulp_f32(lg_p, py_lg)
                require(u == 0, f"Real 30-layer SmolLM2 ULP mismatch on {m} {nth}T: {u}")
                require(bool(np.array_equal(id_p, py_id)), f"Real 30-layer greedy token mismatch on {m} {nth}T")
                ulps_t[f"max_ulp_{nth}t"] = u
            real_trace_parity[m] = {
                "steps": parity_steps,
                "logits_compared_per_thread": int(py_lg.size),
                "logits_sha256": hashlib.sha256(py_lg.tobytes()).hexdigest(),
                "greedy_token_ids": py_id.tolist(),
                **ulps_t,
            }
            print(f"[0-ULP Real 30L Parity] {m}: 1T/4T/8T max_ulp=0 across {py_lg.size} logits!", flush=True)

        # 5b. Interleaved randomized 1T / 4T / 8T full-transformer decode benchmark
        gen_tokens = args.bench_tokens
        total_steps = len(prompt) + gen_tokens
        require(total_steps <= max_seq_bench, "bench-tokens exceeds max_seq_bench")

        kv_b = np.zeros((N_LAYERS, 2, max_seq_bench, D_KV), dtype=np.float32)
        lg_b = np.zeros((total_steps, VOCAB_SIZE), dtype=np.float32)
        id_b = np.zeros(total_steps, dtype=np.int32)
        tm_b = np.zeros((total_steps, 2), dtype=np.uint64)

        gold_1t: Dict[str, Tuple[str, List[int]]] = {}
        for m in bench_arms:
            run_c11_real_generate(lib, loaded_models[m], prompt, total_steps, max_seq_bench, 1, kv_b, lg_b, id_b, tm_b)
            gold_1t[m] = (hashlib.sha256(lg_b.tobytes()).hexdigest(), id_b.tolist())

        rng_sched = np.random.Generator(np.random.PCG64(20261211))
        schedule = [(m, nth) for m in bench_arms for nth in (1, 4, 8)]
        raw_timings: Dict[str, Dict[int, List[Tuple[float, float]]]] = {
            m: {1: [], 4: [], 8: []} for m in bench_arms
        }

        for rnd in range(-1, args.bench_rounds):
            perm = rng_sched.permutation(len(schedule))
            for idx in perm:
                m, nth = schedule[int(idx)]
                run_c11_real_generate(lib, loaded_models[m], prompt, total_steps, max_seq_bench, nth, kv_b, lg_b, id_b, tm_b)
                require(
                    hashlib.sha256(lg_b.tobytes()).hexdigest() == gold_1t[m][0] and id_b.tolist() == gold_1t[m][1],
                    f"Non-deterministic decode replay during benchmark: {m} {nth}T round={rnd}",
                )
                if rnd >= 0:
                    gen_slice = tm_b[len(prompt) :]
                    lin_ns_per_tok = float(np.sum(gen_slice[:, 0])) / float(gen_tokens)
                    full_ns_per_tok = float(np.sum(gen_slice[:, 1])) / float(gen_tokens)
                    raw_timings[m][nth].append((lin_ns_per_tok, full_ns_per_tok))
            print(f"[Bench Round {rnd + 1}/{args.bench_rounds}] RSS={peak_rss_kib()} KiB", flush=True)

        throughput_summary: Dict[str, Any] = {}
        for m in bench_arms:
            t_dict = {}
            for nth in (1, 4, 8):
                arr = np.array(raw_timings[m][nth], dtype=np.float64)
                t_dict[f"{nth}T"] = {
                    "linear": summarize_tok_s(arr[:, 0]),
                    "full_transformer": summarize_tok_s(arr[:, 1]),
                }
            throughput_summary[m] = {
                "decode_logits_sha256": gold_1t[m][0],
                "greedy_ids": gold_1t[m][1],
                "threads": t_dict,
            }
            print(
                f"[Throughput {m}] Full 1T={t_dict['1T']['full_transformer']['median_tok_s']} "
                f"4T={t_dict['4T']['full_transformer']['median_tok_s']} "
                f"8T={t_dict['8T']['full_transformer']['median_tok_s']} tok/s | "
                f"Linear 1T={t_dict['1T']['linear']['median_tok_s']} "
                f"4T={t_dict['4T']['linear']['median_tok_s']} "
                f"8T={t_dict['8T']['linear']['median_tok_s']} tok/s",
                flush=True,
            )

        out_payload = {
            "status": "PASS",
            "model": "HuggingFaceTB/SmolLM2-135M",
            "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
            "checkpoint_sha256": EXPECTED_WEIGHTS_SHA,
            "projections_quantized": 210,
            "avx512_vnni_active": bool(has_avx512),
            "token_hashes": {
                "cal": cal_sha,
                "eval": eval_sha,
            },
            "disjoint_calibration_validation_protocol": {
                "cal_fit_windows": "cal[0:24] (24x128 = 3,072 tokens)",
                "cal_val_windows": "cal[24:32] (8x128 = 1,024 tokens, 1,016 NLL targets)",
                "heldout_eval_windows": "eval[0:32] (32x128 = 4,096 tokens, 4,064 NLL targets, evaluated once)",
                "validation_results": validation_sweep,
            },
            "heldout_eval_32x128": heldout_results,
            "paired_32window_win_counts": paired_wins,
            "c11_vs_python_real_30layer_trace_parity": real_trace_parity,
            "decode_throughput_benchmark": {
                "prompt_tokens": prompt.tolist(),
                "generated_decode_tokens_per_trial": gen_tokens,
                "warmup_rounds": 1,
                "measured_interleaved_rounds": args.bench_rounds,
                "arms": throughput_summary,
            },
            "peak_rss_kib": peak_rss_kib(),
        }

        out_path = Path(args.out_json)
        out_txt = json.dumps(out_payload, indent=2, sort_keys=True) + "\n"
        out_path.write_text(out_txt, encoding="utf-8")
        print(f"[Saved] {out_path} (sha256={file_sha256(out_path)})", flush=True)


if __name__ == "__main__":
    main()
