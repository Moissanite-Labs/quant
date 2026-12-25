"""Standalone Offline Verification, ASan+UBSan Harness, 0-ULP Multi-Token Parity,
and 22-Mutant R5 Suite for Zero-LUT Register-Direct E8 (SQ2_E8Y / SQ4_E8Y).

Byte-identical deterministic JSON output across:
  python3 -I -B verify_smollm2_zero_lut_e8.py
  python3 -I -O -B verify_smollm2_zero_lut_e8.py
  python3 -I -B -W error verify_smollm2_zero_lut_e8.py
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def pack_int2_ws_ref(w: np.ndarray) -> bytes:
    rows, cols = w.shape
    require(cols % 4 == 0, "INT2_WS cols % 4 != 0")
    rms = np.sqrt(np.mean(w.astype(np.float64) ** 2, axis=1))
    sc = np.maximum(rms * 0.8, 1e-12).astype(np.float32)
    t = (w / sc[:, None]).astype(np.float64)
    q = np.where(t < -2.0, 0, np.where(t < 0.0, 1, np.where(t <= 2.0, 2, 3))).astype(np.uint8)
    q4 = q.reshape(rows, cols // 4, 4)
    packed = (q4[:, :, 0] | (q4[:, :, 1] << 2) | (q4[:, :, 2] << 4) | (q4[:, :, 3] << 6)).astype(np.uint8)
    sc_bytes = sc.view(np.uint8).reshape(rows, 4)
    return np.hstack([packed, sc_bytes]).tobytes()


def run_c11_asan_ubsan_executable(tmpdir: Path) -> bool:
    c_src = HERE / "zero_lut_e8_engine.c"
    harness = tmpdir / "asan_test.c"
    exe = tmpdir / "asan_test"
    harness.write_text(
        '#include "zero_lut_e8_engine.h"\n'
        '#include <math.h>\n'
        '#include <stdlib.h>\n'
        '#include <string.h>\n'
        'int main(void) {\n'
        '    const int D = 64, KV = 64, M = 128, V = 256, T = 8, HD = 64;\n'
        '    float *emb = (float *)calloc((size_t)(V * D), sizeof(float));\n'
        '    float *nrm = (float *)calloc((size_t)(3 * D), sizeof(float));\n'
        '    float *trg = (float *)calloc((size_t)(T * HD), sizeof(float));\n'
        '    float *w_d = (float *)calloc((size_t)(M * D), sizeof(float));\n'
        '    float *w_m = (float *)calloc((size_t)(D * M), sizeof(float));\n'
        '    if (!emb || !nrm || !trg || !w_d || !w_m) return 1;\n'
        '    for (int i = 0; i < V * D; ++i) emb[i] = 0.02f * (float)((i % 19) - 9);\n'
        '    for (int i = 0; i < 3 * D; ++i) nrm[i] = 1.0f;\n'
        '    for (int t = 0; t < T; ++t) for (int j = 0; j < HD / 2; ++j) { trg[t*HD + j] = 1.0f; trg[t*HD + HD/2 + j] = 0.0f; }\n'
        '    for (int i = 0; i < M * D; ++i) w_d[i] = 0.03f * (float)((i % 23) - 11);\n'
        '    for (int i = 0; i < D * M; ++i) w_m[i] = 0.03f * (float)((i % 17) - 8);\n'
        '    uint8_t *b_sq2_d = (uint8_t *)malloc((size_t)M * zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D));\n'
        '    uint8_t *b_sq2_m = (uint8_t *)malloc((size_t)D * zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, M));\n'
        '    uint8_t *b_sq4_d = (uint8_t *)malloc((size_t)M * zl_row_stride_bytes(ZL_FMT_SQ4_E8Y, D));\n'
        '    uint8_t *b_q2_d  = (uint8_t *)malloc((size_t)M * zl_row_stride_bytes(ZL_FMT_Q2_K, D));\n'
        '    uint8_t *b_q4_d  = (uint8_t *)malloc((size_t)M * zl_row_stride_bytes(ZL_FMT_Q4_K, D));\n'
        '    if (zl_quantize_sq2_e8y_direct(w_d, M, D, b_sq2_d) != 0) return 2;\n'
        '    if (zl_quantize_sq2_e8y_direct(w_m, D, M, b_sq2_m) != 0) return 3;\n'
        '    if (zl_quantize_sq4_e8y_direct(w_d, M, D, b_sq4_d) != 0) return 4;\n'
        '    if (zl_quantize_q2k_ls(w_d, M, D, b_q2_d) != 0) return 5;\n'
        '    if (zl_quantize_q4k_ls(w_d, M, D, b_q4_d) != 0) return 6;\n'
        '    if (zl_verify_e8_parity(ZL_FMT_SQ2_E8Y, b_sq2_d, M, D) != 0) return 7;\n'
        '    if (zl_verify_e8_parity(ZL_FMT_SQ4_E8Y, b_sq4_d, M, D) != 0) return 8;\n'
        '    zl_matrix_desc descs[7] = {\n'
        '        {D, D, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D), b_sq2_d},\n'
        '        {KV, D, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D), b_sq2_d},\n'
        '        {KV, D, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D), b_sq2_d},\n'
        '        {D, D, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D), b_sq2_d},\n'
        '        {M, D, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D), b_sq2_d},\n'
        '        {M, D, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, D), b_sq2_d},\n'
        '        {D, M, ZL_FMT_SQ2_E8Y, zl_row_stride_bytes(ZL_FMT_SQ2_E8Y, M), b_sq2_m}\n'
        '    };\n'
        '    zl_transformer_model mdl = {1, D, KV, M, V, T, HD, ZL_TURN_NONE, emb, nrm, trg, descs, NULL};\n'
        '    int32_t prompt[2] = {3, 7}, next_ids[3] = {0};\n'
        '    float *kv = (float *)calloc((size_t)(2 * T * KV), sizeof(float));\n'
        '    float *lg = (float *)calloc((size_t)(3 * V), sizeof(float));\n'
        '    uint64_t tns[6] = {0};\n'
        '    if (zl_transformer_generate(&mdl, prompt, 2, 3, 4, 1, kv, lg, next_ids, tns) != 0) return 9;\n'
        '    free(kv); free(lg); free(b_sq2_d); free(b_sq2_m); free(b_sq4_d); free(b_q2_d); free(b_q4_d);\n'
        '    free(emb); free(nrm); free(trg); free(w_d); free(w_m);\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    cmd = [
        "gcc", "-std=c11", "-O2", "-march=native", "-ffp-contract=off",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(HERE),
        str(harness), str(c_src), "-o", str(exe), "-lm",
    ]
    r_c = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r_c.returncode != 0:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        r_c = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        require(r_c.returncode == 0, f"ASan+UBSan compile failed: {r_c.stderr}")
    r_x = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    require(r_x.returncode == 0, f"ASan+UBSan run failed (rc={r_x.returncode}): {r_x.stderr}")
    return True


def build_synthetic_smollm2_fixture(lib: ctypes.CDLL) -> Dict[str, Any]:
    """2-layer GQA 3:1 fixture exercising non-256 superblock tails & H128+H64 tails (D=192, KV=64, M=320, HD=64, V=256)."""
    rng = np.random.Generator(np.random.PCG64(20261211))
    n_layers, d_model, d_kv, d_ff, vocab_size, max_seq, head_dim = 2, 192, 64, 320, 256, 16, 64
    shapes = {
        "q": (d_model, d_model),
        "k": (d_kv, d_model),
        "v": (d_kv, d_model),
        "o": (d_model, d_model),
        "gate": (d_ff, d_model),
        "up": (d_ff, d_model),
        "down": (d_model, d_ff),
    }
    embed = (rng.standard_normal((vocab_size, d_model)) * 0.08).astype(np.float32)
    norms = (1.0 + rng.standard_normal((2 * n_layers + 1, d_model)) * 0.05).astype(np.float32)
    theta = np.outer(np.arange(max_seq, dtype=np.float64), 100000.0 ** (-np.arange(32, dtype=np.float64) / 32.0))
    trig = np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float32)

    raw_fp32: List[Dict[str, np.ndarray]] = []
    grams_fit: List[Dict[str, np.ndarray]] = []
    for l in range(n_layers):
        lw = {}
        for p, (r, c) in shapes.items():
            lw[p] = (rng.standard_normal((r, c)) * (0.6 / math.sqrt(c))).astype(np.float32)
        raw_fp32.append(lw)
        gf = {}
        for site, width in (("q", d_model), ("o", d_model), ("gate", d_model), ("down", d_ff)):
            acts = rng.standard_normal((192, width)) * np.exp(rng.standard_normal(width) * 0.45)[None, :]
            gf[site] = (acts.T @ acts) / 192.0
        grams_fit.append(gf)

    def quantize_c11(fn, w_mat: np.ndarray, fmt: int) -> bytes:
        r, c = w_mat.shape
        stride = int(lib.zl_row_stride_bytes(fmt, c))
        out = np.empty(r * stride, dtype=np.uint8)
        w_c = np.ascontiguousarray(w_mat, dtype=np.float32)
        rc = fn(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r, c,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        require(rc == 0, f"quantize fmt={fmt} failed")
        return out.tobytes()

    def quantize_ldlq_c11(fn, w_rot: np.ndarray, f_blk: np.ndarray, l_dg: np.ndarray, fmt: int) -> bytes:
        r, c = w_rot.shape
        stride = int(lib.zl_row_stride_bytes(fmt, c))
        out = np.empty(r * stride, dtype=np.uint8)
        w_c = np.ascontiguousarray(w_rot, dtype=np.float32)
        f_c = np.ascontiguousarray(f_blk, dtype=np.float32)
        l_c = np.ascontiguousarray(l_dg, dtype=np.float32)
        rc = fn(
            w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r, c,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        require(rc == 0, f"LDLQ quantize fmt={fmt} failed")
        return out.tobytes()

    arms: Dict[str, Dict[str, Any]] = {}

    # 1. Stock baselines: INT2_WS, Q2_K, Q4_K
    for arm_name, fmt, fn in [
        ("int2_ws", ZL_FMT_INT2_WS, None),
        ("q2_k", ZL_FMT_Q2_K, lib.zl_quantize_q2k_ls),
        ("q4_k", ZL_FMT_Q4_K, lib.zl_quantize_q4k_ls),
    ]:
        lw_list = []
        for l in range(n_layers):
            d = {}
            for p, (r, c) in shapes.items():
                raw_b = pack_int2_ws_ref(raw_fp32[l][p]) if fn is None else quantize_c11(fn, raw_fp32[l][p], fmt)
                d[p] = (fmt, raw_b, r, c)
            lw_list.append(d)
        arms[arm_name] = {"turn_mode": ZL_TURN_NONE, "turn_scales": None, "layers": lw_list}

    # 2. Arm (a): Direct (W D_a) H_8 (a* = 0.015) + SQ2_E8Y / SQ4_E8Y
    da_inv_chunks: List[np.ndarray] = []
    sq2_da_layers, sq4_da_layers = [], []
    for l in range(n_layers):
        cs_map = {site: wishart_col_scales(np.diag(grams_fit[l][site]), 0.015) for site in ("q", "o", "gate", "down")}
        for site in ("q", "o", "gate", "down"):
            da_inv_chunks.append((1.0 / cs_map[site]).astype(np.float32))
        d2, d4 = {}, {}
        for p, (r, c) in shapes.items():
            cs = cs_map[SOURCES[p]].astype(np.float32)
            w_rot = py_fwht8_f32(np.float32(raw_fp32[l][p] * cs[None, :]))
            b2 = quantize_c11(lib.zl_quantize_sq2_e8y_direct, w_rot, ZL_FMT_SQ2_E8Y)
            b4 = quantize_c11(lib.zl_quantize_sq4_e8y_direct, w_rot, ZL_FMT_SQ4_E8Y)
            require(
                lib.zl_verify_e8_parity(ZL_FMT_SQ2_E8Y, ctypes.cast(ctypes.c_char_p(b2), ctypes.POINTER(ctypes.c_uint8)), r, c) == 0,
                "SQ2_E8Y parity failed",
            )
            require(
                lib.zl_verify_e8_parity(ZL_FMT_SQ4_E8Y, ctypes.cast(ctypes.c_char_p(b4), ctypes.POINTER(ctypes.c_uint8)), r, c) == 0,
                "SQ4_E8Y parity failed",
            )
            d2[p] = (ZL_FMT_SQ2_E8Y, b2, r, c)
            d4[p] = (ZL_FMT_SQ4_E8Y, b4, r, c)
        sq2_da_layers.append(d2)
        sq4_da_layers.append(d4)
    da_turn_arr = np.concatenate(da_inv_chunks).astype(np.float32)
    arms["sq2_e8y_da_h8"] = {"turn_mode": ZL_TURN_DA_H8, "turn_scales": da_turn_arr, "layers": sq2_da_layers}
    arms["sq4_e8y_da_h8"] = {"turn_mode": ZL_TURN_DA_H8, "turn_scales": da_turn_arr, "layers": sq4_da_layers}

    # 3. Arm (b): Right H128 + 8-col LDLQ + SQ2_E8Y / SQ4_E8Y
    rht_sign_chunks: List[np.ndarray] = []
    sq2_ldlq_layers, sq4_ldlq_layers = [], []
    for l in range(n_layers):
        ldlq_map = {}
        for site, width in (("q", d_model), ("o", d_model), ("gate", d_model), ("down", d_ff)):
            sgn = rht_signs(l, site, width)
            rht_sign_chunks.append(sgn)
            g_raw = grams_fit[l][site].astype(np.float32)
            g_rot = py_rht128_tail64_f32(py_rht128_tail64_f32(g_raw, sgn).T, sgn).T.astype(np.float64)
            f_blk, l_dg = compute_8col_ldlq_factors(g_rot, rel_ridge=0.001)
            ldlq_map[site] = (sgn, f_blk, l_dg)
        d2, d4 = {}, {}
        for p, (r, c) in shapes.items():
            sgn, f_blk, l_dg = ldlq_map[SOURCES[p]]
            w_rot = py_rht128_tail64_f32(raw_fp32[l][p], sgn)
            b2 = quantize_ldlq_c11(lib.zl_quantize_sq2_e8y_ldlq, w_rot, f_blk, l_dg, ZL_FMT_SQ2_E8Y)
            b4 = quantize_ldlq_c11(lib.zl_quantize_sq4_e8y_ldlq, w_rot, f_blk, l_dg, ZL_FMT_SQ4_E8Y)
            require(
                lib.zl_verify_e8_parity(ZL_FMT_SQ2_E8Y, ctypes.cast(ctypes.c_char_p(b2), ctypes.POINTER(ctypes.c_uint8)), r, c) == 0,
                "SQ2_E8Y LDLQ parity failed",
            )
            require(
                lib.zl_verify_e8_parity(ZL_FMT_SQ4_E8Y, ctypes.cast(ctypes.c_char_p(b4), ctypes.POINTER(ctypes.c_uint8)), r, c) == 0,
                "SQ4_E8Y LDLQ parity failed",
            )
            d2[p] = (ZL_FMT_SQ2_E8Y, b2, r, c)
            d4[p] = (ZL_FMT_SQ4_E8Y, b4, r, c)
        sq2_ldlq_layers.append(d2)
        sq4_ldlq_layers.append(d4)
    rht_turn_arr = np.concatenate(rht_sign_chunks).astype(np.float32)
    arms["sq2_e8y_r128_ldlq"] = {"turn_mode": ZL_TURN_RHT128, "turn_scales": rht_turn_arr, "layers": sq2_ldlq_layers}
    arms["sq4_e8y_r128_ldlq"] = {"turn_mode": ZL_TURN_RHT128, "turn_scales": rht_turn_arr, "layers": sq4_ldlq_layers}

    return {
        "meta": (n_layers, d_model, d_kv, d_ff, vocab_size, max_seq, head_dim),
        "embed": embed,
        "norms": norms,
        "trig": trig,
        "arms": arms,
        "prompt": np.array([11, 29], dtype=np.int32),
        "steps": 4,
    }


def run_c11_decode(
    lib: ctypes.CDLL,
    fixture: Dict[str, Any],
    arm_name: str,
    n_threads: int,
    use_simd: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_layers, d_model, d_kv, d_ff, vocab_size, max_seq, head_dim = fixture["meta"]
    arm = fixture["arms"][arm_name]
    descs = (ZLMatrixDesc * (n_layers * 7))()
    keep_buffers = []
    for l in range(n_layers):
        for j, p in enumerate(PROJS):
            fmt, raw_b, r, c = arm["layers"][l][p]
            cbuf = ctypes.create_string_buffer(raw_b, len(raw_b))
            keep_buffers.append(cbuf)
            descs[7 * l + j] = ZLMatrixDesc(
                r, c, fmt,
                ctypes.c_size_t(len(raw_b) // r),
                ctypes.cast(cbuf, ctypes.c_void_p),
            )

    ts = arm["turn_scales"]
    ts_ptr = ts.ctypes.data_as(ctypes.c_void_p) if ts is not None else ctypes.c_void_p(0)
    mdl = ZLTransformerModel(
        n_layers, d_model, d_kv, d_ff, vocab_size, max_seq, head_dim,
        arm["turn_mode"],
        fixture["embed"].ctypes.data_as(ctypes.c_void_p),
        fixture["norms"].ctypes.data_as(ctypes.c_void_p),
        fixture["trig"].ctypes.data_as(ctypes.c_void_p),
        descs,
        ts_ptr,
    )

    steps = fixture["steps"]
    prompt = fixture["prompt"]
    kv = np.zeros((n_layers, 2, max_seq, d_kv), dtype=np.float32)
    logits = np.zeros((steps, vocab_size), dtype=np.float32)
    next_ids = np.zeros(steps, dtype=np.int32)
    times = np.zeros((steps, 2), dtype=np.uint64)

    rc = lib.zl_transformer_generate(
        ctypes.byref(mdl),
        prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(prompt),
        steps,
        n_threads,
        use_simd,
        kv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        next_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        times.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    require(rc == 0, f"zl_transformer_generate failed rc={rc} arm={arm_name}")
    return logits, next_ids


# 20 compiled C11 source mutations (paired across SIMD & scalar where applicable so all 20
# are killed on BOTH AVX-512 hosts and non-AVX-512 CI runners) + 2 E8 parity bitstream mutants = 22 total!
C11_MUTATIONS: List[Tuple[str, List[Tuple[str, str]], str]] = [
    (
        "M01_sq2y_coset_bit6_mask",
        [
            ("_mm512_set1_epi32(0x00800040)", "_mm512_set1_epi32(0x00800020)"),
            ("int32_t sc0 = (int32_t)(b0 & 0x3Fu), sc1 = (int32_t)(b1 & 0x3Fu);\n            int c00 = (int)((b0 >> 6) & 1u)", "int32_t sc0 = (int32_t)(b0 & 0x3Fu), sc1 = (int32_t)(b1 & 0x3Fu);\n            int c00 = (int)((b0 >> 5) & 1u)"),
        ],
        "sq2_e8y_da_h8",
    ),
    (
        "M02_sq2y_coset_neg4_offset",
        [
            ("_mm512_set1_epi16(-4)", "_mm512_set1_epi16(-2)"),
            ("sub0 += (2 * n0 + ((l < 8) ? c00 : c01) - 4) * (int32_t)x0[l];", "sub0 += (2 * n0 + ((l < 8) ? c00 : c01) - 2) * (int32_t)x0[l];"),
        ],
        "sq2_e8y_da_h8",
    ),
    (
        "M03_sq2y_even_2x_factor",
        [
            ("__m512i main_acc = _mm512_dpwssd_epi32(zero, p01, s01);\n    main_acc = _mm512_dpwssd_epi32(main_acc, p23, s23);\n    __m512i total_acc = _mm512_add_epi32(_mm512_add_epi32(main_acc, main_acc), cos_acc);",
             "__m512i main_acc = _mm512_dpwssd_epi32(zero, p01, s01);\n    main_acc = _mm512_dpwssd_epi32(main_acc, p23, s23);\n    __m512i total_acc = _mm512_add_epi32(main_acc, cos_acc);"),
            ("sub0 += (2 * n0 + ((l < 8) ? c00 : c01) - 4) * (int32_t)x0[l];", "sub0 += (1 * n0 + ((l < 8) ? c00 : c01) - 4) * (int32_t)x0[l];"),
        ],
        "sq2_e8y_r128_ldlq",
    ),
    (
        "M04_sq2y_scale_6bit_mask",
        [
            ("_mm_set1_epi8(0x3F)", "_mm_set1_epi8(0x1F)"),
            ("sc0 = (int32_t)(b0 & 0x3Fu)", "sc0 = (int32_t)(b0 & 0x1Fu)"),
        ],
        "sq2_e8y_r128_ldlq",
    ),
    (
        "M05_sq2y_subblock_scale_swap",
        [
            ("__m512i sc16_d = _mm512_cvtepu8_epi32(_mm_and_si128(raw16, _mm_set1_epi8(0x3F)));",
             "__m512i sc16_d = _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(raw16, _mm_set1_epi8(0x3F))), _mm512_set1_epi32(3));"),
            ("total += sc0 * sub0 + sc1 * sub1;", "total += (sc0 + 3) * sub0 + (sc1 + 3) * sub1;"),
        ],
        "sq2_e8y_da_h8",
    ),
    (
        "M06_sq4y_coset_neg16_offset",
        [
            ("_mm512_set1_epi16(-16)", "_mm512_set1_epi16(-14)"),
            ("sub_lo += (2 * (int32_t)(q[l] & 0x0Fu) + c_lo - 16)", "sub_lo += (2 * (int32_t)(q[l] & 0x0Fu) + c_lo - 14)"),
        ],
        "sq4_e8y_da_h8",
    ),
    (
        "M07_sq4y_coset_neg15_offset",
        [
            ("_mm512_set1_epi16(-15)", "_mm512_set1_epi16(-17)"),
            ("sub_lo += (2 * (int32_t)(q[l] & 0x0Fu) + c_lo - 16)", "sub_lo += (2 * (int32_t)(q[l] & 0x0Fu) - c_lo - 16)"),
        ],
        "sq4_e8y_da_h8",
    ),
    (
        "M08_sq4y_even_2x_factor",
        [
            ("__m512i s1 = _mm512_mask_mov_epi32(_mm512_set1_epi32(u45), (__mmask16)0xFF00u, _mm512_set1_epi32(u67));\n\n    __m512i main_acc = _mm512_dpwssd_epi32(zero, p0, s0);\n    main_acc = _mm512_dpwssd_epi32(main_acc, p1, s1);\n    __m512i total_acc = _mm512_add_epi32(_mm512_add_epi32(main_acc, main_acc), cos_acc);",
             "__m512i s1 = _mm512_mask_mov_epi32(_mm512_set1_epi32(u45), (__mmask16)0xFF00u, _mm512_set1_epi32(u67));\n\n    __m512i main_acc = _mm512_dpwssd_epi32(zero, p0, s0);\n    main_acc = _mm512_dpwssd_epi32(main_acc, p1, s1);\n    __m512i total_acc = _mm512_add_epi32(main_acc, cos_acc);"),
            ("sub_hi += (2 * (int32_t)(q[l] >> 4)    + c_hi - 16) * (int32_t)x[32 + l];",
             "sub_hi += (1 * (int32_t)(q[l] >> 4)    + c_hi - 16) * (int32_t)x[32 + l];"),
        ],
        "sq4_e8y_r128_ldlq",
    ),
    (
        "M09_sq4y_scale_lane_blend",
        [
            ("static inline int32_t dot_sq4y_vnni(const block_sq4_e8y *wb, const zl_prepped_q8k *xp) {\n    const uint8_t *sc = wb->scales;",
             "static inline int32_t dot_sq4y_vnni(const block_sq4_e8y *wb, const zl_prepped_q8k *xp) {\n    static const uint8_t zero_sc[8] = {1,1,1,1,1,1,1,1}; const uint8_t *sc = zero_sc;"),
            ("(int32_t)wb->scales[2 * j] * sub_lo + (int32_t)wb->scales[2 * j + 1] * sub_hi", "(int32_t)wb->scales[0] * sub_lo + (int32_t)wb->scales[0] * sub_hi"),
        ],
        "sq4_e8y_r128_ldlq",
    ),
    (
        "M10_q2k_min_subtraction_sign",
        [
            ("float pos_t = (d * xd) * (float)dot;\n                float min_t = (dmin * xd) * (float)min_dot;\n                row_sum = row_sum + (pos_t - min_t);\n            }\n        } else if (fmt == ZL_FMT_SQ2_E8Y)",
             "float pos_t = (d * xd) * (float)dot;\n                float min_t = (dmin * xd) * (float)min_dot;\n                row_sum = row_sum + (pos_t + min_t);\n            }\n        } else if (fmt == ZL_FMT_SQ2_E8Y)"),
        ],
        "q2_k",
    ),
    (
        "M11_q4k_scale_6bit_unpack",
        [
            ("sc[j] = (uint8_t)(packed[j] & 63u);", "sc[j] = (uint8_t)(packed[j] & 15u);"),
        ],
        "q4_k",
    ),
    (
        "M12_int2_ws_bias_3x",
        [
            ("return 2 * _mm512_reduce_add_epi32(acc) - 3 * xp->sum256;", "return 2 * _mm512_reduce_add_epi32(acc) - 1 * xp->sum256;"),
            ("return 2 * u_dot - 3 * x_sum;", "return 2 * u_dot - 1 * x_sum;"),
        ],
        "int2_ws",
    ),
    (
        "M13_fwht8_ortho_scale",
        [
            ("const float inv_sqrt8 = 0.35355339059327379f;", "const float inv_sqrt8 = 0.25f;"),
        ],
        "sq2_e8y_da_h8",
    ),
    (
        "M14_rht128_ortho_scale",
        [
            ("const float norm128 = 0.08838834764831845f;", "const float norm128 = 0.125f;"),
        ],
        "sq2_e8y_r128_ldlq",
    ),
    (
        "M15_rht128_tail64_butterfly_sign",
        [
            ("blk[j + 64] = (u - v) * norm128;", "blk[j + 64] = (u + v) * norm128;"),
        ],
        "sq4_e8y_r128_ldlq",
    ),
    (
        "M16_da_preconditioner_skip",
        [
            ("buf[i] = x[i] * aux_vec[i];", "buf[i] = x[i];"),
        ],
        "sq4_e8y_da_h8",
    ),
    (
        "M17_q8k_scale_divisor",
        [
            ("out->d = amax / 127.0f;", "out->d = amax / 63.0f;"),
        ],
        "sq2_e8y_da_h8",
    ),
    (
        "M18_rmsnorm_inv_corrupt",
        [
            ("float inv = (float)(1.0 / sqrt(sum / (double)d + 1e-5));", "float inv = (float)(1.0 / sqrt(sum + 1e-5));"),
        ],
        "sq2_e8y_r128_ldlq",
    ),
    (
        "M19_rope_sin_sign_flip",
        [
            ("x[h + i]        = (a * c) - (b * s);", "x[h + i]        = (a * c) + (b * s);"),
        ],
        "sq4_e8y_r128_ldlq",
    ),
    (
        "M20_swiglu_gate_sign_flip",
        [
            ("double silu = g / (1.0 + exp(-g));", "double silu = g / (1.0 + exp(g));"),
        ],
        "sq2_e8y_r128_ldlq",
    ),
]


def run_r5_mutation_suite(
    tmpdir: Path,
    base_lib: ctypes.CDLL,
    fixture: Dict[str, Any],
    gold_oracle: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> List[str]:
    c_src_text = (HERE / "zero_lut_e8_engine.c").read_text(encoding="utf-8")
    killed: List[str] = []

    mut_jobs = []
    for idx, (m_name, edits, arm_name) in enumerate(C11_MUTATIONS):
        mut_text = c_src_text
        for old, new in edits:
            require(mut_text.count(old) == 1, f"Mutation {m_name} target count != 1: {old}")
            mut_text = mut_text.replace(old, new, 1)
        mut_c = tmpdir / f"mut_{idx:02d}.c"
        mut_so = tmpdir / f"mut_{idx:02d}.so"
        mut_c.write_text(mut_text, encoding="utf-8")
        mut_jobs.append((m_name, arm_name, mut_c, mut_so))

    def _compile_mut(job_t: Tuple[str, str, Path, Path]) -> Path:
        _, _, mc, mso = job_t
        build_c11_shared_lib(mso, c_source=mc, sanitize=False, opt_flag="-O1")
        return mso

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_compile_mut, mut_jobs))

    from zero_lut_e8_oracle import bind_c11_lib
    for m_name, arm_name, _, mut_so in mut_jobs:
        mut_lib = bind_c11_lib(mut_so)
        mut_logits, mut_ids = run_c11_decode(mut_lib, fixture, arm_name, n_threads=4, use_simd=1)
        ref_logits, ref_ids = gold_oracle[arm_name]
        ulp = max_ulp_f32(mut_logits, ref_logits)
        id_diff = not bool(np.array_equal(mut_ids, ref_ids))
        require(ulp > 0 or id_diff, f"SURVIVING_MUTANT: {m_name}")
        killed.append(m_name)

    # M21 & M22: Gosset 2E_8 lattice parity bitstream corruption mutants
    for m_name, arm_name, fmt, byte_offset, xor_mask in [
        ("M21_sq2y_e8_crumb_parity_violation", "sq2_e8y_r128_ldlq", ZL_FMT_SQ2_E8Y, 20, 0x01),
        ("M22_sq4y_e8_nibble_parity_violation", "sq4_e8y_r128_ldlq", ZL_FMT_SQ4_E8Y, 16, 0x01),
    ]:
        _, raw_b, r, c = fixture["arms"][arm_name]["layers"][0]["q"]
        corrupted = bytearray(raw_b)
        corrupted[byte_offset] ^= xor_mask
        cbuf = ctypes.create_string_buffer(bytes(corrupted), len(corrupted))
        rc = base_lib.zl_verify_e8_parity(
            fmt,
            ctypes.cast(cbuf, ctypes.POINTER(ctypes.c_uint8)),
            r, c,
        )
        require(rc != 0, f"SURVIVING_MUTANT: {m_name} was not rejected by zl_verify_e8_parity")
        killed.append(m_name)

    return killed


def audit_real_smollm2_certificate_if_present() -> Optional[Dict[str, Any]]:
    cert_path = HERE / "results_smollm2_135m_zero_lut_e8.json"
    if not cert_path.exists():
        return None
    data = json.loads(cert_path.read_text(encoding="utf-8"))
    require(data.get("checkpoint_sha256") == "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1", "checkpoint SHA mismatch")
    require(data["token_hashes"]["cal"] == "3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac", "cal token hash mismatch")
    require(data["token_hashes"]["eval"] == "1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97", "eval token hash mismatch")
    require(data["projections_quantized"] == 210, "projections_quantized != 210")

    arms = data["heldout_eval_32x128"]
    require(arms["q2_k"]["linear_bytes"] == 43545600, "Q2_K linear_bytes != 43,545,600")
    require(arms["sq2_e8y_da_h8"]["linear_bytes"] == 43545600, "SQ2_E8Y_DA_H8 linear_bytes != Q2_K")
    require(arms["sq2_e8y_r128_ldlq"]["linear_bytes"] == 43545600, "SQ2_E8Y_R128_LDLQ linear_bytes != Q2_K")
    require(arms["sq2_e8y_r128_ldlq"]["aux_bytes"] == 0, "SQ2_E8Y_R128_LDLQ aux_bytes != 0")

    require(arms["q4_k"]["linear_bytes"] == 74649600, "Q4_K linear_bytes != 74,649,600")
    require(arms["sq4_e8y_da_h8"]["linear_bytes"] == 74649600, "SQ4_E8Y_DA_H8 linear_bytes != Q4_K")
    require(arms["sq4_e8y_r128_ldlq"]["linear_bytes"] == 74649600, "SQ4_E8Y_R128_LDLQ linear_bytes != Q4_K")
    require(arms["sq4_e8y_r128_ldlq"]["aux_bytes"] == 0, "SQ4_E8Y_R128_LDLQ aux_bytes != 0")

    for parity_rec in data["c11_vs_python_real_30layer_trace_parity"].values():
        require(parity_rec["max_ulp_1t"] == 0 and parity_rec["max_ulp_4t"] == 0 and parity_rec["max_ulp_8t"] == 0, "real trace max_ulp != 0")

    return {
        "certificate_present": True,
        "certificate_sha256": hashlib.sha256(cert_path.read_bytes()).hexdigest(),
        "projections_quantized": 210,
        "equal_byte_2p625_linear_bytes": 43545600,
        "equal_byte_4p500_linear_bytes": 74649600,
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="zl_e8_verify_") as td:
        tmpdir = Path(td)
        asan_ok = run_c11_asan_ubsan_executable(tmpdir)
        lib = build_c11_shared_lib(tmpdir / "libzero_lut_e8.so", sanitize=False)
        fixture = build_synthetic_smollm2_fixture(lib)

        n_layers, d_model, d_kv, d_ff, _, _, head_dim = fixture["meta"]
        gold_oracle: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        parity_summary: Dict[str, Any] = {}

        for arm_name, arm in sorted(fixture["arms"].items()):
            ref_logits, ref_ids = py_transformer_reference_decode(
                n_layers=n_layers,
                d_model=d_model,
                d_kv=d_kv,
                d_ff=d_ff,
                head_dim=head_dim,
                turn_mode=arm["turn_mode"],
                embed_table=fixture["embed"],
                norms=fixture["norms"],
                rope_trig=fixture["trig"],
                layer_weights=arm["layers"],
                turn_scales=arm["turn_scales"],
                prompt_ids=fixture["prompt"],
                total_steps=fixture["steps"],
            )
            gold_oracle[arm_name] = (ref_logits, ref_ids)

            ulps = {}
            for mode_label, use_simd in (("scalar", 0), ("simd", 1)):
                for nth in (1, 4, 8):
                    c_logits, c_ids = run_c11_decode(lib, fixture, arm_name, n_threads=nth, use_simd=use_simd)
                    u = max_ulp_f32(c_logits, ref_logits)
                    require(u == 0, f"ULP mismatch arm={arm_name} mode={mode_label} nth={nth}: max_ulp={u}")
                    require(bool(np.array_equal(c_ids, ref_ids)), f"greedy token ID mismatch arm={arm_name}")
                    ulps[f"{mode_label}_{nth}T_max_ulp"] = u

            parity_summary[arm_name] = {
                "logits_sha256": hashlib.sha256(ref_logits.tobytes()).hexdigest(),
                "greedy_ids": ref_ids.tolist(),
                **ulps,
            }

        killed = run_r5_mutation_suite(tmpdir, lib, fixture, gold_oracle)
        require(len(killed) >= 20, f"Expected >=20 R5 mutants killed, got {len(killed)}")

        cert_audit = audit_real_smollm2_certificate_if_present()

        report = {
            "status": "PASS",
            "c11_asan_ubsan_clean": asan_ok,
            "zero_ulp_multi_token_arms_verified": len(parity_summary),
            "r5_mutants_killed": len(killed),
            "r5_mutants_total": len(C11_MUTATIONS) + 2,
            "r5_killed_names": killed,
            "multi_token_trace_parity": parity_summary,
            "real_smollm2_certificate_audit": cert_audit,
        }
        canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
        report["verification_sha256"] = hashlib.sha256(canonical).hexdigest()
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
