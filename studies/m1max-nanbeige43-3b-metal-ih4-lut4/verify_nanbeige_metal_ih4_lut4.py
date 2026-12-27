#!/usr/bin/env python3
"""Pure-stdlib offline exact-math, hardware-data, canonical-README, and hygiene verifier
for nanbeige43_3b_metal_ih4_lut4 (Nanbeige/Nanbeige4.3-3B Apache-2.0 live Apple M1 Max Metal study).

This is a consistency check of committed receipts. It never runs the Metal engine, the PyTorch
runner or the weights, so it cannot tell whether a consistently edited measurement is true.

Runs identically across -I -B, -I -O -B, and -I -B -W error with zero external packages.
Supports --fault-test to prove 63/63 semantic, directional, and manifest corruptions are caught.
"""

from __future__ import annotations

import ast
import csv
import fractions
import hashlib
import json
import math
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent

EXPECTED_STUDY_FILES = frozenset({
    "Makefile",
    "README.md",
    "SHA256SUMS",
    "r4.sh",
    "verify_nanbeige_metal_ih4_lut4.py",
    "src/nanbeige_metal_ih4_lut4.mm",
    "src/run_nanbeige43_3b_ablation.py",
    "data/nanbeige_artifact_cert.json",
    "data/nanbeige_154_layer_sqnr.csv",
    "data/nanbeige_44l_ablation_289tok.csv",
    "data/nanbeige_real_weight_metal_parity.csv",
    "data/nanbeige_metal_44l_stream.csv",
    "data/nanbeige_metal_shape_bandwidth.csv",
})

EXPECTED_SHA256_ENTRIES = EXPECTED_STUDY_FILES - {"SHA256SUMS"}

EXPECTED_UPSTREAM_REV = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
EXPECTED_UPSTREAM_SHARDS = [
    "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
]
EXPECTED_IH4_SHA256 = "a1dcaa194296acf7e15a30cc1287ba21ede2c13d6ff33fa7eb51ab14f120217f"
EXPECTED_IH4_FILE_BYTES = 2_725_863_928
EXPECTED_IH4_PAYLOAD_BYTES = 2_725_804_032
EXPECTED_DIALOGUE_SHA256 = "edff3d2d7f6fa725c0fc93cee905a524480465b203fc5ae4934f1b9aa5be6457"
EXPECTED_RTX_RECEIPT = {
    "bf16_ppl_8tok": 136.8426,
    "bf16_ppl_1tok": 139.3646,
    "ih4_ppl_8tok": 119.6808,
    "ih4_ppl_1tok": 120.384,
    "ih4_top1_pct_8tok": 79.2388,
    "ih4_kl_8tok": 0.277674,
    "ih4_logit_rmse_8tok": 1.1962,
    "ih4_w4_mean_sqnr_db": 22.3526,
    "ih4_l21_down_sqnr_db": 22.364,
}

EXPECTED_ABLATION_ARMS = [
    "bf16_ref",
    "ih4_published",
    "lut4_unrot_down_rms",
    "lut4_unrot_down_peel2_rms",
    "lut4_unrot_down_ls3",
    "lut4_unrot_down_peel2_ls3",
    "lut4_h64_nodiag_all154_rms",
    "lut4_h64_d64_all154_ls3",
    "lut4_h512_d512_all154_ls3",
    "lut4_h512_d512_peel2_ls3",
]

EXPECTED_METAL_ARMS = [
    "bf16_dense",
    "ih4_fused",
    "ih4_unpacked_bf16",
    "lut4_fused",
    "lut4_h64_fused",
    "lut4_h512_fused",
    "lut4_h512_peel2_fused",
]

EXPECTED_SHAPES = [
    ("q_proj", 6144, 3072),
    ("k_v_proj", 1024, 3072),
    ("o_proj", 3072, 6144),
    ("gate_up", 10752, 3072),
    ("down_proj", 3072, 10752),
]

EXPECTED_PROJ_SHAPES = {
    "self_attn.q_proj": (6144, 3072),
    "self_attn.k_proj": (1024, 3072),
    "self_attn.v_proj": (1024, 3072),
    "self_attn.o_proj": (3072, 6144),
    "mlp.gate_proj": (10752, 3072),
    "mlp.up_proj": (10752, 3072),
    "mlp.down_proj": (3072, 10752),
}

EXPECTED_PARITY_KEYS = [
    ("L0_self_attn.q_proj", "ih4", 6144, 3072),
    ("L0_self_attn.q_proj", "lut4_h64", 6144, 3072),
    ("L0_self_attn.q_proj", "lut4_h512", 6144, 3072),
    ("L0_self_attn.k_proj", "ih4", 1024, 3072),
    ("L0_self_attn.k_proj", "lut4_h64", 1024, 3072),
    ("L0_self_attn.k_proj", "lut4_h512", 1024, 3072),
    ("L21_self_attn.o_proj", "ih4", 3072, 6144),
    ("L21_self_attn.o_proj", "lut4_h64", 3072, 6144),
    ("L21_self_attn.o_proj", "lut4_h512", 3072, 6144),
    ("L21_mlp.gate_proj", "ih4", 10752, 3072),
    ("L21_mlp.gate_proj", "lut4_h64", 10752, 3072),
    ("L21_mlp.gate_proj", "lut4_h512", 10752, 3072),
    ("L21_mlp.down_proj", "ih4", 3072, 10752),
    ("L21_mlp.down_proj", "lut4_h64", 3072, 10752),
    ("L21_mlp.down_proj", "lut4_h512", 3072, 10752),
    ("L21_mlp.down_proj", "lut4_h512_peel2", 3072, 10752),
    ("lm_head", "w8_head", 166144, 3072),
]

EXPECTED_CSV_HEADERS = {
    "nanbeige_154_layer_sqnr.csv": [
        "layer", "proj", "R", "K", "absmax", "max_over_row_rms",
        "pct_gt_5x_rms", "pct_gt_10x_rms", "excess_kurtosis",
    ] + [f"{a}_db" for a in EXPECTED_ABLATION_ARMS[1:]],
    "nanbeige_44l_ablation_289tok.csv": [
        "arm", "payload_bytes", "payload_gib", "w4_mean_sqnr_db",
        "down_proj_mean_sqnr_db", "other_w4_mean_sqnr_db",
        "l21_down_proj_sqnr_db", "min_w4_sqnr_db",
        "loop1_hidden_rel_rmse", "loop2_hidden_rel_rmse", "loop2_over_loop1_ratio",
        "loop1_hidden_cos", "loop2_hidden_cos",
        "nll_sum", "ppl", "ppl_delta_pct", "top1_matches", "top1_pct",
        "kl_vs_bf16", "log_ppl_ratio_nats", "target_alignment_nats",
        "logit_rmse_vs_bf16", "nonfinite_logits",
        "p1_first_tok_id", "p1_first_tok_str",
    ],
    "nanbeige_real_weight_metal_parity.csv": [
        "tensor", "mode", "R", "K", "max_abs_err", "rmse", "ref_rms", "rel_rmse",
    ],
    "nanbeige_metal_44l_stream.csv": [
        "arm", "logical_gib", "med_ms_per_step", "min_ms_per_step", "p95_ms_per_step",
        "steps_per_s", "eff_gb_s", "speedup_vs_bf16", "dcs_rd_gib_per_step",
        "dcs_wr_gib_per_step", "group13_slc_hit_rate", "gpu_j_per_step",
        "smc_phpc_w", "smc_pmvr_w", "smc_soc_w", "smc_psvr_w", "smc_pstr_w",
        "smc_soc_j_per_step", "smc_psvr_j_per_step", "smc_pstr_j_per_step",
        "gpuph_weighted_mhz", "gpuph_p6_locked", "smc_fallback",
        "smc_valid_samples", "smc_rejected_samples",
    ],
    "nanbeige_metal_shape_bandwidth.csv": [
        "shape", "R", "K", "arm", "logical_bytes", "med_gpu_us", "min_gpu_us",
        "p95_gpu_us", "eff_gb_s", "speedup_vs_bf16", "dcs_rd_mib", "dcs_wr_mib",
        "group13_slc_hit_rate", "gpu_mj", "smc_phpc_w", "smc_pmvr_w", "smc_soc_w",
        "smc_psvr_w", "smc_pstr_w", "smc_soc_mj", "smc_psvr_mj", "smc_pstr_mj",
        "gpuph_weighted_mhz", "gpuph_p6_locked", "smc_fallback",
        "smc_valid_samples", "smc_rejected_samples",
    ],
}

S63_EXACT = (
    -2.62109375, -1.9951171875, -1.5615234375, -1.2109375,
    -0.90673828125, -0.63037109375, -0.37109375, -0.1224365234375,
     0.1224365234375,  0.37109375,  0.63037109375,  0.90673828125,
     1.2109375,  1.5615234375,  1.9951171875,  2.62109375,
)

IH4_SEED = 0x9E375A5A & 0x3FFFF
IH4_M0 = (0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B)
IH4_M1 = (0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19)

FORBIDDEN_WEIGHT_EXTS = {
    ".safetensors", ".pt", ".pth", ".bin", ".gguf",
    ".slqi", ".slqw", ".slhs", ".slgb", ".ckpt",
}
MACHO_MAGICS = (
    b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
    b"\x7fELF",
)


def loads_json_no_dupes(text: str) -> object:
    def hook(pairs: List[Tuple[str, object]]) -> Dict[str, object]:
        obj: Dict[str, object] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key: {k!r}")
            obj[k] = v
        return obj
    return json.loads(text, object_pairs_hook=hook)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# Part E: Exact Pure-Stdlib Algebraic Proofs (H_64, FWHT-512, S63, IH-4)
# ============================================================================
def verify_exact_math() -> Dict[str, object]:
    inv8 = fractions.Fraction(1, 8)
    h64 = [[inv8 if ((i & j).bit_count() % 2 == 0) else -inv8 for j in range(64)] for i in range(64)]
    h64_sym_ok = all(h64[i][j] == h64[j][i] for i in range(64) for j in range(64))
    h64_orth_ok = True
    for i in range(64):
        for j in range(64):
            s = sum(h64[i][k] * h64[k][j] for k in range(64))
            if s != (1 if i == j else 0):
                h64_orth_ok = False
                break
        if not h64_orth_ok:
            break

    def fwht512_int(vec: List[int]) -> List[int]:
        v = list(vec)
        stride = 1
        while stride < 512:
            for base in range(0, 512, 2 * stride):
                for j in range(stride):
                    a, b = v[base + j], v[base + j + stride]
                    v[base + j] = a + b
                    v[base + j + stride] = a - b
            stride <<= 1
        return v

    fwht512_ok = True
    for idx in (0, 1, 17, 63, 64, 255, 511):
        e = [1 if i == idx else 0 for i in range(512)]
        h_e = fwht512_int(e)
        hh_e = fwht512_int(h_e)
        if hh_e != [512 if i == idx else 0 for i in range(512)]:
            fwht512_ok = False
            break
    if fwht512_ok:
        x = [((i * 37 + 13) % 19) - 9 for i in range(512)]
        y = [((i * 53 + 7) % 17) - 8 for i in range(512)]
        hx, hy = fwht512_int(x), fwht512_int(y)
        if sum(a * b for a, b in zip(hx, hy)) != 512 * sum(a * b for a, b in zip(x, y)):
            fwht512_ok = False

    s63_f16_ok = True
    for i in range(16):
        rt = struct.unpack("<e", struct.pack("<e", S63_EXACT[i]))[0]
        if rt != S63_EXACT[i]:
            s63_f16_ok = False
        if S63_EXACT[i] != -S63_EXACT[15 - i]:
            s63_f16_ok = False
        if i > 0 and not (S63_EXACT[i - 1] < S63_EXACT[i]):
            s63_f16_ok = False

    def ih4_decode_seq(coarse: List[int], fine: List[int]) -> List[int]:
        out = []
        for s in range(16):
            lo = coarse[s] & 0xFF
            mid = (coarse[s - 1] & 0xFF) if s >= 1 else (IH4_SEED & 0xFF)
            hi = (coarse[s - 2] & 3) if s >= 2 else ((IH4_SEED & 3) if s == 1 else ((IH4_SEED >> 8) & 3))
            st = (hi << 16) | (mid << 8) | lo
            ph = s & 3
            a = (st * IH4_M0[ph]) & 0xFFFFFFFF
            rot = ((st >> 7) | (st << 11)) & 0x3FFFF
            b = (rot * IH4_M1[ph]) & 0xFFFFFFFF
            sums = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
            fn = fine[s] & 0xFF
            for j in range(4):
                c_val = ((sums >> (8 * j)) & 0xFF) - 30
                f_val = (fn >> (2 * j)) & 3
                out.append(2 * c_val + 10 * f_val - 15)
        return out

    def ih4_decode_u32_4step(coarse: List[int], fine: List[int]) -> List[int]:
        c_u32 = [coarse[4 * q] | (coarse[4 * q + 1] << 8) | (coarse[4 * q + 2] << 16) | (coarse[4 * q + 3] << 24) for q in range(4)]
        f_u32 = [fine[4 * q] | (fine[4 * q + 1] << 8) | (fine[4 * q + 2] << 16) | (fine[4 * q + 3] << 24) for q in range(4)]
        out = []
        for q in range(4):
            c4 = c_u32[q]
            prev_c4 = c_u32[q - 1] if q > 0 else 0
            f4 = f_u32[q]
            b0, b1, b2, b3 = c4 & 255, (c4 >> 8) & 255, (c4 >> 16) & 255, (c4 >> 24) & 255
            mid0 = (IH4_SEED & 255) if q == 0 else ((prev_c4 >> 24) & 255)
            hi0 = ((IH4_SEED >> 8) & 3) if q == 0 else ((prev_c4 >> 16) & 3)
            hi1 = (IH4_SEED & 3) if q == 0 else (mid0 & 3)
            sts = [
                (hi0 << 16) | (mid0 << 8) | b0,
                (hi1 << 16) | (b0 << 8) | b1,
                ((b0 & 3) << 16) | (b1 << 8) | b2,
                ((b1 & 3) << 16) | (b2 << 8) | b3,
            ]
            for ph, st in enumerate(sts):
                a = (st * IH4_M0[ph]) & 0xFFFFFFFF
                rot = ((st >> 7) | (st << 11)) & 0x3FFFF
                b = (rot * IH4_M1[ph]) & 0xFFFFFFFF
                sums = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
                fn = (f4 >> (8 * ph)) & 255
                for j in range(4):
                    c_val = ((sums >> (8 * j)) & 255) - 30
                    f_val = (fn >> (2 * j)) & 3
                    out.append(2 * c_val + 10 * f_val - 15)
        return out

    ih4_mismatches = 0
    for trial in range(16):
        coarse = [((trial * 71 + s * 29 + 17) & 255) for s in range(16)]
        fine = [((trial * 43 + s * 53 + 11) & 255) for s in range(16)]
        if ih4_decode_seq(coarse, fine) != ih4_decode_u32_4step(coarse, fine):
            ih4_mismatches += 1

    return {
        "h64_symmetric_exact": h64_sym_ok,
        "h64_orthogonal_exact": h64_orth_ok,
        "fwht512_exact_int_orth": fwht512_ok,
        "s63_f16_exact_antisymmetric": s63_f16_ok,
        "ih4_4step_u32_mismatches": ih4_mismatches,
    }


# ============================================================================
# Canonical Byte-Exact README.md Renderer (Zero Hardcoded Measured Metrics)
# ============================================================================
def render_canonical_readme(
    cert: Dict[str, object],
    ab_rows: List[Dict[str, str]],
    s154_rows: List[Dict[str, str]],
    par_rows: List[Dict[str, str]],
    d44_rows: List[Dict[str, str]],
    sh_rows: List[Dict[str, str]],
) -> str:
    ab = {r["arm"]: r for r in ab_rows}
    d44 = {r["arm"]: r for r in d44_rows}
    l21_down_row = [r for r in s154_rows if int(r["layer"]) == 21 and r["proj"] == "mlp.down_proj"][0]
    l1_down_row = [r for r in s154_rows if int(r["layer"]) == 1 and r["proj"] == "mlp.down_proj"][0]
    m1c = cert["m1max_cpu_reproduction"]
    rtx = cert["rtx3080_receipt_reference"]
    renv = cert["runtime_env"]

    p6_all = [int(r["gpuph_p6_locked"]) for r in d44_rows] + [int(r["gpuph_p6_locked"]) for r in sh_rows]
    mhz_all = [float(r["gpuph_weighted_mhz"]) for r in d44_rows] + [float(r["gpuph_weighted_mhz"]) for r in sh_rows]
    rail_gt_pstr_44 = sum(1 for r in d44_rows if float(r["smc_soc_w"]) > float(r["smc_pstr_w"]))
    rail_gt_pstr_sh = sum(1 for r in sh_rows if float(r["smc_soc_w"]) > float(r["smc_pstr_w"]))
    total_timed = len(d44_rows) + len(sh_rows)
    total_rail_gt = rail_gt_pstr_44 + rail_gt_pstr_sh
    min_mhz, max_mhz = min(mhz_all), max(mhz_all)

    par_min_abs = min(float(r["max_abs_err"]) for r in par_rows)
    par_max_abs = max(float(r["max_abs_err"]) for r in par_rows)
    par_max_rel = max(float(r["rel_rmse"]) for r in par_rows)

    bf_44 = d44["bf16_dense"]
    ih4_44 = d44["ih4_fused"]
    unp_44 = d44["ih4_unpacked_bf16"]
    l64_44 = d44["lut4_h64_fused"]
    l512_44 = d44["lut4_h512_fused"]
    l512p_44 = d44["lut4_h512_peel2_fused"]

    fused_slcs = [float(r["group13_slc_hit_rate"]) * 100.0 for r in d44_rows if r["arm"] != "ih4_unpacked_bf16"]
    min_slc, max_slc = min(fused_slcs), max(fused_slcs)

    ih4_vs_unp_sp = float(unp_44["med_ms_per_step"]) / float(ih4_44["med_ms_per_step"])
    ih4_vs_unp_dcs = float(unp_44["dcs_rd_gib_per_step"]) / float(ih4_44["dcs_rd_gib_per_step"])
    ih4_vs_unp_gpu = float(unp_44["gpu_j_per_step"]) / float(ih4_44["gpu_j_per_step"])
    bf_vs_ih4_dcs = float(bf_44["dcs_rd_gib_per_step"]) / float(ih4_44["dcs_rd_gib_per_step"])
    ih4_gpu_vs_bf = float(ih4_44["gpu_j_per_step"]) / float(bf_44["gpu_j_per_step"])
    l64_vs_ih4_sp = float(ih4_44["med_ms_per_step"]) / float(l64_44["med_ms_per_step"])
    l64_vs_ih4_gpu = float(ih4_44["gpu_j_per_step"]) / float(l64_44["gpu_j_per_step"])
    l64_vs_bf_gpu = float(bf_44["gpu_j_per_step"]) / float(l64_44["gpu_j_per_step"])
    l512_vs_ih4_sp = float(ih4_44["med_ms_per_step"]) / float(l512_44["med_ms_per_step"])
    l512_vs_ih4_gpu = float(ih4_44["gpu_j_per_step"]) / float(l512_44["gpu_j_per_step"])
    peel_44l_ms = float(l512p_44["med_ms_per_step"]) - float(l512_44["med_ms_per_step"])

    by_sa = {(r["shape"], r["arm"]): float(r["med_gpu_us"]) for r in sh_rows}
    peel_shape_all308_ms = 44.0 * (
        (by_sa[("q_proj", "lut4_h512_peel2_fused")] - by_sa[("q_proj", "lut4_h512_fused")])
        + 2.0 * (by_sa[("k_v_proj", "lut4_h512_peel2_fused")] - by_sa[("k_v_proj", "lut4_h512_fused")])
        + (by_sa[("o_proj", "lut4_h512_peel2_fused")] - by_sa[("o_proj", "lut4_h512_fused")])
        + 2.0 * (by_sa[("gate_up", "lut4_h512_peel2_fused")] - by_sa[("gate_up", "lut4_h512_fused")])
        + (by_sa[("down_proj", "lut4_h512_peel2_fused")] - by_sa[("down_proj", "lut4_h512_fused")])
    ) * 1e-3
    peel_shape_down_ms = 44.0 * (
        by_sa[("down_proj", "lut4_h512_peel2_fused")] - by_sa[("down_proj", "lut4_h512_fused")]
    ) * 1e-3

    ab_ih4 = ab["ih4_published"]
    ab_unrot = ab["lut4_unrot_down_rms"]
    ab_peel_rms = ab["lut4_unrot_down_peel2_rms"]
    ab_ls3 = ab["lut4_unrot_down_ls3"]
    ab_peel_ls3 = ab["lut4_unrot_down_peel2_ls3"]
    ab_h64_rms = ab["lut4_h64_nodiag_all154_rms"]
    ab_h64_ls3 = ab["lut4_h64_d64_all154_ls3"]
    ab_h512_ls3 = ab["lut4_h512_d512_all154_ls3"]
    ab_h512_peel = ab["lut4_h512_d512_peel2_ls3"]

    kl_unrot = float(ab_unrot["kl_vs_bf16"])
    kl_ih4 = float(ab_ih4["kl_vs_bf16"])
    kl_peel_rms = float(ab_peel_rms["kl_vs_bf16"])
    kl_ls3 = float(ab_ls3["kl_vs_bf16"])
    kl_peel_ls3 = float(ab_peel_ls3["kl_vs_bf16"])
    kl_h64_rms = float(ab_h64_rms["kl_vs_bf16"])
    kl_h64_ls3 = float(ab_h64_ls3["kl_vs_bf16"])
    kl_h512_ls3 = float(ab_h512_ls3["kl_vs_bf16"])
    kl_h512_peel = float(ab_h512_peel["kl_vs_bf16"])

    kl_ratio = kl_unrot / kl_ih4
    closed_h64_kl = 100.0 * (kl_unrot - kl_h64_ls3) / (kl_unrot - kl_ih4)
    closed_h512_kl = 100.0 * (kl_unrot - kl_h512_ls3) / (kl_unrot - kl_ih4)
    closed_peel_rms_kl = 100.0 * (kl_unrot - kl_peel_rms) / (kl_unrot - kl_ih4)
    closed_ls3_kl = 100.0 * (kl_unrot - kl_ls3) / (kl_unrot - kl_ih4)
    rm_unrot, rm_ih4 = float(ab_unrot["logit_rmse_vs_bf16"]), float(ab_ih4["logit_rmse_vs_bf16"])

    def rm_closed(row: Dict[str, str]) -> float:
        return 100.0 * (rm_unrot - float(row["logit_rmse_vs_bf16"])) / (rm_unrot - rm_ih4)

    rm_h64, rm_h512, rm_h512p, rm_unrot_p = (rm_closed(x) for x in (ab_h64_ls3, ab_h512_ls3, ab_h512_peel, ab_peel_ls3))
    closed_h512p_kl = 100.0 * (kl_unrot - kl_h512_peel) / (kl_unrot - kl_ih4)
    closed_peel_ls3_kl = 100.0 * (kl_unrot - kl_peel_ls3) / (kl_unrot - kl_ih4)
    sqnr_gap = float(ab_ih4["w4_mean_sqnr_db"]) - float(ab_h64_ls3["w4_mean_sqnr_db"])

    rot_arms = (ab_h64_ls3, ab_h512_ls3, ab_h512_peel)
    all_rot_lut4_arms = (ab_h64_rms, ab_h64_ls3, ab_h512_ls3, ab_h512_peel)
    rot_kl_lo = min(float(x["kl_vs_bf16"]) for x in rot_arms)
    rot_kl_hi = max(float(x["kl_vs_bf16"]) for x in rot_arms)
    rot_rm_lo = min(float(x["logit_rmse_vs_bf16"]) for x in rot_arms)
    rot_rm_hi = max(float(x["logit_rmse_vs_bf16"]) for x in rot_arms)
    rot_t1_lo = min(int(x["top1_matches"]) for x in rot_arms)
    rot_t1_hi = max(int(x["top1_matches"]) for x in rot_arms)
    all_rot_l1_lo = min(float(x["loop1_hidden_rel_rmse"]) for x in all_rot_lut4_arms)
    all_rot_l1_hi = max(float(x["loop1_hidden_rel_rmse"]) for x in all_rot_lut4_arms)
    all_rot_l2_lo = min(float(x["loop2_hidden_rel_rmse"]) for x in all_rot_lut4_arms)
    all_rot_l2_hi = max(float(x["loop2_hidden_rel_rmse"]) for x in all_rot_lut4_arms)
    all_rot_amp_lo = min(float(x["loop2_over_loop1_ratio"]) for x in all_rot_lut4_arms)
    all_rot_amp_hi = max(float(x["loop2_over_loop1_ratio"]) for x in all_rot_lut4_arms)

    layer_elems_ring = 6144 * 3072 + 2 * 1024 * 3072 + 3072 * 6144 + 2 * 10752 * 3072 + 3072 * 10752
    layer_w4_b_ring = (layer_elems_ring // 2) + (layer_elems_ring // 64) * 2
    ring16_mib = 16.0 * layer_w4_b_ring / (1024.0 ** 2)
    ring16_gib = ring16_mib / 1024.0
    ring16_slc_x = ring16_mib / 48.0

    tall_shapes = ("q_proj", "o_proj", "gate_up", "down_proj")
    bf_tall_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "bf16_dense" and r["shape"] in tall_shapes]
    ih4_tall_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "ih4_fused" and r["shape"] in tall_shapes]
    l64_tall_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "lut4_h64_fused" and r["shape"] in tall_shapes]
    l512_tall_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "lut4_h512_fused" and r["shape"] in tall_shapes]

    kv_ih4_us = by_sa[("k_v_proj", "ih4_fused")]
    kv_l0_us = by_sa[("k_v_proj", "lut4_fused")]
    kv_l64_us = by_sa[("k_v_proj", "lut4_h64_fused")]
    kv_l512_us = by_sa[("k_v_proj", "lut4_h512_fused")]

    lines: List[str] = []
    lines.append("# Nanbeige4.3-3B on Apple M1 Max Metal: Dual-Loop IH-4 vs Rotated LUT4 (H64, H512, and Peel2)")
    lines.append("")
    lines.append(
        "This study measures activation-side `H_64` fused `IH-4` and rotated `LUT4` 4-bit weights for the "
        "Apache-2.0 dual-loop `Nanbeige/Nanbeige4.3-3B` model (revision `1839e48bbb22c1991b1b7ff53122a26d981fc82d`) "
        "and the Apache-2.0 `ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` checkpoint on Apple M1 Max Metal."
    )
    lines.append("")
    lines.append(
        f"It tests three concrete questions on a third architecture. First, our Tier 1-style `LUT4` arm (1-shot RMS "
        f"scales, `down_proj` not rotated) drops `L21.down_proj` to `{float(l21_down_row['lut4_unrot_down_rms_db']):.2f} dB` "
        f"and has `{kl_ratio:.1f}x` the KL divergence of `IH-4`. No published Tier 1 result is committed here to compare with. Do `H_64 + D_64 + LS3` or `H_512 + D_512 + LS3` close that "
        f"gap across `44` effective recurrent layers?"
    )
    lines.append("")
    lines.append(
        "Second, how does quantization error grow from Loop 1 to Loop 2? Third, how fast do fused Apple7 Metal "
        "`IH-4` and rotated `LUT4` kernels stream Nanbeige's `44` effective layers and untied `W8` head from cold "
        "LPDDR5 DRAM?"
    )
    lines.append("")
    lines.append(
        "Zero model weights are committed to this study directory. All real-weight evaluations stream one layer "
        "at a time from the standard Hugging Face cache without writing a dense quantized checkpoint to disk."
    )
    lines.append("")
    lines.append("## Plain-Language Overview")
    lines.append("")
    lines.append(
        "Nanbeige4.3-3B is a 4.17-billion-parameter dual-loop language model that runs `22` physical SwiGLU "
        "layers twice (`44` effective layer calls) with an untied `166,144 x 3072` output head. All `154` of its "
        "4-bit matrices have input widths divisible by both `64` and `512` (`3072`, `6144`, and `10752`), so both "
        "`H_64` and `H_512` rotations fit without padding."
    )
    lines.append("")
    lines.append(
        "On M1 Max, rotating all `154` matrices with `H_64 + D_64 + LS3` closes "
        f"`{closed_h64_kl:.1f}%` of the KL gap between our Tier 1-style `LUT4` arm and published `IH-4`, but only "
        f"`{rm_h64:.1f}%` of the logit-RMSE gap. `H_512 + D_512 + LS3` closes `{closed_h512_kl:.1f}%` and `{rm_h512:.1f}%`. "
        "Each arm is one run with one diagonal seed."
    )
    lines.append("")
    lines.append(
        f"The `H_64` kernel runs `{l64_vs_ih4_sp:.2f}x` faster per modeled projection-stream step than Metal `IH-4`, with "
        f"`{l64_vs_ih4_gpu:.2f}x` lower `IOReport` GPU energy. That ratio compares codec plus dispatch shape, because "
        "the `LUT4` kernels work on 2 rows per SIMDgroup and `IH-4` on 1."
    )
    lines.append("")
    lines.append(
        f"On the `289`-token chat eval, `IH-4` keeps lower KL (`{kl_ih4:.4f}` vs `{rot_kl_lo:.4f}..{rot_kl_hi:.4f}`), "
        f"lower logit RMSE (`{float(ab_ih4['logit_rmse_vs_bf16']):.4f}` vs `{rot_rm_lo:.4f}..{rot_rm_hi:.4f}`), "
        f"and higher Top-1 (`{int(ab_ih4['top1_matches'])}` vs `{rot_t1_lo}..{rot_t1_hi}/289`), so the "
        "choice between `IH-4` (lower error) and fused `DL3` (`H_64 + D_64 + LUT4`, faster) is a speed-versus-quality trade-off."
    )
    lines.append("")
    lines.append("## Part E: Exact Codec Math, Artifact Digests, and Kernel Checks")
    lines.append("")
    lines.append(
        "The pure-stdlib verifier (`verify_nanbeige_metal_ih4_lut4.py`) proves the exact codec math with its own code and "
        "checks that the committed receipts agree with each other and with this page. It never runs the Metal engine or the "
        "PyTorch runner. It is not a check of the kernels, and a timing or KL value changed consistently everywhere still passes."
    )
    lines.append("")
    lines.append(
        "The digests below were checked by `src/run_nanbeige43_3b_ablation.py`, and the last two bullets report live runs of "
        "`src/nanbeige_metal_ih4_lut4.mm` on the M1 Max:"
    )
    lines.append("")
    lines.append(
        f"- **Exact upstream and published artifacts (`data/nanbeige_artifact_cert.json`):** Both BF16 shards of "
        f"`Nanbeige/Nanbeige4.3-3B` (`{int(cert['logical_params']):,}` parameters) and `model.safetensors` of "
        f"`ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` (`{int(cert['ih4_payload_bytes']):,} B` = "
        f"`{float(cert['ih4_payload_gib']):.4f} GiB` tensor payload inside the `{int(cert['ih4_model_safetensors_bytes']):,} B` "
        f"file, SHA-256 `{str(cert['ih4_model_safetensors_sha256'])[:8]}...`) match pinned digests."
    )
    lines.append(
        f"- **Exact `{int(cert['scored_tokens'])}`-token chat dialogue lock:** The four-turn seed-exchange dialogue "
        f"from `eval_r4_fused_receipt.json` has `{int(cert['dialogue_token_count'])}` token IDs (`{int(cert['scored_tokens'])}` "
        f"scored next-token predictions) and exact digest `{cert['dialogue_ids_sha256']}`."
    )
    lines.append(
        "- **Exact Sylvester `H_64`, `FWHT-512`, `S63`, and `IH-4` integer math:** `verify_nanbeige_metal_ih4_lut4.py` "
        "proves `H_64^T = H_64` and `H_64^2 = I` over all `4,096` rational entries, integer `FWHT-512` orthogonality "
        "(`H_512^T H_512 = 512 I`), exact `S63` binary16 anti-symmetry, and deterministic `IH-4` integer decoding "
        "(`SEED = 0x9E375A5A & 0x3FFFF`, `0` mismatches)."
    )
    lines.append(
        "- **Live `9/9` Metal `selftest` (`K = 3072`):** Both `-DHAVE_M1MAX_SENSE=0` and `=1` builds pass all `9/9` "
        "NaN-hardened live Metal self-tests at Nanbeige's real hidden width `K = 3072` (`ih4_ref`, `ih4_gemv`, "
        "`ih4_unpack`, `lut4_gemv`, `lut4_h64`, `fwht512_reg`, `lut4_h512`, `bf16_gemv`, `w8_head`)."
    )
    lines.append(
        f"- **Live real-weight Metal parity (`data/nanbeige_real_weight_metal_parity.csv`):** Across `{len(par_rows)}/{len(par_rows)}` "
        f"live dispatches covering all `5` W4 projection shapes plus the untied `W8` `lm_head` (`166144x3072`), "
        f"fused Metal kernels match CPU FP32 references to `{par_min_abs:.2e}..{par_max_abs:.2e}` max abs error "
        f"(`rel_rmse <= {par_max_rel:.2e}`)."
    )
    lines.append("")
    lines.append(f"## Part I.1: Dual-Loop 44-Layer Accuracy & {kl_ratio:.2f}x KL Collapse (`289` Tokens, Real Weights)")
    lines.append("")
    lines.append(
        f"All `{len(ab_rows)}` arms ran through all `22` real physical layers twice (`44` effective layers, with "
        f"`model.norm` applied after each loop per `modeling_nanbeige.py`) on M1 Max CPU in PyTorch (`Python "
        f"{renv['python_version']}`, `PyTorch {renv['torch_version']}`). All nine quantized arms share the exact "
        f"same untied `W8` `embed_tokens` (`{float(cert['untied_w8_embed_sqnr_db']):.4f} dB` after BF16 cast) and "
        f"`lm_head` (`{float(cert['untied_w8_lm_head_sqnr_db']):.4f} dB`), isolating the `154` W4 matrices."
    )
    lines.append("")
    lines.append(
        f"Our streaming M1 Max CPU forward pass reproduces the RTX 3080 Laptop receipt closely: BF16 PPL "
        f"`{float(m1c['bf16_ppl']):.2f}` (between RTX 8-tok `{float(rtx['bf16_ppl_8tok']):.2f}` and 1-tok "
        f"`{float(rtx['bf16_ppl_1tok']):.2f}`), published `IH-4` PPL `{float(m1c['ih4_ppl']):.2f}` vs "
        f"`{float(rtx['ih4_ppl_8tok']):.2f}`, Top-1 `{float(m1c['ih4_top1_pct']):.2f}%` vs "
        f"`{float(rtx['ih4_top1_pct_8tok']):.2f}%`, KL `{float(m1c['ih4_kl']):.4f}` vs "
        f"`{float(rtx['ih4_kl_8tok']):.4f}`, and logit RMSE `{float(m1c['ih4_logit_rmse']):.4f}` vs "
        f"`{float(rtx['ih4_logit_rmse_8tok']):.4f}` (`data/nanbeige_44l_ablation_289tok.csv`):"
    )
    lines.append("")
    lines.append(
        "| Arm (`22L x 2`, `289` Tokens) | Payload (`GiB`) | W4 / L21 `down` (`dB`) | "
        "L1 -> L2 Rel RMSE | Top-1 vs BF16 | KL / Target Align (`nats`) | Logit RMSE | Chat PPL | P1 1st Tok |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in ab_rows:
        sq_s = "-" if r["arm"] == "bf16_ref" else f"`{float(r['w4_mean_sqnr_db']):.2f}` / `{float(r['l21_down_proj_sqnr_db']):.2f}`"
        l12_s = "-" if r["arm"] == "bf16_ref" else (
            f"`{float(r['loop1_hidden_rel_rmse']):.4f}` -> `{float(r['loop2_hidden_rel_rmse']):.4f}` "
            f"(`{float(r['loop2_over_loop1_ratio']):.2f}x`)"
        )
        lines.append(
            f"| `{r['arm']}` | `{float(r['payload_gib']):.4f}` | {sq_s} | {l12_s} | "
            f"`{float(r['top1_pct']):.2f}%` (`{int(r['top1_matches'])}/289`) | "
            f"`{float(r['kl_vs_bf16']):.4f}` / `{float(r['target_alignment_nats']):+.4f}` | "
            f"`{float(r['logit_rmse_vs_bf16']):.4f}` | "
            f"`{float(r['ppl']):.2f}` | `{r['p1_first_tok_str']}` |"
        )
    lines.append("")
    lines.append("Key mechanistic findings across all `154` matrices (`data/nanbeige_154_layer_sqnr.csv`):")
    lines.append("")
    lines.append(
        f"- **Severe unrotated `down_proj` failure:** Leaving all `22` `down_proj` layers unrotated with 1-shot RMS "
        f"(`lut4_unrot_down_rms`) drops `L21.mlp.down_proj` to the lowest weight SQNR "
        f"(`{float(l21_down_row['lut4_unrot_down_rms_db']):.2f} dB`, `{float(l21_down_row['max_over_row_rms']):.2f}x` "
        f"crest, kurtosis `{float(l21_down_row['excess_kurtosis']):.2f}`) and `L1.mlp.down_proj` to "
        f"`{float(l1_down_row['lut4_unrot_down_rms_db']):.2f} dB` (`{float(l1_down_row['max_over_row_rms']):.2f}x`), "
        f"spiking KL `{kl_ratio:.2f}x` to `{kl_unrot:.4f}`, cutting Top-1 to `{int(ab_unrot['top1_matches'])}/289` "
        f"(`{float(ab_unrot['top1_pct']):.2f}%`), and flipping `P1` (`17+25`) from `4` to `{ab_unrot['p1_first_tok_str']}`."
    )
    lines.append(
        f"- **KL plus target-alignment identity (`log(PPL_q/PPL_p) = D_KL + target_align`):** Broken "
        f"`lut4_unrot_down_rms` has lower chat PPL (`{float(ab_unrot['ppl']):.2f}`) than BF16 "
        f"(`{float(ab['bf16_ref']['ppl']):.2f}`) because its negative target-alignment "
        f"(`{float(ab_unrot['target_alignment_nats']):+.4f} nats`) overpowers `+{kl_unrot:.4f}` KL "
        f"(same sign on this one-seed `DL3` run, `{float(ab_h64_ls3['target_alignment_nats']):+.4f}` vs `IH-4` "
        f"`{float(ab_ih4['target_alignment_nats']):+.4f}`, seed sensitivity not measured)."
    )
    lines.append(
        f"- **Sub-linear dual-loop drift under rotation:** Across all four rotated `LUT4` arms (including "
        f"`lut4_h64_nodiag_all154_rms`), Pass-2 hidden rel RMSE grows `{all_rot_amp_lo:.2f}x..{all_rot_amp_hi:.2f}x` "
        f"(`{all_rot_l1_lo:.4f}..{all_rot_l1_hi:.4f}` -> `{all_rot_l2_lo:.4f}..{all_rot_l2_hi:.4f}`, matching `IH-4` "
        f"`{float(ab_ih4['loop2_over_loop1_ratio']):.2f}x`) with inter-loop `model.norm` active (not ablation-isolated). "
        f"Unrotated `LUT4` reaches `{float(ab_unrot['loop1_hidden_rel_rmse']):.4f}` at Pass-1 end (not layer-isolated)."
    )
    lines.append(
        f"- **`LS3` beats `Peel2` alone on both metrics:** "
        f"`Peel2` alone closes `{closed_peel_rms_kl:.1f}%` of the KL gap (`{kl_peel_rms:.4f}`), while `LS3` (`0 B` extra) "
        f"closes `{closed_ls3_kl:.1f}%` (`{kl_ls3:.4f}`). Logit RMSE falls from `{rm_unrot:.4f}` to "
        f"`{float(ab_peel_rms['logit_rmse_vs_bf16']):.4f}` and `{float(ab_ls3['logit_rmse_vs_bf16']):.4f}`."
    )
    lines.append(
        f"- **How much of the gap rotation closes depends on the metric:** `H_64 + D_64 + LS3` closes `{closed_h64_kl:.1f}%` on KL and "
        f"`{rm_h64:.1f}%` on logit RMSE. `H_512 + D_512 + LS3` closes `{closed_h512_kl:.1f}%` and `{rm_h512:.1f}%`, and `+Peel2` closes "
        f"`{closed_h512p_kl:.1f}%` and `{rm_h512p:.1f}%`."
    )
    lines.append(
        f"- **On logit RMSE an unrotated arm beats all three:** `lut4_unrot_down_peel2_ls3` leaves `down_proj` unrotated and reaches "
        f"`{float(ab_peel_ls3['logit_rmse_vs_bf16']):.4f}` (`{rm_unrot_p:.1f}%` closed) against `{rot_rm_lo:.4f}..{rot_rm_hi:.4f}` for the "
        f"rotated `LS3` arms. On KL it is worse (`{kl_peel_ls3:.4f}`, `{closed_peel_ls3_kl:.1f}%` closed)."
    )
    lines.append(
        f"- **Rotated arms in detail:** Rotating all `154` matrices with `H_64 + D_64 + LS3` reaches "
        f"`KL {kl_h64_ls3:.4f}` (`{int(ab_h64_ls3['top1_matches'])}/289` Top-1, `L21` `{float(ab_h64_ls3['l21_down_proj_sqnr_db']):.2f} dB`), "
        f"and `H_512 + D_512 + LS3` reaches `KL {kl_h512_ls3:.4f}` (`{int(ab_h512_ls3['top1_matches'])}/289` Top-1)."
    )
    lines.append(
        f"- **One diagonal seed per rotated arm, and a speed-versus-quality trade-off:** The spread among the three rotated `LS3` "
        f"arms (`{rot_kl_lo:.4f}..{rot_kl_hi:.4f}` KL, `{rot_t1_lo}..{rot_t1_hi}/289` Top-1, "
        f"`{rot_rm_lo:.4f}..{rot_rm_hi:.4f}` RMSE) comes from one seed and `289` tokens. We did not measure seed sensitivity, so we do not rank them. At `{float(ab_ih4['payload_gib']):.4f} GiB`, "
        f"`IH-4` keeps a `+{sqnr_gap:.2f} dB` W4 SQNR edge (`{float(ab_ih4['w4_mean_sqnr_db']):.2f}` vs "
        f"`{float(ab_h64_ls3['w4_mean_sqnr_db']):.2f} dB`), lower KL (`{kl_ih4:.4f}`), and lower RMSE (`{float(ab_ih4['logit_rmse_vs_bf16']):.4f}`)."
    )
    lines.append("")
    lines.append("## Part I.2: Live M1 Max Metal Bandwidth, Modeled 44L Projection Stream, and Energy")
    lines.append("")
    lines.append(
        f"All `{sum(p6_all)}/{total_timed}` timed rows (`{len(d44_rows)}` modeled 44L rows + `{len(sh_rows)}` "
        "per-shape rows) ran on Apple M1 Max (`MacBookPro18,2`, 32-core Apple7 GPU, 48 MiB SLC, 64 GiB LPDDR5, "
        f"AC power) one job at a time under a local benchmark lock, with fail-closed `GPUPH P6 = 1` (`{min_mhz:.1f}..{max_mhz:.1f} MHz`), "
        "`smc_fallback = 0`, and `0` rejected SMC reads."
    )
    lines.append("")
    lines.append(
        "Headline energy comparisons use the repeatable `120 Hz` `IOReport` GPU energy counter. Because each burst "
        "captures only `2` to `3` `1 Hz` `AppleSMC` ticks, board-level `PSTR` and `PHPC + PMVR` rail sums have "
        "high run-to-run variance and are logged as secondary telemetry (`PHPC + PMVR` exceeds `PSTR` on "
        f"`{total_rail_gt}/{total_timed}` rows: `{rail_gt_pstr_44}/{len(d44_rows)}` 44L and "
        f"`{rail_gt_pstr_sh}/{len(sh_rows)}` shape rows)."
    )
    lines.append("")
    lines.append("### 1. Modeled 44-Effective-Layer (`22L x 2`) + Untied `lm_head` Stream (`data/nanbeige_metal_44l_stream.csv`)")
    lines.append("")
    lines.append(
        f"Each modeled projection-stream step in `run_bench_44l` dispatches `308` W4 projections (`44` effective "
        f"layers x `7` projections) plus the untied `W8` `(166144, 3072)` `lm_head` on constant rotating buffers "
        f"with a fixed input vector (`{float(ih4_44['logical_gib']):.4f} GiB/step` logical traffic vs "
        f"`{float(bf_44['logical_gib']):.4f} GiB/step` BF16, excluding RMSNorm, KV attention, and SwiGLU ops)."
    )
    lines.append("")
    lines.append(
        "Because this synthetic harness omits attention, normalization, and activations, all timings and energies "
        "are reported per modeled projection-stream step (`ms/step`, `steps/s`, `GPU J/step`, `GiB/step`) rather "
        "than full end-to-end token generation."
    )
    lines.append("")
    lines.append(
        "Activation-side `ih4_fused` shares `H_64` across `(q, k, v)` and `(gate, up)` (`176` `fwht64` "
        "dispatches/step), while rotated `LUT4` applies independent per-matrix diagonals (`308` dispatches/step)."
    )
    lines.append("")
    lines.append(
        f"Even though Nanbeige reuses `22` physical layers twice, its unique W4 layer footprint (`1.56 GiB` = "
        f"`33.2x` M1 Max's 48 MiB SLC, and `5.87 GiB` = `125x` SLC in BF16) prevents inter-loop SLC caching. Our `16`-layer "
        f"rotating W4 ring (`{ring16_gib:.3f} GiB` = `{ring16_mib:,.2f} MiB` = `{ring16_slc_x:.1f}x` SLC, `1.62 GiB` total RSS "
        f"with `lm_head`, vs `1.75 GiB` BF16) confirms `SLC = {min_slc:.2f}%..{max_slc:.2f}%` on all fused arms:"
    )
    lines.append("")
    lines.append(
        "| 44L Metal Arm | Logical (`GiB/step`) | Median (`ms/step`) | Rate (`steps/s`) | vs BF16 | "
        "Eff (`GB/s`) | DCS RD (`GiB/step`) / SLC | Energy (`J/step` GPU / PSTR / Rail) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in d44_rows:
        lines.append(
            f"| `{r['arm']}` | `{float(r['logical_gib']):.4f}` | `{float(r['med_ms_per_step']):.2f}` | "
            f"`{float(r['steps_per_s']):.2f}` | `{float(r['speedup_vs_bf16']):.2f}x` | "
            f"`{float(r['eff_gb_s']):.1f}` | `{float(r['dcs_rd_gib_per_step']):.3f}` / "
            f"`{float(r['group13_slc_hit_rate']) * 100.0:.2f}%` | "
            f"`{float(r['gpu_j_per_step']):.3f}` / `{float(r['smc_pstr_j_per_step']):.3f}` / "
            f"`{float(r['smc_soc_j_per_step']):.3f}` |"
        )
    lines.append("")
    lines.append(
        f"- **Activation-side fused `IH-4` eliminates materialization overhead:** Sharing `fwht64` across `(q, k, v)` "
        f"and `(gate, up)` plus register-only decoding (`ih4_fused`) runs `{ih4_vs_unp_sp:.2f}x` faster than unfused "
        f"`ih4_unpacked_bf16` (`{float(ih4_44['med_ms_per_step']):.2f}` vs `{float(unp_44['med_ms_per_step']):.2f} ms/step`), "
        f"cuts DRAM reads `{ih4_vs_unp_dcs:.2f}x`, and cuts `IOReport` GPU energy `{ih4_vs_unp_gpu:.2f}x`."
    )
    lines.append(
        f"- **Per-block decode overhead still limits `IH-4` on Apple7:** Although `ih4_fused` cuts DRAM reads "
        f"`{bf_vs_ih4_dcs:.2f}x` below BF16, its overall per-block decode, bit-unpack, and ALU overhead caps "
        f"effective bandwidth at `{float(ih4_44['eff_gb_s']):.1f} GB/s` and raises `IOReport` GPU energy "
        f"`{ih4_gpu_vs_bf:.2f}x` above BF16 (`{float(ih4_44['gpu_j_per_step']):.3f}` vs "
        f"`{float(bf_44['gpu_j_per_step']):.3f} GPU J/step`)."
    )
    lines.append(
        f"- **Rotated `LUT4` kernels are faster and use less GPU energy in this harness:** `lut4_h64_fused` runs in "
        f"`{float(l64_44['med_ms_per_step']):.2f}` vs `{float(ih4_44['med_ms_per_step']):.2f} ms/step` "
        f"(`{float(l64_44['steps_per_s']):.2f} steps/s`, `{float(l64_44['speedup_vs_bf16']):.2f}x` BF16, "
        f"`{l64_vs_ih4_sp:.2f}x` faster than `ih4_fused`) at `{float(l64_44['eff_gb_s']):.1f} GB/s`, with "
        f"`{l64_vs_ih4_gpu:.2f}x` lower GPU energy than `IH-4` (`{float(l64_44['gpu_j_per_step']):.3f}` vs "
        f"`{float(ih4_44['gpu_j_per_step']):.3f} GPU J/step`) and `{l64_vs_bf_gpu:.2f}x` lower than BF16."
    )
    lines.append(
        f"- **What the `{l64_vs_ih4_sp:.2f}x` compares:** It is codec plus dispatch shape, not codec alone. `LUT4` kernels handle 2 rows per "
        "SIMDgroup and `ih4_fused` handles 1. That difference may be part of the ratio on every shape. We did not run a 1-row `LUT4` kernel."
    )
    lines.append(
        f"- **`FWHT-512` and `Peel2` overhead:** Zero-TGEM `lut4_h512_fused` reaches "
        f"`{float(l512_44['steps_per_s']):.2f} steps/s` (`{l512_vs_ih4_sp:.2f}x` `IH-4`, `{l512_vs_ih4_gpu:.2f}x` "
        f"lower GPU energy). Adding `Peel2` across all `308` W4 dispatches adds `+{peel_44l_ms:.3f} ms/step` "
        f"(`+{peel_shape_all308_ms:.3f} ms/step` implied from per-shape medians, and `+{peel_shape_down_ms:.3f} ms/step` "
        f"`down_proj`-only, within timing noise)."
    )
    lines.append("")
    lines.append("### 2. Per-Shape Cold-DRAM Bandwidth & Narrow-GQA Occupancy (`data/nanbeige_metal_shape_bandwidth.csv`)")
    lines.append("")
    lines.append(
        f"Across the four tall W4 shapes (`q_proj`, `o_proj`, `gate_up`, `down_proj`, `>220 MiB` cold rings), "
        f"dense BF16 sustains `{min(bf_tall_gbs):.1f}..{max(bf_tall_gbs):.1f} GB/s`, fused `IH-4` sustains "
        f"`{min(ih4_tall_gbs):.1f}..{max(ih4_tall_gbs):.1f} GB/s`, `lut4_h64_fused` sustains "
        f"`{min(l64_tall_gbs):.1f}..{max(l64_tall_gbs):.1f} GB/s`, and `lut4_h512_fused` sustains "
        f"`{min(l512_tall_gbs):.1f}..{max(l512_tall_gbs):.1f} GB/s`."
    )
    lines.append("")
    lines.append(
        f"On narrow GQA `k_v_proj` (`1024x3072`), 1-row-per-SIMDgroup `ih4_fused` (`256` threadgroups = `8` "
        f"TGs/core, `{kv_ih4_us:.2f} us`) beats 2-row-per-SIMDgroup `lut4_fused` (`128` TGs = `4` TGs/core, "
        f"`{kv_l0_us:.2f} us`), `lut4_h64_fused` (`{kv_l64_us:.2f} us`), and `lut4_h512_fused` (`{kv_l512_us:.2f} us`). "
        "The likely cause is the 1-row vs 2-row dispatch shape, since the order flips only on this narrow matrix. "
        "This study did not sweep a 1-row `LUT4` kernel, so that is not proven:"
    )
    lines.append("")
    lines.append(
        "| Shape (`R x K`) | Arm | Median (`us`) | Eff (`GB/s`) | vs BF16 | DCS RD (`MiB`) / SLC | "
        "Energy (`mJ` GPU / PSTR) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in sh_rows:
        lines.append(
            f"| `{r['shape']}` (`{int(r['R'])}x{int(r['K'])}`) | `{r['arm']}` | `{float(r['med_gpu_us']):.2f}` | "
            f"`{float(r['eff_gb_s']):.1f}` | `{float(r['speedup_vs_bf16']):.2f}x` | "
            f"`{float(r['dcs_rd_mib']):.2f}` / `{float(r['group13_slc_hit_rate']) * 100.0:.2f}%` | "
            f"`{float(r['gpu_mj']):.3f}` / `{float(r['smc_pstr_mj']):.3f}` |"
        )
    lines.append("")
    lines.append("### 3. Live Metal Real-Weight Parity (`data/nanbeige_real_weight_metal_parity.csv`)")
    lines.append("")
    lines.append(
        "Each row runs the live Metal kernel directly on packed weights from `Nanbeige/Nanbeige4.3-3B` or "
        "`ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4` against an FP32 CPU reference:"
    )
    lines.append("")
    lines.append("| Real Nanbeige Tensor | Metal Mode | Shape | Max Abs Err | RMSE | Ref RMS | Rel RMSE |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for r in par_rows:
        lines.append(
            f"| `{r['tensor']}` | `{r['mode']}` | `{int(r['R'])}x{int(r['K'])}` | "
            f"`{float(r['max_abs_err']):.2e}` | `{float(r['rmse']):.2e}` | "
            f"`{float(r['ref_rms']):.2e}` | `{float(r['rel_rmse']):.2e}` |"
        )
    lines.append("")
    lines.append("## Reproducing and Verifying")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. Offline verification (12-file SHA-256 manifest + 3-mode -I parity + 63/63 fault-test)")
    lines.append("./r4.sh")
    lines.append("")
    lines.append("# 2. Portable build + live 9/9 Metal selftest (K=3072) without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)")
    lines.append("make SENSE_DIR=/nonexistent build")
    lines.append("../bin/nanbeige_metal_ih4_lut4 selftest")
    lines.append("```")
    lines.append("")
    lines.append(
        "The benchmarks need the MIT telemetry helper from the `sense` repository. It is not on the `sense` main branch yet, "
        "so fetch it by commit. Without it `make build` prints a warning and `bench_44l` stops with an error."
    )
    lines.append("")
    lines.append("```bash")
    lines.append("# 3. Full build + live 9/9 Metal selftest (K=3072) with IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)")
    lines.append('SENSE="$(mktemp -d)/sense"')
    lines.append('git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"')
    lines.append('git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b')
    lines.append('git -C "$SENSE" checkout FETCH_HEAD')
    lines.append('make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build')
    lines.append("../bin/nanbeige_metal_ih4_lut4 selftest")
    lines.append("")
    lines.append("# 4. Replay the 44L projection stream and the per-shape sweep into scratch files (requires idle GPU)")
    lines.append("../bin/nanbeige_metal_ih4_lut4 bench_44l ../bin/replay_44l.csv")
    lines.append("../bin/nanbeige_metal_ih4_lut4 bench_shapes ../bin/replay_shapes.csv")
    lines.append("")
    lines.append("# 5. Rerun the 289-token CPU accuracy arms and the live Metal parity rows into a scratch folder")
    lines.append("#    --lock-sh is optional: a wrapper script that runs GPU jobs one at a time")
    lines.append(f"python3 -m pip install torch=={renv['torch_version']} numpy safetensors")
    lines.append("hf download Nanbeige/Nanbeige4.3-3B --revision 1839e48bbb22c1991b1b7ff53122a26d981fc82d")
    lines.append("hf download ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4 --revision 2cbcc0370a14e324f1beb58abc16e58d0d5ba527")
    lines.append("python3 src/run_nanbeige43_3b_ablation.py --out-dir ../bin/replay --metal-bin ../bin/nanbeige_metal_ih4_lut4")
    lines.append("```")
    lines.append("")
    lines.append("Compiled binaries live in `../bin/` so zero binaries or weight files reside inside this study directory.")
    lines.append("")
    return "\n".join(lines)


def run_verification(root_dir: Path) -> Tuple[int, Dict[str, object]]:
    data_dir = root_dir / "data"
    errors: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # ---------------- Part E Exact Math ----------------
    math_res = verify_exact_math()
    check(bool(math_res["h64_symmetric_exact"]), "H_64 symmetry failed")
    check(bool(math_res["h64_orthogonal_exact"]), "H_64 orthogonality failed")
    check(bool(math_res["fwht512_exact_int_orth"]), "FWHT-512 integer orthogonality failed")
    check(bool(math_res["s63_f16_exact_antisymmetric"]), "S63 binary16 anti-symmetry failed")
    check(math_res["ih4_4step_u32_mismatches"] == 0, "IH-4 4-step u32 mismatch")

    # ---------------- Manifest & Exact Coverage Gate ----------------
    sha_path = root_dir / "SHA256SUMS"
    check(sha_path.exists(), "missing SHA256SUMS")
    manifest_entries: Dict[str, str] = {}
    if sha_path.exists():
        for ln_no, raw in enumerate(sha_path.read_text(encoding="utf-8").splitlines(), 1):
            m = re.match(r"^([0-9a-f]{64})  (\S+)$", raw)
            check(m is not None, f"SHA256SUMS malformed line {ln_no}: {raw!r}")
            if m:
                dig, rel = m.group(1), m.group(2)
                check(rel not in manifest_entries, f"duplicate SHA256SUMS entry {rel}")
                manifest_entries[rel] = dig
                fp = root_dir / rel
                check(fp.exists(), f"SHA256SUMS target missing: {rel}")
                if fp.exists():
                    check(sha256_file(fp) == dig, f"SHA256SUMS digest mismatch on {rel}")
    check(
        frozenset(manifest_entries.keys()) == EXPECTED_SHA256_ENTRIES,
        f"SHA256SUMS file set mismatch: missing={sorted(EXPECTED_SHA256_ENTRIES - frozenset(manifest_entries))} "
        f"extra={sorted(frozenset(manifest_entries) - EXPECTED_SHA256_ENTRIES)}",
    )

    # ---------------- Data Checks ----------------
    cert_path = data_dir / "nanbeige_artifact_cert.json"
    check(cert_path.exists(), "missing data/nanbeige_artifact_cert.json")
    cert: Dict[str, object] = {}
    if cert_path.exists():
        try:
            loaded = loads_json_no_dupes(cert_path.read_text(encoding="utf-8"))
            check(isinstance(loaded, dict), "cert JSON root must be an object")
            if isinstance(loaded, dict):
                cert = loaded
        except ValueError as exc:
            check(False, f"cert JSON parse failed: {exc}")

    expected_cert_keys = frozenset({
        "upstream_repo", "upstream_revision", "upstream_license",
        "upstream_shard_count", "upstream_shard_sha256",
        "ih4_repo", "ih4_license", "ih4_model_safetensors_sha256",
        "ih4_model_safetensors_bytes", "ih4_payload_bytes", "ih4_payload_gib",
        "logical_params", "num_physical_layers", "num_loops", "effective_layers",
        "w4_matrix_count", "all_154_k_div_512",
        "untied_w8_embed_sqnr_db", "untied_w8_lm_head_sqnr_db",
        "dialogue_token_count", "scored_tokens", "dialogue_ids_sha256",
        "rtx3080_receipt_reference", "m1max_cpu_reproduction", "runtime_env",
    })
    check(frozenset(cert.keys()) == expected_cert_keys, f"cert key set mismatch: {sorted(cert.keys())}")
    check(cert.get("upstream_repo") == "Nanbeige/Nanbeige4.3-3B", "bad upstream_repo")
    check(cert.get("upstream_revision") == EXPECTED_UPSTREAM_REV, "bad upstream_revision")
    check(cert.get("upstream_license") == "Apache-2.0", "bad upstream_license")
    check(cert.get("upstream_shard_count") == 2, "bad upstream_shard_count")
    check(cert.get("upstream_shard_sha256") == EXPECTED_UPSTREAM_SHARDS, "bad upstream_shard_sha256")
    check(cert.get("ih4_repo") == "ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4", "bad ih4_repo")
    check(cert.get("ih4_license") == "Apache-2.0", "bad ih4_license")
    check(cert.get("ih4_model_safetensors_sha256") == EXPECTED_IH4_SHA256, "bad ih4_model_safetensors_sha256")
    check(cert.get("ih4_model_safetensors_bytes") == EXPECTED_IH4_FILE_BYTES, "bad ih4_model_safetensors_bytes")
    check(cert.get("ih4_payload_bytes") == EXPECTED_IH4_PAYLOAD_BYTES, "bad ih4_payload_bytes")
    check(abs(float(cert.get("ih4_payload_gib", 0.0)) - EXPECTED_IH4_PAYLOAD_BYTES / (1024.0 ** 3)) <= 1e-5, "bad ih4_payload_gib")
    check(cert.get("logical_params") == 4_169_800_704, "bad logical_params")
    check(cert.get("num_physical_layers") == 22 and cert.get("num_loops") == 2 and cert.get("effective_layers") == 44, "bad loop geometry")
    check(cert.get("w4_matrix_count") == 154 and cert.get("all_154_k_div_512") is True, "bad w4_matrix_count")
    emb_w8_db = float(cert.get("untied_w8_embed_sqnr_db", float("nan")))
    lm_w8_db = float(cert.get("untied_w8_lm_head_sqnr_db", float("nan")))
    check(math.isfinite(emb_w8_db) and 43.0 < emb_w8_db < 46.0, f"bad untied_w8_embed_sqnr_db={emb_w8_db}")
    check(math.isfinite(lm_w8_db) and 43.0 < lm_w8_db < 46.0, f"bad untied_w8_lm_head_sqnr_db={lm_w8_db}")
    check(cert.get("dialogue_token_count") == 290 and cert.get("scored_tokens") == 289, "bad dialogue token count")
    check(cert.get("dialogue_ids_sha256") == EXPECTED_DIALOGUE_SHA256, "bad dialogue_ids_sha256")

    rtx = cert.get("rtx3080_receipt_reference", {})
    check(isinstance(rtx, dict) and frozenset(rtx.keys()) == frozenset(EXPECTED_RTX_RECEIPT.keys()), "rtx3080_receipt_reference key mismatch")
    if isinstance(rtx, dict):
        for rk, rv in EXPECTED_RTX_RECEIPT.items():
            check(rk in rtx and abs(float(rtx[rk]) - rv) <= 1e-6, f"rtx3080_receipt_reference.{rk} mismatch")

    m1c = cert.get("m1max_cpu_reproduction", {})
    exp_m1c_keys = frozenset({
        "bf16_ppl", "ih4_ppl", "ih4_top1_pct", "ih4_kl",
        "ih4_logit_rmse", "ih4_w4_mean_sqnr_db", "ih4_l21_down_sqnr_db",
    })
    check(isinstance(m1c, dict) and frozenset(m1c.keys()) == exp_m1c_keys, "m1max_cpu_reproduction key mismatch")

    renv = cert.get("runtime_env", {})
    ver_re = re.compile(r"^\d+\.\d+(\.\d+)?$")
    check(isinstance(renv, dict) and frozenset(renv.keys()) == frozenset({"python_version", "torch_version"}), "runtime_env key mismatch")
    if isinstance(renv, dict):
        check(ver_re.match(str(renv.get("python_version", ""))) is not None, "bad python_version")
        check(ver_re.match(str(renv.get("torch_version", ""))) is not None, "bad torch_version")

    def load_csv(fn: str) -> List[Dict[str, str]]:
        p = data_dir / fn
        check(p.exists(), f"missing data/{fn}")
        exp_hdr = EXPECTED_CSV_HEADERS[fn]
        rows: List[Dict[str, str]] = []
        with p.open("r", encoding="utf-8", newline="") as f:
            rdr = csv.reader(f)
            hdr = next(rdr, None)
            check(hdr == exp_hdr, f"{fn} header mismatch: got {hdr}")
            if hdr != exp_hdr:
                return []
            for ri, raw_row in enumerate(rdr, 1):
                check(len(raw_row) == len(exp_hdr), f"{fn} row {ri} ragged column count {len(raw_row)} != {len(exp_hdr)}")
                if len(raw_row) == len(exp_hdr):
                    rows.append(dict(zip(exp_hdr, raw_row)))
        return rows

    # 1. nanbeige_154_layer_sqnr.csv (154 rows)
    s154_rows = load_csv("nanbeige_154_layer_sqnr.csv")
    check(len(s154_rows) == 154, f"expected 154 layer SQNR rows, got {len(s154_rows)}")
    s154_seen = set()
    sqnr_cols = [f"{a}_db" for a in EXPECTED_ABLATION_ARMS[1:]]
    for idx, r in enumerate(s154_rows, 1):
        for k, v in r.items():
            if k == "proj":
                continue
            check(math.isfinite(float(v)), f"s154 row {idx} non-finite {k}={v}")
        ly = int(r["layer"])
        pr = r["proj"]
        check(0 <= ly < 22 and pr in EXPECTED_PROJ_SHAPES, f"s154 row {idx} bad layer/proj")
        s154_seen.add((ly, pr))
        exp_r, exp_k = EXPECTED_PROJ_SHAPES[pr]
        check(int(r["R"]) == exp_r and int(r["K"]) == exp_k, f"s154 row {idx} bad R/K")
        crest = float(r["max_over_row_rms"])
        kurt = float(r["excess_kurtosis"])
        check(0.0 < float(r["absmax"]) < 20.0, f"s154 row {idx} absmax out of range")
        check(1.0 < crest and crest * crest <= float(exp_k), f"s154 row {idx} crest={crest} violates 1 < crest <= sqrt(K)")
        check(-2.0 <= kurt <= float(exp_k), f"s154 row {idx} excess_kurtosis={kurt} out of [-2, K]")
        check(0.0 <= float(r["pct_gt_10x_rms"]) <= float(r["pct_gt_5x_rms"]) <= 100.0, f"s154 row {idx} pct order bad")
        for col in sqnr_cols:
            val = float(r[col])
            check(15.0 < val < 30.0, f"s154 row {idx} {col}={val} out of range")
    check(len(s154_seen) == 154, f"expected 154 unique (layer, proj), got {len(s154_seen)}")
    l21_candidates = [r for r in s154_rows if int(r["layer"]) == 21 and r["proj"] == "mlp.down_proj"]
    l21_down = l21_candidates[0] if l21_candidates else None
    if l21_down is not None and len(s154_rows) == 154:
        min_unrot_row = min(s154_rows, key=lambda r: float(r["lut4_unrot_down_rms_db"]))
        check(
            int(min_unrot_row["layer"]) == 21 and min_unrot_row["proj"] == "mlp.down_proj",
            "expected L21.mlp.down_proj to be minimum unrotated LUT4 SQNR matrix",
        )
        check(
            19.0 < float(l21_down["lut4_unrot_down_rms_db"]) < 19.5
            and float(l21_down["max_over_row_rms"]) > 25.0
            and float(l21_down["excess_kurtosis"]) > 4.0,
            "L21 down_proj outlier check failed",
        )

    # 2. nanbeige_44l_ablation_289tok.csv (10 rows, cross-checked against s154 & cert)
    ab_rows = load_csv("nanbeige_44l_ablation_289tok.csv")
    ab_ok_keys = ([r["arm"] for r in ab_rows] == EXPECTED_ABLATION_ARMS)
    check(ab_ok_keys, "ablation arm order/set mismatch")
    ab_by_arm: Dict[str, Dict[str, str]] = {}
    if ab_ok_keys and l21_down is not None and len(s154_rows) == 154:
        bf_ab = ab_rows[0]
        bf_ppl = float(bf_ab["ppl"])
        bf_nll = float(bf_ab["nll_sum"])
        total_params = 4_169_800_704
        peel2_down_bytes = 22 * 3072 * 12
        exp_payloads = {
            "bf16_ref": total_params * 2,
            "ih4_published": EXPECTED_IH4_PAYLOAD_BYTES,
            "lut4_unrot_down_rms": EXPECTED_IH4_PAYLOAD_BYTES,
            "lut4_unrot_down_peel2_rms": EXPECTED_IH4_PAYLOAD_BYTES + peel2_down_bytes,
            "lut4_unrot_down_ls3": EXPECTED_IH4_PAYLOAD_BYTES,
            "lut4_unrot_down_peel2_ls3": EXPECTED_IH4_PAYLOAD_BYTES + peel2_down_bytes,
            "lut4_h64_nodiag_all154_rms": EXPECTED_IH4_PAYLOAD_BYTES,
            "lut4_h64_d64_all154_ls3": EXPECTED_IH4_PAYLOAD_BYTES,
            "lut4_h512_d512_all154_ls3": EXPECTED_IH4_PAYLOAD_BYTES,
            "lut4_h512_d512_peel2_ls3": EXPECTED_IH4_PAYLOAD_BYTES + peel2_down_bytes,
        }
        for idx, r in enumerate(ab_rows, 1):
            for k, v in r.items():
                if k in ("arm", "p1_first_tok_str"):
                    continue
                check(math.isfinite(float(v)), f"ablation row {idx} non-finite {k}={v}")
            arm = r["arm"]
            ab_by_arm[arm] = r
            pb = int(r["payload_bytes"])
            check(pb == exp_payloads[arm], f"ablation {arm} payload_bytes={pb} != {exp_payloads[arm]}")
            check(abs(float(r["payload_gib"]) - pb / (1024.0 ** 3)) <= 1e-3, f"ablation {arm} payload_gib mismatch")
            check(int(r["nonfinite_logits"]) == 0, f"ablation {arm} nonfinite_logits != 0")
            nll = float(r["nll_sum"])
            ppl = float(r["ppl"])
            check(abs(math.exp(nll / 289.0) - ppl) <= 1e-3, f"ablation {arm} ppl != exp(nll_sum/289)")
            check(abs((ppl / bf_ppl - 1.0) * 100.0 - float(r["ppl_delta_pct"])) <= 0.02, f"ablation {arm} ppl_delta_pct mismatch")
            lpr = float(r["log_ppl_ratio_nats"])
            tal = float(r["target_alignment_nats"])
            kl_v = float(r["kl_vs_bf16"])
            check(abs(lpr - (nll - bf_nll) / 289.0) <= 1e-5, f"ablation {arm} log_ppl_ratio_nats mismatch")
            check(abs(lpr - (kl_v + tal)) <= 1e-5, f"ablation {arm} log_ppl_ratio != kl + target_alignment")
            t1 = int(r["top1_matches"])
            check(0 <= t1 <= 289 and abs(100.0 * t1 / 289.0 - float(r["top1_pct"])) <= 0.02, f"ablation {arm} top1 mismatch")
            l1_r, l2_r, amp = float(r["loop1_hidden_rel_rmse"]), float(r["loop2_hidden_rel_rmse"]), float(r["loop2_over_loop1_ratio"])
            c1, c2 = float(r["loop1_hidden_cos"]), float(r["loop2_hidden_cos"])
            check(0.0 < c1 <= 1.000001 and 0.0 < c2 <= 1.000001, f"ablation {arm} cosine out of range")
            if arm == "bf16_ref":
                check(
                    t1 == 289 and float(r["kl_vs_bf16"]) == 0.0 and float(r["logit_rmse_vs_bf16"]) == 0.0
                    and l1_r == 0.0 and l2_r == 0.0 and amp == 0.0 and r["p1_first_tok_str"] == "4",
                    "bf16_ref baseline bad",
                )
            else:
                check(0.0 < float(r["kl_vs_bf16"]) < 5.0 and 0.0 < float(r["logit_rmse_vs_bf16"]) < 10.0, f"ablation {arm} kl/rmse out of range")
                check(0.0 < l1_r < 2.0 and 0.0 < l2_r < 2.0 and abs(l2_r / l1_r - amp) <= 1e-3, f"ablation {arm} loop1/2 mismatch")
                col = f"{arm}_db"
                all_v = [float(x[col]) for x in s154_rows]
                dn_v = [float(x[col]) for x in s154_rows if x["proj"] == "mlp.down_proj"]
                ot_v = [float(x[col]) for x in s154_rows if x["proj"] != "mlp.down_proj"]
                l21_v = float(l21_down[col])
                check(abs(sum(all_v) / 154.0 - float(r["w4_mean_sqnr_db"])) <= 0.002, f"ablation {arm} w4_mean cross-check failed")
                check(abs(sum(dn_v) / 22.0 - float(r["down_proj_mean_sqnr_db"])) <= 0.002, f"ablation {arm} down_proj mean cross-check failed")
                check(abs(sum(ot_v) / 132.0 - float(r["other_w4_mean_sqnr_db"])) <= 0.002, f"ablation {arm} other mean cross-check failed")
                check(abs(l21_v - float(r["l21_down_proj_sqnr_db"])) <= 0.002, f"ablation {arm} l21_down cross-check failed")
                check(abs(min(all_v) - float(r["min_w4_sqnr_db"])) <= 0.002, f"ablation {arm} min_w4 cross-check failed")

        # Cross-check cert m1max_cpu_reproduction against ablation CSV & RTX 3080 receipt closeness
        if isinstance(m1c, dict) and frozenset(m1c.keys()) == exp_m1c_keys:
            ih4_ab = ab_by_arm["ih4_published"]
            check(abs(float(m1c["bf16_ppl"]) - bf_ppl) <= 1e-4, "cert bf16_ppl mismatch")
            check(abs(float(m1c["ih4_ppl"]) - float(ih4_ab["ppl"])) <= 1e-4, "cert ih4_ppl mismatch")
            check(abs(float(m1c["ih4_top1_pct"]) - float(ih4_ab["top1_pct"])) <= 1e-4, "cert ih4_top1_pct mismatch")
            check(abs(float(m1c["ih4_kl"]) - float(ih4_ab["kl_vs_bf16"])) <= 1e-6, "cert ih4_kl mismatch")
            check(abs(float(m1c["ih4_logit_rmse"]) - float(ih4_ab["logit_rmse_vs_bf16"])) <= 1e-4, "cert ih4_logit_rmse mismatch")
            check(abs(float(m1c["ih4_w4_mean_sqnr_db"]) - float(ih4_ab["w4_mean_sqnr_db"])) <= 1e-4, "cert ih4_w4_mean_sqnr_db mismatch")
            check(abs(float(m1c["ih4_l21_down_sqnr_db"]) - float(ih4_ab["l21_down_proj_sqnr_db"])) <= 1e-4, "cert ih4_l21_down_sqnr_db mismatch")
            if isinstance(rtx, dict) and frozenset(rtx.keys()) == frozenset(EXPECTED_RTX_RECEIPT.keys()):
                check(float(rtx["bf16_ppl_8tok"]) <= bf_ppl <= float(rtx["bf16_ppl_1tok"]), "BF16 PPL outside RTX 8-tok..1-tok bracket")
                check(abs(float(ih4_ab["ppl"]) - float(rtx["ih4_ppl_8tok"])) < 1.0, "IH-4 PPL diverges from RTX receipt")
                check(abs(float(ih4_ab["top1_pct"]) - float(rtx["ih4_top1_pct_8tok"])) < 3.0, "IH-4 Top-1 diverges from RTX receipt")
                check(abs(float(ih4_ab["kl_vs_bf16"]) - float(rtx["ih4_kl_8tok"])) < 0.01, "IH-4 KL diverges from RTX receipt")
                check(abs(float(ih4_ab["logit_rmse_vs_bf16"]) - float(rtx["ih4_logit_rmse_8tok"])) < 0.05, "IH-4 RMSE diverges from RTX receipt")

        # Fixed-prose directional invariants for Part I.1
        kl_unrot_v = float(ab_by_arm["lut4_unrot_down_rms"]["kl_vs_bf16"])
        kl_peel_v = float(ab_by_arm["lut4_unrot_down_peel2_rms"]["kl_vs_bf16"])
        kl_ls3_v = float(ab_by_arm["lut4_unrot_down_ls3"]["kl_vs_bf16"])
        kl_ih4_v = float(ab_by_arm["ih4_published"]["kl_vs_bf16"])
        rm_ih4_v = float(ab_by_arm["ih4_published"]["logit_rmse_vs_bf16"])
        sq_ih4_v = float(ab_by_arm["ih4_published"]["w4_mean_sqnr_db"])
        t1_ih4_v = int(ab_by_arm["ih4_published"]["top1_matches"])
        l1_ih4_v = float(ab_by_arm["ih4_published"]["loop1_hidden_rel_rmse"])
        l2_ih4_v = float(ab_by_arm["ih4_published"]["loop2_hidden_rel_rmse"])

        check(kl_unrot_v / max(kl_ih4_v, 1e-9) > 5.0 and int(ab_by_arm["lut4_unrot_down_rms"]["top1_matches"]) < 150,
              "expected unrot LUT4 KL > 5x IH-4 and Top-1 < 150")
        check(float(ab_by_arm["lut4_unrot_down_rms"]["ppl"]) < bf_ppl,
              "expected unrot LUT4 chat PPL < BF16 (formatting-token PPL artifact)")
        check(float(ab_by_arm["lut4_unrot_down_rms"]["target_alignment_nats"]) < -kl_unrot_v,
              "expected unrot LUT4 target_alignment_nats < -kl_vs_bf16")
        check(float(ab_by_arm["ih4_published"]["target_alignment_nats"]) < 0.0
              and float(ab_by_arm["lut4_h64_d64_all154_ls3"]["target_alignment_nats"]) < 0.0
              and float(ab_by_arm["lut4_h64_d64_all154_ls3"]["ppl"]) < bf_ppl,
              "expected negative target_alignment_nats on IH-4 and single-seed DL3 arm")
        check(float(ab_by_arm["lut4_unrot_down_rms"]["loop1_hidden_rel_rmse"]) > 0.50,
              "expected unrot LUT4 Pass-1 hidden rel_rmse > 0.50")
        for r_arm in EXPECTED_ABLATION_ARMS:
            p1_s = ab_by_arm[r_arm]["p1_first_tok_str"]
            check(len(p1_s) > 0 and p1_s == p1_s.strip(), f"expected non-empty trimmed P1 str for {r_arm}, got {p1_s!r}")
        unrot_p1_id = int(ab_by_arm["lut4_unrot_down_rms"]["p1_first_tok_id"])
        unrot_p1_str = ab_by_arm["lut4_unrot_down_rms"]["p1_first_tok_str"]
        check(unrot_p1_id != 152395 and unrot_p1_str.strip() != "4",
              f"expected unrot LUT4 to fail P1 first token (id={unrot_p1_id}, str={unrot_p1_str!r})")
        for good_arm in EXPECTED_ABLATION_ARMS:
            if good_arm != "lut4_unrot_down_rms":
                check(
                    int(ab_by_arm[good_arm]["p1_first_tok_id"]) == 152395
                    and ab_by_arm[good_arm]["p1_first_tok_str"] == "4",
                    f"expected {good_arm} P1 first token == (152395, '4')",
                )
        check(kl_ls3_v < kl_peel_v < kl_unrot_v, "expected LS3 < Peel2 < unrot on KL")
        check(1.0 < float(ab_by_arm["ih4_published"]["loop2_over_loop1_ratio"]) < 1.30, "expected IH-4 sub-linear loop growth")
        check(
            l1_ih4_v < float(ab_by_arm["lut4_h64_nodiag_all154_rms"]["loop1_hidden_rel_rmse"])
            and l2_ih4_v < float(ab_by_arm["lut4_h64_nodiag_all154_rms"]["loop2_hidden_rel_rmse"])
            and 1.0 < float(ab_by_arm["lut4_h64_nodiag_all154_rms"]["loop2_over_loop1_ratio"]) < 1.30,
            "lut4_h64_nodiag_all154_rms dual-loop hidden drift bounds violated",
        )
        for rot_arm in ("lut4_h64_d64_all154_ls3", "lut4_h512_d512_all154_ls3", "lut4_h512_d512_peel2_ls3"):
            r_kl = float(ab_by_arm[rot_arm]["kl_vs_bf16"])
            r_rm = float(ab_by_arm[rot_arm]["logit_rmse_vs_bf16"])
            r_sq = float(ab_by_arm[rot_arm]["w4_mean_sqnr_db"])
            r_t1 = int(ab_by_arm[rot_arm]["top1_matches"])
            r_l1 = float(ab_by_arm[rot_arm]["loop1_hidden_rel_rmse"])
            r_l2 = float(ab_by_arm[rot_arm]["loop2_hidden_rel_rmse"])
            r_amp = float(ab_by_arm[rot_arm]["loop2_over_loop1_ratio"])
            kl_cl = 100.0 * (kl_unrot_v - r_kl) / max(kl_unrot_v - kl_ih4_v, 1e-9)
            check(kl_ih4_v < r_kl < 0.40 and 95.0 < kl_cl < 100.0, f"{rot_arm} KL={r_kl} closure={kl_cl:.2f}% out of bounds")
            check(rm_ih4_v < r_rm < 1.60, f"{rot_arm} RMSE={r_rm} violates IH-4 < rot_LUT4 < 1.60")
            check(sq_ih4_v > r_sq + 1.0, f"{rot_arm} SQNR={r_sq} violates IH-4 > +1 dB edge")
            check(r_t1 < t1_ih4_v, f"{rot_arm} Top-1={r_t1} not < IH-4 Top-1={t1_ih4_v}")
            check(l1_ih4_v < r_l1 and l2_ih4_v < r_l2 and 1.0 < r_amp < 1.30, f"{rot_arm} dual-loop hidden drift bounds violated")

    # 3. nanbeige_real_weight_metal_parity.csv (17 rows incl. untied W8 lm_head & ref_rms)
    par_rows = load_csv("nanbeige_real_weight_metal_parity.csv")
    check(
        [(r["tensor"], r["mode"], int(r["R"]), int(r["K"])) for r in par_rows] == EXPECTED_PARITY_KEYS,
        "real-weight parity key set/order mismatch",
    )
    for idx, r in enumerate(par_rows, 1):
        ma, rm, rr_ref, rr = float(r["max_abs_err"]), float(r["rmse"]), float(r["ref_rms"]), float(r["rel_rmse"])
        r_dim_p = int(r["R"])
        check(all(math.isfinite(x) for x in (ma, rm, rr_ref, rr)), f"parity row {idx} non-finite")
        check(0.1 <= rr_ref <= 10.0, f"parity row {idx} ref_rms={rr_ref} out of range")
        check(1e-7 <= ma < 1e-4 and 1e-8 <= rm <= ma and 1e-8 <= rr < 1e-5,
              f"parity row {idx} error out of realistic FP32 range ({ma}/{rm}/{rr})")
        check(ma <= math.sqrt(float(r_dim_p)) * rm * 1.001,
              f"parity row {idx} impossible max_abs_err={ma} > sqrt(R={r_dim_p})*rmse={math.sqrt(float(r_dim_p)) * rm}")
        check(abs(rm / max(rr_ref, 1e-12) - rr) <= 1e-9, f"parity row {idx} rel_rmse != rmse/ref_rms")

    # 4. nanbeige_metal_44l_stream.csv (7 rows, exact recomputed logical_gib)
    d44_rows = load_csv("nanbeige_metal_44l_stream.csv")
    d44_ok_keys = ([r["arm"] for r in d44_rows] == EXPECTED_METAL_ARMS)
    check(d44_ok_keys, "44L stream arm order/set mismatch")
    d44_by_arm = {r["arm"]: r for r in d44_rows}
    p6_total = 0

    if d44_ok_keys:
        bf_44_ms = float(d44_rows[0]["med_ms_per_step"])
        layer_elems = 6144 * 3072 + 2 * 1024 * 3072 + 3072 * 6144 + 2 * 10752 * 3072 + 3072 * 10752
        layer_bf16_b = layer_elems * 2
        layer_w4_b = (layer_elems // 2) + (layer_elems // 64) * 2
        layer_peel_all7_b = (6144 + 2 * 1024 + 3072 + 2 * 10752 + 3072) * 12
        lm_bf16_b = 166144 * 3072 * 2
        lm_w8_b = 166144 * 3072 + (166144 * 3072 // 64) * 2
        exp_44l_gib = {
            "bf16_dense": (44 * layer_bf16_b + lm_bf16_b) / (1024.0 ** 3),
            "ih4_fused": (44 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
            "ih4_unpacked_bf16": (44 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
            "lut4_fused": (44 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
            "lut4_h64_fused": (44 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
            "lut4_h512_fused": (44 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
            "lut4_h512_peel2_fused": (44 * (layer_w4_b + layer_peel_all7_b) + lm_w8_b) / (1024.0 ** 3),
        }

        for idx, r in enumerate(d44_rows, 1):
            for k, v in r.items():
                if k == "arm":
                    continue
                check(math.isfinite(float(v)), f"44L row {idx} non-finite {k}={v}")
            arm = r["arm"]
            p6, mhz = int(r["gpuph_p6_locked"]), float(r["gpuph_weighted_mhz"])
            p6_total += p6
            check(p6 == 1 and 1250.0 <= mhz <= 1350.0, f"44L {arm} P6={p6} mhz={mhz}")
            smc_v = int(r["smc_valid_samples"])
            check(int(r["smc_fallback"]) == 0 and 2 <= smc_v <= 3 and int(r["smc_rejected_samples"]) == 0,
                  f"44L {arm} bad SMC flags (valid={smc_v})")
            check(abs(float(r["logical_gib"]) - exp_44l_gib[arm]) <= 1e-4,
                  f"44L {arm} logical_gib={r['logical_gib']} != {exp_44l_gib[arm]:.4f}")
            mn, md, p95 = float(r["min_ms_per_step"]), float(r["med_ms_per_step"]), float(r["p95_ms_per_step"])
            check(0.0 < mn <= md <= p95, f"44L {arm} timing order bad")
            check(abs(1000.0 / md - float(r["steps_per_s"])) <= 0.05, f"44L {arm} steps_per_s mismatch")
            check(abs(bf_44_ms / md - float(r["speedup_vs_bf16"])) <= 0.005, f"44L {arm} speedup mismatch")
            log_b = float(r["logical_gib"]) * (1024.0 ** 3)
            check(abs((log_b / (md * 1e-3)) / 1e9 - float(r["eff_gb_s"])) <= 0.2, f"44L {arm} eff_gb_s mismatch")
            slc = float(r["group13_slc_hit_rate"])
            check(0.0 <= slc <= 1.0, f"44L {arm} slc out of range")
            check(0.0 <= float(r["dcs_wr_gib_per_step"]) < 50.0, f"44L {arm} dcs_wr out of [0, 50)")
            if arm != "ih4_unpacked_bf16":
                check(slc < 0.05, f"44L {arm} cold-DRAM SLC too high: {slc}")
                dcs_ratio = float(r["dcs_rd_gib_per_step"]) / float(r["logical_gib"])
                check(0.95 <= dcs_ratio <= 1.10, f"44L {arm} dcs_rd/logical={dcs_ratio:.3f} out of [0.95, 1.10]")
            phpc, pmvr, soc_w = float(r["smc_phpc_w"]), float(r["smc_pmvr_w"]), float(r["smc_soc_w"])
            psvr_w, pstr_w = float(r["smc_psvr_w"]), float(r["smc_pstr_w"])
            check(0 < phpc < 150 and 0 < pmvr < 80 and 0 < psvr_w < 150 and 0 < pstr_w < 150, f"44L {arm} unphysical SMC power")
            check(abs((phpc + pmvr) - soc_w) <= 0.05, f"44L {arm} phpc+pmvr != soc_w")
            check(abs(soc_w * md * 1e-3 - float(r["smc_soc_j_per_step"])) <= 0.005, f"44L {arm} soc_j mismatch")
            check(abs(psvr_w * md * 1e-3 - float(r["smc_psvr_j_per_step"])) <= 0.005, f"44L {arm} psvr_j mismatch")
            check(abs(pstr_w * md * 1e-3 - float(r["smc_pstr_j_per_step"])) <= 0.005, f"44L {arm} pstr_j mismatch")
            gpu_j = float(r["gpu_j_per_step"])
            gpu_avg_w = gpu_j / (md * 1e-3)
            check(15.0 <= gpu_avg_w <= 65.0 and gpu_avg_w <= phpc and gpu_j <= float(r["smc_soc_j_per_step"]),
                  f"44L {arm} unphysical gpu_avg_w={gpu_avg_w:.2f} W")

        # Fixed-prose directional invariants for 44L stream
        ih4_44_ms = float(d44_by_arm["ih4_fused"]["med_ms_per_step"])
        unp_44_ms = float(d44_by_arm["ih4_unpacked_bf16"]["med_ms_per_step"])
        l0_44_ms = float(d44_by_arm["lut4_fused"]["med_ms_per_step"])
        l64_44_ms = float(d44_by_arm["lut4_h64_fused"]["med_ms_per_step"])
        l512_44_ms = float(d44_by_arm["lut4_h512_fused"]["med_ms_per_step"])
        l512p_44_ms = float(d44_by_arm["lut4_h512_peel2_fused"]["med_ms_per_step"])
        bf_44_gj = float(d44_by_arm["bf16_dense"]["gpu_j_per_step"])
        ih4_44_gj = float(d44_by_arm["ih4_fused"]["gpu_j_per_step"])
        unp_44_gj = float(d44_by_arm["ih4_unpacked_bf16"]["gpu_j_per_step"])
        l0_44_gj = float(d44_by_arm["lut4_fused"]["gpu_j_per_step"])
        l64_44_gj = float(d44_by_arm["lut4_h64_fused"]["gpu_j_per_step"])
        l512_44_gj = float(d44_by_arm["lut4_h512_fused"]["gpu_j_per_step"])
        l512p_44_gj = float(d44_by_arm["lut4_h512_peel2_fused"]["gpu_j_per_step"])

        check(l0_44_ms < l64_44_ms < l512_44_ms < ih4_44_ms * 0.90 and ih4_44_ms < bf_44_ms < unp_44_ms,
              "44L speed ordering violated")
        check(0.0 <= (l512p_44_ms - l512_44_ms) < 0.5, f"44L Peel2 stream delta {l512p_44_ms - l512_44_ms:.3f} ms out of [0, 0.5)")
        check(l0_44_gj < bf_44_gj and l64_44_gj < bf_44_gj and l512_44_gj < bf_44_gj and l512p_44_gj < bf_44_gj,
              "44L LUT4 GPU energy must be below BF16")
        check(l64_44_gj < ih4_44_gj and l512_44_gj < ih4_44_gj and ih4_44_gj > bf_44_gj and ih4_44_gj * 2.0 < unp_44_gj,
              "44L IH-4 GPU energy ordering violated")
        check(float(d44_by_arm["ih4_unpacked_bf16"]["dcs_rd_gib_per_step"]) > 3.0 * float(d44_by_arm["ih4_fused"]["dcs_rd_gib_per_step"]),
              "44L fusing DRAM-read reduction vs unpacked violated")
        check(float(d44_by_arm["bf16_dense"]["dcs_rd_gib_per_step"]) > 3.0 * float(d44_by_arm["ih4_fused"]["dcs_rd_gib_per_step"]),
              "44L IH-4 DRAM-read reduction vs BF16 violated")

    # 5. nanbeige_metal_shape_bandwidth.csv (35 rows, exact recomputed logical_bytes)
    sh_rows = load_csv("nanbeige_metal_shape_bandwidth.csv")
    exp_sh_keys = [(sn, sr, sk, am) for sn, sr, sk in EXPECTED_SHAPES for am in EXPECTED_METAL_ARMS]
    sh_ok_keys = ([(r["shape"], int(r["R"]), int(r["K"]), r["arm"]) for r in sh_rows] == exp_sh_keys)
    check(sh_ok_keys, "shape CSV key set/order mismatch")
    if sh_ok_keys:
        bf_sh_us = {r["shape"]: float(r["med_gpu_us"]) for r in sh_rows if r["arm"] == "bf16_dense"}
        for idx, r in enumerate(sh_rows, 1):
            for k, v in r.items():
                if k in ("shape", "arm"):
                    continue
                check(math.isfinite(float(v)), f"shape row {idx} non-finite {k}={v}")
            sh_n, arm = r["shape"], r["arm"]
            r_dim, k_dim = int(r["R"]), int(r["K"])
            if arm == "bf16_dense":
                exp_lb = r_dim * k_dim * 2
            elif arm == "lut4_h512_peel2_fused":
                exp_lb = r_dim * (k_dim // 2) + r_dim * (k_dim // 64) * 2 + r_dim * 12
            else:
                exp_lb = r_dim * (k_dim // 2) + r_dim * (k_dim // 64) * 2
            lb = int(r["logical_bytes"])
            check(lb == exp_lb, f"shape {sh_n}/{arm} logical_bytes={lb} != {exp_lb}")

            p6, mhz = int(r["gpuph_p6_locked"]), float(r["gpuph_weighted_mhz"])
            p6_total += p6
            check(p6 == 1 and 1250.0 <= mhz <= 1350.0, f"shape {sh_n}/{arm} P6={p6} mhz={mhz}")
            smc_v = int(r["smc_valid_samples"])
            check(int(r["smc_fallback"]) == 0 and 2 <= smc_v <= 3 and int(r["smc_rejected_samples"]) == 0,
                  f"shape {sh_n}/{arm} bad SMC flags (valid={smc_v})")
            mn, md, p95 = float(r["min_gpu_us"]), float(r["med_gpu_us"]), float(r["p95_gpu_us"])
            check(0.0 < mn <= md <= p95, f"shape {sh_n}/{arm} timing order bad")
            check(abs(bf_sh_us[sh_n] / md - float(r["speedup_vs_bf16"])) <= 0.005, f"shape {sh_n}/{arm} speedup mismatch")
            check(abs((float(lb) / (md * 1e-6)) / 1e9 - float(r["eff_gb_s"])) <= 0.2, f"shape {sh_n}/{arm} eff_gb_s mismatch")
            slc = float(r["group13_slc_hit_rate"])
            check(0.0 <= slc <= 1.0, f"shape {sh_n}/{arm} slc out of range")
            check(0.0 <= float(r["dcs_wr_mib"]) < 5000.0, f"shape {sh_n}/{arm} dcs_wr_mib out of [0, 5000)")
            dcs_mib = float(r["dcs_rd_mib"])
            log_mib = float(lb) / (1024.0 * 1024.0)
            if arm != "ih4_unpacked_bf16":
                check(slc < 0.08, f"shape {sh_n}/{arm} cold-DRAM SLC too high: {slc}")
                check(0.95 <= dcs_mib / log_mib <= 1.15,
                      f"shape {sh_n}/{arm} dcs_rd/logical={dcs_mib / log_mib:.3f} out of [0.95, 1.15]")
            else:
                check(dcs_mib >= log_mib, f"shape {sh_n}/{arm} unpacked dcs_rd={dcs_mib} < logical={log_mib:.2f}")
            phpc, pmvr, soc_w = float(r["smc_phpc_w"]), float(r["smc_pmvr_w"]), float(r["smc_soc_w"])
            psvr_w, pstr_w = float(r["smc_psvr_w"]), float(r["smc_pstr_w"])
            check(0 < phpc < 150 and 0 < pmvr < 80 and 0 < psvr_w < 150 and 0 < pstr_w < 150, f"shape {sh_n}/{arm} unphysical SMC power")
            check(abs((phpc + pmvr) - soc_w) <= 0.05, f"shape {sh_n}/{arm} phpc+pmvr != soc_w")
            check(abs(soc_w * md * 1e-3 - float(r["smc_soc_mj"])) <= 0.01, f"shape {sh_n}/{arm} soc_mj mismatch")
            check(abs(psvr_w * md * 1e-3 - float(r["smc_psvr_mj"])) <= 0.01, f"shape {sh_n}/{arm} psvr_mj mismatch")
            check(abs(pstr_w * md * 1e-3 - float(r["smc_pstr_mj"])) <= 0.01, f"shape {sh_n}/{arm} pstr_mj mismatch")
            gpu_mj = float(r["gpu_mj"])
            gpu_avg_w = gpu_mj / (md * 1e-3)
            check(15.0 <= gpu_avg_w <= 65.0 and gpu_avg_w <= phpc and gpu_mj <= float(r["smc_soc_mj"]),
                  f"shape {sh_n}/{arm} unphysical gpu_avg_w={gpu_avg_w:.2f} W")

        # Per-shape directional ordering (4 tall shapes + narrow k_v_proj occupancy flip + implied Peel2 delta)
        sh_map = {(r["shape"], r["arm"]): float(r["med_gpu_us"]) for r in sh_rows}
        for sn in ("q_proj", "o_proj", "gate_up", "down_proj"):
            check(
                sh_map[(sn, "lut4_fused")] < sh_map[(sn, "lut4_h64_fused")] < sh_map[(sn, "lut4_h512_fused")]
                < sh_map[(sn, "ih4_fused")] < sh_map[(sn, "bf16_dense")] < sh_map[(sn, "ih4_unpacked_bf16")],
                f"tall shape {sn} speed ordering violated",
            )
            peel_d = sh_map[(sn, "lut4_h512_peel2_fused")] - sh_map[(sn, "lut4_h512_fused")]
            check(0.0 <= peel_d < 5.0, f"shape {sn} Peel2 delta {peel_d:.2f} us out of [0, 5)")
        # Narrow GQA k_v_proj (R=1024): 1-row/SG ih4_fused beats 2-row/SG lut4 variants
        check(
            sh_map[("k_v_proj", "ih4_fused")] < sh_map[("k_v_proj", "bf16_dense")]
            and sh_map[("k_v_proj", "ih4_fused")] < sh_map[("k_v_proj", "lut4_fused")]
            < sh_map[("k_v_proj", "lut4_h64_fused")] < sh_map[("k_v_proj", "lut4_h512_fused")]
            < sh_map[("k_v_proj", "ih4_unpacked_bf16")],
            "narrow k_v_proj occupancy ordering violated",
        )
        kv_peel_d = sh_map[("k_v_proj", "lut4_h512_peel2_fused")] - sh_map[("k_v_proj", "lut4_h512_fused")]
        check(0.0 <= kv_peel_d < 5.0, f"k_v_proj Peel2 delta {kv_peel_d:.2f} us out of [0, 5)")
        implied_peel_all308_ms = 44.0 * (
            (sh_map[("q_proj", "lut4_h512_peel2_fused")] - sh_map[("q_proj", "lut4_h512_fused")])
            + 2.0 * (sh_map[("k_v_proj", "lut4_h512_peel2_fused")] - sh_map[("k_v_proj", "lut4_h512_fused")])
            + (sh_map[("o_proj", "lut4_h512_peel2_fused")] - sh_map[("o_proj", "lut4_h512_fused")])
            + 2.0 * (sh_map[("gate_up", "lut4_h512_peel2_fused")] - sh_map[("gate_up", "lut4_h512_fused")])
            + (sh_map[("down_proj", "lut4_h512_peel2_fused")] - sh_map[("down_proj", "lut4_h512_fused")])
        ) / 1000.0
        implied_peel_down_ms = 44.0 * (
            sh_map[("down_proj", "lut4_h512_peel2_fused")] - sh_map[("down_proj", "lut4_h512_fused")]
        ) / 1000.0
        check(0.0 <= implied_peel_all308_ms < 0.5 and 0.0 <= implied_peel_down_ms < 0.2,
              f"implied 44L Peel2 delta out of range (all308={implied_peel_all308_ms:.3f}, down={implied_peel_down_ms:.3f})")

    # ---------------- Canonical Byte-Exact README.md Parity & Scope Lock ----------------
    readme_path = root_dir / "README.md"
    check(readme_path.exists(), "missing README.md")
    actual_readme = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    check(
        re.search(r"(tok/s|ms/tok|J/tok)", actual_readme) is None,
        "README.md must use per-step stream units (zero tok/s, ms/tok, J/tok)",
    )
    if not errors:
        expected_readme = render_canonical_readme(cert, ab_rows, s154_rows, par_rows, d44_rows, sh_rows)
        if actual_readme != expected_readme:
            a_lines = actual_readme.splitlines()
            e_lines = expected_readme.splitlines()
            diff_msg = f"README canonical mismatch (actual {len(a_lines)} lines vs expected {len(e_lines)} lines)"
            for i in range(max(len(a_lines), len(e_lines))):
                al = a_lines[i] if i < len(a_lines) else "<EOF>"
                el = e_lines[i] if i < len(e_lines) else "<EOF>"
                if al != el:
                    diff_msg += f" first diff at line {i + 1}: actual={al[:80]!r} expected={el[:80]!r}"
                    break
            check(False, diff_msg)
    readme_sha = hashlib.sha256(actual_readme.encode("utf-8")).hexdigest()

    # ---------------- Packaging & Hygiene Gates (Zero-Loophole) ----------------
    host_leak_re = re.compile(r"(/" + r"Users/[A-Za-z0-9._-]+|/" + r"home/[A-Za-z0-9._-]+)")
    audit_tag_re = re.compile(r"\b" + "AUDIT" + r"-[0-9]+[A-Za-z0-9_-]*\b")
    nal_re = re.compile(r"(Loy" + r"alAI|Loy" + r"al-Pu" + r"li|Pu" + r"li-1\.5|No Anth" + r"ropic License)", re.IGNORECASE)
    bare_asserts = 0
    cr_files: List[str] = []
    leak_files: List[str] = []
    audit_tag_files: List[str] = []
    nal_files: List[str] = []
    binary_files: List[str] = []
    weight_files: List[str] = []
    pycache_dirs: List[str] = []
    seen_rel_files = set()

    for p in sorted(root_dir.rglob("*")):
        rel = p.relative_to(root_dir).as_posix()
        if p.is_dir():
            if p.name == "__pycache__":
                pycache_dirs.append(rel)
            continue
        seen_rel_files.add(rel)
        if p.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
            weight_files.append(rel)
        raw = p.read_bytes()
        if any(raw.startswith(mg) for mg in MACHO_MAGICS):
            binary_files.append(rel)
            continue
        if b"\r" in raw:
            cr_files.append(rel)
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            binary_files.append(rel)
            continue
        if host_leak_re.search(txt):
            leak_files.append(rel)
        if audit_tag_re.search(txt):
            audit_tag_files.append(rel)
        if nal_re.search(txt):
            nal_files.append(rel)
        if p.suffix == ".py":
            tree = ast.parse(txt, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    bare_asserts += 1

    check(seen_rel_files == EXPECTED_STUDY_FILES,
          f"study file tree mismatch: extra={sorted(seen_rel_files - EXPECTED_STUDY_FILES)} missing={sorted(EXPECTED_STUDY_FILES - seen_rel_files)}")
    check(bare_asserts == 0, f"bare asserts found: {bare_asserts}")
    check(len(cr_files) == 0, f"CR/CRLF files: {cr_files}")
    check(len(leak_files) == 0, f"host path leaks: {leak_files}")
    check(len(audit_tag_files) == 0, f"internal audit tags: {audit_tag_files}")
    check(len(nal_files) == 0, f"forbidden NAL files: {nal_files}")
    check(len(binary_files) == 0, f"binary files in study dir: {binary_files}")
    check(len(weight_files) == 0, f"weight files in study dir: {weight_files}")
    check(len(pycache_dirs) == 0, f"pycache dirs: {pycache_dirs}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "part_e_exact_math": math_res,
        "manifest_files_verified": len(manifest_entries),
        "readme_sha256": readme_sha,
        "timed_rows_p6_locked": f"{p6_total}/{len(d44_rows) + len(sh_rows)}",
        "hygiene": {
            "bare_asserts": bare_asserts,
            "cr_files": len(cr_files),
            "host_path_leaks": len(leak_files),
            "audit_tags": len(audit_tag_files),
            "nal_refs": len(nal_files),
            "binary_files": len(binary_files),
            "weight_files": len(weight_files),
            "pycache_dirs": len(pycache_dirs),
        },
    }
    return (0 if not errors else 1), report


# ============================================================================
# Fault-Injection Proof: 63/63 Corruptions (Incl. Regen README + Reseal Manifest)
# ============================================================================
def reseal_sha256sums(dst: Path) -> None:
    lines = [f"{sha256_file(dst / rel)}  {rel}" for rel in sorted(EXPECTED_SHA256_ENTRIES)]
    (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def regen_readme_in_dir(dst: Path) -> None:
    data_dir = dst / "data"
    cert = json.loads((data_dir / "nanbeige_artifact_cert.json").read_text(encoding="utf-8"))

    def rd(fn: str) -> List[Dict[str, str]]:
        with (data_dir / fn).open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    txt = render_canonical_readme(
        cert,
        rd("nanbeige_44l_ablation_289tok.csv"),
        rd("nanbeige_154_layer_sqnr.csv"),
        rd("nanbeige_real_weight_metal_parity.csv"),
        rd("nanbeige_metal_44l_stream.csv"),
        rd("nanbeige_metal_shape_bandwidth.csv"),
    )
    (dst / "README.md").write_text(txt, encoding="utf-8")


def run_fault_tests() -> int:
    """Verify baseline passes, then mutate temporary copies across 63 failure classes; require 63/63 caught."""
    base_rc, base_rep = run_verification(ROOT)
    if base_rc != 0:
        print(f"FAULT_TEST_BASELINE_FAILED: {base_rep['errors']}", file=sys.stderr)
        return 1

    def mutate_csv(path: Path, row_idx: int, col: str, new_val: str) -> None:
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            flds = list(rows[0].keys())
        rows[row_idx][col] = new_val
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def m_sha_drop_mm(d: Path) -> None:
        p = d / "SHA256SUMS"
        p.write_text("\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines() if ".mm" not in ln) + "\n", encoding="utf-8")

    def m_csv_ragged_row(d: Path) -> None:
        p = d / "data/nanbeige_metal_44l_stream.csv"
        lns = p.read_text(encoding="utf-8").splitlines()
        lns[1] = lns[1] + ",999"
        p.write_text("\n".join(lns) + "\n", encoding="utf-8")

    def m_csv_extra_col(d: Path) -> None:
        p = d / "data/nanbeige_metal_shape_bandwidth.csv"
        lns = p.read_text(encoding="utf-8").splitlines()
        p.write_text("\n".join([lns[0] + ",bogus"] + [ln + ",0" for ln in lns[1:]]) + "\n", encoding="utf-8")

    def m_cert_nan(d: Path) -> None:
        p = d / "data/nanbeige_artifact_cert.json"
        p.write_text(p.read_text(encoding="utf-8").replace('"untied_w8_embed_sqnr_db": 44.152', '"untied_w8_embed_sqnr_db": NaN'), encoding="utf-8")

    def m_cert_dup_key(d: Path) -> None:
        p = d / "data/nanbeige_artifact_cert.json"
        p.write_text(p.read_text(encoding="utf-8").replace('"scored_tokens": 289,', '"scored_tokens": 999,\n  "scored_tokens": 289,', 1), encoding="utf-8")

    def m_cert_extra_key(d: Path) -> None:
        p = d / "data/nanbeige_artifact_cert.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["bogus"] = 1
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def m_cert_rtx_tamper(d: Path) -> None:
        p = d / "data/nanbeige_artifact_cert.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["rtx3080_receipt_reference"]["ih4_kl_8tok"] = 0.001
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def m_cert_dialogue_sha(d: Path) -> None:
        p = d / "data/nanbeige_artifact_cert.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["dialogue_ids_sha256"] = "0" * 64
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def m_cert_m1max_rtx_diverge(d: Path) -> None:
        p = d / "data/nanbeige_44l_ablation_289tok.csv"
        new_ppl = 160.0
        new_nll = math.log(new_ppl) * 289.0
        with p.open("r", encoding="utf-8", newline="") as f:
            bf_p = float(list(csv.DictReader(f))[0]["ppl"])
        mutate_csv(p, 1, "nll_sum", f"{new_nll:.6f}")
        mutate_csv(p, 1, "ppl", f"{new_ppl:.4f}")
        mutate_csv(p, 1, "ppl_delta_pct", f"{(new_ppl / bf_p - 1.0) * 100.0:.2f}")
        cp = d / "data/nanbeige_artifact_cert.json"
        obj = json.loads(cp.read_text(encoding="utf-8"))
        obj["m1max_cpu_reproduction"]["ih4_ppl"] = new_ppl
        cp.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def m_s154_crest_impossible(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_154_layer_sqnr.csv", 0, "max_over_row_rms", "500.0")

    def m_s154_kurt_impossible(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_154_layer_sqnr.csv", 0, "excess_kurtosis", "99999.0")

    def m_s154_l21_not_min(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_154_layer_sqnr.csv", 0, "lut4_unrot_down_rms_db", "18.0000")

    def m_ab_ppl(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 1, "ppl", "99.9900")

    def m_ab_top1(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 7, "top1_pct", "99.00")

    def m_ab_nonfin(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 2, "nonfinite_logits", "1")

    def m_ab_sqnr_cross(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 7, "w4_mean_sqnr_db", "21.9000")

    def m_ab_loop_ratio_bad(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 1, "loop2_over_loop1_ratio", "1.9999")

    def m_ab_loop_growth_blowup(d: Path) -> None:
        p = d / "data/nanbeige_44l_ablation_289tok.csv"
        mutate_csv(p, 7, "loop2_hidden_rel_rmse", "0.400000")
        mutate_csv(p, 7, "loop2_over_loop1_ratio", f"{0.400000 / 0.186512:.4f}")

    def m_ab_h512_kl_below_ih4(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 8, "kl_vs_bf16", "0.050000")

    def m_ab_h64_rmse_below_ih4(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 7, "logit_rmse_vs_bf16", "0.9000")

    def m_ab_h64_top1_above_ih4(d: Path) -> None:
        p = d / "data/nanbeige_44l_ablation_289tok.csv"
        mutate_csv(p, 7, "top1_matches", "240")
        mutate_csv(p, 7, "top1_pct", f"{100.0 * 240 / 289.0:.2f}")

    def m_ab_unrot_p1_pass(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 2, "p1_first_tok_str", "4")

    def m_ab_ls3_worse_than_peel(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 4, "kl_vs_bf16", "0.900000")

    def m_ab_target_align_broken(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 1, "target_alignment_nats", "0.000000")

    def m_ab_unrot_target_align_pos(d: Path) -> None:
        p = d / "data/nanbeige_44l_ablation_289tok.csv"
        new_ppl = 900.0
        new_nll = math.log(new_ppl) * 289.0
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        bf_p = float(rows[0]["ppl"])
        bf_n = float(rows[0]["nll_sum"])
        kl_u = float(rows[2]["kl_vs_bf16"])
        lpr = (new_nll - bf_n) / 289.0
        mutate_csv(p, 2, "nll_sum", f"{new_nll:.6f}")
        mutate_csv(p, 2, "ppl", f"{new_ppl:.4f}")
        mutate_csv(p, 2, "ppl_delta_pct", f"{(new_ppl / bf_p - 1.0) * 100.0:.2f}")
        mutate_csv(p, 2, "log_ppl_ratio_nats", f"{lpr:.6f}")
        mutate_csv(p, 2, "target_alignment_nats", f"{lpr - kl_u:.6f}")

    def m_par_err_high(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_real_weight_metal_parity.csv", 0, "max_abs_err", "5.000000e-03")

    def m_par_rel_mismatch(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_real_weight_metal_parity.csv", 0, "rel_rmse", "5.000000e-07")

    def m_par_rel_tiny(d: Path) -> None:
        p = d / "data/nanbeige_real_weight_metal_parity.csv"
        mutate_csv(p, 0, "rmse", "4.881742e-13")
        mutate_csv(p, 0, "rel_rmse", "1.000000e-12")

    def m_par_nan(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_real_weight_metal_parity.csv", 16, "rmse", "nan")

    def m_44l_p6(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 0, "gpuph_p6_locked", "0")

    def m_44l_400mhz(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 1, "gpuph_weighted_mhz", "400.0")

    def m_44l_slc(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 0, "group13_slc_hit_rate", "0.5000")

    def m_44l_pstr_mismatch(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 3, "smc_pstr_j_per_step", "0.1000")

    def m_44l_pstr_500w(d: Path) -> None:
        p = d / "data/nanbeige_metal_44l_stream.csv"
        mutate_csv(p, 3, "smc_pstr_w", "500.00")
        mutate_csv(p, 3, "smc_pstr_j_per_step", f"{500.0 * 19.404 * 1e-3:.4f}")

    def m_44l_smc_rej(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 2, "smc_rejected_samples", "1")

    def m_44l_smc_9_ticks(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 1, "smc_valid_samples", "9")

    def m_44l_gpu_tiny(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 1, "gpu_j_per_step", "0.0001")

    def m_44l_ih4_gpu_reversed(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 1, "gpu_j_per_step", "0.5000")

    def m_44l_h64_slowed(d: Path) -> None:
        p = d / "data/nanbeige_metal_44l_stream.csv"
        mutate_csv(p, 4, "med_ms_per_step", "32.000")
        mutate_csv(p, 4, "p95_ms_per_step", "33.000")
        mutate_csv(p, 4, "steps_per_s", f"{1000.0 / 32.0:.2f}")
        mutate_csv(p, 4, "eff_gb_s", f"{(3.6061 * 1024**3 / 0.032) / 1e9:.2f}")
        mutate_csv(p, 4, "speedup_vs_bf16", f"{40.001 / 32.0:.3f}")
        mutate_csv(p, 4, "smc_soc_j_per_step", f"{89.46 * 0.032:.4f}")
        mutate_csv(p, 4, "smc_psvr_j_per_step", f"{49.23 * 0.032:.4f}")
        mutate_csv(p, 4, "smc_pstr_j_per_step", f"{76.07 * 0.032:.4f}")
        mutate_csv(p, 4, "gpu_j_per_step", "0.9500")

    def m_44l_peel2_slowed(d: Path) -> None:
        p = d / "data/nanbeige_metal_44l_stream.csv"
        mutate_csv(p, 6, "med_ms_per_step", "25.000")
        mutate_csv(p, 6, "p95_ms_per_step", "26.000")
        mutate_csv(p, 6, "steps_per_s", "40.00")
        mutate_csv(p, 6, "eff_gb_s", f"{(3.6237 * 1024**3 / 0.025) / 1e9:.2f}")
        mutate_csv(p, 6, "speedup_vs_bf16", f"{40.001 / 25.0:.3f}")
        mutate_csv(p, 6, "smc_soc_j_per_step", f"{82.29 * 0.025:.4f}")
        mutate_csv(p, 6, "smc_psvr_j_per_step", f"{46.40 * 0.025:.4f}")
        mutate_csv(p, 6, "smc_pstr_j_per_step", f"{70.91 * 0.025:.4f}")
        mutate_csv(p, 6, "gpu_j_per_step", "0.9200")

    def m_44l_unpacked_dcs_tiny(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 2, "dcs_rd_gib_per_step", "0.1000")

    def m_44l_logical_gib_tamper(d: Path) -> None:
        p = d / "data/nanbeige_metal_44l_stream.csv"
        mutate_csv(p, 1, "logical_gib", "2.0000")
        mutate_csv(p, 1, "eff_gb_s", f"{(2.0 * 1024**3 / 0.028205) / 1e9:.2f}")
        mutate_csv(p, 1, "dcs_rd_gib_per_step", "2.0200")

    def m_sh_logical_bytes_tamper(d: Path) -> None:
        p = d / "data/nanbeige_metal_shape_bandwidth.csv"
        mutate_csv(p, 0, "logical_bytes", "1000000")
        mutate_csv(p, 0, "eff_gb_s", f"{(1000000.0 / 108.21e-6) / 1e9:.2f}")
        mutate_csv(p, 0, "dcs_rd_mib", "0.960")

    def m_sh_dcs_tiny(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_shape_bandwidth.csv", 0, "dcs_rd_mib", "0.010")

    def m_sh_kv_order_reversed(d: Path) -> None:
        p = d / "data/nanbeige_metal_shape_bandwidth.csv"
        # Row 10 is k_v_proj / lut4_fused; make it faster than ih4_fused (18.56 us)
        mutate_csv(p, 10, "min_gpu_us", "12.00")
        mutate_csv(p, 10, "med_gpu_us", "15.00")
        mutate_csv(p, 10, "eff_gb_s", f"{(1671168.0 / 15.0e-6) / 1e9:.2f}")
        mutate_csv(p, 10, "speedup_vs_bf16", f"{22.38 / 15.0:.3f}")
        mutate_csv(p, 10, "smc_soc_mj", f"{67.62 * 0.015:.4f}")
        mutate_csv(p, 10, "smc_psvr_mj", f"{28.45 * 0.015:.4f}")
        mutate_csv(p, 10, "smc_pstr_mj", f"{48.01 * 0.015:.4f}")
        mutate_csv(p, 10, "gpu_mj", "0.4000")

    def m_sh_peel2_implied_slowed(d: Path) -> None:
        p = d / "data/nanbeige_metal_shape_bandwidth.csv"
        # Row 34 is down_proj / lut4_h512_peel2_fused
        new_us = 130.00
        mutate_csv(p, 34, "med_gpu_us", f"{new_us:.2f}")
        mutate_csv(p, 34, "p95_gpu_us", "132.00")
        mutate_csv(p, 34, "eff_gb_s", f"{(17584128.0 / (new_us * 1e-6)) / 1e9:.2f}")
        mutate_csv(p, 34, "speedup_vs_bf16", f"{201.19 / new_us:.3f}")
        mutate_csv(p, 34, "smc_soc_mj", f"{122.20 * new_us * 1e-3:.4f}")
        mutate_csv(p, 34, "smc_psvr_mj", f"{77.71 * new_us * 1e-3:.4f}")
        mutate_csv(p, 34, "smc_pstr_mj", f"{113.59 * new_us * 1e-3:.4f}")
        mutate_csv(p, 34, "gpu_mj", f"{40.0 * new_us * 1e-3:.4f}")

    def m_readme_tok_s_leak(d: Path) -> None:
        p = d / "README.md"
        p.write_text(p.read_text(encoding="utf-8").replace("steps/s", "tok/s", 1), encoding="utf-8")

    def m_readme_prose_tamper(d: Path) -> None:
        p = d / "README.md"
        p.write_text(p.read_text(encoding="utf-8").replace("`19.30 dB`", "`22.00 dB`", 1), encoding="utf-8")

    def m_readme_extra_line(d: Path) -> None:
        p = d / "README.md"
        p.write_text(p.read_text(encoding="utf-8") + "\nExtra unsupported claim.\n", encoding="utf-8")

    def m_macho_fat64(d: Path) -> None:
        (d / "src/nanbeige_metal_ih4_lut4.mm").write_bytes(b"\xca\xfe\xba\xbf\x00\x00\x00\x00")

    def m_bare_cr(d: Path) -> None:
        p = d / "Makefile"
        p.write_bytes(p.read_bytes() + b"\r")

    def m_home_leak(d: Path) -> None:
        p = d / "Makefile"
        p.write_text(p.read_text(encoding="utf-8") + "\n# /home" + "/alice\n", encoding="utf-8")

    def m_weight_file(d: Path) -> None:
        (d / "data/leak.safetensors").write_text("fake", encoding="utf-8")

    def m_bare_assert(d: Path) -> None:
        p = d / "src/run_nanbeige43_3b_ablation.py"
        p.write_text(p.read_text(encoding="utf-8") + "\nassert True\n", encoding="utf-8")

    def m_ab_dl3_target_align_pos(d: Path) -> None:
        p = d / "data/nanbeige_44l_ablation_289tok.csv"
        new_ppl = 200.0
        new_nll = math.log(new_ppl) * 289.0
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        bf_p = float(rows[0]["ppl"])
        bf_n = float(rows[0]["nll_sum"])
        kl_d = float(rows[7]["kl_vs_bf16"])
        lpr = (new_nll - bf_n) / 289.0
        mutate_csv(p, 7, "nll_sum", f"{new_nll:.6f}")
        mutate_csv(p, 7, "ppl", f"{new_ppl:.4f}")
        mutate_csv(p, 7, "ppl_delta_pct", f"{(new_ppl / bf_p - 1.0) * 100.0:.2f}")
        mutate_csv(p, 7, "log_ppl_ratio_nats", f"{lpr:.6f}")
        mutate_csv(p, 7, "target_alignment_nats", f"{lpr - kl_d:.6f}")

    def m_ab_nodiag_loop_blowup(d: Path) -> None:
        p = d / "data/nanbeige_44l_ablation_289tok.csv"
        mutate_csv(p, 6, "loop2_hidden_rel_rmse", "0.574179")
        mutate_csv(p, 6, "loop2_over_loop1_ratio", "3.0000")

    def m_44l_peel2_faster_than_h512(d: Path) -> None:
        p = d / "data/nanbeige_metal_44l_stream.csv"
        new_ms = 21.900
        mutate_csv(p, 6, "min_ms_per_step", "21.800")
        mutate_csv(p, 6, "med_ms_per_step", f"{new_ms:.3f}")
        mutate_csv(p, 6, "steps_per_s", f"{1000.0 / new_ms:.2f}")
        mutate_csv(p, 6, "eff_gb_s", f"{(3.6237 * 1024**3 / (new_ms * 1e-3)) / 1e9:.2f}")
        mutate_csv(p, 6, "speedup_vs_bf16", f"{40.001 / new_ms:.3f}")
        mutate_csv(p, 6, "smc_soc_j_per_step", f"{82.29 * new_ms * 1e-3:.4f}")
        mutate_csv(p, 6, "smc_psvr_j_per_step", f"{46.40 * new_ms * 1e-3:.4f}")
        mutate_csv(p, 6, "smc_pstr_j_per_step", f"{70.91 * new_ms * 1e-3:.4f}")
        mutate_csv(p, 6, "gpu_j_per_step", "0.8900")

    def m_par_max_exceeds_sqrt_r_rmse(d: Path) -> None:
        # Row 4 is k_proj (R=1024, sqrt(R)=32); rmse=1.85e-7 -> max possible = 5.92e-6; 9e-5 is impossible
        mutate_csv(d / "data/nanbeige_real_weight_metal_parity.csv", 4, "max_abs_err", "9.000000e-05")

    def m_44l_negative_dcs_wr(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_44l_stream.csv", 0, "dcs_wr_gib_per_step", "-999.0000")

    def m_sh_negative_dcs_wr(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_metal_shape_bandwidth.csv", 0, "dcs_wr_mib", "-999.000")

    def m_ab_p1_id_str_mismatch(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 1, "p1_first_tok_id", "1")

    def m_ab_p1_whitespace_str(d: Path) -> None:
        mutate_csv(d / "data/nanbeige_44l_ablation_289tok.csv", 2, "p1_first_tok_str", "4 ")

    def m_verifier_self_host_leak(d: Path) -> None:
        p = d / "verify_nanbeige_metal_ih4_lut4.py"
        p.write_text(p.read_text(encoding="utf-8") + "\n# /Users" + "/alice/leak\n", encoding="utf-8")

    # (name, mutator, regen_readme, reseal_manifest)
    tests = [
        ("sha256sums_dropped_mm", m_sha_drop_mm, False, False),
        ("csv_ragged_trailing_cell", m_csv_ragged_row, False, True),
        ("csv_extra_column", m_csv_extra_col, False, True),
        ("cert_w8_nan", m_cert_nan, False, True),
        ("cert_duplicate_json_key", m_cert_dup_key, True, True),
        ("cert_extra_key", m_cert_extra_key, False, True),
        ("cert_rtx_tamper", m_cert_rtx_tamper, False, True),
        ("cert_dialogue_sha_drift", m_cert_dialogue_sha, False, True),
        ("cert_m1max_rtx_diverge", m_cert_m1max_rtx_diverge, True, True),
        ("s154_crest_exceeds_sqrt_k", m_s154_crest_impossible, True, True),
        ("s154_kurtosis_exceeds_k", m_s154_kurt_impossible, True, True),
        ("s154_l21_not_min_unrot", m_s154_l21_not_min, False, True),
        ("ablation_ppl_mismatch", m_ab_ppl, False, True),
        ("ablation_top1_mismatch", m_ab_top1, False, True),
        ("ablation_nonfinite_logits", m_ab_nonfin, False, True),
        ("ablation_sqnr_cross_csv", m_ab_sqnr_cross, False, True),
        ("ablation_loop_ratio_mismatch", m_ab_loop_ratio_bad, False, True),
        ("ablation_loop_growth_blowup", m_ab_loop_growth_blowup, True, True),
        ("ablation_nodiag_loop_blowup", m_ab_nodiag_loop_blowup, True, True),
        ("ablation_h512_kl_below_ih4", m_ab_h512_kl_below_ih4, True, True),
        ("ablation_h64_rmse_below_ih4", m_ab_h64_rmse_below_ih4, True, True),
        ("ablation_h64_top1_above_ih4", m_ab_h64_top1_above_ih4, True, True),
        ("ablation_unrot_p1_pass", m_ab_unrot_p1_pass, True, True),
        ("ablation_p1_id_str_mismatch", m_ab_p1_id_str_mismatch, True, True),
        ("ablation_p1_whitespace_str", m_ab_p1_whitespace_str, True, True),
        ("ablation_ls3_worse_than_peel", m_ab_ls3_worse_than_peel, True, True),
        ("ablation_target_align_identity", m_ab_target_align_broken, True, True),
        ("ablation_unrot_target_align_pos", m_ab_unrot_target_align_pos, True, True),
        ("ablation_dl3_target_align_pos", m_ab_dl3_target_align_pos, True, True),
        ("parity_max_abs_err_high", m_par_err_high, False, True),
        ("parity_max_exceeds_sqrt_r_rmse", m_par_max_exceeds_sqrt_r_rmse, True, True),
        ("parity_rel_rmse_mismatch", m_par_rel_mismatch, True, True),
        ("parity_rel_rmse_tiny", m_par_rel_tiny, True, True),
        ("parity_lm_head_nan", m_par_nan, False, True),
        ("stream44_p6_unlock", m_44l_p6, False, True),
        ("stream44_p6_400mhz", m_44l_400mhz, False, True),
        ("stream44_slc_tamper", m_44l_slc, False, True),
        ("stream44_negative_dcs_wr", m_44l_negative_dcs_wr, True, True),
        ("stream44_pstr_j_mismatch", m_44l_pstr_mismatch, False, True),
        ("stream44_pstr_500w", m_44l_pstr_500w, True, True),
        ("stream44_smc_rejected", m_44l_smc_rej, False, True),
        ("stream44_smc_9_ticks", m_44l_smc_9_ticks, True, True),
        ("stream44_gpu_energy_tiny", m_44l_gpu_tiny, True, True),
        ("stream44_ih4_gpu_reversed", m_44l_ih4_gpu_reversed, True, True),
        ("stream44_h64_slowed", m_44l_h64_slowed, True, True),
        ("stream44_peel2_slowed", m_44l_peel2_slowed, True, True),
        ("stream44_peel2_faster_than_h512", m_44l_peel2_faster_than_h512, True, True),
        ("stream44_unpacked_dcs_tiny", m_44l_unpacked_dcs_tiny, True, True),
        ("stream44_logical_gib_tamper", m_44l_logical_gib_tamper, True, True),
        ("shape_logical_bytes_tamper", m_sh_logical_bytes_tamper, True, True),
        ("shape_dcs_rd_tiny", m_sh_dcs_tiny, True, True),
        ("shape_negative_dcs_wr", m_sh_negative_dcs_wr, True, True),
        ("shape_kv_occupancy_reversed", m_sh_kv_order_reversed, True, True),
        ("shape_peel2_implied_slowed", m_sh_peel2_implied_slowed, True, True),
        ("readme_tok_s_unit_leak", m_readme_tok_s_leak, False, True),
        ("readme_prose_tamper", m_readme_prose_tamper, False, True),
        ("readme_extra_claim_line", m_readme_extra_line, False, True),
        ("macho_fat64_binary", m_macho_fat64, False, True),
        ("bare_cr_line_ending", m_bare_cr, False, True),
        ("home_leak_no_trailing_slash", m_home_leak, False, True),
        ("verifier_self_host_leak", m_verifier_self_host_leak, False, True),
        ("forbidden_safetensors_weight", m_weight_file, False, True),
        ("bare_assert_in_py", m_bare_assert, False, True),
    ]

    caught = 0
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_base = Path(tmp_s)
        for name, fn, do_regen, do_reseal in tests:
            dst = tmp_base / name
            shutil.copytree(ROOT, dst)
            fn(dst)
            if do_regen:
                regen_readme_in_dir(dst)
            if do_reseal:
                reseal_sha256sums(dst)
            rc, _ = run_verification(dst)
            if rc != 0:
                caught += 1
            else:
                print(f"FAULT_TEST_MISSED: {name}", file=sys.stderr)
                return 1
    print(f"FAULT_TESTS_PASS: {caught}/{len(tests)} semantic corruptions caught")
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--write-readme":
        data_dir = ROOT / "data"
        cert = json.loads((data_dir / "nanbeige_artifact_cert.json").read_text(encoding="utf-8"))

        def rd(fn: str) -> List[Dict[str, str]]:
            with (data_dir / fn).open("r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))

        txt = render_canonical_readme(
            cert,
            rd("nanbeige_44l_ablation_289tok.csv"),
            rd("nanbeige_154_layer_sqnr.csv"),
            rd("nanbeige_real_weight_metal_parity.csv"),
            rd("nanbeige_metal_44l_stream.csv"),
            rd("nanbeige_metal_shape_bandwidth.csv"),
        )
        (ROOT / "README.md").write_text(txt, encoding="utf-8")
        print(f"Wrote canonical README.md ({len(txt)} bytes)")
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "--fault-test":
        return run_fault_tests()
    rc, report = run_verification(ROOT)
    print(json.dumps(report, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
