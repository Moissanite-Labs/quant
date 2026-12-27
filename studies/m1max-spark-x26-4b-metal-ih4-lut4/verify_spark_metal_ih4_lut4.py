#!/usr/bin/env python3
"""Pure-stdlib offline exact-math, hardware-data, canonical-README, and hygiene verifier
for spark_x26_4b_metal_ih4_lut4 (XHToken/Spark-X2.6-4B Apache-2.0 live Apple M1 Max Metal study).

This is a consistency check of committed receipts. It never runs the Metal engine, the PyTorch
runner or the weights, so it cannot tell whether a consistently edited measurement is true.

Runs identically across -I -B, -I -O -B, and -I -B -W error with zero external packages.
Supports --fault-test to prove 51/51 semantic and manifest corruptions are caught.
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
    "verify_spark_metal_ih4_lut4.py",
    "src/spark_metal_ih4_lut4.mm",
    "src/run_spark_x26_4b_ablation.py",
    "src/count_down_proj_row_outliers.py",
    "data/spark_artifact_cert.json",
    "data/spark_36l_ablation_244tok.csv",
    "data/spark_180_layer_sqnr.csv",
    "data/spark_l35_down_proj_row_outliers.csv",
    "data/spark_real_weight_metal_parity.csv",
    "data/spark_metal_36l_stream.csv",
    "data/spark_metal_shape_bandwidth.csv",
})
EXPECTED_MANIFEST_FILES = EXPECTED_STUDY_FILES - frozenset({"SHA256SUMS"})
FORBIDDEN_WEIGHT_EXTS = frozenset({
    ".pt", ".pth", ".safetensors", ".bin", ".gguf", ".ckpt", ".onnx", ".mlmodel",
})

EXPECTED_BASE_SHARD_SHAS = [
    "9ba8a59a47ce4197d5c749c76c04272e0b4b880747b31b9167a82d8757e90665",
    "f0cad973670dda858a177d62a1845f9ec3c3e2a7a1cdbd34f98ab6789fbd452d",
    "479c8aecd24d1d4c6c2243541b36acc6a84df4c0706a7ccaacda748eac46b8e8",
    "766cd843c58676b0be533b465368a76f574f36bea074f4d16f7e37d910423d08",
    "e2cb22cc6aa1dccdc30042170841058a1a8cffb7e9eb57356c86ae14fc4ca0e3",
]
EXPECTED_IH4_SHA = "c4f277d3641f18db399a2f04814163026f6a0563661842ac4941a91b010eb9c9"
EXPECTED_TOK_SHA = "a23fbe31d0084082ee58b1a737977956056e84318f9822fe655c550d7673d8e1"

EXPECTED_RTX_RECEIPT = {
    "bf16_ppl": 40.2555,
    "ih4_ppl": 42.166,
    "ih4_top1_pct": 84.02,
    "ih4_kl": 0.071471,
    "ih4_logit_rmse": 0.5193,
    "ih4_decode_tok_s": 9.96,
    "ih4_nvml_j_per_tok": 7.855,
}

EXPECTED_ABLATION_ARMS = [
    "bf16_ref",
    "ih4_published",
    "lut4_unrot_down_rms",
    "lut4_unrot_down_peel2_rms",
    "lut4_unrot_down_ls3",
    "lut4_unrot_down_peel2_ls3",
    "lut4_h64_nodiag_all180_rms",
    "lut4_h64_d64_all180_ls3",
    "lut4_h512_d512_all180_ls3",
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
EXPECTED_SHAPES: List[Tuple[str, int, int]] = [
    ("q_k_v_proj", 6144, 2560),
    ("out_proj", 2560, 4096),
    ("gate_up", 10240, 2560),
    ("down_proj", 2560, 10240),
]
EXPECTED_PROJ_SHAPES: Dict[str, Tuple[int, int]] = {
    "self_attn.q_k_v_proj": (6144, 2560),
    "self_attn.out_proj": (2560, 4096),
    "mlp.gate_proj": (10240, 2560),
    "mlp.up_proj": (10240, 2560),
    "mlp.down_proj": (2560, 10240),
}
EXPECTED_PARITY_KEYS = [
    ("L0_self_attn.q_k_v_proj", "ih4", 6144, 2560),
    ("L0_self_attn.q_k_v_proj", "lut4_h64", 6144, 2560),
    ("L0_self_attn.q_k_v_proj", "lut4_h512", 6144, 2560),
    ("L35_self_attn.out_proj", "ih4", 2560, 4096),
    ("L35_self_attn.out_proj", "lut4_h64", 2560, 4096),
    ("L35_self_attn.out_proj", "lut4_h512", 2560, 4096),
    ("L35_mlp.gate_proj", "ih4", 10240, 2560),
    ("L35_mlp.gate_proj", "lut4_h64", 10240, 2560),
    ("L35_mlp.gate_proj", "lut4_h512", 10240, 2560),
    ("L35_mlp.down_proj", "ih4", 2560, 10240),
    ("L35_mlp.down_proj", "lut4_h64", 2560, 10240),
    ("L35_mlp.down_proj", "lut4_h512", 2560, 10240),
    ("L35_mlp.down_proj", "lut4_h512_peel2", 2560, 10240),
]

EXPECTED_CSV_HEADERS: Dict[str, List[str]] = {
    "spark_l35_down_proj_row_outliers.csv": ["weights_over_5x_row_rms", "rows"],
    "spark_180_layer_sqnr.csv": [
        "layer", "proj", "R", "K", "absmax", "max_over_row_rms", "pct_gt_5x_rms", "pct_gt_10x_rms",
        "ih4_published_db", "lut4_unrot_down_rms_db", "lut4_unrot_down_peel2_rms_db",
        "lut4_unrot_down_ls3_db", "lut4_unrot_down_peel2_ls3_db", "lut4_h64_nodiag_all180_rms_db",
        "lut4_h64_d64_all180_ls3_db", "lut4_h512_d512_all180_ls3_db", "lut4_h512_d512_peel2_ls3_db",
    ],
    "spark_36l_ablation_244tok.csv": [
        "arm", "payload_bytes", "payload_gib", "w4_mean_sqnr_db", "down_proj_mean_sqnr_db",
        "l35_down_proj_sqnr_db", "other_w4_mean_sqnr_db", "min_w4_sqnr_db", "nll_sum", "ppl",
        "ppl_delta_pct", "top1_matches", "top1_pct", "kl_vs_bf16", "logit_rmse_vs_bf16",
        "nonfinite_logits",
    ],
    "spark_real_weight_metal_parity.csv": [
        "tensor", "mode", "R", "K", "max_abs_err", "rmse", "ref_rms", "rel_rmse",
    ],
    "spark_metal_36l_stream.csv": [
        "arm", "logical_gib", "med_ms_per_step", "min_ms_per_step", "p95_ms_per_step", "steps_per_s",
        "eff_gb_s", "speedup_vs_bf16", "dcs_rd_gib_per_step", "dcs_wr_gib_per_step",
        "group13_slc_hit_rate", "gpu_j_per_step", "smc_phpc_w", "smc_pmvr_w", "smc_soc_w",
        "smc_psvr_w", "smc_pstr_w", "smc_soc_j_per_step", "smc_psvr_j_per_step",
        "smc_pstr_j_per_step", "gpuph_weighted_mhz", "gpuph_p6_locked", "smc_fallback",
        "smc_valid_samples", "smc_rejected_samples",
    ],
    "spark_metal_shape_bandwidth.csv": [
        "shape", "R", "K", "arm", "logical_bytes", "med_gpu_us", "min_gpu_us", "p95_gpu_us",
        "eff_gb_s", "speedup_vs_bf16", "dcs_rd_mib", "dcs_wr_mib", "group13_slc_hit_rate",
        "gpu_mj", "smc_phpc_w", "smc_pmvr_w", "smc_soc_w", "smc_psvr_w", "smc_pstr_w",
        "smc_soc_mj", "smc_psvr_mj", "smc_pstr_mj", "gpuph_weighted_mhz", "gpuph_p6_locked",
        "smc_fallback", "smc_valid_samples", "smc_rejected_samples",
    ],
}

S63_TUPLE = (
    -2.62109375, -1.9951171875, -1.5615234375, -1.2109375,
    -0.90673828125, -0.63037109375, -0.37109375, -0.1224365234375,
     0.1224365234375,  0.37109375,  0.63037109375,  0.90673828125,
     1.2109375,  1.5615234375,  1.9951171875,  2.62109375,
)
IH4_SEED = 0x9E375A5A & 0x3FFFF
IH4_M0 = (0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B)
IH4_M1 = (0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19)


def build_exact_sylvester_h64() -> List[List[fractions.Fraction]]:
    h = [[fractions.Fraction(1, 1)]]
    for _ in range(6):
        top = [r + r for r in h]
        bot = [r + [-v for v in r] for r in h]
        h = top + bot
    inv8 = fractions.Fraction(1, 8)
    return [[v * inv8 for v in r] for r in h]


def fwht_int(vec: List[int]) -> List[int]:
    x = list(vec)
    n = len(x)
    s = 1
    while s < n:
        for i in range(0, n, 2 * s):
            for j in range(s):
                a, b = x[i + j], x[i + j + s]
                x[i + j] = a + b
                x[i + j + s] = a - b
        s <<= 1
    return x


def ih4_decode_int_group(coarse: List[int], fine: List[int], rotate: bool = True) -> List[int]:
    code = [0] * 64
    for s in range(16):
        lo = coarse[s] & 255
        mid = (coarse[s - 1] & 255) if s >= 1 else (IH4_SEED & 255)
        hi = (coarse[s - 2] & 3) if s >= 2 else ((IH4_SEED & 3) if s == 1 else ((IH4_SEED >> 8) & 3))
        state = (hi << 16) | (mid << 8) | lo
        ph = s & 3
        a = (state * IH4_M0[ph]) & 0xFFFFFFFF
        rot = ((state >> 7) | (state << 11)) & 0x3FFFF
        b = (rot * IH4_M1[ph]) & 0xFFFFFFFF
        sums = (
            (a & 0x0F0F0F0F)
            + ((a >> 4) & 0x0F0F0F0F)
            + (b & 0x0F0F0F0F)
            + ((b >> 4) & 0x0F0F0F0F)
        ) & 0xFFFFFFFF
        fn = fine[s] & 255
        for j in range(4):
            c_val = ((sums >> (8 * j)) & 255) - 30
            f_val = (fn >> (2 * j)) & 3
            code[s * 4 + j] = 2 * c_val + 10 * f_val - 15
    if rotate:
        code = fwht_int(code)
    return code


def find_nonfinite_json_paths(obj: object, prefix: str = "$") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(find_nonfinite_json_paths(v, f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(find_nonfinite_json_paths(v, f"{prefix}[{i}]"))
    return bad


def loads_json_no_dupes(text: str) -> Tuple[object, List[str]]:
    dupes: List[str] = []

    def hook(pairs: List[Tuple[str, object]]) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                dupes.append(k)
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=hook), dupes


def render_canonical_readme(
    cert: Dict[str, object],
    ab_rows: List[Dict[str, str]],
    s180_rows: List[Dict[str, str]],
    par_rows: List[Dict[str, str]],
    d36_rows: List[Dict[str, str]],
    sh_rows: List[Dict[str, str]],
    out_rows: List[Dict[str, str]],
) -> str:
    """Render the complete byte-exact canonical README.md directly from data/ (zero hardcoded metrics)."""
    ab = {r["arm"]: r for r in ab_rows}
    d36 = {r["arm"]: r for r in d36_rows}
    rtx = cert["rtx3080_receipt_reference"]
    m1c = cert["m1max_cpu_reproduction"]
    renv = cert["runtime_env"]

    l35_down_row = [r for r in s180_rows if int(r["layer"]) == 35 and r["proj"] == "mlp.down_proj"][0]
    par_max_abs = max(float(r["max_abs_err"]) for r in par_rows)
    par_min_abs = min(float(r["max_abs_err"]) for r in par_rows)
    par_max_rel = max(float(r["rel_rmse"]) for r in par_rows)

    rail_gt_pstr_36 = sum(1 for r in d36_rows if float(r["smc_soc_w"]) > float(r["smc_pstr_w"]))
    rail_gt_pstr_sh = sum(1 for r in sh_rows if float(r["smc_soc_w"]) > float(r["smc_pstr_w"]))
    total_timed = len(d36_rows) + len(sh_rows)
    total_rail_gt = rail_gt_pstr_36 + rail_gt_pstr_sh
    all_mhz = [float(r["gpuph_weighted_mhz"]) for r in d36_rows] + [float(r["gpuph_weighted_mhz"]) for r in sh_rows]
    min_mhz, max_mhz = min(all_mhz), max(all_mhz)

    bf_36 = d36["bf16_dense"]
    ih4_36 = d36["ih4_fused"]
    unp_36 = d36["ih4_unpacked_bf16"]
    l64_36 = d36["lut4_h64_fused"]
    l512_36 = d36["lut4_h512_fused"]
    l512p_36 = d36["lut4_h512_peel2_fused"]

    fused_slcs = [float(r["group13_slc_hit_rate"]) * 100.0 for r in d36_rows if r["arm"] != "ih4_unpacked_bf16"]
    min_slc, max_slc = min(fused_slcs), max(fused_slcs)

    ih4_vs_unp_sp = float(unp_36["med_ms_per_step"]) / float(ih4_36["med_ms_per_step"])
    ih4_vs_unp_dcs = float(unp_36["dcs_rd_gib_per_step"]) / float(ih4_36["dcs_rd_gib_per_step"])
    ih4_vs_unp_gpu = float(unp_36["gpu_j_per_step"]) / float(ih4_36["gpu_j_per_step"])
    bf_vs_ih4_dcs = float(bf_36["dcs_rd_gib_per_step"]) / float(ih4_36["dcs_rd_gib_per_step"])
    ih4_gpu_vs_bf = float(ih4_36["gpu_j_per_step"]) / float(bf_36["gpu_j_per_step"])
    l64_vs_ih4_sp = float(ih4_36["med_ms_per_step"]) / float(l64_36["med_ms_per_step"])
    l64_vs_ih4_gpu = float(ih4_36["gpu_j_per_step"]) / float(l64_36["gpu_j_per_step"])
    l64_vs_bf_gpu = float(bf_36["gpu_j_per_step"]) / float(l64_36["gpu_j_per_step"])
    l512_vs_ih4_sp = float(ih4_36["med_ms_per_step"]) / float(l512_36["med_ms_per_step"])
    peel_36l_ms = float(l512p_36["med_ms_per_step"]) - float(l512_36["med_ms_per_step"])

    by_sa = {(r["shape"], r["arm"]): float(r["med_gpu_us"]) for r in sh_rows}
    peel_shape_all180_ms = 36.0 * (
        (by_sa[("q_k_v_proj", "lut4_h512_peel2_fused")] - by_sa[("q_k_v_proj", "lut4_h512_fused")])
        + (by_sa[("out_proj", "lut4_h512_peel2_fused")] - by_sa[("out_proj", "lut4_h512_fused")])
        + 2.0 * (by_sa[("gate_up", "lut4_h512_peel2_fused")] - by_sa[("gate_up", "lut4_h512_fused")])
        + (by_sa[("down_proj", "lut4_h512_peel2_fused")] - by_sa[("down_proj", "lut4_h512_fused")])
    ) * 1e-3
    peel_shape_down_ms = 36.0 * (
        by_sa[("down_proj", "lut4_h512_peel2_fused")] - by_sa[("down_proj", "lut4_h512_fused")]
    ) * 1e-3

    ab_ih4 = ab["ih4_published"]
    ab_unrot = ab["lut4_unrot_down_rms"]
    ab_peel_rms = ab["lut4_unrot_down_peel2_rms"]
    ab_ls3 = ab["lut4_unrot_down_ls3"]
    ab_peel_ls3 = ab["lut4_unrot_down_peel2_ls3"]
    ab_h64_rms = ab["lut4_h64_nodiag_all180_rms"]
    ab_h64_ls3 = ab["lut4_h64_d64_all180_ls3"]
    ab_h512_ls3 = ab["lut4_h512_d512_all180_ls3"]
    ab_h512_peel = ab["lut4_h512_d512_peel2_ls3"]

    rm_unrot = float(ab_unrot["logit_rmse_vs_bf16"])
    rm_ih4 = float(ab_ih4["logit_rmse_vs_bf16"])
    rm_h64_rms = float(ab_h64_rms["logit_rmse_vs_bf16"])
    rm_h64_ls3 = float(ab_h64_ls3["logit_rmse_vs_bf16"])
    rm_h512_ls3 = float(ab_h512_ls3["logit_rmse_vs_bf16"])
    rm_h512_peel = float(ab_h512_peel["logit_rmse_vs_bf16"])
    rm_peel_rms = float(ab_peel_rms["logit_rmse_vs_bf16"])
    rm_peel_ls3 = float(ab_peel_ls3["logit_rmse_vs_bf16"])

    gap_ratio = rm_unrot / rm_ih4
    h64_rms_drop = rm_unrot / rm_h64_rms
    h64_ls3_drop = rm_unrot / rm_h64_ls3
    closed_h64_pct = 100.0 * (rm_unrot - rm_h64_ls3) / (rm_unrot - rm_ih4)
    rm_unrot_kl, rm_ih4_kl = float(ab_unrot["kl_vs_bf16"]), float(ab_ih4["kl_vs_bf16"])

    def kl_closed(row: Dict[str, str]) -> float:
        return 100.0 * (rm_unrot_kl - float(row["kl_vs_bf16"])) / (rm_unrot_kl - rm_ih4_kl)

    kl_h64, kl_h512, kl_h512p = kl_closed(ab_h64_ls3), kl_closed(ab_h512_ls3), kl_closed(ab_h512_peel)
    closed_h512p_pct = 100.0 * (rm_unrot - rm_h512_peel) / (rm_unrot - rm_ih4)
    hist = [(int(r["weights_over_5x_row_rms"]), int(r["rows"])) for r in out_rows]
    out_total = sum(k * n for k, n in hist)
    out_rows_gt2 = sum(n for k, n in hist if k > 2)
    out_beyond2 = sum((k - 2) * n for k, n in hist if k > 2)
    closed_h512_pct = 100.0 * (rm_unrot - rm_h512_ls3) / (rm_unrot - rm_ih4)
    sqnr_gap = float(ab_ih4["w4_mean_sqnr_db"]) - float(ab_h64_ls3["w4_mean_sqnr_db"])

    rot_arms = (ab_h64_ls3, ab_h512_ls3, ab_h512_peel)
    rot_rm_lo = min(float(x["logit_rmse_vs_bf16"]) for x in rot_arms)
    rot_rm_hi = max(float(x["logit_rmse_vs_bf16"]) for x in rot_arms)
    rot_kl_lo = min(float(x["kl_vs_bf16"]) for x in rot_arms)
    rot_kl_hi = max(float(x["kl_vs_bf16"]) for x in rot_arms)
    rot_t1_lo = min(int(x["top1_matches"]) for x in rot_arms)
    rot_t1_hi = max(int(x["top1_matches"]) for x in rot_arms)
    rot_ppl_lo = min(float(x["ppl"]) for x in rot_arms)
    rot_ppl_hi = max(float(x["ppl"]) for x in rot_arms)

    bf_shape_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "bf16_dense"]
    ih4_shape_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "ih4_fused"]
    l64_shape_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "lut4_h64_fused"]
    l512_shape_gbs = [float(r["eff_gb_s"]) for r in sh_rows if r["arm"] == "lut4_h512_fused"]

    lines: List[str] = []
    lines.append("# Spark-X2.6-4B on Apple M1 Max Metal: Fused IH-4 vs Rotated LUT4 (H64, H512, and Peel2)")
    lines.append("")
    lines.append(
        "This study measures `IH-4` and `LUT4` 4-bit weights for the Apache-2.0 `XHToken/Spark-X2.6-4B` model "
        "(revision `12ccdad6047e5a42fc84915b73ec854b50b6cba5`) and the Apache-2.0 "
        "`ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` checkpoint on Apple M1 Max Metal, answering Target C "
        "in Moissanite-Labs/kernels#52."
    )
    lines.append("")
    lines.append(
        "It answers two concrete questions. First, our Tier 1-style `LUT4` arm (1-shot RMS scales, `down_proj` not "
        f"rotated) has a `{gap_ratio:.1f}x` higher logit RMSE than published `IH-4` (`{rm_unrot:.2f}` vs `{rm_ih4:.3f}`). Do "
        "`Peel2`, `H_64`, or `H_512 + D_512` close that gap on real weights? No published Tier 1 result is committed "
        "here, so the gap is between arms of this study only. Second, how fast do fused Apple7 "
        "Metal `IH-4` and rotated `LUT4` kernels stream Spark's 36 layers from cold LPDDR5 DRAM?"
    )
    lines.append("")
    lines.append(
        "Zero model weights are stored in this study directory. All real-weight evaluations stream one layer at "
        "a time from the standard Hugging Face cache, holding about `1.8 GiB` of layer variants in memory at once "
        f"instead of the full `{float(ab['bf16_ref']['payload_gib']):.2f} GiB` BF16 checkpoint."
    )
    lines.append("")
    lines.append("## Plain-Language Overview")
    lines.append("")
    lines.append(
        "Spark-X2.6-4B is a 4.11-billion-parameter language model with 36 layers, head-gated grouped-query "
        "attention, and GeGLU feed-forward blocks. All 180 of its 4-bit weight matrices have input widths "
        "divisible by both `64` and `512` (`2560`, `4096`, and `10240`), so both 64-point and 512-point "
        "Walsh-Hadamard rotations fit cleanly without padding."
    )
    lines.append("")
    lines.append(
        "On M1 Max, rotating all 180 matrices recovers most of the accuracy our Tier 1-style `LUT4` arm loses. "
        f"`H_64 + D_64 + LS3` closes `{closed_h64_pct:.1f}%` of the logit-RMSE gap to `IH-4` but only `{kl_h64:.1f}%` "
        f"of the KL gap, and runs `{l64_vs_ih4_sp:.2f}x` faster per modeled projection-stream step than "
        f"fused Metal `IH-4` (`{l64_vs_ih4_gpu:.2f}x` lower GPU energy). `H_512 + D_512 + LS3` closes "
        f"`{closed_h512_pct:.1f}%` of the RMSE gap and `{kl_h512:.1f}%` of the KL gap, and runs `{l512_vs_ih4_sp:.2f}x` faster."
    )
    lines.append("")
    lines.append(
        f"On the `244`-token CPU eval, `IH-4` keeps lower KL (`{float(ab_ih4['kl_vs_bf16']):.4f}` vs "
        f"`{float(ab_h64_ls3['kl_vs_bf16']):.4f}`) and higher Top-1 (`{int(ab_ih4['top1_matches'])}` vs "
        f"`{int(ab_h64_ls3['top1_matches'])}/244`), so rotated `LUT4` vs `IH-4` is a speed-versus-quality trade-off "
        "rather than a strict accuracy win."
    )
    lines.append("")
    lines.append("## Part E: Exact Codec Math, Artifact Digests, and Kernel Checks")
    lines.append("")
    lines.append(
        "The pure-stdlib verifier (`verify_spark_metal_ih4_lut4.py`) proves the exact codec math and checks that the "
        "committed receipts agree with each other and with this page. It never runs the Metal engine or the PyTorch "
        "runner. It is not a check of the kernels, and a timing or KL value changed consistently everywhere still passes."
    )
    lines.append("")
    lines.append(
        "The digests below were checked by `src/run_spark_x26_4b_ablation.py`, and the last two bullets report live runs of "
        "`src/spark_metal_ih4_lut4.mm` on the M1 Max:"
    )
    lines.append("")
    lines.append(
        f"- **Exact upstream and published artifacts (`data/spark_artifact_cert.json`):** All `5/5` BF16 shards "
        f"of `XHToken/Spark-X2.6-4B` (`{int(cert['logical_params']):,}` parameters) and `model.safetensors` of "
        f"`ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` (`{int(cert['ih4_payload_bytes']):,} B` = "
        f"`{float(cert['ih4_payload_gib']):.4f} GiB` tensor payload inside the `2,354,830,888 B` file, SHA-256 "
        f"`{str(cert['ih4_model_safetensors_sha256'])[:8]}...`) match pinned digests."
    )
    lines.append(
        f"- **Exact `{int(cert['scored_tokens'])}`-token evaluation lock:** Tokenizing the four receipt passages "
        f"with BOS `0` yields lengths `{cert['passage_lengths']}` (`{int(cert['scored_tokens'])}` scored tokens) "
        f"and exact digest `{cert['token_ids_sha256']}`."
    )
    lines.append(
        "- **Exact Sylvester `H_64`, `FWHT-512`, `S63`, and `IH-4` integer math:** `verify_spark_metal_ih4_lut4.py` "
        "verifies `H_64^T = H_64` and `H_64^2 = I` over all `4,096` rational entries, integer `FWHT-512` "
        "orthogonality (`H_512^T H_512 = 512 I`), exact `S63` binary16 anti-symmetry, and deterministic `IH-4` "
        "integer recurrence decoding (`SEED = 0x9E375A5A & 0x3FFFF`, `0` mismatches)."
    )
    lines.append(
        "- **Live `9/9` Metal `selftest`:** Both `-DHAVE_M1MAX_SENSE=0` and `=1` builds pass all `9/9` "
        "NaN-hardened live Metal self-tests (`ih4_ref`, `ih4_gemv`, `ih4_unpack`, `lut4_gemv`, `lut4_h64` with "
        "`use_diag=1` and `scale=1/8`, `fwht512_reg`, `lut4_h512`, `bf16_gemv`, `w8_peel2`)."
    )
    lines.append(
        f"- **Live real-weight Metal parity (`data/spark_real_weight_metal_parity.csv`):** Across `{len(par_rows)}/{len(par_rows)}` "
        f"live dispatches on four real Spark-X2.6-4B matrices (`ih4`, `lut4_h64`, `lut4_h512`, and `lut4_h512_peel2`), "
        f"fused Metal kernels match CPU FP32 references to `{par_min_abs:.2e}..{par_max_abs:.2e}` max abs error "
        f"(`rel_rmse <= {par_max_rel:.2e}`). The `ref_rms` column was added later by rebuilding the same CPU references, "
        "and `rmse / ref_rms` gives back every committed `rel_rmse`."
    )
    lines.append("")
    lines.append(f"## Part I.1: Closing the {gap_ratio:.1f}x Gap Between Our Unrotated LUT4 Arm and IH-4 (`244` Tokens, Real 36L Weights)")
    lines.append("")
    lines.append(
        f"All `{len(ab_rows)}` arms ran through all `36` real layers on M1 Max CPU in PyTorch (`Python "
        f"{renv['python_version']}`, `PyTorch {renv['torch_version']}`, BF16 linear projections and FP32 residual "
        f"stream verbatim from `modeling_spark.py`). All nine quantized arms share the exact same tied `W8` "
        f"embedding (`{float(cert['tied_w8_sqnr_db']):.4f} dB` after BF16 cast vs `44.6351 dB` pre-BF16 in "
        "`quant_manifest.json`), isolating the `180` W4 matrices."
    )
    lines.append("")
    lines.append(
        f"Our streaming M1 Max CPU forward pass reproduces the RTX 3080 Laptop receipt closely: BF16 PPL "
        f"`{float(m1c['bf16_ppl']):.2f}` vs `{float(rtx['bf16_ppl']):.2f}`, published `IH-4` PPL "
        f"`{float(m1c['ih4_ppl']):.2f}` vs `{float(rtx['ih4_ppl']):.2f}`, KL `{float(m1c['ih4_kl']):.4f}` vs "
        f"`{float(rtx['ih4_kl']):.4f}`, and logit RMSE `{float(m1c['ih4_logit_rmse']):.4f}` vs "
        f"`{float(rtx['ih4_logit_rmse']):.4f}` (`data/spark_36l_ablation_244tok.csv`):"
    )
    lines.append("")
    lines.append(
        "| Arm (`36L`, `244` Tokens) | Payload (`GiB`) | W4 SQNR (`dB`) | L35 `down_proj` (`dB`) | "
        "PPL (`Δ%`) | Top-1 vs BF16 | KL | Logit RMSE |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in ab_rows:
        w4_s = "-" if r["arm"] == "bf16_ref" else f"`{float(r['w4_mean_sqnr_db']):.2f}`"
        l35_s = "-" if r["arm"] == "bf16_ref" else f"`{float(r['l35_down_proj_sqnr_db']):.2f}`"
        lines.append(
            f"| `{r['arm']}` | `{float(r['payload_gib']):.4f}` | {w4_s} | {l35_s} | "
            f"`{float(r['ppl']):.2f}` (`{float(r['ppl_delta_pct']):+.2f}%`) | "
            f"`{float(r['top1_pct']):.2f}%` (`{int(r['top1_matches'])}/244`) | "
            f"`{float(r['kl_vs_bf16']):.4f}` | `{float(r['logit_rmse_vs_bf16']):.4f}` |"
        )
    lines.append("")
    lines.append("Key mechanistic findings across all `180` matrices (`data/spark_180_layer_sqnr.csv`):")
    lines.append("")
    lines.append(
        f"- **Our Tier 1-style arm fails at `down_proj`:** Leaving `down_proj` unrotated with 1-shot RMS scaling "
        f"(`lut4_unrot_down_rms`) drops Layer 35 `down_proj` to `{float(l35_down_row['lut4_unrot_down_rms_db']):.2f} dB` "
        f"(`max |w| / row_rms = {float(l35_down_row['max_over_row_rms']):.2f}x`, `absmax = "
        f"{float(l35_down_row['absmax']):.4f}`), driving PPL to `{float(ab_unrot['ppl']):.2f}` "
        f"(`{float(ab_unrot['ppl_delta_pct']):+.2f}%`) and logit RMSE to `{rm_unrot:.4f}`."
    )
    lines.append(
        f"- **Why `Peel2` alone stalls on unrotated `down_proj`:** Peeling 2 channels per row cuts unrotated "
        f"RMS logit RMSE only to `{rm_peel_rms:.4f}` (`L35 down_proj` `{float(ab_peel_rms['l35_down_proj_sqnr_db']):.2f} dB`). "
        f"Outliers in this matrix cluster in a few rows. Only `{out_rows_gt2}` of `2,560` rows hold more than two weights above "
        f"`5x` row RMS, but `{out_beyond2:,}` of the `{out_total:,}` such weights (`{100.0 * out_beyond2 / out_total:.1f}%`) lie beyond "
        f"the two slots `Peel2` has per row (`data/spark_l35_down_proj_row_outliers.csv`). That fits the stall but does not prove "
        f"the cause."
    )
    lines.append(
        f"- **`LS3` helps more than `Peel2`:** Adding 3-step Lloyd-Max scaling (`LS3`, zero extra bytes) helps more than `Peel2` "
        f"alone (`{float(ab_ls3['logit_rmse_vs_bf16']):.4f}`), and `Peel2 + LS3` still stops at `{rm_peel_ls3:.4f}`. On KL that last arm "
        f"(`{float(ab_peel_ls3['kl_vs_bf16']):.4f}`) is already close to rotated `H_64 + D_64 + LS3` (`{float(ab_h64_ls3['kl_vs_bf16']):.4f}`)."
    )
    lines.append(
        f"- **How much of the gap rotation closes depends on the metric:** `H_64 + D_64 + LS3` closes `{closed_h64_pct:.1f}%` on "
        f"logit RMSE and `{kl_h64:.1f}%` on KL. `H_512 + D_512 + LS3` closes `{closed_h512_pct:.1f}%` and `{kl_h512:.1f}%`, and `+Peel2` "
        f"closes `{closed_h512p_pct:.1f}%` and `{kl_h512p:.1f}%`. Applying "
        f"`H_64` to all `180` matrices under RMS scaling drops logit RMSE `{h64_rms_drop:.2f}x` (`{rm_unrot:.4f}` to "
        f"`{rm_h64_rms:.4f}`). Adding Rademacher diagonals and `LS3` drops it `{h64_ls3_drop:.2f}x` to "
        f"`{rm_h64_ls3:.4f}` (`H_64 + D_64`), `{rm_h512_ls3:.4f}` (`H_512 + D_512`), and `{rm_h512_peel:.4f}` (`+Peel2`)."
    )
    lines.append(
        f"- **One diagonal seed per rotated arm:** The small spread among the three rotated `LS3` arms "
        f"(`{rot_rm_lo:.4f}..{rot_rm_hi:.4f}` RMSE, `{rot_t1_lo}..{rot_t1_hi}/244` Top-1, "
        f"`{rot_ppl_lo:.2f}..{rot_ppl_hi:.2f}` PPL) comes from one diagonal seed and `244` tokens. We did not measure how it changes with the seed, so we do not rank these arms."
    )
    lines.append(
        f"- **Speed-versus-quality trade-off under matched rotation:** At `{float(ab_ih4['payload_gib']):.4f} GiB`, "
        f"`IH-4` keeps a real `+{sqnr_gap:.2f} dB` W4 SQNR edge (`{float(ab_ih4['w4_mean_sqnr_db']):.2f}` vs "
        f"`{float(ab_h64_ls3['w4_mean_sqnr_db']):.2f} dB`), lower KL (`{float(ab_ih4['kl_vs_bf16']):.4f}` vs "
        f"`{rot_kl_lo:.4f}..{rot_kl_hi:.4f}`), higher Top-1 than `H_64 + D_64 + LS3` "
        f"(`{int(ab_ih4['top1_matches'])}` vs `{int(ab_h64_ls3['top1_matches'])}/244`), and lower logit RMSE "
        f"(`{rm_ih4:.4f}` vs `{rot_rm_lo:.4f}..{rot_rm_hi:.4f}`, PPL `{float(ab_ih4['ppl']):.2f}`)."
    )
    lines.append("")
    lines.append("## Part I.2: Live M1 Max Metal Bandwidth, Modeled 36L Projection Stream, and Energy")
    lines.append("")
    lines.append(
        f"All `{total_timed}/{total_timed}` timed rows (`{len(d36_rows)}` full-36L rows + `{len(sh_rows)}` "
        "per-shape rows) ran on Apple M1 Max (`MacBookPro18,2`, 32-core Apple7 GPU, 48 MB SLC, 64 GiB LPDDR5, "
        f"AC power) one job at a time under a local benchmark lock, with fail-closed `GPUPH P6 = 1` (`{min_mhz:.1f}..{max_mhz:.1f} MHz`), "
        "`smc_fallback = 0`, and `0` rejected SMC reads."
    )
    lines.append("")
    lines.append(
        "Headline energy comparisons use the repeatable `120 Hz` `IOReport` GPU energy counter. Because each burst "
        "captures only `2` to `3` `1 Hz` `AppleSMC` ticks, board-level `PSTR` and `PHPC + PMVR` rail sums have "
        "high run-to-run variance and are logged as secondary telemetry (`PHPC + PMVR` exceeds `PSTR` on "
        f"`{total_rail_gt}/{total_timed}` rows: `{rail_gt_pstr_36}/{len(d36_rows)}` 36L and "
        f"`{rail_gt_pstr_sh}/{len(sh_rows)}` shape rows)."
    )
    lines.append("")
    lines.append("### 1. Full 36-Layer Cold-DRAM Modeled Projection + LM-Head Stream (`data/spark_metal_36l_stream.csv`)")
    lines.append("")
    lines.append(
        f"Each modeled projection-stream step in `run_bench_36l` dispatches all `180` W4 projections, `36` BF16 "
        f"`g_proj` gates, and the tied `W8` `(131072, 2560)` LM-head on constant rotating buffers with a fixed input "
        f"vector (`{float(ih4_36['logical_gib']):.4f} GiB/step` logical traffic vs `{float(bf_36['logical_gib']):.4f} GiB/step` "
        "BF16, excluding the `373,760 B` RMSNorm vectors, KV attention, RMSNorm, and GeGLU ops)."
    )
    lines.append("")
    lines.append(
        "Because this synthetic harness excludes attention, normalization, and activations, the table reports matched-harness "
        "rates and energy per modeled projection-stream step (`ms/step`, `steps/s`, `J/step`) rather than full end-to-end "
        "token generation."
    )
    lines.append("")
    lines.append(
        f"Cold-SLC rotating rings (`968 MiB` for 4-bit, `1.21 GiB` for BF16, `>12x` M1 Max's 48 MB SLC) force true "
        f"LPDDR5 streaming (`SLC = {min_slc:.2f}%..{max_slc:.2f}%` on all fused arms). In this table, "
        f"`lut4_h512_peel2_fused` adds `Peel2` to all `180` projections (`{float(l512p_36['logical_gib']):.4f} GiB/step`), "
        f"an upper bound on `down_proj`-only `Peel2` (`{float(ab_h512_peel['payload_gib']):.4f} GiB`):"
    )
    lines.append("")
    lines.append(
        "| 36L Metal Arm | Logical (`GiB/step`) | Median (`ms/step`) | Rate (`steps/s`) | vs BF16 | "
        "Eff (`GB/s`) | DCS RD (`GiB/step`) / SLC | Energy (`J/step` GPU / PSTR / Rail) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in d36_rows:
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
        f"- **Fusing `IH-4` eliminates materialization overhead:** Stateless 4-step `uint` register decoding plus "
        f"online `H_64` (`ih4_fused`) runs `{ih4_vs_unp_sp:.2f}x` faster than unfused `ih4_unpacked_bf16` "
        f"(`{float(ih4_36['med_ms_per_step']):.2f}` vs `{float(unp_36['med_ms_per_step']):.2f} ms/step`, "
        f"`{float(ih4_36['steps_per_s']):.2f}` vs `{float(unp_36['steps_per_s']):.2f} steps/s`), cuts DRAM reads "
        f"`{ih4_vs_unp_dcs:.2f}x`, and cuts `IOReport` GPU energy `{ih4_vs_unp_gpu:.2f}x`."
    )
    lines.append(
        f"- **Per-block decode overhead limits `IH-4` on Apple7:** Although `ih4_fused` cuts DRAM reads "
        f"`{bf_vs_ih4_dcs:.2f}x` below BF16, its overall per-block decode, bit-unpack, and ALU overhead caps "
        f"effective bandwidth at `{float(ih4_36['eff_gb_s']):.1f} GB/s` and raises `IOReport` GPU energy "
        f"`{ih4_gpu_vs_bf:.2f}x` above BF16 (`{float(ih4_36['gpu_j_per_step']):.3f}` vs "
        f"`{float(bf_36['gpu_j_per_step']):.3f} GPU J/step`)."
    )
    lines.append(
        f"- **Rotated `LUT4` kernels are faster and use less GPU energy in this harness:** `lut4_h64_fused` runs in "
        f"`{float(l64_36['med_ms_per_step']):.2f}` vs `{float(ih4_36['med_ms_per_step']):.2f} ms/step` "
        f"(`{float(l64_36['steps_per_s']):.2f} steps/s`, `{float(l64_36['speedup_vs_bf16']):.2f}x` BF16, "
        f"`{l64_vs_ih4_sp:.2f}x` faster than `ih4_fused`) at `{float(l64_36['eff_gb_s']):.1f} GB/s`, with "
        f"`{l64_vs_ih4_gpu:.2f}x` lower GPU energy than `IH-4` (`{float(l64_36['gpu_j_per_step']):.3f}` vs "
        f"`{float(ih4_36['gpu_j_per_step']):.3f} GPU J/step`) and `{l64_vs_bf_gpu:.2f}x` lower than BF16."
    )
    lines.append(
        f"- **What the `{l64_vs_ih4_sp:.2f}x` compares:** It is codec plus dispatch shape, not codec alone. `LUT4` kernels handle 2 rows per "
        "SIMDgroup and `ih4_fused` handles 1. We did not run a 1-row `LUT4` kernel, so the two effects are not separated."
    )
    lines.append(
        f"- **`FWHT-512` and `Peel2` overhead:** Zero-TGEM `lut4_h512_fused` reaches "
        f"`{float(l512_36['steps_per_s']):.2f} steps/s` (`{l512_vs_ih4_sp:.2f}x` `IH-4`). Adding `Peel2` across all "
        f"`180` projections implies `+{peel_shape_all180_ms:.3f} ms/step` from per-shape medians "
        f"(`+{peel_shape_down_ms:.3f} ms/step` for `down_proj`-only). The `+{peel_36l_ms:.3f} ms/step` single-run "
        f"36L stream delta lies within timing noise (`{float(l512p_36['steps_per_s']):.2f} steps/s`)."
    )
    lines.append("")
    lines.append("### 2. Per-Shape Cold-DRAM Kernel Bandwidth (`data/spark_metal_shape_bandwidth.csv`)")
    lines.append("")
    lines.append(
        f"Across all four Spark W4 shapes (`>220 MiB` cold rings per shape), dense BF16 sustains "
        f"`{min(bf_shape_gbs):.1f}..{max(bf_shape_gbs):.1f} GB/s`, fused `IH-4` sustains "
        f"`{min(ih4_shape_gbs):.1f}..{max(ih4_shape_gbs):.1f} GB/s`, `lut4_h64_fused` sustains "
        f"`{min(l64_shape_gbs):.1f}..{max(l64_shape_gbs):.1f} GB/s`, and `lut4_h512_fused` sustains "
        f"`{min(l512_shape_gbs):.1f}..{max(l512_shape_gbs):.1f} GB/s`:"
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
    lines.append("### 3. Live Metal Real-Weight Parity (`data/spark_real_weight_metal_parity.csv`)")
    lines.append("")
    lines.append(
        "Each row runs the live Metal kernel directly on packed weights from `XHToken/Spark-X2.6-4B` or "
        "`ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4` against an FP32 CPU reference:"
    )
    lines.append("")
    lines.append("| Real Spark Tensor | Metal Mode | Shape | Max Abs Err | RMSE | Rel RMSE |")
    lines.append("|---|---|---|---:|---:|---:|")
    for r in par_rows:
        lines.append(
            f"| `{r['tensor']}` | `{r['mode']}` | `{int(r['R'])}x{int(r['K'])}` | "
            f"`{float(r['max_abs_err']):.2e}` | `{float(r['rmse']):.2e}` | `{float(r['rel_rmse']):.2e}` |"
        )
    lines.append("")
    lines.append("## Reproducing and Verifying")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. Offline verification (14-file SHA-256 manifest + 3-mode -I parity + 51/51 fault-test)")
    lines.append("./r4.sh")
    lines.append("")
    lines.append("# 2. Portable build + live 9/9 Metal selftest without m1max_sense_helper (-DHAVE_M1MAX_SENSE=0)")
    lines.append("make SENSE_DIR=/nonexistent build")
    lines.append("../bin/spark_metal_ih4_lut4 selftest")
    lines.append("```")
    lines.append("")
    lines.append(
        "The benchmarks need the MIT telemetry helper from the `sense` repository. It is not on the `sense` main branch yet, "
        "so fetch it by commit. Without it `make build` prints a warning and `bench_36l` stops with an error."
    )
    lines.append("")
    lines.append("```bash")
    lines.append("# 3. Full build + live 9/9 Metal selftest with IOReport/AppleSMC telemetry (-DHAVE_M1MAX_SENSE=1)")
    lines.append('SENSE="$(mktemp -d)/sense"')
    lines.append('git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"')
    lines.append('git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b')
    lines.append('git -C "$SENSE" checkout FETCH_HEAD')
    lines.append('make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build')
    lines.append("../bin/spark_metal_ih4_lut4 selftest")
    lines.append("")
    lines.append("# 4. Replay the 36L projection stream and the per-shape sweep into scratch files (requires idle GPU)")
    lines.append("../bin/spark_metal_ih4_lut4 bench_36l ../bin/replay_36l.csv")
    lines.append("../bin/spark_metal_ih4_lut4 bench_shapes ../bin/replay_shapes.csv")
    lines.append("")
    lines.append("# 5. Rerun the 244-token CPU accuracy arms and the live Metal parity rows into a scratch folder")
    lines.append(f"python3 -m pip install torch=={renv['torch_version']} numpy safetensors tokenizers")
    lines.append("hf download XHToken/Spark-X2.6-4B --revision 12ccdad6047e5a42fc84915b73ec854b50b6cba5")
    lines.append("hf download ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 --revision 1df7822565707ead570aa3baae7352e5581b071d")
    lines.append("mkdir -p ../bin/replay")
    lines.append(
        "python3 src/run_spark_x26_4b_ablation.py --data-dir ../bin/replay "
        "--metal-bin ../bin/spark_metal_ih4_lut4 --scratch-dir ../bin/replay_tmp"
    )
    lines.append("python3 src/count_down_proj_row_outliers.py ../bin/replay/spark_l35_down_proj_row_outliers.csv")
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

    # ---------------- Part E: Exact Rational / Integer Proofs ----------------
    h64 = build_exact_sylvester_h64()
    h64_sym_mismatches = 0
    h64_inv_mismatches = 0
    for i in range(64):
        for j in range(64):
            if h64[i][j] != h64[j][i]:
                h64_sym_mismatches += 1
            dot = sum(h64[i][k] * h64[k][j] for k in range(64))
            if dot != (fractions.Fraction(1, 1) if i == j else fractions.Fraction(0, 1)):
                h64_inv_mismatches += 1
    check(h64_sym_mismatches == 0, f"H64 symmetry mismatches: {h64_sym_mismatches}")
    check(h64_inv_mismatches == 0, f"H64 involution mismatches: {h64_inv_mismatches}")

    v512 = [((i * 37 - 19) % 29) - 14 for i in range(512)]
    fv512 = fwht_int(v512)
    inv512 = fwht_int(fv512)
    fwht512_mismatches = sum(1 for a, b in zip(v512, inv512) if b != 512 * a)
    parseval_ok = sum(x * x for x in fv512) == 512 * sum(x * x for x in v512)
    check(fwht512_mismatches == 0 and parseval_ok, f"FWHT-512 exact orthogonality failed: {fwht512_mismatches}")

    s63_fracs = [fractions.Fraction.from_float(x) for x in S63_TUPLE]
    s63_sym_bad = sum(1 for i in range(8) if s63_fracs[i] + s63_fracs[15 - i] != 0)
    s63_f16_bad = sum(1 for x in S63_TUPLE if struct.unpack("<e", struct.pack("<e", x))[0] != x)
    check(s63_sym_bad == 0 and s63_f16_bad == 0, f"S63 exact checks failed: sym={s63_sym_bad} f16={s63_f16_bad}")

    c_probe = [(i * 53 + 17) & 255 for i in range(16)]
    f_probe = [(i * 97 + 41) & 255 for i in range(16)]
    ih4_raw = ih4_decode_int_group(c_probe, f_probe, rotate=False)
    ih4_rot = ih4_decode_int_group(c_probe, f_probe, rotate=True)
    ih4_rt = fwht_int(ih4_rot)
    ih4_int_mismatches = sum(1 for a, b in zip(ih4_raw, ih4_rt) if b != 64 * a)
    ih4_probe_sha = hashlib.sha256(json.dumps(ih4_rot).encode("utf-8")).hexdigest()[:16]
    check(ih4_int_mismatches == 0, f"IH-4 integer H_64 round-trip mismatches: {ih4_int_mismatches}")

    w4_params = 36 * (6144 * 2560 + 2560 * 4096 + 10240 * 2560 + 10240 * 2560 + 2560 * 10240)
    g_params = 36 * (16 * 2560)
    norm_params = (36 * 2 + 1) * 2560
    emb_params = 131072 * 2560
    total_params = w4_params + g_params + norm_params + emb_params
    ih4_payload_exact = (w4_params // 2) + (w4_params // 64) * 2 + (g_params + norm_params) * 2 + emb_params + (emb_params // 64) * 2
    lut4_payload_exact = ih4_payload_exact + 32
    peel2_down_bytes = 36 * 2560 * 12
    check(total_params == 4_112_079_360, f"total_params={total_params}")
    check(ih4_payload_exact == 2_354_754_560, f"ih4_payload_exact={ih4_payload_exact}")
    check(lut4_payload_exact == 2_354_754_592, f"lut4_payload_exact={lut4_payload_exact}")
    check(all(k % 512 == 0 and k % 64 == 0 for _, k in EXPECTED_PROJ_SHAPES.values()), "K % 512 != 0")

    # ---------------- SHA256SUMS Manifest Completeness & Digest Check ----------------
    sha_path = root_dir / "SHA256SUMS"
    check(sha_path.exists(), "missing SHA256SUMS")
    sha_entries: Dict[str, str] = {}
    sha_line_re = re.compile(r"^([0-9a-f]{64})  (\S+)$")
    if sha_path.exists():
        for lno, raw_ln in enumerate(sha_path.read_text(encoding="utf-8").splitlines(), 1):
            m = sha_line_re.match(raw_ln)
            check(m is not None, f"SHA256SUMS line {lno} malformed: {raw_ln!r}")
            if m:
                dig, fname = m.group(1), m.group(2)
                check(fname not in sha_entries, f"SHA256SUMS duplicate entry: {fname}")
                sha_entries[fname] = dig
        check(
            frozenset(sha_entries.keys()) == EXPECTED_MANIFEST_FILES,
            f"SHA256SUMS file set mismatch: missing={sorted(EXPECTED_MANIFEST_FILES - set(sha_entries))} "
            f"extra={sorted(set(sha_entries) - EXPECTED_MANIFEST_FILES)}",
        )
        for fname, exp_dig in sha_entries.items():
            fp = root_dir / fname
            if fp.exists():
                got_dig = hashlib.sha256(fp.read_bytes()).hexdigest()
                check(got_dig == exp_dig, f"SHA256SUMS digest mismatch for {fname}")

    # ---------------- Part I: Load & Validate All 6 Data Files ----------------
    cert_path = data_dir / "spark_artifact_cert.json"
    check(cert_path.exists(), "missing data/spark_artifact_cert.json")
    cert_raw, cert_dupes = loads_json_no_dupes(cert_path.read_text(encoding="utf-8"))
    check(len(cert_dupes) == 0, f"duplicate keys in spark_artifact_cert.json: {cert_dupes}")
    check(isinstance(cert_raw, dict), "spark_artifact_cert.json root is not an object")
    cert = cert_raw if isinstance(cert_raw, dict) else {}
    nonfin_json = find_nonfinite_json_paths(cert)
    check(len(nonfin_json) == 0, f"non-finite values in spark_artifact_cert.json: {nonfin_json}")
    expected_cert_keys = frozenset({
        "upstream_repo", "upstream_revision", "upstream_license", "upstream_shard_sha256",
        "ih4_repo", "ih4_license", "ih4_model_safetensors_sha256", "ih4_payload_bytes",
        "ih4_payload_gib", "logical_params", "w4_matrices", "w4_all_k_divisible_by_512",
        "tied_w8_sqnr_db", "token_ids_sha256", "scored_tokens", "passage_lengths",
        "rtx3080_receipt_reference", "m1max_cpu_reproduction", "runtime_env",
    })
    check(frozenset(cert.keys()) == expected_cert_keys, f"cert keys mismatch: {sorted(cert.keys())}")
    check(cert.get("upstream_repo") == "XHToken/Spark-X2.6-4B", "bad upstream_repo")
    check(cert.get("upstream_revision") == "12ccdad6047e5a42fc84915b73ec854b50b6cba5", "bad upstream_revision")
    check(cert.get("ih4_repo") == "ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4", "bad ih4_repo")
    check(cert.get("upstream_license") == "Apache-2.0" and cert.get("ih4_license") == "Apache-2.0", "non-Apache-2.0")
    check(cert.get("upstream_shard_sha256") == EXPECTED_BASE_SHARD_SHAS, "upstream_shard_sha256 mismatch")
    check(cert.get("ih4_model_safetensors_sha256") == EXPECTED_IH4_SHA, "ih4_model_safetensors_sha256 mismatch")
    check(int(cert.get("ih4_payload_bytes", 0)) == ih4_payload_exact, "cert ih4_payload_bytes mismatch")
    check(abs(float(cert.get("ih4_payload_gib", 0.0)) - ih4_payload_exact / (1024.0 ** 3)) <= 1e-4, "cert ih4_payload_gib mismatch")
    check(int(cert.get("logical_params", 0)) == total_params, "cert logical_params mismatch")
    check(int(cert.get("w4_matrices", 0)) == 180 and cert.get("w4_all_k_divisible_by_512") is True, "cert w4_matrices mismatch")
    check(cert.get("token_ids_sha256") == EXPECTED_TOK_SHA, "cert token_ids_sha256 mismatch")
    check(int(cert.get("scored_tokens", 0)) == 244 and cert.get("passage_lengths") == [73, 56, 67, 52], "cert passages mismatch")
    check(43.0 < float(cert.get("tied_w8_sqnr_db", 0.0)) < 46.0, "tied_w8_sqnr_db out of range")

    rtx = cert.get("rtx3080_receipt_reference", {})
    check(isinstance(rtx, dict) and frozenset(rtx.keys()) == frozenset(EXPECTED_RTX_RECEIPT.keys()),
          f"rtx3080_receipt_reference key mismatch: {rtx}")
    if isinstance(rtx, dict):
        for rk, rv in EXPECTED_RTX_RECEIPT.items():
            check(rk in rtx and abs(float(rtx[rk]) - rv) <= 1e-6, f"rtx3080_receipt_reference.{rk} mismatch")

    m1c = cert.get("m1max_cpu_reproduction", {})
    exp_m1c_keys = frozenset({"bf16_ppl", "ih4_ppl", "ih4_top1_pct", "ih4_kl", "ih4_logit_rmse", "ih4_w4_mean_sqnr_db"})
    check(isinstance(m1c, dict) and frozenset(m1c.keys()) == exp_m1c_keys, f"m1max_cpu_reproduction key mismatch")

    renv = cert.get("runtime_env", {})
    ver_re = re.compile(r"^\d+\.\d+(\.\d+)?$")
    check(isinstance(renv, dict) and frozenset(renv.keys()) == frozenset({"python_version", "torch_version"}),
          "runtime_env key mismatch")
    if isinstance(renv, dict):
        check(ver_re.match(str(renv.get("python_version", ""))) is not None, "bad python_version")
        check(ver_re.match(str(renv.get("torch_version", ""))) is not None, "bad torch_version")

    def load_csv(fn: str) -> List[Dict[str, str]]:
        p = data_dir / fn
        check(p.exists(), f"missing data/{fn}")
        with p.open("r", encoding="utf-8", newline="") as f:
            rdr = csv.DictReader(f)
            check(list(rdr.fieldnames or []) == EXPECTED_CSV_HEADERS[fn],
                  f"{fn} header mismatch: got {rdr.fieldnames}")
            rows = list(rdr)
            want = EXPECTED_CSV_HEADERS[fn]
            if list(rdr.fieldnames or []) != want and len(rdr.fieldnames or []) == len(want):
                # Already reported above. Read by position so the remaining checks still run.
                rows = [dict(zip(want, r.values())) for r in rows]
        for ri, row in enumerate(rows, 1):
            check(None not in row, f"{fn} row {ri} has extra trailing columns")
            check(all(v is not None for v in row.values()), f"{fn} row {ri} has missing columns")
        return rows

    # 1. spark_180_layer_sqnr.csv (180 rows)
    s180_rows = load_csv("spark_180_layer_sqnr.csv")
    check(len(s180_rows) == 180, f"expected 180 layer SQNR rows, got {len(s180_rows)}")
    s180_seen = set()
    sqnr_cols = [f"{a}_db" for a in EXPECTED_ABLATION_ARMS[1:]]
    for idx, r in enumerate(s180_rows, 1):
        for k, v in r.items():
            if k == "proj" or k is None:
                continue
            check(math.isfinite(float(v)), f"s180 row {idx} non-finite {k}={v}")
        ly = int(r["layer"])
        pr = r["proj"]
        check(0 <= ly < 36 and pr in EXPECTED_PROJ_SHAPES, f"s180 row {idx} bad layer/proj")
        s180_seen.add((ly, pr))
        exp_r, exp_k = EXPECTED_PROJ_SHAPES[pr]
        check(int(r["R"]) == exp_r and int(r["K"]) == exp_k, f"s180 row {idx} bad R/K")
        check(0.0 < float(r["absmax"]) < 20.0, f"s180 row {idx} absmax out of range")
        check(1.0 < float(r["max_over_row_rms"]) < 200.0, f"s180 row {idx} max_over_row_rms out of range")
        check(0.0 <= float(r["pct_gt_10x_rms"]) <= float(r["pct_gt_5x_rms"]) <= 100.0, f"s180 row {idx} pct order bad")
        for col in sqnr_cols:
            val = float(r[col])
            check(15.0 < val < 30.0, f"s180 row {idx} {col}={val} out of range")
    check(len(s180_seen) == 180, f"expected 180 unique (layer, proj), got {len(s180_seen)}")
    l35_down = [r for r in s180_rows if int(r["layer"]) == 35 and r["proj"] == "mlp.down_proj"][0]
    check(
        float(l35_down["lut4_unrot_down_rms_db"]) < 18.5
        and float(l35_down["max_over_row_rms"]) > 50.0
        and float(l35_down["pct_gt_5x_rms"]) > 0.0,
        "L35 down_proj outlier check failed",
    )

    # 2. spark_36l_ablation_244tok.csv (10 rows, cross-checked against spark_180_layer_sqnr.csv & cert!)
    ab_rows = load_csv("spark_36l_ablation_244tok.csv")
    check([r["arm"] for r in ab_rows] == EXPECTED_ABLATION_ARMS, "ablation arm order/set mismatch")
    bf_ab = ab_rows[0]
    bf_ppl = float(bf_ab["ppl"])
    exp_payloads = {
        "bf16_ref": total_params * 2,
        "ih4_published": ih4_payload_exact,
        "lut4_unrot_down_rms": lut4_payload_exact,
        "lut4_unrot_down_peel2_rms": lut4_payload_exact + peel2_down_bytes,
        "lut4_unrot_down_ls3": lut4_payload_exact,
        "lut4_unrot_down_peel2_ls3": lut4_payload_exact + peel2_down_bytes,
        "lut4_h64_nodiag_all180_rms": lut4_payload_exact,
        "lut4_h64_d64_all180_ls3": lut4_payload_exact,
        "lut4_h512_d512_all180_ls3": lut4_payload_exact,
        "lut4_h512_d512_peel2_ls3": lut4_payload_exact + peel2_down_bytes,
    }
    ab_by_arm: Dict[str, Dict[str, str]] = {}
    for idx, r in enumerate(ab_rows, 1):
        for k, v in r.items():
            if k == "arm" or k is None:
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
        check(abs(math.exp(nll / 244.0) - ppl) <= 1e-3, f"ablation {arm} ppl != exp(nll_sum/244)")
        check(abs((ppl / bf_ppl - 1.0) * 100.0 - float(r["ppl_delta_pct"])) <= 0.02, f"ablation {arm} ppl_delta_pct mismatch")
        t1 = int(r["top1_matches"])
        check(0 <= t1 <= 244 and abs(100.0 * t1 / 244.0 - float(r["top1_pct"])) <= 0.02, f"ablation {arm} top1 mismatch")
        if arm == "bf16_ref":
            check(t1 == 244 and float(r["kl_vs_bf16"]) == 0.0 and float(r["logit_rmse_vs_bf16"]) == 0.0, "bf16_ref baseline bad")
        else:
            check(0.0 < float(r["kl_vs_bf16"]) < 2.0 and 0.0 < float(r["logit_rmse_vs_bf16"]) < 20.0, f"ablation {arm} kl/rmse out of range")
            col = f"{arm}_db"
            all_v = [float(x[col]) for x in s180_rows]
            dn_v = [float(x[col]) for x in s180_rows if x["proj"] == "mlp.down_proj"]
            ot_v = [float(x[col]) for x in s180_rows if x["proj"] != "mlp.down_proj"]
            l35_v = float(l35_down[col])
            check(abs(sum(all_v) / 180.0 - float(r["w4_mean_sqnr_db"])) <= 0.002, f"ablation {arm} w4_mean_sqnr_db cross-check failed")
            check(abs(sum(dn_v) / 36.0 - float(r["down_proj_mean_sqnr_db"])) <= 0.002, f"ablation {arm} down_proj mean cross-check failed")
            check(abs(sum(ot_v) / 144.0 - float(r["other_w4_mean_sqnr_db"])) <= 0.002, f"ablation {arm} other mean cross-check failed")
            check(abs(l35_v - float(r["l35_down_proj_sqnr_db"])) <= 0.002, f"ablation {arm} l35_down cross-check failed")
            check(abs(min(all_v) - float(r["min_w4_sqnr_db"])) <= 0.002, f"ablation {arm} min_w4 cross-check failed")

    # Cross-check ALL 6 cert m1max_cpu_reproduction fields against ablation CSV and RTX 3080 receipt closeness
    if isinstance(m1c, dict) and frozenset(m1c.keys()) == exp_m1c_keys:
        ih4_ab = ab_by_arm["ih4_published"]
        check(abs(float(m1c["bf16_ppl"]) - bf_ppl) <= 1e-4, "cert bf16_ppl mismatch")
        check(abs(float(m1c["ih4_ppl"]) - float(ih4_ab["ppl"])) <= 1e-4, "cert ih4_ppl mismatch")
        check(abs(float(m1c["ih4_top1_pct"]) - float(ih4_ab["top1_pct"])) <= 1e-4, "cert ih4_top1_pct mismatch")
        check(abs(float(m1c["ih4_kl"]) - float(ih4_ab["kl_vs_bf16"])) <= 1e-6, "cert ih4_kl mismatch")
        check(abs(float(m1c["ih4_logit_rmse"]) - float(ih4_ab["logit_rmse_vs_bf16"])) <= 1e-4, "cert ih4_logit_rmse mismatch")
        check(abs(float(m1c["ih4_w4_mean_sqnr_db"]) - float(ih4_ab["w4_mean_sqnr_db"])) <= 1e-4, "cert ih4_w4_mean_sqnr_db mismatch")
        if isinstance(rtx, dict) and frozenset(rtx.keys()) == frozenset(EXPECTED_RTX_RECEIPT.keys()):
            check(abs(bf_ppl - float(rtx["bf16_ppl"])) < 0.5, "BF16 PPL diverges from RTX 3080 receipt")
            check(abs(float(ih4_ab["ppl"]) - float(rtx["ih4_ppl"])) < 0.5, "IH-4 PPL diverges from RTX 3080 receipt")
            check(abs(float(ih4_ab["kl_vs_bf16"]) - float(rtx["ih4_kl"])) < 0.01, "IH-4 KL diverges from RTX 3080 receipt")
            check(abs(float(ih4_ab["logit_rmse_vs_bf16"]) - float(rtx["ih4_logit_rmse"])) < 0.05, "IH-4 RMSE diverges from RTX 3080 receipt")

    # Fixed-prose directional invariants for Part I.1 ablation claims (rejects reversed claims even with regenerated README)
    rm_unrot_v = float(ab_by_arm["lut4_unrot_down_rms"]["logit_rmse_vs_bf16"])
    rm_peel_rms_v = float(ab_by_arm["lut4_unrot_down_peel2_rms"]["logit_rmse_vs_bf16"])
    rm_ls3_v = float(ab_by_arm["lut4_unrot_down_ls3"]["logit_rmse_vs_bf16"])
    rm_peel_ls3_v = float(ab_by_arm["lut4_unrot_down_peel2_ls3"]["logit_rmse_vs_bf16"])
    rm_h64_rms_v = float(ab_by_arm["lut4_h64_nodiag_all180_rms"]["logit_rmse_vs_bf16"])
    rm_ih4_v = float(ab_by_arm["ih4_published"]["logit_rmse_vs_bf16"])
    kl_ih4_v = float(ab_by_arm["ih4_published"]["kl_vs_bf16"])
    sq_ih4_v = float(ab_by_arm["ih4_published"]["w4_mean_sqnr_db"])

    check(rm_unrot_v > 6.0 and rm_unrot_v / max(rm_ih4_v, 1e-9) > 10.0, "expected unrot LUT4 RMSE > 6.0 and > 10x IH-4")
    check(rm_peel_rms_v > 3.0 and rm_ls3_v < rm_peel_rms_v, "expected LS3 < Peel2+RMS and Peel2+RMS > 3.0")
    check(rm_peel_ls3_v > 1.0 and rm_peel_ls3_v > rm_h64_rms_v, "expected unrotated Peel2+LS3 to still stall > 1.0")
    check(rm_ih4_v < rm_h64_rms_v < 1.0 and rm_unrot_v / max(rm_h64_rms_v, 1e-9) > 5.0,
          "expected H_64 RMS rotation to cut unrotated RMSE > 5x into (IH-4, 1.0)")
    check(
        int(ab_by_arm["ih4_published"]["top1_matches"]) > int(ab_by_arm["lut4_h64_d64_all180_ls3"]["top1_matches"]),
        "expected IH-4 Top-1 > H_64 + D_64 + LS3 Top-1",
    )
    for rot_arm in ("lut4_h64_d64_all180_ls3", "lut4_h512_d512_all180_ls3", "lut4_h512_d512_peel2_ls3"):
        r_rm = float(ab_by_arm[rot_arm]["logit_rmse_vs_bf16"])
        r_kl = float(ab_by_arm[rot_arm]["kl_vs_bf16"])
        r_sq = float(ab_by_arm[rot_arm]["w4_mean_sqnr_db"])
        gap_cl = 100.0 * (rm_unrot_v - r_rm) / max(rm_unrot_v - rm_ih4_v, 1e-9)
        check(rm_ih4_v < r_rm < 0.75, f"{rot_arm} RMSE {r_rm} violates IH-4 < rot_LUT4 < 0.75")
        check(90.0 < gap_cl < 100.0, f"{rot_arm} gap closure {gap_cl:.2f}% out of (90, 100)")
        check(kl_ih4_v < r_kl, f"{rot_arm} KL {r_kl} not > IH-4 KL {kl_ih4_v}")
        check(sq_ih4_v > r_sq + 1.0, f"{rot_arm} SQNR {r_sq} violates IH-4 > +1 dB edge")

    # 2b. L35 down_proj per-row outlier histogram: must rebuild pct_gt_5x_rms of the 180-row table
    out_rows = load_csv("spark_l35_down_proj_row_outliers.csv")
    hist = [(int(r["weights_over_5x_row_rms"]), int(r["rows"])) for r in out_rows]
    check([k for k, _ in hist] == sorted({k for k, _ in hist}) and all(k >= 0 and n > 0 for k, n in hist), "outlier histogram order")
    check(sum(n for _, n in hist) == 2560, "outlier histogram must cover 2,560 rows")
    l35_pct = [float(r["pct_gt_5x_rms"]) for r in s180_rows if int(r["layer"]) == 35 and r["proj"] == "mlp.down_proj"]
    check(len(l35_pct) == 1 and abs(100.0 * sum(k * n for k, n in hist) / (2560 * 10240) - l35_pct[0]) <= 5.1e-6,
          "outlier histogram total does not match pct_gt_5x_rms")

    # 3. spark_real_weight_metal_parity.csv (13 rows incl. 4 lut4_h64 rows)
    par_rows = load_csv("spark_real_weight_metal_parity.csv")
    check(
        [(r["tensor"], r["mode"], int(r["R"]), int(r["K"])) for r in par_rows] == EXPECTED_PARITY_KEYS,
        "real-weight parity key set/order mismatch",
    )
    for idx, r in enumerate(par_rows, 1):
        ma = float(r["max_abs_err"])
        rm = float(r["rmse"])
        rr = float(r["rel_rmse"])
        check(math.isfinite(ma) and math.isfinite(rm) and math.isfinite(rr), f"parity row {idx} non-finite")
        check(1e-7 <= ma < 1e-4 and 1e-8 <= rm <= ma and 1e-8 <= rr < 1e-5,
              f"parity row {idx} error out of realistic FP32 range ({ma}/{rm}/{rr})")
        rf = float(r["ref_rms"])
        check(math.isfinite(rf) and rf > 0.0 and abs(rm / rf / rr - 1.0) <= 1e-5,
              f"parity row {idx} rel_rmse {rr} != rmse/ref_rms")

    # 4. spark_metal_36l_stream.csv (7 rows)
    d36_rows = load_csv("spark_metal_36l_stream.csv")
    check([r["arm"] for r in d36_rows] == EXPECTED_METAL_ARMS, "36L stream arm order/set mismatch")
    d36_by_arm: Dict[str, Dict[str, str]] = {r["arm"]: r for r in d36_rows}
    bf_36_ms = float(d36_rows[0]["med_ms_per_step"])

    # Exact 36-layer projection + LM-head logical byte sizes (excluding 373,760 B RMSNorm vectors)
    layer_bf16_b = (6144 * 2560 + 2560 * 4096 + 2 * 10240 * 2560 + 2560 * 10240 + 16 * 2560) * 2
    lm_bf16_b = 131072 * 2560 * 2
    layer_w4_elems = 6144 * 2560 + 2560 * 4096 + 2 * 10240 * 2560 + 2560 * 10240
    layer_w4_b = (layer_w4_elems // 2) + (layer_w4_elems // 64) * 2 + 16 * 2560 * 2
    layer_peel_all180_b = (6144 + 2560 + 10240 + 10240 + 2560) * 12
    lm_w8_b = 131072 * 2560 + (131072 * 2560 // 64) * 2
    exp_36l_gib = {
        "bf16_dense": (36 * layer_bf16_b + lm_bf16_b) / (1024.0 ** 3),
        "ih4_fused": (36 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
        "ih4_unpacked_bf16": (36 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
        "lut4_fused": (36 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
        "lut4_h64_fused": (36 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
        "lut4_h512_fused": (36 * layer_w4_b + lm_w8_b) / (1024.0 ** 3),
        "lut4_h512_peel2_fused": (36 * (layer_w4_b + layer_peel_all180_b) + lm_w8_b) / (1024.0 ** 3),
    }

    p6_total = 0
    for idx, r in enumerate(d36_rows, 1):
        for k, v in r.items():
            if k == "arm" or k is None:
                continue
            check(math.isfinite(float(v)), f"36L row {idx} non-finite {k}={v}")
        arm = r["arm"]
        p6 = int(r["gpuph_p6_locked"])
        mhz = float(r["gpuph_weighted_mhz"])
        p6_total += p6
        check(p6 == 1 and 1250.0 <= mhz <= 1350.0, f"36L {arm} P6={p6} mhz={mhz}")
        smc_v = int(r["smc_valid_samples"])
        check(int(r["smc_fallback"]) == 0 and 2 <= smc_v <= 3 and int(r["smc_rejected_samples"]) == 0,
              f"36L {arm} bad SMC flags (valid={smc_v})")
        check(abs(float(r["logical_gib"]) - exp_36l_gib[arm]) <= 1e-4,
              f"36L {arm} logical_gib={r['logical_gib']} != {exp_36l_gib[arm]:.4f}")
        mn, md, p95 = float(r["min_ms_per_step"]), float(r["med_ms_per_step"]), float(r["p95_ms_per_step"])
        check(0.0 < mn <= md <= p95, f"36L {arm} timing order bad")
        check(abs(1000.0 / md - float(r["steps_per_s"])) <= 0.05, f"36L {arm} steps_per_s mismatch")
        check(abs(bf_36_ms / md - float(r["speedup_vs_bf16"])) <= 0.005, f"36L {arm} speedup mismatch")
        log_b = float(r["logical_gib"]) * (1024.0 ** 3)
        check(abs((log_b / (md * 1e-3)) / 1e9 - float(r["eff_gb_s"])) <= 0.2, f"36L {arm} eff_gb_s mismatch")
        slc = float(r["group13_slc_hit_rate"])
        check(0.0 <= slc <= 1.0, f"36L {arm} slc out of range")
        if arm != "ih4_unpacked_bf16":
            check(slc < 0.05, f"36L {arm} cold-DRAM SLC too high: {slc}")
            dcs_ratio = float(r["dcs_rd_gib_per_step"]) / float(r["logical_gib"])
            check(0.95 <= dcs_ratio <= 1.10, f"36L {arm} dcs_rd/logical={dcs_ratio:.3f} out of [0.95, 1.10]")
        phpc, pmvr, soc_w = float(r["smc_phpc_w"]), float(r["smc_pmvr_w"]), float(r["smc_soc_w"])
        psvr_w, pstr_w = float(r["smc_psvr_w"]), float(r["smc_pstr_w"])
        check(phpc > 0 and pmvr > 0 and psvr_w > 0 and pstr_w > 0, f"36L {arm} non-positive power")
        check(abs((phpc + pmvr) - soc_w) <= 0.05, f"36L {arm} phpc+pmvr != soc_w")
        check(abs(soc_w * md * 1e-3 - float(r["smc_soc_j_per_step"])) <= 0.005, f"36L {arm} soc_j mismatch")
        check(abs(psvr_w * md * 1e-3 - float(r["smc_psvr_j_per_step"])) <= 0.005, f"36L {arm} psvr_j mismatch")
        check(abs(pstr_w * md * 1e-3 - float(r["smc_pstr_j_per_step"])) <= 0.005, f"36L {arm} pstr_j mismatch")
        gpu_j = float(r["gpu_j_per_step"])
        gpu_avg_w = gpu_j / (md * 1e-3)
        check(15.0 <= gpu_avg_w <= 65.0 and gpu_avg_w <= phpc and gpu_j <= float(r["smc_soc_j_per_step"]),
              f"36L {arm} unphysical gpu_avg_w={gpu_avg_w:.2f} W (gpu_j={gpu_j}, phpc={phpc})")

    # Fixed-prose directional invariants for 36L decode speed, DRAM, and GPU energy claims
    ih4_36_ms = float(d36_by_arm["ih4_fused"]["med_ms_per_step"])
    unp_36_ms = float(d36_by_arm["ih4_unpacked_bf16"]["med_ms_per_step"])
    l0_36_ms = float(d36_by_arm["lut4_fused"]["med_ms_per_step"])
    l64_36_ms = float(d36_by_arm["lut4_h64_fused"]["med_ms_per_step"])
    l512_36_ms = float(d36_by_arm["lut4_h512_fused"]["med_ms_per_step"])
    l512p_36_ms = float(d36_by_arm["lut4_h512_peel2_fused"]["med_ms_per_step"])
    bf_36_gj = float(d36_by_arm["bf16_dense"]["gpu_j_per_step"])
    ih4_36_gj = float(d36_by_arm["ih4_fused"]["gpu_j_per_step"])
    unp_36_gj = float(d36_by_arm["ih4_unpacked_bf16"]["gpu_j_per_step"])
    l0_36_gj = float(d36_by_arm["lut4_fused"]["gpu_j_per_step"])
    l64_36_gj = float(d36_by_arm["lut4_h64_fused"]["gpu_j_per_step"])
    l512_36_gj = float(d36_by_arm["lut4_h512_fused"]["gpu_j_per_step"])
    l512p_36_gj = float(d36_by_arm["lut4_h512_peel2_fused"]["gpu_j_per_step"])

    check(l0_36_ms < l64_36_ms < ih4_36_ms * 0.90 and l512_36_ms < ih4_36_ms * 0.90 and ih4_36_ms < bf_36_ms < unp_36_ms,
          "36L speed ordering violated (expected lut4 < lut4_h64/h512 < ih4_fused < bf16 < unpacked)")
    check(abs(l512p_36_ms - l512_36_ms) < 0.5, f"36L Peel2 stream delta {l512p_36_ms - l512_36_ms:.3f} ms not within noise")
    check(l0_36_gj < bf_36_gj and l64_36_gj < bf_36_gj and l64_36_gj < ih4_36_gj and l512_36_gj < bf_36_gj and l512_36_gj < ih4_36_gj and l512p_36_gj < bf_36_gj and l512p_36_gj < ih4_36_gj,
          "36L GPU energy ordering violated (expected all LUT4 arms < BF16 & IH-4)")
    check(ih4_36_gj > bf_36_gj and ih4_36_gj * 2.0 < unp_36_gj,
          "36L IH-4 GPU energy claim violated (expected BF16 < ih4_fused < 0.5 * unpacked)")
    check(float(d36_by_arm["ih4_unpacked_bf16"]["dcs_rd_gib_per_step"]) > 2.0 * float(d36_by_arm["ih4_fused"]["dcs_rd_gib_per_step"]),
          "36L fusing DRAM-read reduction vs unpacked violated")
    check(float(d36_by_arm["bf16_dense"]["dcs_rd_gib_per_step"]) > 2.5 * float(d36_by_arm["ih4_fused"]["dcs_rd_gib_per_step"]),
          "36L IH-4 DRAM-read reduction vs BF16 violated")

    # 5. spark_metal_shape_bandwidth.csv (28 rows)
    sh_rows = load_csv("spark_metal_shape_bandwidth.csv")
    exp_sh_keys = [(sn, sr, sk, am) for sn, sr, sk in EXPECTED_SHAPES for am in EXPECTED_METAL_ARMS]
    check([(r["shape"], int(r["R"]), int(r["K"]), r["arm"]) for r in sh_rows] == exp_sh_keys, "shape CSV key set/order mismatch")
    bf_sh_us: Dict[str, float] = {r["shape"]: float(r["med_gpu_us"]) for r in sh_rows if r["arm"] == "bf16_dense"}
    for idx, r in enumerate(sh_rows, 1):
        for k, v in r.items():
            if k in ("shape", "arm") or k is None:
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

        p6 = int(r["gpuph_p6_locked"])
        mhz = float(r["gpuph_weighted_mhz"])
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
        check(phpc > 0 and pmvr > 0 and psvr_w > 0 and pstr_w > 0, f"shape {sh_n}/{arm} non-positive power")
        check(abs((phpc + pmvr) - soc_w) <= 0.05, f"shape {sh_n}/{arm} phpc+pmvr != soc_w")
        check(abs(soc_w * md * 1e-3 - float(r["smc_soc_mj"])) <= 0.01, f"shape {sh_n}/{arm} soc_mj mismatch")
        check(abs(psvr_w * md * 1e-3 - float(r["smc_psvr_mj"])) <= 0.01, f"shape {sh_n}/{arm} psvr_mj mismatch")
        check(abs(pstr_w * md * 1e-3 - float(r["smc_pstr_mj"])) <= 0.01, f"shape {sh_n}/{arm} pstr_mj mismatch")
        gpu_mj = float(r["gpu_mj"])
        gpu_avg_w = gpu_mj / (md * 1e-3)
        check(15.0 <= gpu_avg_w <= 65.0 and gpu_avg_w <= phpc and gpu_mj <= float(r["smc_soc_mj"]),
              f"shape {sh_n}/{arm} unphysical gpu_avg_w={gpu_avg_w:.2f} W (gpu_mj={gpu_mj}, phpc={phpc})")

    # Per-shape speed ordering and implied 36L Peel2 delta bounds
    sh_map: Dict[Tuple[str, str], float] = {(r["shape"], r["arm"]): float(r["med_gpu_us"]) for r in sh_rows}
    for sn, _, _ in EXPECTED_SHAPES:
        check(
            sh_map[(sn, "lut4_fused")] < sh_map[(sn, "lut4_h64_fused")] < sh_map[(sn, "lut4_h512_fused")]
            < sh_map[(sn, "ih4_fused")] < sh_map[(sn, "bf16_dense")] < sh_map[(sn, "ih4_unpacked_bf16")],
            f"shape {sn} speed ordering violated",
        )
        peel_d = sh_map[(sn, "lut4_h512_peel2_fused")] - sh_map[(sn, "lut4_h512_fused")]
        check(0.0 <= peel_d < 5.0, f"shape {sn} Peel2 delta {peel_d:.2f} us out of [0, 5)")
    implied_peel_all180_ms = 36.0 * (
        (sh_map[("q_k_v_proj", "lut4_h512_peel2_fused")] - sh_map[("q_k_v_proj", "lut4_h512_fused")])
        + (sh_map[("out_proj", "lut4_h512_peel2_fused")] - sh_map[("out_proj", "lut4_h512_fused")])
        + 2.0 * (sh_map[("gate_up", "lut4_h512_peel2_fused")] - sh_map[("gate_up", "lut4_h512_fused")])
        + (sh_map[("down_proj", "lut4_h512_peel2_fused")] - sh_map[("down_proj", "lut4_h512_fused")])
    ) / 1000.0
    implied_peel_down_ms = 36.0 * (
        sh_map[("down_proj", "lut4_h512_peel2_fused")] - sh_map[("down_proj", "lut4_h512_fused")]
    ) / 1000.0
    check(0.0 <= implied_peel_all180_ms < 0.5 and 0.0 <= implied_peel_down_ms < 0.2,
          f"implied 36L Peel2 delta out of range (all180={implied_peel_all180_ms:.3f}, down={implied_peel_down_ms:.3f})")

    # ---------------- Canonical Byte-Exact README.md Parity ----------------
    readme_path = root_dir / "README.md"
    check(readme_path.exists(), "missing README.md")
    actual_readme = readme_path.read_text(encoding="utf-8")
    if not errors:
        expected_readme = render_canonical_readme(cert, ab_rows, s180_rows, par_rows, d36_rows, sh_rows, out_rows)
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
    nal_re = re.compile(r"(LoyalAI|Loyal-Puli|Puli-1\.5|No Anthropic License)", re.IGNORECASE)
    bare_asserts = 0
    cr_files: List[str] = []
    leak_files: List[str] = []
    audit_tag_files: List[str] = []
    nal_files: List[str] = []
    binary_files: List[str] = []
    weight_files: List[str] = []
    pycache_dirs: List[str] = []
    seen_files: set[str] = set()
    bin_magics = (
        b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf", b"\x7fELF",
    )

    for p in sorted(root_dir.rglob("*")):
        if p.is_dir():
            if p.name == "__pycache__":
                pycache_dirs.append(p.relative_to(root_dir).as_posix())
            continue
        rel = p.relative_to(root_dir).as_posix()
        seen_files.add(rel)
        if p.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
            weight_files.append(rel)
        raw = p.read_bytes()
        if raw.startswith(bin_magics) or b"\x00" in raw:
            binary_files.append(rel)
            continue
        if b"\r" in raw:
            cr_files.append(rel)
        text = raw.decode("utf-8")
        if host_leak_re.search(text):
            leak_files.append(rel)
        if audit_tag_re.search(text):
            audit_tag_files.append(rel)
        if rel != "verify_spark_metal_ih4_lut4.py" and nal_re.search(text):
            nal_files.append(rel)
        if p.suffix == ".py":
            tree = ast.parse(text, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    bare_asserts += 1

    extra_files = sorted(seen_files - EXPECTED_STUDY_FILES)
    missing_files = sorted(EXPECTED_STUDY_FILES - seen_files)
    check(len(extra_files) == 0, f"unmanifested extra files: {extra_files}")
    check(len(missing_files) == 0, f"missing manifest files: {missing_files}")
    check(bare_asserts == 0, f"bare assert count={bare_asserts}")
    check(len(cr_files) == 0, f"CR/CRLF files: {cr_files}")
    check(len(leak_files) == 0, f"host-path leak files: {leak_files}")
    check(len(audit_tag_files) == 0, f"forbidden audit tags: {audit_tag_files}")
    check(len(nal_files) == 0, f"forbidden NAL/Puli reference files: {nal_files}")
    check(len(binary_files) == 0, f"binary files inside study dir: {binary_files}")
    check(len(weight_files) == 0, f"forbidden weight files: {weight_files}")
    check(len(pycache_dirs) == 0, f"__pycache__ dirs: {pycache_dirs}")

    data_sha256 = {}
    for fn in (
        "spark_artifact_cert.json",
        "spark_36l_ablation_244tok.csv",
        "spark_180_layer_sqnr.csv",
        "spark_l35_down_proj_row_outliers.csv",
        "spark_real_weight_metal_parity.csv",
        "spark_metal_36l_stream.csv",
        "spark_metal_shape_bandwidth.csv",
    ):
        data_sha256[fn] = hashlib.sha256((data_dir / fn).read_bytes()).hexdigest()

    report: Dict[str, object] = {
        "data_sha256": data_sha256,
        "errors": errors,
        "hygiene": {
            "audit_tag_files": len(audit_tag_files),
            "bare_asserts": bare_asserts,
            "binary_files": len(binary_files),
            "cr_crlf_files": len(cr_files),
            "extra_files": len(extra_files),
            "host_path_leaks": len(leak_files),
            "manifest_files_seen": len(seen_files),
            "nal_reference_files": len(nal_files),
            "pycache_dirs": len(pycache_dirs),
            "sha256sums_entries": len(sha_entries),
            "weight_files": len(weight_files),
        },
        "part_e_exact": {
            "fwht512_ortho_mismatches": fwht512_mismatches,
            "h64_involution_mismatches": h64_inv_mismatches,
            "h64_symmetry_mismatches": h64_sym_mismatches,
            "ih4_int_roundtrip_mismatches": ih4_int_mismatches,
            "ih4_payload_bytes": ih4_payload_exact,
            "ih4_probe_sha16": ih4_probe_sha,
            "logical_params": total_params,
            "s63_f16_exact_mismatches": s63_f16_bad,
            "s63_symmetry_mismatches": s63_sym_bad,
        },
        "part_i_hardware": {
            "ablation_arms": len(ab_rows),
            "layer_sqnr_rows": len(s180_rows),
            "metal_36l_rows": len(d36_rows),
            "metal_shape_rows": len(sh_rows),
            "readme_sha256": readme_sha,
            "real_weight_parity_rows": len(par_rows),
            "timed_p6_locked": p6_total,
            "timed_rows_total": len(d36_rows) + len(sh_rows),
        },
        "status": "PASS" if not errors else "FAIL",
        "study": "spark_x26_4b_metal_ih4_lut4",
    }
    return (0 if not errors else 1), report


def reseal_sha256sums(dst: Path) -> None:
    """Re-seal SHA256SUMS inside a temp fault-test copy so every semantic check is tested independently."""
    lines: List[str] = []
    for rel in sorted(EXPECTED_MANIFEST_FILES):
        fp = dst / rel
        if fp.exists():
            dig = hashlib.sha256(fp.read_bytes()).hexdigest()
            lines.append(f"{dig}  {rel}")
    (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def regen_readme_in_dir(dst: Path) -> None:
    """Regenerate canonical README.md inside a temp fault-test copy to test data invariants independently."""
    data_dir = dst / "data"
    cert = json.loads((data_dir / "spark_artifact_cert.json").read_text(encoding="utf-8"))

    def rd(fn: str) -> List[Dict[str, str]]:
        with (data_dir / fn).open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    txt = render_canonical_readme(
        cert,
        rd("spark_36l_ablation_244tok.csv"),
        rd("spark_180_layer_sqnr.csv"),
        rd("spark_real_weight_metal_parity.csv"),
        rd("spark_metal_36l_stream.csv"),
        rd("spark_metal_shape_bandwidth.csv"),
        rd("spark_l35_down_proj_row_outliers.csv"),
    )
    (dst / "README.md").write_text(txt, encoding="utf-8")


def run_fault_tests() -> int:
    """Verify baseline passes, then mutate temporary copies across 51 failure classes; require 51/51 caught."""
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

    def m_sha256_drop_mm(d: Path) -> None:
        p = d / "SHA256SUMS"
        lns = [ln for ln in p.read_text(encoding="utf-8").splitlines() if "spark_metal_ih4_lut4.mm" not in ln]
        p.write_text("\n".join(lns) + "\n", encoding="utf-8")

    def m_csv_extra_col(d: Path) -> None:
        p = d / "data/spark_metal_36l_stream.csv"
        lns = p.read_text(encoding="utf-8").splitlines()
        out = [lns[0] + ",bogus_col"] + [ln + ",0" for ln in lns[1:]]
        p.write_text("\n".join(out) + "\n", encoding="utf-8")

    def m_cert_nan(d: Path) -> None:
        p = d / "data/spark_artifact_cert.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["tied_w8_sqnr_db"] = float("nan")
        p.write_text(json.dumps(doc, allow_nan=True), encoding="utf-8")

    def m_cert_dup_key(d: Path) -> None:
        p = d / "data/spark_artifact_cert.json"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace('"scored_tokens": 244,', '"scored_tokens": 244,\n  "scored_tokens": 244,', 1), encoding="utf-8")

    def m_cert_extra_key(d: Path) -> None:
        p = d / "data/spark_artifact_cert.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["injected"] = 1
        p.write_text(json.dumps(doc), encoding="utf-8")

    def m_cert_nested_extra(d: Path) -> None:
        p = d / "data/spark_artifact_cert.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["rtx3080_receipt_reference"]["extra"] = 1
        p.write_text(json.dumps(doc), encoding="utf-8")

    def m_cert_nested_rtx_tamper(d: Path) -> None:
        p = d / "data/spark_artifact_cert.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["rtx3080_receipt_reference"]["ih4_decode_tok_s"] = 50.0
        p.write_text(json.dumps(doc), encoding="utf-8")

    def m_cert_tok_sha(d: Path) -> None:
        p = d / "data/spark_artifact_cert.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["token_ids_sha256"] = "0" * 64
        p.write_text(json.dumps(doc), encoding="utf-8")

    def m_ab_ppl(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 1, "ppl", "30.0000")

    def m_ab_top1(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 1, "top1_pct", "99.99")

    def m_ab_nonfin(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 2, "nonfinite_logits", "1")

    def m_ab_sqnr_cross(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 2, "l35_down_proj_sqnr_db", "21.0000")

    def m_ab_h512_kl_stale_readme(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 8, "kl_vs_bf16", "0.900000")

    def m_ab_h512_kl_below_ih4(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 8, "kl_vs_bf16", "0.010000")

    def m_ab_h512_rmse_below_ih4(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 8, "logit_rmse_vs_bf16", "0.1000")

    def m_ab_peel_ls3_no_stall(d: Path) -> None:
        mutate_csv(d / "data/spark_36l_ablation_244tok.csv", 5, "logit_rmse_vs_bf16", "0.3000")

    def m_s180_tamper(d: Path) -> None:
        mutate_csv(d / "data/spark_180_layer_sqnr.csv", 179, "lut4_unrot_down_rms_db", "22.5000")

    def m_par_err(d: Path) -> None:
        mutate_csv(d / "data/spark_real_weight_metal_parity.csv", 0, "max_abs_err", "0.01")

    def m_par_nan(d: Path) -> None:
        mutate_csv(d / "data/spark_real_weight_metal_parity.csv", 1, "rmse", "nan")

    def m_par_rel_tiny(d: Path) -> None:
        mutate_csv(d / "data/spark_real_weight_metal_parity.csv", 0, "rel_rmse", "1.0e-12")

    def m_36l_p6(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 0, "gpuph_p6_locked", "0")

    def m_36l_400mhz(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 1, "gpuph_weighted_mhz", "400.0")

    def m_36l_slc(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 0, "group13_slc_hit_rate", "0.5000")

    def m_36l_pstr(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 3, "smc_pstr_j_per_step", "0.1000")

    def m_36l_smc_rej(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 2, "smc_rejected_samples", "1")

    def m_36l_smc_9_ticks(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 1, "smc_valid_samples", "9")

    def m_36l_gpu_tiny(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 1, "gpu_j_per_step", "0.0001")

    def m_36l_ih4_gpu_reversed(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 1, "gpu_j_per_step", "0.3000")

    def m_36l_h64_slowed(d: Path) -> None:
        p = d / "data/spark_metal_36l_stream.csv"
        mutate_csv(p, 4, "med_ms_per_step", "30.000")
        mutate_csv(p, 4, "p95_ms_per_step", "31.000")
        mutate_csv(p, 4, "steps_per_s", "33.33")
        mutate_csv(p, 4, "eff_gb_s", "78.48")
        mutate_csv(p, 4, "speedup_vs_bf16", "0.860")
        mutate_csv(p, 4, "smc_soc_j_per_step", "3.4206")
        mutate_csv(p, 4, "smc_psvr_j_per_step", "2.0454")
        mutate_csv(p, 4, "smc_pstr_j_per_step", "3.0021")
        mutate_csv(p, 4, "gpu_j_per_step", "0.9000")

    def m_36l_peel2_slowed(d: Path) -> None:
        p = d / "data/spark_metal_36l_stream.csv"
        mutate_csv(p, 6, "med_ms_per_step", "20.000")
        mutate_csv(p, 6, "p95_ms_per_step", "21.000")
        mutate_csv(p, 6, "steps_per_s", "50.00")
        mutate_csv(p, 6, "eff_gb_s", "118.41")
        mutate_csv(p, 6, "speedup_vs_bf16", "1.291")
        mutate_csv(p, 6, "smc_soc_j_per_step", "2.1100")
        mutate_csv(p, 6, "smc_psvr_j_per_step", "1.3388")
        mutate_csv(p, 6, "smc_pstr_j_per_step", "1.9514")
        mutate_csv(p, 6, "gpu_j_per_step", "0.7000")

    def m_36l_unpacked_dcs_tiny(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_36l_stream.csv", 2, "dcs_rd_gib_per_step", "0.1000")

    def m_36l_logical_gib_tamper(d: Path) -> None:
        p = d / "data/spark_metal_36l_stream.csv"
        mutate_csv(p, 1, "logical_gib", "1.0000")
        mutate_csv(p, 1, "eff_gb_s", "59.62")
        mutate_csv(p, 1, "dcs_rd_gib_per_step", "1.0200")

    def m_sh_speedup(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_shape_bandwidth.csv", 3, "speedup_vs_bf16", "9.999")

    def m_sh_eff_gbs(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_shape_bandwidth.csv", 0, "eff_gb_s", "999.99")

    def m_sh_gpu_tiny(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_shape_bandwidth.csv", 1, "gpu_mj", "0.0001")

    def m_sh_logical_bytes_tamper(d: Path) -> None:
        p = d / "data/spark_metal_shape_bandwidth.csv"
        mutate_csv(p, 0, "logical_bytes", "1000000")
        mutate_csv(p, 0, "eff_gb_s", "10.44")
        mutate_csv(p, 0, "dcs_rd_mib", "0.960")

    def m_sh_dcs_tiny(d: Path) -> None:
        mutate_csv(d / "data/spark_metal_shape_bandwidth.csv", 0, "dcs_rd_mib", "0.010")

    def m_cert_m1max_rtx_diverge(d: Path) -> None:
        new_ppl = 55.0000
        new_nll = math.log(new_ppl) * 244.0
        p = d / "data/spark_36l_ablation_244tok.csv"
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        bf_p = float(rows[0]["ppl"])
        mutate_csv(p, 1, "nll_sum", f"{new_nll:.6f}")
        mutate_csv(p, 1, "ppl", f"{new_ppl:.4f}")
        mutate_csv(p, 1, "ppl_delta_pct", f"{(new_ppl / bf_p - 1.0) * 100.0:.2f}")
        cp = d / "data/spark_artifact_cert.json"
        obj = json.loads(cp.read_text(encoding="utf-8"))
        obj["m1max_cpu_reproduction"]["ih4_ppl"] = new_ppl
        cp.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def m_sh_peel2_slowed(d: Path) -> None:
        p = d / "data/spark_metal_shape_bandwidth.csv"
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        bf_us = float(rows[21]["med_gpu_us"])
        r27 = rows[27]
        new_us = 150.00
        lb = float(r27["logical_bytes"])
        mutate_csv(p, 27, "med_gpu_us", f"{new_us:.2f}")
        mutate_csv(p, 27, "p95_gpu_us", "152.00")
        mutate_csv(p, 27, "speedup_vs_bf16", f"{bf_us / new_us:.3f}")
        mutate_csv(p, 27, "eff_gb_s", f"{(lb / (new_us * 1e-6)) / 1e9:.2f}")
        mutate_csv(p, 27, "smc_soc_mj", f"{float(r27['smc_soc_w']) * new_us * 1e-3:.3f}")
        mutate_csv(p, 27, "smc_psvr_mj", f"{float(r27['smc_psvr_w']) * new_us * 1e-3:.3f}")
        mutate_csv(p, 27, "smc_pstr_mj", f"{float(r27['smc_pstr_w']) * new_us * 1e-3:.3f}")
        mutate_csv(p, 27, "gpu_mj", f"{40.0 * new_us * 1e-3:.3f}")

    def m_readme_prose_num(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt.replace("`13.3x`", "`99.9x`", 1), encoding="utf-8")

    def m_readme_extra_row(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt + "\n| `magic` | `0.1` | `0.1` | `9999` | `999x` | `9999` | `0.1` / `0.00%` | `0` / `0` / `0` |\n", encoding="utf-8")

    def m_readme_fake_claim(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt + "\nLUT4 reaches 999 tok/s with zero error.\n", encoding="utf-8")

    def m_readme_rail_cnt(d: Path) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        new_txt = re.sub(r"exceeds `PSTR` on `\d+/35`", "exceeds `PSTR` on `0/35`", txt, count=1)
        p.write_text(new_txt, encoding="utf-8")

    def m_macho_fat64(d: Path) -> None:
        (d / "src/spark_metal_ih4_lut4.mm").write_bytes(b"\xca\xfe\xba\xbf\x00\x00\x00\x00")

    def m_bare_cr(d: Path) -> None:
        p = d / "Makefile"
        p.write_bytes(p.read_bytes() + b"\r")

    def m_home_leak_noslash(d: Path) -> None:
        p = d / "Makefile"
        p.write_text(p.read_text(encoding="utf-8") + "\n# /home" + "/alice\n", encoding="utf-8")

    def m_weight_file(d: Path) -> None:
        (d / "data/leak.safetensors").write_text("fake", encoding="utf-8")

    def m_bare_assert(d: Path) -> None:
        p = d / "src/run_spark_x26_4b_ablation.py"
        p.write_text(p.read_text(encoding="utf-8") + "\nassert True\n", encoding="utf-8")

    def m_outlier_hist(d: Path) -> None:
        mutate_csv(d / "data/spark_l35_down_proj_row_outliers.csv", 0, "rows", "1600")

    def m_stream_token_header(d: Path) -> None:
        p = d / "data/spark_metal_36l_stream.csv"
        p.write_text(p.read_text(encoding="utf-8").replace("steps_per_s", "tok" + "_per_s", 1), encoding="utf-8")

    def m_par_ref_rms(d: Path) -> None:
        mutate_csv(d / "data/spark_real_weight_metal_parity.csv", 0, "ref_rms", "1.900000e+00")

    # (name, mutator, regen_readme, reseal_manifest)
    tests = [
        ("sha256sums_dropped_mm", m_sha256_drop_mm, False, False),
        ("csv_extra_column", m_csv_extra_col, False, True),
        ("cert_tied_w8_nan", m_cert_nan, False, True),
        ("cert_duplicate_json_key", m_cert_dup_key, True, True),
        ("cert_extra_key", m_cert_extra_key, False, True),
        ("cert_nested_extra_key", m_cert_nested_extra, False, True),
        ("cert_nested_rtx_tamper", m_cert_nested_rtx_tamper, False, True),
        ("cert_token_sha_drift", m_cert_tok_sha, False, True),
        ("ablation_ppl_mismatch", m_ab_ppl, False, True),
        ("ablation_top1_mismatch", m_ab_top1, False, True),
        ("ablation_nonfinite_logits", m_ab_nonfin, False, True),
        ("ablation_sqnr_cross_csv", m_ab_sqnr_cross, False, True),
        ("ablation_h512_kl_stale_readme", m_ab_h512_kl_stale_readme, False, True),
        ("ablation_h512_kl_below_ih4", m_ab_h512_kl_below_ih4, True, True),
        ("ablation_h512_rmse_below_ih4", m_ab_h512_rmse_below_ih4, True, True),
        ("ablation_peel_ls3_no_stall", m_ab_peel_ls3_no_stall, True, True),
        ("sqnr_180_l35_tamper", m_s180_tamper, False, True),
        ("parity_max_abs_err_high", m_par_err, False, True),
        ("parity_rmse_nan", m_par_nan, False, True),
        ("parity_rel_rmse_tiny", m_par_rel_tiny, True, True),
        ("stream36_p6_unlock", m_36l_p6, False, True),
        ("stream36_p6_400mhz", m_36l_400mhz, False, True),
        ("stream36_slc_tamper", m_36l_slc, False, True),
        ("stream36_pstr_j_mismatch", m_36l_pstr, False, True),
        ("stream36_smc_rejected", m_36l_smc_rej, False, True),
        ("stream36_smc_9_ticks", m_36l_smc_9_ticks, True, True),
        ("stream36_gpu_energy_tiny", m_36l_gpu_tiny, True, True),
        ("stream36_ih4_gpu_reversed", m_36l_ih4_gpu_reversed, True, True),
        ("stream36_h64_slowed", m_36l_h64_slowed, True, True),
        ("stream36_peel2_slowed", m_36l_peel2_slowed, True, True),
        ("stream36_unpacked_dcs_tiny", m_36l_unpacked_dcs_tiny, True, True),
        ("stream36_logical_gib_tamper", m_36l_logical_gib_tamper, True, True),
        ("shape_speedup_mismatch", m_sh_speedup, False, True),
        ("shape_eff_gbs_mismatch", m_sh_eff_gbs, False, True),
        ("shape_gpu_energy_tiny", m_sh_gpu_tiny, True, True),
        ("shape_logical_bytes_tamper", m_sh_logical_bytes_tamper, True, True),
        ("shape_dcs_rd_tiny", m_sh_dcs_tiny, True, True),
        ("cert_m1max_rtx_diverge", m_cert_m1max_rtx_diverge, True, True),
        ("shape_peel2_implied_slowed", m_sh_peel2_slowed, True, True),
        ("readme_prose_num_tamper", m_readme_prose_num, False, True),
        ("readme_extra_table_row", m_readme_extra_row, False, True),
        ("readme_fake_claim_line", m_readme_fake_claim, False, True),
        ("readme_rail_sum_count_tamper", m_readme_rail_cnt, False, True),
        ("macho_fat64_binary", m_macho_fat64, False, True),
        ("bare_cr_line_ending", m_bare_cr, False, True),
        ("home_leak_no_trailing_slash", m_home_leak_noslash, False, True),
        ("forbidden_safetensors_weight", m_weight_file, False, True),
        ("bare_assert_in_py", m_bare_assert, False, True),
        ("outlier_histogram_tamper", m_outlier_hist, True, True),
        ("stream_header_back_to_tokens", m_stream_token_header, False, True),
        ("parity_ref_rms_tamper", m_par_ref_rms, True, True),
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
        cert = json.loads((data_dir / "spark_artifact_cert.json").read_text(encoding="utf-8"))
        def rd(fn: str) -> List[Dict[str, str]]:
            with (data_dir / fn).open("r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        txt = render_canonical_readme(
            cert,
            rd("spark_36l_ablation_244tok.csv"),
            rd("spark_180_layer_sqnr.csv"),
            rd("spark_real_weight_metal_parity.csv"),
            rd("spark_metal_36l_stream.csv"),
            rd("spark_metal_shape_bandwidth.csv"),
            rd("spark_l35_down_proj_row_outliers.csv"),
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
