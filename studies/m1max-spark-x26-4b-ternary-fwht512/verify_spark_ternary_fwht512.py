#!/usr/bin/env python3
"""
Offline pure-stdlib verifier for Spark-X2.6-4B (Apache-2.0) Ternary 5-Trits/Byte + FWHT-512 Metal Study.
Zero bare asserts, zero external dependencies, 3-mode Python -I parity safe.

This is a consistency check of committed receipts against each other and against hand-set bounds. It never
runs the Metal engine, the evaluator or the weights, so it cannot confirm that a measurement is true.

Performs:
  1. Independent pure-Python exact mathematical proofs:
       - Exhaustive 256-byte base-3 5-trits/byte codec bijection (0..242 legal, 243..255 illegal).
       - Exact Fraction(143, 80) == 1.7875 bpw (K=2560/10240, 144/180 matrices),
         tail-exact Fraction(229, 128) == 1.7890625 bpw (out_proj K=4096, 36/180 matrices),
         and Fraction(35, 16) == 2.1875 bpw (unpacked 2-bit bit-slip), plus exact 36L byte budgets.
       - Exhaustive 65,536-pattern IEEE-754 binary16 bit-slip mask (0xC000 -> {+0,-0,+2,-2}*0.5, 0 NaN/Inf).
       - Exact binary16 dyadic gain LUT {635/1024, 1761/2048, 1147/1024, 379/256} hex & FP32 drift.
       - Exact integer FWHT-512 orthogonality proof (H_512^T H_512 = 512 I).
  2. Strict duplicate-key-rejecting JSON cert verification + exact nested key sets + cross-file pinning.
  3. Strict csv.reader header & zero-ragged-row verification across ALL 7 CSVs (262 data rows total):
       - spark_180_kurtosis_sqnr.csv (180 rows): kurtosis collapse, Gaussianization, and SQNR invariants.
       - spark_l35_down_real_act_eval.csv (6 rows): exact signal-RMS self-consistency (all-248 & non-BOS),
         physical PPL/KL/logit bounds, and uncapped H64 vs FWHT-512 vs Peel2 ordering invariants.
       - spark_l35_down_7seed.csv (21 rows): 7-diagonal stability, seed-0 exact tie, 7/7 H64 > FWHT-512 &
         Peel2 > H64 SQNR separation.
       - spark_36l_ternary_244tok.csv (6 rows): cross-file recomputed W4/down/L35/min SQNR from 180-row CSV,
         exact exp(NLL/244) PPL, realistic upper bounds, and zero-shot rate-distortion collapse invariants.
       - spark_ternary_metal_36l_stream.csv (7 rows): P6 lock [1285, 1350] MHz, duty >= 0.99, physical
         GPU & SMC power bounds, cold-DRAM DCS RD, Tick-2 SMC rej==0/fb==0, and arm ordering invariants.
       - spark_ternary_metal_shapes.csv (24 rows): exact BPW/ring/BW/DCS/IOR/SMC checks + out_proj < gate_up.
       - spark_ternary_real_weight_parity.csv (18 rows): exact ref_rms & rel_rmse == rmse/ref_rms consistency,
         realistic FP32 parity bounds [1e-7, 1e-4), and 0 NaN/poison across all GEMV PSOs.
  4. Full byte-exact canonical README.md reconstruction from verified artifacts (zero hardcoded data
     metrics, explicit projection-only per-step labeling with zero synthetic tok/s or ms/tok).
  5. Exact 14-file SHA256SUMS manifest pin, zero unmanifested files/__pycache__/binaries/Fat64/weights/
     CRLF/host paths/bare asserts/non-Apache refs, and 70-probe --fault-test.
"""
import ast
import csv
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fail(msg: str) -> None:
    sys.stderr.write(f"FAIL: {msg}\n")
    raise SystemExit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def finite_num(raw, ctx: str, allow_zero: bool = False, allow_neg: bool = False) -> float:
    if isinstance(raw, bool):
        fail(f"Boolean where numeric expected in {ctx}: {raw!r}")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        fail(f"Non-numeric field in {ctx}: {raw!r}")
    check(math.isfinite(v), f"Non-finite field in {ctx}: {raw!r}")
    if not allow_neg:
        if allow_zero:
            check(v >= 0.0, f"Negative field in {ctx}: {v}")
        else:
            check(v > 0.0, f"Non-positive field in {ctx}: {v}")
    return v


def strict_int(raw, ctx: str) -> int:
    if isinstance(raw, bool):
        fail(f"Boolean where int expected in {ctx}: {raw!r}")
    try:
        iv = int(raw)
    except (TypeError, ValueError):
        fail(f"Non-integer field in {ctx}: {raw!r}")
    check(str(iv) == str(raw).strip(), f"Non-canonical integer in {ctx}: {raw!r}")
    return iv


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def loads_json_no_dupes(text: str, ctx: str) -> dict:
    def _pairs(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                fail(f"Duplicate JSON key {k!r} in {ctx}")
            out[k] = v
        return out

    obj = json.loads(text, object_pairs_hook=_pairs)
    check(isinstance(obj, dict), f"Top-level JSON must be object in {ctx}")
    return obj


def read_csv_strict(path: Path, expected_header: list, ctx: str) -> list:
    check(path.exists(), f"Missing CSV: {path.name}")
    with path.open("r", newline="", encoding="utf-8") as fp:
        rdr = csv.reader(fp)
        all_rows = list(rdr)
    check(len(all_rows) >= 2, f"Empty CSV in {ctx}")
    header = all_rows[0]
    check(header == expected_header, f"Header mismatch in {ctx}: got {header} vs expected {expected_header}")
    out = []
    for li, row in enumerate(all_rows[1:], start=2):
        check(len(row) == len(expected_header), f"Ragged CSV row {li} in {ctx}: {len(row)} cols != {len(expected_header)}")
        out.append(dict(zip(expected_header, row)))
    return out


EXPECTED_MANIFEST_FILES = {
    "Makefile",
    "README.md",
    "data/spark_180_kurtosis_sqnr.csv",
    "data/spark_36l_ternary_244tok.csv",
    "data/spark_l35_down_7seed.csv",
    "data/spark_l35_down_real_act_eval.csv",
    "data/spark_ternary_cert.json",
    "data/spark_ternary_metal_36l_stream.csv",
    "data/spark_ternary_metal_shapes.csv",
    "data/spark_ternary_real_weight_parity.csv",
    "r4.sh",
    "src/run_spark_ternary_fwht512_eval.py",
    "src/spark_ternary_fwht512_metal.mm",
    "verify_spark_ternary_fwht512.py",
}

EXPECTED_SHARD_SHAS = [
    "9ba8a59a47ce4197d5c749c76c04272e0b4b880747b31b9167a82d8757e90665",
    "f0cad973670dda858a177d62a1845f9ec3c3e2a7a1cdbd34f98ab6789fbd452d",
    "479c8aecd24d1d4c6c2243541b36acc6a84df4c0706a7ccaacda748eac46b8e8",
    "766cd843c58676b0be533b465368a76f574f36bea074f4d16f7e37d910423d08",
    "e2cb22cc6aa1dccdc30042170841058a1a8cffb7e9eb57356c86ae14fc4ca0e3",
]
EXPECTED_IH4_SHA = "c4f277d3641f18db399a2f04814163026f6a0563661842ac4941a91b010eb9c9"
EXPECTED_TOK_SHA = "a23fbe31d0084082ee58b1a737977956056e84318f9822fe655c550d7673d8e1"

GAIN_SPECS = (
    (0, Fraction(635, 1024), 0x38F6, Fraction(62, 100)),
    (1, Fraction(1761, 2048), 0x3AE1, Fraction(86, 100)),
    (2, Fraction(1147, 1024), 0x3C7B, Fraction(112, 100)),
    (3, Fraction(379, 256), 0x3DEC, Fraction(148, 100)),
)

PROJ_SPECS = (
    ("self_attn.q_k_v_proj", 6144, 2560),
    ("self_attn.out_proj", 2560, 4096),
    ("mlp.gate_proj", 10240, 2560),
    ("mlp.up_proj", 10240, 2560),
    ("mlp.down_proj", 2560, 10240),
)

EVAL_ARMS = (
    "bf16_ref",
    "ternary_unrot_f16lut",
    "ternary_h64_d64_f16lut",
    "ternary_h512_d512_f16lut",
    "ternary_h512_d512_f32lut",
    "ternary_h512_d512_peel2_f16lut",
)

SEED7_ARMS = (
    "ternary_h64_d64_f16lut",
    "ternary_h512_d512_f16lut",
    "ternary_h512_d512_peel2_f16lut",
)

EXPECTED_SEEDS = (
    20261826,
    20262228,
    20263230,
    20264234,
    20265238,
    20266240,
    20267244,
)

DECODE_36L_ARMS = (
    "bf16_dense",
    "ternary_5t_checked_reg",
    "ternary_5t_checked_r8",
    "ternary_5t_checked_peel2_r8",
    "ternary_5t_unchecked_r8",
    "ternary_5t_unchecked_norot",
    "ternary_2b_r8",
)

SHAPE_SPECS = (
    ("q_k_v_proj", 6144, 2560),
    ("out_proj", 2560, 4096),
    ("gate_up", 10240, 2560),
    ("down_proj", 2560, 10240),
)

SHAPE_ARMS = (
    "bf16_dense",
    "ternary_5t_checked_reg",
    "ternary_5t_checked_r8",
    "ternary_5t_checked_peel2_r8",
    "ternary_5t_unchecked_r8",
    "ternary_2b_r8",
)

PARITY_TARGETS = (
    ("L0_self_attn.q_k_v_proj", "ternary_5t_f16lut_r8", 6144, 2560),
    ("L0_self_attn.q_k_v_proj", "ternary_5t_f16lut_reg", 6144, 2560),
    ("L0_self_attn.q_k_v_proj", "ternary_2b_r8", 6144, 2560),
    ("L0_self_attn.q_k_v_proj", "bf16_dense", 6144, 2560),
    ("L35_self_attn.out_proj", "ternary_5t_f16lut_r8", 2560, 4096),
    ("L35_self_attn.out_proj", "ternary_5t_f16lut_reg", 2560, 4096),
    ("L35_self_attn.out_proj", "ternary_2b_r8", 2560, 4096),
    ("L35_self_attn.out_proj", "ternary_5t_unchecked_r8", 2560, 4096),
    ("L35_mlp.gate_proj", "ternary_5t_f16lut_r8", 10240, 2560),
    ("L35_mlp.gate_proj", "ternary_5t_f16lut_reg", 10240, 2560),
    ("L35_mlp.gate_proj", "ternary_2b_r8", 10240, 2560),
    ("L35_mlp.down_proj", "ternary_5t_f16lut_r8", 2560, 10240),
    ("L35_mlp.down_proj", "ternary_5t_f16lut_reg", 2560, 10240),
    ("L35_mlp.down_proj", "ternary_2b_r8", 2560, 10240),
    ("L35_mlp.down_proj", "ternary_5t_unchecked_r8", 2560, 10240),
    ("L35_mlp.down_proj", "bf16_dense", 2560, 10240),
    ("L35_mlp.down_proj", "ternary_5t_f32lut_r8", 2560, 10240),
    ("L35_mlp.down_proj", "ternary_5t_peel2_r8", 2560, 10240),
)


def row_bytes_5t(k: int) -> int:
    n_sb = k // 640
    tail = k - n_sb * 640
    row_u32 = n_sb * 32 + (tail + 19) // 20
    return row_u32 * 4 + (k // 128) * 3


def row_bytes_2b(k: int) -> int:
    return (k // 16) * 4 + (k // 128) * 3


def fwht_int(vec: list) -> list:
    a = list(vec)
    n = len(a)
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h <<= 1
    return a


CHECKED_5T_ARMS = ("ternary_5t_checked_reg", "ternary_5t_checked_r8", "ternary_5t_checked_peel2_r8")


def render_canonical_readme(
    cert: dict,
    k180_map: dict,
    l35_map: dict,
    s7_map: dict,
    e36_map: dict,
    d36_map: dict,
    sh_map: dict,
    par_rows: list,
    shannon_eff: float,
    rmsnorm_kib: float,
    bf16_ring_gib: float,
) -> str:
    l35k = k180_map[(35, "mlp.down_proj")]
    l35u = k180_map[(35, "mlp.up_proj")]
    l29d = k180_map[(29, "mlp.down_proj")]

    l35_ex_raw = float(l35k["raw_excess_kurt"])
    l35_ex_64 = float(l35k["h64_excess_kurt"])
    l35_ex_512 = float(l35k["h512_excess_kurt"])
    l35_rk_raw = float(l35k["raw_row_kurt_max"])
    l35_rk_512 = float(l35k["h512_row_kurt_max"])
    l35_mr_raw = float(l35k["raw_max_over_rms"])
    l35_mr_512 = float(l35k["h512_max_over_rms"])

    h512_rkm_all = [float(r["h512_row_kurt_mean"]) for r in k180_map.values()]

    l35_un = l35_map["ternary_unrot_f16lut"]
    l35_64 = l35_map["ternary_h64_d64_f16lut"]
    l35_512 = l35_map["ternary_h512_d512_f16lut"]
    l35_p2 = l35_map["ternary_h512_d512_peel2_f16lut"]

    s7_h64_sq = [float(s7_map[(i, "ternary_h64_d64_f16lut")]["act_out_sqnr_db"]) for i in range(7)]
    s7_512_sq = [float(s7_map[(i, "ternary_h512_d512_f16lut")]["act_out_sqnr_db"]) for i in range(7)]
    s7_p2_sq = [float(s7_map[(i, "ternary_h512_d512_peel2_f16lut")]["act_out_sqnr_db"]) for i in range(7)]
    s7_h64_ppl = [float(s7_map[(i, "ternary_h64_d64_f16lut")]["ppl"]) for i in range(7)]
    s7_512_ppl = [float(s7_map[(i, "ternary_h512_d512_f16lut")]["ppl"]) for i in range(7)]
    s7_512_kl = [float(s7_map[(i, "ternary_h512_d512_f16lut")]["kl_vs_bf16"]) for i in range(7)]
    s7_all_kl = [float(r["kl_vs_bf16"]) for r in s7_map.values()]
    un_ppl, bf_ppl = float(l35_map["ternary_unrot_f16lut"]["ppl"]), float(cert["bf16_ref_ppl"])
    h64_worse = sum(1 for i in range(7) if float(s7_map[(i, "ternary_h64_d64_f16lut")]["ppl"]) > un_ppl)
    s7_p2_ppl = [float(s7_map[(i, "ternary_h512_d512_peel2_f16lut")]["ppl"]) for i in range(7)]

    e36_un = e36_map["ternary_unrot_f16lut"]
    e36_p2 = e36_map["ternary_h512_d512_peel2_f16lut"]
    ppl_cut_36l = float(e36_un["ppl"]) / float(e36_p2["ppl"])
    max_36l_t1 = max(int(e36_map[a]["top1_matches"]) for a in EVAL_ARMS[1:])

    d_bf = d36_map["bf16_dense"]
    d_reg = d36_map["ternary_5t_checked_reg"]
    d_r8 = d36_map["ternary_5t_checked_r8"]
    d_un = d36_map["ternary_5t_unchecked_r8"]
    d_nr = d36_map["ternary_5t_unchecked_norot"]
    d_2b = d36_map["ternary_2b_r8"]

    fwht_180_ms = float(d_un["med_ms_per_step"]) - float(d_nr["med_ms_per_step"])
    poison_share = 100.0 * (float(d_r8["med_ms_per_step"]) - float(d_un["med_ms_per_step"])) / (
        float(d_r8["med_ms_per_step"]) - float(d_2b["med_ms_per_step"])
    )
    gpu_j_cut_5t = float(d_bf["gpu_j_per_step"]) / float(d_un["gpu_j_per_step"])
    gpu_j_cut_2b = float(d_bf["gpu_j_per_step"]) / float(d_2b["gpu_j_per_step"])

    all_mhz = [float(r["ior_gpuph_mhz"]) for r in d36_map.values()] + [
        float(r["ior_gpuph_mhz"]) for r in sh_map.values()
    ]
    all_duty = [float(r["ior_gpuph_duty"]) for r in d36_map.values()] + [
        float(r["ior_gpuph_duty"]) for r in sh_map.values()
    ]
    min_mhz, max_mhz = min(all_mhz), max(all_mhz)
    min_duty_pct = min(all_duty) * 100.0

    all_sh_dcs_5t = [
        float(sh_map[(sn, "ternary_5t_checked_r8")]["dcs_rd_ratio_vs_bf16"]) for sn, _, _ in SHAPE_SPECS
    ]
    all_sh_sp_2b = [
        float(sh_map[(sn, "ternary_2b_r8")]["speedup_vs_bf16"]) for sn, _, _ in SHAPE_SPECS
    ]
    all_sh_rings = [float(r["ring_total_mib"]) for r in sh_map.values()]
    max_par_abs = max(float(r["max_abs_err"]) for r in par_rows)
    max_par_rel = max(float(r["rel_rmse"]) for r in par_rows)

    lut_d = cert["lut_f16_vs_f32_real_model_drift"]
    env_d = cert["runtime_env"]

    # Table 1: Projection-type kurtosis & SQNR summary
    t_proj_rows = []
    for p_name, R, K in PROJ_SPECS:
        sub = [k180_map[(l, p_name)] for l in range(36)]
        raw_ex_m = sum(float(r["raw_excess_kurt"]) for r in sub) / 36.0
        raw_ex_x = max(float(r["raw_excess_kurt"]) for r in sub)
        h512_ex_m = sum(float(r["h512_excess_kurt"]) for r in sub) / 36.0
        raw_mr_x = max(float(r["raw_max_over_rms"]) for r in sub)
        h512_mr_x = max(float(r["h512_max_over_rms"]) for r in sub)
        sq_un = sum(float(r["sqnr_unrot_db"]) for r in sub) / 36.0
        sq_64 = sum(float(r["sqnr_h64_db"]) for r in sub) / 36.0
        sq_512 = sum(float(r["sqnr_h512_f16lut_db"]) for r in sub) / 36.0
        sq_p2 = sum(float(r["sqnr_h512_peel2_db"]) for r in sub) / 36.0
        bpw_5 = row_bytes_5t(K) * 8.0 / float(K)
        t_proj_rows.append(
            f"| `{p_name}` | `{R}x{K}` | {bpw_5:.4f} | {raw_ex_m:.2f} / {raw_ex_x:.2f} "
            f"| {h512_ex_m:.2f} | {raw_mr_x:.2f} -> {h512_mr_x:.2f} "
            f"| {sq_un:.3f} | {sq_64:.3f} | {sq_512:.3f} ({sq_p2:.3f}) |"
        )

    # Table 2: Top 3 heavy-tailed matrices
    t_top3_rows = []
    for lbl, r in (
        ("L35 `mlp.down_proj`", l35k),
        ("L35 `mlp.up_proj`", l35u),
        ("L29 `mlp.down_proj`", l29d),
    ):
        t_top3_rows.append(
            f"| {lbl} | {float(r['raw_excess_kurt']):.2f} -> {float(r['h64_excess_kurt']):.2f} -> {float(r['h512_excess_kurt']):.2f} "
            f"| {float(r['raw_row_kurt_max']):.1f} -> {float(r['h512_row_kurt_max']):.2f} "
            f"| {float(r['raw_max_over_rms']):.2f} -> {float(r['h512_max_over_rms']):.2f} "
            f"| {float(r['sqnr_unrot_db']):.3f} / {float(r['sqnr_h64_db']):.3f} / {float(r['sqnr_h512_f16lut_db']):.3f} ({float(r['sqnr_h512_peel2_db']):.3f}) |"
        )

    # Table 3: Isolated L35.down_proj real-activation eval (seed 0)
    t_l35_rows = []
    for arm in EVAL_ARMS:
        r = l35_map[arm]
        t_l35_rows.append(
            f"| `{arm}` | {float(r['act_out_sqnr_db']):.2f} | {float(r['act_out_rmse']):.4f} "
            f"| {float(r['act_out_max_abs']):.2f} | {float(r['nobos_out_sqnr_db']):.2f} "
            f"| {float(r['ppl']):.2f} ({float(r['ppl_delta_pct']):+.2f}%) "
            f"| {int(r['top1_matches'])}/244 ({float(r['top1_pct']):.1f}%) "
            f"| {float(r['kl_vs_bf16']):.4f} | {float(r['logit_rmse_vs_bf16']):.4f} |"
        )

    # Table 3B: 7-seed multi-diagonal stability summary on isolated L35.down_proj
    t_s7_rows = []
    for arm in SEED7_ARMS:
        ss = [s7_map[(i, arm)] for i in range(7)]
        asqs = [float(x["act_out_sqnr_db"]) for x in ss]
        nsqs = [float(x["nobos_out_sqnr_db"]) for x in ss]
        maxs = [float(x["act_out_max_abs"]) for x in ss]
        ppls = [float(x["ppl"]) for x in ss]
        kls = [float(x["kl_vs_bf16"]) for x in ss]
        t_s7_rows.append(
            f"| `{arm}` | {min(asqs):.2f}–{max(asqs):.2f} | {min(nsqs):.2f}–{max(nsqs):.2f} "
            f"| {min(maxs):.2f}–{max(maxs):.2f} | {min(ppls):.2f}–{max(ppls):.2f} | {min(kls):.4f}–{max(kls):.4f} |"
        )

    # Table 4: Full 36L 244-token eval
    t_e36_rows = []
    for arm in EVAL_ARMS:
        r = e36_map[arm]
        t_e36_rows.append(
            f"| `{arm}` | {float(r['payload_gib']):.4f} | {float(r['w4_mean_sqnr_db']):.3f} "
            f"| {float(r['l35_down_proj_sqnr_db']):.3f} | {float(r['min_w4_sqnr_db']):.3f} "
            f"| {float(r['ppl']):,.2f} | {int(r['top1_matches'])}/244 "
            f"| {float(r['kl_vs_bf16']):.4f} | {float(r['logit_rmse_vs_bf16']):.4f} |"
        )

    # Table 5: Live 36L Metal modeled projection-stream step
    t_d36_rows = []
    for arm in DECODE_36L_ARMS:
        r = d36_map[arm]
        t_d36_rows.append(
            f"| `{arm}` | {float(r['total_logical_gib']):.4f} | {float(r['med_ms_per_step']):.2f} "
            f"| {float(r['steps_per_s']):.2f} | {float(r['speedup_vs_bf16']):.2f}x "
            f"| {float(r['eff_gb_s']):.1f} | {float(r['dcs_rd_gib_per_step']):.3f} ({float(r['dcs_ratio_vs_bf16']):.2f}x) "
            f"| {float(r['ior_gpu_avg_w']):.2f} | {float(r['gpu_j_per_step']):.3f} | {float(r['smc_pstr_j_per_step']):.3f} |"
        )

    # Table 6: Per-shape Metal summary
    t_sh_rows = []
    for sn, M, K in SHAPE_SPECS:
        rb = sh_map[(sn, "bf16_dense")]
        r5c = sh_map[(sn, "ternary_5t_checked_r8")]
        r5u = sh_map[(sn, "ternary_5t_unchecked_r8")]
        r2 = sh_map[(sn, "ternary_2b_r8")]
        t_sh_rows.append(
            f"| `{sn}` (`{M}x{K}`) | {float(r5c['bpw']):.4f} | {float(rb['med_gpu_us']):.2f} ({float(rb['eff_dram_gbps']):.1f} GB/s) "
            f"| {float(r5c['med_gpu_us']):.2f} ({float(r5c['speedup_vs_bf16']):.2f}x) "
            f"| {float(r5u['med_gpu_us']):.2f} ({float(r5u['speedup_vs_bf16']):.2f}x) "
            f"| {float(r2['med_gpu_us']):.2f} ({float(r2['speedup_vs_bf16']):.2f}x) "
            f"| {float(r5c['dcs_rd_ratio_vs_bf16']):.2f}x |"
        )

    # Table 7: Real-weight Metal parity (all 18 rows covering every GEMV PSO)
    t_par_rows = []
    for r in par_rows:
        t_par_rows.append(
            f"| `{r['tensor']}` | `{r['mode']}` | `{int(r['R'])}x{int(r['K'])}` "
            f"| {float(r['ref_rms']):.4f} | {float(r['max_abs_err']):.2e} | {float(r['rmse']):.2e} "
            f"| {float(r['rel_rmse']):.2e} | {int(r['nan_count'])} / {int(r['poison_count'])} |"
        )

    w4_5t_gib = cert["ternary_5t_w4_bytes"] / (1024.0 ** 3)
    tot_5t_gib = cert["ternary_5t_total_stream_bytes"] / (1024.0 ** 3)
    tot_5tp_gib = (cert["ternary_5t_total_stream_bytes"] + cert["ternary_5t_peel2_extra_bytes"]) / (1024.0 ** 3)
    peel_mib = cert["ternary_5t_peel2_extra_bytes"] / (1024.0 ** 2)

    lines = [
        "# Spark-X2.6-4B Real-Weight Ternary 5-Trits/Byte Bit-Slip and FWHT-512 on Apple7 Metal",
        "",
        (
            "This study tests 5-trits/byte ternary weight packing (`1.7875` to `1.7891 bits/w`) combined with "
            "Walsh-Hadamard rotation (`H_64 + D_64` and `FWHT-512 + D_512`) on real Apache-2.0 `XHToken/Spark-X2.6-4B` "
            "weights (`4.11B` parameters, 36 layers, 180 linear projections) and live Apple M1 Max Metal GPU kernels."
        ),
        "",
        (
            "It measures 180-matrix kurtosis flattening, widened log-scale ternary accuracy on isolated "
            "`L35.mlp.down_proj` across 7 random diagonals, full 36-layer zero-shot PTQ limits, FP32 binary16 "
            "versus FP32 gain LUT drift, and modeled projection-stream Metal speed and energy for Moissanite-Labs/kernels#52."
        ),
        "",
        (
            "`r4.sh` checks that the committed receipts agree with each other, with hand-set bounds and with this page. It does "
            "not run the Metal engine or the evaluator, so it cannot confirm the measurements."
        ),
        "",
        "## Summary of Measured Findings",
        "",
        (
            f"All 31 live Metal benchmark rows (`7` modeled 36-layer projection-stream arms plus `24` per-shape rows) "
            f"ran in `P6` (`{min_mhz:.1f}–{max_mhz:.1f} MHz`, active duty `>= {min_duty_pct:.1f}%`) using `IOReport` "
            f"GPU energy and `DCS RD` memory counters plus Tick-2 `AppleSMC` telemetry (`0` fallbacks, `0` rejected)."
        ),
        "",
        (
            f"- **180-matrix kurtosis collapse:** Raw `L35.mlp.down_proj` exhibits excess kurtosis `{l35_ex_raw:.2f}`, "
            f"max row kurtosis `{l35_rk_raw:.2f}`, and `max|w|/rms = {l35_mr_raw:.2f}`. `FWHT-512 + D_512` reduces "
            f"those to `{l35_ex_512:.2f}`, `{l35_rk_512:.2f}`, and `{l35_mr_512:.2f}` (vs `{l35_ex_64:.2f}` for "
            f"`H_64 + D_64`), pulling mean row kurtosis to `{min(h512_rkm_all):.3f}–{max(h512_rkm_all):.3f}` across all 180 matrices."
        ),
        (
            f"- **Widened scale search reverses `H_64` vs `FWHT-512` on `L35.down_proj`:** With widened `[-24..+96]` "
            f"log-scale search (`{cert['total_scale_window_edge_hits']}` edge hits across 180 matrices) and FP32 accumulation, "
            f"`H_64 + D_64` beats `FWHT-512 + D_512` on all 7 random diagonals (`{min(s7_h64_sq):.2f}–{max(s7_h64_sq):.2f}` "
            f"vs `{min(s7_512_sq):.2f}–{max(s7_512_sq):.2f} dB`, max error `{float(l35_64['act_out_max_abs']):.2f}` vs "
            f"`{float(l35_512['act_out_max_abs']):.2f}`). Adding `30 KiB` `Peel2` lifts `FWHT-512` to "
            f"`{min(s7_p2_sq):.2f}–{max(s7_p2_sq):.2f} dB` across all 7 seeds."
        ),
        (
            f"- **BOS outlier concentration and non-BOS gain:** Four BOS positions `{cert['l35_down_bos_positions']}` "
            f"carry `{cert['l35_down_bos_output_energy_pct']:.2f}%` of L35 output energy (channel "
            f"`{cert['l35_down_peak_channel']}` peaks at `{cert['l35_down_peak_activation']:.2f}` on BOS vs "
            f"`{cert['l35_down_ch4943_nobos_peak_activation']:.2f}` outside BOS, while all-channel non-BOS peak is "
            f"`{cert['l35_down_nobos_all_channels_peak_activation']:.2f}`). On non-BOS tokens, `H_64` and `FWHT-512` "
            f"lift SQNR from `{float(l35_un['nobos_out_sqnr_db']):.2f}` to `{float(l35_64['nobos_out_sqnr_db']):.2f}` and "
            f"`{float(l35_512['nobos_out_sqnr_db']):.2f} dB` (seed 0)."
        ),
        (
            f"- **KL over all 244 scored positions, BOS included:** `FWHT-512` roughly halves KL on seed 0 "
            f"(`{float(l35_un['kl_vs_bf16']):.4f}` -> `{float(l35_512['kl_vs_bf16']):.4f}`) and gives "
            f"`{min(s7_512_kl):.4f}–{max(s7_512_kl):.4f}` across 7 seeds. The study has no KL for non-BOS positions alone."
        ),
        (
            f"- **Full 36-layer zero-shot PTQ limit:** Even with widened scale search, zero-shot `1.7875 bpw` ternary "
            f"across all 180 matrices collapses 244-token quality in every arm (single diagonal seed). `FWHT-512 + Peel2` "
            f"cuts PPL `{ppl_cut_36l:.2f}x` (`{float(e36_un['ppl']):,.1f} -> {float(e36_p2['ppl']):,.1f}`) and KL "
            f"`{float(e36_un['kl_vs_bf16']):.2f} -> {float(e36_p2['kl_vs_bf16']):.2f}`, yet every arm stays at "
            f"`<= {max_36l_t1}/244` Top-1. Zero-shot PTQ is not enough here. We tried no QAT, "
            f"Hessian-based or calibration-based method, so those are the next thing to test."
        ),
        (
            f"- **True FP32 binary16 vs FP32 gain LUT drift:** In FP32 accumulation (matching Metal kernels), replacing "
            f"binary16 `{ {0:'635/1024',1:'1761/2048',2:'1147/1024',3:'379/256'}[0] }..379/256` with FP32 `0.62..1.48` "
            f"causes `{lut_d['l35_iso_fp32_logit_rmse']:.6f}` logit RMSE (`{lut_d['l35_iso_fp32_top1_agree']}/244` Top-1 "
            f"match) on isolated L35 and `{lut_d['full_36l_fp32_logit_rmse']:.6f}` (`{lut_d['full_36l_fp32_top1_agree']}/244` "
            f"match) across 36 layers. BF16 weight re-rounding on the same LUT alone adds `{lut_d['l35_iso_bf16_reround_same_lut_rmse']:.5f}`."
        ),
        (
            f"- **Modeled 36-layer projection-stream Metal speed:** On synthetic rotating buffers (180 W4 + 36 `g_proj` "
            f"+ W8 LM-head, excluding attention, KV cache, RMSNorm, GeGLU), BF16 runs `{float(d_bf['med_ms_per_step']):.2f} ms/step` "
            f"(`{float(d_bf['steps_per_s']):.2f} steps/s`, `{float(d_bf['eff_gb_s']):.1f} GB/s`). Checked `5t + radix-8 FWHT-512` "
            f"runs `{float(d_r8['med_ms_per_step']):.2f} ms/step` (`{float(d_r8['steps_per_s']):.2f} steps/s`, "
            f"`{float(d_r8['speedup_vs_bf16']):.2f}x`) and cuts `DCS RD` `{float(d_r8['dcs_ratio_vs_bf16']):.2f}x`."
        ),
        (
            f"- **Radix-8 and register `FWHT-512` tie:** Radix-8 runs `{float(d_r8['med_ms_per_step']):.2f} ms/step` "
            f"(min to p95 `{float(d_r8['min_ms_per_step']):.2f}–{float(d_r8['p95_ms_per_step']):.2f}`) and the register version "
            f"`{float(d_reg['med_ms_per_step']):.2f}` (`{float(d_reg['min_ms_per_step']):.2f}–{float(d_reg['p95_ms_per_step']):.2f}`). "
            f"Each arm is one burst in a fixed order, so small gaps between arms are not resolved."
        ),
        (
            f"- **Poison checks, FWHT cost, and 2-bit ceiling:** Unchecked `5t` hits `{float(d_un['med_ms_per_step']):.2f} ms/step` "
            f"(`{float(d_un['steps_per_s']):.2f} steps/s`, `{float(d_un['speedup_vs_bf16']):.2f}x`, `{gpu_j_cut_5t:.2f}x` lower GPU energy). "
            f"All 180 radix-8 `FWHT-512` dispatches add `{fwht_180_ms:.2f} ms/step`. Unpacked `2b` hits "
            f"`{float(d_2b['med_ms_per_step']):.2f} ms/step` (`{float(d_2b['steps_per_s']):.2f} steps/s`, `{float(d_2b['speedup_vs_bf16']):.2f}x`, "
            f"`{gpu_j_cut_2b:.2f}x` lower GPU energy). Poison checks explain `{poison_share:.1f}%` of the checked `5t`-vs-`2b` gap."
        ),
        (
            f"- **Live real-weight Metal parity (`18/18`):** Across all 7 compiled GEMV kernel modes (`5t` checked r8/reg, "
            f"`5t` unchecked, `5t` f32lut, `5t` peel2, `2b`, and `bf16_dense`) on real Spark weights (`L0 q_k_v`, `L35 out/gate/down`), "
            f"Metal matches PyTorch FP32 reference with `max_abs` up to `{max_par_abs:.3e}` and `rel_rmse` up to `{max_par_rel:.3e}` (`0` NaN, `0` poison)."
        ),
        "",
        "## Exact Geometry, Superblock Rates, and Provenance",
        "",
        (
            f"Weights stream read-only from cached Apache-2.0 `XHToken/Spark-X2.6-4B` (commit `{cert['upstream_revision'][:12]}`, "
            f"5 shards SHA-256 locked in `data/spark_ternary_cert.json`) with shared tied W8 embeddings (`{cert['tied_w8_sqnr_db']:.4f} dB` "
            f"in FP32) and 244 scored tokens (`token_ids_sha256: {cert['token_ids_sha256'][:12]}`) from Apache-2.0 "
            f"`ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4`."
        ),
        "",
        (
            f"CPU evaluation ran in FP32 accumulation on Python `{env_d['python_version']}` and PyTorch "
            f"`{env_d['torch_version']}` (reference PPL `{cert['bf16_ref_ppl']:.4f}`)."
        ),
        "",
        (
            f"- **Exact 5-trits/byte codec (`3^5 = 243`):** Legal codes `0..242` map bijectively to `{{-1, 0, +1}}^5` "
            f"(`{shannon_eff:.4f}%` Shannon efficiency). Illegal codes `243..255` set poison bit 0 in the 1 KiB lookup "
            f"table and fail closed to `NaN` across all 39 multi-lane `selftest` injections (`K=2560, 4096, 10240`, incl. tail byte `819`)."
        ),
        (
            "- **Superblock rates across 180 W4 matrices:** All 180 matrices satisfy `K % 512 == 0`. "
            "On 144/180 matrices (`K in {2560, 10240}`, 90.0% of W4 weights), `K % 640 == 0` yields exact "
            "`143/80 = 1.7875 bits/w`. On 36/180 `out_proj` matrices (`K = 4096 = 6*640 + 256`), a 13-word tail "
            "yields `820 B` trits plus `96 B` scales/gains = `916 B/row = 229/128 = 1.7891 bits/w`."
        ),
        (
            f"- **Payload accounting:** All 180 `5t` matrices total `{cert['ternary_5t_w4_bytes']:,} B` (`{w4_5t_gib:.4f} GiB`). "
            f"Adding 36 BF16 `g_proj` matrices (`2.81 MiB`) and the tied W8 LM-head (`330.00 MiB`) totals "
            f"`{cert['ternary_5t_total_stream_bytes']:,} B` (`{tot_5t_gib:.4f} GiB`, or `{tot_5tp_gib:.4f} GiB` with `{peel_mib:.2f} MiB` `Peel2`). "
            f"BF16 full params (`7.6593 GiB`) exceed the linear stream (`7.6590 GiB`) by `{rmsnorm_kib:.1f} KiB` for 73 RMSNorm vectors."
        ),
        "",
        "## Experiment 1: 180-Matrix Kurtosis and Weight-Space Ternary SQNR",
        "",
        (
            f"Full 180-row dataset: `data/spark_180_kurtosis_sqnr.csv`. Log-scale tables use `S(s) = 2^((s - 192) / 16)` "
            f"with widened `[-24..+96]` scale search (`{cert['total_scale_window_edge_hits']}` edge hits across all 180 matrices). "
            f"`Peel2` applies only to the 36 `down_proj` matrices."
        ),
        "",
        "| Projection (x36) | Shape | 5t BPW | Raw Ex. Kurt (Mean / Max) | H512 Ex. Kurt (Mean) | Max `|w|/rms` (Raw -> H512) | Unrot (dB) | H64 (dB) | H512 (+Peel2) (dB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t_proj_rows,
        "",
        "### Top Three Heavy-Tailed Weight Matrices",
        "",
        "| Matrix | Excess Kurtosis (Raw -> H64 -> H512) | Max Row Kurt (Raw -> H512) | Max `|w|/rms` (Raw -> H512) | Ternary SQNR (Unrot / H64 / H512 (+Peel2)) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        *t_top3_rows,
        "",
        "## Experiment 2: Isolated `L35.mlp.down_proj` Real-Activation Evaluation",
        "",
        (
            f"Full 6-row seed-0 dataset: `data/spark_l35_down_real_act_eval.csv`. Preceding layers and other L35 "
            f"projections remain in BF16 with FP32 accumulation matching Metal. Reference PPL is `{cert['bf16_ref_ppl']:.2f}`. "
            f"KL, PPL and Top-1 cover all 244 scored positions, BOS included. Only the SQNR columns have a non-BOS version."
        ),
        "",
        (
            f"Four BOS positions `{cert['l35_down_bos_positions']}` carry `{cert['l35_down_bos_output_energy_pct']:.2f}%` "
            f"of output energy. Channel `{cert['l35_down_peak_channel']}` peaks at `{cert['l35_down_peak_activation']:.2f}` "
            f"on BOS versus `{cert['l35_down_ch4943_nobos_peak_activation']:.2f}` non-BOS, while the all-channel non-BOS "
            f"peak is `{cert['l35_down_nobos_all_channels_peak_activation']:.2f}`."
        ),
        "",
        "| Arm | All-248 SQNR (dB) | All-248 RMSE | Max Abs Err | Non-BOS SQNR (dB) | 244-Tok PPL (Delta) | Top-1 Match | KL vs BF16 | Logit RMSE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t_l35_rows,
        "",
        "### Multi-Diagonal Stability (`7` Seeds on Isolated `L35.mlp.down_proj`)",
        "",
        (
            f"Full 21-row dataset: `data/spark_l35_down_7seed.csv`. Across all 7 seeds, `H_64 + D_64` beats "
            f"`FWHT-512 + D_512` on every seed in SQNR and max error, while `FWHT-512 + Peel2` beats `H_64` on every seed "
            f"in all-248 SQNR. PPL overlaps across seeds (`{min(s7_h64_ppl):.2f}–{max(s7_h64_ppl):.2f}` vs "
            f"`{min(s7_512_ppl):.2f}–{max(s7_512_ppl):.2f}` vs `{min(s7_p2_ppl):.2f}–{max(s7_p2_ppl):.2f}`), so single-seed PPL differences under 2 points are seed noise."
        ),
        "",
        (
            f"The PPL gain from rotation depends on the seed. `H_64` spans `{100.0 * (min(s7_h64_ppl) / bf_ppl - 1.0):+.1f}%` to "
            f"`{100.0 * (max(s7_h64_ppl) / bf_ppl - 1.0):+.1f}%` over BF16, and `{h64_worse}/7` seeds is worse than the unrotated arm "
            f"(`{max(s7_h64_ppl):.2f}` vs `{un_ppl:.2f}`). The KL gain holds on every seed of every rotated arm (worst "
            f"`{max(s7_all_kl):.4f}` vs `{float(l35_un['kl_vs_bf16']):.4f}`)."
        ),
        "",
        "| Arm (7 Seeds) | All-248 SQNR (dB) | Non-BOS SQNR (dB) | Max Abs Err | 244-Tok PPL Range | KL vs BF16 Range |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *t_s7_rows,
        "",
        "## Experiment 3: Full 36-Layer Zero-Shot Ternary PTQ (`244` Tokens)",
        "",
        (
            f"Full 6-row dataset: `data/spark_36l_ternary_244tok.csv` (single diagonal seed per matrix, FP32 accumulation). "
            f"All 180 W4 matrices are quantized to `1.7875` (or `1.7891`) bpw ternary with the shared tied W8 embedding/LM-head "
            f"(`{cert['tied_w8_sqnr_db']:.4f} dB`) and BF16 `g_proj`. Zero non-finite logits occurred in any arm."
        ),
        "",
        "| Arm | Payload (GiB) | Mean W4 SQNR | L35 Down SQNR | Min W4 SQNR | 244-Tok PPL | Top-1 | KL vs BF16 | Logit RMSE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t_e36_rows,
        "",
        "## Experiment 4: Modeled 36-Layer Projection-Stream Metal Benchmark",
        "",
        (
            f"Full 7-row dataset: `data/spark_ternary_metal_36l_stream.csv` (columns are per modeled "
            f"projection-stream step, not per token). Each command buffer runs constant-filled synthetic weight buffers "
            f"with a fixed activation vector across 180 W4 projections, 36 BF16 `g_proj` layers, and the 131,072-vocab W8 "
            f"LM-head, excluding attention, KV cache, RMSNorm, and GeGLU."
        ),
        "",
        (
            f"Ternary arms allocate 36 unique layers (`1.11–1.29 GiB`, `> 23x` M1 Max's 48 MiB SLC). BF16 rotates 6 layers "
            f"plus LM-head (`1,840 MiB = {bf16_ring_gib:.2f} GiB`). `GPU J/step` uses `IOReport` GPU energy, and `PSTR J/step` "
            f"uses Tick-2 `AppleSMC` system power from only `2` samples per arm, so read that column as rough."
        ),
        "",
        "| Arm | Stream (GiB) | Median (ms/step) | Steps/s | Speedup | Eff BW (GB/s) | DCS RD GiB/step (Cut) | GPU Avg (W) | GPU (J/step) | PSTR (J/step) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t_d36_rows,
        "",
        "## Experiment 5: Per-Shape Cold-DRAM Bandwidth and Real-Weight Metal Parity",
        "",
        (
            f"Full 24-row per-shape dataset: `data/spark_ternary_metal_shapes.csv` (cold rings `{min(all_sh_rings):.0f}–{max(all_sh_rings):.0f} MiB`, `24/24` P6 "
            f"locked). Across all 4 real Spark W4 shapes, `5t` cuts `DCS RD` by `{min(all_sh_dcs_5t):.2f}x–{max(all_sh_dcs_5t):.2f}x`, "
            f"and unpacked `2b` hits `{min(all_sh_sp_2b):.2f}x–{max(all_sh_sp_2b):.2f}x` speedup. `out_proj` (`2560x4096`) "
            f"runs at lower speedup than `gate_up` (`10240x2560`) due to lower threadgroup count (`160` vs `640` TGs) and the `K=4096` tail path."
        ),
        "",
        "| Shape | 5t BPW | BF16 (us, GB/s) | 5t Checked R8 (us, Spd) | 5t Unchecked R8 (us, Spd) | 2b R8 (us, Spd) | 5t DCS Cut |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t_sh_rows,
        "",
        "### Live Real-Weight Metal Parity (`18/18` Checks Across All GEMV Modes)",
        "",
        (
            "Full 18-row dataset: `data/spark_ternary_real_weight_parity.csv`. Every compiled GEMV kernel mode "
            "(`5t` checked r8/reg, `5t` unchecked, `5t` f32lut, `5t` peel2, `2b`, and `bf16_dense`) matches PyTorch FP32 outputs on real Spark weights."
        ),
        "",
        "| Real Tensor | Metal Mode | Shape | Ref RMS | Max Abs Err | RMSE | Rel RMSE | NaN / Poison |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        *t_par_rows,
        "",
        "## Build and Verification",
        "",
        (
            "Compiled binaries and mode stamps live outside this directory in `../bin/`. Switching between telemetry mode "
            "(`HAVE_M1MAX_SENSE=1`) and standalone Metal mode (`SENSE_DIR=/nonexistent`, `HAVE_M1MAX_SENSE=0`) triggers an "
            "automatic rebuild without `make clean`."
        ),
        "",
        "```bash",
        "# 1. Offline verification (pure Python 3 stdlib, SHA256SUMS, 3-mode -I parity, 70-probe --fault-test)",
        "./r4.sh",
        "",
        "# 2. Build and run standalone Metal selftest (requires macOS Apple Silicon)",
        "make SENSE_DIR=/nonexistent selftest",
        "```",
        "",
        (
            "The energy, DCS RD, P6 and SMC columns need the MIT telemetry helper from the `sense` repository. It is not in this "
            "repository and not on the `sense` main branch yet, so fetch it by commit. Without it `bench_36l` and `bench_shapes` "
            "stop with an error."
        ),
        "",
        "```bash",
        "# 3. Build with the telemetry helper and run the Metal selftest",
        'SENSE="$(mktemp -d)/sense"',
        'git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"',
        'git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b',
        'git -C "$SENSE" checkout FETCH_HEAD',
        'make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" selftest',
        "",
        "# 4. Benchmarks, one CSV each (idle GPU, AC power)",
        "mkdir -p ../bin/replay",
        "../bin/spark_ternary_fwht512_metal bench_36l ../bin/replay/spark_ternary_metal_36l_stream.csv",
        "../bin/spark_ternary_fwht512_metal bench_shapes ../bin/replay/spark_ternary_metal_shapes.csv",
        "",
        "# 5. Pinned models and Python packages for the evaluator",
        f"python3 -m pip install torch=={env_d['torch_version']} numpy safetensors tokenizers",
        "hf download XHToken/Spark-X2.6-4B --revision 12ccdad6047e5a42fc84915b73ec854b50b6cba5",
        "hf download ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 --revision 1df7822565707ead570aa3baae7352e5581b071d",
        "",
        "# 6. spark_ternary_real_weight_parity.csv only (live Metal, 18 rows)",
        "python3 src/run_spark_ternary_fwht512_eval.py --data-dir ../bin/replay --metal-bin ../bin/spark_ternary_fwht512_metal --scratch-dir ../bin/replay_tmp --parity-only",
        "",
        "# 7. The other four CSVs and spark_ternary_cert.json (CPU accuracy run)",
        "python3 src/run_spark_ternary_fwht512_eval.py --data-dir ../bin/replay --metal-bin ../bin/spark_ternary_fwht512_metal --scratch-dir ../bin/replay_tmp",
        "```",
        "",
    ]
    return "\n".join(lines)


def verify_dir(root: Path, write_readme: bool = False) -> dict:
    data = root / "data"

    # ------------------------------------------------------------------
    # 1. Independent pure-Python exact mathematical proofs
    # ------------------------------------------------------------------
    seen_tuples = set()
    for b in range(243):
        rem = b
        trits = []
        for _ in range(5):
            trits.append((rem % 3) - 1)
            rem //= 3
        t_tup = tuple(trits)
        check(t_tup not in seen_tuples, f"Duplicate base-3 decode at byte {b}")
        seen_tuples.add(t_tup)
        re_b = sum((trits[i] + 1) * (3 ** i) for i in range(5))
        check(re_b == b, f"Base-3 roundtrip failed at byte {b}")
    check(len(seen_tuples) == 243, "Expected 243 bijective 5-trit tuples")
    shannon_eff = (5.0 * math.log2(3.0) / 8.0) * 100.0

    bpw_5t_exact = Fraction(row_bytes_5t(2560) * 8, 2560)
    bpw_5t_10k = Fraction(row_bytes_5t(10240) * 8, 10240)
    bpw_5t_4096 = Fraction(row_bytes_5t(4096) * 8, 4096)
    bpw_2b = Fraction(row_bytes_2b(2560) * 8, 2560)
    check(bpw_5t_exact == Fraction(143, 80) and bpw_5t_10k == Fraction(143, 80), "K=2560/10240 5t rate != 143/80")
    check(bpw_5t_4096 == Fraction(229, 128), "out_proj K=4096 tail-exact rate != 229/128")
    check(bpw_2b == Fraction(35, 16), "2-bit rate != 35/16")

    exp_w4_bf_b = 36 * sum(r * k * 2 for _, r, k in PROJ_SPECS)
    exp_w4_5t_b = 36 * sum(r * row_bytes_5t(k) for _, r, k in PROJ_SPECS)
    exp_w4_2b_b = 36 * sum(r * row_bytes_2b(k) for _, r, k in PROJ_SPECS)
    exp_gproj_b = 36 * 16 * 2560 * 2
    exp_lm_bf_b = 131072 * 2560 * 2
    exp_lm_w8_b = 131072 * (2560 + 40 * 2)
    exp_peel2_b = 36 * 2560 * 12
    exp_tot_bf_stream_b = exp_w4_bf_b + exp_gproj_b + exp_lm_bf_b
    exp_tot_bf_params_b = 4_112_079_360 * 2
    exp_tot_5t_b = exp_w4_5t_b + exp_gproj_b + exp_lm_w8_b
    exp_tot_5tp_b = exp_tot_5t_b + exp_peel2_b
    exp_tot_2b_b = exp_w4_2b_b + exp_gproj_b + exp_lm_w8_b
    check(exp_w4_5t_b == 843_522_048, "Exact 5t W4 byte sum mismatch")
    check(exp_tot_5t_b == 1_192_501_248, "Exact 5t total stream byte sum mismatch")
    check(exp_w4_2b_b == 1_032_192_000, "Exact 2b W4 byte sum mismatch")
    check(exp_tot_bf_params_b - exp_tot_bf_stream_b == 73 * 2560 * 2, "BF16 RMSNorm delta != 73*2560*2")
    rmsnorm_kib = (exp_tot_bf_params_b - exp_tot_bf_stream_b) / 1024.0
    bf16_ring_gib = (6 * sum(r * k * 2 for _, r, k in PROJ_SPECS) + exp_lm_bf_b) / (1024.0 ** 3)
    check(abs(rmsnorm_kib - 365.0) < 1e-6 and abs(bf16_ring_gib - 1840.0 / 1024.0) < 1e-6, "Exact unit derivation check failed")

    # Exhaustive 65,536-pattern IEEE-754 binary16 bit-slip check
    bs_hist = [0, 0, 0, 0]
    exp_out_hex = (0x0000, 0x3C00, 0x8000, 0xBC00)
    exp_out_val = (0.0, 1.0, -0.0, -1.0)
    for u in range(65536):
        masked = u & 0xC000
        h_val = struct.unpack("<e", struct.pack("<H", masked))[0]
        check(math.isfinite(h_val), f"Non-finite bit-slip at u={u:#x}")
        scaled = h_val * 0.5
        out_u16 = struct.unpack("<H", struct.pack("<e", scaled))[0]
        t = (u >> 14) & 3
        check(out_u16 == exp_out_hex[t] and scaled == exp_out_val[t], f"Bit-slip mismatch at u={u:#x}")
        bs_hist[t] += 1
    check(bs_hist == [16384, 16384, 16384, 16384], f"Unexpected bit-slip histogram: {bs_hist}")

    # Exact binary16 dyadic gain LUT check
    for code, frac_f16, hex_u16, frac_f32 in GAIN_SPECS:
        packed = struct.unpack("<H", struct.pack("<e", float(frac_f16)))[0]
        check(packed == hex_u16, f"Gain code {code} hex mismatch")
        unpacked = struct.unpack("<e", struct.pack("<H", hex_u16))[0]
        check(Fraction(unpacked) == frac_f16, f"Gain code {code} exact dyadic mismatch")
        check(struct.unpack("<H", struct.pack("<e", float(frac_f32)))[0] == hex_u16, f"Gain code {code} nearest f16 mismatch")

    # Exact integer FWHT-512 orthogonality check
    for probe_idx in (0, 1, 63, 255, 511):
        e_vec = [1 if i == probe_idx else 0 for i in range(512)]
        rt = fwht_int(fwht_int(e_vec))
        check(all(rt[i] == (512 if i == probe_idx else 0) for i in range(512)), f"FWHT-512 basis orthogonality failed at {probe_idx}")
    mix_vec = [((i * 37 + 11) % 19) - 9 for i in range(512)]
    mix_rt = fwht_int(fwht_int(mix_vec))
    check(all(mix_rt[i] == 512 * mix_vec[i] for i in range(512)), "FWHT-512 probe orthogonality failed")

    # ------------------------------------------------------------------
    # 2. Strict JSON cert verification (rejects duplicate keys!)
    # ------------------------------------------------------------------
    cert_path = data / "spark_ternary_cert.json"
    check(cert_path.exists(), "Missing data/spark_ternary_cert.json")
    cert = loads_json_no_dupes(cert_path.read_text(encoding="utf-8"), "spark_ternary_cert.json")
    exp_cert_keys = {
        "schema",
        "upstream_repo",
        "upstream_revision",
        "upstream_license",
        "upstream_shard_sha256",
        "ih4_companion_repo",
        "ih4_companion_license",
        "ih4_model_safetensors_sha256",
        "logical_params",
        "w4_matrices",
        "w4_k_divisible_by_512",
        "w4_k_divisible_by_640",
        "w4_out_proj_k4096_tail_exact",
        "ternary_5t_w4_bytes",
        "ternary_5t_total_stream_bytes",
        "ternary_5t_peel2_extra_bytes",
        "ternary_2b_w4_bytes",
        "log_scale_bias",
        "scale_search_window",
        "total_scale_window_edge_hits",
        "eval_matmul_precision",
        "tied_w8_sqnr_db",
        "token_ids_sha256",
        "scored_tokens",
        "passage_lengths",
        "bf16_ref_ppl",
        "l35_down_peak_channel",
        "l35_down_peak_activation",
        "l35_down_nobos_all_channels_peak_activation",
        "l35_down_ch4943_nobos_peak_activation",
        "l35_down_bos_positions",
        "l35_down_bos_output_energy_pct",
        "l35_down_all248_signal_rms",
        "l35_down_nobos_signal_rms",
        "l35_down_kurtosis",
        "lut_f16_vs_f32_real_model_drift",
        "runtime_env",
    }
    check(set(cert.keys()) == exp_cert_keys, f"Unexpected cert JSON keys: {set(cert.keys()) ^ exp_cert_keys}")
    check(cert["schema"] == "spark_x26_4b_ternary_fwht512_cert_v2", "Unexpected cert schema")
    check(cert["upstream_repo"] == "XHToken/Spark-X2.6-4B", "Unexpected upstream_repo")
    check(cert["upstream_revision"] == "12ccdad6047e5a42fc84915b73ec854b50b6cba5", "Unexpected upstream_revision")
    check(cert["upstream_license"] == "Apache-2.0", "Unexpected upstream_license")
    check(cert["upstream_shard_sha256"] == EXPECTED_SHARD_SHAS, "Upstream shard SHA-256 mismatch")
    check(cert["ih4_companion_repo"] == "ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4", "Unexpected companion repo")
    check(cert["ih4_companion_license"] == "Apache-2.0", "Unexpected companion license")
    check(cert["ih4_model_safetensors_sha256"] == EXPECTED_IH4_SHA, "Companion model SHA-256 mismatch")
    check(cert["logical_params"] == 4_112_079_360, "logical_params mismatch")
    check(
        cert["w4_matrices"] == 180
        and cert["w4_k_divisible_by_512"] == 180
        and cert["w4_k_divisible_by_640"] == 144
        and cert["w4_out_proj_k4096_tail_exact"] == 36,
        "W4 matrix geometry counts mismatch",
    )
    check(
        cert["ternary_5t_w4_bytes"] == exp_w4_5t_b
        and cert["ternary_5t_total_stream_bytes"] == exp_tot_5t_b
        and cert["ternary_5t_peel2_extra_bytes"] == exp_peel2_b
        and cert["ternary_2b_w4_bytes"] == exp_w4_2b_b
        and cert["log_scale_bias"] == 192
        and cert["scale_search_window"] == [-24, 96]
        and cert["eval_matmul_precision"] == "fp32_accum_matching_metal",
        "Ternary byte budget, scale window, or precision mismatch in cert",
    )
    eh = strict_int(cert["total_scale_window_edge_hits"], "edge_hits")
    check(0 <= eh <= 50, f"Unexpected scale window edge hits: {eh}")
    check(44.0 <= finite_num(cert["tied_w8_sqnr_db"], "tied_w8_sqnr_db") <= 45.0, "tied_w8_sqnr_db out of range")
    check(cert["token_ids_sha256"] == EXPECTED_TOK_SHA, "token_ids_sha256 mismatch")
    check(cert["scored_tokens"] == 244 and cert["passage_lengths"] == [73, 56, 67, 52], "Corpus lock mismatch")
    check(sum(cert["passage_lengths"]) - len(cert["passage_lengths"]) == 244, "Scored tokens sum mismatch")
    check(cert["l35_down_bos_positions"] == [0, 73, 129, 196], "BOS positions mismatch")
    bf16_ppl_cert = finite_num(cert["bf16_ref_ppl"], "bf16_ref_ppl")
    check(abs(bf16_ppl_cert - 40.2734) <= 0.05, f"Unexpected bf16_ref_ppl: {bf16_ppl_cert}")

    check(cert["l35_down_peak_channel"] == 4943, "Unexpected L35 peak channel")
    peak_act = finite_num(cert["l35_down_peak_activation"], "peak_act")
    nobos_all_act = finite_num(cert["l35_down_nobos_all_channels_peak_activation"], "nobos_all_act")
    nobos_ch_act = finite_num(cert["l35_down_ch4943_nobos_peak_activation"], "nobos_ch_act")
    bos_pct = finite_num(cert["l35_down_bos_output_energy_pct"], "bos_pct")
    all248_rms = finite_num(cert["l35_down_all248_signal_rms"], "all248_rms")
    nobos_rms = finite_num(cert["l35_down_nobos_signal_rms"], "nobos_rms")
    check(100.0 < peak_act < 1000.0 and 1.0 < nobos_all_act < 15.0 and 0.05 < nobos_ch_act < 2.0, "BOS vs non-BOS activation peaks invalid")
    check(nobos_ch_act < nobos_all_act and peak_act > 10.0 * nobos_all_act, "Channel 4943 vs all-channel non-BOS ordering invalid")
    check(all248_rms > nobos_rms > 0.1, "L35 signal RMS ordering invalid")
    exp_bos_pct = 100.0 * (1.0 - (244.0 * nobos_rms * nobos_rms) / (248.0 * all248_rms * all248_rms))
    check(abs(bos_pct - exp_bos_pct) <= 0.02, f"BOS output energy pct disagrees with RMS ratio: {bos_pct} vs {exp_bos_pct:.4f}")

    l35k_cert = cert["l35_down_kurtosis"]
    check(
        set(l35k_cert.keys())
        == {
            "raw_excess_kurt",
            "raw_row_kurt_max",
            "raw_max_over_rms",
            "h64_excess_kurt",
            "h64_max_over_rms",
            "h512_excess_kurt",
            "h512_row_kurt_max",
            "h512_max_over_rms",
        },
        "Unexpected l35_down_kurtosis keys",
    )

    lut_d = cert["lut_f16_vs_f32_real_model_drift"]
    check(
        set(lut_d.keys())
        == {
            "l35_iso_fp32_logit_rmse",
            "l35_iso_fp32_logit_max_abs",
            "l35_iso_fp32_top1_agree",
            "l35_iso_bf16_reround_same_lut_rmse",
            "l35_iso_bf16_reround_f16_vs_f32_rmse",
            "full_36l_fp32_logit_rmse",
            "full_36l_fp32_logit_max_abs",
            "full_36l_fp32_top1_agree",
        },
        "Unexpected lut_f16_vs_f32_real_model_drift keys",
    )
    l35_lr = finite_num(lut_d["l35_iso_fp32_logit_rmse"], "l35_lr")
    l35_lm = finite_num(lut_d["l35_iso_fp32_logit_max_abs"], "l35_lm")
    l35_ag = strict_int(lut_d["l35_iso_fp32_top1_agree"], "l35_ag")
    l35_bf_same = finite_num(lut_d["l35_iso_bf16_reround_same_lut_rmse"], "l35_bf_same")
    l35_bf_diff = finite_num(lut_d["l35_iso_bf16_reround_f16_vs_f32_rmse"], "l35_bf_diff")
    f36_lr = finite_num(lut_d["full_36l_fp32_logit_rmse"], "f36_lr")
    f36_lm = finite_num(lut_d["full_36l_fp32_logit_max_abs"], "f36_lm")
    f36_ag = strict_int(lut_d["full_36l_fp32_top1_agree"], "f36_ag")
    check(1e-4 < l35_lr < l35_lm < 0.02 and l35_ag == 244, "L35 FP32 LUT drift bounds invalid")
    check(l35_bf_same > l35_lr and l35_bf_diff > l35_lr, "BF16 weight re-rounding control must exceed FP32 LUT drift")
    check(l35_lr < f36_lr < f36_lm < 0.5 and 235 <= f36_ag <= 244, f"36L FP32 LUT drift/agreement out of bounds: {f36_lr}/{f36_ag}")

    env_d = cert["runtime_env"]
    check(set(env_d.keys()) == {"python_version", "torch_version"}, "Unexpected runtime_env keys")
    check(
        isinstance(env_d["python_version"], str)
        and re.fullmatch(r"3\.(9|10|11|12|13|14)\.\d+", env_d["python_version"]) is not None,
        f"Invalid python_version: {env_d['python_version']!r}",
    )
    check(
        isinstance(env_d["torch_version"], str)
        and re.fullmatch(r"2\.\d+\.\d+", env_d["torch_version"]) is not None,
        f"Invalid torch_version: {env_d['torch_version']!r}",
    )

    # ------------------------------------------------------------------
    # 3. Verify spark_180_kurtosis_sqnr.csv (180 rows)
    # ------------------------------------------------------------------
    k180_hdr = [
        "layer", "proj", "R", "K",
        "raw_excess_kurt", "raw_row_kurt_mean", "raw_row_kurt_max", "raw_max_over_rms",
        "h64_excess_kurt", "h64_row_kurt_max", "h64_max_over_rms",
        "h512_excess_kurt", "h512_row_kurt_mean", "h512_row_kurt_max", "h512_max_over_rms",
        "sqnr_unrot_db", "sqnr_h64_db", "sqnr_h512_f16lut_db", "sqnr_h512_f32lut_db", "sqnr_h512_peel2_db",
    ]
    k180_rows = read_csv_strict(data / "spark_180_kurtosis_sqnr.csv", k180_hdr, "spark_180_kurtosis_sqnr.csv")
    check(len(k180_rows) == 180, f"Expected 180 rows in spark_180_kurtosis_sqnr.csv, got {len(k180_rows)}")
    proj_dims = {p: (r, k) for p, r, k in PROJ_SPECS}
    k180_map = {}
    for r in k180_rows:
        ly = strict_int(r["layer"], "k180 layer")
        pn = r["proj"]
        check(0 <= ly < 36 and pn in proj_dims, f"Invalid layer/proj in k180: {ly}/{pn}")
        key = (ly, pn)
        check(key not in k180_map, f"Duplicate k180 row {key}")
        R, K = strict_int(r["R"], f"k180 {key} R"), strict_int(r["K"], f"k180 {key} K")
        check((R, K) == proj_dims[pn], f"Shape mismatch on k180 {key}")
        ex_raw = finite_num(r["raw_excess_kurt"], f"k180 {key} ex_raw", allow_zero=True, allow_neg=True)
        ex_64 = finite_num(r["h64_excess_kurt"], f"k180 {key} ex_64", allow_zero=True, allow_neg=True)
        ex_512 = finite_num(r["h512_excess_kurt"], f"k180 {key} ex_512", allow_zero=True, allow_neg=True)
        rkm_raw = finite_num(r["raw_row_kurt_mean"], f"k180 {key} rkm_raw")
        rkmax_raw = finite_num(r["raw_row_kurt_max"], f"k180 {key} rkmax_raw")
        mr_raw = finite_num(r["raw_max_over_rms"], f"k180 {key} mr_raw")
        rkmax_64 = finite_num(r["h64_row_kurt_max"], f"k180 {key} rkmax_64")
        mr_64 = finite_num(r["h64_max_over_rms"], f"k180 {key} mr_64")
        rkm_512 = finite_num(r["h512_row_kurt_mean"], f"k180 {key} rkm_512")
        rkmax_512 = finite_num(r["h512_row_kurt_max"], f"k180 {key} rkmax_512")
        mr_512 = finite_num(r["h512_max_over_rms"], f"k180 {key} mr_512")
        check(rkm_raw <= rkmax_raw and rkm_512 <= rkmax_512, f"Row kurt mean > max on {key}")
        check(2.90 <= rkm_512 <= 3.15, f"H512 row kurt mean out of Gaussian band on {key}: {rkm_512}")
        # Mathematical bounds on finite K-length rows: crest^2 <= K, row kurtosis <= K, excess kurtosis <= K
        check(mr_raw * mr_raw <= K and mr_64 * mr_64 <= K and mr_512 * mr_512 <= K, f"Crest^2 > K impossible on {key}")
        check(rkm_raw <= K and rkmax_raw <= K and rkmax_64 <= K and rkm_512 <= K and rkmax_512 <= K, f"Row kurtosis > K impossible on {key}")
        check(ex_raw <= K and ex_64 <= K and ex_512 <= K, f"Excess kurtosis > K out of bounds on {key}")
        # Strict all-180 kurtosis collapse ceiling (catches L35.up_proj h512=99.0!)
        check(-0.5 <= ex_512 <= 2.0 and -0.5 <= ex_64 <= 2.0, f"Rotated excess kurtosis out of bounds on {key}: {ex_64}/{ex_512}")
        check(rkmax_512 <= 10.0 and mr_512 <= 10.0, f"H512 row kurt/crest out of bounds on {key}: {rkmax_512}/{mr_512}")
        if ex_raw >= 1.0:
            check(ex_512 < ex_raw, f"Heavy-tail excess kurtosis did not collapse on {key}: {ex_raw} -> {ex_512}")
        check(mr_raw >= 3.0 and mr_64 >= 3.0 and mr_512 >= 3.0 and rkmax_64 >= 2.5, f"Unphysical crest/kurt on {key}")
        su = finite_num(r["sqnr_unrot_db"], f"k180 {key} su")
        s64 = finite_num(r["sqnr_h64_db"], f"k180 {key} s64")
        s512 = finite_num(r["sqnr_h512_f16lut_db"], f"k180 {key} s512")
        s512_f32 = finite_num(r["sqnr_h512_f32lut_db"], f"k180 {key} s512_f32")
        sp2 = finite_num(r["sqnr_h512_peel2_db"], f"k180 {key} sp2")
        check(7.2 <= su <= 8.2 and 7.5 <= s64 <= 8.2 and 7.5 <= s512 <= 8.2, f"SQNR out of ternary band on {key}")
        check(abs(s512 - s512_f32) <= 0.01, f"F16 vs F32 weight SQNR drift too large on {key}")
        if pn == "mlp.down_proj":
            check(sp2 > s512, f"Expected Peel2 > H512 SQNR on down_proj {key}")
        else:
            check(abs(sp2 - s512) <= 1e-6, f"Expected Peel2 == H512 on non-down_proj {key}")
        k180_map[key] = r

    # Verify Top-3 Heavy-Tailed Ranking & strict collapse on all 3 (matches README Top Three table!)
    ranked_keys = [k for k, _ in sorted(k180_map.items(), key=lambda kv: float(kv[1]["raw_excess_kurt"]), reverse=True)]
    exp_top3 = [(35, "mlp.down_proj"), (35, "mlp.up_proj"), (29, "mlp.down_proj")]
    check(ranked_keys[:3] == exp_top3, f"Top-3 heavy-tailed ranking mismatch: got {ranked_keys[:3]} vs {exp_top3}")
    for tk in exp_top3:
        tr = k180_map[tk]
        check(
            float(tr["h512_excess_kurt"]) < float(tr["h64_excess_kurt"]) < float(tr["raw_excess_kurt"]),
            f"Top-3 excess kurtosis collapse (H512 < H64 < raw) failed on {tk}",
        )
        check(
            float(tr["h512_row_kurt_max"]) < float(tr["raw_row_kurt_max"])
            and float(tr["h512_max_over_rms"]) < float(tr["raw_max_over_rms"]),
            f"Top-3 row kurtosis / crest collapse (H512 < raw) failed on {tk}",
        )

    l35k = k180_map[(35, "mlp.down_proj")]
    for fld in l35k_cert:
        check(
            abs(float(l35k_cert[fld]) - float(l35k[fld])) <= 1e-6,
            f"Cert l35_down_kurtosis.{fld} disagrees with k180 CSV",
        )
    check(float(l35k["raw_excess_kurt"]) > 13.0 and float(l35k["h512_excess_kurt"]) < float(l35k["h64_excess_kurt"]) < 0.5, "L35 kurtosis collapse invariant failed")
    check(float(l35k["raw_row_kurt_max"]) > 1000.0 and float(l35k["h512_row_kurt_max"]) < 5.0, "L35 row kurt collapse invariant failed")
    check(float(l35k["raw_max_over_rms"]) > 50.0 and float(l35k["h512_max_over_rms"]) < 6.0, "L35 crest collapse invariant failed")

    # ------------------------------------------------------------------
    # 4. Verify spark_l35_down_real_act_eval.csv (6 rows)
    # ------------------------------------------------------------------
    l35_hdr = [
        "arm", "act_out_sqnr_db", "act_out_rmse", "act_out_max_abs",
        "nobos_out_sqnr_db", "nobos_out_rmse", "ppl", "ppl_delta_pct",
        "top1_matches", "top1_pct", "kl_vs_bf16", "logit_rmse_vs_bf16",
    ]
    l35_rows = read_csv_strict(data / "spark_l35_down_real_act_eval.csv", l35_hdr, "spark_l35_down_real_act_eval.csv")
    check(len(l35_rows) == 6, f"Expected 6 rows in spark_l35_down_real_act_eval.csv, got {len(l35_rows)}")
    l35_map = {}
    for r in l35_rows:
        arm = r["arm"]
        check(arm in EVAL_ARMS and arm not in l35_map, f"Bad/duplicate L35 arm {arm}")
        ppl = finite_num(r["ppl"], f"l35 {arm} ppl")
        dpct = finite_num(r["ppl_delta_pct"], f"l35 {arm} dpct", allow_zero=True, allow_neg=True)
        t1 = strict_int(r["top1_matches"], f"l35 {arm} top1")
        t1p = finite_num(r["top1_pct"], f"l35 {arm} top1_pct", allow_zero=True)
        kl = finite_num(r["kl_vs_bf16"], f"l35 {arm} kl", allow_zero=True)
        lrmse = finite_num(r["logit_rmse_vs_bf16"], f"l35 {arm} lrmse", allow_zero=True)
        check(0 <= t1 <= 244 and abs(t1p - (100.0 * t1 / 244.0)) <= 0.02, f"L35 top1_pct mismatch on {arm}")
        check(abs(dpct - ((ppl / bf16_ppl_cert - 1.0) * 100.0)) <= 0.02, f"L35 ppl_delta_pct mismatch on {arm}")
        if arm == "bf16_ref":
            for zc in ("act_out_sqnr_db", "act_out_rmse", "act_out_max_abs", "nobos_out_sqnr_db", "nobos_out_rmse", "kl_vs_bf16", "logit_rmse_vs_bf16"):
                check(float(r[zc]) == 0.0, f"L35 bf16_ref {zc} must be 0")
            check(abs(ppl - bf16_ppl_cert) <= 1e-4 and t1 == 244, "L35 bf16_ref PPL/top1 mismatch")
        else:
            asq = finite_num(r["act_out_sqnr_db"], f"l35 {arm} asq")
            armse = finite_num(r["act_out_rmse"], f"l35 {arm} armse")
            amax = finite_num(r["act_out_max_abs"], f"l35 {arm} amax")
            nsq = finite_num(r["nobos_out_sqnr_db"], f"l35 {arm} nsq")
            nrmse = finite_num(r["nobos_out_rmse"], f"l35 {arm} nrmse")
            check(armse <= amax <= 500.0, f"L35 error sanity failed on {arm}")
            check(bf16_ppl_cert < ppl < 60.0, f"L35 isolated PPL out of physical band (bf16, 60) on {arm}: {ppl}")
            check(0.005 < kl < 0.5, f"L35 isolated KL out of physical band on {arm}: {kl}")
            check(0.5 < lrmse < 15.0 and 150 <= t1 < 244, f"L35 isolated logit RMSE / top1 out of bounds on {arm}")
            rec_all = armse * (10.0 ** (asq / 20.0))
            rec_nob = nrmse * (10.0 ** (nsq / 20.0))
            check(abs(rec_all - all248_rms) <= 1e-4, f"L35 all-248 signal-RMS mismatch on {arm}: {rec_all} vs {all248_rms}")
            check(abs(rec_nob - nobos_rms) <= 1e-4, f"L35 non-BOS signal-RMS mismatch on {arm}: {rec_nob} vs {nobos_rms}")
        l35_map[arm] = r

    # Uncapped directional invariants matching true empirical findings (D1!)
    check(
        float(l35_map["ternary_h512_d512_f16lut"]["act_out_sqnr_db"])
        < float(l35_map["ternary_h64_d64_f16lut"]["act_out_sqnr_db"])
        < float(l35_map["ternary_h512_d512_peel2_f16lut"]["act_out_sqnr_db"]),
        "L35 uncapped all-248 SQNR ordering (H512 < H64 < H512+Peel2) failed",
    )
    check(
        float(l35_map["ternary_unrot_f16lut"]["nobos_out_sqnr_db"])
        < float(l35_map["ternary_h512_d512_f16lut"]["nobos_out_sqnr_db"])
        < float(l35_map["ternary_h64_d64_f16lut"]["nobos_out_sqnr_db"]),
        "L35 non-BOS SQNR ordering (unrot < H512 < H64) failed",
    )
    check(
        float(l35_map["ternary_h64_d64_f16lut"]["act_out_max_abs"])
        < float(l35_map["ternary_h512_d512_f16lut"]["act_out_max_abs"])
        and float(l35_map["ternary_h512_d512_peel2_f16lut"]["act_out_max_abs"])
        < float(l35_map["ternary_h512_d512_f16lut"]["act_out_max_abs"]),
        "L35 max-abs ordering (H64 & Peel2 < H512) failed",
    )
    check(
        float(l35_map["ternary_h512_d512_f16lut"]["kl_vs_bf16"]) < 0.6 * float(l35_map["ternary_unrot_f16lut"]["kl_vs_bf16"])
        and float(l35_map["ternary_h64_d64_f16lut"]["kl_vs_bf16"]) < 0.6 * float(l35_map["ternary_unrot_f16lut"]["kl_vs_bf16"]),
        "L35 rotation KL reduction vs unrot failed",
    )
    # Cross-check isolated L35 f32lut vs f16lut row against certified FP32 LUT drift
    l35_f16 = l35_map["ternary_h512_d512_f16lut"]
    l35_f32 = l35_map["ternary_h512_d512_f32lut"]
    check(
        abs(float(l35_f32["logit_rmse_vs_bf16"]) - float(l35_f16["logit_rmse_vs_bf16"])) <= l35_lr + 1e-4,
        "L35 f32lut vs f16lut logit RMSE inconsistent with certified FP32 LUT drift",
    )
    check(
        abs(math.log(float(l35_f32["ppl"]) / float(l35_f16["ppl"]))) <= 2.0 * l35_lm + 1e-4
        and abs(float(l35_f32["kl_vs_bf16"]) - float(l35_f16["kl_vs_bf16"])) <= 2.0 * l35_lm + 1e-4,
        "L35 f32lut vs f16lut PPL/KL inconsistent with certified FP32 LUT max drift",
    )
    check(
        abs(int(l35_f32["top1_matches"]) - int(l35_f16["top1_matches"])) <= 244 - l35_ag,
        "L35 f32lut vs f16lut Top-1 delta exceeds certified LUT disagreement",
    )
    check(
        abs(float(l35_f32["act_out_sqnr_db"]) - float(l35_f16["act_out_sqnr_db"])) <= 0.01
        and abs(float(l35_f32["nobos_out_sqnr_db"]) - float(l35_f16["nobos_out_sqnr_db"])) <= 0.01,
        "L35 f32lut vs f16lut SQNR divergence exceeds 0.01 dB",
    )

    # ------------------------------------------------------------------
    # 5. Verify spark_l35_down_7seed.csv (21 rows, 7/7 diagonal stability!)
    # ------------------------------------------------------------------
    s7_hdr = [
        "seed_idx", "seed", "arm", "act_out_sqnr_db", "act_out_rmse", "act_out_max_abs",
        "nobos_out_sqnr_db", "nobos_out_rmse", "ppl", "top1_matches", "kl_vs_bf16", "logit_rmse_vs_bf16",
    ]
    s7_rows = read_csv_strict(data / "spark_l35_down_7seed.csv", s7_hdr, "spark_l35_down_7seed.csv")
    check(len(s7_rows) == 21, f"Expected 21 rows in spark_l35_down_7seed.csv, got {len(s7_rows)}")
    s7_map = {}
    for r in s7_rows:
        si = strict_int(r["seed_idx"], "s7 seed_idx")
        sd = strict_int(r["seed"], "s7 seed")
        arm = r["arm"]
        check(0 <= si < 7 and sd == EXPECTED_SEEDS[si] and arm in SEED7_ARMS, f"Bad s7 key {si}/{sd}/{arm}")
        key = (si, arm)
        check(key not in s7_map, f"Duplicate s7 row {key}")
        asq = finite_num(r["act_out_sqnr_db"], f"s7 {key} asq")
        armse = finite_num(r["act_out_rmse"], f"s7 {key} armse")
        amax = finite_num(r["act_out_max_abs"], f"s7 {key} amax")
        nsq = finite_num(r["nobos_out_sqnr_db"], f"s7 {key} nsq")
        nrmse = finite_num(r["nobos_out_rmse"], f"s7 {key} nrmse")
        ppl = finite_num(r["ppl"], f"s7 {key} ppl")
        t1 = strict_int(r["top1_matches"], f"s7 {key} t1")
        kl = finite_num(r["kl_vs_bf16"], f"s7 {key} kl")
        lrmse = finite_num(r["logit_rmse_vs_bf16"], f"s7 {key} lrmse")
        check(armse <= amax <= 500.0 and bf16_ppl_cert < ppl < 60.0 and 0.005 < kl < 0.5 and 0.5 < lrmse < 15.0 and 150 <= t1 < 244, f"s7 physical bounds failed on {key}")
        check(abs(armse * (10.0 ** (asq / 20.0)) - all248_rms) <= 1e-4, f"s7 all-248 signal-RMS mismatch on {key}")
        check(abs(nrmse * (10.0 ** (nsq / 20.0)) - nobos_rms) <= 1e-4, f"s7 non-BOS signal-RMS mismatch on {key}")
        s7_map[key] = r
    for arm in SEED7_ARMS:
        for fld in (
            "act_out_sqnr_db",
            "act_out_rmse",
            "act_out_max_abs",
            "nobos_out_sqnr_db",
            "nobos_out_rmse",
            "ppl",
            "top1_matches",
            "kl_vs_bf16",
            "logit_rmse_vs_bf16",
        ):
            check(s7_map[(0, arm)][fld] == l35_map[arm][fld], f"s7 seed 0 disagrees with l35_eval on {arm}.{fld}")
    for si in range(7):
        sq_h64 = float(s7_map[(si, "ternary_h64_d64_f16lut")]["act_out_sqnr_db"])
        sq_512 = float(s7_map[(si, "ternary_h512_d512_f16lut")]["act_out_sqnr_db"])
        sq_p2 = float(s7_map[(si, "ternary_h512_d512_peel2_f16lut")]["act_out_sqnr_db"])
        check(sq_512 < sq_h64 < sq_p2, f"7-seed SQNR invariant (H512 < H64 < Peel2) failed at seed {si}")
        check(
            float(s7_map[(si, "ternary_h64_d64_f16lut")]["act_out_max_abs"])
            < float(s7_map[(si, "ternary_h512_d512_f16lut")]["act_out_max_abs"]),
            f"7-seed max_abs invariant (H64 < H512) failed at seed {si}",
        )

    # ------------------------------------------------------------------
    # 6. Verify spark_36l_ternary_244tok.csv (6 rows, cross-checked against k180!)
    # ------------------------------------------------------------------
    e36_hdr = [
        "arm", "payload_bytes", "payload_gib", "w4_mean_sqnr_db", "down_proj_mean_sqnr_db",
        "l35_down_proj_sqnr_db", "min_w4_sqnr_db", "nll_sum", "ppl", "top1_matches",
        "top1_pct", "kl_vs_bf16", "logit_rmse_vs_bf16", "nonfinite_logits",
    ]
    e36_rows = read_csv_strict(data / "spark_36l_ternary_244tok.csv", e36_hdr, "spark_36l_ternary_244tok.csv")
    check(len(e36_rows) == 6, f"Expected 6 rows in spark_36l_ternary_244tok.csv, got {len(e36_rows)}")
    exp_pb_map = {
        "bf16_ref": exp_tot_bf_params_b,
        "ternary_unrot_f16lut": exp_tot_5t_b,
        "ternary_h64_d64_f16lut": exp_tot_5t_b,
        "ternary_h512_d512_f16lut": exp_tot_5t_b,
        "ternary_h512_d512_f32lut": exp_tot_5t_b,
        "ternary_h512_d512_peel2_f16lut": exp_tot_5tp_b,
    }
    sqnr_col_map = {
        "ternary_unrot_f16lut": "sqnr_unrot_db",
        "ternary_h64_d64_f16lut": "sqnr_h64_db",
        "ternary_h512_d512_f16lut": "sqnr_h512_f16lut_db",
        "ternary_h512_d512_f32lut": "sqnr_h512_f32lut_db",
        "ternary_h512_d512_peel2_f16lut": "sqnr_h512_peel2_db",
    }
    e36_map = {}
    for r in e36_rows:
        arm = r["arm"]
        check(arm in EVAL_ARMS and arm not in e36_map, f"Bad/duplicate 36L arm {arm}")
        pb = strict_int(r["payload_bytes"], f"e36 {arm} pb")
        pg = finite_num(r["payload_gib"], f"e36 {arm} pg")
        check(pb == exp_pb_map[arm], f"36L payload_bytes mismatch on {arm}: {pb} vs {exp_pb_map[arm]}")
        check(abs(pg - pb / (1024.0 ** 3)) <= 1e-4, f"36L payload_gib mismatch on {arm}")
        nll = finite_num(r["nll_sum"], f"e36 {arm} nll")
        ppl = finite_num(r["ppl"], f"e36 {arm} ppl")
        exp_ppl = math.exp(min(nll / 244.0, 60.0))
        check(abs(ppl - exp_ppl) <= max(1e-3, 1e-4 * exp_ppl), f"36L PPL != exp(nll/244) on {arm}")
        t1 = strict_int(r["top1_matches"], f"e36 {arm} top1")
        t1p = finite_num(r["top1_pct"], f"e36 {arm} top1_pct", allow_zero=True)
        check(0 <= t1 <= 244 and abs(t1p - (100.0 * t1 / 244.0)) <= 0.02, f"36L top1_pct mismatch on {arm}")
        check(strict_int(r["nonfinite_logits"], f"e36 {arm} nonfin") == 0, f"Non-finite logits on {arm}")
        kl = finite_num(r["kl_vs_bf16"], f"e36 {arm} kl", allow_zero=True)
        lrmse = finite_num(r["logit_rmse_vs_bf16"], f"e36 {arm} lrmse", allow_zero=True)
        if arm == "bf16_ref":
            check(abs(ppl - bf16_ppl_cert) <= 1e-4 and t1 == 244 and kl == 0.0 and lrmse == 0.0, "36L bf16_ref mismatch")
        else:
            col = sqnr_col_map[arm]
            vals = [float(x[col]) for x in k180_map.values()]
            dp_vals = [float(x[col]) for (_, pn), x in k180_map.items() if pn == "mlp.down_proj"]
            l35_v = float(k180_map[(35, "mlp.down_proj")][col])
            check(abs(float(r["w4_mean_sqnr_db"]) - sum(vals) / 180.0) <= 5e-4, f"36L w4_mean_sqnr mismatch on {arm}")
            check(abs(float(r["down_proj_mean_sqnr_db"]) - sum(dp_vals) / 36.0) <= 5e-4, f"36L down_proj_mean_sqnr mismatch on {arm}")
            check(abs(float(r["l35_down_proj_sqnr_db"]) - l35_v) <= 1e-4, f"36L l35_down_proj_sqnr mismatch on {arm}")
            check(abs(float(r["min_w4_sqnr_db"]) - min(vals)) <= 1e-4, f"36L min_w4_sqnr mismatch on {arm}")
            # Realistic physical band + zero-shot collapse invariant (rejects 1e30 / 1e9!)
            check(1000.0 < ppl < 1e7 and t1 <= 10, f"36L zero-shot PTQ collapse/ceiling invariant failed on {arm}: ppl={ppl}")
            check(1.0 < kl < 20.0 and 1.0 < lrmse < 50.0, f"36L KL/logit RMSE out of physical band on {arm}: {kl}/{lrmse}")
        e36_map[arm] = r

    check(
        float(e36_map["ternary_h512_d512_peel2_f16lut"]["ppl"])
        < float(e36_map["ternary_h512_d512_f16lut"]["ppl"])
        < float(e36_map["ternary_h64_d64_f16lut"]["ppl"])
        < float(e36_map["ternary_unrot_f16lut"]["ppl"]),
        "36L zero-shot PPL monotonic improvement ordering failed",
    )
    check(
        float(e36_map["ternary_h512_d512_peel2_f16lut"]["kl_vs_bf16"])
        < float(e36_map["ternary_h512_d512_f16lut"]["kl_vs_bf16"])
        < float(e36_map["ternary_h64_d64_f16lut"]["kl_vs_bf16"])
        < float(e36_map["ternary_unrot_f16lut"]["kl_vs_bf16"]),
        "36L zero-shot KL monotonic improvement ordering failed",
    )
    # Cross-check full 36L f32lut vs f16lut row against certified FP32 LUT drift
    e36_f16 = e36_map["ternary_h512_d512_f16lut"]
    e36_f32 = e36_map["ternary_h512_d512_f32lut"]
    check(
        abs(float(e36_f32["logit_rmse_vs_bf16"]) - float(e36_f16["logit_rmse_vs_bf16"])) <= f36_lr + 1e-4,
        "36L f32lut vs f16lut logit RMSE inconsistent with certified FP32 LUT drift",
    )
    check(
        abs(math.log(float(e36_f32["ppl"]) / float(e36_f16["ppl"]))) <= 2.0 * f36_lm + 1e-4
        and abs(float(e36_f32["kl_vs_bf16"]) - float(e36_f16["kl_vs_bf16"])) <= 2.0 * f36_lm + 1e-4,
        "36L f32lut vs f16lut PPL/KL inconsistent with certified FP32 LUT max drift",
    )
    check(
        abs(int(e36_f32["top1_matches"]) - int(e36_f16["top1_matches"])) <= 244 - f36_ag,
        "36L f32lut vs f16lut Top-1 delta exceeds certified LUT disagreement",
    )

    # ------------------------------------------------------------------
    # 7. Verify spark_ternary_metal_36l_stream.csv (7 rows)
    # ------------------------------------------------------------------
    d36_hdr = [
        "arm", "w4_gib", "total_logical_gib", "med_ms_per_step", "min_ms_per_step", "p95_ms_per_step",
        "steps_per_s", "eff_gb_s", "speedup_vs_bf16", "dcs_rd_gib_per_step", "dcs_ratio_vs_bf16",
        "ior_window_ms", "ior_gpu_avg_w", "gpu_j_per_step", "ior_gpuph_mhz", "ior_gpuph_duty",
        "ior_gpuph_p6_locked", "smc_phpc_w", "smc_pmvr_w", "smc_rail_sum_w", "smc_psvr_w", "smc_pstr_w",
        "smc_rail_sum_j_per_step", "smc_psvr_j_per_step", "smc_pstr_j_per_step",
        "smc_valid_samples", "smc_rejected_samples", "smc_fallback",
    ]
    d36_rows = read_csv_strict(data / "spark_ternary_metal_36l_stream.csv", d36_hdr, "spark_ternary_metal_36l_stream.csv")
    check(len(d36_rows) == 7, f"Expected 7 rows in spark_ternary_metal_36l_stream.csv, got {len(d36_rows)}")
    exp_d36_bytes = {
        "bf16_dense": (exp_w4_bf_b, exp_tot_bf_stream_b),
        "ternary_5t_checked_reg": (exp_w4_5t_b, exp_tot_5t_b),
        "ternary_5t_checked_r8": (exp_w4_5t_b, exp_tot_5t_b),
        "ternary_5t_checked_peel2_r8": (exp_w4_5t_b + exp_peel2_b, exp_tot_5tp_b),
        "ternary_5t_unchecked_r8": (exp_w4_5t_b, exp_tot_5t_b),
        "ternary_5t_unchecked_norot": (exp_w4_5t_b, exp_tot_5t_b),
        "ternary_2b_r8": (exp_w4_2b_b, exp_tot_2b_b),
    }
    d36_map = {}
    for r in d36_rows:
        arm = r["arm"]
        check(arm in DECODE_36L_ARMS and arm not in d36_map, f"Bad/duplicate 36L decode arm {arm}")
        ew4, etot = exp_d36_bytes[arm]
        w4g = finite_num(r["w4_gib"], f"d36 {arm} w4_gib")
        totg = finite_num(r["total_logical_gib"], f"d36 {arm} tot_gib")
        check(abs(w4g - ew4 / (1024.0 ** 3)) <= 1e-4, f"d36 w4_gib mismatch on {arm}")
        check(abs(totg - etot / (1024.0 ** 3)) <= 1e-4, f"d36 total_logical_gib mismatch on {arm}")
        med = finite_num(r["med_ms_per_step"], f"d36 {arm} med")
        mn = finite_num(r["min_ms_per_step"], f"d36 {arm} min")
        p95 = finite_num(r["p95_ms_per_step"], f"d36 {arm} p95")
        check(mn <= med <= p95, f"d36 latency quantiles invalid on {arm}")
        tps = finite_num(r["steps_per_s"], f"d36 {arm} tps")
        gbps = finite_num(r["eff_gb_s"], f"d36 {arm} gbps")
        check(abs(tps - 1000.0 / med) <= 0.02, f"d36 steps_per_s mismatch on {arm}")
        exp_gbps = (etot / (med * 1e-3)) / 1e9
        check(abs(gbps - exp_gbps) <= max(0.05, 0.002 * exp_gbps), f"d36 eff_gb_s mismatch on {arm}")
        dcs = finite_num(r["dcs_rd_gib_per_step"], f"d36 {arm} dcs")
        check(totg * 0.98 <= dcs <= totg * 1.15, f"d36 cold-DRAM DCS ratio out of bounds on {arm}: {dcs}/{totg}")
        win = finite_num(r["ior_window_ms"], f"d36 {arm} win")
        check(win >= 2000.0, f"d36 IOR window < 2000 ms on {arm}: {win}")
        gw = finite_num(r["ior_gpu_avg_w"], f"d36 {arm} gpu_w")
        gj = finite_num(r["gpu_j_per_step"], f"d36 {arm} gpu_j")
        check(8.0 <= gw <= 65.0, f"d36 unphysical GPU watts on {arm}: {gw}")
        j_rat = gj / (gw * med * 1e-3)
        check(0.95 <= j_rat <= 1.25, f"d36 GPU J/step vs W*ms inconsistent on {arm}: {j_rat}")
        mhz = finite_num(r["ior_gpuph_mhz"], f"d36 {arm} mhz")
        duty = finite_num(r["ior_gpuph_duty"], f"d36 {arm} duty")
        check(
            strict_int(r["ior_gpuph_p6_locked"], f"d36 {arm} p6") == 1
            and 1285.0 <= mhz <= 1350.0
            and 0.99 <= duty <= 1.0001,
            f"d36 P6/freq/duty invalid on {arm}: mhz={mhz} duty={duty}",
        )
        phpc = finite_num(r["smc_phpc_w"], f"d36 {arm} phpc")
        pmvr = finite_num(r["smc_pmvr_w"], f"d36 {arm} pmvr")
        rsum = finite_num(r["smc_rail_sum_w"], f"d36 {arm} rsum")
        psvr = finite_num(r["smc_psvr_w"], f"d36 {arm} psvr")
        pstr = finite_num(r["smc_pstr_w"], f"d36 {arm} pstr")
        check(20.0 <= phpc <= 90.0 and 5.0 <= pmvr <= 40.0 and 25.0 <= pstr <= 120.0, f"d36 unphysical SMC watts on {arm}: phpc={phpc} pmvr={pmvr} pstr={pstr}")
        check(20.0 <= psvr <= pstr and phpc <= pstr * 1.15, f"d36 SMC rail hierarchy invalid on {arm}")
        check(gw <= phpc, f"d36 IOR GPU watts ({gw}) > SMC PHPC ({phpc}) on {arm}")
        check(abs((phpc + pmvr) - rsum) <= 0.01, f"d36 SMC PHPC+PMVR mismatch on {arm}")
        check(abs(rsum * med * 1e-3 - finite_num(r["smc_rail_sum_j_per_step"], f"d36 {arm} rj")) <= 0.002, f"d36 rail J mismatch on {arm}")
        check(abs(psvr * med * 1e-3 - finite_num(r["smc_psvr_j_per_step"], f"d36 {arm} sj")) <= 0.002, f"d36 psvr J mismatch on {arm}")
        check(abs(pstr * med * 1e-3 - finite_num(r["smc_pstr_j_per_step"], f"d36 {arm} pj")) <= 0.002, f"d36 pstr J mismatch on {arm}")
        sv = strict_int(r["smc_valid_samples"], f"d36 {arm} sv")
        sr = strict_int(r["smc_rejected_samples"], f"d36 {arm} sr")
        sf = strict_int(r["smc_fallback"], f"d36 {arm} sf")
        check(2 <= sv <= 4 and sr == 0 and sf == 0, f"d36 SMC sample integrity failed on {arm}")
        d36_map[arm] = r

    bf_ms = float(d36_map["bf16_dense"]["med_ms_per_step"])
    bf_dcs = float(d36_map["bf16_dense"]["dcs_rd_gib_per_step"])
    for arm in DECODE_36L_ARMS:
        r = d36_map[arm]
        check(abs(float(r["speedup_vs_bf16"]) - bf_ms / float(r["med_ms_per_step"])) <= 2e-3, f"d36 speedup mismatch on {arm}")
        check(abs(float(r["dcs_ratio_vs_bf16"]) - bf_dcs / float(r["dcs_rd_gib_per_step"])) <= 2e-3, f"d36 dcs ratio mismatch on {arm}")
    check(float(d36_map["bf16_dense"]["eff_gb_s"]) >= 300.0, "BF16 baseline must saturate >= 300 GB/s DRAM")
    check(
        float(d36_map["ternary_2b_r8"]["med_ms_per_step"])
        < float(d36_map["ternary_5t_unchecked_norot"]["med_ms_per_step"])
        < float(d36_map["ternary_5t_unchecked_r8"]["med_ms_per_step"])
        < min(float(d36_map[a]["med_ms_per_step"]) for a in CHECKED_5T_ARMS)
        and max(float(d36_map[a]["med_ms_per_step"]) for a in CHECKED_5T_ARMS) < bf_ms,
        "36L Metal latency ordering invariant failed",
    )
    # One burst per arm: the README calls the two FWHT variants a tie, so their min-p95 ranges must overlap.
    t_reg, t_r8 = d36_map["ternary_5t_checked_reg"], d36_map["ternary_5t_checked_r8"]
    check(
        max(float(t_reg["min_ms_per_step"]), float(t_r8["min_ms_per_step"]))
        < min(float(t_reg["p95_ms_per_step"]), float(t_r8["p95_ms_per_step"])),
        "36L register and radix-8 FWHT ranges no longer overlap",
    )
    check(
        float(d36_map["ternary_2b_r8"]["gpu_j_per_step"])
        < float(d36_map["ternary_5t_unchecked_r8"]["gpu_j_per_step"])
        < float(d36_map["ternary_5t_checked_r8"]["gpu_j_per_step"])
        < float(d36_map["bf16_dense"]["gpu_j_per_step"]),
        "36L Metal GPU energy ordering invariant failed",
    )
    for arm in ("ternary_5t_checked_reg", "ternary_5t_checked_r8", "ternary_5t_checked_peel2_r8", "ternary_5t_unchecked_r8", "ternary_5t_unchecked_norot"):
        check(float(d36_map[arm]["dcs_ratio_vs_bf16"]) >= 6.5, f"Expected >= 6.5x 36L DCS cut on {arm}")
    check(float(d36_map["ternary_2b_r8"]["dcs_ratio_vs_bf16"]) >= 5.5, "Expected >= 5.5x 36L DCS cut on 2b_r8")

    # ------------------------------------------------------------------
    # 8. Verify spark_ternary_metal_shapes.csv (24 rows)
    # ------------------------------------------------------------------
    sh_hdr = [
        "shape", "M", "K", "arm", "bpw", "ring_slots", "ring_total_mib", "logical_wt_mib",
        "calls_per_cb", "meas_cbs", "med_gpu_us", "min_gpu_us", "speedup_vs_bf16", "eff_dram_gbps",
        "ior_dcs_rd_mib_per_call", "dcs_rd_ratio_vs_bf16", "ior_window_ms", "ior_gpu_avg_w",
        "ior_gpu_mj_per_call", "ior_gpuph_mhz", "ior_gpuph_duty", "ior_gpuph_p6_locked",
        "smc_phpc_w", "smc_pmvr_w", "smc_rail_sum_w", "smc_pstr_w",
        "smc_rail_sum_mj_per_call", "smc_pstr_mj_per_call",
        "smc_valid_samples", "smc_rejected_samples", "smc_fallback",
    ]
    sh_rows = read_csv_strict(data / "spark_ternary_metal_shapes.csv", sh_hdr, "spark_ternary_metal_shapes.csv")
    check(len(sh_rows) == 24, f"Expected 24 rows in spark_ternary_metal_shapes.csv, got {len(sh_rows)}")
    sh_dims = {s: (m, k) for s, m, k in SHAPE_SPECS}
    sh_map = {}
    for r in sh_rows:
        sn, arm = r["shape"], r["arm"]
        check(sn in sh_dims and arm in SHAPE_ARMS, f"Bad shape/arm {sn}/{arm}")
        key = (sn, arm)
        check(key not in sh_map, f"Duplicate shape row {key}")
        M, K = strict_int(r["M"], f"sh {key} M"), strict_int(r["K"], f"sh {key} K")
        check((M, K) == sh_dims[sn], f"Shape M,K mismatch on {key}")
        if arm == "bf16_dense":
            exp_row_b = K * 2
        elif arm == "ternary_2b_r8":
            exp_row_b = row_bytes_2b(K)
        elif arm == "ternary_5t_checked_peel2_r8":
            exp_row_b = row_bytes_5t(K) + 12
        else:
            exp_row_b = row_bytes_5t(K)
        exp_bpw = (exp_row_b * 8.0) / float(K)
        exp_log_b = M * exp_row_b
        exp_log_mib = exp_log_b / (1024.0 * 1024.0)
        bpw = finite_num(r["bpw"], f"sh {key} bpw")
        check(abs(bpw - exp_bpw) <= 1e-4, f"Shape bpw mismatch on {key}: {bpw} vs {exp_bpw}")
        rsl = strict_int(r["ring_slots"], f"sh {key} rsl")
        rmib = finite_num(r["ring_total_mib"], f"sh {key} rmib")
        lmib = finite_num(r["logical_wt_mib"], f"sh {key} lmib")
        check(abs(lmib - exp_log_mib) <= 2e-4, f"Shape logical_wt_mib mismatch on {key}")
        check(abs(rmib - exp_log_mib * rsl) <= 0.02 and rmib >= 120.0, f"Shape cold ring invalid on {key}: {rmib}")
        cpc = strict_int(r["calls_per_cb"], f"sh {key} cpc")
        mcbs = strict_int(r["meas_cbs"], f"sh {key} mcbs")
        check(cpc >= 64 and mcbs >= 80, f"Shape cpc/mcbs too small on {key}")
        med = finite_num(r["med_gpu_us"], f"sh {key} med")
        mn = finite_num(r["min_gpu_us"], f"sh {key} min")
        check(med >= mn, f"Shape med < min on {key}")
        gbps = finite_num(r["eff_dram_gbps"], f"sh {key} gbps")
        exp_gbps = (exp_log_b / (med * 1e-6)) / 1e9
        check(abs(gbps - exp_gbps) <= max(0.05, 0.002 * exp_gbps), f"Shape eff_dram_gbps mismatch on {key}")
        dcs = finite_num(r["ior_dcs_rd_mib_per_call"], f"sh {key} dcs")
        check(exp_log_mib * 0.98 <= dcs <= exp_log_mib * 1.15, f"Shape cold-DRAM DCS out of bounds on {key}")
        win = finite_num(r["ior_window_ms"], f"sh {key} win")
        check(win >= 2000.0, f"Shape IOR window < 2000 ms on {key}")
        gw = finite_num(r["ior_gpu_avg_w"], f"sh {key} gw")
        gmj = finite_num(r["ior_gpu_mj_per_call"], f"sh {key} gmj")
        check(8.0 <= gw <= 65.0, f"Shape unphysical GPU watts on {key}: {gw}")
        exp_gmj = (gw * win) / float(cpc * mcbs)
        check(abs(gmj - exp_gmj) <= max(0.002, 0.002 * exp_gmj), f"Shape IOR GPU mJ mismatch on {key}")
        mhz = finite_num(r["ior_gpuph_mhz"], f"sh {key} mhz")
        duty = finite_num(r["ior_gpuph_duty"], f"sh {key} duty")
        check(
            strict_int(r["ior_gpuph_p6_locked"], f"sh {key} p6") == 1
            and 1285.0 <= mhz <= 1350.0
            and 0.99 <= duty <= 1.0001,
            f"Shape P6/freq/duty invalid on {key}: mhz={mhz} duty={duty}",
        )
        phpc = finite_num(r["smc_phpc_w"], f"sh {key} phpc")
        pmvr = finite_num(r["smc_pmvr_w"], f"sh {key} pmvr")
        rsum = finite_num(r["smc_rail_sum_w"], f"sh {key} rsum")
        pstr = finite_num(r["smc_pstr_w"], f"sh {key} pstr")
        check(20.0 <= phpc <= 90.0 and 5.0 <= pmvr <= 40.0 and 25.0 <= pstr <= 120.0, f"Shape unphysical SMC watts on {key}")
        check(phpc <= pstr * 1.15, f"Shape SMC PHPC > 1.15*PSTR on {key}")
        check(gw <= phpc, f"Shape GPU watts ({gw}) > SMC PHPC ({phpc}) on {key}")
        check(abs((phpc + pmvr) - rsum) <= 0.01, f"Shape SMC PHPC+PMVR mismatch on {key}")
        check(abs(rsum * med * 1e-3 - finite_num(r["smc_rail_sum_mj_per_call"], f"sh {key} rmj")) <= 0.002, f"Shape rail mJ mismatch on {key}")
        check(abs(pstr * med * 1e-3 - finite_num(r["smc_pstr_mj_per_call"], f"sh {key} pmj")) <= 0.002, f"Shape pstr mJ mismatch on {key}")
        sv = strict_int(r["smc_valid_samples"], f"sh {key} sv")
        sr = strict_int(r["smc_rejected_samples"], f"sh {key} sr")
        sf = strict_int(r["smc_fallback"], f"sh {key} sf")
        check(2 <= sv <= 4 and sr == 0 and sf == 0, f"Shape SMC sample integrity failed on {key}")
        sh_map[key] = r

    for sn, _, _ in SHAPE_SPECS:
        bf_u = float(sh_map[(sn, "bf16_dense")]["med_gpu_us"])
        bf_d = float(sh_map[(sn, "bf16_dense")]["ior_dcs_rd_mib_per_call"])
        for arm in SHAPE_ARMS:
            r = sh_map[(sn, arm)]
            check(abs(float(r["speedup_vs_bf16"]) - bf_u / float(r["med_gpu_us"])) <= 2e-3, f"Shape speedup mismatch on {(sn, arm)}")
            check(abs(float(r["dcs_rd_ratio_vs_bf16"]) - bf_d / float(r["ior_dcs_rd_mib_per_call"])) <= 2e-3, f"Shape DCS ratio mismatch on {(sn, arm)}")
        check(
            float(sh_map[(sn, "ternary_2b_r8")]["med_gpu_us"])
            < float(sh_map[(sn, "ternary_5t_unchecked_r8")]["med_gpu_us"])
            < float(sh_map[(sn, "ternary_5t_checked_r8")]["med_gpu_us"])
            < float(sh_map[(sn, "ternary_5t_checked_reg")]["med_gpu_us"])
            < float(sh_map[(sn, "ternary_5t_checked_peel2_r8")]["med_gpu_us"])
            < bf_u,
            f"Shape latency ordering invariant failed on {sn}",
        )
        check(float(sh_map[(sn, "ternary_5t_checked_r8")]["dcs_rd_ratio_vs_bf16"]) >= 8.0, f"Expected >= 8x shape DCS cut on {sn}")

    # Enforce out_proj slower speedup than gate_up across all ternary arms (matches README explanation!)
    for arm in ("ternary_5t_checked_r8", "ternary_5t_unchecked_r8", "ternary_2b_r8"):
        check(
            float(sh_map[("out_proj", arm)]["speedup_vs_bf16"]) < float(sh_map[("gate_up", arm)]["speedup_vs_bf16"]),
            f"Expected out_proj speedup < gate_up speedup on {arm}",
        )

    # ------------------------------------------------------------------
    # 9. Verify spark_ternary_real_weight_parity.csv (18 rows with ref_rms!)
    # ------------------------------------------------------------------
    par_hdr = ["tensor", "mode", "R", "K", "ref_rms", "max_abs_err", "rmse", "rel_rmse", "nan_count", "poison_count"]
    par_rows = read_csv_strict(data / "spark_ternary_real_weight_parity.csv", par_hdr, "spark_ternary_real_weight_parity.csv")
    check(len(par_rows) == 18, f"Expected 18 parity rows, got {len(par_rows)}")
    for idx, (r, exp_t) in enumerate(zip(par_rows, PARITY_TARGETS)):
        ten, mod, R, K = exp_t
        check(
            r["tensor"] == ten
            and r["mode"] == mod
            and strict_int(r["R"], f"par {idx} R") == R
            and strict_int(r["K"], f"par {idx} K") == K,
            f"Parity target mismatch at row {idx}",
        )
        rrms = finite_num(r["ref_rms"], f"par {idx} ref_rms")
        ma = finite_num(r["max_abs_err"], f"par {idx} max_abs")
        rm = finite_num(r["rmse"], f"par {idx} rmse")
        rr = finite_num(r["rel_rmse"], f"par {idx} rel_rmse")
        check(0.1 <= rrms <= 10.0, f"Parity ref_rms out of bounds at row {idx}: {rrms}")
        check(1e-7 <= ma < 1e-4, f"Parity max_abs_err outside realistic FP32 band [1e-7, 1e-4) at row {idx}: {ma}")
        check(1e-8 <= rm <= ma, f"Parity rmse invalid at row {idx}: {rm}/{ma}")
        check(1e-8 <= rr < 1e-5, f"Parity rel_rmse outside realistic band [1e-8, 1e-5) at row {idx}: {rr}")
        check(abs(rr - rm / rrms) <= max(1e-9, 1e-3 * rr), f"Parity rel_rmse != rmse/ref_rms at row {idx}: {rr} vs {rm / rrms}")
        check(strict_int(r["nan_count"], f"par {idx} nan") == 0 and strict_int(r["poison_count"], f"par {idx} poi") == 0, f"NaN/poison in parity row {idx}")

    # ------------------------------------------------------------------
    # 10. Canonical Byte-Exact README.md Verification (zero synthetic tok/s!)
    # ------------------------------------------------------------------
    canonical_readme = render_canonical_readme(
        cert, k180_map, l35_map, s7_map, e36_map, d36_map, sh_map, par_rows, shannon_eff, rmsnorm_kib, bf16_ring_gib
    )
    check(
        all(bad_tok not in canonical_readme for bad_tok in ("tok/s", "ms/tok", "J/tok", "GiB/tok")),
        "Synthetic Metal stream must not use per-token units in README.md",
    )
    readme = root / "README.md"
    if write_readme:
        readme.write_text(canonical_readme, encoding="utf-8")
        return {"status": "WROTE_README", "bytes": len(canonical_readme)}

    check(readme.exists(), "Missing README.md")
    rtxt = readme.read_text(encoding="utf-8")
    if rtxt != canonical_readme:
        a_lines = rtxt.splitlines()
        b_lines = canonical_readme.splitlines()
        for li in range(max(len(a_lines), len(b_lines))):
            la = a_lines[li] if li < len(a_lines) else "<EOF>"
            lb = b_lines[li] if li < len(b_lines) else "<EOF>"
            if la != lb:
                fail(f"README canonical mismatch at line {li + 1}:\n  got: {la!r}\n  exp: {lb!r}")
        fail("README canonical trailing-newline mismatch")

    # ------------------------------------------------------------------
    # 11. Exact 14-file SHA256SUMS manifest & hygiene gate
    # ------------------------------------------------------------------
    sums_path = root / "SHA256SUMS"
    check(sums_path.exists(), "Missing SHA256SUMS")
    sum_lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    check(len(sum_lines) == len(EXPECTED_MANIFEST_FILES), f"Expected {len(EXPECTED_MANIFEST_FILES)} SHA256SUMS entries, got {len(sum_lines)}")
    manifest_rels = set()
    for ln in sum_lines:
        parts = ln.split()
        check(len(parts) == 2, f"Malformed SHA256SUMS line: {ln}")
        digest, rel = parts
        check(rel not in manifest_rels, f"Duplicate SHA256SUMS entry: {rel}")
        target = root / rel
        check(target.exists(), f"Missing file in SHA256SUMS: {rel}")
        check(sha256_file(target) == digest, f"SHA256 mismatch for {rel}")
        manifest_rels.add(rel)
    check(manifest_rels == EXPECTED_MANIFEST_FILES, f"Manifest file set mismatch: {manifest_rels ^ EXPECTED_MANIFEST_FILES}")

    all_paths = list(root.rglob("*"))
    for p in all_paths:
        check("__pycache__" not in p.parts and p.suffix.lower() != ".pyc", f"Forbidden cache artifact: {p.relative_to(root)}")
    actual_rels = {str(p.relative_to(root)).replace("\\", "/") for p in all_paths if p.is_file() and p.name != "SHA256SUMS"}
    check(actual_rels == EXPECTED_MANIFEST_FILES, f"Unmanifested/extra files in study dir: {actual_rels ^ EXPECTED_MANIFEST_FILES}")

    bad_mac = "/" + "Users"
    bad_lin = "/" + "home"
    bad_v1 = "P" + "uli"
    bad_v2 = "N" + "AL-"
    bin_magics = (
        b"\x7fELF",
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xce",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
        b"\xca\xfe\xba\xbf",
        b"\xbf\xba\xfe\xca",
    )
    bad_exts = {".pt", ".bin", ".safetensors", ".ckpt", ".onnx", ".mlmodel", ".so", ".dylib"}
    for p in all_paths:
        if p.is_file():
            check(p.suffix.lower() not in bad_exts, f"Forbidden binary/weight extension: {p.name}")
            raw = p.read_bytes()
            check(not raw.startswith(bin_magics), f"Binary executable detected in {p.relative_to(root)}")
            check(b"\r" not in raw, f"CR/CRLF detected in {p.relative_to(root)}")
            txt = raw.decode("utf-8", errors="ignore")
            check(
                re.search(rf"(?:{bad_mac}|{bad_lin})/[A-Za-z0-9_.-]+", txt) is None,
                f"Host path leak in {p.relative_to(root)}",
            )
            low = txt.lower()
            check(
                bad_v1.lower() not in low and re.search(rf"\b{re.escape(bad_v2.lower())}", low) is None,
                f"Forbidden non-Apache reference in {p.relative_to(root)}",
            )
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=str(p))
                for node in ast.walk(tree):
                    check(not isinstance(node, ast.Assert), f"Bare assert AST node in {p.relative_to(root)}")

    return {
        "status": "PASS",
        "exact_rates_bpw": ["143/80 (1.7875)", "229/128 (1.7890625)", "35/16 (2.1875)"],
        "bitslip_u16_0nan": 65536,
        "kurtosis_180_rows": len(k180_rows),
        "l35_down_h64_sqnr_db": float(l35_map["ternary_h64_d64_f16lut"]["act_out_sqnr_db"]),
        "l35_down_h512_sqnr_db": float(l35_map["ternary_h512_d512_f16lut"]["act_out_sqnr_db"]),
        "l35_down_peel2_sqnr_db": float(l35_map["ternary_h512_d512_peel2_f16lut"]["act_out_sqnr_db"]),
        "l35_7seed_rows": len(s7_rows),
        "metal_36l_p6_rows": f"{len(d36_rows)}/7",
        "metal_shapes_p6_rows": f"{len(sh_rows)}/24",
        "real_weight_parity_rows": f"{len(par_rows)}/18",
        "manifest_files": len(manifest_rels),
        "readme_canonical_sha256": hashlib.sha256(canonical_readme.encode("utf-8")).hexdigest()[:16],
    }


def run_fault_test() -> int:
    def reseal(d: Path) -> None:
        files = sorted(
            str(p.relative_to(d)).replace("\\", "/")
            for p in d.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts
        )
        out = [f"{sha256_file(d / rel)}  {rel}\n" for rel in files]
        (d / "SHA256SUMS").write_text("".join(out), encoding="utf-8")

    def regen_readme(d: Path) -> None:
        r = subprocess.run(
            [sys.executable, "-I", "-B", str(d / "verify_spark_ternary_fwht512.py"), "--write-readme"],
            capture_output=True, text=True, check=False,
        )
        if r.returncode != 0:
            return
        reseal(d)

    def mut_csv(path: Path, row_idx: int, col: str, val: str) -> None:
        with path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            flds = list(rows[0].keys())
        rows[row_idx][col] = val
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def mut_json(path: Path, fn) -> None:
        obj = json.loads(path.read_text(encoding="utf-8"))
        fn(obj)
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    def mut_readme(d: Path, old: str, new: str) -> None:
        p = d / "README.md"
        txt = p.read_text(encoding="utf-8")
        check(old in txt, f"Fault-test setup substring missing: {old!r}")
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")

    base_tmp = Path(tempfile.mkdtemp(prefix="spark_ter_ft_base_"))
    try:
        base_dst = base_tmp / "study"
        shutil.copytree(ROOT, base_dst)
        rb = subprocess.run(
            [sys.executable, "-I", "-B", str(base_dst / "verify_spark_ternary_fwht512.py")],
            capture_output=True, text=True, check=False,
        )
        check(rb.returncode == 0, f"Baseline fault-test copy failed: {rb.stderr}")
    finally:
        shutil.rmtree(base_tmp, ignore_errors=True)

    # 58 targeted fault-injection probes covering all D1-D7 checks + Opus silent-gap audit cases
    cases = [
        ("01_sha256_tamper", lambda d: (d / "Makefile").write_text((d / "Makefile").read_text() + "# tamper\n", encoding="utf-8"), "SHA256 mismatch"),
        ("02_readme_number_drift_resealed", lambda d: (mut_readme(d, "14.25", "14.26"), reseal(d)), "README canonical mismatch"),
        ("03_readme_prose_edit_resealed", lambda d: (mut_readme(d, "Apache-2.0", "Apache 2.0"), reseal(d)), "README canonical mismatch"),
        ("04_duplicate_json_key", lambda d: ((d / "data/spark_ternary_cert.json").write_text((d / "data/spark_ternary_cert.json").read_text().replace('"scored_tokens": 244,', '"scored_tokens": 244,\n  "scored_tokens": 244,', 1), encoding="utf-8"), reseal(d)), "Duplicate JSON key"),
        ("05_cert_extra_key", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o.__setitem__("rogue", 1)), reseal(d)), "Unexpected cert JSON keys"),
        ("06_cert_bad_shard_sha", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o["upstream_shard_sha256"].__setitem__(0, "0" * 64)), reseal(d)), "Upstream shard SHA-256 mismatch"),
        ("07_cert_bad_tok_sha", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o.__setitem__("token_ids_sha256", "0" * 64)), reseal(d)), "token_ids_sha256 mismatch"),
        ("08_cert_bos_energy_low", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o.__setitem__("l35_down_bos_output_energy_pct", 12.0)), reseal(d)), "BOS output energy pct disagrees"),
        ("09_cert_l35_kurt_cross_mismatch", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o["l35_down_kurtosis"].__setitem__("raw_excess_kurt", 13.5)), reseal(d)), "disagrees with k180 CSV"),
        ("10_cert_lut_agree_101", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o["lut_f16_vs_f32_real_model_drift"].__setitem__("full_36l_fp32_top1_agree", 101)), regen_readme(d), reseal(d)), "36L FP32 LUT drift/agreement"),
        ("11_cert_fake_python_ver", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o["runtime_env"].__setitem__("python_version", "9.9.9")), reseal(d)), "Invalid python_version"),
        ("12_cert_ch4943_nobos_mislabel", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o.__setitem__("l35_down_ch4943_nobos_peak_activation", 6.75)), reseal(d)), "BOS vs non-BOS activation peaks"),
        ("13_csv_extra_trailing_col", lambda d: ((d / "data/spark_ternary_real_weight_parity.csv").write_text((d / "data/spark_ternary_real_weight_parity.csv").read_text().replace(",0,0\n", ",0,0,99\n", 1), encoding="utf-8"), reseal(d)), "Ragged CSV row"),
        ("14_csv_header_rename", lambda d: ((d / "data/spark_l35_down_real_act_eval.csv").write_text((d / "data/spark_l35_down_real_act_eval.csv").read_text().replace("nobos_out_sqnr_db", "nobos_sqnr", 1), encoding="utf-8"), reseal(d)), "Header mismatch"),
        ("15_k180_dropped_row", lambda d: ((d / "data/spark_180_kurtosis_sqnr.csv").write_text("\n".join((d / "data/spark_180_kurtosis_sqnr.csv").read_text().splitlines()[:-1]) + "\n", encoding="utf-8"), reseal(d)), "Expected 180 rows"),
        ("16_k180_h512_non_gaussian", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 0, "h512_row_kurt_mean", "3.3000"), reseal(d)), "Gaussian band"),
        ("17_k180_l35_up_h512_99", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 178, "h512_excess_kurt", "99.0000"), regen_readme(d), reseal(d)), "Rotated excess kurtosis out of bounds"),
        ("18_k180_peel2_non_down_drift", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 0, "sqnr_h512_peel2_db", "7.8500"), reseal(d)), "non-down_proj"),
        ("19_l35_signal_rms_tamper", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 3, "act_out_sqnr_db", "14.1000"), reseal(d)), "all-248 signal-RMS mismatch"),
        ("20_l35_nobos_signal_rms_tamper", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 3, "nobos_out_rmse", "0.150000"), reseal(d)), "non-BOS signal-RMS mismatch"),
        ("21_l35_ppl_below_bf16_39", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 3, "ppl", "39.0000"), mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 3, "ppl_delta_pct", "-3.16"), regen_readme(d), reseal(d)), "isolated PPL out of physical band"),
        ("22_l35_kl_absurd_9", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 3, "kl_vs_bf16", "9.000000"), regen_readme(d), reseal(d)), "isolated KL out of physical band"),
        ("23_l35_reverse_h64_vs_h512_regen", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 2, "act_out_sqnr_db", "13.0000"), mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 2, "act_out_rmse", "0.351152"), regen_readme(d), reseal(d)), "L35 uncapped all-248 SQNR ordering"),
        ("24_l35_ppl_delta_mismatch", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 3, "ppl_delta_pct", "2.00"), reseal(d)), "L35 ppl_delta_pct mismatch"),
        ("25_s7_seed0_mismatch", lambda d: (mut_csv(d / "data/spark_l35_down_7seed.csv", 0, "ppl", "43.0000"), reseal(d)), "s7 seed 0 disagrees"),
        ("26_s7_h64_below_h512_seed2", lambda d: (mut_csv(d / "data/spark_l35_down_7seed.csv", 6, "act_out_sqnr_db", "13.2000"), mut_csv(d / "data/spark_l35_down_7seed.csv", 6, "act_out_rmse", "0.343159"), regen_readme(d), reseal(d)), "7-seed SQNR invariant"),
        ("27_e36_w4_mean_cross_mismatch", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 3, "w4_mean_sqnr_db", "7.9000"), reseal(d)), "36L w4_mean_sqnr mismatch"),
        ("28_e36_ppl_nll_mismatch", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 3, "ppl", "12345.0"), reseal(d)), "36L PPL != exp(nll/244)"),
        ("29_e36_fake_good_ppl_regen", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 3, "nll_sum", "950.0"), mut_csv(d / "data/spark_36l_ternary_244tok.csv", 3, "ppl", "49.08"), regen_readme(d), reseal(d)), "collapse/ceiling invariant"),
        ("30_e36_absurd_ppl_1e30", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 1, "nll_sum", "15000.0"), mut_csv(d / "data/spark_36l_ternary_244tok.csv", 1, "ppl", "114200738981568428366295712.0"), regen_readme(d), reseal(d)), "collapse/ceiling invariant"),
        ("31_e36_absurd_logit_rmse_1e9", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 3, "logit_rmse_vs_bf16", "1000000000.0"), regen_readme(d), reseal(d)), "KL/logit RMSE out of physical band"),
        ("32_e36_nonfinite_logit", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 3, "nonfinite_logits", "1"), reseal(d)), "Non-finite logits"),
        ("33_d36_p6_unlocked", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "ior_gpuph_p6_locked", "0"), reseal(d)), "d36 P6/freq/duty invalid"),
        ("34_d36_duty_0955", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "ior_gpuph_duty", "0.9550"), regen_readme(d), reseal(d)), "d36 P6/freq/duty invalid"),
        ("35_d36_freq_drop", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "ior_gpuph_mhz", "1100.0"), reseal(d)), "d36 P6/freq/duty invalid"),
        ("36_d36_pstr_500w", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_pstr_w", "500.000"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_pstr_j_per_step", "5.1770"), regen_readme(d), reseal(d)), "d36 unphysical SMC watts"),
        ("37_d36_gpu_w_gt_phpc", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "ior_gpu_avg_w", "55.000"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "gpu_j_per_step", "0.6000"), reseal(d)), "IOR GPU watts"),
        ("38_d36_slc_cached_dcs", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "dcs_rd_gib_per_step", "0.5000"), reseal(d)), "cold-DRAM DCS ratio"),
        ("39_d36_smc_fallback", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_fallback", "1"), reseal(d)), "SMC sample integrity"),
        ("40_d36_smc_rejected", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_rejected_samples", "1"), reseal(d)), "SMC sample integrity"),
        ("41_d36_checked_faster_than_unchecked", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "med_ms_per_step", "9.200"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "min_ms_per_step", "9.000"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "steps_per_s", "108.70"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "eff_gb_s", "129.63"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "speedup_vs_bf16", "2.669"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "gpu_j_per_step", "0.3500"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_rail_sum_j_per_step", "0.6012"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_psvr_j_per_step", "0.3480"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "smc_pstr_j_per_step", "0.5520"), regen_readme(d), reseal(d)), "36L Metal latency ordering"),
        ("42_d36_nan_field", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 0, "med_ms_per_step", "nan"), reseal(d)), "Non-finite field"),
        ("43_shapes_small_ring", lambda d: (mut_csv(d / "data/spark_ternary_metal_shapes.csv", 1, "ring_total_mib", "32.00"), reseal(d)), "Shape cold ring invalid"),
        ("44_shapes_bpw_mismatch", lambda d: (mut_csv(d / "data/spark_ternary_metal_shapes.csv", 7, "bpw", "1.78750"), reseal(d)), "Shape bpw mismatch"),
        ("45_shapes_ior_mj_mismatch", lambda d: (mut_csv(d / "data/spark_ternary_metal_shapes.csv", 2, "ior_gpu_mj_per_call", "2.50000"), reseal(d)), "Shape IOR GPU mJ mismatch"),
        ("46_shapes_out_proj_gt_gate_up", lambda d: (mut_csv(d / "data/spark_ternary_metal_shapes.csv", 8, "med_gpu_us", "24.250"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 8, "min_gpu_us", "23.000"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 8, "speedup_vs_bf16", "2.6301"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 8, "eff_dram_gbps", "96.70"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 8, "smc_rail_sum_mj_per_call", "1.57160"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 8, "smc_pstr_mj_per_call", "1.37216"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 10, "med_gpu_us", "23.000"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 10, "min_gpu_us", "22.000"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 10, "speedup_vs_bf16", "2.7730"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 10, "eff_dram_gbps", "101.96"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 10, "smc_rail_sum_mj_per_call", "1.42975"), mut_csv(d / "data/spark_ternary_metal_shapes.csv", 10, "smc_pstr_mj_per_call", "1.32549"), regen_readme(d), reseal(d)), "out_proj speedup < gate_up"),
        ("47_parity_fake_zero_err", lambda d: (mut_csv(d / "data/spark_ternary_real_weight_parity.csv", 0, "max_abs_err", "1.0e-12"), reseal(d)), "realistic FP32 band"),
        ("48_parity_huge_err", lambda d: (mut_csv(d / "data/spark_ternary_real_weight_parity.csv", 0, "max_abs_err", "5.0e-3"), reseal(d)), "realistic FP32 band"),
        ("49_parity_rel_rmse_inconsistent", lambda d: (mut_csv(d / "data/spark_ternary_real_weight_parity.csv", 0, "rel_rmse", "9.9e-07"), regen_readme(d), reseal(d)), "rel_rmse != rmse/ref_rms"),
        ("50_parity_poison_hit", lambda d: (mut_csv(d / "data/spark_ternary_real_weight_parity.csv", 0, "poison_count", "1"), reseal(d)), "NaN/poison in parity"),
        ("51_manifest_dropped_file", lambda d: ((d / "Makefile").unlink(), reseal(d)), "Expected 14 SHA256SUMS entries"),
        ("52_unmanifested_extra_file", lambda d: (d / "stray.txt").write_text("x\n", encoding="utf-8"), "Unmanifested/extra files"),
        ("53_pycache_artifact", lambda d: ((d / "__pycache__").mkdir(), (d / "__pycache__/x.pyc").write_bytes(b"00")), "Forbidden cache artifact"),
        ("54_fat64_macho_binary", lambda d: ((d / "Makefile").write_bytes(b"\xca\xfe\xba\xbf" + b"\x00" * 16), reseal(d)), "Binary executable detected"),
        ("55_crlf_line_ending", lambda d: ((d / "r4.sh").write_bytes((d / "r4.sh").read_bytes().replace(b"\n", b"\r\n", 1)), reseal(d)), "CR/CRLF detected"),
        ("56_host_path_leak", lambda d: ((d / "Makefile").write_text((d / "Makefile").read_text() + "# /Us" + "ers/alice/tmp\n", encoding="utf-8"), reseal(d)), "Host path leak"),
        ("57_non_apache_ref", lambda d: ((d / "Makefile").write_text((d / "Makefile").read_text() + "# N" + "AL-test\n", encoding="utf-8"), reseal(d)), "Forbidden non-Apache reference"),
        ("58_bare_assert_in_py", lambda d: ((d / "src/run_spark_ternary_fwht512_eval.py").write_text((d / "src/run_spark_ternary_fwht512_eval.py").read_text() + "\nassert True\n", encoding="utf-8"), reseal(d)), "Bare assert AST node"),
        ("59_top3_l35_up_raw_kurt_024", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 178, "raw_excess_kurt", "0.2400"), regen_readme(d), reseal(d)), "Top-3 heavy-tailed ranking mismatch"),
        ("60_top3_l10_gate_kurt_25", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 52, "raw_excess_kurt", "25.0000"), regen_readme(d), reseal(d)), "Top-3 heavy-tailed ranking mismatch"),
        ("61_k180_raw_crest_5000", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 178, "raw_max_over_rms", "5000.0"), regen_readme(d), reseal(d)), "Crest^2 > K impossible"),
        ("62_k180_raw_row_kurt_1e6", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 178, "raw_row_kurt_max", "1000000.0"), regen_readme(d), reseal(d)), "Row kurtosis > K impossible"),
        ("63_k180_raw_excess_1e9", lambda d: (mut_csv(d / "data/spark_180_kurtosis_sqnr.csv", 178, "raw_excess_kurt", "1000000000.0"), regen_readme(d), reseal(d)), "Excess kurtosis > K"),
        ("64_cert_bos_energy_60pct", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o.__setitem__("l35_down_bos_output_energy_pct", 60.0)), regen_readme(d), reseal(d)), "BOS output energy pct disagrees"),
        ("65_cert_bos_peak_1e9", lambda d: (mut_json(d / "data/spark_ternary_cert.json", lambda o: o.__setitem__("l35_down_peak_activation", 1e9)), regen_readme(d), reseal(d)), "BOS vs non-BOS activation peaks invalid"),
        ("66_s7_seed0_kl_030", lambda d: (mut_csv(d / "data/spark_l35_down_7seed.csv", 1, "kl_vs_bf16", "0.300000"), regen_readme(d), reseal(d)), "s7 seed 0 disagrees"),
        ("67_l35_f32lut_ppl_55_top1_160", lambda d: (mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 4, "ppl", "55.0000"), mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 4, "ppl_delta_pct", "36.57"), mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 4, "top1_matches", "160"), mut_csv(d / "data/spark_l35_down_real_act_eval.csv", 4, "top1_pct", "65.57"), regen_readme(d), reseal(d)), "L35 f32lut vs f16lut PPL/KL"),
        ("68_e36_f32lut_ppl_5e6_top1_0", lambda d: (mut_csv(d / "data/spark_36l_ternary_244tok.csv", 4, "nll_sum", "3763.69"), mut_csv(d / "data/spark_36l_ternary_244tok.csv", 4, "ppl", "5000000.0"), mut_csv(d / "data/spark_36l_ternary_244tok.csv", 4, "top1_matches", "0"), mut_csv(d / "data/spark_36l_ternary_244tok.csv", 4, "top1_pct", "0.0"), regen_readme(d), reseal(d)), "36L f32lut vs f16lut PPL/KL"),
        ("69_d36_fwht_ranges_disjoint", lambda d: (mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 1, "min_ms_per_step", "10.450"), mut_csv(d / "data/spark_ternary_metal_36l_stream.csv", 2, "p95_ms_per_step", "10.400"), regen_readme(d), reseal(d)), "ranges no longer overlap"),
        ("70_d36_token_header", lambda d: ((d / "data/spark_ternary_metal_36l_stream.csv").write_text((d / "data/spark_ternary_metal_36l_stream.csv").read_text(encoding="utf-8").replace("steps_per_s", "tok" + "_per_s", 1), encoding="utf-8"), reseal(d)), "spark_ternary_metal_36l_stream.csv"),
    ]

    for name, mut_fn, exp_substr in cases:
        tmp = Path(tempfile.mkdtemp(prefix=f"spark_ter_ft_{name}_"))
        try:
            dst = tmp / "study"
            shutil.copytree(ROOT, dst)
            mut_fn(dst)
            r = subprocess.run(
                [sys.executable, "-I", "-B", str(dst / "verify_spark_ternary_fwht512.py")],
                capture_output=True, text=True, check=False,
            )
            check(r.returncode != 0, f"Fault-test {name} unexpectedly PASSED!")
            check(
                exp_substr in r.stderr,
                f"Fault-test {name} stderr mismatch: expected {exp_substr!r}, got {r.stderr.strip()!r}",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"FAULT-TEST PASS: {len(cases)}/{len(cases)} adversarial mutations rejected (baseline verified clean).")
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--fault-test":
        return run_fault_test()
    if len(sys.argv) == 2 and sys.argv[1] == "--write-readme":
        res = verify_dir(ROOT, write_readme=True)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    check(len(sys.argv) == 1, f"Unexpected arguments: {sys.argv[1:]}")
    res = verify_dir(ROOT, write_readme=False)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
