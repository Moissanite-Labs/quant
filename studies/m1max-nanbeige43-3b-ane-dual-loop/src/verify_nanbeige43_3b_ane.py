#!/usr/bin/env python3
"""Hardened portable offline verifier for Nanbeige4.3-3B Live 16-Core ANE Dual-Loop Study.

Pure Python 3 stdlib (zero external packages; runs offline on Linux or macOS).
Zero bare assert statements, zero host-path leaks (dynamic prefix construction),
LF-only hygiene (rejects CRLF and bare CR), strict binary/Mach-O/ELF/NUL rejection
(even inside SHA256SUMS), strict forbidden weight/model-file, audit-tag, and
license-boundary rejection, strict 15-file manifest completeness, duplicate JSON key
rejection (object_pairs_hook), recursive JSON finite check, strict CSV header AND
per-row column count validation on all 5 CSVs, exact pinning of upstream_revision,
source_shard_sha256, ih4_model_sha256, ih4_model_bytes, ih4_payload_bytes,
dialogue_ids_sha256, and RTX 3080 reference receipts, full Fraction recomputation of
all 154 22-layer dual-loop Q15.16 inventory rows and 2279/2373 residual row locks,
all 40 live 16c ANE fused-shape bandwidth rows and 44-effective-layer modeled
projection-stream step sums, all 30 GPU-gated Tick-2+ L21.down_proj energy bursts and
all 31 columns of the 10 energy summary rows, all 72 dual-loop accuracy rescue rows
(L1 Peel3, L21 disjoint Pass-1/Pass-2 Peel2 & union Peel4, no-BOS non-extinction proof,
equal-footing IH-4+Peel, residual and combined Q15.16 bounds, triangle-inequality
p-invariance, 1% 2^p peak scaling, RMSE*10^(SQNR/20) signal-RMS consistency),
live ANE Kronecker K=10,752 S=290 parity, live ANE L1 unit-LUT pre-scale overflow fix,
standalone k_proj S=1 CPU fallback vs fused qkv ANE proof, 5-round interleaved in-graph
Peel2/Peel4 timing, full byte-exact canonical README.md reconstruction from data/,
and an 88-case --fault-test negative self-test.

This is a consistency check of committed numbers. It never runs the ANE, the model or
the weights, so it cannot tell whether a consistently edited measurement is true.

Byte-identical JSON output across:
  - python3 -I -B
  - python3 -I -O -B
  - python3 -I -B -W error
"""

from __future__ import annotations

import argparse
import ast
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent

EXPECTED_UPSTREAM_REPO = "Nanbeige/Nanbeige4.3-3B"
EXPECTED_UPSTREAM_REV = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
EXPECTED_SOURCE_SHARDS = [
    "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
]
EXPECTED_IH4_REPO = "ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4"
EXPECTED_IH4_SHA256 = "a1dcaa194296acf7e15a30cc1287ba21ede2c13d6ff33fa7eb51ab14f120217f"
EXPECTED_IH4_MODEL_BYTES = 2725863928
EXPECTED_IH4_PAYLOAD_BYTES = 2725804032
EXPECTED_DIALOGUE_SHA256 = "edff3d2d7f6fa725c0fc93cee905a524480465b203fc5ae4934f1b9aa5be6457"
EXPECTED_RTX_BF16_CHUNK8_PPL = 136.8426
EXPECTED_RTX_BF16_CHUNK1_PPL = 139.3646
EXPECTED_RTX_IH4_CHUNK8_PPL = 119.6808
EXPECTED_WORST_ROW_VEC_SHA256 = "220a1de60e772197fe15f7d367c1dabb4d9830f4205f661e7817b08f23109f93"
EXPECTED_RUNTIME_ENV = {
    "coremltools_version": "9.0",
    "machine": "arm64",
    "numpy_version": "2.5.5",
    "platform": "macOS-27.2.1-arm64-arm-64bit",
    "python_version": "3.12.15",
    "torch_version": "2.16.0",
}
FP64_REF_ARMS = {
    "ih4_tier2_published",
    "ih4_tier2_published_peel2",
    "ih4_tier2_published_peel3",
    "ih4_tier2_published_peel4",
    "unrot_s63_g64_tier1_held",
}

PROJ_SPECS = {
    "q_proj": (6144, 3072),
    "k_proj": (1024, 3072),
    "v_proj": (1024, 3072),
    "o_proj": (3072, 6144),
    "gate_proj": (10752, 3072),
    "up_proj": (10752, 3072),
    "down_proj": (3072, 10752),
}
PROJ_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

BW_SHAPES = [
    ("qkv_fused", 8192, 3072, 22, 44),
    ("o_proj", 3072, 6144, 22, 44),
    ("gate_up_proj", 10752, 3072, 44, 88),
    ("down_proj", 3072, 10752, 22, 44),
]
BW_ARMS = [
    "fp16",
    "lut4_per_row",
    "lut4_g64_out_ps",
    "h64_d64_lut4_g64_out_ps",
    "h512_d512_lut4_g64_out_ps",
]
ARM_ANE_OPS = {
    "fp16": 1,
    "lut4_per_row": 1,
    "lut4_g64_out_ps": 2,
    "h64_d64_lut4_g64_out_ps": 8,
    "h512_d512_lut4_g64_out_ps": 12,
}
ACC_ARM_ANE_OPS = {
    "fp16": 1,
    "unrot_lut4_g64_out_ps": 2,
    "unrot_lut4_g64_out_ps_peel3": 9,
    "h64_d64_lut4_g64_out_ps": 8,
    "h64_d64_lut4_g64_out_ps_peel3": 14,
    "h512_d512_lut4_g64_out_ps": 12,
    "h512_d512_lut4_g64_out_ps_peel2": 17,
    "h512_d512_lut4_g64_out_ps_peel3": 18,
    "h512_d512_lut4_g64_out_ps_peel4": 19,
}
EXPECTED_SIGNAL_RMS = {
    ("L1.down_proj", "pass1_290tok"): 39.3906,
    ("L1.down_proj", "pass1_no_bos_285tok"): 21.6943,
    ("L1.down_proj", "pass2_290tok"): 2.21714,
    ("L10.down_proj", "pass1_290tok"): 0.65337,
    ("L21.down_proj", "pass1_290tok"): 31.3595,
    ("L21.down_proj", "pass2_290tok"): 11.8624,
    ("L21.down_proj", "small_bulk_0p01"): 0.177054,
    ("L21.o_proj", "pass2_290tok"): 2.50771,
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
BINARY_MAGICS = (
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\x7fELF",
)
FORBIDDEN_SUFFIXES = (
    ".pt", ".pth", ".safetensors", ".bin", ".gguf", ".ckpt", ".npz", ".pyc",
    ".onnx", ".mlmodel", ".tflite", ".pb", ".h5", ".hdf5", ".pkl", ".pickle",
    ".npy", ".dylib", ".so", ".o", ".a",
)
FORBIDDEN_DIR_PARTS = {"__pycache__", ".mlmodelc", ".mlpackage"}

EXPECTED_MANIFEST_FILES = {
    "Makefile",
    "README.md",
    "data/hw_caps_lut_topologies.json",
    "data/nanbeige43_3b_ane_accuracy_and_2p.csv",
    "data/nanbeige43_3b_ane_down_proj_energy.csv",
    "data/nanbeige43_3b_ane_down_proj_energy_bursts.csv",
    "data/nanbeige43_3b_ane_shape_bandwidth.csv",
    "data/nanbeige43_3b_ane_summary.json",
    "data/nanbeige43_3b_q15_16_22l_inventory.csv",
    "r4.sh",
    "src/extract_nanbeige43_3b_part_e.py",
    "src/nanbeige43_3b_ane_runner.mm",
    "src/run_nanbeige43_3b_ane_study.py",
    "src/sense_compat.h",
    "src/verify_nanbeige43_3b_ane.py",
}

EXPECTED_CSV_COLS = {
    "inventory": [
        "cols", "crosses_q15_at_a160", "crosses_q15_at_a24", "crosses_q15_at_real",
        "crosses_q15_no_bos", "crosses_q15_no_pos0", "ih4_manifest_sqnr_db", "layer",
        "max_abs_weight", "max_f16_l1", "max_f16_l1_den", "max_f16_l1_num",
        "pass1_act_max", "pass1_no_bos_act_max", "pass1_no_pos0_act_max",
        "pass2_act_max", "pass2_no_bos_act_max", "pass2_no_pos0_act_max",
        "proj", "rna_drift_den", "rna_drift_num", "rows", "s160_with_rna", "s24_with_rna",
        "s_no_bos_max_with_rna", "s_no_pos0_max_with_rna", "s_pass1_with_rna",
        "s_pass2_with_rna", "s_real_max_with_rna", "worst_row_idx",
    ],
    "bandwidth": [
        "shape_name", "rows", "cols", "physical_matrices_22l", "effective_calls_44l", "seq_len",
        "arm", "ane_ops", "cpu_ops", "output_nonfinite_count", "output_max_abs", "p50_us",
        "p95_us", "weight_mib", "ane0_dcs_rd_mib", "ane0_fabric_rd_mib", "eff_weight_gbs",
        "dcs_rd_gbs", "speedup_vs_fp16", "dcs_cut_vs_fp16",
    ],
    "bursts": [
        "layer", "rows", "cols", "seq_len", "arm", "round", "ane_ops", "cpu_ops", "completed_iters",
        "burst_s", "output_nonfinite_count", "output_max_abs", "p50_us", "p95_us", "throughput_ips",
        "ane0_dcs_rd_mib", "ane0_fabric_rd_mib", "gpu_avg_watts", "smc_ticks_seen",
        "smc_valid_samples", "smc_rejected_reads", "smc_phpc_w", "smc_pmvr_w",
        "smc_rail_sum_phpc_pmvr_w", "smc_psvr_w", "smc_pstr_w", "pstr_mj_per_call",
        "delta_pstr_mj_per_call", "psvr_mj_per_call", "delta_psvr_mj_per_call",
        "rail_sum_mj_per_call", "delta_rail_sum_mj_per_call", "hid_tdie0_c",
    ],
    "energy_agg": [
        "layer", "seq_len", "arm", "n_accepted_bursts", "ane_ops", "cpu_ops",
        "output_nonfinite_total", "output_max_abs_max", "smc_rejected_reads_total",
        "p50_us_median", "p50_us_min", "p50_us_max", "p50_us_spread", "p95_us_median",
        "ane0_dcs_rd_mib_median", "ane0_fabric_rd_mib_median", "gpu_avg_watts_min",
        "gpu_avg_watts_max", "smc_pstr_w_median", "smc_psvr_w_median",
        "smc_rail_sum_phpc_pmvr_w_median", "pstr_mj_per_call_median", "pstr_mj_per_call_spread",
        "delta_pstr_mj_per_call_median", "psvr_mj_per_call_median", "psvr_mj_per_call_spread",
        "delta_psvr_mj_per_call_median", "rail_sum_mj_per_call_median",
        "rail_sum_mj_per_call_spread", "delta_rail_sum_mj_per_call_median", "hid_tdie0_c_median",
    ],
    "accuracy": [
        "layer", "rows", "cols", "regime", "arm", "exec_target", "peel_k", "p_gain", "ane_ops",
        "cpu_ops", "output_nonfinite_count", "max_ane_pre_unscale", "x_rot_inf", "l1_rot",
        "peel_row_abs_max", "q15_bound_res_2p", "q15_bound_combined_2p", "v022_ez_prods_per_tok",
        "w_sqnr_db", "out_sqnr_db", "rmse_vs_orig_w", "linf_vs_orig_w", "rmse_vs_w_hat",
        "linf_vs_w_hat", "q15_16_emul_sqnr_db", "q15_16_emul_overflows",
    ],
}


def _add(checks: list[dict[str, Any]], name: str, ok: bool, detail: str) -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def _loads_json_no_dupes(text: str) -> Any:
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=_hook)


def _read_csv_strict(path: Path) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Read CSV strictly, rejecting ragged rows (extra trailing or missing cells)."""
    bad_rows: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as fp:
        rdr = csv.reader(fp)
        try:
            header = next(rdr)
        except StopIteration:
            return [], [], ["empty_csv"]
        rows: list[dict[str, str]] = []
        n_cols = len(header)
        for idx, raw in enumerate(rdr, 2):
            if len(raw) != n_cols:
                bad_rows.append(f"L{idx}_cols={len(raw)}!={n_cols}")
                continue
            rows.append(dict(zip(header, raw)))
    return header, rows, bad_rows


def _finite_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"invalid float: {val!r}")
    s = str(val).strip()
    if not s:
        raise ValueError("empty float")
    x = float(s)
    if not math.isfinite(x):
        raise ValueError(f"non-finite float: {val!r}")
    return x


def _exact_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"invalid int: {val!r}")
    if isinstance(val, float):
        raise ValueError(f"float passed as int: {val!r}")
    s = str(val).strip()
    if not s:
        raise ValueError("empty int")
    return int(s)


def _check_json_finite(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_json_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_json_finite(v, f"{path}[{i}]"))
    return bad


def verify_hygiene_and_manifest(root: Path, checks: list[dict[str, Any]]) -> None:
    u_word = "Us" + "ers"
    h_word = "ho" + "me"
    d_word = "Documents and " + "Settings"
    host_pat = re.compile(
        r"(?:/(?:" + u_word + r"|" + h_word + r")(?:/[A-Za-z0-9_.-]*|$|\b)|"
        r"[A-Za-z]:\\+(?:" + u_word + r"|" + d_word + r")\\+)"
    )
    audit_pat = re.compile(r"\b" + "AUDIT" + r"-[A-Za-z0-9_]+\b")
    nal_pat = re.compile(r"\b" + "Loyal-" + "Pu" + r"li\b", re.IGNORECASE)

    all_entries = sorted(root.rglob("*"))
    all_paths = [p for p in all_entries if p.is_file()]
    all_dirs = [p for p in all_entries if p.is_dir()]
    all_files = [
        p.relative_to(root).as_posix()
        for p in all_paths
        if p.relative_to(root).as_posix() != "SHA256SUMS"
    ]

    host_hits: list[str] = []
    assert_hits: list[str] = []
    cr_hits: list[str] = []
    binary_hits: list[str] = []
    forbidden_hits: list[str] = []

    for dp in all_dirs:
        rel_d = dp.relative_to(root).as_posix()
        if any(part in FORBIDDEN_DIR_PARTS or part.endswith((".mlmodelc", ".mlpackage")) for part in dp.relative_to(root).parts):
            forbidden_hits.append(f"dir:{rel_d}")

    for p in all_paths:
        rel = p.relative_to(root).as_posix()
        if any(part in FORBIDDEN_DIR_PARTS or part.endswith((".mlmodelc", ".mlpackage")) for part in p.relative_to(root).parts):
            forbidden_hits.append(rel)
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden_hits.append(rel)

        raw = p.read_bytes()
        is_bin = (
            any(raw.startswith(m) for m in BINARY_MAGICS)
            or b"\x00" in raw
            or (raw.startswith(b"MZ") and b"PE\x00\x00" in raw[:4096])
        )
        if not is_bin:
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                is_bin = True
                txt = ""
        else:
            txt = ""
        if is_bin:
            binary_hits.append(rel)
            continue
        if b"\r" in raw or "\u2028" in txt or "\u2029" in txt:
            cr_hits.append(rel)

        for idx, line in enumerate(txt.splitlines(), 1):
            if host_pat.search(line):
                host_hits.append(f"{rel}:{idx}")
            if p.suffix.lower() in (".md", ".py", ".sh", ".mm", ".h") and audit_pat.search(line):
                forbidden_hits.append(f"audit_tag:{rel}:{idx}")
            if nal_pat.search(line):
                forbidden_hits.append(f"license_ref:{rel}:{idx}")

        if p.suffix.lower() == ".py":
            try:
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        assert_hits.append(f"{rel}:{getattr(node, 'lineno', 0)}")
            except SyntaxError as exc:
                assert_hits.append(f"syntax:{rel}:{exc.lineno}")

    _add(checks, "hygiene_zero_host_paths", len(host_hits) == 0, f"checked={len(all_paths)}, hits={host_hits[:5]}")
    _add(checks, "hygiene_zero_bare_asserts", len(assert_hits) == 0, f"hits={assert_hits[:5]}")
    _add(checks, "hygiene_lf_only", len(cr_hits) == 0, f"cr={cr_hits[:5]}")
    _add(checks, "hygiene_no_binaries", len(binary_hits) == 0, f"checked={len(all_paths)}, binaries={binary_hits[:5]}")
    _add(checks, "hygiene_no_forbidden_weights_or_tags", len(forbidden_hits) == 0, f"hits={forbidden_hits[:5]}")

    sums_p = root / "SHA256SUMS"
    if not sums_p.is_file():
        _add(checks, "sha256sums_verified", False, "SHA256SUMS missing")
        _add(checks, "hygiene_no_unmanifested_files", False, "SHA256SUMS missing")
        return

    lines = [ln.strip() for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad: list[str] = []
    manifest_files: list[str] = []
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2 or not SHA256_RE.match(parts[0]):
            bad.append(f"malformed:{ln[:24]}")
            continue
        digest, rel = parts[0], parts[1].lstrip("*")
        manifest_files.append(rel)
        fp = root / rel
        if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    dup_manifest = len(manifest_files) != len(set(manifest_files))
    extra_files = sorted(set(all_files) - set(manifest_files))
    missing_files = sorted(set(manifest_files) - set(all_files))
    missing_expected = sorted(EXPECTED_MANIFEST_FILES - set(manifest_files))
    extra_expected = sorted(set(manifest_files) - EXPECTED_MANIFEST_FILES)
    _add(
        checks,
        "sha256sums_verified",
        len(lines) > 0 and len(bad) == 0 and not dup_manifest,
        f"files={len(lines)}, bad={bad[:5]}, dups={dup_manifest}",
    )
    _add(
        checks,
        "hygiene_no_unmanifested_files",
        len(extra_files) == 0 and len(missing_files) == 0 and len(missing_expected) == 0 and len(extra_expected) == 0,
        f"extra={extra_files[:5]}, missing={missing_files[:5]}, missing_exp={missing_expected[:5]}, extra_exp={extra_expected[:5]}",
    )


def _expected_weight_bytes(arm: str, m: int, k: int, peel_k: int = 0) -> int:
    peel_b = m * peel_k * 2
    if arm == "fp16":
        return m * k * 2
    if arm == "lut4_per_row":
        return (m * k) // 2 + m * 16 * 2
    if arm == "lut4_g64_out_ps":
        return (m * k) // 2 + (m // 64) * 16 * 2 + m * 2 + peel_b + (k * 2 if peel_k else 0)
    if arm == "h64_d64_lut4_g64_out_ps":
        return (m * k) // 2 + (m // 64) * 16 * 2 + m * 2 + 64 * 64 * 2 + k * 2 + peel_b
    if arm == "h512_d512_lut4_g64_out_ps":
        return (m * k) // 2 + (m // 64) * 16 * 2 + m * 2 + (64 * 64 + 8 * 8) * 2 + k * 2 + peel_b
    raise ValueError(f"unknown arm: {arm}")


PROBE_KEYS = {"variant", "counts", "p50_us", "ane0_rd_mib", "ane0_dcs_rd_mib", "ane0_wr_mib", "cpu_dcs_rd_mib"}
PROBE_PLACEMENT = {
    # variant: (ANE convolution and helper ops, CPU ops) planned for the synthetic 12288x3072 layer
    "lut4_g64_out": (1, 0),
    "lut4_g64_in": (0, 1),
    "lut4_per_out_ch": (1, 0),
    "lut4_per_tensor_spheremap_h64": (10, 0),
    "lut3_g64_out": (1, 0),
    "lut2_g64_out": (1, 0),
    "lut8_vec4_in": (0, 1),
    "int4_blk64_control": (0, 1),
}


def load_lut_probe(root: Path) -> dict[str, dict[str, Any]]:
    """Read the synthetic-layer placement probe. Raises on duplicate keys or variants."""
    rows = _loads_json_no_dupes((root / "data" / "hw_caps_lut_topologies.json").read_text(encoding="utf-8"))
    out = {r["variant"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate probe variant")
    return out


def verify_lut_probe(root: Path, checks: list[dict[str, Any]]) -> None:
    bad: list[str] = []
    try:
        probe = load_lut_probe(root)
        if set(probe) != set(PROBE_PLACEMENT):
            bad.append("variants")
        for name, (ane, cpu) in PROBE_PLACEMENT.items():
            r = probe[name]
            c = r["counts"]
            if set(r) != PROBE_KEYS or set(c) != {"ANE", "CPU", "GPU", "other"}:
                bad.append(f"keys:{name}")
            if (_exact_int(c["ANE"]), _exact_int(c["CPU"]), _exact_int(c["GPU"])) != (ane, cpu, 0):
                bad.append(f"placement:{name}")
            # A layer planned on CPU must read its weights through the CPU, not the ANE.
            ane_rd, cpu_rd = _finite_float(r["ane0_dcs_rd_mib"]), _finite_float(r["cpu_dcs_rd_mib"])
            if _finite_float(r["p50_us"]) <= 0.0 or (ane_rd > cpu_rd) != (cpu == 0):
                bad.append(f"dram:{name}")
    except Exception as exc:
        bad.append(f"exc:{exc}")
    _add(checks, "lut_axis_placement_probe_8rows", len(bad) == 0, f"variants={len(PROBE_PLACEMENT)}, bad={bad[:5]}")


def render_canonical_readme(
    summary: dict[str, Any],
    inv_rows: list[dict[str, str]],
    bw_map: dict[tuple[str, int, str], dict[str, str]],
    bu_rows: list[dict[str, str]],
    ag_map: dict[tuple[int, str], dict[str, str]],
    acc_map: dict[tuple[str, str, str, int], dict[str, str]],
    rail_sum_gt_pstr: tuple[int, int],
    probe: dict[str, dict[str, Any]],
) -> str:
    """Reconstruct the complete canonical README.md verbatim from data/."""
    env = summary["runtime_env"]
    idle = summary["idle_smc_baseline"]
    kron = summary["kronecker_h8_x_h64_live_ane_check"]
    ovf = summary["l1_prescale_overflow_fix_check"]
    kvp = summary["standalone_kv_cpu_fallback_check"]
    qproj = summary["q15_16_inventory_by_proj"]
    dl = summary["dual_loop_outlier_analysis"]
    pt = summary["l21_ingraph_peel_timing"]
    p44 = summary["ane_44l_modeled_projection_stream"]

    l1_dl, l21_dl = dl["L1_down"], dl["L21_down"]
    tot_cross_a24 = sum(int(qproj[p]["crosses_a24"]) for p in PROJ_ORDER)
    tot_cross_a160 = sum(int(qproj[p]["crosses_a160"]) for p in PROJ_ORDER)
    res_rows_o = [int(r["worst_row_idx"]) for r in inv_rows if r["proj"] == "o_proj"]
    res_rows_d = [int(r["worst_row_idx"]) for r in inv_rows if r["proj"] == "down_proj"]
    cnt_2279 = sum(1 for x in res_rows_o + res_rows_d if x == 2279)
    cnt_2373 = sum(1 for x in res_rows_o + res_rows_d if x == 2373)

    # Key accuracy rows
    l1_p1_un = acc_map[("L1.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps", 0)]
    l1_p1_h64 = acc_map[("L1.down_proj", "pass1_290tok", "h64_d64_lut4_g64_out_ps", 0)]
    l1_p1_h512 = acc_map[("L1.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0)]
    l1_p1_h512p = acc_map[("L1.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]
    l1_p1_ih4 = acc_map[("L1.down_proj", "pass1_290tok", "ih4_tier2_published", 0)]
    l1_p1_ih4p = acc_map[("L1.down_proj", "pass1_290tok", "ih4_tier2_published_peel3", 0)]
    l1_nb_un = acc_map[("L1.down_proj", "pass1_no_bos_285tok", "unrot_lut4_g64_out_ps", 0)]
    l1_nb_h512 = acc_map[("L1.down_proj", "pass1_no_bos_285tok", "h512_d512_lut4_g64_out_ps", 0)]
    l1_nb_h512p = acc_map[("L1.down_proj", "pass1_no_bos_285tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]
    l1_p2_un = acc_map[("L1.down_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0)]
    l1_p2_h512 = acc_map[("L1.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0)]
    l1_p2_h512p = acc_map[("L1.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]

    l21_p1_fp = acc_map[("L21.down_proj", "pass1_290tok", "fp16", 0)]
    l21_p1_un = acc_map[("L21.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps", 0)]
    l21_p1_t1 = acc_map[("L21.down_proj", "pass1_290tok", "unrot_s63_g64_tier1_held", 0)]
    l21_p1_h64 = acc_map[("L21.down_proj", "pass1_290tok", "h64_d64_lut4_g64_out_ps", 0)]
    l21_p1_h512 = acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0)]
    l21_p1_p2 = acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0)]
    l21_p1_p4 = acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0)]
    l21_p1_ih4 = acc_map[("L21.down_proj", "pass1_290tok", "ih4_tier2_published", 0)]
    l21_p1_ih4p4 = acc_map[("L21.down_proj", "pass1_290tok", "ih4_tier2_published_peel4", 0)]

    l21_p2_un = acc_map[("L21.down_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0)]
    l21_p2_h512 = acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0)]
    l21_p2_p2 = acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0)]
    l21_p2_p4 = acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0)]
    l21_p2_ih4 = acc_map[("L21.down_proj", "pass2_290tok", "ih4_tier2_published", 0)]
    l21_p2_ih4p4 = acc_map[("L21.down_proj", "pass2_290tok", "ih4_tier2_published_peel4", 0)]

    l21_p1_p4_g3 = acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 3)]
    l21_p2_p4_g1 = acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 1)]
    l21_p2_p4_g2 = acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 2)]

    l10_ih4 = acc_map[("L10.down_proj", "pass1_290tok", "ih4_tier2_published", 0)]
    l10_h512 = acc_map[("L10.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0)]
    l21o_ih4 = acc_map[("L21.o_proj", "pass2_290tok", "ih4_tier2_published", 0)]
    l21o_h64 = acc_map[("L21.o_proj", "pass2_290tok", "h64_d64_lut4_g64_out_ps", 0)]
    l21o_h512 = acc_map[("L21.o_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0)]

    # Energy rows + dynamic burst ranges
    e1_fp = ag_map[(1, "fp16")]
    e1_pr = ag_map[(1, "lut4_per_row")]
    e1_ps = ag_map[(1, "lut4_g64_out_ps")]
    e1_h64 = ag_map[(1, "h64_d64_lut4_g64_out_ps")]
    e1_h512 = ag_map[(1, "h512_d512_lut4_g64_out_ps")]
    e64_fp = ag_map[(64, "fp16")]
    e64_ps = ag_map[(64, "lut4_g64_out_ps")]
    e64_h64 = ag_map[(64, "h64_d64_lut4_g64_out_ps")]
    e64_h512 = ag_map[(64, "h512_d512_lut4_g64_out_ps")]
    s1_fp_pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 1 and b["arm"] == "fp16")
    s1_fp_psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 1 and b["arm"] == "fp16")
    s1_h512_pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 1 and b["arm"] == "h512_d512_lut4_g64_out_ps")
    s1_h512_psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 1 and b["arm"] == "h512_d512_lut4_g64_out_ps")
    s64_fp_pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "fp16")
    s64_fp_psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "fp16")
    s64_ps_pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "lut4_g64_out_ps")
    s64_ps_psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "lut4_g64_out_ps")
    s64_h64_pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "h64_d64_lut4_g64_out_ps")
    s64_h64_psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "h64_d64_lut4_g64_out_ps")
    s64_h512_pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "h512_d512_lut4_g64_out_ps")
    s64_h512_psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bu_rows if int(b["seq_len"]) == 64 and b["arm"] == "h512_d512_lut4_g64_out_ps")

    # Small bulk 2^p comparisons
    sb_fp0, sb_fp4, sb_fp10 = (
        acc_map[("L21.down_proj", "small_bulk_0p01", "fp16", 0)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "fp16", 4)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "fp16", 10)],
    )
    sb_un0, sb_un4, sb_un10 = (
        acc_map[("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 0)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 4)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 10)],
    )
    sb_h640, sb_h644, sb_h6410 = (
        acc_map[("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 0)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 4)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 10)],
    )
    sb_h5120, sb_h5124, sb_h51210 = (
        acc_map[("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 0)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 4)],
        acc_map[("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 10)],
    )
    sb_ez_cuts = [
        100.0 * (1.0 - float(r10["v022_ez_prods_per_tok"]) / float(r0["v022_ez_prods_per_tok"]))
        for r0, r10 in ((sb_fp0, sb_fp10), (sb_un0, sb_un10), (sb_h640, sb_h6410), (sb_h5120, sb_h51210))
    ]
    kron_w_kib = (64 * 64 + 8 * 8) * 2 / 1024.0
    d512_tile_kib = 10752 * 2 / 1024.0
    bos_pos_str = ", ".join(str(x) for x in dl["bos_positions"])
    macos_ver = str(env["platform"]).split("-")[1]
    pr_in, pr_out = probe["lut4_g64_in"], probe["lut4_g64_out"]
    s1_p50_max = max(float(b["p50_us"]) for b in bu_rows if int(b["seq_len"]) == 1)
    s64_p50_max = max(float(b["p50_us"]) for b in bu_rows if int(b["seq_len"]) == 64)
    rejects = summary.get("energy_burst_rejections")
    if rejects is None:
        reject_note = "Rejected attempts were printed but not saved, so neither their number nor their reasons are known for these `30` bursts. The runner now saves each one with the filters it failed."
    else:
        reject_note = f"The run rejected `{len(rejects)}` attempts, listed with the filters they failed in `data/nanbeige43_3b_ane_summary.json`."

    # Table 1: Part E 22-Layer Dual-Loop Q15.16 Inventory Summary
    t1 = [
        "| Projection | Shape | Physical / Calls | Worst L1 Layer | Max FP16 L1 | Max `A=160` (`>=32768`) | Max Pass-1 Act (Layer) | Max Pass-2 Act (Layer) | Crossings (P1 / P2 / Union / No-BOS) |",
        "| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    for pname in PROJ_ORDER:
        q = qproj[pname]
        t1.append(
            f"| `{pname}` | `{int(q['rows'])}x{int(q['cols'])}` | `{int(q['physical_count'])}/{int(q['effective_calls'])}` "
            f"| L{int(q['worst_l1_layer'])} | {float(q['max_f16_l1']):.2f} "
            f"| {float(q['max_s160_with_rna']):,.1f} ({int(q['crosses_a160'])}/22) "
            f"| {float(q['max_pass1_act']):.2f} (L{int(q['worst_pass1_act_layer'])}) "
            f"| {float(q['max_pass2_act']):.2f} (L{int(q['worst_pass2_act_layer'])}) "
            f"| `{int(q['crosses_pass1'])} / {int(q['crosses_pass2'])} / {int(q['crosses_real'])} / {int(q['crosses_no_bos'])}` |"
        )

    # Table 2: Live 16c ANE Fused-Shape Bandwidth (40 rows)
    t2 = [
        "| `S` | Shape (`MxK`) | Arm | ANE/CPU Ops | p50 (us) | Weight (MiB) | ANE0 DCS (MiB) | ANE0 Fabric (MiB) | Speedup vs FP16 | DCS Cut |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s_dim in (1, 64):
        for sh_name, m, k, _, _ in BW_SHAPES:
            for arm in BW_ARMS:
                r = bw_map[(sh_name, s_dim, arm)]
                t2.append(
                    f"| {s_dim} | `{sh_name}` (`{m}x{k}`) | `{arm}` | `{int(r['ane_ops'])}/{int(r['cpu_ops'])}` "
                    f"| {float(r['p50_us']):.2f} | {float(r['weight_mib']):.3f} | {float(r['ane0_dcs_rd_mib']):.3f} "
                    f"| {float(r['ane0_fabric_rd_mib']):.3f} | {float(r['speedup_vs_fp16']):.3f}x | {float(r['dcs_cut_vs_fp16']):.3f}x |"
                )

    # Table 3: Modeled 44-Effective-Layer (220 Fused / 308 Logical W4 Calls) Projection-Stream Step Sums
    t3 = [
        "| `S` | Arm | Modeled Sum (ms/step) | Modeled Rate | Unique 154-W4 (GiB) | Streamed 220-Call (GiB/step) | ANE0 DCS (GiB/step) | Speedup vs FP16 |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for s_dim in (1, 64):
        sm = p44[f"S{s_dim}"]
        unit = "steps/s" if s_dim == 1 else "linear-tok/s"
        for arm in BW_ARMS:
            e = sm[arm]
            t3.append(
                f"| {s_dim} | `{arm}` | {float(e['modeled_220fused_ms_per_step']):.2f} "
                f"| {float(e['modeled_rate_per_s']):.2f} {unit} "
                f"| {float(e['unique_154w4_weight_gib']):.4f} | {float(e['modeled_220fused_weight_stream_gib']):.4f} "
                f"| {float(e['modeled_220fused_dcs_gib']):.4f} | {float(e['speedup_vs_fp16']):.3f}x |"
            )

    # Table 4: L21.down_proj Fail-Closed Tick-2+ Energy (10 agg rows over 30 bursts)
    t4 = [
        "| `S` | Arm | ANE/CPU | Median p50 (us) | p50 Spread (us) | ANE0 DCS (MiB) | PSTR (mJ) | PSTR Spread (mJ) | Delta PSTR (mJ) | PSVR (mJ) | GPU Range (W) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s_dim in (1, 64):
        for arm in BW_ARMS:
            r = ag_map[(s_dim, arm)]
            t4.append(
                f"| {s_dim} | `{arm}` | `{int(r['ane_ops'])}/{int(r['cpu_ops'])}` "
                f"| {float(r['p50_us_median']):.2f} | {float(r['p50_us_spread']):.2f} "
                f"| {float(r['ane0_dcs_rd_mib_median']):.3f} "
                f"| {float(r['pstr_mj_per_call_median']):.2f} | {float(r['pstr_mj_per_call_spread']):.2f} "
                f"| {float(r['delta_pstr_mj_per_call_median']):.2f} "
                f"| {float(r['psvr_mj_per_call_median']):.2f} "
                f"| {float(r['gpu_avg_watts_min']):.4f} to {float(r['gpu_avg_watts_max']):.4f} |"
            )

    # Table 5: Live 16c ANE Dual-Loop Accuracy Rescue (L1, L21 Pass-1/Pass-2, no-BOS, L10, L21.o_proj)
    t5 = [
        "| Layer | Regime | Arm | Target | ANE/CPU | Weight SQNR (dB) | Output SQNR (dB) | RMSE vs `W` | RMSE vs `W_hat` | Q15 Res / Combined |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    t5_keys = [
        ("L1.down_proj", "pass1_290tok", "fp16", 0),
        ("L1.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass1_290tok", "unrot_s63_g64_tier1_held", 0),
        ("L1.down_proj", "pass1_290tok", "h64_d64_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass1_290tok", "ih4_tier2_published", 0),
        ("L1.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps_peel3", 0),
        ("L1.down_proj", "pass1_290tok", "h64_d64_lut4_g64_out_ps_peel3", 0),
        ("L1.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0),
        ("L1.down_proj", "pass1_290tok", "ih4_tier2_published_peel3", 0),
        ("L1.down_proj", "pass1_no_bos_285tok", "unrot_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass1_no_bos_285tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass1_no_bos_285tok", "h512_d512_lut4_g64_out_ps_peel3", 0),
        ("L1.down_proj", "pass1_no_bos_285tok", "ih4_tier2_published_peel3", 0),
        ("L1.down_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L1.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0),
        ("L1.down_proj", "pass2_290tok", "ih4_tier2_published_peel3", 0),
        ("L21.down_proj", "pass1_290tok", "fp16", 0),
        ("L21.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps", 0),
        ("L21.down_proj", "pass1_290tok", "unrot_s63_g64_tier1_held", 0),
        ("L21.down_proj", "pass1_290tok", "h64_d64_lut4_g64_out_ps", 0),
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L21.down_proj", "pass1_290tok", "ih4_tier2_published", 0),
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0),
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0),
        ("L21.down_proj", "pass1_290tok", "ih4_tier2_published_peel4", 0),
        ("L21.down_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0),
        ("L21.down_proj", "pass2_290tok", "h64_d64_lut4_g64_out_ps", 0),
        ("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0),
        ("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0),
        ("L21.down_proj", "pass2_290tok", "ih4_tier2_published", 0),
        ("L21.down_proj", "pass2_290tok", "ih4_tier2_published_peel4", 0),
        ("L10.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps", 0),
        ("L10.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L10.down_proj", "pass1_290tok", "ih4_tier2_published", 0),
        ("L21.o_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0),
        ("L21.o_proj", "pass2_290tok", "h64_d64_lut4_g64_out_ps", 0),
        ("L21.o_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0),
        ("L21.o_proj", "pass2_290tok", "ih4_tier2_published", 0),
    ]
    for k in t5_keys:
        r = acc_map[k]
        t5.append(
            f"| `{r['layer']}` | `{r['regime']}` | `{r['arm']}` | `{r['exec_target']}` "
            f"| `{int(r['ane_ops'])}/{int(r['cpu_ops'])}` | {float(r['w_sqnr_db']):.2f} | {float(r['out_sqnr_db']):.2f} "
            f"| {float(r['rmse_vs_orig_w']):.3e} | {float(r['rmse_vs_w_hat']):.3e} "
            f"| {float(r['q15_bound_res_2p']):,.1f} / {float(r['q15_bound_combined_2p']):,.1f} |"
        )

    # Table 6: Certified Astra 2^p Gain Sweep on L21.down_proj (Pass-1, Pass-2, small_bulk_0p01)
    t6 = [
        "| Regime | Arm | `p` | Max Pre-Unscale | Q15 Res / Combined | V022 EZ Prods/Tok | RMSE vs `W` | RMSE vs `W_hat` | Emul Q15.16 SQNR (dB) | Overflows |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    t6_keys = [
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0),
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 1),
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 2),
        ("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 3),
        ("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0),
        ("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 1),
        ("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 2),
        ("L21.down_proj", "small_bulk_0p01", "fp16", 0),
        ("L21.down_proj", "small_bulk_0p01", "fp16", 4),
        ("L21.down_proj", "small_bulk_0p01", "fp16", 10),
        ("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 0),
        ("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 4),
        ("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 10),
        ("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 0),
        ("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 4),
        ("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 10),
        ("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 0),
        ("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 4),
        ("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 10),
    ]
    for k in t6_keys:
        r = acc_map[k]
        t6.append(
            f"| `{r['regime']}` | `{r['arm']}` | {int(r['p_gain'])} | {float(r['max_ane_pre_unscale']):.3f} "
            f"| {float(r['q15_bound_res_2p']):,.1f} / {float(r['q15_bound_combined_2p']):,.1f} | {float(r['v022_ez_prods_per_tok']):,.1f} "
            f"| {float(r['rmse_vs_orig_w']):.3e} | {float(r['rmse_vs_w_hat']):.3e} "
            f"| {float(r['q15_16_emul_sqnr_db']):.2f} | {int(r['q15_16_emul_overflows'])} |"
        )

    # Table 7: 5-round interleaved in-graph Peel2 & Peel4 ANE timing on L21.down_proj
    t7 = [
        "| `S` | Graph | ANE/CPU Ops | Weight (MiB) | Median p50 (us) | Median p95 (us) | ANE0 DCS (MiB) | Peel Overhead |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s_dim in (1, 64):
        sb = pt[f"S{s_dim}"]
        b0, b2, b4 = sb["h512_no_peel"], sb["h512_ingraph_peel2"], sb["h512_ingraph_peel4"]
        t7.append(
            f"| {s_dim} | `h512_no_peel` | `{int(b0['ane_ops'])}/{int(b0['cpu_ops'])}` | {float(b0['weight_mib']):.4f} "
            f"| {float(b0['p50_us_median']):.2f} | {float(b0['p95_us_median']):.2f} | {float(b0['ane0_dcs_rd_mib_median']):.3f} | baseline |"
        )
        t7.append(
            f"| {s_dim} | `h512_ingraph_peel2` | `{int(b2['ane_ops'])}/{int(b2['cpu_ops'])}` | {float(b2['weight_mib']):.4f} "
            f"| {float(b2['p50_us_median']):.2f} | {float(b2['p95_us_median']):.2f} | {float(b2['ane0_dcs_rd_mib_median']):.3f} "
            f"| `+{float(sb['peel2_overhead_us']):.2f} us`, `+{float(sb['peel2_overhead_dcs_mib']):.3f} MiB` |"
        )
        t7.append(
            f"| {s_dim} | `h512_ingraph_peel4` | `{int(b4['ane_ops'])}/{int(b4['cpu_ops'])}` | {float(b4['weight_mib']):.4f} "
            f"| {float(b4['p50_us_median']):.2f} | {float(b4['p95_us_median']):.2f} | {float(b4['ane0_dcs_rd_mib_median']):.3f} "
            f"| `+{float(sb['peel4_overhead_us']):.2f} us`, `+{float(sb['peel4_overhead_dcs_mib']):.3f} MiB` |"
        )

    lines = [
        "# Nanbeige4.3-3B Dual-Loop 4-Bit Native ANE Study with Kronecker H_512",
        "",
        f"This study measures native 4-bit lookup-table (`constexpr_lut_to_dense`) and Kronecker Hadamard (`H_512 = H_8 x H_64`) execution for `{summary['upstream_repo']}` (`{int(summary['total_params']):,}` parameters, `22` physical layers looped twice to `44` effective layers, Apache-2.0) on an Apple M1 Max 16-core Neural Engine (ANE H13).",
        "",
        f"It pairs on the exact pinned model (`{summary['upstream_revision'][:12]}...`), published IH-4 checkpoint (`{summary['ih4_model_sha256'][:12]}...`), and `289`-scored-token chat dialogue (`{summary['dialogue_ids_sha256'][:12]}...`) with the M1 Max Metal IH-4 study in open PR #226.",
        "",
        "Kernel engineers and hardware researchers can use these live measurements to study dual-loop Q15.16 bounds, non-BOS outlier persistence, shared-weight channel switching, ANE compiler placement rules, and power-of-2 lookup-table scaling. The offline verifier checks that the committed numbers agree with each other. It does not rerun the hardware or the model.",
        "",
        "## Plain-Language Summary of Key Findings",
        "",
        f"- **BOS-only peeling fails on Nanbeige (`{int(dl['no_bos_q15_crossings'])}/154` non-BOS crossings remain):** Across `154` W4 matrices, `{tot_cross_a24}/154` cross `32,767` at `A = 24`, `{tot_cross_a160}/154` at `A = 160`, `{int(dl['pass1_q15_crossings'])}/154` in Pass 1, `{int(dl['pass2_q15_crossings'])}/154` in Pass 2, and `{int(dl['union_real_q15_crossings'])}/154` in union. Excluding position 0 or all `{int(dl['bos_token_count'])}` BOS tokens (`{bos_pos_str}`) still leaves `{int(dl['no_bos_q15_crossings'])}/154` crossings.",
        f"- **`L1.down_proj` non-BOS triple-sink:** `L1.down_proj` peaks at `{float(l1_dl['pass1']['all_act_max']):,.0f}` in Pass 1 (`{float(l1_dl['pass1']['no_bos_act_max']):,.0f}` without BOS) and `{float(l1_dl['pass2']['all_act_max']):.0f}` in Pass 2 on channels `[2493, 4983, 6883]`, collapsing unrotated 4-bit ANE to `{float(l1_p1_un['out_sqnr_db']):.2f} dB` (Pass 1) and `{float(l1_p2_un['out_sqnr_db']):.2f} dB` (Pass 2).",
        f"- **`L21.down_proj` disjoint channel switching:** `L21.down_proj` (highest weight L1 at `{float(qproj['down_proj']['max_f16_l1']):.2f}`) peaks on non-BOS tokens (`<= {float(l21_dl['pass1']['all5bos_output_energy_share_pct']):.2f}%` BOS energy) and switches from `[2184, 280]` in Pass 1 (`{float(l21_dl['pass1']['all_act_max']):,.0f}`) to disjoint `[9914, 3422]` in Pass 2 (`{float(l21_dl['pass2']['all_act_max']):.0f}`).",
        f"- **`2^-5` LUT exponent shift removes the non-finites:** On `L1.down_proj` Pass 1, unit `S63` yields `{int(ovf['unit_lut_shift0']['output_nonfinite_count'])}` non-finite outputs of `{int(ovf['unit_lut_shift0']['output_elements']):,}` (`{int(ovf['unit_lut_shift0']['ane_ops'])}/{int(ovf['unit_lut_shift0']['cpu_ops'])}` ANE/CPU ops). Shifting `S63` by `2^-5` yields `{int(ovf['shifted_lut_2m5']['output_nonfinite_count'])}` (`max = {float(ovf['shifted_lut_2m5']['output_max_abs']):,.0f}`) with the same op count. The run stored only these counts and maxima, so it does not show which numeric limit each element hit.",
        f"- **Width-safe `H_512` (`S <= 16,384`) and `QKV` fusion:** Packing `64 * b_blk` into `H` keeps every dim under ANE's `16,384` width limit at `S = {int(kron['seq_len'])}` (`{int(kron['ane_ops'])}/{int(kron['cpu_ops'])}` ops, `max_err = {float(kron['max_abs_err_vs_fp64_h512']):.6f}`). Standalone `k_proj` (`1024x3072`) falls back to CPU at `S = 1` (`0/12`), whereas fused `qkv_fused` (`8192x3072`) runs `100%` on ANE (`12/0`, `{float(kvp['fused_qkv_8192x3072_s1']['h512_d512_lut4_g64_out_ps']['p50_us']):.1f} us`).",
        f"- **Live ANE accuracy rescue (`Peel3` and union `Peel4`):** Pure `H_512` lifts `L1.down_proj` Pass 1 to `{float(l1_p1_h512['out_sqnr_db']):.2f} dB` (`+{float(l1_p1_h512['out_sqnr_db']) - float(l1_p1_h64['out_sqnr_db']):.2f} dB` over `H_64`), and in-graph `Peel3` (`18/0`, `18 KiB`) hits `{float(l1_p1_h512p['out_sqnr_db']):.2f} dB` (`{float(l1_nb_h512p['out_sqnr_db']):.2f} dB` no-BOS). On `L21.down_proj`, union `Peel4` (`19/0`, `24 KiB`, `+{float(pt['S1']['peel4_overhead_us']):.1f} us`) hits `{float(l21_p1_p4['out_sqnr_db']):.2f}` (Pass 1) and `{float(l21_p2_p4['out_sqnr_db']):.2f} dB` (Pass 2).",
        f"- **Modeled 44-layer linear stream (`220` fused calls/step):** Per-shape ANE sums give `{float(p44['S1']['h512_d512_lut4_g64_out_ps']['modeled_220fused_ms_per_step']):.2f} ms/step` (`{float(p44['S1']['h512_d512_lut4_g64_out_ps']['modeled_rate_per_s']):.2f} steps/s`, `{float(p44['S1']['h512_d512_lut4_g64_out_ps']['speedup_vs_fp16']):.2f}x` vs FP16) at `S = 1` and `{float(p44['S64']['h512_d512_lut4_g64_out_ps']['modeled_220fused_ms_per_step']):.2f} ms/step` (`{float(p44['S64']['h512_d512_lut4_g64_out_ps']['speedup_vs_fp16']):.2f}x`) at `S = 64`, cutting `ANE0 DCS` from `{float(p44['S1']['fp16']['modeled_220fused_dcs_gib']):.2f}` to `{float(p44['S1']['h512_d512_lut4_g64_out_ps']['modeled_220fused_dcs_gib']):.2f} GiB/step`.",
        f"- **Tick-2+ energy on `L21.down_proj` (`63.0` vs `15.8 MiB`):** At `S = 64`, `H_512` beats FP16 on medians (`{float(e64_fp['p50_us_median']) / float(e64_h512['p50_us_median']):.2f}x` speed, `{float(e64_fp['pstr_mj_per_call_median']) / float(e64_h512['pstr_mj_per_call_median']):.2f}x` `PSTR`, `{float(e64_fp['psvr_mj_per_call_median']) / float(e64_h512['psvr_mj_per_call_median']):.2f}x` `PSVR`) while only `lut4_g64_out_ps` separates cleanly across 3 bursts (`H_64` and `H_512` overlap FP16). At `S = 1`, `lut4_g64_out_ps` and `H_64` separate cleanly while `H_512` overlaps FP16 on `PSTR` and `PSVR`.",
        "",
        "## Evidence Split and Execution Boundaries",
        "",
        "This study keeps exact mathematical certificates separate from live hardware measurements:",
        "",
        f"- **Part E (Exact Bounds and References):** Exact `Fraction` binary16 `||w_i||_1` and `Q15.16` bounds (`154` rows, `data/nanbeige43_3b_q15_16_22l_inventory.csv`) on `{summary['upstream_repo']}` (`{summary['upstream_revision'][:12]}...`), real BF16 activations (`PPL = {float(summary['bf16_dialogue_ppl']):.4f}`, RTX `{float(summary['rtx3080_ref_bf16_chunk8_ppl']):.4f}` to `{float(summary['rtx3080_ref_bf16_chunk1_ppl']):.4f}`), `Q15.16` emulation, and FP64 `{summary['ih4_repo']}` (`{float(summary['ih4_payload_gib']):.3f} GiB`).",
        f"- **Part I (Live 16-Core ANE Runs):** Native CoreML iOS 18 `MLProgram` runs on Apple M1 Max (`MacBookPro18,2`, macOS `{macos_ver}`, `64 GiB`, `coremltools {env['coremltools_version']}`, `torch {env['torch_version']}`), verified via `MLComputePlan` (`cpu_ops == 0`), output finiteness scanning (`0` non-finite), `IOReport` `ANE0 DCS` and fabric counters, and `Tick-2+` `AppleSMC` (`PSTR`, `PSVR`, `PHPC`, `PMVR`).",
        "",
        "Every production ANE arm uses output-grouped LUTs (`(M//64, 1, 1, 1, 16, 1)`) shifted by `2^-5` with per-row scales in `mb.mul`, executing with `cpu_ops == 0`. No arm tests an input-axis LUT on a Nanbeige shape.",
        "",
        f"The choice rests on an earlier placement probe of a synthetic `12288x3072` layer with random LUT values, copied unchanged from open PR #220 into `data/hw_caps_lut_topologies.json`. CoreML planned the input-grouped `lut4_g64_in` convolution (LUT shape `(1, 48, 1, 1, 16, 1)`) on CPU (`{int(pr_in['counts']['ANE'])}/{int(pr_in['counts']['CPU'])}` ANE/CPU ops, `{float(pr_in['p50_us']):,.1f} us`) and the output-grouped `lut4_g64_out` on ANE (`{int(pr_out['counts']['ANE'])}/{int(pr_out['counts']['CPU'])}`, `{float(pr_out['p50_us']):,.1f} us`).",
        "",
        "Open PR #221 records the same CPU fallback on small `64x128` tiles with LUT shapes `(64, 2, 1, 1, 16, 1)` and `(1, 2, 1, 1, 16, 1)`. Both are different layers from the ones measured here, so read the fallback as an expectation for Nanbeige shapes, not a result.",
        "",
        "## Part E: Exact 22-Layer Dual-Loop Q15.16 Inventory (`154` Matrices)",
        "",
        f"Every W4 projection across all `22` physical layers (`154` matrices totaling `{int(summary['total_w4_params']):,}` weights, executed twice per forward pass for `308` logical calls) is certified in exact rational arithmetic (`data/nanbeige43_3b_q15_16_22l_inventory.csv`). All `44/44` residual-writing matrices (`o_proj` and `down_proj`) lock onto two residual rows: `{cnt_2279}/44` on row `2279` and `{cnt_2373}/44` on row `2373`.",
        "",
        *t1,
        "",
        "## Part I: ANE Compiler Placement, Bandwidth, and Modeled 44-Layer Sums",
        "",
        f"Live `MLComputePlan` checks confirm that standalone `k_proj` (`1024x3072`) falls back to CPU at `S = 1` (`0/1` FP16, `0/2` `lut4_g64_out_ps`, `0/12` `H_512`) while running `100%` on ANE at `S = 64` (`1/0`, `2/0`, `12/0`). Standalone `q_proj` (`6144x3072`, `{float(kvp['standalone_q_6144x3072_s1']['h512_d512_lut4_g64_out_ps']['p50_us']):.1f} us`) and fused `qkv_fused` (`8192x3072`, `{float(kvp['fused_qkv_8192x3072_s1']['h512_d512_lut4_g64_out_ps']['p50_us']):.1f} us`) both run `100%` on ANE at `S = 1`.",
        "",
        "All `40` live fused-shape bandwidth runs (`4` ANE-native shapes covering `100%` of the `154` W4 matrices x `S in {1, 64}` x `5` native ANE arms in `data/nanbeige43_3b_ane_shape_bandwidth.csv`) execute with `0` CPU ops and `0` non-finite outputs. Tables 2 and 3 use a single pass per configuration in fixed arm order.",
        "",
        f"Factoring per-row scales out of the LUT table into `mb.mul` removes the ANE LUT-reload bottleneck across all four shapes while matching `lut4_per_row` up to binary16 LUT rounding (`<= 4.9e-4` relative on table entries). Factoring `H_512 = H_8 x H_64 + D_512` uses `{kron_w_kib:.3f} KiB` of Hadamard weights plus a `{d512_tile_kib:.1f} KiB` `D_512` tile for `K = 10,752`.",
        "",
        f"Both `gate_up_proj` (`10752x3072`) and `down_proj` (`3072x10752`) occupy `63.0 MiB` in FP16 (above the M1 Max `48 MiB` SLC) vs `15.8 MiB` in 4-bit native ANE. At `S = 64` on `down_proj`, FP16 reads `{float(bw_map[('down_proj', 64, 'fp16')]['ane0_dcs_rd_mib']):.2f} MiB` from DRAM (`{float(bw_map[('down_proj', 64, 'fp16')]['ane0_fabric_rd_mib']):.2f} MiB` fabric), while `H_512` reads `{float(bw_map[('down_proj', 64, 'h512_d512_lut4_g64_out_ps')]['ane0_dcs_rd_mib']):.2f} MiB` from DRAM (`{float(bw_map[('down_proj', 64, 'h512_d512_lut4_g64_out_ps')]['ane0_fabric_rd_mib']):.2f} MiB` fabric, a `{float(bw_map[('down_proj', 64, 'h512_d512_lut4_g64_out_ps')]['ane0_fabric_rd_mib']) - float(bw_map[('down_proj', 64, 'h512_d512_lut4_g64_out_ps')]['ane0_dcs_rd_mib']):.2f} MiB` fabric-minus-DCS gap consistent with SLC buffering, inferred from counters).",
        "",
        *t2,
        "",
        "Table 3 sums per-shape ANE latencies and `ANE0 DCS` reads across all `220` fused W4 calls per modeled projection-stream step (`44` `qkv_fused`, `44` `o_proj`, `88` `gate_up_proj`, `44` `down_proj`, covering `308` logical calls across both loops). Attention, KV cache, untied W8 embeddings and `lm_head`, RMSNorm, and SwiGLU are excluded, so these numbers bound the linear stream only.",
        "",
        *t3,
        "",
        "## Part I: Fail-Closed Tick-2+ Energy on Real `L21.down_proj`",
        "",
        "All `30` accepted randomized bursts (`3` rounds per arm at `S = 1` and `S = 64` in `data/nanbeige43_3b_ane_down_proj_energy_bursts.csv` and `data/nanbeige43_3b_ane_down_proj_energy.csv`) ran with `0` CPU ops and `0` non-finite outputs.",
        "",
        "Each burst was retried up to `48` times until it passed every acceptance filter:",
        "",
        "- valid SMC telemetry with at least `2` samples, at least `2` ticks and `0` rejected reads",
        "- `0 < GPU < 1.5 W`, `0 < PSVR < 17 W` and `PSTR > PSVR`",
        "- `p50 < 2,200 us` at `S = 1` or `p50 < 2,800 us` at `S = 64`",
        "- `p95 < 5,000 us`",
        "",
        f"The latency and `PSVR` filters act on quantities this section reports, so slow or high-power bursts were excluded by design and the medians below could be low. Accepted bursts peak at `p50 = {s1_p50_max:,.0f} us` (`S = 1`), `p50 = {s64_p50_max:,.0f} us` (`S = 64`), `p95 = {max(float(b['p95_us']) for b in bu_rows):,.0f} us` and `PSVR = {max(float(b['smc_psvr_w']) for b in bu_rows):.2f} W`.",
        "",
        reject_note,
        "",
        f"Quiet idle SMC telemetry measured `PSTR = {float(idle['smc_pstr_w']):.2f} W`, `PSVR = {float(idle['smc_psvr_w']):.2f} W`, and `PHPC+PMVR = {float(idle['smc_rail_sum_phpc_pmvr_w']):.2f} W` across `{int(idle['smc_valid_samples'])}` samples (`{int(idle['smc_ticks_seen'])}` ticks, `{int(idle['smc_rejected_reads'])}` rejected reads).",
        "",
        f"Because the uncalibrated `PHPC+PMVR` rail sum exceeds system-total `PSTR` on `{rail_sum_gt_pstr[0]}/{rail_sum_gt_pstr[1]}` bursts, Table 4 reports `PSTR` and `PSVR` directly (with `PHPC+PMVR` retained in the CSVs as a rail sum only).",
        "",
        *t4,
        "",
        f"At `S = 1`, `lut4_g64_out_ps` (`{float(e1_fp['p50_us_median']) / float(e1_ps['p50_us_median']):.2f}x` speed, `{float(e1_fp['pstr_mj_per_call_median']) / float(e1_ps['pstr_mj_per_call_median']):.2f}x` lower `PSTR`, `{float(e1_fp['psvr_mj_per_call_median']) / float(e1_ps['psvr_mj_per_call_median']):.2f}x` lower `PSVR`) and `H_64` (`{float(e1_fp['p50_us_median']) / float(e1_h64['p50_us_median']):.2f}x` speed, `{float(e1_fp['pstr_mj_per_call_median']) / float(e1_h64['pstr_mj_per_call_median']):.2f}x` lower `PSTR`, `{float(e1_fp['psvr_mj_per_call_median']) / float(e1_h64['psvr_mj_per_call_median']):.2f}x` lower `PSVR`) separate cleanly below FP16 across all 3 bursts.",
        "",
        f"On `S = 1`, `h512_d512_lut4_g64_out_ps` beats FP16 on median speed (`{float(e1_fp['p50_us_median']) / float(e1_h512['p50_us_median']):.2f}x`) and median `PSVR` (`{float(e1_fp['psvr_mj_per_call_median']) / float(e1_h512['psvr_mj_per_call_median']):.2f}x`), while its 3-burst `PSTR` (`{s1_h512_pstrs[0]:.2f}` to `{s1_h512_pstrs[-1]:.2f} mJ`) and `PSVR` (`{s1_h512_psvrs[0]:.2f}` to `{s1_h512_psvrs[-1]:.2f} mJ`) both overlap FP16 (`{s1_fp_pstrs[0]:.2f}` to `{s1_fp_pstrs[-1]:.2f} mJ` `PSTR`, `{s1_fp_psvrs[0]:.2f}` to `{s1_fp_psvrs[-1]:.2f} mJ` `PSVR`).",
        "",
        f"At `S = 64`, all three factored W4 arms beat FP16 on medians (`lut4_g64_out_ps` `{float(e64_fp['p50_us_median']) / float(e64_ps['p50_us_median']):.2f}x` speed / `{float(e64_fp['pstr_mj_per_call_median']) / float(e64_ps['pstr_mj_per_call_median']):.2f}x` `PSTR`, `H_64` `{float(e64_fp['p50_us_median']) / float(e64_h64['p50_us_median']):.2f}x` / `{float(e64_fp['pstr_mj_per_call_median']) / float(e64_h64['pstr_mj_per_call_median']):.2f}x`, `H_512` `{float(e64_fp['p50_us_median']) / float(e64_h512['p50_us_median']):.2f}x` / `{float(e64_fp['pstr_mj_per_call_median']) / float(e64_h512['pstr_mj_per_call_median']):.2f}x` / `{float(e64_fp['psvr_mj_per_call_median']) / float(e64_h512['psvr_mj_per_call_median']):.2f}x` `PSVR`).",
        "",
        f"Across the 3 `S = 64` bursts, only `lut4_g64_out_ps` (`{s64_ps_pstrs[0]:.2f}` to `{s64_ps_pstrs[-1]:.2f} mJ` `PSTR`, `{s64_ps_psvrs[0]:.2f}` to `{s64_ps_psvrs[-1]:.2f} mJ` `PSVR`) separates cleanly below FP16 (`{s64_fp_pstrs[0]:.2f}` to `{s64_fp_pstrs[-1]:.2f} mJ`, `{s64_fp_psvrs[0]:.2f}` to `{s64_fp_psvrs[-1]:.2f} mJ`). Both `H_64` (`{s64_h64_pstrs[0]:.2f}` to `{s64_h64_pstrs[-1]:.2f} mJ`, `{s64_h64_psvrs[0]:.2f}` to `{s64_h64_psvrs[-1]:.2f} mJ`) and `H_512` (`{s64_h512_pstrs[0]:.2f}` to `{s64_h512_pstrs[-1]:.2f} mJ`, `{s64_h512_psvrs[0]:.2f}` to `{s64_h512_psvrs[-1]:.2f} mJ`) overlap FP16.",
        "",
        "## Part I + Part E: Dual-Loop Rescue, Non-BOS Persistence, and In-Graph Peel",
        "",
        f"Table 5 compares live 16-core ANE outputs against FP64 original-weight outputs (`data/nanbeige43_3b_ane_accuracy_and_2p.csv`, `72` rows total). Casting upstream BF16 weights to binary16 yields `{float(l21_p1_fp['w_sqnr_db']):.2f} dB` weight SQNR on `L21.down_proj`. Every `_peel2`, `_peel3`, and `_peel4` arm executes both branches inside the ANE MIL graph (`9/0` to `19/0` ops, zero host FP64 addition).",
        "",
        *t5,
        "",
        f"On `L1.down_proj`, pure `H_512 + D_512` lifts Pass 1 by `+{float(l1_p1_h512['out_sqnr_db']) - float(l1_p1_un['out_sqnr_db']):.2f} dB` over unrotated (`+{float(l1_p1_h512['out_sqnr_db']) - float(l1_p1_h64['out_sqnr_db']):.2f} dB` over `H_64`). Adding in-graph `Peel3` (`[2493, 4983, 6883]`, `18 KiB`) reaches `{float(l1_p1_h512p['out_sqnr_db']):.2f} dB`, trailing equal-footing `IH-4 + Peel3` (`{float(l1_p1_ih4p['out_sqnr_db']):.2f} dB`) by `{float(l1_p1_ih4p['out_sqnr_db']) - float(l1_p1_h512p['out_sqnr_db']):.2f} dB`.",
        "",
        f"Removing all 5 BOS tokens (`pass1_no_bos_285tok`) still collapses unrotated ANE on `L1.down_proj` to `{float(l1_nb_un['out_sqnr_db']):.2f} dB`, while `H_512 + Peel3` reaches `{float(l1_nb_h512p['out_sqnr_db']):.2f} dB` and brings combined Q15.16 below `32,767` (`{float(l1_nb_h512p['q15_bound_combined_2p']):,.1f}`). With BOS included, residual Q15.16 is certified (`{float(l1_p1_h512p['q15_bound_res_2p']):,.1f}`), while the 3 peeled columns (`{float(l1_p1_h512p['peel_row_abs_max']):,.0f}`) push combined Q15.16 to `{float(l1_p1_h512p['q15_bound_combined_2p']):,.1f}`.",
        "",
        f"On `L21.down_proj`, pure `H_512` lifts Pass 1 from `{float(l21_p1_un['out_sqnr_db']):.2f}` (`{float(l21_p1_t1['out_sqnr_db']):.2f} dB` Tier-1 held) to `{float(l21_p1_h512['out_sqnr_db']):.2f} dB`, trailing `IH-4` (`{float(l21_p1_ih4['out_sqnr_db']):.2f} dB`) by `{float(l21_p1_ih4['out_sqnr_db']) - float(l21_p1_h512['out_sqnr_db']):.2f} dB`. Because Pass 1 and Pass 2 spike on disjoint non-BOS channels (`[2184, 280]` vs `[9914, 3422]`), Pass-1 `Peel2` adds `{float(l21_p2_p2['out_sqnr_db']) - float(l21_p2_h512['out_sqnr_db']):.2f} dB` on Pass 2, whereas union `Peel4` (`24 KiB`) reaches `{float(l21_p1_p4['out_sqnr_db']):.2f}` (Pass 1) and `{float(l21_p2_p4['out_sqnr_db']):.2f} dB` (Pass 2).",
        "",
        f"On zone representatives, `IH-4` leads pure `H_512` by `{float(l10_ih4['out_sqnr_db']) - float(l10_h512['out_sqnr_db']):.2f} dB` on `L10.down_proj` and `{float(l21o_ih4['out_sqnr_db']) - float(l21o_h512['out_sqnr_db']):.2f} dB` on `L21.o_proj`, where `H_512` beats `H_64` by `+{float(l21o_h512['out_sqnr_db']) - float(l21o_h64['out_sqnr_db']):.2f} dB`.",
        "",
        f"Table 6 reports residual and combined Q15.16 bounds for `2^p` scaling on `L21.down_proj`. On Pass 1 (`Peel4`), combined certification holds at `p = 0` (`{float(l21_p1_p4['q15_bound_combined_2p']):,.1f} < 32,767`, `0` overflows). At `p = 3`, the final ANE output before unscaling reaches `{float(l21_p1_p4_g3['max_ane_pre_unscale']):,.1f}` (`0` non-finite), while Q15.16 emulation overflows (`{int(l21_p1_p4_g3['q15_16_emul_overflows'])}` overflows). That maximum is taken after the residual and peel branches are added. Peaks inside each convolution were not recorded.",
        "",
        f"On Pass 2 (`Peel4`), combined certification holds through `p = 1` on the fixed seed `20261227` (`{float(l21_p2_p4_g1['q15_bound_combined_2p']):,.1f} < 32,767`, `0` overflows) and fails at `p = 2` (`{float(l21_p2_p4_g2['q15_bound_combined_2p']):,.1f}`). This study has no run with another diagonal seed, so whether `p = 1` holds more widely is unknown.",
        "",
        f"On `small_bulk_0p01` (`0.01x` peeled `L21` Pass-1 activations), `p = 0` to `10` cuts live ANE error vs `W_hat` by `{float(sb_fp0['rmse_vs_w_hat']) / float(sb_fp10['rmse_vs_w_hat']):.1f}x` (`fp16`), `{float(sb_un0['rmse_vs_w_hat']) / float(sb_un10['rmse_vs_w_hat']):.1f}x` (`unrot`), `{float(sb_h640['rmse_vs_w_hat']) / float(sb_h6410['rmse_vs_w_hat']):.1f}x` (`H_64`), and `{float(sb_h5120['rmse_vs_w_hat']) / float(sb_h51210['rmse_vs_w_hat']):.1f}x` (`H_512`), cutting `{min(sb_ez_cuts):.1f}%` to `{max(sb_ez_cuts):.1f}%` of V022 early-zero products.",
        "",
        f"At `p = 4` on `small_bulk_0p01`, unrotated already crosses Q15.16 (`{float(sb_un4['q15_bound_combined_2p']):,.1f} > 32,767`), while `H_64` (`{float(sb_h644['q15_bound_combined_2p']):,.1f}`) and `H_512` (`{float(sb_h5124['q15_bound_combined_2p']):,.1f}`) remain certified. Against original `W`, `p = 10` cuts `fp16` RMSE by `{float(sb_fp0['rmse_vs_orig_w']) / float(sb_fp10['rmse_vs_orig_w']):.1f}x` while 4-bit arms shift only modestly because weight quantization dominates.",
        "",
        *t6,
        "",
        f"Table 7 times `h512_no_peel` (`12/0`), `h512_ingraph_peel2` (`17/0`, `12 KiB`), and dual-loop union `h512_ingraph_peel4` (`19/0`, `24 KiB`) across `{int(pt['rounds'])}` interleaved rounds on `L21.down_proj` (`0` CPU ops, `0` non-finite outputs). Union `Peel4` adds `+{float(pt['S1']['peel4_overhead_us']):.2f} us` at `S = 1` and `+{float(pt['S64']['peel4_overhead_us']):.2f} us` at `S = 64`. Differences between `Peel4` and `Peel2` lie within run-to-run ANE dispatch variance.",
        "",
        *t7,
        "",
        "## Build, Reproduce, and Offline Verification",
        "",
        "The native Objective-C++ runner compiles into `../bin/nanbeige43_3b_ane_runner` (keeping zero binaries inside this study directory) and auto-detects `m1max_sense_helper` for live 120 Hz `IOReport` and `Tick-2+` `AppleSMC` telemetry:",
        "",
        "```bash",
        "# Standalone zero-sense build and CPU-only arithmetic self-test",
        "make SENSE_DIR=/nonexistent selftest",
        "",
        "# Live M1 Max telemetry build and self-test (auto-detects m1max_sense_helper)",
        "make selftest",
        "",
        "# Offline verification: SHA256SUMS + 3-mode Python -I parity + 88-case --fault-test",
        "./r4.sh",
        "```",
        "",
        "`r4.sh` checks checksums, derived columns, ranges, orderings, and this README rebuilt from `data/`. It does not show that the measurements are true: a value changed consistently in the CSV, README and manifest still passes.",
        "",
        "Regenerating `data/` needs an M1 Max, Xcode, both pinned model snapshots, and the MIT telemetry helper from the `sense` repository. That helper is not on the `sense` main branch yet, so fetch it by commit. Without it `smc_valid` stays `0` and the energy phase stops with an error.",
        "",
        "```sh",
        "# From this study folder, on macOS",
        'SENSE="$(mktemp -d)/sense"',
        'git clone https://github.com/Moissanite-Labs/sense.git "$SENSE"',
        'git -C "$SENSE" fetch origin c5c3c4639d6ea28b461fd3307322a4520a70c84b',
        'git -C "$SENSE" checkout FETCH_HEAD',
        'make SENSE_DIR="$SENSE/tests/m1max_portals/m1max_sense_helper" build',
        "",
        f"python3 -m pip install coremltools=={env['coremltools_version']} numpy=={env['numpy_version']} torch=={env['torch_version']} safetensors 'tokenizers<1' transformers",
        f"hf download {summary['upstream_repo']} --revision {summary['upstream_revision']}",
        f"hf download {summary['ih4_repo']} --revision 2cbcc0370a14e324f1beb58abc16e58d0d5ba527",
        "python3 src/run_nanbeige43_3b_ane_study.py",
        "```",
        "",
        "Set `TORCH_PYTHON` if `torch` lives in a different interpreter from `coremltools`. The run rewrites every file in `data/` except the copied placement probe. Then rebuild this README with `src/verify_nanbeige43_3b_ane.py --render-readme` and reseal `SHA256SUMS`.",
        "",
        "## Scope and Limitations",
        "",
        "- **Modeled linear sums only:** Table 3 sums measured per-shape ANE latencies across `220` fused W4 calls (`308` logical calls across 2 loops) and excludes attention, KV cache, untied W8 embeddings and `lm_head`, RMSNorm, and SwiGLU. No cross-device ratios are formed against full end-to-end GPU generation.",
        "- **Single-pass shape sweep and single-seed diagonals:** Tables 2 and 3 measure one pass per configuration in fixed arm order. Rotation arms use one fixed random diagonal seed (`20261227`) for `D_64` and `D_512`. Multi-seed variance is not swept here.",
        "- **Single-layer power coverage and retries:** Fail-closed `Tick-2+` power measurements (`30` accepted bursts, `2` post-tick-2 frames per burst, up to `48` retries/burst on battery power, filtered on latency and power as listed above) cover `L21.down_proj` and do not extrapolate whole-model joules per token. Table 7 retains the final retry if a burst exceeds its p95 target.",
        "- **Evaluated dialogue slice:** Activation peaks, non-BOS crossings (`9/154`), and peel channels (`[2493, 4983, 6883]` on `L1.down_proj`, `[2184, 280, 9914, 3422]` on `L21.down_proj`) reflect the pinned `290`-token (`289`-scored-token) Apache-2.0 chat dialogue.",
        "- **Zero committed weights and license:** All upstream BF16 shards and IH-4 tensors are read from local cache during reproduction and deleted from scratch on exit. Only source code, CSV/JSON summaries, and checksums are tracked (Apache-2.0).",
        "",
    ]
    return "\n".join(lines)


def verify_datasets_and_readme(root: Path, checks: list[dict[str, Any]]) -> None:
    data = root / "data"
    inv_p = data / "nanbeige43_3b_q15_16_22l_inventory.csv"
    bw_p = data / "nanbeige43_3b_ane_shape_bandwidth.csv"
    bu_p = data / "nanbeige43_3b_ane_down_proj_energy_bursts.csv"
    ag_p = data / "nanbeige43_3b_ane_down_proj_energy.csv"
    acc_p = data / "nanbeige43_3b_ane_accuracy_and_2p.csv"
    sum_p = data / "nanbeige43_3b_ane_summary.json"
    rd_p = root / "README.md"

    req_files = [inv_p, bw_p, bu_p, ag_p, acc_p, sum_p, rd_p]
    missing = [p.name for p in req_files if not p.is_file()]
    if missing:
        for nm in (
            "part_e_22l_dual_loop_q15_inventory",
            "part_i_shape_bandwidth_40rows",
            "part_i_e_accuracy_and_2p_72rows",
            "summary_json_and_pins",
            "part_i_down_proj_energy_30bursts_10agg",
            "readme_full_canonical_parity",
        ):
            _add(checks, nm, False, f"missing files: {missing}")
        return

    try:
        summary = _loads_json_no_dupes(sum_p.read_text(encoding="utf-8"))
        nonfin_json = _check_json_finite(summary)
    except Exception as exc:
        for nm in (
            "part_e_22l_dual_loop_q15_inventory",
            "part_i_shape_bandwidth_40rows",
            "part_i_e_accuracy_and_2p_72rows",
            "summary_json_and_pins",
            "part_i_down_proj_energy_30bursts_10agg",
            "readme_full_canonical_parity",
        ):
            _add(checks, nm, False, f"summary_json_error: {exc}")
        return

    inv_cols, inv_rows, inv_rag = _read_csv_strict(inv_p)
    bw_cols, bw_rows, bw_rag = _read_csv_strict(bw_p)
    bu_cols, bu_rows, bu_rag = _read_csv_strict(bu_p)
    ag_cols, ag_rows, ag_rag = _read_csv_strict(ag_p)
    acc_cols, acc_rows, acc_rag = _read_csv_strict(acc_p)

    # 1. Exact Part E 22-layer dual-loop Q15.16 inventory (154 rows)
    inv_bad: list[str] = []
    inv_by_proj: dict[str, list[dict[str, Any]]] = {p: [] for p in PROJ_ORDER}
    seen_inv: set[tuple[int, str]] = set()
    w4_params_sum = 0
    cnt_2279 = 0
    cnt_2373 = 0
    inv_l1_wmax = 0.0
    inv_l21_wmax = 0.0
    worst_row_vec: list[tuple[int, str, int]] = []
    try:
        if inv_rag:
            inv_bad.append(f"ragged:{inv_rag[:3]}")
        if inv_cols != EXPECTED_CSV_COLS["inventory"]:
            inv_bad.append("csv_columns")
        if len(inv_rows) != 154:
            inv_bad.append(f"rows={len(inv_rows)}!=154")
        for r in inv_rows:
            li = _exact_int(r["layer"])
            pr = r["proj"]
            if pr not in PROJ_SPECS or not (0 <= li < 22):
                inv_bad.append(f"key:L{li}.{pr}")
                continue
            seen_inv.add((li, pr))
            exp_m, exp_k = PROJ_SPECS[pr]
            rm, ck = _exact_int(r["rows"]), _exact_int(r["cols"])
            if rm != exp_m or ck != exp_k:
                inv_bad.append(f"shape:L{li}.{pr}")
                continue
            w4_params_sum += rm * ck
            wrow = _exact_int(r["worst_row_idx"])
            worst_row_vec.append((li, pr, wrow))
            l1_f = Fraction(_exact_int(r["max_f16_l1_num"]), _exact_int(r["max_f16_l1_den"]))
            rna_f = Fraction(_exact_int(r["rna_drift_num"]), _exact_int(r["rna_drift_den"]))
            l1_v = _finite_float(r["max_f16_l1"])
            s24_v = _finite_float(r["s24_with_rna"])
            s160_v = _finite_float(r["s160_with_rna"])
            c24 = _exact_int(r["crosses_q15_at_a24"])
            c160 = _exact_int(r["crosses_q15_at_a160"])
            p1 = _finite_float(r["pass1_act_max"])
            p2 = _finite_float(r["pass2_act_max"])
            p1_np0 = _finite_float(r["pass1_no_pos0_act_max"])
            p2_np0 = _finite_float(r["pass2_no_pos0_act_max"])
            p1_nb = _finite_float(r["pass1_no_bos_act_max"])
            p2_nb = _finite_float(r["pass2_no_bos_act_max"])
            sp1 = _finite_float(r["s_pass1_with_rna"])
            sp2 = _finite_float(r["s_pass2_with_rna"])
            sreal = _finite_float(r["s_real_max_with_rna"])
            snp0 = _finite_float(r["s_no_pos0_max_with_rna"])
            snb = _finite_float(r["s_no_bos_max_with_rna"])
            creal = _exact_int(r["crosses_q15_at_real"])
            cnp0 = _exact_int(r["crosses_q15_no_pos0"])
            cnb = _exact_int(r["crosses_q15_no_bos"])
            wmax = _finite_float(r["max_abs_weight"])
            ih4_db = _finite_float(r["ih4_manifest_sqnr_db"])

            exp_s24 = l1_f * 24 + rna_f
            exp_s160 = l1_f * 160 + rna_f
            exp_sp1 = float(l1_f) * p1 + float(rna_f)
            exp_sp2 = float(l1_f) * p2 + float(rna_f)
            exp_sreal = max(exp_sp1, exp_sp2)
            exp_snp0 = float(l1_f) * max(p1_np0, p2_np0) + float(rna_f)
            exp_snb = float(l1_f) * max(p1_nb, p2_nb) + float(rna_f)

            if not (
                0 <= wrow < exp_m
                and Fraction(1, 1) < l1_f < Fraction(2000, 1)
                and rna_f == Fraction(exp_k, 1 << 17)
                and abs(round(float(l1_f), 6) - l1_v) <= 1.1e-6
                and abs(round(float(exp_s24), 4) - s24_v) <= 1.1e-4
                and abs(round(float(exp_s160), 4) - s160_v) <= 1.1e-4
                and c24 == int(exp_s24 >= Fraction(32768, 1))
                and c160 == int(exp_s160 >= Fraction(32768, 1))
                and 0.0 < p1_nb <= p1_np0 <= p1 < 20000.0
                and 0.0 < p2_nb <= p2_np0 <= p2 < 20000.0
                and abs(round(exp_sp1, 4) - sp1) <= max(0.05, 1e-4 * exp_sp1)
                and abs(round(exp_sp2, 4) - sp2) <= max(0.05, 1e-4 * exp_sp2)
                and abs(round(exp_sreal, 4) - sreal) <= max(0.05, 1e-4 * exp_sreal)
                and abs(round(exp_snp0, 4) - snp0) <= max(0.05, 1e-4 * exp_snp0)
                and abs(round(exp_snb, 4) - snb) <= max(0.05, 1e-4 * exp_snb)
                and creal == int(sreal >= 32768.0)
                and cnp0 == int(snp0 >= 32768.0)
                and cnb == int(snb >= 32768.0)
                and 0.01 < wmax < 10.0
                and 22.30 <= ih4_db <= 22.40
            ):
                inv_bad.append(f"math:L{li}.{pr}")
            if pr in ("o_proj", "down_proj"):
                if wrow == 2279:
                    cnt_2279 += 1
                elif wrow == 2373:
                    cnt_2373 += 1
                else:
                    inv_bad.append(f"res_row:L{li}.{pr}:{wrow}")
            if li == 1 and pr == "down_proj":
                inv_l1_wmax = wmax
            if li == 21 and pr == "down_proj":
                inv_l21_wmax = wmax
            inv_by_proj[pr].append({
                "layer": li, "l1": l1_v, "s24": s24_v, "s160": s160_v,
                "c24": c24, "c160": c160, "p1": p1, "p2": p2,
                "p1_np0": p1_np0, "p2_np0": p2_np0, "p1_nb": p1_nb, "p2_nb": p2_nb,
                "sp1": sp1, "sp2": sp2, "sreal": sreal,
                "creal": creal, "cnp0": cnp0, "cnb": cnb,
            })

        if len(seen_inv) != 154 or w4_params_sum != 3148873728 or (cnt_2279, cnt_2373) != (33, 11):
            inv_bad.append(f"coverage:{len(seen_inv)}/{w4_params_sum}/{cnt_2279}+{cnt_2373}")
        if hashlib.sha256(json.dumps(worst_row_vec).encode("utf-8")).hexdigest() != EXPECTED_WORST_ROW_VEC_SHA256:
            inv_bad.append("worst_row_idx_vec_sha256")
        if (
            sum(x["c24"] for p in PROJ_ORDER for x in inv_by_proj[p]) != 0
            or sum(x["c160"] for p in PROJ_ORDER for x in inv_by_proj[p]) != 54
            or sum(1 for p in PROJ_ORDER for x in inv_by_proj[p] if x["sp1"] >= 32768.0) != 5
            or sum(1 for p in PROJ_ORDER for x in inv_by_proj[p] if x["sp2"] >= 32768.0) != 8
            or sum(x["creal"] for p in PROJ_ORDER for x in inv_by_proj[p]) != 9
            or sum(x["cnp0"] for p in PROJ_ORDER for x in inv_by_proj[p]) != 9
            or sum(x["cnb"] for p in PROJ_ORDER for x in inv_by_proj[p]) != 9
        ):
            inv_bad.append("crossing_counts")
    except Exception as exc:
        inv_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_e_22l_dual_loop_q15_inventory",
        len(inv_bad) == 0,
        f"rows={len(inv_rows)}, w4_params={w4_params_sum}, res_lock={cnt_2279}/{cnt_2373}, bad={inv_bad[:5]}",
    )

    # 2. Live 16c ANE fused-shape bandwidth (40 rows) + 44-effective-layer modeled stream sums
    bw_bad: list[str] = []
    bw_map: dict[tuple[str, int, str], dict[str, str]] = {}
    proj44_recomp: dict[str, dict[str, dict[str, float]]] = {}
    try:
        if bw_rag:
            bw_bad.append(f"ragged:{bw_rag[:3]}")
        if bw_cols != EXPECTED_CSV_COLS["bandwidth"]:
            bw_bad.append("csv_columns")
        if len(bw_rows) != 40:
            bw_bad.append(f"rows={len(bw_rows)}!=40")
        sh_spec = {s: (m, k, p_cnt, e_cnt) for s, m, k, p_cnt, e_cnt in BW_SHAPES}
        for r in bw_rows:
            sh = r["shape_name"]
            sv = _exact_int(r["seq_len"])
            arm = r["arm"]
            if sh not in sh_spec or sv not in (1, 64) or arm not in BW_ARMS:
                bw_bad.append(f"key:{sh}/S{sv}/{arm}")
                continue
            bw_map[(sh, sv, arm)] = r
            exp_m, exp_k, exp_p, exp_e = sh_spec[sh]
            ao = _exact_int(r["ane_ops"])
            co = _exact_int(r["cpu_ops"])
            onf = _exact_int(r["output_nonfinite_count"])
            omx = _finite_float(r["output_max_abs"])
            p50 = _finite_float(r["p50_us"])
            p95 = _finite_float(r["p95_us"])
            wmib = _finite_float(r["weight_mib"])
            dcs = _finite_float(r["ane0_dcs_rd_mib"])
            fab = _finite_float(r["ane0_fabric_rd_mib"])
            egbs = _finite_float(r["eff_weight_gbs"])
            dgbs = _finite_float(r["dcs_rd_gbs"])
            wbytes = _expected_weight_bytes(arm, exp_m, exp_k)
            exp_wmib = round(float(wbytes) / (1024.0 ** 2), 3)
            exp_egbs = (float(wbytes) / 1e9) / (p50 / 1e6)
            exp_dgbs = (dcs * 1024.0 * 1024.0 / 1e9) / (p50 / 1e6)
            if not (
                _exact_int(r["rows"]) == exp_m
                and _exact_int(r["cols"]) == exp_k
                and _exact_int(r["physical_matrices_22l"]) == exp_p
                and _exact_int(r["effective_calls_44l"]) == exp_e
                and ao == ARM_ANE_OPS[arm]
                and co == 0
                and onf == 0
                and 0.5 < omx < 65504.0
                and 100.0 < p50 <= p95 < 6000.0
                and abs(wmib - exp_wmib) <= 0.002
                and dcs >= 0.99 * wmib
                and fab >= dcs - 0.01
                and abs(egbs - exp_egbs) <= 0.05
                and abs(dgbs - exp_dgbs) <= 0.05
            ):
                bw_bad.append(f"row:{sh}/S{sv}/{arm}")

        if len(bw_map) != 40:
            bw_bad.append(f"unique={len(bw_map)}!=40")
        else:
            for sv in (1, 64):
                s_map: dict[str, dict[str, float]] = {}
                for sh, _, _, _, _ in BW_SHAPES:
                    fp = bw_map[(sh, sv, "fp16")]
                    fp_p50 = _finite_float(fp["p50_us"])
                    fp_dcs = _finite_float(fp["ane0_dcs_rd_mib"])
                    for arm in BW_ARMS:
                        r = bw_map[(sh, sv, arm)]
                        sp = _finite_float(r["speedup_vs_fp16"])
                        dc = _finite_float(r["dcs_cut_vs_fp16"])
                        if abs(sp - fp_p50 / _finite_float(r["p50_us"])) > 0.002:
                            bw_bad.append(f"speedup:{sh}/S{sv}/{arm}")
                        if abs(dc - fp_dcs / _finite_float(r["ane0_dcs_rd_mib"])) > 0.003:
                            bw_bad.append(f"dcscut:{sh}/S{sv}/{arm}")
                    if not (
                        _finite_float(bw_map[(sh, sv, "lut4_per_row")]["speedup_vs_fp16"]) < 1.0
                        and _finite_float(bw_map[(sh, sv, "lut4_g64_out_ps")]["speedup_vs_fp16"]) > 1.35
                        and _finite_float(bw_map[(sh, sv, "lut4_g64_out_ps")]["dcs_cut_vs_fp16"]) > 3.90
                        and _finite_float(bw_map[(sh, sv, "h512_d512_lut4_g64_out_ps")]["speedup_vs_fp16"]) > 1.2
                        and _finite_float(bw_map[(sh, sv, "h512_d512_lut4_g64_out_ps")]["dcs_cut_vs_fp16"]) > 3.90
                    ):
                        bw_bad.append(f"cliff_inv:{sh}/S{sv}")
                for arm in BW_ARMS:
                    tot_ms = sum(_finite_float(bw_map[(sh, sv, arm)]["p50_us"]) * ec for sh, _, _, _, ec in BW_SHAPES) / 1000.0
                    tot_dcs = sum(_finite_float(bw_map[(sh, sv, arm)]["ane0_dcs_rd_mib"]) * ec for sh, _, _, _, ec in BW_SHAPES) / 1024.0
                    tot_fab = sum(_finite_float(bw_map[(sh, sv, arm)]["ane0_fabric_rd_mib"]) * ec for sh, _, _, _, ec in BW_SHAPES) / 1024.0
                    uniq_w = sum(_finite_float(bw_map[(sh, sv, arm)]["weight_mib"]) * pc for sh, _, _, pc, _ in BW_SHAPES) / 1024.0
                    strm_w = sum(_finite_float(bw_map[(sh, sv, arm)]["weight_mib"]) * ec for sh, _, _, _, ec in BW_SHAPES) / 1024.0
                    s_map[arm] = {
                        "modeled_220fused_ms_per_step": round(tot_ms, 2),
                        "modeled_rate_per_s": round((float(sv) * 1000.0) / tot_ms, 2),
                        "unique_154w4_weight_gib": round(uniq_w, 4),
                        "modeled_220fused_weight_stream_gib": round(strm_w, 4),
                        "modeled_220fused_dcs_gib": round(tot_dcs, 4),
                        "modeled_220fused_fabric_gib": round(tot_fab, 4),
                    }
                fp_ms = s_map["fp16"]["modeled_220fused_ms_per_step"]
                for arm in BW_ARMS:
                    s_map[arm]["speedup_vs_fp16"] = round(fp_ms / s_map[arm]["modeled_220fused_ms_per_step"], 3)
                proj44_recomp[f"S{sv}"] = s_map
            if not (
                proj44_recomp["S1"]["h512_d512_lut4_g64_out_ps"]["speedup_vs_fp16"] > 2.0
                and proj44_recomp["S64"]["h512_d512_lut4_g64_out_ps"]["speedup_vs_fp16"] > 1.25
                and proj44_recomp["S1"]["lut4_per_row"]["speedup_vs_fp16"] < 1.0
                and _finite_float(bw_map[("down_proj", 64, "h512_d512_lut4_g64_out_ps")]["ane0_fabric_rd_mib"])
                > _finite_float(bw_map[("down_proj", 64, "h512_d512_lut4_g64_out_ps")]["ane0_dcs_rd_mib"]) + 5.0
            ):
                bw_bad.append("proj44_directional_invariants")
    except Exception as exc:
        bw_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_shape_bandwidth_40rows",
        len(bw_bad) == 0,
        f"rows={len(bw_rows)}, bad={bw_bad[:5]}",
    )

    # 3. Live 16c ANE dual-loop accuracy rescue, non-BOS persistence, Peel2/Peel3/Peel4 & 2^p (72 rows)
    acc_bad: list[str] = []
    acc_map: dict[tuple[str, str, str, int], dict[str, str]] = {}
    try:
        if acc_rag:
            acc_bad.append(f"ragged:{acc_rag[:3]}")
        if acc_cols != EXPECTED_CSV_COLS["accuracy"]:
            acc_bad.append("csv_columns")
        if len(acc_rows) != 72:
            acc_bad.append(f"rows={len(acc_rows)}!=72")
        layer_dims = {
            "L1.down_proj": (3072, 10752),
            "L10.down_proj": (3072, 10752),
            "L21.down_proj": (3072, 10752),
            "L21.o_proj": (3072, 6144),
        }
        valid_regs = {"pass1_290tok", "pass1_no_bos_285tok", "pass2_290tok", "small_bulk_0p01"}
        for r in acc_rows:
            ly = r["layer"]
            reg = r["regime"]
            arm = r["arm"]
            pg = _exact_int(r["p_gain"])
            pk = _exact_int(r["peel_k"])
            tgt = r["exec_target"]
            if ly not in layer_dims or reg not in valid_regs or tgt not in ("live_ane", "fp64_ref"):
                acc_bad.append(f"key:{ly}/{reg}/{arm}")
                continue
            acc_map[(ly, reg, arm, pg)] = r
            exp_m, exp_k = layer_dims[ly]
            ao = _exact_int(r["ane_ops"])
            co = _exact_int(r["cpu_ops"])
            onf = _exact_int(r["output_nonfinite_count"])
            mpre = _finite_float(r["max_ane_pre_unscale"])
            xrot = _finite_float(r["x_rot_inf"])
            l1rot = _finite_float(r["l1_rot"])
            peel_mx = _finite_float(r["peel_row_abs_max"])
            q15_res = _finite_float(r["q15_bound_res_2p"])
            q15_cmb = _finite_float(r["q15_bound_combined_2p"])
            ez = _finite_float(r["v022_ez_prods_per_tok"])
            wsq = _finite_float(r["w_sqnr_db"])
            osq = _finite_float(r["out_sqnr_db"])
            ror = _finite_float(r["rmse_vs_orig_w"])
            lor = _finite_float(r["linf_vs_orig_w"])
            rwh = _finite_float(r["rmse_vs_w_hat"])
            lwh = _finite_float(r["linf_vs_w_hat"])
            qsq = _finite_float(r["q15_16_emul_sqnr_db"])
            qov = _exact_int(r["q15_16_emul_overflows"])

            exp_q15_res = float(1 << pg) * l1rot * xrot + float(exp_k) / 131072.0
            exp_q15_cmb = float(1 << pg) * (l1rot * xrot + peel_mx) + float(exp_k) / 131072.0
            q_tol_res = max(0.3, 0.002 * exp_q15_res)
            q_tol_cmb = max(0.3, 0.002 * exp_q15_cmb)

            sig_rms_obs = ror * (10.0 ** (osq / 20.0))
            sig_rms_exp = EXPECTED_SIGNAL_RMS[(ly, reg)]
            sig_rms_ok = abs(sig_rms_obs - sig_rms_exp) <= 0.0025 * sig_rms_exp

            if arm == "fp16":
                wsq_ok = 155.0 <= wsq <= 165.0
            elif arm.startswith("ih4_"):
                wsq_ok = 22.2 <= wsq <= 22.5
            elif arm.startswith("unrot_"):
                wsq_ok = 18.0 <= wsq <= 20.2
            else:
                wsq_ok = 18.5 <= wsq <= 20.3

            exp_pk = 2 if arm.endswith("_peel2") else (3 if arm.endswith("_peel3") else (4 if arm.endswith("_peel4") else 0))
            if exp_pk == 0:
                peel_mx_ok = peel_mx == 0.0
            elif ly == "L1.down_proj" and reg == "pass1_290tok":
                peel_mx_ok = 29000.0 < peel_mx < 32000.0
            elif ly == "L1.down_proj" and reg == "pass1_no_bos_285tok":
                peel_mx_ok = 18000.0 < peel_mx < 22000.0
            elif ly == "L1.down_proj" and reg == "pass2_290tok":
                peel_mx_ok = 1200.0 < peel_mx < 1700.0
            elif ly == "L21.down_proj" and reg == "pass1_290tok":
                peel_mx_ok = 2100.0 < peel_mx < 2700.0
            else:
                peel_mx_ok = 150.0 < peel_mx < 600.0

            is_p3_ovf = (ly == "L21.down_proj" and reg == "pass1_290tok" and arm == "h512_d512_lut4_g64_out_ps_peel4" and pg == 3)
            n_tok = 285 if reg == "pass1_no_bos_285tok" else 290
            cs_scale = math.sqrt(float(exp_m * n_tok)) * 1.001
            exp_tgt = "live_ane" if arm in ACC_ARM_ANE_OPS else ("fp64_ref" if arm in FP64_REF_ARMS else "")
            if tgt != exp_tgt:
                tgt_ok = False
            elif tgt == "live_ane":
                tgt_ok = (
                    arm in ACC_ARM_ANE_OPS
                    and ao == ACC_ARM_ANE_OPS[arm]
                    and co == 0
                    and onf == 0
                    and 0.0 < mpre <= q15_cmb + 1e-1
                    and mpre < 65504.0
                    and 0.0 <= ez <= float(exp_m * exp_k)
                    and 1e-6 <= ror <= lor <= ror * cs_scale + 1e-12
                    and 1e-6 <= rwh <= lwh <= rwh * cs_scale + 1e-12
                    and lwh <= 25.0
                    and ((qov == 2 and 25.0 < qsq < 40.0) if is_p3_ovf else (qov == 0 and 50.0 < qsq <= 100.0))
                )
            else:
                tgt_ok = (
                    arm in FP64_REF_ARMS
                    and ao == 0
                    and co == 0
                    and onf == 0
                    and 0.0 < mpre <= q15_cmb + 1e-1
                    and ez == 0.0
                    and 1e-4 <= ror <= lor <= ror * cs_scale + 1e-12
                    and rwh == 0.0
                    and lwh == 0.0
                    and qsq == 0.0
                    and qov == 0
                )
            if not (
                _exact_int(r["rows"]) == exp_m
                and _exact_int(r["cols"]) == exp_k
                and pk == exp_pk
                and 0 <= pg <= 10
                and xrot > 0.0
                and l1rot > 100.0
                and peel_mx_ok
                and abs(q15_res - exp_q15_res) <= q_tol_res
                and abs(q15_cmb - exp_q15_cmb) <= q_tol_cmb
                and sig_rms_ok
                and wsq_ok
                and osq > 0.5
                and tgt_ok
            ):
                acc_bad.append(f"row:{ly}/{reg}/{arm}/p{pg}")

        if len(acc_map) != 72:
            acc_bad.append(f"unique={len(acc_map)}!=72")
        else:
            # L1.down_proj Pass-1, Pass-1 no-BOS, and Pass-2 ladders
            l1_p1_ladder = [
                _finite_float(acc_map[("L1.down_proj", "pass1_290tok", a, 0)]["out_sqnr_db"])
                for a in (
                    "unrot_lut4_g64_out_ps", "unrot_s63_g64_tier1_held", "h64_d64_lut4_g64_out_ps",
                    "h512_d512_lut4_g64_out_ps", "ih4_tier2_published", "unrot_lut4_g64_out_ps_peel3",
                    "h64_d64_lut4_g64_out_ps_peel3", "h512_d512_lut4_g64_out_ps_peel3", "ih4_tier2_published_peel3",
                )
            ]
            if any(l1_p1_ladder[i + 1] <= l1_p1_ladder[i] for i in range(len(l1_p1_ladder) - 1)):
                acc_bad.append("l1_pass1_ladder")
            if not (
                _finite_float(acc_map[("L1.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]["q15_bound_res_2p"]) < 32767.0
                and _finite_float(acc_map[("L1.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]["q15_bound_combined_2p"]) > 32767.0
                and _finite_float(acc_map[("L1.down_proj", "pass1_no_bos_285tok", "unrot_lut4_g64_out_ps", 0)]["out_sqnr_db"]) < 2.0
                and _finite_float(acc_map[("L1.down_proj", "pass1_no_bos_285tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]["out_sqnr_db"]) > 50.0
                and _finite_float(acc_map[("L1.down_proj", "pass1_no_bos_285tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]["q15_bound_combined_2p"]) < 32767.0
                and _finite_float(acc_map[("L1.down_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0)]["out_sqnr_db"]) < 2.0
                and _finite_float(acc_map[("L1.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]["out_sqnr_db"]) > 37.0
                and _finite_float(acc_map[("L1.down_proj", "pass2_290tok", "ih4_tier2_published_peel3", 0)]["out_sqnr_db"])
                > _finite_float(acc_map[("L1.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel3", 0)]["out_sqnr_db"]) + 1.5
            ):
                acc_bad.append("l1_nobos_and_pass2")

            # L21.down_proj Pass-1 and Pass-2 disjoint channel switching ladders
            l21_p1_un = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "unrot_lut4_g64_out_ps", 0)]["out_sqnr_db"])
            l21_p1_t1 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "unrot_s63_g64_tier1_held", 0)]["out_sqnr_db"])
            l21_p1_h64 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "h64_d64_lut4_g64_out_ps", 0)]["out_sqnr_db"])
            l21_p1_h512 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0)]["out_sqnr_db"])
            l21_p1_ih4 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "ih4_tier2_published", 0)]["out_sqnr_db"])
            l21_p1_p2 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0)]["out_sqnr_db"])
            l21_p1_p4 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0)]["out_sqnr_db"])
            l21_p1_ih4p4 = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "ih4_tier2_published_peel4", 0)]["out_sqnr_db"])
            l21_p2_un = _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "unrot_lut4_g64_out_ps", 0)]["out_sqnr_db"])
            l21_p2_h512 = _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0)]["out_sqnr_db"])
            l21_p2_p2 = _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0)]["out_sqnr_db"])
            l21_p2_p4 = _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", 0)]["out_sqnr_db"])
            l21_p2_ih4 = _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "ih4_tier2_published", 0)]["out_sqnr_db"])
            l21_p2_ih4p4 = _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "ih4_tier2_published_peel4", 0)]["out_sqnr_db"])
            if not (
                l21_p1_un < l21_p1_t1 < l21_p1_h64 < l21_p1_h512 < l21_p1_ih4 < l21_p1_p4 < l21_p1_ih4p4
                and abs(l21_p1_p2 - l21_p1_p4) < 0.1
                and l21_p2_un + 8.0 < l21_p2_h512 <= l21_p2_p2 < l21_p2_h512 + 0.15
                and l21_p2_p4 > l21_p2_h512 + 1.0
                and l21_p2_p4 < l21_p2_ih4 < l21_p2_ih4p4
            ):
                acc_bad.append("l21_disjoint_switching")

            # Zone reps L10.down_proj & L21.o_proj
            if not (
                _finite_float(acc_map[("L10.down_proj", "pass1_290tok", "ih4_tier2_published", 0)]["out_sqnr_db"])
                > _finite_float(acc_map[("L10.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps", 0)]["out_sqnr_db"]) + 1.5
                and _finite_float(acc_map[("L21.o_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0)]["out_sqnr_db"])
                > _finite_float(acc_map[("L21.o_proj", "pass2_290tok", "h64_d64_lut4_g64_out_ps", 0)]["out_sqnr_db"]) + 2.0
                and _finite_float(acc_map[("L21.o_proj", "pass2_290tok", "ih4_tier2_published", 0)]["out_sqnr_db"])
                > _finite_float(acc_map[("L21.o_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps", 0)]["out_sqnr_db"]) + 2.5
            ):
                acc_bad.append("zone_reps_directional")

            # L21 Pass-1 & Pass-2 Peel4 2^p certification boundaries (incl. p=3 live ANE finite vs Q15.16 overflow!)
            p1_rows = {p: acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel4", p)] for p in (0, 1, 2, 3)}
            p2_rows = {p: acc_map[("L21.down_proj", "pass2_290tok", "h512_d512_lut4_g64_out_ps_peel4", p)] for p in (0, 1, 2)}
            if not (
                _finite_float(p1_rows[0]["q15_bound_combined_2p"]) < 32767.0
                and all(_finite_float(p1_rows[p]["q15_bound_combined_2p"]) > 32767.0 for p in (1, 2, 3))
                and 32767.0 < _finite_float(p1_rows[3]["max_ane_pre_unscale"]) < 65504.0
                and _exact_int(p1_rows[3]["q15_16_emul_overflows"]) == 2
                and _finite_float(p1_rows[3]["v022_ez_prods_per_tok"]) < 0.2 * _finite_float(p1_rows[0]["v022_ez_prods_per_tok"])
                and _finite_float(p2_rows[0]["q15_bound_combined_2p"]) < 32767.0
                and _finite_float(p2_rows[1]["q15_bound_combined_2p"]) < 32767.0
                and _finite_float(p2_rows[2]["q15_bound_combined_2p"]) > 32767.0
            ):
                acc_bad.append("l21_peel4_2p_bounds")

            # Triangle-inequality p-invariance of ||(W_hat - W)X||, FP16 W==W_hat parity, 1% 2^p peak scaling & monotonic ez decay
            q_iv: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
            pk_norm: dict[tuple[str, str, str], list[float]] = {}
            ez_by_p: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
            for (ly, reg, arm, pg), r in acc_map.items():
                a = _finite_float(r["rmse_vs_orig_w"])
                b = _finite_float(r["rmse_vs_w_hat"])
                q_iv.setdefault((ly, reg, arm), []).append((abs(a - b), a + b))
                pk_norm.setdefault((ly, reg, arm), []).append(_finite_float(r["max_ane_pre_unscale"]) / float(1 << pg))
                ez_by_p.setdefault((ly, reg, arm), []).append((pg, _finite_float(r["v022_ez_prods_per_tok"])))
                if arm == "fp16" and abs(a - b) > 0.01 * b:
                    acc_bad.append(f"fp16_w_eq_what:{ly}/{reg}/p{pg}")
            for key, iv in q_iv.items():
                if max(x[0] for x in iv) > 1.001 * min(x[1] for x in iv):
                    acc_bad.append(f"quant_err_p_invariance:{key}")
            for key, pks in pk_norm.items():
                if len(pks) > 1 and max(pks) > 1.01 * min(pks):
                    acc_bad.append(f"peak_2p_scaling:{key}")
            for key, ezs in ez_by_p.items():
                if len(ezs) > 1:
                    ezs_s = sorted(ezs)
                    if any(ezs_s[i + 1][1] > ezs_s[i][1] for i in range(len(ezs_s) - 1)):
                        acc_bad.append(f"ez_non_monotonic_p:{key}")

            # small_bulk_0p01 p=0..10 invariants
            for arm in ("fp16", "unrot_lut4_g64_out_ps", "h64_d64_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps"):
                r0 = acc_map[("L21.down_proj", "small_bulk_0p01", arm, 0)]
                r4 = acc_map[("L21.down_proj", "small_bulk_0p01", arm, 4)]
                r10 = acc_map[("L21.down_proj", "small_bulk_0p01", arm, 10)]
                sqnrs = [_finite_float(acc_map[("L21.down_proj", "small_bulk_0p01", arm, p)]["q15_16_emul_sqnr_db"]) for p in (0, 4, 8, 10)]
                if not (
                    _finite_float(r0["rmse_vs_w_hat"]) / _finite_float(r10["rmse_vs_w_hat"]) > 8.0
                    and _finite_float(r10["v022_ez_prods_per_tok"]) < 0.02 * _finite_float(r0["v022_ez_prods_per_tok"])
                    and all(sqnrs[i + 1] >= sqnrs[i] - 1e-9 for i in range(3))
                ):
                    acc_bad.append(f"small_bulk_2p:{arm}")
                orig_ratio = _finite_float(r0["rmse_vs_orig_w"]) / _finite_float(r10["rmse_vs_orig_w"])
                if arm == "fp16":
                    if orig_ratio < 20.0:
                        acc_bad.append("small_bulk_fp16_orig_ratio")
                else:
                    if not (0.95 <= orig_ratio <= 1.25):
                        acc_bad.append(f"small_bulk_w4_orig_ratio:{arm}:{orig_ratio:.3f}")
                    if _finite_float(r10["rmse_vs_orig_w"]) <= 50.0 * _finite_float(r10["rmse_vs_w_hat"]):
                        acc_bad.append(f"small_bulk_w4_dominance:{arm}")
                if arm in ("h64_d64_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps") and _finite_float(r4["q15_bound_combined_2p"]) >= 32767.0:
                    acc_bad.append(f"rot_p4_q15:{arm}")
                if arm in ("fp16", "unrot_lut4_g64_out_ps") and _finite_float(r4["q15_bound_combined_2p"]) <= 32767.0:
                    acc_bad.append(f"unrot_p4_q15:{arm}")

            # Anchor small_bulk_0p01 (0.01x peeled L21 Pass-1) original-weight RMSE against L21 Pass-1 Peel2 and cross-arm W4 ratios
            sb_un10_r = _finite_float(acc_map[("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 10)]["rmse_vs_orig_w"])
            sb_h6410_r = _finite_float(acc_map[("L21.down_proj", "small_bulk_0p01", "h64_d64_lut4_g64_out_ps", 10)]["rmse_vs_orig_w"])
            sb_h51210_r = _finite_float(acc_map[("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 10)]["rmse_vs_orig_w"])
            p1_p2_r = _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0)]["rmse_vs_orig_w"])
            if not (
                0.92 <= (100.0 * sb_h51210_r) / p1_p2_r <= 1.02
                and 0.95 <= sb_h6410_r / sb_h51210_r <= 1.10
                and 10.0 <= sb_un10_r / sb_h51210_r <= 15.0
                and 5.0 < _finite_float(acc_map[("L21.down_proj", "small_bulk_0p01", "unrot_lut4_g64_out_ps", 10)]["out_sqnr_db"]) < 10.0
                and 27.0 < _finite_float(acc_map[("L21.down_proj", "small_bulk_0p01", "h512_d512_lut4_g64_out_ps", 10)]["out_sqnr_db"]) < 31.0
                and 32.0 < _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "h512_d512_lut4_g64_out_ps_peel2", 0)]["out_sqnr_db"]) < 35.0
            ):
                acc_bad.append("small_bulk_orig_w_anchor")
    except Exception as exc:
        acc_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_e_accuracy_and_2p_72rows",
        len(acc_bad) == 0,
        f"rows={len(acc_rows)}, bad={acc_bad[:5]}",
    )

    # 4. Summary JSON, pins, idle SMC, Kronecker S=290 check, L1 overflow fix, QKV fusion, dual-loop & 44L cross-checks
    sum_bad: list[str] = []
    idle_pstr_w = 0.0
    idle_psvr_w = 0.0
    idle_rsum_w = 0.0
    try:
        expected_top_keys = {
            "study", "upstream_repo", "upstream_revision", "source_shard_sha256", "ih4_repo",
            "ih4_model_sha256", "ih4_model_bytes", "ih4_payload_bytes", "ih4_payload_gib",
            "total_params", "num_physical_layers", "num_loops", "num_effective_layers",
            "total_w4_matrices", "total_w4_effective_calls", "total_w4_params",
            "dialogue_ids_sha256", "dialogue_total_tokens", "dialogue_scored_tokens",
            "bf16_dialogue_ppl", "rtx3080_ref_bf16_chunk8_ppl", "rtx3080_ref_bf16_chunk1_ppl",
            "rtx3080_ref_ih4_chunk8_ppl", "lut_exp_shift", "runtime_env", "idle_smc_baseline",
            "kronecker_h8_x_h64_live_ane_check", "l1_prescale_overflow_fix_check",
            "standalone_kv_cpu_fallback_check", "q15_16_inventory_by_proj",
            "dual_loop_outlier_analysis", "l21_ingraph_peel_timing",
            "ane_44l_modeled_projection_stream",
        }
        if set(summary.keys()) - {"energy_burst_rejections"} != expected_top_keys:
            sum_bad.append("unexpected_top_keys")
        if nonfin_json:
            sum_bad.append(f"nonfin:{nonfin_json[:3]}")
        if (
            summary.get("study") != "nanbeige43_3b_apple_m1max_16c_ane_dual_loop"
            or summary.get("upstream_repo") != EXPECTED_UPSTREAM_REPO
            or summary.get("upstream_revision") != EXPECTED_UPSTREAM_REV
            or summary.get("source_shard_sha256") != EXPECTED_SOURCE_SHARDS
            or summary.get("ih4_repo") != EXPECTED_IH4_REPO
            or summary.get("ih4_model_sha256") != EXPECTED_IH4_SHA256
            or _exact_int(summary["ih4_model_bytes"]) != EXPECTED_IH4_MODEL_BYTES
            or _exact_int(summary["ih4_payload_bytes"]) != EXPECTED_IH4_PAYLOAD_BYTES
            or summary.get("dialogue_ids_sha256") != EXPECTED_DIALOGUE_SHA256
            or _exact_int(summary["total_params"]) != 4169800704
            or _exact_int(summary["num_physical_layers"]) != 22
            or _exact_int(summary["num_loops"]) != 2
            or _exact_int(summary["num_effective_layers"]) != 44
            or _exact_int(summary["total_w4_matrices"]) != 154
            or _exact_int(summary["total_w4_effective_calls"]) != 308
            or _exact_int(summary["total_w4_params"]) != 3148873728
            or _exact_int(summary["dialogue_total_tokens"]) != 290
            or _exact_int(summary["dialogue_scored_tokens"]) != 289
            or _exact_int(summary["lut_exp_shift"]) != 5
            or abs(_finite_float(summary["rtx3080_ref_bf16_chunk8_ppl"]) - EXPECTED_RTX_BF16_CHUNK8_PPL) > 1e-4
            or abs(_finite_float(summary["rtx3080_ref_bf16_chunk1_ppl"]) - EXPECTED_RTX_BF16_CHUNK1_PPL) > 1e-4
            or abs(_finite_float(summary["rtx3080_ref_ih4_chunk8_ppl"]) - EXPECTED_RTX_IH4_CHUNK8_PPL) > 1e-4
            or not (EXPECTED_RTX_BF16_CHUNK8_PPL < _finite_float(summary["bf16_dialogue_ppl"]) < EXPECTED_RTX_BF16_CHUNK1_PPL)
            or abs(_finite_float(summary["ih4_payload_gib"]) - EXPECTED_IH4_PAYLOAD_BYTES / (1024.0 ** 3)) > 1e-5
        ):
            sum_bad.append("pinned_metadata")

        env = summary["runtime_env"]
        if env != EXPECTED_RUNTIME_ENV:
            sum_bad.append("runtime_env")

        idle = summary["idle_smc_baseline"]
        if set(idle.keys()) != {
            "have_m1max_sense", "hid_tdie0_c", "smc_phpc_w", "smc_pmvr_w", "smc_pstr_w",
            "smc_psvr_w", "smc_rail_sum_phpc_pmvr_w", "smc_rejected_reads", "smc_ticks_seen",
            "smc_valid", "smc_valid_samples",
        }:
            sum_bad.append("idle_keys")
        idle_phpc = _finite_float(idle["smc_phpc_w"])
        idle_pmvr = _finite_float(idle["smc_pmvr_w"])
        idle_rsum_w = _finite_float(idle["smc_rail_sum_phpc_pmvr_w"])
        idle_psvr_w = _finite_float(idle["smc_psvr_w"])
        idle_pstr_w = _finite_float(idle["smc_pstr_w"])
        idle_tdie = _finite_float(idle["hid_tdie0_c"])
        if not (
            _exact_int(idle["have_m1max_sense"]) == 1
            and _exact_int(idle["smc_valid"]) == 1
            and 2 <= _exact_int(idle["smc_valid_samples"]) <= 10
            and 2 <= _exact_int(idle["smc_ticks_seen"]) <= 12
            and _exact_int(idle["smc_rejected_reads"]) == 0
            and 0.5 < idle_phpc < 15.0
            and 0.5 < idle_pmvr < 15.0
            and 1.0 < idle_rsum_w < 25.0
            and abs((idle_phpc + idle_pmvr) - idle_rsum_w) < 1e-3
            and 1.0 < idle_psvr_w < 6.5
            and 5.0 < idle_pstr_w < 24.0
            and idle_pstr_w > idle_psvr_w
            and 15.0 < idle_tdie < 95.0
        ):
            sum_bad.append("idle_smc_baseline")

        kron = summary["kronecker_h8_x_h64_live_ane_check"]
        if set(kron.keys()) != {
            "ane_ops", "cpu_ops", "k_dim", "max_abs_err_vs_fp64_h512", "output_nonfinite_count",
            "rel_rmse_vs_fp64_h512", "rmse_vs_fp64_h512", "seq_len", "spike_in_max", "spike_out_ane_max",
        } or not (
            _exact_int(kron["k_dim"]) == 10752
            and _exact_int(kron["seq_len"]) == 290
            and _exact_int(kron["ane_ops"]) == 11
            and _exact_int(kron["cpu_ops"]) == 0
            and _exact_int(kron["output_nonfinite_count"]) == 0
            and 0.0 < _finite_float(kron["max_abs_err_vs_fp64_h512"]) < 0.1
            and 0.0 < _finite_float(kron["rmse_vs_fp64_h512"]) < 0.01
            and 0.0 < _finite_float(kron["rel_rmse_vs_fp64_h512"]) < 0.001
            and _finite_float(kron["spike_in_max"]) == 1120.0
            and 45.0 < _finite_float(kron["spike_out_ane_max"]) < 60.0
        ):
            sum_bad.append("kronecker_live_ane_check")

        ovf = summary["l1_prescale_overflow_fix_check"]
        ovf_sub = {"ane_ops", "cpu_ops", "output_elements", "output_max_abs", "output_nonfinite_count"}
        if set(ovf.keys()) != {"layer", "lut_exp_shift", "regime", "shifted_lut_2m5", "unit_lut_shift0"} or not (
            ovf["layer"] == "L1.down_proj"
            and ovf["regime"] == "pass1_290tok"
            and _exact_int(ovf["lut_exp_shift"]) == 5
            and set(ovf["unit_lut_shift0"].keys()) == ovf_sub
            and set(ovf["shifted_lut_2m5"].keys()) == ovf_sub
            and _exact_int(ovf["unit_lut_shift0"]["ane_ops"]) == 12
            and _exact_int(ovf["unit_lut_shift0"]["cpu_ops"]) == 0
            and _exact_int(ovf["unit_lut_shift0"]["output_elements"]) == 3072 * 290
            and _exact_int(ovf["unit_lut_shift0"]["output_nonfinite_count"]) == 3
            and 1500.0 < _finite_float(ovf["unit_lut_shift0"]["output_max_abs"]) < 1800.0
            and _exact_int(ovf["shifted_lut_2m5"]["ane_ops"]) == 12
            and _exact_int(ovf["shifted_lut_2m5"]["cpu_ops"]) == 0
            and _exact_int(ovf["shifted_lut_2m5"]["output_elements"]) == 3072 * 290
            and _exact_int(ovf["shifted_lut_2m5"]["output_nonfinite_count"]) == 0
            and 29000.0 < _finite_float(ovf["shifted_lut_2m5"]["output_max_abs"]) < 31000.0
        ):
            sum_bad.append("l1_prescale_overflow_fix_check")

        kvp = summary["standalone_kv_cpu_fallback_check"]
        kv_exp = {
            "standalone_q_6144x3072_s1": (6144, 3072, 1, False),
            "standalone_k_1024x3072_s1": (1024, 3072, 1, True),
            "standalone_k_1024x3072_s64": (1024, 3072, 64, False),
            "fused_qkv_8192x3072_s1": (8192, 3072, 1, False),
        }
        if set(kvp.keys()) != set(kv_exp.keys()):
            sum_bad.append("kv_probe_keys")
        else:
            for ktag, (er, ec, es, is_cpu) in kv_exp.items():
                entry = kvp[ktag]
                if set(entry.keys()) != {"rows", "cols", "seq_len", "fp16", "lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps"} or not (
                    _exact_int(entry["rows"]) == er and _exact_int(entry["cols"]) == ec and _exact_int(entry["seq_len"]) == es
                ):
                    sum_bad.append(f"kv_probe_hdr:{ktag}")
                    continue
                for arm_k, exp_ops in (("fp16", 1), ("lut4_g64_out_ps", 2), ("h512_d512_lut4_g64_out_ps", 12)):
                    ae = entry[arm_k]
                    if set(ae.keys()) != {"ane_ops", "cpu_ops", "output_nonfinite_count", "p50_us"} or not (
                        _exact_int(ae["output_nonfinite_count"]) == 0
                        and 50.0 < _finite_float(ae["p50_us"]) < 3000.0
                        and (_exact_int(ae["ane_ops"]) == (0 if is_cpu else exp_ops))
                        and (_exact_int(ae["cpu_ops"]) == (exp_ops if is_cpu else 0))
                    ):
                        sum_bad.append(f"kv_probe_arm:{ktag}/{arm_k}")

        qproj = summary["q15_16_inventory_by_proj"]
        exp_qproj_keys = {
            "cols", "crosses_a160", "crosses_a24", "crosses_no_bos", "crosses_pass1",
            "crosses_pass2", "crosses_real", "effective_calls", "max_f16_l1", "max_pass1_act",
            "max_pass2_act", "max_s160_with_rna", "max_s24_with_rna", "max_s_real_with_rna",
            "physical_count", "rows", "worst_l1_layer", "worst_pass1_act_layer",
            "worst_pass2_act_layer", "worst_s_real_layer",
        }
        if set(qproj.keys()) != set(PROJ_ORDER):
            sum_bad.append("qproj_keys")
        else:
            for pname in PROJ_ORDER:
                sub = inv_by_proj[pname]
                q = qproj[pname]
                wl1 = max(sub, key=lambda x: x["l1"])
                wp1 = max(sub, key=lambda x: x["p1"])
                wp2 = max(sub, key=lambda x: x["p2"])
                wreal = max(sub, key=lambda x: x["sreal"])
                exp_r, exp_c = PROJ_SPECS[pname]
                if set(q.keys()) != exp_qproj_keys or not (
                    _exact_int(q["physical_count"]) == 22
                    and _exact_int(q["effective_calls"]) == 44
                    and _exact_int(q["rows"]) == exp_r
                    and _exact_int(q["cols"]) == exp_c
                    and _exact_int(q["worst_l1_layer"]) == wl1["layer"]
                    and abs(_finite_float(q["max_f16_l1"]) - wl1["l1"]) < 1e-6
                    and abs(_finite_float(q["max_s24_with_rna"]) - wl1["s24"]) < 1e-4
                    and abs(_finite_float(q["max_s160_with_rna"]) - wl1["s160"]) < 1e-4
                    and _exact_int(q["crosses_a24"]) == sum(x["c24"] for x in sub)
                    and _exact_int(q["crosses_a160"]) == sum(x["c160"] for x in sub)
                    and _exact_int(q["worst_pass1_act_layer"]) == wp1["layer"]
                    and abs(_finite_float(q["max_pass1_act"]) - wp1["p1"]) < 1e-4
                    and _exact_int(q["worst_pass2_act_layer"]) == wp2["layer"]
                    and abs(_finite_float(q["max_pass2_act"]) - wp2["p2"]) < 1e-4
                    and _exact_int(q["worst_s_real_layer"]) == wreal["layer"]
                    and abs(_finite_float(q["max_s_real_with_rna"]) - wreal["sreal"]) < 1e-4
                    and _exact_int(q["crosses_pass1"]) == sum(1 for x in sub if x["sp1"] >= 32768.0)
                    and _exact_int(q["crosses_pass2"]) == sum(1 for x in sub if x["sp2"] >= 32768.0)
                    and _exact_int(q["crosses_real"]) == sum(x["creal"] for x in sub)
                    and _exact_int(q["crosses_no_bos"]) == sum(x["cnb"] for x in sub)
                ):
                    sum_bad.append(f"qproj_mismatch:{pname}")

        dl = summary["dual_loop_outlier_analysis"]
        exp_dl_top = {
            "L1_down", "L21_down", "bos_positions", "bos_token_count", "no_bos_q15_crossings",
            "no_pos0_q15_crossings", "non_bos_token_count", "pass1_q15_crossings",
            "pass2_q15_crossings", "union_real_q15_crossings",
        }
        exp_pass_keys = {
            "all5bos_output_energy_share_pct", "all_act_max", "colocated_with_top_weight",
            "fp64_output_abs_max", "no_bos_act_max", "no_pos0_act_max", "peak_token_id",
            "peak_token_is_bos", "peak_token_pos", "pos0_output_energy_share_pct",
            "top1_act_max", "top1_channel", "top2_act_max", "top2_channel",
            "top3_act_max", "top3_channel",
        }
        l1_p1_inv = [x for x in inv_by_proj["down_proj"] if x["layer"] == 1][0]
        l21_p1_inv = [x for x in inv_by_proj["down_proj"] if x["layer"] == 21][0]
        if set(dl.keys()) != exp_dl_top or not (
            dl["bos_positions"] == [0, 21, 60, 154, 189]
            and _exact_int(dl["bos_token_count"]) == 5
            and _exact_int(dl["non_bos_token_count"]) == 285
            and _exact_int(dl["pass1_q15_crossings"]) == 5
            and _exact_int(dl["pass2_q15_crossings"]) == 8
            and _exact_int(dl["union_real_q15_crossings"]) == 9
            and _exact_int(dl["no_pos0_q15_crossings"]) == 9
            and _exact_int(dl["no_bos_q15_crossings"]) == 9
            and set(dl["L1_down"].keys()) == {"pass1", "pass2", "top_weight_channel", "top_weight_max"}
            and set(dl["L21_down"].keys()) == {"pass1", "pass2", "top_weight_channel", "top_weight_max"}
            and set(dl["L1_down"]["pass1"].keys()) == exp_pass_keys
            and set(dl["L1_down"]["pass2"].keys()) == exp_pass_keys
            and set(dl["L21_down"]["pass1"].keys()) == exp_pass_keys
            and set(dl["L21_down"]["pass2"].keys()) == exp_pass_keys
            and _exact_int(dl["L1_down"]["top_weight_channel"]) == 6883
            and abs(_finite_float(dl["L1_down"]["top_weight_max"]) - round(inv_l1_wmax, 4)) <= 1e-4
            and _exact_int(dl["L21_down"]["top_weight_channel"]) == 280
            and abs(_finite_float(dl["L21_down"]["top_weight_max"]) - round(inv_l21_wmax, 4)) <= 1e-4
            and abs(_finite_float(dl["L1_down"]["pass1"]["all_act_max"]) - l1_p1_inv["p1"]) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass1"]["no_pos0_act_max"]) - l1_p1_inv["p1_np0"]) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass1"]["no_bos_act_max"]) - l1_p1_inv["p1_nb"]) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass2"]["all_act_max"]) - l1_p1_inv["p2"]) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass2"]["no_pos0_act_max"]) - l1_p1_inv["p2_np0"]) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass2"]["no_bos_act_max"]) - l1_p1_inv["p2_nb"]) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass1"]["all_act_max"]) - l21_p1_inv["p1"]) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass1"]["no_pos0_act_max"]) - l21_p1_inv["p1_np0"]) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass1"]["no_bos_act_max"]) - l21_p1_inv["p1_nb"]) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass2"]["all_act_max"]) - l21_p1_inv["p2"]) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass2"]["no_pos0_act_max"]) - l21_p1_inv["p2_np0"]) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass2"]["no_bos_act_max"]) - l21_p1_inv["p2_nb"]) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass1"]["fp64_output_abs_max"]) - _finite_float(acc_map[("L1.down_proj", "pass1_290tok", "fp16", 0)]["max_ane_pre_unscale"])) <= 20.0
            and abs(_finite_float(dl["L1_down"]["pass2"]["fp64_output_abs_max"]) - _finite_float(acc_map[("L1.down_proj", "pass2_290tok", "ih4_tier2_published_peel3", 0)]["max_ane_pre_unscale"])) <= 5.0
            and abs(_finite_float(dl["L21_down"]["pass1"]["fp64_output_abs_max"]) - _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "fp16", 0)]["max_ane_pre_unscale"])) <= 5.0
            and abs(_finite_float(dl["L21_down"]["pass2"]["fp64_output_abs_max"]) - _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "fp16", 0)]["max_ane_pre_unscale"])) <= 2.0
            and [dl["L1_down"]["pass1"]["top1_channel"], dl["L1_down"]["pass1"]["top2_channel"], dl["L1_down"]["pass1"]["top3_channel"]] == [2493, 4983, 6883]
            and [dl["L1_down"]["pass2"]["top1_channel"], dl["L1_down"]["pass2"]["top2_channel"], dl["L1_down"]["pass2"]["top3_channel"]] == [2493, 4983, 6883]
            and [dl["L21_down"]["pass1"]["top1_channel"], dl["L21_down"]["pass1"]["top2_channel"], dl["L21_down"]["pass1"]["top3_channel"]] == [2184, 280, 2144]
            and [dl["L21_down"]["pass2"]["top1_channel"], dl["L21_down"]["pass2"]["top2_channel"], dl["L21_down"]["pass2"]["top3_channel"]] == [9914, 3422, 206]
            and _finite_float(dl["L1_down"]["pass1"]["top1_act_max"]) == _finite_float(dl["L1_down"]["pass1"]["all_act_max"])
            and abs(_finite_float(dl["L1_down"]["pass1"]["top2_act_max"]) - 7456.0) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass1"]["top3_act_max"]) - 5408.0) <= 1e-3
            and _finite_float(dl["L1_down"]["pass2"]["top1_act_max"]) == _finite_float(dl["L1_down"]["pass2"]["all_act_max"])
            and abs(_finite_float(dl["L1_down"]["pass2"]["top2_act_max"]) - 358.0) <= 1e-3
            and abs(_finite_float(dl["L1_down"]["pass2"]["top3_act_max"]) - 252.0) <= 1e-3
            and _finite_float(dl["L21_down"]["pass1"]["top1_act_max"]) == _finite_float(dl["L21_down"]["pass1"]["all_act_max"])
            and abs(_finite_float(dl["L21_down"]["pass1"]["top2_act_max"]) - 928.0) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass1"]["top3_act_max"]) - _finite_float(acc_map[("L21.down_proj", "pass1_290tok", "ih4_tier2_published_peel2", 0)]["x_rot_inf"])) <= 1e-3
            and _finite_float(dl["L21_down"]["pass2"]["top1_act_max"]) == _finite_float(dl["L21_down"]["pass2"]["all_act_max"])
            and abs(_finite_float(dl["L21_down"]["pass2"]["top2_act_max"]) - 213.0) <= 1e-3
            and abs(_finite_float(dl["L21_down"]["pass2"]["top3_act_max"]) - _finite_float(acc_map[("L21.down_proj", "pass2_290tok", "ih4_tier2_published_peel4", 0)]["x_rot_inf"])) <= 1e-3
            and _exact_int(dl["L1_down"]["pass1"]["peak_token_pos"]) == 0
            and _exact_int(dl["L1_down"]["pass1"]["peak_token_id"]) == 166100
            and dl["L1_down"]["pass1"]["peak_token_is_bos"] is True
            and dl["L1_down"]["pass1"]["colocated_with_top_weight"] is False
            and _exact_int(dl["L1_down"]["pass2"]["peak_token_pos"]) == 2
            and _exact_int(dl["L1_down"]["pass2"]["peak_token_id"]) == 13
            and dl["L1_down"]["pass2"]["peak_token_is_bos"] is False
            and dl["L1_down"]["pass2"]["colocated_with_top_weight"] is False
            and _exact_int(dl["L21_down"]["pass1"]["peak_token_pos"]) == 67
            and _exact_int(dl["L21_down"]["pass1"]["peak_token_id"]) == 13
            and dl["L21_down"]["pass1"]["peak_token_is_bos"] is False
            and dl["L21_down"]["pass1"]["colocated_with_top_weight"] is False
            and _exact_int(dl["L21_down"]["pass2"]["peak_token_pos"]) == 66
            and _exact_int(dl["L21_down"]["pass2"]["peak_token_id"]) == 166104
            and dl["L21_down"]["pass2"]["peak_token_is_bos"] is False
            and dl["L21_down"]["pass2"]["colocated_with_top_weight"] is False
            and 65.0 <= _finite_float(dl["L1_down"]["pass1"]["pos0_output_energy_share_pct"]) <= _finite_float(dl["L1_down"]["pass1"]["all5bos_output_energy_share_pct"]) <= 75.0
            and 40.0 <= _finite_float(dl["L1_down"]["pass2"]["pos0_output_energy_share_pct"]) <= _finite_float(dl["L1_down"]["pass2"]["all5bos_output_energy_share_pct"]) <= 50.0
            and 0.0 <= _finite_float(dl["L21_down"]["pass1"]["pos0_output_energy_share_pct"]) <= _finite_float(dl["L21_down"]["pass1"]["all5bos_output_energy_share_pct"]) < 2.0
            and 0.0 <= _finite_float(dl["L21_down"]["pass2"]["pos0_output_energy_share_pct"]) <= _finite_float(dl["L21_down"]["pass2"]["all5bos_output_energy_share_pct"]) < 1.0
            and _finite_float(dl["L21_down"]["pass1"]["pos0_output_energy_share_pct"]) < 0.5
            and _finite_float(dl["L21_down"]["pass2"]["pos0_output_energy_share_pct"]) < 0.5
        ):
            sum_bad.append("dual_loop_outlier_analysis")

        pt = summary["l21_ingraph_peel_timing"]
        if set(pt.keys()) != {"S1", "S64", "peel2_cols", "peel4_cols", "rounds"} or _exact_int(pt["rounds"]) != 5 or pt["peel2_cols"] != [2184, 280] or pt["peel4_cols"] != [2184, 280, 9914, 3422]:
            sum_bad.append("peel_timing_header")
        else:
            exp_wb0 = round(_expected_weight_bytes("h512_d512_lut4_g64_out_ps", 3072, 10752, 0) / (1024.0 ** 2), 4)
            exp_wb2 = round(_expected_weight_bytes("h512_d512_lut4_g64_out_ps", 3072, 10752, 2) / (1024.0 ** 2), 4)
            exp_wb4 = round(_expected_weight_bytes("h512_d512_lut4_g64_out_ps", 3072, 10752, 4) / (1024.0 ** 2), 4)
            exp_sub_keys = {"ane0_dcs_rd_mib_median", "ane_ops", "cpu_ops", "output_nonfinite_total", "p50_us_median", "p95_us_median", "weight_mib"}
            for sk in ("S1", "S64"):
                sb = pt[sk]
                if set(sb.keys()) != {
                    "h512_no_peel", "h512_ingraph_peel2", "h512_ingraph_peel4",
                    "peel2_overhead_us", "peel2_overhead_dcs_mib",
                    "peel4_overhead_us", "peel4_overhead_dcs_mib",
                }:
                    sum_bad.append(f"peel_keys:{sk}")
                    continue
                b0, b2, b4 = sb["h512_no_peel"], sb["h512_ingraph_peel2"], sb["h512_ingraph_peel4"]
                if (
                    any(set(b.keys()) != exp_sub_keys for b in (b0, b2, b4))
                    or (_exact_int(b0["ane_ops"]), _exact_int(b2["ane_ops"]), _exact_int(b4["ane_ops"])) != (12, 17, 19)
                    or any(_exact_int(b["cpu_ops"]) != 0 or _exact_int(b["output_nonfinite_total"]) != 0 for b in (b0, b2, b4))
                    or abs(_finite_float(b0["weight_mib"]) - exp_wb0) > 1e-4
                    or abs(_finite_float(b2["weight_mib"]) - exp_wb2) > 1e-4
                    or abs(_finite_float(b4["weight_mib"]) - exp_wb4) > 1e-4
                    or any(not (400.0 < _finite_float(b["p50_us_median"]) <= _finite_float(b["p95_us_median"]) < 2500.0) for b in (b0, b2, b4))
                    or any(not (15.5 < _finite_float(b["ane0_dcs_rd_mib_median"]) < 17.0) for b in (b0, b2, b4))
                    or abs(_finite_float(sb["peel2_overhead_us"]) - round(_finite_float(b2["p50_us_median"]) - _finite_float(b0["p50_us_median"]), 2)) > 0.02
                    or abs(_finite_float(sb["peel2_overhead_dcs_mib"]) - round(_finite_float(b2["ane0_dcs_rd_mib_median"]) - _finite_float(b0["ane0_dcs_rd_mib_median"]), 3)) > 0.002
                    or abs(_finite_float(sb["peel4_overhead_us"]) - round(_finite_float(b4["p50_us_median"]) - _finite_float(b0["p50_us_median"]), 2)) > 0.02
                    or abs(_finite_float(sb["peel4_overhead_dcs_mib"]) - round(_finite_float(b4["ane0_dcs_rd_mib_median"]) - _finite_float(b0["ane0_dcs_rd_mib_median"]), 3)) > 0.002
                    or not (0.0 < _finite_float(sb["peel2_overhead_us"]) < 150.0)
                    or not (0.0 < _finite_float(sb["peel4_overhead_us"]) < 150.0)
                    or not (0.0 <= _finite_float(sb["peel2_overhead_dcs_mib"]) < 0.5)
                    or not (0.0 <= _finite_float(sb["peel4_overhead_dcs_mib"]) < 0.5)
                ):
                    sum_bad.append(f"peel_vals:{sk}")

        p44 = summary["ane_44l_modeled_projection_stream"]
        if set(p44.keys()) != {"S1", "S64"}:
            sum_bad.append("proj44_keys")
        elif proj44_recomp:
            for sk in ("S1", "S64"):
                if set(p44[sk].keys()) != set(BW_ARMS):
                    sum_bad.append(f"proj44_arms:{sk}")
                    continue
                for arm in BW_ARMS:
                    got = p44[sk][arm]
                    exp = proj44_recomp[sk][arm]
                    if set(got.keys()) != set(exp.keys()) or any(abs(_finite_float(got[k]) - exp[k]) > 0.02 for k in exp):
                        sum_bad.append(f"proj44:{sk}/{arm}")
    except Exception as exc:
        sum_bad.append(f"exc:{exc}")
    _add(
        checks,
        "summary_json_and_pins",
        len(sum_bad) == 0,
        f"keys={len(summary)}, bad={sum_bad[:5]}",
    )

    # 5. 30 GPU-gated Tick-2+ L21.down_proj energy bursts + all 31 columns of 10 aggregate rows
    en_bad: list[str] = []
    ag_map: dict[tuple[int, str], dict[str, str]] = {}
    try:
        if bu_rag or ag_rag:
            en_bad.append(f"ragged:{(bu_rag + ag_rag)[:3]}")
        if bu_cols != EXPECTED_CSV_COLS["bursts"] or ag_cols != EXPECTED_CSV_COLS["energy_agg"]:
            en_bad.append("csv_columns")
        if len(bu_rows) != 30 or len(ag_rows) != 10:
            en_bad.append(f"counts={len(bu_rows)}/{len(ag_rows)}")
        by_arm: dict[tuple[int, str], list[dict[str, float]]] = {}
        seen_b: set[tuple[int, str, int]] = set()
        for r in bu_rows:
            sv = _exact_int(r["seq_len"])
            arm = r["arm"]
            rnd = _exact_int(r["round"])
            if r["layer"] != "L21.down_proj" or sv not in (1, 64) or arm not in BW_ARMS or rnd not in (1, 2, 3):
                en_bad.append(f"bkey:S{sv}/{arm}/r{rnd}")
                continue
            seen_b.add((sv, arm, rnd))
            ao = _exact_int(r["ane_ops"])
            co = _exact_int(r["cpu_ops"])
            iters = _exact_int(r["completed_iters"])
            bs = _finite_float(r["burst_s"])
            onf = _exact_int(r["output_nonfinite_count"])
            omx = _finite_float(r["output_max_abs"])
            p50 = _finite_float(r["p50_us"])
            p95 = _finite_float(r["p95_us"])
            ips = _finite_float(r["throughput_ips"])
            dcs = _finite_float(r["ane0_dcs_rd_mib"])
            fab = _finite_float(r["ane0_fabric_rd_mib"])
            gpu = _finite_float(r["gpu_avg_watts"])
            ticks = _exact_int(r["smc_ticks_seen"])
            samps = _exact_int(r["smc_valid_samples"])
            rej = _exact_int(r["smc_rejected_reads"])
            phpc = _finite_float(r["smc_phpc_w"])
            pmvr = _finite_float(r["smc_pmvr_w"])
            rsum = _finite_float(r["smc_rail_sum_phpc_pmvr_w"])
            psvr = _finite_float(r["smc_psvr_w"])
            pstr = _finite_float(r["smc_pstr_w"])
            pmj = _finite_float(r["pstr_mj_per_call"])
            dpmj = _finite_float(r["delta_pstr_mj_per_call"])
            vmj = _finite_float(r["psvr_mj_per_call"])
            dvmj = _finite_float(r["delta_psvr_mj_per_call"])
            rmj = _finite_float(r["rail_sum_mj_per_call"])
            drmj = _finite_float(r["delta_rail_sum_mj_per_call"])
            tdie = _finite_float(r["hid_tdie0_c"])

            exp_dcs_lo = 61.5 if arm == "fp16" else 15.5
            exp_dcs_hi = 65.0 if arm == "fp16" else 17.5
            if not (
                _exact_int(r["rows"]) == 3072
                and _exact_int(r["cols"]) == 10752
                and ao == ARM_ANE_OPS[arm]
                and co == 0
                and iters >= 500
                and bs >= 2.7
                and onf == 0
                and 1.0 < omx < 65504.0
                and 300.0 < p50 <= p95 < 5000.0
                and abs(ips - iters / bs) <= max(2.0, 0.002 * ips)
                and p50 <= 1.25e6 / ips
                and exp_dcs_lo < dcs < exp_dcs_hi
                and fab >= dcs - 0.01
                and 0.0 < gpu < 1.5
                and ticks >= 2
                and samps == 2
                and rej == 0
                and 3.0 < phpc < 35.0
                and 2.0 < pmvr < 25.0
                and 8.0 < rsum < 55.0
                and abs((phpc + pmvr) - rsum) < 0.01
                and 3.0 < psvr < 17.0
                and 10.0 < pstr < 45.0
                and pstr > psvr
                and abs(pmj - (pstr * 1000.0) / ips) <= max(0.02, 0.001 * pmj)
                and abs(dpmj - (max(pstr - idle_pstr_w, 0.0) * 1000.0) / ips) <= max(0.02, 0.002 * max(dpmj, 1.0))
                and abs(vmj - (psvr * 1000.0) / ips) <= max(0.02, 0.001 * vmj)
                and abs(dvmj - (max(psvr - idle_psvr_w, 0.0) * 1000.0) / ips) <= max(0.02, 0.002 * max(dvmj, 1.0))
                and abs(rmj - (rsum * 1000.0) / ips) <= max(0.02, 0.001 * rmj)
                and abs(drmj - (max(rsum - idle_rsum_w, 0.0) * 1000.0) / ips) <= max(0.02, 0.002 * max(drmj, 1.0))
                and 15.0 < tdie < 105.0
            ):
                en_bad.append(f"burst_inv:S{sv}/{arm}/r{rnd}")
            by_arm.setdefault((sv, arm), []).append({
                "ao": float(ao), "co": float(co), "omx": omx,
                "p50": p50, "p95": p95, "dcs": dcs, "fab": fab, "gpu": gpu,
                "pstr": pstr, "psvr": psvr, "rsum": rsum,
                "pmj": pmj, "dpmj": dpmj, "vmj": vmj, "dvmj": dvmj, "rmj": rmj, "drmj": drmj, "tdie": tdie,
            })

        if len(seen_b) != 30:
            en_bad.append(f"unique_bursts={len(seen_b)}")

        for r in ag_rows:
            sv = _exact_int(r["seq_len"])
            arm = r["arm"]
            ag_map[(sv, arm)] = r
            bs = by_arm.get((sv, arm), [])
            if len(bs) != 3 or r["layer"] != "L21.down_proj" or _exact_int(r["n_accepted_bursts"]) != 3:
                en_bad.append(f"agg_cnt:S{sv}/{arm}")
                continue
            p50s = sorted(b["p50"] for b in bs)
            pmjs = sorted(b["pmj"] for b in bs)
            vmjs = sorted(b["vmj"] for b in bs)
            rmjs = sorted(b["rmj"] for b in bs)
            checks_agg = [
                _exact_int(r["ane_ops"]) == int(bs[0]["ao"]),
                _exact_int(r["cpu_ops"]) == 0,
                _exact_int(r["output_nonfinite_total"]) == 0,
                abs(_finite_float(r["output_max_abs_max"]) - round(max(b["omx"] for b in bs), 4)) <= 1e-4,
                _exact_int(r["smc_rejected_reads_total"]) == 0,
                abs(_finite_float(r["p50_us_median"]) - round(statistics.median(p50s), 2)) <= 0.011,
                abs(_finite_float(r["p50_us_min"]) - round(p50s[0], 2)) <= 0.011,
                abs(_finite_float(r["p50_us_max"]) - round(p50s[-1], 2)) <= 0.011,
                abs(_finite_float(r["p50_us_spread"]) - round(p50s[-1] - p50s[0], 2)) <= 0.011,
                abs(_finite_float(r["p95_us_median"]) - round(statistics.median(b["p95"] for b in bs), 2)) <= 0.011,
                abs(_finite_float(r["ane0_dcs_rd_mib_median"]) - round(statistics.median(b["dcs"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["ane0_fabric_rd_mib_median"]) - round(statistics.median(b["fab"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["gpu_avg_watts_min"]) - round(min(b["gpu"] for b in bs), 4)) <= 1e-4,
                abs(_finite_float(r["gpu_avg_watts_max"]) - round(max(b["gpu"] for b in bs), 4)) <= 1e-4,
                abs(_finite_float(r["smc_pstr_w_median"]) - round(statistics.median(b["pstr"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["smc_psvr_w_median"]) - round(statistics.median(b["psvr"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["smc_rail_sum_phpc_pmvr_w_median"]) - round(statistics.median(b["rsum"] for b in bs), 3)) <= 0.002,
                abs(_finite_float(r["pstr_mj_per_call_median"]) - round(statistics.median(pmjs), 4)) <= 0.001,
                abs(_finite_float(r["pstr_mj_per_call_spread"]) - round(pmjs[-1] - pmjs[0], 4)) <= 0.001,
                abs(_finite_float(r["delta_pstr_mj_per_call_median"]) - round(statistics.median(b["dpmj"] for b in bs), 4)) <= 0.001,
                abs(_finite_float(r["psvr_mj_per_call_median"]) - round(statistics.median(vmjs), 4)) <= 0.001,
                abs(_finite_float(r["psvr_mj_per_call_spread"]) - round(vmjs[-1] - vmjs[0], 4)) <= 0.001,
                abs(_finite_float(r["delta_psvr_mj_per_call_median"]) - round(statistics.median(b["dvmj"] for b in bs), 4)) <= 0.001,
                abs(_finite_float(r["rail_sum_mj_per_call_median"]) - round(statistics.median(rmjs), 4)) <= 0.001,
                abs(_finite_float(r["rail_sum_mj_per_call_spread"]) - round(rmjs[-1] - rmjs[0], 4)) <= 0.001,
                abs(_finite_float(r["delta_rail_sum_mj_per_call_median"]) - round(statistics.median(b["drmj"] for b in bs), 4)) <= 0.001,
                abs(_finite_float(r["hid_tdie0_c_median"]) - round(statistics.median(b["tdie"] for b in bs), 2)) <= 0.011,
            ]
            if not all(checks_agg):
                en_bad.append(f"agg_math:S{sv}/{arm}")

        for sv in (1, 64):
            fp = ag_map[(sv, "fp16")]
            pr = ag_map[(sv, "lut4_per_row")]
            ps = ag_map[(sv, "lut4_g64_out_ps")]
            h64 = ag_map[(sv, "h64_d64_lut4_g64_out_ps")]
            h512 = ag_map[(sv, "h512_d512_lut4_g64_out_ps")]
            if not (
                _finite_float(pr["p50_us_median"]) > _finite_float(fp["p50_us_median"])
                and _finite_float(ps["p50_us_median"]) < _finite_float(fp["p50_us_median"])
                and _finite_float(h64["p50_us_median"]) < _finite_float(fp["p50_us_median"])
                and _finite_float(h512["p50_us_median"]) < _finite_float(fp["p50_us_median"])
                and _finite_float(ps["pstr_mj_per_call_median"]) < _finite_float(fp["pstr_mj_per_call_median"])
                and _finite_float(h64["pstr_mj_per_call_median"]) < _finite_float(fp["pstr_mj_per_call_median"])
                and _finite_float(ps["psvr_mj_per_call_median"]) < _finite_float(fp["psvr_mj_per_call_median"])
                and _finite_float(h64["psvr_mj_per_call_median"]) < _finite_float(fp["psvr_mj_per_call_median"])
                and _finite_float(h512["psvr_mj_per_call_median"]) < _finite_float(fp["psvr_mj_per_call_median"])
                and (sv == 1 or _finite_float(h512["pstr_mj_per_call_median"]) < _finite_float(fp["pstr_mj_per_call_median"]))
            ):
                en_bad.append(f"energy_order:S{sv}")

        # Verify burst-range separation vs overlap claims stated in README prose directly against the 30 raw bursts
        def _rng(sv_k: int, arm_k: str, col_k: str) -> tuple[float, float]:
            vals = [b[col_k] for b in by_arm[(sv_k, arm_k)]]
            return min(vals), max(vals)

        if len(seen_b) == 30:
            s1_fp_p_lo, _ = _rng(1, "fp16", "pmj")
            s1_fp_v_lo, _ = _rng(1, "fp16", "vmj")
            s64_fp_p_lo, _ = _rng(64, "fp16", "pmj")
            s64_fp_v_lo, _ = _rng(64, "fp16", "vmj")
            if not (
                _rng(1, "lut4_g64_out_ps", "pmj")[1] < s1_fp_p_lo
                and _rng(1, "lut4_g64_out_ps", "vmj")[1] < s1_fp_v_lo
                and _rng(1, "h64_d64_lut4_g64_out_ps", "pmj")[1] < s1_fp_p_lo
                and _rng(1, "h64_d64_lut4_g64_out_ps", "vmj")[1] < s1_fp_v_lo
                and _rng(1, "h512_d512_lut4_g64_out_ps", "pmj")[1] >= s1_fp_p_lo
                and _rng(1, "h512_d512_lut4_g64_out_ps", "vmj")[1] >= s1_fp_v_lo
                and _rng(64, "lut4_g64_out_ps", "pmj")[1] < s64_fp_p_lo
                and _rng(64, "lut4_g64_out_ps", "vmj")[1] < s64_fp_v_lo
                and _rng(64, "h64_d64_lut4_g64_out_ps", "pmj")[1] >= s64_fp_p_lo
                and _rng(64, "h64_d64_lut4_g64_out_ps", "vmj")[1] >= s64_fp_v_lo
                and _rng(64, "h512_d512_lut4_g64_out_ps", "pmj")[1] >= s64_fp_p_lo
                and _rng(64, "h512_d512_lut4_g64_out_ps", "vmj")[1] >= s64_fp_v_lo
            ):
                en_bad.append("energy_range_overlap_parity")
    except Exception as exc:
        en_bad.append(f"exc:{exc}")
    _add(
        checks,
        "part_i_down_proj_energy_30bursts_10agg",
        len(en_bad) == 0,
        f"bursts={len(bu_rows)}, agg={len(ag_rows)}, bad={en_bad[:5]}",
    )

    # 6. Full byte-exact canonical README.md reconstruction from data/
    rd_bad: list[str] = []
    try:
        rs_gt_pstr = sum(1 for r in bu_rows if _finite_float(r["smc_rail_sum_phpc_pmvr_w"]) > _finite_float(r["smc_pstr_w"]))
        md_bytes = rd_p.read_bytes()
        exp_text = render_canonical_readme(summary, inv_rows, bw_map, bu_rows, ag_map, acc_map, (rs_gt_pstr, len(bu_rows)), load_lut_probe(root))
        exp_bytes = exp_text.encode("utf-8")
        if md_bytes != exp_bytes:
            rd_bad.append("byte_mismatch")
            got_ls = md_bytes.decode("utf-8", errors="replace").split("\n")
            exp_ls = exp_text.split("\n")
            if len(got_ls) != len(exp_ls):
                rd_bad.append(f"line_count:{len(got_ls)}!={len(exp_ls)}")
            for li, (gl, el) in enumerate(zip(got_ls, exp_ls), 1):
                if gl != el:
                    rd_bad.append(f"L{li}_mismatch")
                    if len(rd_bad) >= 5:
                        break
    except Exception as exc:
        rd_bad.append(f"exc:{exc}")
    _add(
        checks,
        "readme_full_canonical_parity",
        len(rd_bad) == 0,
        f"full_byte_exact=true, bad={rd_bad[:5]}",
    )


def run_all_checks(root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    verify_hygiene_and_manifest(root, checks)
    verify_lut_probe(root, checks)
    verify_datasets_and_readme(root, checks)
    all_ok = all(c["ok"] for c in checks)
    return {
        "study": "nanbeige43_3b_apple_m1max_16c_ane_dual_loop",
        "all_ok": all_ok,
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "checks": checks,
    }


def _rehash_manifest(root: Path) -> None:
    files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).as_posix() != "SHA256SUMS"
    )
    lines = [f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}" for rel in files]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _edit_csv_first_match(path: Path, pred: Any, col: str, new_val: str) -> None:
    with path.open("r", newline="", encoding="utf-8") as fp:
        r = csv.DictReader(fp)
        fields = list(r.fieldnames or [])
        rows = list(r)
    changed = False
    for row in rows:
        if pred(row):
            row[col] = new_val
            changed = True
            break
    if not changed:
        raise RuntimeError(f"fault predicate matched no row in {path.name}")
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _append_extra_cell(path: Path) -> None:
    ls = path.read_text(encoding="utf-8").splitlines()
    ls[1] = ls[1] + ",extra_cell"
    path.write_text("\n".join(ls) + "\n", encoding="utf-8")


def run_fault_tests(root: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    def run_case(name: str, expected_failed_checks: set[str], mutator: Any) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "study"
            shutil.copytree(root, tmp)
            mutator(tmp)
            res = run_all_checks(tmp)
            failed = {c["check"] for c in res["checks"] if not c["ok"]}
            caught = (not res["all_ok"]) and expected_failed_checks.issubset(failed)
            results.append({
                "case": name,
                "caught": caught,
                "expected": sorted(expected_failed_checks),
                "failed": sorted(failed),
            })

    base = run_all_checks(root)
    if not base["all_ok"]:
        raise RuntimeError(f"Baseline verification failed before fault tests: {[c for c in base['checks'] if not c['ok']]}")

    # 1-12: Manifest & Hygiene faults
    def m01(p: Path) -> None:
        s = (p / "SHA256SUMS").read_text(encoding="utf-8")
        (p / "SHA256SUMS").write_text("0" * 64 + s[64:], encoding="utf-8")
    run_case("f01_corrupt_sha256sums", {"sha256sums_verified"}, m01)
    run_case("f02_extra_unmanifested_file", {"hygiene_no_unmanifested_files"}, lambda p: (p / "stray.txt").write_text("x\n", encoding="utf-8"))
    def m03(p: Path) -> None:
        (p / "evil_bin").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")
        _rehash_manifest(p)
    run_case("f03_macho_binary_in_manifest", {"hygiene_no_binaries"}, m03)
    def m04(p: Path) -> None:
        (p / "weights.safetensors").write_text("stub\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f04_forbidden_safetensors_file", {"hygiene_no_forbidden_weights_or_tags"}, m04)
    def m05(p: Path) -> None:
        (p / "model.mlmodel").write_text("stub\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f05_forbidden_mlmodel_file", {"hygiene_no_forbidden_weights_or_tags"}, m05)
    def m06(p: Path) -> None:
        (p / "README.md").write_text((p / "README.md").read_text(encoding="utf-8") + "AUDIT" + "-99\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f06_audit_tag_in_readme", {"hygiene_no_forbidden_weights_or_tags"}, m06)
    def m07(p: Path) -> None:
        (p / "README.md").write_text((p / "README.md").read_text(encoding="utf-8") + "Loyal-" + "Pu" + "li\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f07_forbidden_license_ref", {"hygiene_no_forbidden_weights_or_tags"}, m07)
    def m08(p: Path) -> None:
        (p / "src" / "leak.py").write_text("x = '/" + "ho" + "me/alice'\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f08_host_path_no_trailing_slash", {"hygiene_zero_host_paths"}, m08)
    def m09(p: Path) -> None:
        (p / "src" / "bad_assert.py").write_text("def f(x):\n    assert x > 0\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f09_bare_assert_in_py", {"hygiene_zero_bare_asserts"}, m09)
    def m10(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_down_proj_energy.csv"
        f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
        _rehash_manifest(p)
    run_case("f10_crlf_line_endings", {"hygiene_lf_only"}, m10)
    def m11(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_down_proj_energy.csv"
        f.write_bytes(f.read_bytes() + b"\r")
        _rehash_manifest(p)
    run_case("f11_bare_cr_byte", {"hygiene_lf_only"}, m11)
    def m12(p: Path) -> None:
        (p / "src" / "__pycache__").mkdir()
        (p / "src" / "__pycache__" / "x.pyc").write_bytes(b"\x00\x01\x02")
        _rehash_manifest(p)
    run_case("f12_pycache_pyc_file", {"hygiene_no_binaries", "hygiene_no_forbidden_weights_or_tags"}, m12)

    # 13-27: Summary JSON, duplicate keys & ALL nested pins
    def m13(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["bf16_dialogue_ppl"] = float("nan")
        f.write_text(json.dumps(s, allow_nan=True) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f13_nan_bf16_ppl", {"summary_json_and_pins"}, m13)
    def m14(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["ih4_model_sha256"] = "a" * 64
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f14_fake_ih4_sha256", {"summary_json_and_pins"}, m14)
    def m15(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["upstream_revision"] = "0" * 40
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f15_zeroed_upstream_rev", {"summary_json_and_pins"}, m15)
    def m16(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["idle_smc_baseline"]["smc_rejected_reads"] = 1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f16_idle_smc_rejected_reads", {"summary_json_and_pins"}, m16)
    def m17(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["kronecker_h8_x_h64_live_ane_check"]["cpu_ops"] = 1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f17_kronecker_cpu_fallback", {"summary_json_and_pins"}, m17)
    def m18(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["ane_44l_modeled_projection_stream"]["S1"]["h512_d512_lut4_g64_out_ps"]["modeled_220fused_ms_per_step"] = 10.0
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f18_proj44_sum_tamper", {"summary_json_and_pins"}, m18)
    def m19(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["extra_rogue_key"] = 1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f19_unexpected_top_key", {"summary_json_and_pins"}, m19)
    def m20(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        t = f.read_text(encoding="utf-8")
        f.write_text(t.replace('"bf16_dialogue_ppl":', '"bf16_dialogue_ppl": 138.7447,\n  "bf16_dialogue_ppl":', 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f20_duplicate_json_key", {"summary_json_and_pins"}, m20)
    def m21(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["q15_16_inventory_by_proj"]["down_proj"]["rows"] = 9999
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f21_qproj_down_rows_9999", {"summary_json_and_pins"}, m21)
    def m22(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["l1_prescale_overflow_fix_check"]["unit_lut_shift0"]["output_nonfinite_count"] = 0
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f22_l1_ovf_proof_zeroed", {"summary_json_and_pins"}, m22)
    def m23(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["standalone_kv_cpu_fallback_check"]["standalone_k_1024x3072_s1"]["fp16"]["ane_ops"] = 1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f23_standalone_k_s1_fake_ane", {"summary_json_and_pins"}, m23)
    def m24(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["rtx3080_ref_ih4_chunk8_ppl"] = 1.0
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f24_rtx_ih4_ppl_1p0", {"summary_json_and_pins"}, m24)
    def m25(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["dual_loop_outlier_analysis"]["no_bos_q15_crossings"] = 0
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f25_fake_zero_nobos_crossings", {"summary_json_and_pins"}, m25)
    def m26(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["dual_loop_outlier_analysis"]["L21_down"]["pass2"]["top1_channel"] = 2184
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f26_l21_pass2_channel_tamper", {"summary_json_and_pins"}, m26)
    def m27(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["l21_ingraph_peel_timing"]["S1"]["h512_ingraph_peel4"]["ane_ops"] = 12
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f27_peel4_timing_ops_tamper", {"summary_json_and_pins"}, m27)

    # 28-46: CSV ragged-row + data invariants
    def m28(p: Path) -> None:
        _append_extra_cell(p / "data" / "nanbeige43_3b_q15_16_22l_inventory.csv")
        _rehash_manifest(p)
    run_case("f28_ragged_extra_cell_inventory", {"part_e_22l_dual_loop_q15_inventory"}, m28)
    def m29(p: Path) -> None:
        _append_extra_cell(p / "data" / "nanbeige43_3b_ane_shape_bandwidth.csv")
        _rehash_manifest(p)
    run_case("f29_ragged_extra_cell_bandwidth", {"part_i_shape_bandwidth_40rows"}, m29)
    def m30(p: Path) -> None:
        _append_extra_cell(p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv")
        _rehash_manifest(p)
    run_case("f30_ragged_extra_cell_bursts", {"part_i_down_proj_energy_30bursts_10agg"}, m30)
    def m31(p: Path) -> None:
        _append_extra_cell(p / "data" / "nanbeige43_3b_ane_down_proj_energy.csv")
        _rehash_manifest(p)
    run_case("f31_ragged_extra_cell_energy_agg", {"part_i_down_proj_energy_30bursts_10agg"}, m31)
    def m32(p: Path) -> None:
        _append_extra_cell(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv")
        _rehash_manifest(p)
    run_case("f32_ragged_extra_cell_accuracy", {"part_i_e_accuracy_and_2p_72rows"}, m32)
    def m33(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_q15_16_22l_inventory.csv", lambda r: r["layer"] == "21" and r["proj"] == "down_proj", "max_f16_l1", "99.9999")
        _rehash_manifest(p)
    run_case("f33_inventory_l1_mismatch", {"part_e_22l_dual_loop_q15_inventory"}, m33)
    def m34(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_q15_16_22l_inventory.csv", lambda r: r["layer"] == "1" and r["proj"] == "down_proj", "crosses_q15_no_bos", "0")
        _rehash_manifest(p)
    run_case("f34_inventory_nobos_flag_tamper", {"part_e_22l_dual_loop_q15_inventory"}, m34)
    def m35(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_q15_16_22l_inventory.csv", lambda r: r["layer"] == "21" and r["proj"] == "down_proj", "worst_row_idx", "123")
        _rehash_manifest(p)
    run_case("f35_inventory_res_row_lock_tamper", {"part_e_22l_dual_loop_q15_inventory"}, m35)
    def m36(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_shape_bandwidth.csv", lambda r: r["shape_name"] == "down_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps", "cpu_ops", "1")
        _rehash_manifest(p)
    run_case("f36_bandwidth_cpu_fallback", {"part_i_shape_bandwidth_40rows"}, m36)
    def m37(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv", lambda r: r["seq_len"] == "1" and r["arm"] == "h512_d512_lut4_g64_out_ps", "gpu_avg_watts", "0.0")
        _rehash_manifest(p)
    run_case("f37_gpu_zero_telemetry_bypass", {"part_i_down_proj_energy_30bursts_10agg"}, m37)
    def m38(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv", lambda r: r["seq_len"] == "1" and r["arm"] == "h512_d512_lut4_g64_out_ps", "gpu_avg_watts", "2.1")
        _rehash_manifest(p)
    run_case("f38_gpu_active_contamination", {"part_i_down_proj_energy_30bursts_10agg"}, m38)
    def m39(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv", lambda r: r["seq_len"] == "64" and r["arm"] == "fp16", "smc_rejected_reads", "1")
        _rehash_manifest(p)
    run_case("f39_burst_rejected_smc_reads", {"part_i_down_proj_energy_30bursts_10agg"}, m39)
    def m40(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv", lambda r: r["seq_len"] == "64" and r["arm"] == "fp16", "output_nonfinite_count", "1")
        _rehash_manifest(p)
    run_case("f40_burst_nonfinite_output", {"part_i_down_proj_energy_30bursts_10agg"}, m40)
    def m41(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_down_proj_energy.csv", lambda r: r["seq_len"] == "64" and r["arm"] == "h512_d512_lut4_g64_out_ps", "pstr_mj_per_call_median", "1.2345")
        _rehash_manifest(p)
    run_case("f41_energy_agg_drift", {"part_i_down_proj_energy_30bursts_10agg"}, m41)
    def m42(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["regime"] == "pass1_290tok", "out_sqnr_db", "60.0")
        _rehash_manifest(p)
    run_case("f42_impossible_60db_sqnr_same_rmse", {"part_i_e_accuracy_and_2p_72rows"}, m42)
    def m43(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["regime"] == "pass1_290tok", "rmse_vs_orig_w", "1.000000e-06")
        _rehash_manifest(p)
    run_case("f43_fake_rmse_1e_6", {"part_i_e_accuracy_and_2p_72rows"}, m43)
    def m44(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L1.down_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel3" and r["regime"] == "pass1_290tok", "q15_bound_combined_2p", "12378.7")
        _rehash_manifest(p)
    run_case("f44_peel3_omitted_combined_q15", {"part_i_e_accuracy_and_2p_72rows"}, m44)
    def m45(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["regime"] == "pass1_290tok", "ane_ops", "12")
        _rehash_manifest(p)
    run_case("f45_peel4_wrong_ane_ops_12", {"part_i_e_accuracy_and_2p_72rows"}, m45)
    def m46(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["regime"] == "pass1_290tok", "rmse_vs_w_hat", "0")
        _rehash_manifest(p)
    run_case("f46_accuracy_zero_rmse_live_ane", {"part_i_e_accuracy_and_2p_72rows"}, m46)

    # 47-56: Canonical README, manifest drop, extra CSV col, nested JSON, unphysical power
    def m47(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("`23/30` bursts", "`30/30` bursts", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f47_readme_rail_sum_count_tamper", {"readme_full_canonical_parity"}, m47)
    def m48(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("| `down_proj` |", " | `down_proj` |", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f48_readme_indented_row", {"readme_full_canonical_parity"}, m48)
    def m49(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8").replace("| --- | --- |", "|:---| --- |", 1), encoding="utf-8")
        _rehash_manifest(p)
    run_case("f49_readme_separator_tamper", {"readme_full_canonical_parity"}, m49)
    def m50(p: Path) -> None:
        f = p / "README.md"
        f.write_text(f.read_text(encoding="utf-8") + "\nANE beats every GPU by 50x.\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f50_readme_added_fake_claim", {"readme_full_canonical_parity"}, m50)
    def m51(p: Path) -> None:
        (p / "src" / "nanbeige43_3b_ane_runner.mm").unlink()
        _rehash_manifest(p)
    run_case("f51_deleted_runner_and_rehashed", {"hygiene_no_unmanifested_files"}, m51)
    def m52(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_shape_bandwidth.csv"
        ls = f.read_text(encoding="utf-8").splitlines()
        f.write_text("\n".join([ls[0] + ",rogue_col"] + [ln + ",0" for ln in ls[1:]]) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f52_extra_csv_column", {"part_i_shape_bandwidth_40rows"}, m52)
    def m53(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["idle_smc_baseline"]["rogue_nested"] = 1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f53_extra_nested_json_key", {"summary_json_and_pins"}, m53)
    def m54(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv", lambda r: r["seq_len"] == "1" and r["arm"] == "fp16", "smc_pstr_w", "0.5")
        _rehash_manifest(p)
    run_case("f54_unphysical_low_pstr_power", {"part_i_down_proj_energy_30bursts_10agg"}, m54)
    def m55(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["kronecker_h8_x_h64_live_ane_check"]["ane_ops"] = 12
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f55_kronecker_ane_ops_12", {"summary_json_and_pins"}, m55)
    def m56(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["runtime_env"]["platform"] = "macOS-13.0.0-arm64-arm-64bit"
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f56_platform_macos_13_mismatch", {"summary_json_and_pins"}, m56)

    # 57-65: Opus R2/R3 near-miss probes (small_bulk W ratio, peak <= bound, triangle-inequality p-invariance,
    # both-ends-together, fp16 W!=W_hat, 2^p peak scaling, L21 p=3 Q15 overflow pin, fabric < dcs, L10 IH-4 pin)
    def m57(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        _edit_csv_first_match(fp, lambda r: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == "10", "rmse_vs_orig_w", "1.274450e-04")
        _edit_csv_first_match(fp, lambda r: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == "10", "out_sqnr_db", "62.856")
        _rehash_manifest(p)
    run_case("f57_small_bulk_h512_50x_orig_w", {"part_i_e_accuracy_and_2p_72rows"}, m57)
    def m58(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "0", "max_ane_pre_unscale", "25000.0")
        _rehash_manifest(p)
    run_case("f58_peel4_peak_exceeds_q15_bound", {"part_i_e_accuracy_and_2p_72rows"}, m58)
    def m59(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        _edit_csv_first_match(fp, lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "2", "rmse_vs_orig_w", "1.321736e-02")
        _edit_csv_first_match(fp, lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "2", "out_sqnr_db", "67.503")
        _rehash_manifest(p)
    run_case("f59_table6_p2_rmse_50x_breaks_p_invariance", {"part_i_e_accuracy_and_2p_72rows"}, m59)
    def m60(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        for pg, new_r, new_db in [
            ("0", "1.600745e-04", "60.875"),
            ("4", "1.592698e-04", "60.919"),
            ("8", "1.593069e-04", "60.917"),
            ("10", "1.593064e-04", "60.917"),
        ]:
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == g, "rmse_vs_orig_w", new_r)
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == g, "out_sqnr_db", new_db)
        _rehash_manifest(p)
    run_case("f60_small_bulk_all_p_40x_together", {"part_i_e_accuracy_and_2p_72rows"}, m60)
    def m61(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        _edit_csv_first_match(fp, lambda r: r["regime"] == "small_bulk_0p01" and r["arm"] == "fp16" and r["p_gain"] == "10", "rmse_vs_orig_w", "7.651838e-06")
        _edit_csv_first_match(fp, lambda r: r["regime"] == "small_bulk_0p01" and r["arm"] == "fp16" and r["p_gain"] == "10", "out_sqnr_db", "87.287")
        _rehash_manifest(p)
    run_case("f61_fp16_p10_w_ne_what", {"part_i_e_accuracy_and_2p_72rows"}, m61)
    def m62(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "0", "max_ane_pre_unscale", "4200.0")
        _rehash_manifest(p)
    run_case("f62_peel4_p0_peak_breaks_2p_scaling", {"part_i_e_accuracy_and_2p_72rows"}, m62)
    def m63(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "3", "q15_16_emul_overflows", "0")
        _rehash_manifest(p)
    run_case("f63_l21_p3_zeroed_q15_overflow", {"part_i_e_accuracy_and_2p_72rows"}, m63)
    def m64(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_shape_bandwidth.csv", lambda r: r["shape_name"] == "down_proj" and r["seq_len"] == "64" and r["arm"] == "h512_d512_lut4_g64_out_ps", "ane0_fabric_rd_mib", "10.0")
        _rehash_manifest(p)
    run_case("f64_fabric_less_than_dcs", {"part_i_shape_bandwidth_40rows"}, m64)
    def m65(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L10.down_proj" and r["arm"] == "ih4_tier2_published", "out_sqnr_db", "30.0")
        _rehash_manifest(p)
    run_case("f65_l10_ih4_30db_inconsistent", {"part_i_e_accuracy_and_2p_72rows"}, m65)

    # 66-80: Dual cross-family (Opus 5.6 + Codex gpt-6.2-sol) W10-V02 R1 regression locks
    def m66(p: Path) -> None:
        (p / "src" / "__pycache__").mkdir()
    run_case("f66_empty_pycache_dir", {"hygiene_no_forbidden_weights_or_tags"}, m66)
    def m67(p: Path) -> None:
        (p / "src" / "win_leak.py").write_text("x = 'C:\\\\" + "Us" + "ers\\\\alice'\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f67_windows_host_path_leak", {"hygiene_zero_host_paths"}, m67)
    def m68(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_q15_16_22l_inventory.csv", lambda r: r["layer"] == "0" and r["proj"] == "q_proj", "worst_row_idx", "0")
        _rehash_manifest(p)
    run_case("f68_non_residual_worst_row_idx_tamper", {"part_e_22l_dual_loop_q15_inventory"}, m68)
    def m69(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        pred = lambda r: r["layer"] == "L21.o_proj" and r["arm"] == "h512_d512_lut4_g64_out_ps"
        for col, val in [
            ("exec_target", "fp64_ref"), ("ane_ops", "0"), ("v022_ez_prods_per_tok", "0.0"),
            ("rmse_vs_w_hat", "0.000000e+00"), ("linf_vs_w_hat", "0.000000e+00"), ("q15_16_emul_sqnr_db", "0.0"),
        ]:
            _edit_csv_first_match(fp, pred, col, val)
        _rehash_manifest(p)
    run_case("f69_exec_target_relabel_live_to_fp64", {"part_i_e_accuracy_and_2p_72rows"}, m69)
    def m70(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == "10", "linf_vs_w_hat", "24.0")
        _rehash_manifest(p)
    run_case("f70_small_bulk_linf_violates_cauchy_schwarz", {"part_i_e_accuracy_and_2p_72rows"}, m70)
    def m71(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        for pg, new_r, new_db in [
            ("0", "1.608555e-03", "40.833"),
            ("4", "1.601056e-03", "40.874"),
            ("8", "1.601062e-03", "40.874"),
            ("10", "1.601062e-03", "40.874"),
        ]:
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "unrot_lut4_g64_out_ps" and r["p_gain"] == g, "rmse_vs_orig_w", new_r)
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "unrot_lut4_g64_out_ps" and r["p_gain"] == g, "out_sqnr_db", new_db)
        _rehash_manifest(p)
    run_case("f71_small_bulk_unrot_cut_50x_all_p", {"part_i_e_accuracy_and_2p_72rows"}, m71)
    def m72(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        for pg, new_r, new_db in [
            ("0", "3.201490e-03", "34.855"),
            ("4", "3.185397e-03", "34.899"),
            ("8", "3.186137e-03", "34.897"),
            ("10", "3.186127e-03", "34.897"),
        ]:
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == g, "rmse_vs_orig_w", new_r)
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["p_gain"] == g, "out_sqnr_db", new_db)
        _rehash_manifest(p)
    run_case("f72_small_bulk_h512_halved_all_p", {"part_i_e_accuracy_and_2p_72rows"}, m72)
    def m73(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["runtime_env"]["torch_version"] = "9.9"
        s["runtime_env"]["platform"] = "macOS-27.99.99-arm64-arm-64bit"
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f73_runtime_env_fake_torch_and_macos", {"summary_json_and_pins"}, m73)
    def m74(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["idle_smc_baseline"]["smc_valid_samples"] = 1014
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f74_idle_smc_samples_1014", {"summary_json_and_pins"}, m74)
    def m75(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["l1_prescale_overflow_fix_check"]["unit_lut_shift0"]["output_nonfinite_count"] = 890880
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f75_l1_ovf_nonfinite_890880", {"summary_json_and_pins"}, m75)
    def m76(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["dual_loop_outlier_analysis"]["L21_down"]["pass1"]["all5bos_output_energy_share_pct"] = -2.61
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f76_l21_neg_bos_energy_share", {"summary_json_and_pins"}, m76)
    def m77(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["dual_loop_outlier_analysis"]["L21_down"]["pass1"]["peak_token_id"] = -1
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f77_l21_peak_token_id_neg1", {"summary_json_and_pins"}, m77)
    def m78(p: Path) -> None:
        f = p / "data" / "nanbeige43_3b_ane_summary.json"
        s = json.loads(f.read_text(encoding="utf-8"))
        s["l21_ingraph_peel_timing"]["S1"]["h512_ingraph_peel4"]["ane0_dcs_rd_mib_median"] = 16.139
        s["l21_ingraph_peel_timing"]["S1"]["peel4_overhead_dcs_mib"] = -0.05
        f.write_text(json.dumps(s) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f78_peel4_negative_dcs_overhead", {"summary_json_and_pins"}, m78)
    def m79(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv"
        pred = lambda r: r["seq_len"] == "1" and r["arm"] == "lut4_per_row" and r["round"] == "1"
        _edit_csv_first_match(fp, pred, "smc_phpc_w", "-500.0")
        _edit_csv_first_match(fp, pred, "smc_pmvr_w", "515.571")
        _rehash_manifest(p)
    run_case("f79_burst_phpc_neg500_pmvr_515", {"part_i_down_proj_energy_30bursts_10agg"}, m79)
    def m80(p: Path) -> None:
        fp_b = p / "data" / "nanbeige43_3b_ane_down_proj_energy_bursts.csv"
        fp_a = p / "data" / "nanbeige43_3b_ane_down_proj_energy.csv"
        idle_pstr = json.loads((p / "data" / "nanbeige43_3b_ane_summary.json").read_text(encoding="utf-8"))["idle_smc_baseline"]["smc_pstr_w"]
        for rnd, new_pstr in [("1", 17.8), ("3", 20.0)]:
            pred = lambda r, k=rnd: r["seq_len"] == "1" and r["arm"] == "h512_d512_lut4_g64_out_ps" and r["round"] == k
            with fp_b.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            row = [r for r in rows if pred(r)][0]
            ips = float(row["throughput_ips"])
            _edit_csv_first_match(fp_b, pred, "smc_pstr_w", f"{new_pstr:.3f}")
            _edit_csv_first_match(fp_b, pred, "pstr_mj_per_call", f"{(new_pstr * 1000.0) / ips:.4f}")
            _edit_csv_first_match(fp_b, pred, "delta_pstr_mj_per_call", f"{(max(new_pstr - idle_pstr, 0.0) * 1000.0) / ips:.4f}")
        with fp_b.open("r", newline="", encoding="utf-8") as f:
            sub = [r for r in csv.DictReader(f) if r["seq_len"] == "1" and r["arm"] == "h512_d512_lut4_g64_out_ps"]
        pmjs = sorted(float(r["pstr_mj_per_call"]) for r in sub)
        pred_a = lambda r: r["seq_len"] == "1" and r["arm"] == "h512_d512_lut4_g64_out_ps"
        _edit_csv_first_match(fp_a, pred_a, "smc_pstr_w_median", f"{statistics.median(float(r['smc_pstr_w']) for r in sub):.3f}")
        _edit_csv_first_match(fp_a, pred_a, "pstr_mj_per_call_median", f"{statistics.median(pmjs):.4f}")
        _edit_csv_first_match(fp_a, pred_a, "pstr_mj_per_call_spread", f"{pmjs[-1] - pmjs[0]:.4f}")
        _edit_csv_first_match(fp_a, pred_a, "delta_pstr_mj_per_call_median", f"{statistics.median(float(r['delta_pstr_mj_per_call']) for r in sub):.4f}")
        _rehash_manifest(p)
    run_case("f80_burst_energy_overlap_claim_broken", {"part_i_down_proj_energy_30bursts_10agg"}, m80)

    # 81-83: W10-V02 R2 Table 6 impossible-value locks (p=3 overflows, Q15.16 SQNR ceiling, M*K product cap)
    def m81(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "3", "q15_16_emul_overflows", "53")
        _rehash_manifest(p)
    run_case("f81_l21_p3_overflows_53", {"part_i_e_accuracy_and_2p_72rows"}, m81)
    def m82(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "3", "q15_16_emul_sqnr_db", "30930.0")
        _rehash_manifest(p)
    run_case("f82_emul_sqnr_30930db", {"part_i_e_accuracy_and_2p_72rows"}, m82)
    def m83(p: Path) -> None:
        fp = p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv"
        for pg, new_ez in [("0", "16828972410.0"), ("4", "2474646070.0"), ("8", "195987840.0"), ("10", "53803280.0")]:
            _edit_csv_first_match(fp, lambda r, g=pg: r["regime"] == "small_bulk_0p01" and r["arm"] == "unrot_lut4_g64_out_ps" and r["p_gain"] == g, "v022_ez_prods_per_tok", new_ez)
        _rehash_manifest(p)
    run_case("f83_ez_prods_exceeds_mk_budget", {"part_i_e_accuracy_and_2p_72rows"}, m83)

    # 84-85: W10-V02 R3 locks (monotonic ez decay with p, raw-byte README parity incl. U+2028 & EOF newline)
    def m84(p: Path) -> None:
        _edit_csv_first_match(p / "data" / "nanbeige43_3b_ane_accuracy_and_2p.csv", lambda r: r["layer"] == "L21.down_proj" and r["regime"] == "pass1_290tok" and r["arm"] == "h512_d512_lut4_g64_out_ps_peel4" and r["p_gain"] == "1", "v022_ez_prods_per_tok", "27571670.0")
        _rehash_manifest(p)
    run_case("f84_ez_prods_rises_with_p", {"part_i_e_accuracy_and_2p_72rows"}, m84)
    def m85(p: Path) -> None:
        f = p / "README.md"
        txt = f.read_text(encoding="utf-8")
        f.write_bytes(txt.replace("\n", "\u2028", 1).rstrip("\n").encode("utf-8"))
        _rehash_manifest(p)
    run_case("f85_readme_u2028_and_no_eof_nl", {"hygiene_lf_only", "readme_full_canonical_parity"}, m85)

    # 86-88: placement probe behind the output-grouped LUT choice
    def edit_probe(p: Path, variant: str, fn: Any) -> None:
        f = p / "data" / "hw_caps_lut_topologies.json"
        rows = json.loads(f.read_text(encoding="utf-8"))
        for r in rows:
            if r["variant"] == variant:
                fn(r)
        f.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        _rehash_manifest(p)
    run_case("f86_probe_input_axis_claims_ane", {"lut_axis_placement_probe_8rows"}, lambda p: edit_probe(p, "lut4_g64_in", lambda r: r["counts"].update(ANE=1, CPU=0)))
    run_case("f87_probe_dram_disagrees_with_placement", {"lut_axis_placement_probe_8rows"}, lambda p: edit_probe(p, "lut4_g64_in", lambda r: r.update(ane0_dcs_rd_mib=78.0, cpu_dcs_rd_mib=0.1)))
    run_case("f88_probe_latency_not_in_readme", {"readme_full_canonical_parity"}, lambda p: edit_probe(p, "lut4_g64_in", lambda r: r.update(p50_us=1200.0)))

    all_caught = all(r["caught"] for r in results)
    return {
        "fault_test_all_caught": all_caught,
        "caught": sum(1 for r in results if r["caught"]),
        "total": len(results),
        "cases": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--fault-test", action="store_true")
    ap.add_argument("--render-readme", action="store_true")
    args = ap.parse_args()

    root = args.root.resolve()
    if args.render_readme:
        data = root / "data"
        summary = _loads_json_no_dupes((data / "nanbeige43_3b_ane_summary.json").read_text(encoding="utf-8"))
        _, inv_rows, _ = _read_csv_strict(data / "nanbeige43_3b_q15_16_22l_inventory.csv")
        _, bw_rows, _ = _read_csv_strict(data / "nanbeige43_3b_ane_shape_bandwidth.csv")
        _, bu_rows, _ = _read_csv_strict(data / "nanbeige43_3b_ane_down_proj_energy_bursts.csv")
        _, ag_rows, _ = _read_csv_strict(data / "nanbeige43_3b_ane_down_proj_energy.csv")
        _, acc_rows, _ = _read_csv_strict(data / "nanbeige43_3b_ane_accuracy_and_2p.csv")
        bw_map = {(r["shape_name"], int(r["seq_len"]), r["arm"]): r for r in bw_rows}
        ag_map = {(int(r["seq_len"]), r["arm"]): r for r in ag_rows}
        acc_map = {(r["layer"], r["regime"], r["arm"], int(r["p_gain"])): r for r in acc_rows}
        rs_gt_pstr = sum(1 for r in bu_rows if _finite_float(r["smc_rail_sum_phpc_pmvr_w"]) > _finite_float(r["smc_pstr_w"]))
        sys.stdout.write(render_canonical_readme(summary, inv_rows, bw_map, bu_rows, ag_map, acc_map, (rs_gt_pstr, len(bu_rows)), load_lut_probe(root)))
        return 0

    if args.fault_test:
        res = run_fault_tests(root)
        payload = json.dumps(res, indent=2, sort_keys=True) + "\n"
        sys.stdout.write(payload)
        return 0 if res["fault_test_all_caught"] else 1

    res = run_all_checks(root)
    payload = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out_json is not None:
        args.out_json.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
