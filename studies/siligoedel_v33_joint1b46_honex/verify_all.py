#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed offline verification suite for SiliGoedel-V3.2 + Joint1b x 4/6 + Hone-X 24B.

Pure Python standard library only (zero third-party imports, zero bare assert statements).
Safe under python3 -I -B, python3 -I -O -B, and python3 -I -B -W error.

Independently verifies:
  1. File hygiene, UTF-8/LF integrity, zero symlinks, zero bare AST asserts, zero host paths,
     zero secrets, and zero internal tracking identifiers across the study tree.
  2. Cryptographic manifest parity against SHA256SUMS (complete bijective coverage of every
     file in the study directory) plus internal canonical-JSON receipt_sha256 seals on
     FINAL_EXPERIMENT_RECEIPT.json and SQNR_PER_LAYER_AUDIT.json.
  3. Bit-exact algebraic properties of Hone-X 24B (8 golden FNV-1a traces, 162-point fshr64
     grid hash eeaccccef9d6e36d, 24-byte state round-trip, and exact rational budget theorem).
  4. Bit-exact algebraic properties of Joint1b x 4/6 NVFP4 (Walsh equal-multiset permutation
     witness, FWHT-16 involution and Parseval energy conservation, E2M1/UE4M3 round-trips,
     exact bit-widths 89/16 = 5.5625 bpw and 72/16 = 4.5 bpw).
  5. Complete zero-shared-code recomputation of every empirical metric in the H200 receipts:
     - 400-matrix per-layer SQNR, rel_RMSE, bypass/sel4 fractions, packed bytes, compression
       ratio, LoRA merge counts, and cross-file equality with SQNR_PER_LAYER_AUDIT.json.
     - WikiText-2 held-out perplexity identity ppl == exp(mean_nll) across all 5 evaluated arms.
     - 8-arm live autoregressive Lean 4.36.0 (leanchecker --fresh []) Pass@1 counts, exact
       Wilson 95% CIs, module sums, error-code sums, 0 axiom violations, 0/0/0 dataset overlap.
     - All 7 preregistered exact two-sided McNemar tests and step-down Holm-Bonferroni
       adjusted p-values recomputed in exact fractions.Fraction arithmetic from pass1_record_ids.
     - Arm telemetry, zero-peeking verification, Hone-X 24B live budget ceiling in exact
       fractions.Fraction, and 10 Hz NVML energy arithmetic + mandatory thermal/Landauer
       disclaimers across all 8 arms.
     - Teacher-forced gold-proof diagnostics (4,208 tokens, flip recall/precision/lift,
       rational budget verification).
     - Exact recomputation of all 3 preregistered decision gates, confirming honest NO-PUBLISH
       (Gate 1 PASS, Gate 2 PASS, Gate 3 FAIL).
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple


class VerificationError(RuntimeError):
    """Raised when any fail-closed verification invariant fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def approx(a: float, b: float, tol: float, label: str) -> None:
    if not (math.isfinite(a) and math.isfinite(b)):
        raise VerificationError(f"{label}: non-finite value ({a}, {b})")
    if abs(a - b) > tol:
        raise VerificationError(f"{label}: got {a}, expected {b} (|diff|={abs(a - b)} > {tol})")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_module_from_path(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    require(spec is not None and spec.loader is not None, f"cannot load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_hygiene_and_ast(study_dir: Path) -> Dict[str, int]:
    """Audit all study files for CRLF, symlinks, bare asserts, host paths, secrets, internal IDs."""
    slash = chr(47)
    dash = chr(45)
    rx_host = re.compile(
        "(?:" + slash + "ho" + "me" + slash + "|" + slash + "Us" + "ers" + slash + r")[A-Za-z0-9._-]+"
    )
    rx_secret = re.compile(
        r"(?:hf" + "_" + r"[A-Za-z0-9]{20,}|ghp" + "_" + r"[A-Za-z0-9]{20,}|sk" + dash + r"[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY)"
    )
    rx_internal = re.compile(
        r"\b(?:"
        + "Tr" + r"ack\s+S\d+"
        + "|" + "EX" + "P" + dash + r"[A-Z0-9][A-Z0-9_-]*"
        + "|" + "K" + "G" + dash + r"\d+"
        + "|" + "SO" + "P" + dash + r"\d+[a-z]?"
        + "|" + "C" + "S" + dash + r"\d+"
        + "|" + "AUD" + "IT" + dash + r"[A-Z0-9][A-Z0-9_-]*"
        + "|" + "LP" + "I" + dash + r"\d+[a-z]?"
        + "|" + "lp" + r"i\d+[a-z]?"
        + r")\b",
        re.IGNORECASE,
    )
    rx_issue_internal = re.compile(r"#" + r"45\d\d\b")

    files = sorted(p for p in study_dir.rglob("*") if p.exists() or p.is_symlink())
    require(len(files) > 0, f"empty study directory: {study_dir}")

    n_files = 0
    n_py = 0
    for p in files:
        require(not p.is_symlink(), f"symlink forbidden: {p}")
        if p.is_dir():
            require(p.name != "__pycache__", f"__pycache__ directory forbidden: {p}")
            continue
        require(p.is_file(), f"unexpected non-regular file: {p}")
        rel = p.relative_to(study_dir).as_posix()
        n_files += 1
        raw = p.read_bytes()
        require(b"\r" not in raw, f"CRLF forbidden in {rel}")
        txt = raw.decode("utf-8")

        m_host = rx_host.search(txt)
        require(m_host is None, f"host path forbidden in {rel}: {m_host.group(0) if m_host else ''}")
        m_sec = rx_secret.search(txt)
        require(m_sec is None, f"secret pattern forbidden in {rel}")
        m_int = rx_internal.search(txt)
        require(m_int is None, f"internal identifier forbidden in {rel}: {m_int.group(0) if m_int else ''}")
        m_iss = rx_issue_internal.search(txt)
        require(m_iss is None, f"internal issue reference forbidden in {rel}")

        if p.suffix == ".py":
            n_py += 1
            tree = ast.parse(txt, filename=rel)
            for node in ast.walk(tree):
                require(
                    not isinstance(node, ast.Assert),
                    f"bare assert statement forbidden in {rel}:{getattr(node, 'lineno', 0)}",
                )

    require(n_py >= 5, f"expected at least 5 Python files, got {n_py}")
    return {"files_checked": n_files, "python_files_checked": n_py}


def check_sha256sums(study_dir: Path) -> Dict[str, Any]:
    """Verify SHA256SUMS covers every file in study_dir bijectively with exact hashes."""
    manifest = study_dir / "SHA256SUMS"
    require(manifest.is_file(), f"missing SHA256SUMS at {manifest}")
    lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require(len(lines) >= 8, f"too few entries in SHA256SUMS: {len(lines)}")

    listed: Dict[str, str] = {}
    for ln in lines:
        parts = ln.split("  ", 1)
        require(len(parts) == 2, f"malformed SHA256SUMS line (need two spaces): {ln!r}")
        digest, rel = parts
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"invalid sha256: {digest!r}")
        require(not rel.startswith("/") and ".." not in Path(rel).parts, f"unsafe path in SHA256SUMS: {rel!r}")
        require(rel != "SHA256SUMS", "SHA256SUMS must not list itself")
        require(rel not in listed, f"duplicate entry in SHA256SUMS: {rel}")
        listed[rel] = digest

    actual_files = sorted(
        p.relative_to(study_dir).as_posix()
        for p in study_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    )
    require(
        sorted(listed.keys()) == actual_files,
        f"SHA256SUMS file set mismatch: missing={sorted(set(actual_files) - set(listed))} extra={sorted(set(listed) - set(actual_files))}",
    )

    for rel, expected_sha in listed.items():
        got = sha256_file(study_dir / rel)
        require(got == expected_sha, f"SHA-256 mismatch for {rel}: got {got}, expected {expected_sha}")

    return {"manifest_entries": len(listed)}


def verify_sealed_json(path: Path) -> Tuple[Dict[str, Any], str]:
    require(path.is_file(), f"missing receipt: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(data, dict), f"receipt must be JSON object: {path}")
    claimed = data.get("receipt_sha256")
    require(isinstance(claimed, str) and len(claimed) == 64, f"invalid receipt_sha256 in {path.name}")
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    recomputed = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    require(
        recomputed == claimed,
        f"receipt_sha256 mismatch in {path.name}: got {recomputed}, claimed {claimed}",
    )
    return data, recomputed


def check_honex24_algebra(study_dir: Path) -> Dict[str, Any]:
    mod = load_module_from_path("_verify_honex_24b_ctrl", study_dir / "honex_24b_ctrl.py")
    res = mod.verify_honex24_golden_parity()
    require(res.get("passed") is True, "verify_honex24_golden_parity did not return passed=True")
    require(res.get("fshr64_grid_fnv64") == "eeaccccef9d6e36d", "unexpected fshr64 grid hash")
    require(res.get("sizeof_state_bytes") == 24, "Hone-X state must be exactly 24 bytes")
    require(res.get("cases_verified") == 8, "expected 8 golden Hone-X traces")

    # Independent adversarial burst + pack/unpack round-trip check
    cfg = mod.HoneX24Config(p_star_q16=mod.P10_Q16)
    ctrl = mod.HoneX24TubeGuardController(cfg=cfg, tau0_q32=1610612736)
    margins = [0.0] * 64 + [12.0] * 128 + [0.125] * 64 + [0.5] * 128
    for m in margins:
        ctrl.decide_and_update_margin(m)
    packed = ctrl.state.to_bytes_24()
    require(len(packed) == 24, "packed state length must be 24")
    unpacked = mod.HoneX24State.from_bytes_24(packed)
    require(unpacked == ctrl.state, "24-byte state pack/unpack mismatch")

    p_star = Fraction(cfg.p_star_q16, 1 << 16)
    d_hard = Fraction(cfg.d_hard_q32, 1 << 32)
    upper = p_star * len(margins) + d_hard + (1 - p_star)
    require(Fraction(ctrl.escalated, 1) <= upper, "rational budget ceiling violated on adversarial burst")
    return {
        "golden_cases": res["cases_verified"],
        "fshr64_grid_fnv64": res["fshr64_grid_fnv64"],
        "adversarial_escalated": ctrl.escalated,
    }


def check_joint1b46_algebra(study_dir: Path) -> Dict[str, Any]:
    mod = load_module_from_path("_verify_quant_joint1b46_core", study_dir / "quant_joint1b46_core.py")
    require(Fraction(89, 16) == Fraction(str(mod.bpw_for_scheme("joint1b_46"))), "joint1b_46 bpw must be 89/16")
    require(Fraction(72, 16) == Fraction(str(mod.bpw_for_scheme("plain_nvfp4"))), "plain_nvfp4 bpw must be 72/16")

    # E2M1 all 16 nibble codes round-trip
    for nib in range(16):
        val = mod.e2m1_nibble_to_float(nib)
        back = mod.float_to_e2m1_nibble(val)
        if nib == 8:
            # -0.0 maps to +0.0 nibble 0
            require(back == 0 and val == 0.0, f"unexpected -0.0 mapping: {val}, {back}")
        else:
            require(back == nib, f"E2M1 round-trip failed for nibble {nib}: got {back}")

    # UE4M3 monotonicity & max code 0x7E -> 448.0
    prev = -1.0
    for code in range(0x7F):
        v = mod.ue4m3_to_float(code)
        require(v > prev, f"UE4M3 non-monotonic at code {code}: {v} <= {prev}")
        prev = v
    approx(mod.ue4m3_to_float(0x7E), 448.0, 1e-6, "UE4M3 max code")

    # FWHT-16 involution and Parseval energy conservation
    vec = [float(((i * 7 + 3) % 11) - 5) * 0.375 for i in range(16)]
    w = mod.fwht16_f32(vec)
    inv = mod.fwht16_f32(w)
    for idx in range(16):
        approx(inv[idx], vec[idx], 1e-5, f"FWHT-16 involution[{idx}]")
    e_in = sum(x * x for x in vec)
    e_out = sum(y * y for y in w)
    approx(e_out, e_in, 1e-4, "FWHT-16 Parseval energy")

    # Walsh equal-multiset permutation witness
    witness = mod.verify_walsh_permutation_witness()
    require(witness.get("bypass_a") is False and witness.get("bypass_b") is True, "Walsh bypass asymmetry failed")
    require(
        float(witness["sse_joint1b_46"]) < float(witness["sse_adaptive_46"]) < float(witness["sse_mcfwht16"]),
        f"Walsh witness MSE dominance failed: {witness}",
    )
    return {
        "walsh_witness_passed": True,
        "sse_joint1b_46": round(float(witness["sse_joint1b_46"]), 6),
        "sse_adaptive_46": round(float(witness["sse_adaptive_46"]), 6),
    }


def exact_wilson_95(k: int, n: int) -> Tuple[float, float, float]:
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def exact_mcnemar_rational(a_only: int, b_only: int) -> Fraction:
    n = a_only + b_only
    if n == 0:
        return Fraction(1, 1)
    k = min(a_only, b_only)
    num = sum(math.comb(n, i) for i in range(k + 1))
    p = Fraction(2 * num, 1 << n)
    return p if p < 1 else Fraction(1, 1)


def exact_holm_bonferroni_rational(pvals: Mapping[str, Fraction]) -> Dict[str, Fraction]:
    ordered = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    out: Dict[str, Fraction] = {}
    running = Fraction(0, 1)
    for idx, (k, p) in enumerate(ordered):
        adj = p * (m - idx)
        if adj > 1:
            adj = Fraction(1, 1)
        if adj > running:
            running = adj
        out[k] = running
    return out


def check_receipts_and_metrics(study_dir: Path) -> Dict[str, Any]:
    receipts_dir = study_dir / "receipts"
    final_rec, final_sha = verify_sealed_json(receipts_dir / "FINAL_EXPERIMENT_RECEIPT.json")
    sqnr_rec, sqnr_sha = verify_sealed_json(receipts_dir / "SQNR_PER_LAYER_AUDIT.json")

    require(final_rec.get("schema_version") == "siligoedel-v33-joint1b46-honex-v1", "unexpected final schema")
    require(sqnr_rec.get("schema_version") == "siligoedel-v33-sqnr-per-layer-v1", "unexpected sqnr schema")
    require(
        final_rec.get("sqnr_per_layer_audit_sha256") == sqnr_sha,
        "sqnr_per_layer_audit_sha256 cross-reference mismatch",
    )

    # Lineage & dataset zero-overlap invariants
    lin = final_rec["lineage"]
    require(lin["flagship_repo"] == "ahrazzle/SiliGoedel-V3.2", "unexpected flagship_repo")
    require(lin["upstream_base_repo"] == "PrincetonPLI/Goedel-Prover-V3", "unexpected upstream_base_repo")
    require(lin["vit_tensors_stripped"] == 333, "expected 333 stripped vision tensors")
    ds = final_rec["datasets"]
    require(ds["dev_test_cal_overlap"] == [0, 0, 0], f"dataset leakage detected: {ds['dev_test_cal_overlap']}")
    st0 = final_rec["stage0_dev_calibration"]
    require(st0["dev_test_overlap"] == 0, "stage0 dev/test overlap must be 0")
    require(st0["n_dev_theorems"] == 16 and st0["n_dev_tokens"] == 3642, "unexpected stage0 dev counts")
    require(st0["tau0_q32_5"] == int(round(st0["tau0_5_float"] * (1 << 32))), "tau0_q32_5 mismatch")
    require(st0["tau0_q32_10"] == int(round(st0["tau0_10_float"] * (1 << 32))), "tau0_q32_10 mismatch")

    # 1. Per-layer SQNR & compression audit across 400 matrices x 3 quantized arms
    expected_q_arms = {
        "Arm_1_Stock_Joint1b46": ("joint1b_46", 5.5625, 0),
        "Arm_2_V32Sleep_PlainNVFP4": ("plain_nvfp4", 4.5, 192),
        "Arm_3_V32Sleep_Joint1b46": ("joint1b_46", 5.5625, 192),
    }
    require(set(sqnr_rec["arms"].keys()) == set(expected_q_arms.keys()), "SQNR arms set mismatch")
    require(set(final_rec["sqnr_summary_by_arm"].keys()) == set(expected_q_arms.keys()), "final SQNR arms set mismatch")

    for arm_name, (exp_scheme, exp_bpw, exp_lora) in expected_q_arms.items():
        arm_audit = sqnr_rec["arms"][arm_name]
        summary = arm_audit["summary"]
        per_layer = arm_audit["per_layer"]
        require(summary == final_rec["sqnr_summary_by_arm"][arm_name], f"SQNR summary mismatch for {arm_name}")
        require(summary["scheme"] == exp_scheme, f"{arm_name}: scheme mismatch")
        require(summary["effective_bpw_linear"] == exp_bpw, f"{arm_name}: bpw mismatch")
        require(summary["lora_merged_count"] == exp_lora, f"{arm_name}: lora_merged_count mismatch")
        require(len(per_layer) == 400 and summary["n_quantized_matrices"] == 400, f"{arm_name}: expected 400 matrices")

        tot_params = 0
        tot_packed = 0
        w_bypass = 0.0
        w_sel4 = 0.0
        group_counts: Dict[str, int] = {}
        group_params: Dict[str, int] = {}
        group_packed: Dict[str, int] = {}
        for row in per_layer:
            shape = row["shape"]
            require(isinstance(shape, list) and len(shape) == 2 and shape[0] > 0 and shape[1] > 0, f"bad shape: {shape}")
            n_p = int(shape[0]) * int(shape[1])
            tot_params += n_p
            tot_packed += int(row["packed_bytes"])
            w_bypass += float(row["bypass_frac"]) * n_p
            w_sel4 += float(row["sel4_frac"]) * n_p
            rel_rmse = float(row["rel_rmse"])
            require(rel_rmse > 0.0, f"non-positive rel_rmse in {arm_name}/{row['name']}")
            approx(float(row["sqnr_db"]), -20.0 * math.log10(rel_rmse), 0.002, f"{arm_name}/{row['name']} sqnr")
            grp = str(row["group"])
            group_counts[grp] = group_counts.get(grp, 0) + 1
            group_params[grp] = group_params.get(grp, 0) + n_p
            group_packed[grp] = group_packed.get(grp, 0) + int(row["packed_bytes"])

        require(tot_params == 24_326_963_200, f"{arm_name}: unexpected quantized_params {tot_params}")
        require(summary["quantized_params"] == tot_params, f"{arm_name}: quantized_params mismatch")
        require(summary["bf16_linear_bytes"] == 2 * tot_params, f"{arm_name}: bf16_linear_bytes mismatch")
        require(summary["packed_linear_bytes"] == tot_packed, f"{arm_name}: packed_linear_bytes mismatch")
        approx(
            summary["linear_compression_ratio_vs_bf16"],
            (2 * tot_params) / float(tot_packed),
            1e-4,
            f"{arm_name} compression ratio",
        )
        approx(summary["overall_bypass_frac"], w_bypass / float(tot_params), 1e-4, f"{arm_name} bypass_frac")
        approx(summary["overall_sel4_frac"], w_sel4 / float(tot_params), 1e-4, f"{arm_name} sel4_frac")
        approx(
            summary["overall_sqnr_db"],
            -20.0 * math.log10(float(summary["overall_rel_rmse"])),
            0.002,
            f"{arm_name} overall sqnr",
        )

        # Verify by_group aggregation
        by_group = summary["by_group"]
        require(set(by_group.keys()) == set(group_counts.keys()), f"{arm_name}: by_group keys mismatch")
        for grp, ginfo in by_group.items():
            require(ginfo["n_matrices"] == group_counts[grp], f"{arm_name}/{grp}: n_matrices mismatch")
            require(ginfo["n_params"] == group_params[grp], f"{arm_name}/{grp}: n_params mismatch")
            require(ginfo["packed_bytes"] == group_packed[grp], f"{arm_name}/{grp}: packed_bytes mismatch")
            approx(
                ginfo["sqnr_db"],
                -20.0 * math.log10(float(ginfo["rel_rmse"])),
                0.002,
                f"{arm_name}/{grp} sqnr",
            )

    # 2. WikiText-2 PPL verification across 5 arms
    wt2 = final_rec["wikitext2_ppl_by_arm"]
    expected_wt2_arms = {
        "Arm_0s_Stock_BF16",
        "Arm_0_V32Sleep_BF16",
        "Arm_1_Stock_Joint1b46",
        "Arm_2_V32Sleep_PlainNVFP4",
        "Arm_3_V32Sleep_Joint1b46",
    }
    require(set(wt2.keys()) == expected_wt2_arms, "unexpected wikitext2 arm set")
    for arm_name, winfo in wt2.items():
        require(winfo["nan_inf_batches"] == 0, f"{arm_name}: NaN/Inf batches in WT2")
        require(winfo["n_chunks"] == 64 and winfo["seq_len"] == 512 and winfo["predicted_tokens"] == 32704, f"{arm_name}: WT2 counts")
        approx(float(winfo["ppl"]), math.exp(float(winfo["mean_nll"])), 1e-4, f"{arm_name} WT2 ppl=exp(nll)")
    require(
        wt2["Arm_3_V32Sleep_Joint1b46"]["ppl"] < wt2["Arm_2_V32Sleep_PlainNVFP4"]["ppl"],
        "Arm 3 WT2 PPL must beat Arm 2 Plain NVFP4",
    )
    require(
        wt2["Arm_3_V32Sleep_Joint1b46"]["ppl"] < wt2["Arm_1_Stock_Joint1b46"]["ppl"],
        "Arm 3 WT2 PPL must beat Arm 1 Stock Joint1b46",
    )

    # 3. Live Lean 4.36.0 verification audit (8 arms x 80 theorems = 640 graded proofs)
    lv = final_rec["lean436_verification"]
    require(lv["total_rows_graded"] == 640, f"expected 640 graded rows, got {lv['total_rows_graded']}")
    require(lv["total_axiom_violations"] == 0, f"axiom violations must be 0, got {lv['total_axiom_violations']}")
    all_8_arms = [
        "Arm_0s_Stock_BF16",
        "Arm_0_V32Sleep_BF16",
        "Arm_1_Stock_Joint1b46",
        "Arm_2_V32Sleep_PlainNVFP4",
        "Arm_3_V32Sleep_Joint1b46",
        "Arm_4_V32Sleep_Joint1b46_HoneX24_5pct",
        "Arm_5_V32Sleep_Joint1b46_HoneX24_10pct",
        "Arm_6_V32Sleep_Joint1b46_Random10_Null",
    ]
    s_arm = lv["summary_by_arm"]
    require(set(s_arm.keys()) == set(all_8_arms), "summary_by_arm keys mismatch")
    pass1_sets: Dict[str, Set[str]] = {}
    for arm_name in all_8_arms:
        info = s_arm[arm_name]
        n_thm = int(info["n_theorems"])
        require(n_thm == 80, f"{arm_name}: expected 80 theorems, got {n_thm}")
        ids = info["pass1_record_ids"]
        require(isinstance(ids, list) and len(ids) == len(set(ids)), f"{arm_name}: duplicate pass1_record_ids")
        k = int(info["pass_at_1_count"])
        require(k == len(ids), f"{arm_name}: pass_at_1_count != len(pass1_record_ids)")
        require(k + int(info["compiler_rejected_count"]) == n_thm, f"{arm_name}: pass+reject != 80")
        err_counts = info["error_code_counts"]
        require(sum(int(v) for v in err_counts.values()) == n_thm, f"{arm_name}: error_code_counts sum != 80")
        require(int(err_counts.get("OK", -1)) == k, f"{arm_name}: error_code_counts[OK] != pass_at_1_count")
        by_mod = info["by_module"]
        require(sum(int(m["pass1"]) for m in by_mod.values()) == k, f"{arm_name}: by_module pass1 sum != k")
        require(sum(int(m["total"]) for m in by_mod.values()) == n_thm, f"{arm_name}: by_module total sum != 80")
        exp_rate, exp_lo, exp_hi = exact_wilson_95(k, n_thm)
        approx(float(info["pass_at_1_rate"]), exp_rate, 1e-6, f"{arm_name} pass_at_1_rate")
        ci = info["pass_at_1_ci95"]
        require(isinstance(ci, list) and len(ci) == 2, f"{arm_name}: malformed Wilson CI")
        approx(float(ci[0]), exp_lo, 1e-6, f"{arm_name} Wilson CI low")
        approx(float(ci[1]), exp_hi, 1e-6, f"{arm_name} Wilson CI high")
        pass1_sets[arm_name] = set(ids)

    # 4. Exact two-sided McNemar + Holm-Bonferroni recomputed in fractions.Fraction
    mc = final_rec["mcnemar_holm_comparisons"]
    require(len(mc) == 7, f"expected 7 McNemar comparisons, got {len(mc)}")
    raw_pvals_q: Dict[str, Fraction] = {}
    for cmp_name, row in mc.items():
        arm_a = row["arm_a"]
        arm_b = row["arm_b"]
        require(arm_a in pass1_sets and arm_b in pass1_sets, f"unknown arm in McNemar {cmp_name}")
        a_only = len(pass1_sets[arm_a] - pass1_sets[arm_b])
        b_only = len(pass1_sets[arm_b] - pass1_sets[arm_a])
        require(int(row["a_only"]) == a_only, f"{cmp_name}: a_only mismatch ({row['a_only']} vs {a_only})")
        require(int(row["b_only"]) == b_only, f"{cmp_name}: b_only mismatch ({row['b_only']} vs {b_only})")
        require(int(row["n_discordant"]) == a_only + b_only, f"{cmp_name}: n_discordant mismatch")
        require(int(row["net_delta"]) == a_only - b_only, f"{cmp_name}: net_delta mismatch")
        p_q = exact_mcnemar_rational(a_only, b_only)
        raw_pvals_q[cmp_name] = p_q
        approx(float(row["p_two_sided"]), float(p_q), 1e-8, f"{cmp_name} p_two_sided")

    holm_q = exact_holm_bonferroni_rational(raw_pvals_q)
    for cmp_name, row in mc.items():
        approx(float(row["p_holm_bonferroni"]), float(holm_q[cmp_name]), 1e-8, f"{cmp_name} p_holm_bonferroni")

    # 5. Telemetry, zero-peeking, Hone-X 24B rational budget ceiling, and 10 Hz NVML audit
    tel = final_rec["arm_telemetry"]
    require(set(tel.keys()) == set(all_8_arms), "arm_telemetry keys mismatch")
    top_disc = str(final_rec.get("nvml_methodology_disclaimer", ""))
    for required_phrase in (
        "Energy readings are not guaranteed to be consistent",
        "10 Hz",
        "2.87e-21 J/bit",
    ):
        require(required_phrase in top_disc, f"missing mandatory NVML/Landauer disclaimer phrase: {required_phrase!r}")

    for arm_name in all_8_arms:
        t = tel[arm_name]
        require(t["zero_peeking_verified"] is True, f"{arm_name}: zero_peeking_verified must be True")
        require(t["nan_inf_detected"] == 0, f"{arm_name}: nan_inf_detected must be 0")
        require(t["n_theorems"] == 80, f"{arm_name}: n_theorems must be 80")
        steps = int(t["total_decode_steps"])
        require(steps == int(t["total_gen_tokens"]) and steps > 0, f"{arm_name}: decode steps mismatch")
        esc = int(t["escalated_steps"])
        approx(float(t["empirical_escalation_rate"]), esc / float(steps), 1e-6, f"{arm_name} esc rate")
        if esc > 0:
            approx(
                float(t["escalated_change_rate"]),
                int(t["escalated_token_changed"]) / float(esc),
                1e-6,
                f"{arm_name} esc change rate",
            )
            require(int(t["fp_catchup_calls"]) == esc, f"{arm_name}: fp_catchup_calls != escalated_steps")

        if "honex24_controller" in t:
            hc = t["honex24_controller"]
            require(hc["state_bytes"] == 24, f"{arm_name}: Hone-X state_bytes must be 24")
            require(len(bytes.fromhex(hc["state_final_hex_24b"])) == 24, f"{arm_name}: state_final_hex_24b != 24 bytes")
            require(int(hc["steps"]) == steps and int(hc["escalated"]) == esc, f"{arm_name}: Hone-X step/esc mismatch")
            cfg = hc["config"]
            p_star = Fraction(int(cfg["p_star_q16"]), 1 << 16)
            d_hard = Fraction(int(cfg["d_hard_q32"]), 1 << 32)
            ub = p_star * steps + d_hard + (1 - p_star)
            bt = hc["unconditional_budget_theorem"]
            require(bt["passed"] is True, f"{arm_name}: unconditional budget theorem failed")
            require(Fraction(esc, 1) <= ub, f"{arm_name}: escalated {esc} exceeds rational ceiling {float(ub)}")
            approx(float(bt["upper_bound_exact_float"]), float(ub), 1e-5, f"{arm_name} budget upper bound")

        nv = t["nvml"]
        require(nv["nvml_available"] is True, f"{arm_name}: NVML must be available")
        require(float(nv["nvml_sample_hz"]) == 10.0, f"{arm_name}: NVML must sample at 10 Hz")
        require(int(nv["nvml_samples"]) > 0, f"{arm_name}: NVML samples must be > 0")
        require(
            nv["energy_power_status"] == "UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK",
            f"{arm_name}: missing uncontrolled-cloud status tag",
        )
        require(nv["nvml_methodology_disclaimer"] == top_disc, f"{arm_name}: NVML disclaimer mismatch")
        require(float(nv["nvml_avg_power_w"]) > 0.0, f"{arm_name}: non-positive avg power")
        require(float(nv["nvml_peak_power_w"]) >= float(nv["nvml_avg_power_w"]), f"{arm_name}: peak < avg power")
        ej = float(nv["energy_j_total"])
        ntok = int(nv["total_tokens"])
        require(ntok == steps, f"{arm_name}: NVML total_tokens != decode_steps")
        approx(float(nv["energy_wh_run"]), ej / 3600.0, 1e-4, f"{arm_name} energy_wh_run")
        approx(float(nv["energy_j_per_tok"]), ej / float(ntok), 1e-5, f"{arm_name} energy_j_per_tok")
        approx(float(nv["energy_tok_per_j"]), float(ntok) / ej, 1e-3, f"{arm_name} energy_tok_per_j")

    # 6. Teacher-forced gold-proof diagnostics (4,208 tokens)
    tf = final_rec["teacher_forced_gold_proof_diagnostics"]
    require(int(tf["total_proof_tokens"]) == 4208, "expected 4208 gold proof tokens")
    for arm_name in ("Arm_2_V32Sleep_PlainNVFP4", "Arm_3_V32Sleep_Joint1b46"):
        d = tf[arm_name]
        n_tok = int(d["n_tokens"])
        flips = int(d["total_flips_vs_arm0_bf16"])
        require(n_tok == 4208 and flips > 0, f"{arm_name}: unexpected teacher-forced counts")
        flip_rate = flips / float(n_tok)
        approx(float(d["flip_rate_vs_arm0_bf16"]), flip_rate, 1e-6, f"{arm_name} tf flip_rate")
        require(0.95 < float(d["neg_margin_flip_auroc"]) <= 1.0, f"{arm_name}: unexpected AUROC")
        for key in ("honex24_5pct_teacher_forced", "honex24_10pct_teacher_forced", "random_10pct_matched_null"):
            sub = d[key]
            esc_t = int(sub["escalated_tokens"])
            caught = int(sub["true_flips_caught"])
            require(int(sub["total_flips"]) == flips, f"{arm_name}/{key}: total_flips mismatch")
            approx(float(sub["escalation_rate"]), esc_t / float(n_tok), 1e-6, f"{arm_name}/{key} esc rate")
            approx(float(sub["flip_recall"]), caught / float(flips), 1e-6, f"{arm_name}/{key} recall")
            prec = caught / float(esc_t)
            approx(float(sub["flip_precision"]), prec, 1e-6, f"{arm_name}/{key} precision")
            if "precision_lift_vs_base" in sub:
                approx(float(sub["precision_lift_vs_base"]), prec / flip_rate, 1e-3, f"{arm_name}/{key} lift")
            if "controller" in sub:
                c = sub["controller"]
                cfg = c["config"]
                p_star = Fraction(int(cfg["p_star_q16"]), 1 << 16)
                d_hard = Fraction(int(cfg["d_hard_q32"]), 1 << 32)
                ub = p_star * n_tok + d_hard + (1 - p_star)
                require(c["unconditional_budget_theorem"]["passed"] is True, f"{arm_name}/{key}: budget failed")
                require(Fraction(esc_t, 1) <= ub, f"{arm_name}/{key}: rational budget exceeded")

    # 7. Preregistered Decision Gates (including honest NO-PUBLISH enforcement)
    kg = final_rec["kill_gates"]
    p0 = int(s_arm["Arm_0_V32Sleep_BF16"]["pass_at_1_count"])
    p0s = int(s_arm["Arm_0s_Stock_BF16"]["pass_at_1_count"])
    p1 = int(s_arm["Arm_1_Stock_Joint1b46"]["pass_at_1_count"])
    p2 = int(s_arm["Arm_2_V32Sleep_PlainNVFP4"]["pass_at_1_count"])
    p3 = int(s_arm["Arm_3_V32Sleep_Joint1b46"]["pass_at_1_count"])
    p4 = int(s_arm["Arm_4_V32Sleep_Joint1b46_HoneX24_5pct"]["pass_at_1_count"])
    p5 = int(s_arm["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"]["pass_at_1_count"])
    p6 = int(s_arm["Arm_6_V32Sleep_Joint1b46_Random10_Null"]["pass_at_1_count"])
    sqnr3 = float(final_rec["sqnr_summary_by_arm"]["Arm_3_V32Sleep_Joint1b46"]["overall_sqnr_db"])
    sqnr2 = float(final_rec["sqnr_summary_by_arm"]["Arm_2_V32Sleep_PlainNVFP4"]["overall_sqnr_db"])

    ret3 = p3 / float(p0)
    ret4 = p4 / float(p0)
    ret5 = p5 / float(p0)
    exp_g1 = (sqnr3 > sqnr2) and (p3 >= p2) and ((p3 >= p1) or ((max(p4, p5) > p1) and (max(ret4, ret5) >= 0.90)))
    err5_pp = abs(float(tel["Arm_4_V32Sleep_Joint1b46_HoneX24_5pct"]["empirical_escalation_rate"]) - 0.05) * 100.0
    err10_pp = abs(float(tel["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"]["empirical_escalation_rate"]) - 0.10) * 100.0
    tm5 = float(final_rec["trajectory_match_vs_arm0_bf16"]["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"]["aligned_token_match_rate"])
    tm6 = float(final_rec["trajectory_match_vs_arm0_bf16"]["Arm_6_V32Sleep_Joint1b46_Random10_Null"]["aligned_token_match_rate"])
    exp_g2 = (err5_pp <= 2.0) and (err10_pp <= 2.0) and ((p3 >= p0) or (p5 > p6) or (p5 == p6 and tm5 > tm6))
    exp_g3 = (ret3 >= 0.85) or (max(ret4, ret5) >= 0.92)

    g1 = kg["KG1_stacking_constructive_braid"]
    g2 = kg["KG2_honex24_causal_control"]
    g3 = kg["KG3_hf_publish_eligibility"]
    require(bool(g1["passed"]) is exp_g1 and exp_g1 is True, "Gate 1 mismatch or unexpected failure")
    require(bool(g2["passed"]) is exp_g2 and exp_g2 is True, "Gate 2 mismatch or unexpected failure")
    require(bool(g3["passed"]) is exp_g3 and exp_g3 is False, "Gate 3 must honestly report FAIL (NO-PUBLISH)")
    require(g1["pass1_arm0_bf16"] == p0 and g1["pass1_arm0s_stock_bf16"] == p0s, "Gate 1 Pass@1 ref mismatch")
    require(g1["pass1_arm1_stock_joint1b46"] == p1 and g1["pass1_arm2_plain_nvfp4"] == p2, "Gate 1 Pass@1 base mismatch")
    require(g1["pass1_arm3_v32_joint1b46"] == p3 and g1["pass1_arm4_honex5"] == p4 and g1["pass1_arm5_honex10"] == p5, "Gate 1 Pass@1 arm mismatch")
    approx(float(g3["arm3_retention_vs_arm0_bf16"]), ret3, 1e-4, "Gate 3 arm3 retention")
    approx(float(g3["arm4_retention_vs_arm0_bf16"]), ret4, 1e-4, "Gate 3 arm4 retention")
    approx(float(g3["arm5_retention_vs_arm0_bf16"]), ret5, 1e-4, "Gate 3 arm5 retention")

    return {
        "final_receipt_sha256": final_sha,
        "sqnr_audit_sha256": sqnr_sha,
        "pass1_counts": {"arm0s": p0s, "arm0": p0, "arm1": p1, "arm2": p2, "arm3": p3, "arm4": p4, "arm5": p5, "arm6": p6},
        "gate1_pass": exp_g1,
        "gate2_pass": exp_g2,
        "gate3_publish_pass": exp_g3,
    }


def verify_study(study_dir: Path) -> Dict[str, Any]:
    hygiene = check_hygiene_and_ast(study_dir)
    manifest = check_sha256sums(study_dir)
    honex = check_honex24_algebra(study_dir)
    joint1b46 = check_joint1b46_algebra(study_dir)
    receipts = check_receipts_and_metrics(study_dir)
    return {
        "status": "PASS",
        "hygiene": hygiene,
        "manifest": manifest,
        "honex24": honex,
        "joint1b46": joint1b46,
        "receipts": receipts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline fail-closed verifier for SiliGoedel-V3.2 + Joint1b x 4/6 + Hone-X 24B study")
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the study directory to verify (default: directory of this script)",
    )
    args = parser.parse_args(argv)
    summary = verify_study(args.study_dir.resolve())
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
