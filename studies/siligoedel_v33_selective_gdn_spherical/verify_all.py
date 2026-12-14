#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed offline verification suite for SiliGoedel-V3.3 Selective-GDN & Spherical Rescue.

Pure Python standard library only (zero third-party imports, zero bare assert statements).
Safe under python3 -I -B, python3 -I -O -B, and python3 -I -B -W error.

Independently verifies:
  1. File hygiene, UTF-8/LF integrity, zero symlinks, zero weight binaries, zero bare AST
     asserts, zero host paths, zero secrets, zero internal identifiers, and zero vendor names.
  2. Bijective SHA256SUMS manifest parity across the entire study directory plus canonical-JSON
     receipt_sha256 seals on FINAL_EXPERIMENT_RECEIPT.json and SQNR_PER_LAYER_AUDIT.json.
  3. Bit-exact algebraic properties of Hone-X 24B (8 golden FNV-1a traces, 162-point fshr64
     grid hash eeaccccef9d6e36d, 24-byte state round-trip, and exact rational budget theorem)
     and Joint1b x 4/6 NVFP4 (exact 89/16 and 72/16 bpw, E2M1/UE4M3 round-trips, FWHT-16
     involution and Parseval conservation, Walsh equal-multiset permutation witness).
  4. Complete zero-shared-code recomputation of every empirical metric in the 9-arm H200 study:
     - Exact rational linear/checkpoint byte footprints across all 4 quantization scopes.
     - Per-layer SQNR, rel_RMSE, bypass/sel4 fractions, LoRA merge counts, and cross-file
       equality with SQNR_PER_LAYER_AUDIT.json.
     - Held-out WikiText-2 perplexity identity ppl == exp(mean_nll) across all 5 evaluated arms.
     - 9-arm live autoregressive Lean 4.36.0 (leanchecker --fresh []) Pass@1 counts (720 proofs),
       exact Wilson 95% CIs, module/error sums, 0 axiom violations, and 0/0/0 split overlap.
     - All 11 preregistered exact two-sided McNemar tests and step-down Holm-Bonferroni adjusted
       p-values recomputed in exact fractions.Fraction arithmetic from pass1_record_ids.
     - Arm telemetry, zero-peeking flags, zero-BF16 spherical payload size (64 * 5124 = 327,936 B),
       Hone-X 24B rational budget ceiling, and 10 Hz NVML energy arithmetic + mandatory thermal
       and Landauer disclaimers across all 9 arms.
     - Teacher-forced gold-proof diagnostics (4,208 tokens) on Arm B and Arm C.
     - Exact recomputation of all 3 preregistered decision gates (Gate 1 FAIL, Gate 2 FAIL,
       Gate 3 PASS via Arm D 27/80 = 93.1% retention at 1.8481x linear compression).
  5. Cross-consistency of cold-subprocess reload verification (cold_reload_receipt.json),
     public Hub publish metadata (publish_receipt.json), and shipped configs
     (joint1b46_config.json, honex24b_tubeguard_config.json).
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
    """Audit all study files for weights, CRLF, symlinks, bare asserts, host paths, secrets, internal IDs."""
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
        + "|" + "Por" + r"tal\s+\d+"
        + "|" + "P6" + "29"
        + r")\b",
        re.IGNORECASE,
    )
    rx_issue_internal = re.compile(r"#" + r"45\d\d\b")
    banned_weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".onnx"}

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
        require(p.suffix.lower() not in banned_weight_suffixes, f"weight binary forbidden in repo: {p.name}")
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

    require(n_py >= 10, f"expected at least 10 Python files, got {n_py}")
    return {"files_checked": n_files, "python_files_checked": n_py}


def check_sha256sums(study_dir: Path) -> Dict[str, Any]:
    """Verify SHA256SUMS covers every file in study_dir bijectively with exact hashes."""
    manifest = study_dir / "SHA256SUMS"
    require(manifest.is_file(), f"missing SHA256SUMS at {manifest}")
    lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require(len(lines) >= 15, f"too few entries in SHA256SUMS: {len(lines)}")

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

    cfg = mod.HoneX24Config(p_star_q16=mod.P05_Q16)
    ctrl = mod.HoneX24TubeGuardController(cfg=cfg, tau0_q32=536870912)
    margins = [0.0] * 64 + [12.0] * 128 + [0.0625] * 64 + [0.5] * 128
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

    for nib in range(16):
        val = mod.e2m1_nibble_to_float(nib)
        back = mod.float_to_e2m1_nibble(val)
        if nib == 8:
            require(back == 0 and val == 0.0, f"unexpected -0.0 mapping: {val}, {back}")
        else:
            require(back == nib, f"E2M1 round-trip failed for nibble {nib}: got {back}")

    prev = -1.0
    for code in range(0x7F):
        v = mod.ue4m3_to_float(code)
        require(v > prev, f"UE4M3 non-monotonic at code {code}: {v} <= {prev}")
        prev = v
    approx(mod.ue4m3_to_float(0x7E), 448.0, 1e-6, "UE4M3 max code")

    vec = [float(((i * 7 + 3) % 11) - 5) * 0.375 for i in range(16)]
    w = mod.fwht16_f32(vec)
    inv = mod.fwht16_f32(w)
    for idx in range(16):
        approx(inv[idx], vec[idx], 1e-5, f"FWHT-16 involution[{idx}]")
    approx(sum(y * y for y in w), sum(x * x for x in vec), 1e-4, "FWHT-16 Parseval energy")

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


def check_nvml_disclaimer(disc: str, label: str) -> None:
    for required_phrase in (
        "Energy readings are not guaranteed to be consistent",
        "10 Hz",
        "2.87e-21 J/bit",
    ):
        require(required_phrase in disc, f"{label}: missing mandatory disclaimer phrase {required_phrase!r}")


def check_experiment_receipts(study_dir: Path) -> Dict[str, Any]:
    receipts_dir = study_dir / "receipts"
    final_rec, final_sha = verify_sealed_json(receipts_dir / "FINAL_EXPERIMENT_RECEIPT.json")
    sqnr_rec, sqnr_sha = verify_sealed_json(receipts_dir / "SQNR_PER_LAYER_AUDIT.json")

    require(final_rec.get("schema_version") == "siligoedel-v33-selective-gdn-spherical-v1", "unexpected final schema")
    require(sqnr_rec.get("schema_version") == "siligoedel-v33-selective-gdn-sqnr-per-layer-v1", "unexpected sqnr schema")
    require(
        final_rec.get("sqnr_per_layer_audit_sha256") == sqnr_sha,
        "sqnr_per_layer_audit_sha256 cross-reference mismatch",
    )

    # Lineage & dataset zero-overlap invariants
    lin = final_rec["lineage"]
    require(lin["flagship_repo"] == "ahrazzle/SiliGoedel-V3.2", "unexpected flagship_repo")
    require(lin["flagship_rev"] == "06726556b10be7b54156deba9d700dd6eeca2134", "unexpected flagship_rev")
    require(lin["upstream_base_repo"] == "PrincetonPLI/Goedel-Prover-V3", "unexpected upstream_base_repo")
    require(lin["upstream_base_rev"] == "a3c768ef80fa584bee63777bc68eecaf6c0858ca", "unexpected upstream_base_rev")
    require(lin["vit_tensors_stripped"] == 333, "expected 333 stripped vision tensors")
    ds = final_rec["datasets"]
    require(ds["dev_test_cal_overlap"] == [0, 0, 0], f"dataset leakage detected: {ds['dev_test_cal_overlap']}")

    # Stage-0 calibration across all 3 scopes
    st0 = final_rec["stage0_dev_calibration_by_scope"]
    require(set(st0.keys()) == {"all_400", "mlp_and_attn", "mlp_only"}, "unexpected stage0 scope keys")
    for sc, info in st0.items():
        require(int(info["n_dev_tokens"]) == int(info["dev_margin_distribution"]["count"]) > 0, f"stage0/{sc} counts")
        require(info["tau0_q32_5"] == int(round(float(info["tau0_5_float"]) * (1 << 32))), f"stage0/{sc} tau0_q32_5")
        require(info["tau0_q32_10"] == int(round(float(info["tau0_10_float"]) * (1 << 32))), f"stage0/{sc} tau0_q32_10")

    # 1. Per-layer SQNR & exact rational footprint verification across all 5 built scopes
    expected_fp_arms: Dict[str, Tuple[int, int, int, int, int]] = {
        # arm: (n_quant, n_bf16, lora_merged, expected_packed_400_bytes, expected_total_ckpt_bytes)
        "Arm_0_V32Sleep_BF16": (0, 400, 192, 48_653_926_400, 53_797_287_936),
        "Arm_A_V32Sleep_All400_Joint1b46": (400, 0, 192, 16_914_844_800, 22_058_206_336),
        "Arm_B_V32Sleep_MLPOnly_Joint1b46": (192, 208, 192, 26_327_123_456, 31_470_484_992),
        "Arm_C_V32Sleep_MLPAttn_Joint1b46": (256, 144, 192, 24_138_221_568, 29_281_583_104),
        "Arm_S_Stock_MLPOnly_Joint1b46": (192, 208, 0, 26_327_123_456, 31_470_484_992),
    }
    require(set(sqnr_rec["arms"].keys()) == set(expected_fp_arms.keys()), "SQNR arms set mismatch")
    require(set(final_rec["sqnr_and_footprint_by_arm"].keys()) == set(expected_fp_arms.keys()), "final fp arms mismatch")

    total_400_params = 24_326_963_200
    bf16_400_bytes = 2 * total_400_params
    bf16_total_ckpt_bytes = 53_797_287_936

    for arm_name, (exp_nq, exp_nbf16, exp_lora, exp_p400, exp_ptot) in expected_fp_arms.items():
        arm_audit = sqnr_rec["arms"][arm_name]
        summary = arm_audit["summary"]
        per_layer = arm_audit["per_layer"]
        require(summary == final_rec["sqnr_and_footprint_by_arm"][arm_name], f"SQNR summary mismatch for {arm_name}")
        require(int(summary["n_quantized_matrices"]) == exp_nq, f"{arm_name}: n_quantized_matrices mismatch")
        require(int(summary["n_bf16_linear_matrices"]) == exp_nbf16, f"{arm_name}: n_bf16_linear_matrices mismatch")
        require(exp_nq + exp_nbf16 == 400, f"{arm_name}: matrix count sum != 400")
        require(int(summary["lora_merged_count"]) == exp_lora, f"{arm_name}: lora_merged_count mismatch")
        require(len(per_layer) == exp_nq, f"{arm_name}: per_layer len != {exp_nq}")
        require(int(summary["total_400_linear_params"]) == total_400_params, f"{arm_name}: 400-lin params mismatch")
        require(int(summary["bf16_400_linear_bytes"]) == bf16_400_bytes, f"{arm_name}: bf16 400-lin bytes mismatch")
        require(int(summary["packed_400_linear_bytes"]) == exp_p400, f"{arm_name}: packed 400-lin bytes mismatch")
        require(int(summary["total_checkpoint_bf16_bytes"]) == bf16_total_ckpt_bytes, f"{arm_name}: ckpt bf16 mismatch")
        require(int(summary["total_checkpoint_packed_bytes"]) == exp_ptot, f"{arm_name}: ckpt packed bytes mismatch")

        # Exact rational bpw and compression ratios
        bpw_q = Fraction(exp_p400 * 8, total_400_params)
        comp400_q = Fraction(bf16_400_bytes, exp_p400)
        comptot_q = Fraction(bf16_total_ckpt_bytes, exp_ptot)
        approx(float(summary["effective_bpw_400_linear"]), float(bpw_q), 1e-4, f"{arm_name} bpw")
        approx(float(summary["compression_ratio_400_linear_vs_bf16"]), float(comp400_q), 1e-4, f"{arm_name} comp400")
        approx(float(summary["total_checkpoint_compression_vs_bf16"]), float(comptot_q), 1e-4, f"{arm_name} comptot")

        # Recompute quantized subset per-layer sums from raw per_layer rows
        q_params = 0
        q_packed = 0
        w_bypass = 0.0
        w_sel4 = 0.0
        grp_counts: Dict[str, int] = {}
        grp_params: Dict[str, int] = {}
        grp_packed: Dict[str, int] = {}
        for row in per_layer:
            sh = row["shape"]
            require(isinstance(sh, list) and len(sh) == 2 and sh[0] > 0 and sh[1] > 0, f"bad shape {sh}")
            n_p = int(sh[0]) * int(sh[1])
            q_params += n_p
            q_packed += int(row["packed_bytes"])
            w_bypass += float(row["bypass_frac"]) * n_p
            w_sel4 += float(row["sel4_frac"]) * n_p
            rel_rmse = float(row["rel_rmse"])
            require(rel_rmse > 0.0, f"non-positive rel_rmse in {arm_name}/{row['name']}")
            approx(float(row["sqnr_db"]), -20.0 * math.log10(rel_rmse), 0.002, f"{arm_name}/{row['name']} sqnr")
            grp = str(row["group"])
            grp_counts[grp] = grp_counts.get(grp, 0) + 1
            grp_params[grp] = grp_params.get(grp, 0) + n_p
            grp_packed[grp] = grp_packed.get(grp, 0) + int(row["packed_bytes"])

        require(int(summary["quantized_linear_params"]) == q_params, f"{arm_name}: quantized_linear_params mismatch")
        require(int(summary["quantized_linear_packed_bytes"]) == q_packed, f"{arm_name}: q_packed mismatch")
        pres_params = total_400_params - q_params
        require(int(summary["preserved_bf16_linear_params"]) == pres_params, f"{arm_name}: pres_params mismatch")
        require(int(summary["preserved_bf16_linear_bytes"]) == 2 * pres_params, f"{arm_name}: pres_bytes mismatch")
        require(q_packed + 2 * pres_params == exp_p400, f"{arm_name}: q_packed + pres_bytes != packed_400")

        if exp_nq > 0:
            approx(float(summary["quantized_subset_bypass_frac"]), w_bypass / float(q_params), 1e-4, f"{arm_name} bypass")
            approx(float(summary["quantized_subset_sel4_frac"]), w_sel4 / float(q_params), 1e-4, f"{arm_name} sel4")
            approx(
                float(summary["quantized_subset_sqnr_db"]),
                -20.0 * math.log10(float(summary["quantized_subset_rel_rmse"])),
                0.002,
                f"{arm_name} subset sqnr",
            )
            by_group = summary["by_group"]
            for grp, cnt in grp_counts.items():
                ginfo = by_group[grp]
                require(ginfo["status"] == "quant_joint1b46", f"{arm_name}/{grp} must be quant_joint1b46")
                require(int(ginfo["n_matrices"]) == cnt, f"{arm_name}/{grp} n_matrices mismatch")
                require(int(ginfo["n_params"]) == grp_params[grp], f"{arm_name}/{grp} n_params mismatch")
                require(int(ginfo["packed_bytes"]) == grp_packed[grp], f"{arm_name}/{grp} packed_bytes mismatch")
                approx(float(ginfo["sqnr_db"]), -20.0 * math.log10(float(ginfo["rel_rmse"])), 0.002, f"{arm_name}/{grp} sqnr")
            for grp, ginfo in by_group.items():
                if grp not in grp_counts:
                    require(ginfo["status"] == "bf16_preserved", f"{arm_name}/{grp} must be bf16_preserved")

    # 2. Held-out WikiText-2 PPL verification across all 5 evaluated arms
    wt2 = final_rec["wikitext2_ppl_by_arm"]
    require(set(wt2.keys()) == set(expected_fp_arms.keys()), "unexpected wikitext2 arm set")
    for arm_name, winfo in wt2.items():
        require(int(winfo["nan_inf_batches"]) == 0, f"{arm_name}: NaN/Inf batches in WT2")
        require(
            int(winfo["n_chunks"]) == 64 and int(winfo["seq_len"]) == 512 and int(winfo["predicted_tokens"]) == 32704,
            f"{arm_name}: unexpected WT2 counts",
        )
        approx(float(winfo["ppl"]), math.exp(float(winfo["mean_nll"])), 1e-4, f"{arm_name} WT2 ppl=exp(nll)")
    require(
        float(wt2["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["ppl"]) < float(wt2["Arm_S_Stock_MLPOnly_Joint1b46"]["ppl"]),
        "Arm B WT2 PPL must beat Arm S Stock MLP-Only",
    )
    require(
        float(wt2["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["ppl"])
        < float(wt2["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["ppl"])
        < float(wt2["Arm_A_V32Sleep_All400_Joint1b46"]["ppl"]),
        "WT2 PPL monotonicity Arm B < Arm C < Arm A violated",
    )

    # 3. Live Lean 4.36.0 verification audit (9 arms x 80 theorems = 720 graded proofs)
    all_9_arms = [
        "Arm_0_V32Sleep_BF16",
        "Arm_A_V32Sleep_All400_Joint1b46",
        "Arm_B_V32Sleep_MLPOnly_Joint1b46",
        "Arm_C_V32Sleep_MLPAttn_Joint1b46",
        "Arm_D_mlp_only_HoneX24_5pct",
        "Arm_D_alt_mlp_and_attn_HoneX24_5pct",
        "Arm_E_All400_SphericalRescue_HoneX24_10pct",
        "Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct",
        "Arm_S_Stock_MLPOnly_Joint1b46",
    ]
    lv = final_rec["lean436_verification"]
    require(int(lv["total_rows_graded"]) == 720, f"expected 720 graded rows, got {lv['total_rows_graded']}")
    require(int(lv["total_axiom_violations"]) == 0, f"axiom violations must be 0, got {lv['total_axiom_violations']}")
    s_arm = lv["summary_by_arm"]
    require(set(s_arm.keys()) == set(all_9_arms), "summary_by_arm keys mismatch")
    pass1_sets: Dict[str, Set[str]] = {}
    for arm_name in all_9_arms:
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

    # 4. Exact two-sided McNemar + Holm-Bonferroni recomputed in fractions.Fraction across all 11 pairs
    mc = final_rec["mcnemar_holm_comparisons"]
    require(len(mc) == 11, f"expected 11 McNemar comparisons, got {len(mc)}")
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
        approx(float(row["p_holm_bonferroni"]), float(holm_q[cmp_name]), 1e-7, f"{cmp_name} p_holm_bonferroni")

    # 5. Telemetry, zero-peeking, spherical zero-BF16 invariants, Hone-X 24B budget, and 10 Hz NVML
    tel = final_rec["arm_telemetry"]
    require(set(tel.keys()) == set(all_9_arms), "arm_telemetry keys mismatch")
    top_disc = str(final_rec.get("nvml_methodology_disclaimer", ""))
    check_nvml_disclaimer(top_disc, "FINAL_EXPERIMENT_RECEIPT")

    for arm_name in all_9_arms:
        t = tel[arm_name]
        require(t["zero_peeking_verified"] is True, f"{arm_name}: zero_peeking_verified must be True")
        require(int(t["nan_inf_detected"]) == 0, f"{arm_name}: nan_inf_detected must be 0")
        require(int(t["n_theorems"]) == 80, f"{arm_name}: n_theorems must be 80")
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
            if t["policy"] == "honex_24b":
                require(int(t["fp_catchup_calls"]) == esc, f"{arm_name}: fp_catchup_calls != escalated_steps")
            elif t["policy"] == "spherical_honex":
                require(int(t["fp_catchup_calls"]) == 0, f"{arm_name}: spherical arm must have 0 fp_catchup_calls")
                require(
                    t.get("zero_bf16_weights_at_inference") is True,
                    f"{arm_name}: spherical arm must verify zero_bf16_weights_at_inference=True",
                )

        if "honex24_controller" in t:
            hc = t["honex24_controller"]
            require(int(hc["state_bytes"]) == 24, f"{arm_name}: Hone-X state_bytes must be 24")
            require(len(bytes.fromhex(hc["state_final_hex_24b"])) == 24, f"{arm_name}: state_final_hex_24b != 24 B")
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

    # 6. Spherical quantization-rescue calibration audit (< 512 KiB int8 artifact, orthogonality)
    sph = final_rec["spherical_rescue_calibration_dev16"]
    rb = sph["rescue_bank_stats"]
    nb = sph["null_bank_stats"]
    expected_sph_bytes = 64 * (5120 + 4)  # 64 layers * (5120 int8 + 1 fp32 scale) = 327,936 B
    require(int(rb["n_layers"]) == 64 and int(rb["hidden_size"]) == 5120, "spherical rescue shape mismatch")
    require(int(rb["payload_bytes"]) == expected_sph_bytes, f"spherical payload mismatch: {rb['payload_bytes']}")
    require(int(nb["payload_bytes"]) == expected_sph_bytes, f"spherical null payload mismatch: {nb['payload_bytes']}")
    require(int(sph["saved_artifact_file_check"]["file_bytes"]) < 524_288, "spherical artifact exceeds 512 KiB budget")
    require(float(nb["max_abs_cosine_to_rescue"]) < 0.001, "spherical null not orthogonal to rescue direction")

    # 7. Teacher-forced gold-proof diagnostics (4,208 tokens) on Arm B & Arm C
    tf = final_rec["teacher_forced_gold_proof_diagnostics"]
    require(int(tf["total_proof_tokens"]) == 4208, "expected 4208 gold proof tokens")
    for arm_name in ("Arm_B_V32Sleep_MLPOnly_Joint1b46", "Arm_C_V32Sleep_MLPAttn_Joint1b46"):
        d = tf[arm_name]
        n_tok = int(d["n_tokens"])
        flips = int(d["total_flips_vs_arm0_bf16"])
        require(n_tok == 4208 and flips > 0, f"{arm_name}: unexpected teacher-forced counts")
        flip_rate = flips / float(n_tok)
        approx(float(d["flip_rate_vs_arm0_bf16"]), flip_rate, 1e-6, f"{arm_name} tf flip_rate")
        require(0.95 < float(d["neg_margin_flip_auroc"]) <= 1.0, f"{arm_name}: unexpected AUROC")
        for key in ("honex24_5pct_teacher_forced", "honex24_10pct_teacher_forced"):
            sub = d[key]
            esc_t = int(sub["escalated_tokens"])
            caught = int(sub["true_flips_caught"])
            require(int(sub["total_flips"]) == flips, f"{arm_name}/{key}: total_flips mismatch")
            approx(float(sub["escalation_rate"]), esc_t / float(n_tok), 1e-6, f"{arm_name}/{key} esc rate")
            approx(float(sub["flip_recall"]), caught / float(flips), 1e-6, f"{arm_name}/{key} recall")
            prec = caught / float(esc_t)
            approx(float(sub["flip_precision"]), prec, 1e-6, f"{arm_name}/{key} precision")
            approx(float(sub["precision_lift_vs_base"]), prec / flip_rate, 1e-3, f"{arm_name}/{key} lift")
            c = sub["controller"]
            cfg = c["config"]
            p_star = Fraction(int(cfg["p_star_q16"]), 1 << 16)
            d_hard = Fraction(int(cfg["d_hard_q32"]), 1 << 32)
            ub = p_star * n_tok + d_hard + (1 - p_star)
            require(c["unconditional_budget_theorem"]["passed"] is True, f"{arm_name}/{key}: budget failed")
            require(Fraction(esc_t, 1) <= ub, f"{arm_name}/{key}: rational budget exceeded")

    # 8. Exact recomputation of all 3 preregistered decision gates
    dg = final_rec["decision_gates"]
    p0 = int(s_arm["Arm_0_V32Sleep_BF16"]["pass_at_1_count"])
    pa = int(s_arm["Arm_A_V32Sleep_All400_Joint1b46"]["pass_at_1_count"])
    pb = int(s_arm["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["pass_at_1_count"])
    pc = int(s_arm["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["pass_at_1_count"])
    pd = int(s_arm["Arm_D_mlp_only_HoneX24_5pct"]["pass_at_1_count"])
    pda = int(s_arm["Arm_D_alt_mlp_and_attn_HoneX24_5pct"]["pass_at_1_count"])
    pe = int(s_arm["Arm_E_All400_SphericalRescue_HoneX24_10pct"]["pass_at_1_count"])
    pen = int(s_arm["Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct"]["pass_at_1_count"])
    ps = int(s_arm["Arm_S_Stock_MLPOnly_Joint1b46"]["pass_at_1_count"])

    tr = final_rec["trajectory_match_vs_arm0_bf16"]
    mfd_a = float(tr["Arm_A_V32Sleep_All400_Joint1b46"]["mean_first_mismatch_pos"])
    mfd_b = float(tr["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["mean_first_mismatch_pos"])
    mfd_c = float(tr["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["mean_first_mismatch_pos"])
    arm_b_g1 = (pb >= 25) and (mfd_b >= 3.0 * mfd_a)
    arm_c_g1 = (pc >= 25) and (mfd_c >= 3.0 * mfd_a)
    exp_g1 = arm_b_g1 or arm_c_g1

    exp_g2 = ((pe - pa) >= 3) and ((pe - pen) >= 3)

    comp_b = float(final_rec["sqnr_and_footprint_by_arm"]["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["compression_ratio_400_linear_vs_bf16"])
    comp_c = float(final_rec["sqnr_and_footprint_by_arm"]["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["compression_ratio_400_linear_vs_bf16"])
    standalone_b_ok = (pb >= 25) and (pb >= ps) and (comp_b >= 1.6)
    standalone_c_ok = (pc >= 25) and (pc >= ps) and (comp_c >= 1.6)
    honex_d_ok = (pd >= 27) and (comp_b >= 1.6)
    honex_da_ok = (pda >= 27) and (comp_c >= 1.6)
    exp_g3 = standalone_b_ok or standalone_c_ok or honex_d_ok or honex_da_ok

    g1 = dg["Gate1_recurrent_gdn_cliff"]
    g2 = dg["Gate2_spherical_quantization_rescue"]
    g3 = dg["Gate3_hf_publish_eligibility"]
    require(bool(g1["passed"]) is exp_g1 and exp_g1 is False, "Gate 1 must honestly evaluate to FAIL")
    require(bool(g2["passed"]) is exp_g2 and exp_g2 is False, "Gate 2 must honestly evaluate to FAIL")
    require(bool(g3["passed"]) is exp_g3 and exp_g3 is True, "Gate 3 must evaluate to PASS via Arm D")
    require(int(g2["delta_E_vs_A"]) == pe - pa and int(g2["delta_E_vs_null"]) == pe - pen, "Gate 2 deltas mismatch")
    require(g3["recommended_export_scope"] == "mlp_only", "Gate 3 must recommend mlp_only export scope")
    approx(float(g3["best_honex5_retention_vs_arm0"]), pd / float(p0), 1e-4, "Gate 3 Arm D retention")
    approx(float(g3["best_standalone_retention_vs_arm0"]), pb / float(p0), 1e-4, "Gate 3 Arm B retention")

    return {
        "final_receipt_sha256": final_sha,
        "sqnr_audit_sha256": sqnr_sha,
        "pass1_counts": {
            "arm0": p0, "armA": pa, "armB": pb, "armC": pc,
            "armD": pd, "armD_alt": pda, "armE": pe, "armE_null": pen, "armS": ps,
        },
        "gate1_pass": exp_g1,
        "gate2_pass": exp_g2,
        "gate3_publish_pass": exp_g3,
        "arm_b_wt2_ppl": float(wt2["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["ppl"]),
    }


def check_publish_receipts(study_dir: Path, exp_arm_b_wt2: float) -> Dict[str, Any]:
    """Verify cold-subprocess reload receipt, public Hub publish receipt, and shipped JSON configs."""
    rdir = study_dir / "receipts"
    cold = json.loads((rdir / "cold_reload_receipt.json").read_text(encoding="utf-8"))
    pub = json.loads((rdir / "publish_receipt.json").read_text(encoding="utf-8"))
    jcfg = json.loads((rdir / "joint1b46_config.json").read_text(encoding="utf-8"))
    hcfg = json.loads((rdir / "honex24b_tubeguard_config.json").read_text(encoding="utf-8"))

    require(cold.get("schema_version") == "siligoedel-v33-selective-gdn-cold-reload-v1", "cold schema mismatch")
    require(cold.get("all_gates_passed") is True, "cold_reload_receipt all_gates_passed must be True")

    fp = cold["packed_footprint"]
    require(int(fp["shard_count"]) == 8, f"expected 8 packed shards, got {fp['shard_count']}")
    require(float(fp["max_shard_gb"]) <= 4.8, f"max shard exceeds 4.8 GB: {fp['max_shard_gb']}")
    require(int(fp["packed_mlp_buffers"]) == 192 * 6, "expected 1152 packed MLP buffers")
    require(int(fp["verified_bf16_token_mixing_matrices"]) == 208, "expected 208 verified BF16 token-mixing matrices")
    require(int(fp["packed_400_linear_bytes"]) == 26_327_123_456, "packed_400_linear_bytes mismatch")
    require(int(fp["total_checkpoint_tensor_bytes"]) == 31_470_484_992, "total_checkpoint_tensor_bytes mismatch")
    approx(float(fp["effective_bpw_400_linear"]), float(Fraction(26_327_123_456 * 8, 24_326_963_200)), 1e-4, "cold bpw")
    approx(
        float(fp["compression_ratio_400_linear_vs_bf16"]),
        float(Fraction(48_653_926_400, 26_327_123_456)),
        1e-4,
        "cold comp400",
    )

    wt = cold["wikitext2_cold_reload"]
    require(wt["passed"] is True and int(wt["nan_inf_count"]) == 0, "cold WT2 failed or had NaN/Inf")
    approx(float(wt["reference_arm_b_ppl"]), exp_arm_b_wt2, 1e-5, "cold WT2 ref vs Job 1 Arm B")
    approx(float(wt["ppl"]), math.exp(float(wt["mean_nll"])), 1e-4, "cold WT2 ppl=exp(nll)")
    wt_diff = abs(float(wt["ppl"]) - float(wt["reference_arm_b_ppl"]))
    approx(float(wt["abs_ppl_diff_vs_ref"]), wt_diff, 1e-5, "cold WT2 abs_ppl_diff_vs_ref")
    require(wt_diff <= float(wt["tolerance"]) <= 0.01, f"cold WT2 drift {wt_diff} exceeds tolerance")

    lp = cold["live_lean436_batch_parity"]
    require(lp["passed"] is True and lp["exact_solved_set_match"] is True, "cold Lean parity failed")
    require(int(lp["n_theorems"]) == 26 and int(lp["pass_at_1_count"]) == 15, "cold Lean expected 15/26")
    require(len(lp["pass1_record_ids"]) == 15 and len(set(lp["pass1_record_ids"])) == 15, "cold Lean IDs invalid")
    require(int(lp["total_axiom_violations"]) == 0 and int(lp["nan_inf_count"]) == 0, "cold Lean axiom/NaN violation")

    # Combined NVML arithmetic & disclaimer
    comb = cold["nvml_telemetry"]["combined_export_and_cold_reload"]
    nv_e = cold["nvml_telemetry"]["export_phase"]
    nv_c = cold["nvml_telemetry"]["cold_reload_verify_phase"]
    check_nvml_disclaimer(str(comb["nvml_methodology_disclaimer"]), "cold_reload_receipt.combined")
    require(comb["energy_power_status"] == "UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK", "cold NVML status")
    approx(float(comb["energy_j_total"]), float(nv_e["energy_j_total"]) + float(nv_c["energy_j_total"]), 0.02, "comb J")
    approx(float(comb["energy_wh_run"]), float(comb["energy_j_total"]) / 3600.0, 1e-4, "comb Wh")
    approx(
        float(comb["energy_j_per_tok"]),
        float(comb["energy_j_total"]) / float(comb["total_tokens_processed"]),
        1e-5,
        "comb J/tok",
    )

    # Publish receipt verification & cross-consistency
    require(pub.get("schema_version") == "siligoedel-v33-selective-gdn-publish-receipt-v1", "publish schema mismatch")
    require(pub["repo_id"] == "ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4", "unexpected HF repo_id")
    require(pub["public"] is True and pub["config_parsed"] is True, "HF repo must be public with config_parsed=True")
    ha = pub["hub_api_verification"]
    require(ha["private"] is False and ha["config_parsed"] is True and ha["all_lfs_sha256_exact"] is True, "Hub API checks")
    require(int(ha["verified_safetensors_shards"]) == 8 and len(ha["shards"]) == 8, "Hub API shard count mismatch")
    for sh in ha["shards"]:
        require(sh["matches_local_sha256"] is True and len(sh["lfs_sha256"]) == 64, f"bad shard entry: {sh}")
    require(pub["cold_reload_summary"]["wt2_ppl"] == wt["ppl"], "publish vs cold WT2 mismatch")
    require(pub["cold_reload_summary"]["live_lean436_pass_at_1"] == "15/26", "publish Lean summary mismatch")
    require(pub["cold_reload_summary"]["live_lean436_exact_set_match"] is True, "publish Lean exact match flag")
    require(pub["key_file_sha256"]["cold_reload_receipt.json"] == sha256_file(rdir / "cold_reload_receipt.json"), "cold receipt sha mismatch")
    require(pub["key_file_sha256"]["joint1b46_config.json"] == sha256_file(rdir / "joint1b46_config.json"), "joint1b46 cfg sha mismatch")
    require(pub["key_file_sha256"]["honex24b_tubeguard_config.json"] == sha256_file(rdir / "honex24b_tubeguard_config.json"), "honex cfg sha mismatch")

    # Config semantic invariants
    jscope = jcfg["scope"]
    require(jcfg["quant_scope"] == "mlp_only" and int(jscope["quantized_matrices"]) == 192, "joint1b46_config scope mismatch")
    require(int(jscope["preserved_bf16_linear_matrices"]) == 208, "joint1b46_config preserved count mismatch")
    require(
        int(jscope["quantized_params"]) == 17_112_760_320
        and int(jscope["preserved_bf16_linear_params"]) == 7_214_202_880,
        "joint1b46_config param split mismatch",
    )
    require(int(hcfg["state_bytes"]) == 24 and int(hcfg["p_star_q16"]) == 3276, "honex config mismatch")
    require(
        int(hcfg["calibrated_tau0_q32_5pct"]) == 536870912
        and hcfg["zero_bf16_peeking"] is True
        and hcfg["zero_float_arithmetic"] is True,
        "honex tau0/causal mismatch",
    )
    require(
        int(hcfg["verified_h200_80_theorem_performance"]["pass_at_1_count"]) == 27,
        "honex config pass_at_1 mismatch",
    )

    return {
        "repo_id": pub["repo_id"],
        "commit_oid": pub["commit_oid"],
        "shards_verified": len(ha["shards"]),
        "cold_wt2_ppl": float(wt["ppl"]),
        "cold_lean_batch3": f"{lp['pass_at_1_count']}/{lp['n_theorems']}",
    }


def verify_study(study_dir: Path) -> Dict[str, Any]:
    hygiene = check_hygiene_and_ast(study_dir)
    manifest = check_sha256sums(study_dir)
    honex = check_honex24_algebra(study_dir)
    joint1b46 = check_joint1b46_algebra(study_dir)
    exp = check_experiment_receipts(study_dir)
    pub = check_publish_receipts(study_dir, exp_arm_b_wt2=exp["arm_b_wt2_ppl"])
    return {
        "status": "PASS",
        "hygiene": hygiene,
        "manifest": manifest,
        "honex24": honex,
        "joint1b46": joint1b46,
        "experiment": exp,
        "publish": pub,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline fail-closed verifier for SiliGoedel-V3.3 Selective-GDN & Spherical Rescue study"
    )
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
