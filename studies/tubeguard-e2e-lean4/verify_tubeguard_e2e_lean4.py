#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent pure-stdlib exact-Q verifier for TubeGuard E2E Lean 4.36.0 + H6 receipts.

Zero shared code with the GPU experiment runner; uses only Python standard library
(`fractions.Fraction`, `math.comb`, `hashlib`, `json`, `ast`). Zero bare `assert`s.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable "
    "variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

REQUIRED_RECEIPTS = (
    "stage0_dev_calibration_receipt.json",
    "stage1_pass1_receipt.json",
    "stage3_h6_sleep_margin_receipt.json",
    "tubeguard_e2e_lean4_master_receipt.json",
)

HOME_PREFIX = "/" + "home" + "/"

INTERNAL_ID_RE = re.compile(
    r"(?:EXP" + r"-Q\d+|EXP" + r"-TUBEGUARD|Track\s+S\d+|SOP" + r"-\d+|CS" + r"-\d+|LPI" + r"-\d+|lpi" + r"61b|VIBE" + r"-E\d+|AUDIT" + r"-\d+|KG" + r"-\d+)"
)


class VerificationError(RuntimeError):
    """Raised on any failed invariant, tampered receipt, or exact-Q mismatch."""


def check(cond: bool, msg: str) -> None:
    if cond is not True:
        raise VerificationError(msg)


def canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def verify_sealed_json(path: Path) -> dict[str, Any]:
    check(path.is_file(), f"Missing receipt file: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    check(isinstance(raw, dict), f"Receipt must be a JSON object: {path.name}")
    claimed = raw.get("receipt_sha256")
    check(isinstance(claimed, str) and len(claimed) == 64, f"Missing/invalid receipt_sha256 in {path.name}")
    body = {k: v for k, v in raw.items() if k != "receipt_sha256"}
    actual = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    check(claimed == actual, f"SHA-256 seal mismatch in {path.name}: claimed={claimed}, actual={actual}")
    return body


def exact_mcnemar_q(b: int, c: int) -> Fraction:
    """Exact two-sided McNemar binomial p-value computed in exact rational arithmetic (Q)."""
    check(b >= 0 and c >= 0, f"Negative discordant count: b={b}, c={c}")
    n = b + c
    if n == 0:
        return Fraction(1, 1)
    k = min(b, c)
    num = sum(math.comb(n, i) for i in range(k + 1))
    p = Fraction(2 * num, 1 << n)
    return min(Fraction(1, 1), p)


def exact_holm_q(p_map: Mapping[str, Fraction]) -> dict[str, Fraction]:
    """Exact Holm-Bonferroni step-down adjusted p-values in Q."""
    items = sorted(p_map.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: dict[str, Fraction] = {}
    running_max = Fraction(0, 1)
    for rank, (key, p_val) in enumerate(items):
        adj = min(Fraction(1, 1), p_val * (m - rank))
        if adj < running_max:
            adj = running_max
        else:
            running_max = adj
        out[key] = adj
    return out


def wilson_ci_exact_float(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def close_f(a: float, b: float, tol: float = 1e-5) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def verify_comparison_block(
    *,
    label: str,
    summary_by_arm: Mapping[str, Mapping[str, Any]],
    comp: Mapping[str, Any],
    ids_key: str,
    expected_n: int,
    has_tg5: bool,
) -> dict[str, Any]:
    arm_map = {
        "bf16": "Arm_A_BF16",
        "quant": "Arm_B_Quant",
        "tubeguard_10": "Arm_C_TubeGuard10",
        "random_10": "Arm_D_Random10",
        "entropy_10": "Arm_E_Entropy10",
    }
    if has_tg5:
        arm_map["tubeguard_5"] = "Arm_C2_TubeGuard5"

    sets: dict[str, set[str]] = {}
    for short_k, full_arm in arm_map.items():
        check(full_arm in summary_by_arm, f"[{label}] Missing arm {full_arm} in summary_by_arm")
        arm_blk = summary_by_arm[full_arm]
        check(int(arm_blk["n_theorems"]) == expected_n, f"[{label}] {full_arm} n_theorems != {expected_n}")
        rids = arm_blk[ids_key]
        check(isinstance(rids, list) and len(rids) == len(set(rids)), f"[{label}] Duplicate record IDs in {full_arm}")
        sets[short_k] = set(str(x) for x in rids)
        cnt = len(sets[short_k])
        check(int(comp["counts"][short_k]) == cnt, f"[{label}] Count mismatch for {short_k}: {comp['counts'][short_k]} != {cnt}")

        # Verify Wilson CI consistency on Pass@1 or Pass@k
        if ids_key == "pass1_record_ids":
            r_exp, lo_exp, hi_exp = wilson_ci_exact_float(cnt, expected_n)
            check(close_f(float(arm_blk["pass_at_1_rate"]), r_exp, 2e-6), f"[{label}] {full_arm} pass@1 rate mismatch")
            ci = arm_blk["pass_at_1_ci95"]
            check(close_f(float(ci[0]), lo_exp, 2e-6) and close_f(float(ci[1]), hi_exp, 2e-6), f"[{label}] {full_arm} pass@1 Wilson CI mismatch")
        else:
            r_exp, lo_exp, hi_exp = wilson_ci_exact_float(cnt, expected_n)
            check(close_f(float(arm_blk["pass_at_k_rate"]), r_exp, 2e-6), f"[{label}] {full_arm} pass@k rate mismatch")
            ci = arm_blk["pass_at_k_ci95"]
            check(close_f(float(ci[0]), lo_exp, 2e-6) and close_f(float(ci[1]), hi_exp, 2e-6), f"[{label}] {full_arm} pass@k Wilson CI mismatch")

    pa = len(sets["bf16"])
    pb = len(sets["quant"])
    gap = pa - pb
    check(int(comp["bf16_minus_quant_gap"]) == gap, f"[{label}] Gap mismatch: {comp['bf16_minus_quant_gap']} != {gap}")

    rec_exact_q: dict[str, str | None] = {}
    for short_k in ("tubeguard_10", "random_10", "entropy_10") + (("tubeguard_5",) if has_tg5 else ()):
        field = f"gap_recovery_{short_k}"
        if gap > 0:
            q_rec = Fraction(len(sets[short_k]) - pb, gap)
            rec_exact_q[short_k] = f"{q_rec.numerator}/{q_rec.denominator}"
            rec_val = comp.get(field)
            check(rec_val is not None and close_f(float(rec_val), float(q_rec), 2e-6), f"[{label}] {field} mismatch: {rec_val} != {float(q_rec)}")
        else:
            rec_exact_q[short_k] = None
            check(comp.get(field) is None, f"[{label}] Expected None for {field} when gap <= 0")

    pair_defs: list[tuple[str, str, str]] = [
        ("tg10_vs_random10", "tubeguard_10", "random_10"),
        ("tg10_vs_entropy10", "tubeguard_10", "entropy_10"),
        ("tg10_vs_quant", "tubeguard_10", "quant"),
        ("tg10_vs_bf16", "tubeguard_10", "bf16"),
        ("bf16_vs_quant", "bf16", "quant"),
        ("entropy10_vs_random10", "entropy_10", "random_10"),
    ]
    if has_tg5:
        pair_defs.append(("tg5_vs_quant", "tubeguard_5", "quant"))
        pair_defs.append(("tg5_vs_random10", "tubeguard_5", "random_10"))

    mcn = comp["mcnemar_exact"]
    p_exact_map: dict[str, Fraction] = {}
    for pname, k1, k2 in pair_defs:
        check(pname in mcn, f"[{label}] Missing McNemar pair {pname}")
        b = len(sets[k1] - sets[k2])
        c = len(sets[k2] - sets[k1])
        row = mcn[pname]
        check(
            int(row["b_first_only"]) == b and int(row["c_second_only"]) == c,
            f"[{label}] {pname} discordant ({row['b_first_only']},{row['c_second_only']}) != ({b},{c})",
        )
        check(int(row["net_diff"]) == b - c, f"[{label}] {pname} net_diff mismatch")
        pq = exact_mcnemar_q(b, c)
        p_exact_map[pname] = pq
        check(close_f(float(row["p_two_sided"]), float(pq), 1e-7), f"[{label}] {pname} p_two_sided mismatch: {row['p_two_sided']} != {float(pq)}")
        # Also verify exact one-sided binomial p-value P(Bin(b+c, 0.5) >= b) in Q
        n_disc = b + c
        p_one_q = Fraction(1, 1) if n_disc == 0 else Fraction(sum(math.comb(n_disc, i) for i in range(b, n_disc + 1)), 1 << n_disc)
        check(
            close_f(float(row["p_one_sided_first_gt_second"]), float(p_one_q), 1e-7),
            f"[{label}] {pname} p_one_sided mismatch: {row['p_one_sided_first_gt_second']} != {float(p_one_q)}",
        )

    holm_exact = exact_holm_q(p_exact_map)
    for pname, hq in holm_exact.items():
        h_rec = float(mcn[pname]["p_two_sided_holm"])
        check(close_f(h_rec, float(hq), 1e-7), f"[{label}] {pname} Holm p mismatch: {h_rec} != {float(hq)}")

    return {
        "counts": {k: len(v) for k, v in sets.items()},
        "gap": gap,
        "gap_recovery_exact_q": rec_exact_q,
        "mcnemar_tg10_vs_random10_p_q": f"{p_exact_map['tg10_vs_random10'].numerator}/{p_exact_map['tg10_vs_random10'].denominator}",
        "mcnemar_tg10_vs_entropy10_p_q": f"{p_exact_map['tg10_vs_entropy10'].numerator}/{p_exact_map['tg10_vs_entropy10'].denominator}",
    }


def expected_primary_verdict(
    *,
    gap: int,
    rec_tg10: float | None,
    c_tg10: int,
    c_rand10: int,
    p_tg10_vs_rand10: float,
    esc_rate_tg10: float,
) -> str:
    if gap <= 0:
        return "DEGENERATE_NO_QUANT_GAP"
    if rec_tg10 is not None and rec_tg10 >= 0.60 and c_tg10 > c_rand10 and p_tg10_vs_rand10 < 0.05 and esc_rate_tg10 <= 0.12:
        return "SUPPORTED"
    if rec_tg10 is not None and rec_tg10 >= 0.60 and c_tg10 > c_rand10 and esc_rate_tg10 <= 0.12:
        return "PARTIAL_DIRECTIONAL_P_GE_005"
    if rec_tg10 is not None and rec_tg10 >= 0.30 and c_tg10 > c_rand10:
        return "PARTIAL"
    return "FALSIFIED"


def expected_passk_verdict(
    *,
    gap: int,
    rec_tg10: float | None,
    c_tg10: int,
    c_rand10: int,
    p_tg10_vs_rand10: float,
) -> str:
    if gap <= 0:
        return "DEGENERATE_NO_QUANT_GAP"
    if rec_tg10 is not None and rec_tg10 >= 0.60 and c_tg10 > c_rand10 and p_tg10_vs_rand10 < 0.05:
        return "SUPPORTED"
    if rec_tg10 is not None and rec_tg10 >= 0.60 and c_tg10 > c_rand10:
        return "PARTIAL_DIRECTIONAL_P_GE_005"
    if rec_tg10 is not None and rec_tg10 >= 0.30 and c_tg10 > c_rand10:
        return "PARTIAL"
    return "FALSIFIED"


def verify_nvml_and_escalation(stage1_tel: Mapping[str, Mapping[str, Any]], agg_tel: Mapping[str, Mapping[str, Any]]) -> None:
    expected_arms = (
        "Arm_A_BF16",
        "Arm_B_Quant",
        "Arm_C_TubeGuard10",
        "Arm_C2_TubeGuard5",
        "Arm_D_Random10",
        "Arm_E_Entropy10",
    )
    for arm in expected_arms:
        check(arm in stage1_tel, f"Missing {arm} in stage1 arm_telemetry")
        check(arm in agg_tel, f"Missing {arm} in aggregated arm_telemetry")

        t1 = stage1_tel[arm]
        steps = int(t1["total_steps"])
        esc = int(t1["escalated_steps"])
        chg = int(t1["escalated_token_changed"])
        check(steps > 0, f"{arm}: non-positive total_steps")
        check(0 <= esc <= steps, f"{arm}: invalid escalated_steps={esc}/{steps}")
        check(0 <= chg <= esc, f"{arm}: invalid escalated_token_changed={chg}/{esc}")
        r_calc = float(esc) / float(steps)
        check(close_f(float(t1["empirical_escalation_rate"]), r_calc, 2e-6), f"{arm}: empirical_escalation_rate mismatch")
        if esc > 0:
            c_calc = float(chg) / float(esc)
            check(close_f(float(t1["escalated_token_change_rate"]), c_calc, 2e-6), f"{arm}: escalated_token_change_rate mismatch")

        # Strict budget & zero-escalation bounds on Stage 1
        if arm in ("Arm_A_BF16", "Arm_B_Quant"):
            check(esc == 0, f"{arm}: expected 0 escalations, got {esc}")
        elif arm == "Arm_C_TubeGuard10":
            check(r_calc <= 0.100001, f"Arm_C_TubeGuard10 exceeded 10.0% hard cap: {r_calc:.6f}")
        elif arm == "Arm_C2_TubeGuard5":
            check(r_calc <= 0.050001, f"Arm_C2_TubeGuard5 exceeded 5.0% hard cap: {r_calc:.6f}")
        elif arm == "Arm_E_Entropy10":
            check(r_calc <= 0.100001, f"Arm_E_Entropy10 exceeded 10.0% hard cap: {r_calc:.6f}")

        # Verify NVML telemetry & disclaimer on both Stage 1 and aggregated arm record
        nv = t1["nvml"]
        check(nv.get("nvml_methodology_disclaimer") == ENERGY_DISCLAIMER, f"{arm}: NVML disclaimer mismatch in stage1")
        check(bool(nv.get("nvml_available") is True), f"{arm}: real NVML unavailable")
        check(int(nv.get("nvml_samples", 0)) >= 10, f"{arm}: too few NVML samples")
        ej = float(nv["energy_j_total"])
        avg_w = float(nv["nvml_avg_power_w"])
        toks = int(t1["total_gen_tokens"])
        check(ej > 0.0 and avg_w > 0.0 and toks > 0, f"{arm}: non-positive NVML/token readings")
        check(close_f(float(nv["energy_wh_run"]), ej / 3600.0, 2e-4), f"{arm}: stage1 energy_wh_run mismatch")
        check(close_f(float(nv["energy_j_per_tok"]), ej / float(toks), 5e-4), f"{arm}: stage1 energy_j_per_tok mismatch")
        check(close_f(float(nv["energy_tok_per_j"]), float(toks) / ej, 5e-2), f"{arm}: stage1 energy_tok_per_j mismatch")

        ag = agg_tel[arm]
        check(ag.get("nvml_methodology_disclaimer") == ENERGY_DISCLAIMER, f"{arm}: NVML disclaimer mismatch in agg")
        ag_ej = float(ag["energy_j_total"])
        ag_toks = int(ag["total_gen_tokens"])
        ag_wall = float(ag["wall_seconds"])
        check(ag_ej > 0.0 and ag_toks > 0 and ag_wall > 0.0, f"{arm}: invalid agg NVML metrics")
        check(close_f(float(ag["energy_wh_run"]), ag_ej / 3600.0, 2e-4), f"{arm}: agg energy_wh_run mismatch")
        check(close_f(float(ag["energy_j_per_tok"]), ag_ej / float(ag_toks), 5e-4), f"{arm}: agg energy_j_per_tok mismatch")
        check(close_f(float(ag["energy_tok_per_j"]), float(ag_toks) / ag_ej, 5e-2), f"{arm}: agg energy_tok_per_j mismatch")
        check(close_f(float(ag["nvml_avg_power_w"]), ag_ej / ag_wall, 5e-2), f"{arm}: agg avg_power_w mismatch")

    # Verify matched-compute lock between Arm_C_TubeGuard10 and Arm_D_Random10
    r_tg10 = float(stage1_tel["Arm_C_TubeGuard10"]["empirical_escalation_rate"])
    r_rand10 = float(stage1_tel["Arm_D_Random10"]["empirical_escalation_rate"])
    check(
        abs(r_rand10 - r_tg10) <= 0.015,
        f"Matched-compute drift too large: Random10={r_rand10:.6f} vs TG10={r_tg10:.6f}",
    )


def verify_h6(h6: Mapping[str, Any]) -> dict[str, Any]:
    audit = h6["usws_audit"]
    check(bool(audit["all_changed_are_mlp_down_proj"] is True), "H6 USWS audit: non-MLP-down_proj adapter modified")
    check(int(audit["n_changed_adapters"]) > 0, "H6 USWS audit: 0 adapters modified")
    check(int(h6["total_proof_tokens"]) > 0, "H6: non-positive total_proof_tokens")

    prim = h6["theorem_level_primary"]
    check(int(prim["n_theorems"]) == 80, f"H6 primary n_theorems != 80: {prim['n_theorems']}")
    nm = prim["norm_margin_mean_per_thm"]
    dz = prim["delta_z_l2_mean_per_thm"]
    for key_stat in ("delta_mean", "wilcoxon_p_two_sided", "pre_mean", "post_mean"):
        check(math.isfinite(float(nm[key_stat])), f"H6 norm_margin {key_stat} non-finite")
        check(math.isfinite(float(dz[key_stat])), f"H6 delta_z_l2 {key_stat} non-finite")
    ci = nm["delta_mean_boot_ci95"]
    check(len(ci) == 2 and float(ci[0]) <= float(ci[1]), f"H6 bad bootstrap CI: {ci}")
    check(close_f(float(nm["post_mean"]) - float(nm["pre_mean"]), float(nm["delta_mean"]), 2e-5), "H6 delta_mean != post - pre")

    if float(nm["delta_mean"]) > 0.0 and float(nm["wilcoxon_p_two_sided"]) < 0.05 and float(ci[0]) > 0.0:
        exp_v = "SUPPORTED"
    elif (float(nm["delta_mean"]) > 0.0) or (float(dz["delta_mean"]) < 0.0 and float(dz["wilcoxon_p_two_sided"]) < 0.05):
        exp_v = "PARTIAL"
    else:
        exp_v = "FALSIFIED"
    check(h6["h6_verdict"] == exp_v, f"H6 verdict mismatch: recorded={h6['h6_verdict']}, expected={exp_v}")
    return {
        "h6_verdict": exp_v,
        "n_theorems": 80,
        "total_proof_tokens": int(h6["total_proof_tokens"]),
        "norm_margin_delta_mean": float(nm["delta_mean"]),
        "norm_margin_wilcoxon_p": float(nm["wilcoxon_p_two_sided"]),
    }


def verify_code_hygiene(study_dir: Path) -> None:
    py_files = [
        study_dir / "verify_tubeguard_e2e_lean4.py",
        study_dir / "test_mutations.py",
        study_dir / "scripts" / "run_tubeguard_e2e_lean4.py",
    ]
    for pf in py_files:
        if not pf.is_file():
            continue
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        check(not asserts, f"Bare assert statement(s) in {pf.name}: lines {asserts}")
        check(HOME_PREFIX not in src, f"Local home path leaked in {pf.name}")

    # Check STUDY.md and receipts for home paths and internal IDs
    for text_path in sorted(study_dir.rglob("*")):
        if not text_path.is_file() or text_path.name == "verify_tubeguard_e2e_lean4.py":
            continue
        if text_path.suffix not in (".md", ".json", ".sh", ".py"):
            continue
        txt = text_path.read_text(encoding="utf-8")
        check(HOME_PREFIX not in txt, f"Local home path leaked in {text_path.relative_to(study_dir)}")
        m = INTERNAL_ID_RE.search(txt)
        if m is not None:
            raise VerificationError(f"Internal ID '{m.group(0)}' leaked in {text_path.relative_to(study_dir)}")


def verify_sha256sums(study_dir: Path) -> int:
    sums_path = study_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return 0
    checked = 0
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        check(len(parts) == 2, f"Malformed SHA256SUMS line: {ln}")
        exp_hex, rel = parts[0], parts[1].lstrip("*").strip()
        target = study_dir / rel
        check(target.is_file(), f"SHA256SUMS target missing: {rel}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        check(actual == exp_hex, f"SHA256SUMS mismatch for {rel}: expected {exp_hex}, got {actual}")
        checked += 1
    return checked


def verify_study(study_dir: Path, *, check_hygiene: bool = True, check_sha256sums: bool = True) -> dict[str, Any]:
    receipts_dir = study_dir / "receipts"
    check(receipts_dir.is_dir(), f"Missing receipts dir: {receipts_dir}")

    sealed: dict[str, dict[str, Any]] = {}
    for fname in REQUIRED_RECEIPTS:
        sealed[fname] = verify_sealed_json(receipts_dir / fname)

    s0 = sealed["stage0_dev_calibration_receipt.json"]
    s1 = sealed["stage1_pass1_receipt.json"]
    s3 = sealed["stage3_h6_sleep_margin_receipt.json"]
    master = sealed["tubeguard_e2e_lean4_master_receipt.json"]

    # Cross-receipt consistency
    check(master["schema"] == "tubeguard_e2e_lean4_master_receipt.v1", f"Bad master schema: {master['schema']}")
    hw = master["hardware"]
    check(hw["lean_version"] == "4.36.0", f"Bad Lean version: {hw['lean_version']}")
    check(hw["axiom_mode"] == "pure_init", f"Bad axiom_mode: {hw['axiom_mode']}")
    check(bool(hw["use_leanchecker_fresh"] is True), "leanchecker --fresh not enabled")
    check(hw["nvml_methodology_disclaimer"] == ENERGY_DISCLAIMER, "Master hardware NVML disclaimer mismatch")

    gates = master["preregistered_gates"]
    check(bool(gates["zero_bf16_peeking"] is True), "zero_bf16_peeking must be True")
    check(bool(gates["disjoint_dev_calibration"] is True), "disjoint_dev_calibration must be True")
    check(close_f(float(gates["primary_gap_recovery_min"]), 0.60, 1e-9), "primary_gap_recovery_min != 0.60")
    check(close_f(float(gates["primary_beat_random_mcnemar_alpha"]), 0.05, 1e-9), "alpha != 0.05")

    da = master["data_audit"]
    check(int(da["n_dev_val"]) == 16, f"n_dev_val != 16: {da['n_dev_val']}")
    check(int(da["n_test_eval"]) == 80, f"n_test_eval != 80: {da['n_test_eval']}")
    check(int(da["dev_test_overlap"]) == 0, "dev/test overlap != 0")
    check(int(da["dev_cal_overlap"]) == 0, "dev/cal overlap != 0")
    check(int(da["test_cal_overlap"]) == 0, "test/cal overlap != 0")

    # Stage 0 consistency
    check(s0["selected_quant_scheme"] == master["models"]["selected_quant_scheme"], "Stage 0 scheme mismatch vs master")
    check(s0["selected_quant_scheme"] == s1["selected_quant_scheme"], "Stage 0 scheme mismatch vs Stage 1")
    check(int(s0["dev_calibration_tokens"]) > 0, "Stage 0 dev_calibration_tokens <= 0")
    check(int(s0["dev_lean_grade"]["total_axiom_violations"]) == 0, "Stage 0 axiom violations != 0")

    # Stage 1 (80/80 Pass@1) exact-Q verification
    check(int(s1["lean_grade"]["total_axiom_violations"]) == 0, "Stage 1 axiom violations != 0")
    check(int(master["stage1_pass1"]["total_axiom_violations"]) == 0, "Master Stage 1 axiom violations != 0")
    check(master["stage1_pass1"]["comparisons"] == s1["comparisons"], "Master Stage 1 comparisons != Stage 1 receipt")

    s1_summary = verify_comparison_block(
        label="Stage1_Pass1_80",
        summary_by_arm=s1["lean_grade"]["summary_by_arm"],
        comp=s1["comparisons"],
        ids_key="pass1_record_ids",
        expected_n=80,
        has_tg5=True,
    )

    # Verify NVML telemetry & strict escalation budget compliance
    verify_nvml_and_escalation(s1["arm_telemetry"], master["arm_telemetry_aggregated"])

    # Verify honest Law-4 Primary Verdict recomputation
    c1 = s1["comparisons"]
    exp_v1 = expected_primary_verdict(
        gap=int(c1["bf16_minus_quant_gap"]),
        rec_tg10=c1["gap_recovery_tubeguard_10"],
        c_tg10=int(c1["counts"]["tubeguard_10"]),
        c_rand10=int(c1["counts"]["random_10"]),
        p_tg10_vs_rand10=float(c1["mcnemar_exact"]["tg10_vs_random10"]["p_two_sided"]),
        esc_rate_tg10=float(s1["arm_telemetry"]["Arm_C_TubeGuard10"]["empirical_escalation_rate"]),
    )
    check(
        master["verdicts"]["primary_pass1_e2e_tubeguard"] == exp_v1,
        f"Primary verdict mismatch: recorded={master['verdicts']['primary_pass1_e2e_tubeguard']}, expected={exp_v1}",
    )

    # Optional Stage 2 Pass@k verification
    s2_blk = master["stage2_passk"]
    completed_k = int(s2_blk["completed_k"])
    check(int(s2_blk["total_axiom_violations"]) == 0, "Stage 2 axiom violations != 0")
    s2_summary: dict[str, Any] | None = None
    if completed_k > 1:
        s2_n = int(s2_blk["n_theorems"])
        s2_summary = verify_comparison_block(
            label=f"Stage2_Pass{completed_k}_N{s2_n}",
            summary_by_arm=s2_blk["lean_grade_summary"],
            comp=s2_blk["comparisons"],
            ids_key="solved_record_ids",
            expected_n=s2_n,
            has_tg5=False,
        )
        ck = s2_blk["comparisons"]
        exp_vk = expected_passk_verdict(
            gap=int(ck["bf16_minus_quant_gap"]),
            rec_tg10=ck["gap_recovery_tubeguard_10"],
            c_tg10=int(ck["counts"]["tubeguard_10"]),
            c_rand10=int(ck["counts"]["random_10"]),
            p_tg10_vs_rand10=float(ck["mcnemar_exact"]["tg10_vs_random10"]["p_two_sided"]),
        )
        check(
            master["verdicts"]["secondary_passk_e2e_tubeguard"] == exp_vk,
            f"Pass@{completed_k} verdict mismatch: recorded={master['verdicts']['secondary_passk_e2e_tubeguard']}, expected={exp_vk}",
        )
        # Also verify standalone stage2_pass{k}_receipt.json if present
        for k_i in range(2, completed_k + 1):
            p_k = receipts_dir / f"stage2_pass{k_i}_receipt.json"
            if p_k.is_file():
                verify_sealed_json(p_k)
    else:
        check(master["verdicts"]["secondary_passk_e2e_tubeguard"] is None, "Expected None secondary_passk verdict when completed_k==1")

    # Stage 3 H6 verification
    check(master["stage3_h6_sleep_margin"] == s3, "Master Stage 3 H6 != Stage 3 receipt")
    h6_summary = verify_h6(s3)
    check(master["verdicts"]["h6_sleep_margin_widening"] == h6_summary["h6_verdict"], "Master H6 verdict != Stage 3 verdict")

    if check_hygiene:
        verify_code_hygiene(study_dir)
    n_sha = verify_sha256sums(study_dir) if check_sha256sums else 0

    return {
        "status": "PASS",
        "selected_quant_scheme": master["models"]["selected_quant_scheme"],
        "stage1_pass1": s1_summary,
        "stage2_completed_k": completed_k,
        "stage2_passk": s2_summary,
        "stage3_h6": h6_summary,
        "verdicts": master["verdicts"],
        "sha256sums_verified": n_sha,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify TubeGuard E2E Lean 4.36.0 + H6 receipts in exact Q.")
    ap.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--skip-hygiene", action="store_true")
    ap.add_argument("--skip-sha256sums", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    result = verify_study(
        args.study_dir.resolve(),
        check_hygiene=not args.skip_hygiene,
        check_sha256sums=not args.skip_sha256sums,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        v = result["verdicts"]
        c = result["stage1_pass1"]["counts"]
        print(
            f"PASS | Q*={result['selected_quant_scheme']} | "
            f"Pass@1(80): BF16={c['bf16']}, Quant={c['quant']}, TG10={c['tubeguard_10']}, "
            f"TG5={c['tubeguard_5']}, Rand10={c['random_10']}, Ent10={c['entropy_10']} | "
            f"primary={v['primary_pass1_e2e_tubeguard']} | h6={v['h6_sleep_margin_widening']} | "
            f"sha256sums={result['sha256sums_verified']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
