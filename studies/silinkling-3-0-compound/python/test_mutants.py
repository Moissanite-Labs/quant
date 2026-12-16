#!/usr/bin/env python3
"""Adversarial AST, receipt-tamper, gate-logic, and Schmitt-PAC mutation suite.

Runs purely on the Python standard library (zero PyTorch/Transformers/network
dependencies) and produces deterministic, byte-identical JSON output across
-I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


def _load_verifier_module():
    vpath = Path(__file__).resolve().parent / "verify_silinkling3_receipts.py"
    spec = importlib.util.spec_from_file_location("verify_silinkling3_receipts", str(vpath))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load verifier module from {vpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_VERIFIER = _load_verifier_module()
recompute_fail_closed_gates = _VERIFIER.recompute_fail_closed_gates
verify_schmitt_dwell_theorem = _VERIFIER.verify_schmitt_dwell_theorem
verify_study_dir = _VERIFIER.verify_study_dir


def _require_raises(fn: Any, label: str) -> str:
    try:
        fn()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"MUTANT SURVIVED ({label}): verifier failed to reject tamper")


def _clone_study_to_tmp(src_study: Path, dst_study: Path) -> None:
    shutil.copytree(src_study / "receipts", dst_study / "receipts")
    shutil.copy2(src_study / "preregistration.json", dst_study / "preregistration.json")


def run_all_mutants(study_dir: Path) -> dict[str, Any]:
    results: dict[str, str] = {}

    # Baseline sanity: unmodified study MUST verify cleanly
    base_report = verify_study_dir(study_dir)
    if base_report["final_ship_verdict"] != "NO-GO":
        raise RuntimeError("Baseline study did not verify as fail-closed NO-GO")

    # M1: Tamper preregistration.json SHA-256 -> MUST FAIL
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _clone_study_to_tmp(study_dir, d)
        p = d / "preregistration.json"
        p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        results["M1_prereg_sha_tamper"] = _require_raises(lambda: verify_study_dir(d), "M1")

    # M2: Forge p12 correct=True AND update verdict input SHA -> item-sum check MUST FAIL
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _clone_study_to_tmp(study_dir, d)
        p = d / "receipts" / "stage2_arm_v2_loop_rem.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        for it in obj["summary"]["items"]:
            if it["id"] == "p12":
                it["correct"] = True
        p.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
        vp = d / "receipts" / "silinkling3_nogo_verdict.json"
        vobj = json.loads(vp.read_text(encoding="utf-8"))
        vobj["input_receipt_sha256"]["stage2_arm_v2_loop_rem.json"] = _VERIFIER._sha256_file(p)
        vp.write_text(json.dumps(vobj, indent=2, sort_keys=True), encoding="utf-8")
        results["M2_arm3_item_forgery"] = _require_raises(lambda: verify_study_dir(d), "M2")

    # M3: Forge final_ship_verdict="GO" on regressed receipts -> MUST FAIL
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _clone_study_to_tmp(study_dir, d)
        p = d / "receipts" / "silinkling3_nogo_verdict.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["final_ship_verdict"] = "GO"
        obj["hf_publish_action"] = "PUBLISHED"
        p.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
        results["M3_forged_go_verdict"] = _require_raises(lambda: verify_study_dir(d), "M3")

    # M4: Tamper candidate_delta_sha256 AND update verdict input SHA -> delta SHA lock MUST FAIL
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _clone_study_to_tmp(study_dir, d)
        p = d / "receipts" / "stage2_arm_v2_loop_rem.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["delta_sha256"] = "0" * 64
        p.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
        vp = d / "receipts" / "silinkling3_nogo_verdict.json"
        vobj = json.loads(vp.read_text(encoding="utf-8"))
        vobj["input_receipt_sha256"]["stage2_arm_v2_loop_rem.json"] = _VERIFIER._sha256_file(p)
        vp.write_text(json.dumps(vobj, indent=2, sort_keys=True), encoding="utf-8")
        results["M4_delta_sha_tamper"] = _require_raises(lambda: verify_study_dir(d), "M4")

    # M5: Gate logic positive/negative boundary tests on synthetic receipts
    rdir = study_dir / "receipts"
    s0 = json.loads((rdir / "stage0_v2_baseline.json").read_text(encoding="utf-8"))
    s1 = json.loads((rdir / "stage1_loop_rem_sweep.json").read_text(encoding="utf-8"))
    a1 = json.loads((rdir / "stage2_arm_v2_baseline.json").read_text(encoding="utf-8"))
    a2 = json.loads((rdir / "stage2_arm_v2_schmitt_pac.json").read_text(encoding="utf-8"))
    a3 = json.loads((rdir / "stage2_arm_v2_loop_rem.json").read_text(encoding="utf-8"))

    # M5a: Real data -> NO-GO
    g_real = recompute_fail_closed_gates(s0, s1, a1, a2, a3)
    if g_real["gate_a_keep_loop_rem"] or g_real["gate_b_ship_go"]:
        raise RuntimeError("M5a failed: real 19/20 receipts must evaluate to NO-GO")

    # M5b: Counterfactual non-regressing 20/20 Arm 3 -> GO with opt-in Schmitt-PAC
    a3_20 = copy.deepcopy(a3)
    a3_20["summary"]["n_correct"] = 20
    a3_20["summary"]["trap_correct"] = 16
    a3_20["summary"]["n_stalled"] = 0
    g_20 = recompute_fail_closed_gates(s0, s1, a1, a2, a3_20)
    if not (g_20["gate_a_keep_loop_rem"] and g_20["gate_b_ship_go"] and g_20["selected_arm"] == "v3_loop_rem_with_opt_in_schmitt_pac"):
        raise RuntimeError(f"M5b failed: counterfactual 20/20 should evaluate to opt-in GO, got {g_20}")

    # M5c: Counterfactual 20/20 Arm 3 with WT2 KLD > 0.010 -> MUST FAIL Gate A & Gate B
    s1_bad_kld = copy.deepcopy(s1)
    s1_bad_kld["sweep_arms"]["eps_0p75"]["kld_ppl"]["wt2_kld"] = 0.015
    g_kld = recompute_fail_closed_gates(s0, s1_bad_kld, a1, a2, a3_20)
    if g_kld["gate_a_keep_loop_rem"] or g_kld["gate_b_ship_go"]:
        raise RuntimeError(f"M5c failed: WT2 KLD=0.015 must fail Gate A and Gate B, got {g_kld}")
    results["M5_gate_boundary_checks"] = "KILLED_ALL_3_BOUNDARIES"

    # M6: Schmitt-PAC dwell theorem invalid thresholds -> MUST FAIL
    bad_cfg = {
        "theta_low": 0.60,
        "theta_high": 0.50,
        "delta_max": 0.20,
        "ema_alpha": 0.25,
        "r": 4,
        "dwell_required": 3,
        "min_chunks": 192,
    }
    results["M6_schmitt_invalid_thresholds"] = _require_raises(
        lambda: verify_schmitt_dwell_theorem(bad_cfg), "M6"
    )

    # M7: AST bare-assert detector across all study python/*.py files + synthetic injection
    py_dir = study_dir / "python"
    py_files = sorted(py_dir.glob("*.py"))
    if len(py_files) < 5:
        raise RuntimeError(f"Expected >=5 Python files in {py_dir}, found {len(py_files)}")
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=pf.name)
        bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        if bare:
            raise RuntimeError(f"Bare assert found in {pf.name} at lines {bare}")
    # Verify synthetic bare-assert mutant IS caught by AST scanner
    syn_tree = ast.parse("def f(x):\n    assert x > 0\n    return x\n")
    syn_bare = [n.lineno for n in ast.walk(syn_tree) if isinstance(n, ast.Assert)]
    if syn_bare != [2]:
        raise RuntimeError("M7 synthetic AST assert detector failed")
    results["M7_ast_zero_bare_asserts"] = f"VERIFIED_0_ASSERTS_ACROSS_{len(py_files)}_FILES"

    return {
        "status": "ALL_MUTANTS_KILLED",
        "mutants_killed": len(results),
        "details": results,
    }


def main() -> int:
    study_dir = Path(__file__).resolve().parent.parent
    report = run_all_mutants(study_dir)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
