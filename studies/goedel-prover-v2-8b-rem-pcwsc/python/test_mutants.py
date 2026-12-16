#!/usr/bin/env python3
"""100%-Killed Tamper & AST Mutation Test Suite.

Exercises 10 cryptographic/invariant receipt-tamper mutants against
`verify_goedel_rem_pcwsc_receipts.py` plus 3 AST code mutants against
`grade_lean_candidates.py` and 3 exact-statistics unit checks.
Runs cleanly with Python standard library only under `-I -B`, `-I -O -B`,
and `-I -B -W error`. Zero bare `assert` statements.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from verify_goedel_rem_pcwsc_receipts import (  # noqa: E402
    canonical_json_bytes,
    exact_mcnemar_two_sided,
    holm_bonferroni,
    require_ok,
    verify_study_dir,
    wilson_ci_95,
)


def _reseal(path: Path, obj: dict[str, Any], mode: str = "compact") -> str:
    body = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body, mode=mode)).hexdigest()
    body["receipt_sha256"] = sha
    path.write_text(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return sha


def _force_writable_rmtree(root: Path) -> None:
    if not root.exists():
        return
    for cur, dirs, files in os.walk(root):
        cp = Path(cur)
        cp.chmod(cp.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR | stat.S_IXUSR)
        for fn in files:
            fp = cp / fn
            fp.chmod(fp.stat().st_mode | stat.S_IWUSR | stat.S_IRUSR)
    shutil.rmtree(root)


def _copy_study_snapshot(dst: Path) -> None:
    shutil.copy2(STUDY_DIR / "preregistration.json", dst / "preregistration.json")
    shutil.copytree(STUDY_DIR / "receipts", dst / "receipts")


def _m01_flip_p1c(root: Path) -> None:
    p = root / "preregistration.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["method_constraints"]["p1c_no_prequant_wtnrem_ahead_of_pcwsc"] = False
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _m02_unresealed_arm_kld(root: Path) -> None:
    p = root / "receipts" / "arm_Arm5_4b_PCWSC_DRQ.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["ppl_kld"]["test_proof_kld_vs_bf16"] = round(float(obj["ppl_kld"]["test_proof_kld_vs_bf16"]) + 0.0001, 6)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _m03_resealed_arm_drift(root: Path) -> None:
    p = root / "receipts" / "arm_Arm5_4b_PCWSC_DRQ.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["ppl_kld"]["test_proof_kld_vs_bf16"] = round(float(obj["ppl_kld"]["test_proof_kld_vs_bf16"]) + 0.0001, 6)
    _reseal(p, obj, mode="indent2_nl")


def _m04_resealed_axiom_violation(root: Path) -> None:
    p = root / "receipts" / "d1d2_lean_grade_report.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["total_axiom_violations"] = 1
    _reseal(p, obj)


def _m05_resealed_arm_partition_drop(root: Path) -> None:
    p = root / "receipts" / "stage_d1d2_gpu_diagnostics.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["budget_stopped_arms"] = obj["budget_stopped_arms"][:-1]
    _reseal(p, obj)


def _m06_resealed_orth_leak(root: Path) -> None:
    p = root / "receipts" / "stage_d1d2_gpu_diagnostics.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["rem_subspace_summary"]["max_v_rem_orth_leak"] = 0.005
    _reseal(p, obj)


def _m07_resealed_fwht_parity(root: Path) -> None:
    p = root / "receipts" / "stage_d1d2_gpu_diagnostics.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["on_gpu_math_selfcheck_by_gpu"]["h200"]["fwht_exact_invariance_diff"] = 0.01
    _reseal(p, obj)


def _m08_resealed_budget_over_cap(root: Path) -> None:
    p = root / "receipts" / "hf_job_execution_metadata.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["jobs"][0]["estimated_usd"] = round(float(obj["jobs"][0]["estimated_usd"]) + 1.0, 4)
    obj["total_estimated_usd"] = round(sum(float(j["estimated_usd"]) for j in obj["jobs"]), 4)
    _reseal(p, obj)


def _m09_resealed_pack_selfcheck_fail(root: Path) -> None:
    p = root / "receipts" / "stage_d1d2_gpu_diagnostics.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["on_gpu_math_selfcheck_by_gpu"]["a100"]["bit_exact_pack_unpack"] = False
    _reseal(p, obj)


def _m10_resealed_d0_chain_break(root: Path) -> None:
    p = root / "receipts" / "d0_preflight_meta.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["total_candidates"] = int(obj["total_candidates"]) + 1
    _reseal(p, obj, mode="indent2_nl")


class _ReturnFalseMutator(ast.NodeTransformer):
    def __init__(self, target_func: str) -> None:
        self.target_func = target_func
        self.mutated = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == self.target_func:
            self.mutated = True
            node.body = [ast.Return(value=ast.Constant(value=False))]
        return node


def _run_ast_grader_mutant(func_name: str, tmp_root: Path) -> bool:
    src = (THIS_DIR / "grade_lean_candidates.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mut = _ReturnFalseMutator(func_name)
    mutated_tree = mut.visit(tree)
    ast.fix_missing_locations(mutated_tree)
    require_ok(mut.mutated, "ERR_MUT_NOT_APPLIED", f"Failed to locate function {func_name}")
    mut_path = tmp_root / f"mut_{func_name}.py"
    mut_path.write_text(ast.unparse(mutated_tree) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(mut_path), "--selftest"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode != 0


def run_all_mutants() -> dict[str, Any]:
    mc = exact_mcnemar_two_sided({"a", "b", "c"}, {"a", "d", "e", "f", "g", "h", "i", "j"})
    require_ok(
        abs(mc["exact_two_sided_p"] - round(92.0 / 512.0, 6)) < 1e-6,
        "ERR_MCNEMAR_UNIT",
        f"Unexpected McNemar p={mc['exact_two_sided_p']}",
    )
    lo, hi = wilson_ci_95(11, 80)
    require_ok(0.07 < lo < 0.09 and 0.22 < hi < 0.24, "ERR_WILSON_UNIT", f"Unexpected Wilson CI {(lo, hi)}")
    hb = holm_bonferroni({"x": 0.01, "y": 0.04, "z": 0.20})
    require_ok(
        abs(hb["x"] - 0.03) < 1e-6 and abs(hb["y"] - 0.08) < 1e-6 and abs(hb["z"] - 0.20) < 1e-6,
        "ERR_HOLM_UNIT",
        f"Unexpected Holm {hb}",
    )

    baseline = verify_study_dir(STUDY_DIR)
    require_ok(baseline.get("status") == "PASS", "ERR_BASELINE_FAIL", "Genuine study failed verification")

    receipt_mutants: list[tuple[str, Callable[[Path], None], str]] = [
        ("M01_flip_p1c", _m01_flip_p1c, "ERR_P1C_VIOLATION"),
        ("M02_unresealed_arm_kld", _m02_unresealed_arm_kld, "ERR_SEAL_MISMATCH"),
        ("M03_resealed_arm_drift", _m03_resealed_arm_drift, "ERR_ARM_SUMMARY_DRIFT"),
        ("M04_resealed_axiom_violation", _m04_resealed_axiom_violation, "ERR_AXIOM_VIOLATION"),
        ("M05_resealed_arm_partition_drop", _m05_resealed_arm_partition_drop, "ERR_ARM_PARTITION_DRIFT"),
        ("M06_resealed_orth_leak", _m06_resealed_orth_leak, "ERR_REM_ORTH"),
        ("M07_resealed_fwht_parity", _m07_resealed_fwht_parity, "ERR_FWHT_PARITY"),
        ("M08_resealed_budget_over_cap", _m08_resealed_budget_over_cap, "ERR_BUDGET_CAP"),
        ("M09_resealed_pack_selfcheck_fail", _m09_resealed_pack_selfcheck_fail, "ERR_PACK_SELFCHECK"),
        ("M10_resealed_d0_chain_break", _m10_resealed_d0_chain_break, "ERR_CHAIN_GPU_D0"),
    ]

    results: dict[str, str] = {}
    killed = 0
    total = len(receipt_mutants) + 3

    tmp_base = Path(tempfile.mkdtemp(prefix="goedel_rem_mutants_"))
    try:
        for name, mutator, expected_err in receipt_mutants:
            snap = tmp_base / name
            snap.mkdir(parents=True, exist_ok=True)
            _copy_study_snapshot(snap)
            mutator(snap)
            caught = False
            err_msg = ""
            try:
                verify_study_dir(snap)
            except Exception as exc:
                err_msg = str(exc)
                if expected_err in err_msg:
                    caught = True
            require_ok(caught, "ERR_MUTANT_SURVIVED", f"Mutant {name} survived or wrong code (expected {expected_err}, got {err_msg!r})")
            results[name] = f"KILLED ({expected_err})"
            killed += 1

        for idx, fn_name in enumerate(
            ("detect_tactic_loop", "detect_mathlib_hallucination", "detect_sorry_or_axiom"),
            start=11,
        ):
            m_label = f"M{idx:02d}_ast_{fn_name}"
            died = _run_ast_grader_mutant(fn_name, tmp_base)
            require_ok(died, "ERR_AST_MUTANT_SURVIVED", f"AST mutant {m_label} survived grader selftest")
            results[m_label] = "KILLED (selftest_nonzero)"
            killed += 1
    finally:
        _force_writable_rmtree(tmp_base)

    require_ok(killed == total, "ERR_KILL_RATE", f"Expected {total}/{total} killed, got {killed}/{total}")
    return {
        "schema": "goedel_v2_8b_mutant_suite.v1",
        "status": "PASS",
        "killed": killed,
        "total": total,
        "kill_rate_pct": 100.0,
        "mutants": results,
    }


def main() -> None:
    res = run_all_mutants()
    print(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
