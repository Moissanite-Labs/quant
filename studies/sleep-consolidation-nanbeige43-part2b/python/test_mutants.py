#!/usr/bin/env python3
"""Adversarial single-site AST mutation and receipt-tamper test suite for
`verify_sleep_part2b_receipts.py`.

Zero third-party dependencies. Zero bare assert statements.
Byte-identical JSON output under `python3 -I -B`, `python3 -I -O -B`,
and `python3 -I -B -W error`.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import pathlib
import shutil
import stat
import sys
import tempfile
from typing import Any, Callable


THIS_DIR = pathlib.Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
VERIFIER_PATH = THIS_DIR / "verify_sleep_part2b_receipts.py"


class MutantSuiteError(RuntimeError):
    """Fail-closed error when any tamper or AST mutant survives."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise MutantSuiteError(msg)


def load_verifier_module_from_tree(tree: ast.AST, filename: str) -> dict[str, Any]:
    ast.fix_missing_locations(tree)
    code = compile(tree, filename, "exec")
    ns: dict[str, Any] = {"__name__": "verify_sleep_part2b_receipts_mut", "__file__": str(VERIFIER_PATH)}
    exec(code, ns)
    return ns


def canonical_receipt_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def reseal_receipt(path: pathlib.Path, mutator: Callable[[dict[str, Any]], None]) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    mutator(obj)
    no_hash = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    import hashlib

    obj["receipt_sha256"] = hashlib.sha256(canonical_receipt_bytes(no_hash)).hexdigest()
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def flip_verdict(v: str) -> str:
    return "FALSIFIED" if v != "FALSIFIED" else "VERIFIED"


def copy_study_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n == "__pycache__" or n.endswith(".pyc")}

    shutil.copytree(src, dst, ignore=_ignore)
    for root, dirs, files in os.walk(dst):
        root_path = pathlib.Path(root)
        root_path.chmod(root_path.stat().st_mode | stat.S_IWUSR)
        for name in dirs:
            p = root_path / name
            p.chmod(p.stat().st_mode | stat.S_IWUSR)
        for name in files:
            p = root_path / name
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | stat.S_IWUSR)


def build_tamper_fixtures(study_dir: pathlib.Path, tmp_root: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """Build single-field adversarial tamper copies of the verified study directory."""
    fixtures: list[tuple[str, pathlib.Path]] = []

    def _add(name: str, fn: Callable[[pathlib.Path], None]) -> None:
        dst = tmp_root / name
        copy_study_tree(study_dir, dst)
        fn(dst)
        fixtures.append((name, dst))

    def _t_prereg_body(d: pathlib.Path) -> None:
        p = d / "preregistration.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["environment_and_compute_budget"]["seed"] = 999
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _t_prereg_lock(d: pathlib.Path) -> None:
        p = d / "preregistration.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["locked_preregistration_sha256"] = "0" * 64
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _t_script_tamper(d: pathlib.Path) -> None:
        p = d / "python" / "run_sleep_part2b.py"
        p.write_text(p.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")

    def _t_p0_selfhash(d: pathlib.Path) -> None:
        p = d / "receipts" / "stage_p0_parity.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["receipt_sha256"] = "a" * 64
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _t_p0_ppl_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["bf16_baseline"]["wt2_val"]["wt2_ppl"] = 35.0

        reseal_receipt(d / "receipts" / "stage_p0_parity.json", _m)

    def _t_p0_orth_leak_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["fast_hessian_and_rem"]["rem_subspace_extraction"]["max_v_rem_orth_leak"] = 2e-4

        reseal_receipt(d / "receipts" / "stage_p0_parity.json", _m)

    def _t_p2_p2a_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["P2a_therapeutic_window"]["verdict"] = flip_verdict(o["gates"]["P2a_therapeutic_window"]["verdict"])

        reseal_receipt(d / "receipts" / "stage_p2_rem_ladder.json", _m)

    def _t_p2_p2b_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["P2b_live_overdose_cliff"]["verdict"] = flip_verdict(o["gates"]["P2b_live_overdose_cliff"]["verdict"])

        reseal_receipt(d / "receipts" / "stage_p2_rem_ladder.json", _m)

    def _t_p2_eps_star_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["selected_eps_star"] = 0.50

        reseal_receipt(d / "receipts" / "stage_p2_rem_ladder.json", _m)

    def _t_p1rtn_uncapped_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["uncapped_3b_vs_hard_shy"]["verdict"] = flip_verdict(o["gates"]["uncapped_3b_vs_hard_shy"]["verdict"])

        reseal_receipt(d / "receipts" / "stage_p1c_uncapped_rtn.json", _m)

    def _t_p1rtn_torpor_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["torpor_freeze_anti_example"]["verdict"] = flip_verdict(
                o["gates"]["torpor_freeze_anti_example"]["verdict"]
            )

        reseal_receipt(d / "receipts" / "stage_p1c_uncapped_rtn.json", _m)

    def _t_p1rtn_amgm_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["cached_cholesky_summary"]["amgm_and_torpor_by_cfg"]["wt_a5e-2_g0.35"]["max_emp_over_theo_amgm_ratio"] = 1.05

        reseal_receipt(d / "receipts" / "stage_p1c_uncapped_rtn.json", _m)

    def _t_p1pc_resume_sha_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["resumed_from_sealed_receipts"]["stage_p0_parity_receipt_sha256"] = "b" * 64

        reseal_receipt(d / "receipts" / "stage_p1c_pcwsc_uncapped.json", _m)

    def _t_p1pc_4b_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["P1c_4b_pcwsc_drq"]["verdict"] = flip_verdict(o["gates"]["P1c_4b_pcwsc_drq"]["verdict"])

        reseal_receipt(d / "receipts" / "stage_p1c_pcwsc_uncapped.json", _m)

    def _t_p1pc_3b_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["P1c_3b_pcwsc_drq"]["verdict"] = flip_verdict(o["gates"]["P1c_3b_pcwsc_drq"]["verdict"])

        reseal_receipt(d / "receipts" / "stage_p1c_pcwsc_uncapped.json", _m)

    def _t_p3_zero_drift_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["zero_drift_verification"]["weights_sha256_after"] = "c" * 64

        reseal_receipt(d / "receipts" / "stage_p3_braid.json", _m)

    def _t_p3_factorial_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["factorial_and_commutator_summary"]["pcwsc_drq_4b"]["interaction_delta_kld_wt_then_rem"] += 0.05

        reseal_receipt(d / "receipts" / "stage_p3_braid.json", _m)

    def _t_p3_verdict_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["gates"]["P3_braid_synergy_and_commutator"]["verdict"] = flip_verdict(
                o["gates"]["P3_braid_synergy_and_commutator"]["verdict"]
            )

        reseal_receipt(d / "receipts" / "stage_p3_braid.json", _m)

    def _t_p3_nvml_disc_resealed(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["nvml_telemetry"]["nvml_methodology_disclaimer"] = "gpu power"

        reseal_receipt(d / "receipts" / "stage_p3_braid.json", _m)

    def _t_meta_spend(d: pathlib.Path) -> None:
        p = d / "receipts" / "hf_job_execution_metadata.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["compute_spend_usd"]["total_all_jobs_running_cost_usd"] += 0.05
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _t_neutral_leak(d: pathlib.Path) -> None:
        tok = chr(47) + "ho" + "me" + chr(47) + "leak"
        (d / "receipts" / "stray_note.txt").write_text(tok + "\n", encoding="utf-8")

    def _t_bytecode_artifact(d: pathlib.Path) -> None:
        (d / "python" / "stale.pyc").write_bytes(b"\x00\x00\x00\x00")

    def _t_nvml_zero_power(d: pathlib.Path) -> None:
        def _m(o: dict[str, Any]) -> None:
            o["nvml_telemetry"]["nvml_avg_power_w"] = 0.0

        reseal_receipt(d / "receipts" / "stage_p0_parity.json", _m)

    _add("tamper_prereg_body", _t_prereg_body)
    _add("tamper_prereg_lock_sha", _t_prereg_lock)
    _add("tamper_script_byte", _t_script_tamper)
    _add("tamper_p0_selfhash", _t_p0_selfhash)
    _add("tamper_p0_ppl_resealed", _t_p0_ppl_resealed)
    _add("tamper_p0_orth_leak_resealed", _t_p0_orth_leak_resealed)
    _add("tamper_p2_p2a_verdict_resealed", _t_p2_p2a_verdict_resealed)
    _add("tamper_p2_p2b_verdict_resealed", _t_p2_p2b_verdict_resealed)
    _add("tamper_p2_eps_star_resealed", _t_p2_eps_star_resealed)
    _add("tamper_p1rtn_uncapped_verdict_resealed", _t_p1rtn_uncapped_verdict_resealed)
    _add("tamper_p1rtn_torpor_verdict_resealed", _t_p1rtn_torpor_verdict_resealed)
    _add("tamper_p1rtn_amgm_resealed", _t_p1rtn_amgm_resealed)
    _add("tamper_p1pc_resume_sha_resealed", _t_p1pc_resume_sha_resealed)
    _add("tamper_p1pc_4b_verdict_resealed", _t_p1pc_4b_verdict_resealed)
    _add("tamper_p1pc_3b_verdict_resealed", _t_p1pc_3b_verdict_resealed)
    _add("tamper_p3_zero_drift_resealed", _t_p3_zero_drift_resealed)
    _add("tamper_p3_factorial_resealed", _t_p3_factorial_resealed)
    _add("tamper_p3_verdict_resealed", _t_p3_verdict_resealed)
    _add("tamper_p3_nvml_disc_resealed", _t_p3_nvml_disc_resealed)
    _add("tamper_meta_spend", _t_meta_spend)
    _add("tamper_neutral_leak", _t_neutral_leak)
    _add("tamper_bytecode_artifact", _t_bytecode_artifact)
    _add("tamper_nvml_zero_power", _t_nvml_zero_power)
    return fixtures


def run_classifier_boundary_oracles(ns: dict[str, Any]) -> None:
    """Exercise every branch and exact boundary of the 7 pure gate classifiers."""
    # 1. classify_p2a
    c_p2a = ns["classify_p2a"]
    # Exact VERIFIED boundary (kld=0.05, prompts=9, dred=0.05, beats orth via dred, beats raw ONLY via exact dred == raw_dred - 0.01)
    require(c_p2a(0.04, 9, 0.07 - 0.01, 0.0, 0.04, 0.10, 0.045, 0.07, 0.20) == ("VERIFIED", True, True), "p2a_v1")
    # Beats orth via ared only; beats raw ONLY via exact ared == raw_ared - 0.01 (kld < raw_kld <= 0.05)
    require(c_p2a(0.04, 9, 0.01, 0.07 - 0.01, 0.10, 0.04, 0.045, 0.20, 0.07) == ("VERIFIED", True, True), "p2a_v2")
    # Exact strict boundary on max(dred, ared) == 0.05
    require(c_p2a(0.05, 9, 0.05, 0.05, 0.04, 0.04, 0.051, 0.50, 0.50) == ("VERIFIED", True, True), "p2a_v3")
    # Exact boundary where raw_kld == 0.05 fails strict 0.05 < raw_kld -> beats_raw=False -> PARTIAL
    require(c_p2a(0.04, 9, 0.05, 0.05, 0.04, 0.04, 0.05, 0.50, 0.50) == ("PARTIAL", True, False), "p2a_b_raw05")
    # Fails strict (prompts=8), passes PARTIAL
    require(c_p2a(0.05, 8, 0.01, -0.02, 0.0, 0.0, 0.06, 0.0, 0.0)[0] == "PARTIAL", "p2a_p1")
    # Fails PARTIAL (kld > 0.05) -> FALSIFIED
    require(c_p2a(0.051, 9, 0.10, 0.10, 0.0, 0.0, 0.06, 0.0, 0.0)[0] == "FALSIFIED", "p2a_f1")
    # Fails PARTIAL (no positive suppression) -> FALSIFIED
    require(c_p2a(0.02, 9, 0.0, -0.01, -0.1, -0.1, 0.06, -0.1, -0.1)[0] == "FALSIFIED", "p2a_f2")
    # Fails PARTIAL (rem_kld >= raw_kld) -> FALSIFIED
    require(c_p2a(0.04, 9, 0.10, 0.10, 0.0, 0.0, 0.04, 0.0, 0.0)[0] == "FALSIFIED", "p2a_f3")
    # Fails strict (neither beats orth) -> PARTIAL
    require(c_p2a(0.02, 9, 0.06, 0.06, 0.06, 0.06, 0.06, 0.0, 0.0) == ("PARTIAL", False, True), "p2a_p2")
    # Fails strict (neither beats raw pareto) -> PARTIAL
    require(c_p2a(0.04, 9, 0.06, 0.06, 0.01, 0.01, 0.045, 0.20, 0.20) == ("PARTIAL", True, False), "p2a_p3")

    # 2. classify_p2b
    c_p2b = ns["classify_p2b"]
    require(c_p2b(0.51, 1.0, 1.0, 1.0, 9) == "VERIFIED", "p2b_v1")
    require(c_p2b(0.50, 3.0, 1.0, 1.50, 9) == "VERIFIED", "p2b_v2")
    require(c_p2b(0.40, 1.0, 3.0, 1.0, 5) == "VERIFIED", "p2b_v3")
    require(c_p2b(0.50, 3.0, 1.0, 1.49, 6) == "PARTIAL", "p2b_p1")
    require(c_p2b(0.30, 1.5, 1.5, 1.50, 6) == "PARTIAL", "p2b_p2")
    require(c_p2b(0.30, 1.5, 2.0, 1.20, 6) == "PARTIAL", "p2b_p3")
    require(c_p2b(0.50, 2.99, 1.99, 1.49, 6) == "FALSIFIED", "p2b_f1")

    # 3. classify_uncapped_3b (exact strict-< boundaries)
    c_u3 = ns["classify_uncapped_3b"]
    require(c_u3(True, 1.60, 70.0, 3.0, 3.5) == "VERIFIED", "u3_v1")
    require(c_u3(True, 1.6794, 70.0, 3.0, 3.5) == "PARTIAL", "u3_p1")
    require(c_u3(True, 1.60, 76.45, 3.0, 3.5) == "PARTIAL", "u3_p2")
    require(c_u3(True, 2.28, 120.0, 3.0, 3.5) == "PARTIAL", "u3_p3")
    require(c_u3(True, 2.33749 - 0.05, 120.0, 3.0, 3.5) == "FALSIFIED", "u3_f1")
    require(c_u3(False, 1.50, 60.0, 3.0, 3.5) == "FALSIFIED", "u3_f2")
    require(c_u3(True, 1.50, 60.0, 1.50, 3.5) == "FALSIFIED", "u3_f3")
    require(c_u3(True, 2.20, 120.0, 3.0, 2.20) == "FALSIFIED", "u3_f4")

    # 4. classify_torpor (exact strict-< boundaries)
    c_torp = ns["classify_torpor"]
    require(c_torp(2.0, 3.0, 2.4, 4.0, 0.02, 0.03, 0.45, 0.47) == ("VERIFIED", True, True), "torp_v1")
    require(c_torp(2.0, 3.0, 2.4, 4.0, 0.03, 0.03, 0.45, 0.47) == ("PARTIAL", True, False), "torp_p1")
    require(c_torp(3.0, 3.0, 2.4, 4.0, 0.02, 0.03, 0.45, 0.47) == ("PARTIAL", False, True), "torp_p2")
    require(c_torp(2.0, 3.0, 4.0, 4.0, 0.02, 0.03, 0.47, 0.47) == ("FALSIFIED", False, False), "torp_f1")

    # 5. classify_p1c_4b (exact strict-< boundaries)
    c_4b = ns["classify_p1c_4b"]
    require(c_4b(0.18, 0.19, 0.20) == "VERIFIED", "p1c4_v1")
    require(c_4b(0.19, 0.19, 0.20) == "PARTIAL", "p1c4_p0")
    require(c_4b(0.21, 0.19, 0.22) == "PARTIAL", "p1c4_p1")
    require(c_4b(0.211, 0.19, 0.22) == "FALSIFIED", "p1c4_f1")
    require(c_4b(0.18, 0.19, 0.18) == "FALSIFIED", "p1c4_f2")

    # 6. classify_p1c_3b (exact strict-< boundaries)
    c_3b = ns["classify_p1c_3b"]
    require(c_3b(1.00, 1.15, 1.30) == "VERIFIED", "p1c3_v1")
    require(c_3b(1.15, 1.15, 1.30) == "PARTIAL", "p1c3_p0")
    require(c_3b(1.20, 1.15, 1.30) == "PARTIAL", "p1c3_p1")
    require(c_3b(1.00, 1.15, 1.00) == "FALSIFIED", "p1c3_f0")
    require(c_3b(1.30, 1.15, 1.30) == "FALSIFIED", "p1c3_f1")

    # 7. classify_p3_braid
    c_p3 = ns["classify_p3_braid"]
    require(c_p3(0.06, 0.01, 0.18, 0.19, 0.01) == "VERIFIED", "p3_v1")
    require(c_p3(0.06, 0.01, 0.19, 0.19, 0.01) == "PARTIAL", "p3_p1")
    require(c_p3(0.061, 0.01, 0.18, 0.19, 0.01) == "FALSIFIED", "p3_f1")
    require(c_p3(0.06, 0.011, 0.18, 0.19, 0.01) == "FALSIFIED", "p3_f2")
    require(c_p3(0.06, 0.01, 0.18, 0.19, 0.011) == "FALSIFIED", "p3_f3")


# Single-site AST mutation catalog (strict logical inversions + classifier boundary perturbations)
COMPARE_INVERT: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}

CLASSIFIER_BOUNDARY: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.LtE: ast.Lt,
    ast.GtE: ast.Gt,
    ast.Lt: ast.LtE,
    ast.Gt: ast.GtE,
}

CLASSIFIER_FUNCS = frozenset(
    {
        "classify_p2a",
        "classify_p2b",
        "classify_uncapped_3b",
        "classify_torpor",
        "classify_p1c_4b",
        "classify_p1c_3b",
        "classify_p3_braid",
    }
)

SKIP_FUNCS = frozenset({"main"})


def collect_ast_mutations(src_tree: ast.Module) -> list[dict[str, Any]]:
    """Enumerate all deterministic single-site AST mutation descriptors."""
    muts: list[dict[str, Any]] = []
    for func in src_tree.body:
        if not isinstance(func, ast.FunctionDef) or func.name in SKIP_FUNCS:
            continue
        in_classifier = func.name in CLASSIFIER_FUNCS
        for node_idx, node in enumerate(ast.walk(func)):
            if isinstance(node, ast.Compare):
                for op_idx, op in enumerate(node.ops):
                    op_t = type(op)
                    if op_t in COMPARE_INVERT:
                        muts.append(
                            {
                                "func": func.name,
                                "node_idx": node_idx,
                                "kind": "cmp_invert",
                                "op_idx": op_idx,
                                "from_op": op_t.__name__,
                                "to_op": COMPARE_INVERT[op_t].__name__,
                                "lineno": getattr(node, "lineno", 0),
                            }
                        )
                    if in_classifier and op_t in CLASSIFIER_BOUNDARY:
                        muts.append(
                            {
                                "func": func.name,
                                "node_idx": node_idx,
                                "kind": "cmp_boundary",
                                "op_idx": op_idx,
                                "from_op": op_t.__name__,
                                "to_op": CLASSIFIER_BOUNDARY[op_t].__name__,
                                "lineno": getattr(node, "lineno", 0),
                            }
                        )
            elif isinstance(node, ast.BoolOp) and in_classifier:
                op_t = type(node.op)
                to_op = "Or" if op_t is ast.And else "And"
                muts.append(
                    {
                        "func": func.name,
                        "node_idx": node_idx,
                        "kind": "bool_flip",
                        "from_op": op_t.__name__,
                        "to_op": to_op,
                        "lineno": getattr(node, "lineno", 0),
                    }
                )
    return muts


def apply_ast_mutation(src_tree: ast.Module, desc: dict[str, Any]) -> ast.Module:
    mut_tree = copy.deepcopy(src_tree)
    target_func = None
    for f in mut_tree.body:
        if isinstance(f, ast.FunctionDef) and f.name == desc["func"]:
            target_func = f
            break
    require(target_func is not None, f"Function not found: {desc['func']}")
    nodes = list(ast.walk(target_func))
    node = nodes[int(desc["node_idx"])]
    kind = desc["kind"]
    if kind in ("cmp_invert", "cmp_boundary"):
        require(isinstance(node, ast.Compare), "Expected ast.Compare target")
        op_idx = int(desc["op_idx"])
        cur_t = type(node.ops[op_idx])
        new_t = COMPARE_INVERT[cur_t] if kind == "cmp_invert" else CLASSIFIER_BOUNDARY[cur_t]
        node.ops[op_idx] = new_t()
    elif kind == "bool_flip":
        require(isinstance(node, ast.BoolOp), "Expected ast.BoolOp target")
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    else:
        raise MutantSuiteError(f"Unknown mutation kind: {kind}")
    return mut_tree


def is_ast_mutant_killed(
    ns: dict[str, Any],
    study_dir: pathlib.Path,
    tamper_fixtures: list[tuple[str, pathlib.Path]],
    in_classifier: bool,
) -> tuple[bool, str]:
    # 1. Check classifier boundary oracles first (fast, <0.1 ms)
    try:
        run_classifier_boundary_oracles(ns)
    except Exception:
        return True, "classifier_oracle"

    # 2. Check clean study directory (catches inverted positive checks)
    try:
        res = ns["verify_study"](study_dir)
        if not isinstance(res, dict) or res.get("status") != "PASS":
            return True, "clean_study_bad_status"
    except Exception:
        return True, "clean_study_exception"

    # 3. Check tamper fixtures (catches weakened guards that mistakenly accept a tampered receipt)
    if not in_classifier:
        for tname, tdir in tamper_fixtures:
            try:
                ns["verify_study"](tdir)
                return True, f"accepted_tamper:{tname}"
            except Exception:
                pass
    return False, "SURVIVED"


def main() -> int:
    src = VERIFIER_PATH.read_text(encoding="utf-8")
    src_tree = ast.parse(src, filename=str(VERIFIER_PATH))
    base_ns = load_verifier_module_from_tree(copy.deepcopy(src_tree), str(VERIFIER_PATH))

    # Baseline check on genuine study & classifier oracles
    clean_res = base_ns["verify_study"](STUDY_DIR)
    require(clean_res.get("status") == "PASS", "Baseline verifier failed on genuine study")
    run_classifier_boundary_oracles(base_ns)

    with tempfile.TemporaryDirectory(prefix="sleep_part2b_mutants_") as td:
        tmp_root = pathlib.Path(td)
        tamper_fixtures = build_tamper_fixtures(STUDY_DIR, tmp_root)

        # Suite A: Tamper fixture verification (every tamper MUST raise VerificationError)
        tamper_killed = 0
        tamper_survivors: list[str] = []
        verr_cls = base_ns["VerificationError"]
        for tname, tdir in tamper_fixtures:
            caught = False
            try:
                base_ns["verify_study"](tdir)
            except verr_cls:
                caught = True
            if caught:
                tamper_killed += 1
            else:
                tamper_survivors.append(tname)

        # Suite B: Single-site AST mutation sweep
        mut_descs = collect_ast_mutations(src_tree)
        ast_killed = 0
        ast_survivors: list[dict[str, Any]] = []
        for desc in mut_descs:
            mut_tree = apply_ast_mutation(src_tree, desc)
            mut_ns = load_verifier_module_from_tree(mut_tree, f"{VERIFIER_PATH}#L{desc['lineno']}")
            killed, _reason = is_ast_mutant_killed(
                mut_ns,
                STUDY_DIR,
                tamper_fixtures,
                in_classifier=(desc["func"] in CLASSIFIER_FUNCS),
            )
            if killed:
                ast_killed += 1
            else:
                ast_survivors.append(desc)

    report = {
        "status": "PASS" if (not tamper_survivors and not ast_survivors) else "FAIL",
        "tamper_suite": {
            "total": len(tamper_fixtures),
            "killed": tamper_killed,
            "survived": len(tamper_survivors),
            "kill_rate_pct": round(100.0 * tamper_killed / max(len(tamper_fixtures), 1), 2),
            "survivors": tamper_survivors,
        },
        "ast_suite": {
            "total": len(mut_descs),
            "killed": ast_killed,
            "survived": len(ast_survivors),
            "kill_rate_pct": round(100.0 * ast_killed / max(len(mut_descs), 1), 2),
            "survivors": ast_survivors,
        },
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if report["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
