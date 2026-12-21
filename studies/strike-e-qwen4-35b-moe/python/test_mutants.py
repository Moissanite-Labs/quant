#!/usr/bin/env python3
"""Adversarial receipt-tamper and AST mutation test suite for Strike E verifier.

Kills 100% of receipt-tampering mutants (14 targeted attacks covering prereg
hash lock, SHA-256 chain, cal/eval leakage, exact 7/8160 combinatorics,
per-layer E1 aggregation, E2 noop/zero-drift, E3 weights SHA-256, skipped PGD
targets, obfuscated gradients, chattering replay, NVML energy conservation, and
RFC-8259 NaN injection) plus 6 in-memory AST logic mutants. Zero bare asserts.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import verify_strike_e_receipts as vmod


class TestFailure(RuntimeError):
    """Raised if any mutant survives or baseline verification fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise TestFailure(msg)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resign_summary_shas(tmp_study: Path) -> None:
    """Recompute summary receipt_sha256s so deep semantic mutants test invariant logic, not just hash mismatch."""
    rdir = tmp_study / "receipts"
    sp = rdir / "strike_e_summary.json"
    summary = json.loads(sp.read_text(encoding="utf-8"))
    for fn in list(summary["receipt_sha256s"].keys()):
        summary["receipt_sha256s"][fn] = _sha256_file(rdir / fn)
    _write_json(sp, summary)


def run_receipt_tamper_mutants(study_dir: Path) -> list[dict[str, Any]]:
    # Baseline must pass before mutation
    base_res = vmod.verify_study(study_dir)
    require(base_res["status"] == "PASS", "Baseline verify_study failed")

    mutants: list[tuple[str, bool, Callable[[Path], None]]] = []

    def m01_prereg_sha(d: Path) -> None:
        p = d / "preregistration.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")

    mutants.append(("M01_prereg_sha_tamper", False, m01_prereg_sha))

    def m02_receipt_chain_sha(d: Path) -> None:
        p = d / "receipts" / "stage_e1_usws_moe.json"
        p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    mutants.append(("M02_receipt_chain_sha_mismatch", False, m02_receipt_chain_sha))

    def m03_cal_eval_leak(d: Path) -> None:
        p = d / "receipts" / "stage_e0_baseline.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["disjoint_splits"]["cal_eval_overlap"] = 1
        _write_json(p, obj)

    mutants.append(("M03_e0_cal_eval_overlap_nonzero", True, m03_cal_eval_leak))

    def m04_e1_exact_frac(d: Path) -> None:
        p = d / "receipts" / "stage_e1_usws_moe.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["combinatorial_reference"]["uniform_pair_exact_frac"] = "7/8159"
        _write_json(p, obj)

    mutants.append(("M04_e1_exact_7_8160_tamper", True, m04_e1_exact_frac))

    def m05_e1_per_layer_drift(d: Path) -> None:
        p = d / "receipts" / "stage_e1_usws_moe.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["per_layer"][0]["rho_usws_bin_fiedler_oos"] = float(obj["per_layer"][0]["rho_usws_bin_fiedler_oos"]) + 0.25
        _write_json(p, obj)

    mutants.append(("M05_e1_per_layer_aggregate_drift", True, m05_e1_per_layer_drift))

    def m06_e1_direction_flip(d: Path) -> None:
        p = d / "receipts" / "stage_e1_usws_moe.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        cur = obj["usws_specialization_verdict"]
        obj["usws_specialization_verdict"] = "FASTER_THAN_UNIFORM" if cur == "SLOWER_THAN_UNIFORM" else "SLOWER_THAN_UNIFORM"
        _write_json(p, obj)

    mutants.append(("M06_e1_usws_direction_flip", True, m06_e1_direction_flip))

    def m07_e2_noop_drift(d: Path) -> None:
        p = d / "receipts" / "stage_e2_quant_rem.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["arms"]["E2_bf16_noop_sanity"]["wt2"]["wt2_kld_mean"] = 0.0025
        _write_json(p, obj)

    mutants.append(("M07_e2_bf16_noop_nonzero_kld", True, m07_e2_noop_drift))

    def m08_e2_zero_drift_false(d: Path) -> None:
        p = d / "receipts" / "stage_e2_quant_rem.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["post_e2_zero_drift_verified"] = False
        _write_json(p, obj)

    mutants.append(("M08_e2_post_zero_drift_false", True, m08_e2_zero_drift_false))

    def m09_e3_weights_sha_tamper(d: Path) -> None:
        p = d / "receipts" / "stage_e3_schmitt_c3b.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        orig = obj["weights_sha256_after"]
        obj["weights_sha256_after"] = ("0" if orig[0] != "0" else "1") + orig[1:]
        _write_json(p, obj)

    mutants.append(("M09_e3_weights_sha256_after_tamper", True, m09_e3_weights_sha_tamper))

    def m10_e3_skipped_pgd(d: Path) -> None:
        p = d / "receipts" / "stage_e3_schmitt_c3b.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        ad = obj["arms"]["E3_D9e_x_Schmitt_MultiBand_C3b"]["adaptive_ste_eot_pgd"]
        ad["n_targets"] = 0
        ad["rows"] = []
        _write_json(p, obj)

    mutants.append(("M10_e3_skipped_adaptive_pgd", True, m10_e3_skipped_pgd))

    def m11_e3_obfuscated_grad(d: Path) -> None:
        p = d / "receipts" / "stage_e3_schmitt_c3b.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        ad = obj["arms"]["E3_D9e_x_Schmitt_MultiBand_C3b"]["adaptive_ste_eot_pgd"]
        ad["rows"][0]["nonzero_grad_frac"] = 0.0
        ad["min_nonzero_grad_frac"] = 0.0
        _write_json(p, obj)

    mutants.append(("M11_e3_obfuscated_zero_grad", True, m11_e3_obfuscated_grad))

    def m12_e3_chattering_tamper(d: Path) -> None:
        p = d / "receipts" / "stage_e3_schmitt_c3b.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["chattering_stress_test"]["schmitt_flips"] = 5
        _write_json(p, obj)

    mutants.append(("M12_e3_chattering_replay_tamper", True, m12_e3_chattering_tamper))

    def m13_nvml_energy_tamper(d: Path) -> None:
        p = d / "receipts" / "stage_e3_schmitt_c3b.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["nvml_final"]["energy_j_run"] = float(obj["nvml_final"]["energy_j_run"]) * 2.0
        _write_json(p, obj)

    mutants.append(("M13_nvml_energy_conservation_tamper", True, m13_nvml_energy_tamper))

    def m14_rfc8259_nan_inject(d: Path) -> None:
        p = d / "receipts" / "stage_e2_quant_rem.json"
        txt = p.read_text(encoding="utf-8").replace('"wt2_kld_mean": 0.0', '"wt2_kld_mean": NaN', 1)
        p.write_text(txt, encoding="utf-8")

    mutants.append(("M14_rfc8259_nan_injection", False, m14_rfc8259_nan_inject))

    results: list[dict[str, Any]] = []
    for m_id, resign, mut_fn in mutants:
        with tempfile.TemporaryDirectory(prefix="strike_e_mut_") as td:
            tmp_s = Path(td) / "study"
            shutil.copytree(study_dir, tmp_s)
            mut_fn(tmp_s)
            if resign:
                _resign_summary_shas(tmp_s)
            killed = False
            reason = ""
            try:
                vmod.verify_study(tmp_s)
            except (vmod.VerificationError, KeyError, TypeError, ValueError) as exc:
                killed = True
                reason = str(exc)[:120]
            require(killed, f"Receipt mutant SURVIVED: {m_id}")
            results.append({"id": m_id, "killed": True, "reason": reason})
    return results


def _exec_mutated_module(src: str) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    code = compile(ast.parse(src), "<mutated_verifier>", "exec")
    exec(code, ns)
    return ns


def run_ast_logic_mutants(study_dir: Path) -> list[dict[str, Any]]:
    src = (THIS_DIR / "verify_strike_e_receipts.py").read_text(encoding="utf-8")
    tree_orig = ast.parse(src)
    # Also ensure verifier itself has zero bare asserts
    bare = [n.lineno for n in ast.walk(tree_orig) if isinstance(n, ast.Assert)]
    require(len(bare) == 0, f"Verifier contains bare asserts at lines {bare}")

    ast_cases: list[tuple[str, str, str, Callable[[dict[str, Any]], bool]]] = [
        (
            "A01_schmitt_high_cmp_flip",
            "if s >= theta_high:",
            "if s < theta_high:",
            lambda ns: ns["replay_chattering_test"](4.2, 2.3, 2)["schmitt_flips"] != 1
            or not ns["replay_chattering_test"](4.2, 2.3, 2)["schmitt_latched_all_steps"],
        ),
        (
            "A02_schmitt_low_cmp_flip",
            "elif s > theta_low:",
            "elif s < theta_low:",
            lambda ns: ns["replay_chattering_test"](4.2, 2.3, 2)["schmitt_flips"] != 1,
        ),
        (
            "A03_schmitt_dwell_drop",
            "if dwell > 1:",
            "if dwell > 99:",
            lambda ns: ns["replay_schmitt_trigger"]([5.0, 0.5, 0.5], 4.2, 2.3, 2)[0] != [1, 1, 0],
        ),
        (
            "A04_exact_pair_formula_corrupt",
            "Fraction(k_cnt * (k_cnt - 1), e_cnt * (e_cnt - 1))",
            "Fraction(k_cnt * k_cnt, e_cnt * (e_cnt - 1))",
            lambda ns: _expect_raises(lambda: ns["verify_study"](study_dir), ns["VerificationError"]),
        ),
        (
            "A05_nvml_energy_scale_corrupt",
            "approx_eq(ewh, ej / 3600.0, 0.01)",
            "approx_eq(ewh, ej / 1800.0, 0.01)",
            lambda ns: _expect_raises(lambda: ns["verify_study"](study_dir), ns["VerificationError"]),
        ),
        (
            "A06_e0_overlap_gate_corrupt",
            'int(splits0["cal_eval_overlap"]) == 0',
            'int(splits0["cal_eval_overlap"]) == 1',
            lambda ns: _expect_raises(lambda: ns["verify_study"](study_dir), ns["VerificationError"]),
        ),
    ]

    results: list[dict[str, Any]] = []
    for a_id, target, repl, check_killed in ast_cases:
        require(target in src, f"AST mutant target missing for {a_id}: {target}")
        mut_src = src.replace(target, repl, 1)
        ns = _exec_mutated_module(mut_src)
        killed = bool(check_killed(ns))
        require(killed, f"AST mutant SURVIVED: {a_id}")
        results.append({"id": a_id, "killed": True})
    return results


def _expect_raises(fn: Callable[[], Any], exc_cls: type[BaseException]) -> bool:
    try:
        fn()
    except exc_cls:
        return True
    return False


def main() -> None:
    rec_res = run_receipt_tamper_mutants(STUDY_DIR)
    ast_res = run_ast_logic_mutants(STUDY_DIR)
    tot = len(rec_res) + len(ast_res)
    killed = sum(1 for r in rec_res if r["killed"]) + sum(1 for r in ast_res if r["killed"])
    out = {
        "status": "PASS",
        "receipt_tamper_mutants_killed": f"{len(rec_res)}/{len(rec_res)}",
        "ast_logic_mutants_killed": f"{len(ast_res)}/{len(ast_res)}",
        "total_killed": f"{killed}/{tot}",
        "kill_rate_pct": round(100.0 * killed / max(tot, 1), 2),
    }
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
