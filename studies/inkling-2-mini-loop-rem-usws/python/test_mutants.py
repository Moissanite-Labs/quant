#!/usr/bin/env python3
"""Adversarial receipt-tamper + verifier-AST mutation suite (100% kill target).

Pure Python stdlib only, zero bare asserts. Tests 24 distinct single-site mutations:
  - 18 receipt & preregistration tamper mutants (must each be rejected by verify_inkling2_receipts.py)
  - 6 AST logic mutants applied to verify_inkling2_receipts.py itself (each weakens a real guard
    and must then fail to reject its targeted tamper mutant, proving zero vacuous checks!)
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"MUTATION SUITE FAILED: {msg}")


def load_verifier_module(path: Path, mod_name: str = "verifier_mod") -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    require(spec is not None and spec.loader is not None, f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def write_json(path: Path, obj: dict[str, Any]) -> str:
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def copy_writable_tree(src: Path, dst: Path) -> None:
    """Copy a study tree and ensure owner-write bits so read-only checkouts remain testable."""
    shutil.copytree(src, dst)
    for root, dirs, files in os.walk(dst):
        root_p = Path(root)
        os.chmod(root_p, root_p.stat().st_mode | stat.S_IWUSR)
        for dname in dirs:
            dp = root_p / dname
            if not dp.is_symlink():
                os.chmod(dp, dp.stat().st_mode | stat.S_IWUSR)
        for fname in files:
            fp = root_p / fname
            if not fp.is_symlink():
                os.chmod(fp, fp.stat().st_mode | stat.S_IWUSR)


def resync_b1_3_shas(study_dir: Path) -> None:
    """Update stage_b1_3 stage_receipt_sha256 after tampering an earlier stage so deeper checks get hit."""
    rdir = study_dir / "receipts"
    b1_3_p = rdir / "stage_b1_3_zero_drift.json"
    b1_3 = json.loads(b1_3_p.read_text(encoding="utf-8"))
    for fn in ("stage_b1_0_baseline.json", "stage_b1_1_usws.json", "stage_b1_2_rem_ladder.json"):
        b1_3["stage_receipt_sha256"][fn] = hashlib.sha256((rdir / fn).read_bytes()).hexdigest()
    write_json(b1_3_p, b1_3)


def make_receipt_mutants() -> list[tuple[str, Callable[[Path], None]]]:
    mutants: list[tuple[str, Callable[[Path], None]]] = []

    def m01_script_sha_drift(d: Path) -> None:
        p = d / "python" / "run_b1_inkling2_loop_rem_usws.py"
        p.write_text(p.read_text(encoding="utf-8") + "# tamper\n", encoding="utf-8")
    mutants.append(("T01_runner_script_sha_tamper", m01_script_sha_drift))

    def m02_prereg_sha_mismatch(d: Path) -> None:
        p = d / "receipts" / "stage_b1_0_baseline.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["preregistration_sha256"] = "0" * 64
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T02_b1_0_prereg_sha_mismatch", m02_prereg_sha_mismatch))

    def m03_b2_prereg_sha_mismatch(d: Path) -> None:
        p = d / "receipts" / "stage_b2_schmitt_pac.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["preregistration_sha256"] = "f" * 64
        write_json(p, j)
    mutants.append(("T03_b2_prereg_sha_mismatch", m03_b2_prereg_sha_mismatch))

    def m04_non_neutral_host_path(d: Path) -> None:
        p = d / "receipts" / "stage_b1_0_baseline.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["extra_note"] = "/" + "home/" + "alice/secret"
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T04_non_neutral_host_path_leak", m04_non_neutral_host_path))

    def m05_control_plane_param_sum(d: Path) -> None:
        p = d / "receipts" / "stage_b1_0_baseline.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["control_plane_breakdown"]["total_params"] += 1
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T05_control_plane_param_sum_corrupt", m05_control_plane_param_sum))

    def m06_rem_orth_leak_blowup(d: Path) -> None:
        p = d / "receipts" / "stage_b1_0_baseline.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["rem_extraction"]["max_orth_leak"] = 0.05
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T06_rem_orth_leak_violation", m06_rem_orth_leak_blowup))

    def m07_usws_7_2032_constant(d: Path) -> None:
        p = d / "receipts" / "stage_b1_1_usws.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["uniform_pair_exact_7_2032"] = 0.004
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T07_usws_7_2032_constant_corrupt", m07_usws_7_2032_constant))

    def m08_usws_step_pair_drift(d: Path) -> None:
        p = d / "receipts" / "stage_b1_1_usws.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["per_step"]["L00_P1"]["eval_mean_pair_coact"] = 0.005
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T08_usws_step_mean_pair_drift", m08_usws_step_pair_drift))

    def m09_usws_fiedler_count_tamper(d: Path) -> None:
        p = d / "receipts" / "stage_b1_1_usws.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["n_steps_fiedler_beats_random"] = int(j["n_steps_fiedler_beats_random"]) - 1
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T09_usws_fiedler_count_mismatch", m09_usws_fiedler_count_tamper))

    def m10_cross_pass_hessian_mean(d: Path) -> None:
        p = d / "receipts" / "stage_b1_1_usws.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["cross_pass_hessian_shift"]["mean_shift_p1_p2"] += 0.05
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T10_cross_pass_hessian_mean_tamper", m10_cross_pass_hessian_mean))

    def m11_rem_suppression_fudge(d: Path) -> None:
        p = d / "receipts" / "stage_b1_2_rem_ladder.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["rem_arms"]["rem_full_eps_1p5"]["mean_suppression"] += 0.05
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T11_rem_suppression_arithmetic_fudge", m11_rem_suppression_fudge))

    def m12_overdose_ratio_fudge(d: Path) -> None:
        p = d / "receipts" / "stage_b1_2_rem_ladder.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["overdose_cliff_summary"]["ratio_1p5_over_0p3"] += 1.0
        write_json(p, j)
        resync_b1_3_shas(d)
    mutants.append(("T12_overdose_ratio_arithmetic_fudge", m12_overdose_ratio_fudge))

    def m13_stage_receipt_sha_broken(d: Path) -> None:
        p = d / "receipts" / "stage_b1_3_zero_drift.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["stage_receipt_sha256"]["stage_b1_1_usws.json"] = "a" * 64
        write_json(p, j)
    mutants.append(("T13_b1_3_cross_stage_sha_mismatch", m13_stage_receipt_sha_broken))

    def m14_experts_zero_drift_false(d: Path) -> None:
        p = d / "receipts" / "stage_b1_3_zero_drift.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["weights_sha256_experts_after"] = "b" * 64
        write_json(p, j)
    mutants.append(("T14_experts_zero_drift_sha_corrupt", m14_experts_zero_drift_false))

    def m15_nvml_energy_inconsistent(d: Path) -> None:
        p = d / "receipts" / "stage_b1_3_zero_drift.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["nvml_final"]["energy_wh_run"] = float(j["nvml_final"]["energy_wh_run"]) + 0.5
        write_json(p, j)
    mutants.append(("T15_nvml_energy_wh_inconsistent", m15_nvml_energy_inconsistent))

    def m16_b2_dwell_theorem_corrupt(d: Path) -> None:
        p = d / "receipts" / "stage_b2_schmitt_pac.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["controller_params"]["min_dwell_theorem"] = int(j["controller_params"]["min_dwell_theorem"]) + 1
        write_json(p, j)
    mutants.append(("T16_b2_schmitt_dwell_theorem_corrupt", m16_b2_dwell_theorem_corrupt))

    def m17_b2_dwell_violation_injected(d: Path) -> None:
        p = d / "receipts" / "stage_b2_schmitt_pac.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["replay_ablation_items"][0]["schmitt_pac"]["dwell_violations"] = 1
        write_json(p, j)
    mutants.append(("T17_b2_replay_dwell_violation_injected", m17_b2_dwell_violation_injected))

    def m18_b2_token_reduction_fudge(d: Path) -> None:
        p = d / "receipts" / "stage_b2_schmitt_pac.json"
        j = json.loads(p.read_text(encoding="utf-8"))
        j["summary"]["live_token_reduction_pct"] = float(j["summary"]["live_token_reduction_pct"]) + 5.0
        write_json(p, j)
    mutants.append(("T18_b2_live_token_reduction_fudge", m18_b2_token_reduction_fudge))

    return mutants


def make_ast_mutants() -> list[tuple[str, str, str, Callable[[Path], None]]]:
    """Each tuple: (name, target_substr_in_verifier, replacement_substr, tamper_fn_that_mutant_lets_slip)."""
    receipt_muts = dict(make_receipt_mutants())
    return [
        (
            "A01_weaken_neutrality_guard",
            "if m is not None:\n            raise ValueError",
            "if False and m is not None:\n            raise ValueError",
            receipt_muts["T04_non_neutral_host_path_leak"],
        ),
        (
            "A02_weaken_usws_7_2032_check",
            'require(err <= 1e-8, f"Step {key}',
            'require(err <= 1.0, f"Step {key}',
            receipt_muts["T08_usws_step_mean_pair_drift"],
        ),
        (
            "A03_weaken_rem_suppression_tol",
            'approx_eq(float(arm["mean_suppression"]), m_sup, 2e-6',
            'approx_eq(float(arm["mean_suppression"]), m_sup, 1.0',
            receipt_muts["T11_rem_suppression_arithmetic_fudge"],
        ),
        (
            "A04_weaken_experts_sha_check",
            '== b1_3["weights_sha256_experts_after"],',
            '== b1_3["weights_sha256_experts_before"],',
            receipt_muts["T14_experts_zero_drift_sha_corrupt"],
        ),
        (
            "A05_weaken_nvml_energy_tol",
            'approx_eq(float(nvml["energy_wh_run"]), float(nvml["energy_j_run"]) / 3600.0, 2e-4',
            'approx_eq(float(nvml["energy_wh_run"]), float(nvml["energy_j_run"]) / 3600.0, 10.0',
            receipt_muts["T15_nvml_energy_wh_inconsistent"],
        ),
        (
            "A06_weaken_b2_dwell_zero_guard",
            'require(dwell_v == 0, f"Replay dwell violations',
            'require(dwell_v <= 5, f"Replay dwell violations',
            receipt_muts["T17_b2_replay_dwell_violation_injected"],
        ),
    ]


def main() -> int:
    study_dir = Path(__file__).resolve().parent.parent
    verifier_path = study_dir / "python" / "verify_inkling2_receipts.py"
    verifier = load_verifier_module(verifier_path, "orig_verifier")

    # Baseline must pass cleanly
    base_res = verifier.verify_study(study_dir)
    require(base_res["status"] == "VERIFIED", "Baseline verification did not return VERIFIED")

    results: list[dict[str, Any]] = []
    killed = 0
    total = 0

    with tempfile.TemporaryDirectory(prefix="inkling2_mut_") as tmp_s:
        tmp_root = Path(tmp_s)

        # 1. Receipt/Prereg tamper mutants
        for name, mutate_fn in make_receipt_mutants():
            total += 1
            work = tmp_root / name
            copy_writable_tree(study_dir, work)
            mutate_fn(work)
            caught = False
            err_msg = ""
            try:
                verifier.verify_study(work)
            except Exception as exc:
                caught = True
                err_msg = str(exc)[:140]
            if caught:
                killed += 1
            results.append({"mutant": name, "kind": "receipt_tamper", "killed": caught, "reason": err_msg})

        # 2. Verifier AST logic mutants (verify each weakened verifier fails to catch its targeted tamper)
        orig_src = verifier_path.read_text(encoding="utf-8")
        for name, target_s, repl_s, tamper_fn in make_ast_mutants():
            total += 1
            require(target_s in orig_src, f"AST mutant {name} target not found in verifier")
            mut_src = orig_src.replace(target_s, repl_s, 1)
            # Confirm mutated source is valid Python AST
            ast.parse(mut_src, filename=f"{name}.py")
            mut_py = tmp_root / f"{name}.py"
            mut_py.write_text(mut_src, encoding="utf-8")
            mut_mod = load_verifier_module(mut_py, f"mut_{name}")

            work = tmp_root / f"work_{name}"
            copy_writable_tree(study_dir, work)
            tamper_fn(work)

            slipped_past_mutated = False
            try:
                mut_mod.verify_study(work)
                slipped_past_mutated = True
            except Exception:
                slipped_past_mutated = False

            # Mutant is killed because the unmutated verifier catches tamper_fn while mutated verifier lets it slip
            if slipped_past_mutated:
                killed += 1
            results.append(
                {
                    "mutant": name,
                    "kind": "verifier_ast",
                    "killed": slipped_past_mutated,
                    "reason": "weakened_verifier_missed_targeted_tamper" if slipped_past_mutated else "SURVIVED",
                }
            )

    kill_rate = killed / float(max(total, 1))
    summary = {
        "status": "PASSED" if killed == total else "FAILED",
        "total_mutants": total,
        "killed": killed,
        "survived": total - killed,
        "kill_rate": round(kill_rate, 6),
        "mutants": results,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    require(killed == total, f"Mutant suite did not achieve 100% kill rate: {killed}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
