#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact Offline Lean 4.36.0 + `leanchecker --fresh` Grader & Promote-Gate Evaluator for SiliGoedel-V3.3.

Zero GPU, zero PyTorch, <200 MiB RAM.
Always run serialized under `flock /tmp/lean_build.lock` with `--workers 1`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
for _p in os.environ.get("SILIGOEDEL_VERIFIER_DIR", "").split(os.pathsep):
    _p = _p.strip()
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from siligoedel_v32b_core import (  # noqa: E402
    ENERGY_DISCLAIMER,
    PURE_INIT_LEAN_PROMPTS,
    SchmittConfig,
    SiliGoedelError,
    require,
    write_sealed_json,
)

V32_NLL_ANCHORS: dict[str, float] = {
    "numina": 1.029626,
    "numina_masked": 0.753871,
    "pure_init": 0.934950,
    "pure_init_masked": 0.352445,
}

PROMOTE_MIN_PASS4 = 41
PROMOTE_MIN_PASS4_DELTA = 4
PROMOTE_MIN_VERIFIED = 80
PROMOTE_MAX_LOOPS = 4


def exact_mcnemar_two_sided_p(b_wins: int, c_losses: int) -> float:
    """Exact two-sided binomial sign / McNemar p-value using integer math.comb."""
    n = int(b_wins) + int(c_losses)
    if n <= 0:
        return 1.0
    k = min(int(b_wins), int(c_losses))
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)
    return min(1.0, round(2.0 * tail, 8))


def grade_p6_arm(
    p6_items: Sequence[Mapping[str, Any]],
    *,
    lean_timeout_s: float = 20.0,
    memo: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Grade canonical p1..p6 Pure-Init Lean 4 prompts via lean 4.36.0 + leanchecker --fresh."""
    from sgq4_lean_verifier import verify_proof

    by_id = {p["id"]: p for p in PURE_INIT_LEAN_PROMPTS}
    results: list[dict[str, Any]] = []
    passed = 0
    axiom_violations = 0
    for item in p6_items:
        pid = str(item["id"])
        require(pid in by_id, "BAD_P6_ID", f"unknown p6 id {pid}")
        canon = by_id[pid]
        sig = str(canon["theorem"]).strip()
        if sig.endswith(":= by"):
            sig = sig[:-5].strip()
        cand_txt = str(item.get("output_text", ""))
        cache_key = (pid, cand_txt)
        if memo is not None and cache_key in memo:
            ver = memo[cache_key]
        else:
            ver = verify_proof(
                context_prefix="",
                expected_statement_signature=sig,
                theorem_name=str(canon.get("name", pid)),
                candidate_text=cand_txt,
                axiom_mode="pure_init",
                submission_mode="auto",
                unwrap_markdown=True,
                use_leanchecker_fresh=True,
                allow_shaped_partial=False,
                lean_timeout_s=lean_timeout_s,
                leanchecker_timeout_s=60.0,
                lean_threads=1,
            )
            if memo is not None:
                memo[cache_key] = ver
        ok = bool(ver.get("verified") is True and ver.get("leanchecker_fresh_ok") is True and ver.get("axiom_ok") is True)
        if ok:
            passed += 1
        err_code = str(ver.get("error_code", "UNKNOWN"))
        if (
            err_code == "ERR_FORBIDDEN_AXIOM"
            or (ver.get("verified") is True and ver.get("axiom_ok") is not True)
            or (ver.get("lean_ok") is True and ver.get("axiom_ok") is False)
        ):
            axiom_violations += 1
        results.append(
            {
                "id": pid,
                "name": str(canon.get("name", pid)),
                "verified": ok,
                "leanchecker_fresh_ok": bool(ver.get("leanchecker_fresh_ok") is True),
                "axiom_ok": bool(ver.get("axiom_ok") is True),
                "error_code": err_code,
                "gen_tokens": int(item.get("gen_tokens", 0)),
                "schmitt": item.get("schmitt"),
            }
        )
    return {
        "passed": passed,
        "total": len(results),
        "passed_ids": [r["id"] for r in results if r["verified"]],
        "axiom_violations": axiom_violations,
        "items": results,
    }


def merge_candidate_jsonls(paths: Sequence[Path], out_path: Path) -> Path:
    rows: list[str] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(s)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def compare_arms_mcnemar(base_g: Mapping[str, Any], cand_g: Mapping[str, Any]) -> dict[str, Any]:
    b_p1 = set(base_g["pass1_record_ids"])
    c_p1 = set(cand_g["pass1_record_ids"])
    b_pk = set(base_g["solved_record_ids"])
    c_pk = set(cand_g["solved_record_ids"])

    p1_gained = sorted(c_p1 - b_p1)
    p1_lost = sorted(b_p1 - c_p1)
    pk_gained = sorted(c_pk - b_pk)
    pk_lost = sorted(b_pk - c_pk)

    return {
        "pass1_delta_count": len(c_p1) - len(b_p1),
        "pass1_delta_pp": round(100.0 * (float(cand_g["pass_at_1_rate"]) - float(base_g["pass_at_1_rate"])), 3),
        "pass1_gained_ids": p1_gained,
        "pass1_lost_ids": p1_lost,
        "pass1_mcnemar_p": exact_mcnemar_two_sided_p(len(p1_gained), len(p1_lost)),
        "pass4_delta_count": len(c_pk) - len(b_pk),
        "pass4_delta_pp": round(100.0 * (float(cand_g["pass_at_k_rate"]) - float(base_g["pass_at_k_rate"])), 3),
        "pass4_gained_ids": pk_gained,
        "pass4_lost_ids": pk_lost,
        "pass4_mcnemar_p": exact_mcnemar_two_sided_p(len(pk_gained), len(pk_lost)),
        "verified_attempts_delta": int(cand_g["verified_attempts"]) - int(base_g["verified_attempts"]),
        "tactic_loop_rejected_delta": int(cand_g["tactic_loop_rejected_count"]) - int(base_g["tactic_loop_rejected_count"]),
        "tactic_loop_all_delta": int(cand_g["tactic_loop_all_count"]) - int(base_g["tactic_loop_all_count"]),
    }


def compute_schmitt_intervention_audit(
    cand_files_by_arm: Mapping[str, Path],
    eval80_report: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Audit Schmitt trigger counts, latches, and false-positive disruptions per arm from candidates JSONLs."""
    groups_summary = eval80_report.get("summary_by_group", {})
    anchor_solved = set(groups_summary.get("Arm_V32_Anchor_Repro", {}).get("solved_record_ids", []))
    out: dict[str, dict[str, Any]] = {}
    for arm_name, path in sorted(cand_files_by_arm.items()):
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_total = len(rows)
        n_triggered = 0
        total_interventions = 0
        total_latches = 0
        triggered_records: list[dict[str, Any]] = []
        for r in rows:
            sch = r.get("schmitt")
            if isinstance(sch, Mapping):
                iv = int(sch.get("n_interventions", sch.get("interventions", 0)) or 0)
                lat = int(sch.get("n_latches", 0) or 0)
            else:
                iv = 0
                lat = 0
            if iv > 0 or lat > 0:
                n_triggered += 1
                total_interventions += iv
                total_latches += lat
                triggered_records.append(
                    {
                        "record_id": str(r["record_id"]),
                        "sample_index": int(r.get("sample_index", r.get("sample_idx", 0))),
                        "interventions": iv,
                        "latches": lat,
                        "truncated": bool(r.get("truncated", False)),
                    }
                )
        g_sum = groups_summary.get(arm_name, {})
        solved_ids = set(g_sum.get("solved_record_ids", []))
        fp_att_records = [
            tr for tr in triggered_records if (tr["record_id"] in anchor_solved and tr["record_id"] not in solved_ids)
        ]
        fp_theorems = sorted({tr["record_id"] for tr in fp_att_records})
        out[arm_name] = {
            "total_attempts": n_total,
            "attempts_with_schmitt_trigger": n_triggered,
            "total_schmitt_interventions": total_interventions,
            "total_schmitt_latches": total_latches,
            "schmitt_fp_disruptions_vs_anchor_solved": len(fp_theorems),
            "schmitt_fp_triggered_attempts_on_lost_anchor": len(fp_att_records),
            "schmitt_fp_lost_anchor_record_ids": fp_theorems,
            "triggered_attempts": triggered_records,
        }
    return out


def compute_rollout_diversity_diagnostics(
    cand_files_by_arm: Mapping[str, Path],
    eval80_report: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Quantify multi-sample rollout diversity and mode sharpening across k=4 samples per theorem."""
    groups_summary = eval80_report.get("summary_by_group", {})
    out: dict[str, dict[str, Any]] = {}
    for arm_name, path in sorted(cand_files_by_arm.items()):
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_rec: dict[str, list[str]] = {}
        s0_lens: list[int] = []
        s13_lens: list[int] = []
        all_lens: list[int] = []
        for r in rows:
            rid = str(r["record_id"])
            txt = str(r.get("raw_text", r.get("output_text", ""))).strip()
            by_rec.setdefault(rid, []).append(txt)
            ntok = int(r.get("n_gen_tokens", r.get("gen_tokens", 0)))
            all_lens.append(ntok)
            sidx = int(r.get("sample_idx", r.get("sample_index", 0)))
            if sidx == 0:
                s0_lens.append(ntok)
            else:
                s13_lens.append(ntok)
        uniq_counts = [len(set(vs)) for vs in by_rec.values()]
        n_theorems = max(1, len(uniq_counts))
        g_sum = groups_summary.get(arm_name, {})
        pass4 = int(g_sum.get("pass_at_k_count", 0))
        pass1 = int(g_sum.get("pass_at_1_count", 0))
        ver_att = int(g_sum.get("verified_attempts", 0))
        out[arm_name] = {
            "n_theorems": len(uniq_counts),
            "mean_unique_raw_texts_per_4": round(sum(uniq_counts) / float(n_theorems), 4),
            "all4_unique_theorems": sum(1 for u in uniq_counts if u == 4),
            "theorems_with_duplicate_rollouts": sum(1 for u in uniq_counts if u < 4),
            "all4_identical_theorems": sum(1 for u in uniq_counts if u == 1),
            "mean_gen_tokens_all": round(sum(all_lens) / float(max(1, len(all_lens))), 2),
            "mean_gen_tokens_s0_greedy": round(sum(s0_lens) / float(max(1, len(s0_lens))), 2),
            "mean_gen_tokens_s1_to_3": round(sum(s13_lens) / float(max(1, len(s13_lens))), 2),
            "hit_max_384_attempts": sum(1 for t in all_lens if t >= 384),
            "verified_attempts_per_solved_theorem": round(ver_att / float(pass4), 4) if pass4 > 0 else None,
            "pass4_over_pass1_ratio": round(pass4 / float(pass1), 4) if pass1 > 0 else None,
        }
    return out


def compute_pairwise_causal_comparisons(eval80_report: Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact McNemar comparisons and subset containment across candidate arms."""
    groups = eval80_report.get("summary_by_group", {})
    pairs = [
        ("Arm_V32_SNREM_USWS_vs_Arm_V33_FWHT_DC_SleepReplay_K2", "Arm_V33_FWHT_DC_SleepReplay_K2", "Arm_V32_SNREM_USWS"),
        ("Arm_V32_SNREM_USWS_vs_Arm_Null_MatchedCompute_K2", "Arm_Null_MatchedCompute_K2", "Arm_V32_SNREM_USWS"),
        ("Arm_V33_FWHT_DC_SleepReplay_K2_vs_Arm_Null_MatchedCompute_K2", "Arm_Null_MatchedCompute_K2", "Arm_V33_FWHT_DC_SleepReplay_K2"),
    ]
    out: dict[str, Any] = {}
    for label, base_name, cand_name in pairs:
        if base_name in groups and cand_name in groups:
            out[label] = compare_arms_mcnemar(groups[base_name], groups[cand_name])
    if "Arm_V32_SNREM_USWS" in groups:
        s1 = set(groups["Arm_V32_SNREM_USWS"]["solved_record_ids"])
        if "Arm_V33_FWHT_DC_SleepReplay_K2" in groups:
            s2 = set(groups["Arm_V33_FWHT_DC_SleepReplay_K2"]["solved_record_ids"])
            out["arm2_pass4_subset_of_arm1"] = bool(s2.issubset(s1))
            out["arm1_union_arm2_pass4_count"] = len(s1 | s2)
        if "Arm_Null_MatchedCompute_K2" in groups:
            s3 = set(groups["Arm_Null_MatchedCompute_K2"]["solved_record_ids"])
            out["arm3_pass4_subset_of_arm1"] = bool(s3.issubset(s1))
            out["arm1_union_arm3_pass4_count"] = len(s1 | s3)
    return out


def _nvml_telemetry_ok(arm_rec: Mapping[str, Any] | None) -> bool:
    if not isinstance(arm_rec, Mapping):
        return False
    nv = arm_rec.get("nvml")
    if not isinstance(nv, Mapping):
        return False
    return bool(
        nv.get("nvml_available") is True
        and int(nv.get("nvml_samples", 0)) > 0
        and nv.get("nvml_avg_power_w") is not None
        and nv.get("energy_j_per_tok") is not None
        and nv.get("energy_tok_per_j") is not None
        and nv.get("energy_wh_run") is not None
        and nv.get("energy_disclaimer") == ENERGY_DISCLAIMER
    )


def _nll_non_regression_check(arm_nll: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(arm_nll, Mapping):
        return {"all_ok": False, "details": {}}
    details: dict[str, Any] = {}
    all_ok = True
    for k, anchor_val in V32_NLL_ANCHORS.items():
        rec = arm_nll.get(k)
        if not isinstance(rec, Mapping) or "nll" not in rec:
            details[k] = {"ok": False, "got": None, "max_allowed": anchor_val}
            all_ok = False
            continue
        got = float(rec["nll"])
        ok = got <= float(anchor_val) + 1e-6
        details[k] = {"ok": ok, "got": round(got, 6), "max_allowed": anchor_val, "delta_vs_v32": round(got - anchor_val, 6)}
        if not ok:
            all_ok = False
    return {"all_ok": all_ok, "details": details}


def evaluate_v33_promote_gates(
    *,
    cloud_receipt: Mapping[str, Any],
    eval80_summary: Mapping[str, Any],
    p6_graded: Mapping[str, Any],
    schmitt_audit: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed Preregistered Promote Gate for Public ahrazzle/SiliGoedel-V3.3 Release.

    PROMOTE & PUBLISH public ahrazzle/SiliGoedel-V3.3 ONLY IF a candidate arm
    (Arm_V32_SNREM_USWS, Arm_V33_FWHT_DC_SleepReplay_K2, or Arm_Null_MatchedCompute_K2)
    passes ALL preregistered hard gates:
      1. Pass@4 >= 41/80 AND Pass@4 - Pass@4(Arm_0) >= +4
      2. verified_attempts >= 80/320
      3. tactic_loop_rejected <= 4
      4. schmitt_fp_disruptions == 0
      5. total_axiom_violations == 0
      6. cold_reload verified == True AND delta_max_abs == 0.0 for that arm
      7. No NLL regression vs V3.2 across all 4 splits (numina, numina_masked, pure_init, pure_init_masked)
      8. Real 10 Hz NVML with verbatim ENERGY_DISCLAIMER
      9. Base .slqw archive < 8.0 GiB (verified)
    """
    groups = eval80_summary["summary_by_group"]
    require("Arm_V32_Anchor_Repro" in groups, "MISSING_ARM0", "Arm_V32_Anchor_Repro missing")
    arm0 = groups["Arm_V32_Anchor_Repro"]

    total_ax_viol = int(eval80_summary.get("total_axiom_violations", 0))
    for pg in p6_graded.values():
        total_ax_viol += int(pg.get("axiom_violations", 0))

    parent = cloud_receipt.get("parent_anchor", {})
    archive_ok = bool(float(parent.get("archive_gib", 99.0)) < 8.0)

    nll_by_arm = cloud_receipt.get("nll_by_arm", {})
    arms_meta = cloud_receipt.get("arms", {})
    cold_by_arm = cloud_receipt.get("cold_reload_by_arm", {})
    if not cold_by_arm and "cold_reload_arm2" in cloud_receipt:
        cold_by_arm = {"Arm_V33_FWHT_DC_SleepReplay_K2": cloud_receipt["cold_reload_arm2"]}

    candidate_arms = (
        "Arm_V32_SNREM_USWS",
        "Arm_V33_FWHT_DC_SleepReplay_K2",
        "Arm_Null_MatchedCompute_K2",
    )
    arm_checks: dict[str, Any] = {}
    for arm_name in candidate_arms:
        if arm_name not in groups:
            continue
        g = groups[arm_name]
        cmp0 = compare_arms_mcnemar(arm0, g)
        p1 = int(g["pass_at_1_count"])
        p4 = int(g["pass_at_k_count"])
        verif = int(g["verified_attempts"])
        loops = int(g["tactic_loop_rejected_count"])
        sch_fp = int(schmitt_audit.get(arm_name, {}).get("schmitt_fp_disruptions_vs_anchor_solved", 0))

        cold_rec = cold_by_arm.get(arm_name, {})
        cold_ok = bool(cold_rec.get("verified") is True and float(cold_rec.get("delta_max_abs", 1.0)) == 0.0)
        nvml_ok = _nvml_telemetry_ok(arms_meta.get(arm_name))
        nll_chk = _nll_non_regression_check(nll_by_arm.get(arm_name))

        pass4_gate = bool(p4 >= PROMOTE_MIN_PASS4 and cmp0["pass4_delta_count"] >= PROMOTE_MIN_PASS4_DELTA)
        verif_gate = bool(verif >= PROMOTE_MIN_VERIFIED)
        loops_gate = bool(loops <= PROMOTE_MAX_LOOPS)
        schmitt_gate = bool(sch_fp == 0)
        axiom_gate = bool(total_ax_viol == 0)
        diversity_gate = bool(p4 > p1)

        gates_pass = bool(
            pass4_gate
            and verif_gate
            and loops_gate
            and schmitt_gate
            and axiom_gate
            and diversity_gate
            and cold_ok
            and nll_chk["all_ok"]
            and nvml_ok
            and archive_ok
        )
        arm_checks[arm_name] = {
            "gates_pass": gates_pass,
            "pass4_ge_41_and_plus4_vs_anchor": pass4_gate,
            "verified_attempts_ge_80": verif_gate,
            "tactic_loops_le_4": loops_gate,
            "schmitt_fp_eq_0": schmitt_gate,
            "zero_axiom_violations": axiom_gate,
            "diversity_pass4_gt_pass1": diversity_gate,
            "cold_reload_delta_eq_0": cold_ok,
            "no_nll_regression_vs_v32": nll_chk,
            "nvml_10hz_with_disclaimer": nvml_ok,
            "archive_under_8gib": archive_ok,
            "comparison_vs_arm0_v32_anchor": cmp0,
            "error_taxonomy": g.get("error_code_counts", {}),
        }

    pairwise_mcnemar: dict[str, Any] = {}
    for arm_name in candidate_arms:
        if arm_name in groups:
            pairwise_mcnemar[f"{arm_name}_vs_Arm_V32_Anchor_Repro"] = compare_arms_mcnemar(arm0, groups[arm_name])
    if "Arm_V33_FWHT_DC_SleepReplay_K2" in groups and "Arm_Null_MatchedCompute_K2" in groups:
        pairwise_mcnemar["Arm_V33_FWHT_DC_SleepReplay_K2_vs_Arm_Null_MatchedCompute_K2"] = compare_arms_mcnemar(
            groups["Arm_Null_MatchedCompute_K2"],
            groups["Arm_V33_FWHT_DC_SleepReplay_K2"],
        )
    if "Arm_V33_FWHT_DC_SleepReplay_K2" in groups and "Arm_V32_SNREM_USWS" in groups:
        pairwise_mcnemar["Arm_V33_FWHT_DC_SleepReplay_K2_vs_Arm_V32_SNREM_USWS"] = compare_arms_mcnemar(
            groups["Arm_V32_SNREM_USWS"],
            groups["Arm_V33_FWHT_DC_SleepReplay_K2"],
        )

    def _arm_rank(name: str) -> tuple[int, int, int, int]:
        g = groups[name]
        return (
            int(g["pass_at_k_count"]),
            int(g["verified_attempts"]),
            int(g["pass_at_1_count"]),
            -int(g["tactic_loop_rejected_count"]),
        )

    passing_arms = [nm for nm, chk in arm_checks.items() if chk["gates_pass"]]
    if passing_arms:
        winning_arm = max(passing_arms, key=_arm_rank)
        decision = f"GO_PROMOTE_V33_{winning_arm}"
        go_publish = True
        reason = f"{winning_arm} cleared all preregistered SiliGoedel-V3.3 release gates over SiliGoedel-V3.2."
    else:
        winning_arm = None
        go_publish = False
        # Distinguish PARTIAL (improved over V3.2 on Pass@4 or Verif/320 but missed full Promote Gate) vs NO_GO
        best_cand = max(arm_checks.keys(), key=_arm_rank) if arm_checks else None
        if best_cand is not None and (
            int(groups[best_cand]["pass_at_k_count"]) > int(arm0["pass_at_k_count"])
            or int(groups[best_cand]["verified_attempts"]) > int(arm0["verified_attempts"])
        ):
            decision = "PARTIAL_HOLD_V32_FLAGSHIP"
            reason = (
                f"Best candidate ({best_cand}) showed partial gains over Arm_V32_Anchor_Repro "
                f"but did not clear all hard Promote Gates (Pass@4 >= 41, Verif >= 80, loops <= 4, no NLL regression). "
                f"Holding ahrazzle/SiliGoedel-V3.2 as reigning flagship."
            )
        else:
            decision = "NO_GO_HOLD_V32_FLAGSHIP"
            reason = (
                "No candidate arm exceeded ahrazzle/SiliGoedel-V3.2 to clear the preregistered Promote Gate. "
                "Holding ahrazzle/SiliGoedel-V3.2 as reigning flagship and shipping full honest causal ablation."
            )

    return {
        "decision": decision,
        "go_publish_hf": go_publish,
        "winning_arm": winning_arm,
        "reason": reason,
        "arm0_v32_anchor": {
            "pass_at_1_count": int(arm0["pass_at_1_count"]),
            "pass_at_k_count": int(arm0["pass_at_k_count"]),
            "verified_attempts": int(arm0["verified_attempts"]),
            "tactic_loop_rejected_count": int(arm0["tactic_loop_rejected_count"]),
            "error_taxonomy": arm0.get("error_code_counts", {}),
        },
        "total_axiom_violations": total_ax_viol,
        "archive_under_8gib": archive_ok,
        "arm_checks": arm_checks,
        "pairwise_mcnemar": pairwise_mcnemar,
    }


def _mock_group(p1_n: int, p4_n: int, verif: int, loops: int) -> dict[str, Any]:
    return {
        "pass_at_1_count": p1_n,
        "pass_at_1_rate": p1_n / 80.0,
        "pass_at_k_count": p4_n,
        "pass_at_k_rate": p4_n / 80.0,
        "pass1_record_ids": [f"r{i}" for i in range(p1_n)],
        "solved_record_ids": [f"r{i}" for i in range(p4_n)],
        "verified_attempts": verif,
        "tactic_loop_rejected_count": loops,
        "tactic_loop_all_count": loops,
        "error_code_counts": {"OK": verif, "ERR_LEAN_TYPECHECK": 320 - verif},
    }


def run_unit_selftest() -> None:
    """Fail-closed unit tests covering every V3.3 Promote Gate boundary."""
    require(exact_mcnemar_two_sided_p(0, 0) == 1.0, "ST_MC_0", "p(0,0)!=1")
    require(abs(exact_mcnemar_two_sided_p(5, 0) - (2.0 / 32.0)) < 1e-7, "ST_MC_5", "p(5,0) mismatch")

    nvml_ok = {
        "nvml_available": True,
        "nvml_samples": 7900,
        "nvml_avg_power_w": 280.0,
        "energy_j_per_tok": 2.0,
        "energy_tok_per_j": 0.5,
        "energy_wh_run": 60.0,
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    nll_good = {
        "numina": {"nll": 1.020000},
        "numina_masked": {"nll": 0.740000},
        "pure_init": {"nll": 0.920000},
        "pure_init_masked": {"nll": 0.340000},
    }

    def _run_case(
        *,
        p1: int = 22,
        p4: int = 41,
        verif: int = 80,
        loops: int = 4,
        sch_fp: int = 0,
        ax: int = 0,
        cold_ok: bool = True,
        nll_override: dict[str, Any] | None = None,
        bad_disc: bool = False,
        gib: float = 7.9215,
    ) -> dict[str, Any]:
        nv = dict(nvml_ok)
        if bad_disc:
            nv["energy_disclaimer"] = "tampered"
        nll_a2 = json.loads(json.dumps(nll_good))
        if nll_override:
            nll_a2.update(nll_override)
        cr = {
            "parent_anchor": {"archive_gib": gib},
            "nll_by_arm": {"Arm_V33_FWHT_DC_SleepReplay_K2": nll_a2},
            "arms": {"Arm_V33_FWHT_DC_SleepReplay_K2": {"nvml": nv}},
            "cold_reload_by_arm": {
                "Arm_V33_FWHT_DC_SleepReplay_K2": {"verified": cold_ok, "delta_max_abs": 0.0 if cold_ok else 0.01}
            },
        }
        ev = {
            "total_axiom_violations": ax,
            "summary_by_group": {
                "Arm_V32_Anchor_Repro": _mock_group(19, 37, 73, 4),
                "Arm_V33_FWHT_DC_SleepReplay_K2": _mock_group(p1, p4, verif, loops),
            },
        }
        sch = {"Arm_V33_FWHT_DC_SleepReplay_K2": {"schmitt_fp_disruptions_vs_anchor_solved": sch_fp}}
        return evaluate_v33_promote_gates(cloud_receipt=cr, eval80_summary=ev, p6_graded={}, schmitt_audit=sch)

    # 1. Exact threshold pass -> GO
    require(_run_case()["go_publish_hf"] is True, "G1_EXACT_GO", "exact boundary should be GO")
    # 2. Pass@4 = 40 (<41) -> PARTIAL/NO_GO
    r2 = _run_case(p4=40, verif=82)
    require(r2["go_publish_hf"] is False and r2["decision"].startswith("PARTIAL"), "G2_P4_40", "40/80 must not promote")
    # 3. Verif = 79 (<80) -> must not promote
    require(_run_case(verif=79)["go_publish_hf"] is False, "G3_VERIF_79", "79/320 must not promote")
    # 4. Loops = 5 (>4) -> must not promote
    require(_run_case(loops=5)["go_publish_hf"] is False, "G4_LOOPS_5", "loops=5 must not promote")
    # 5. Schmitt FP = 1 -> must not promote
    require(_run_case(sch_fp=1)["go_publish_hf"] is False, "G5_SCHMITT_FP", "schmitt_fp=1 must not promote")
    # 6. Axiom violation = 1 -> must not promote
    require(_run_case(ax=1)["go_publish_hf"] is False, "G6_AXIOM", "axiom=1 must not promote")
    # 7. Cold reload fail -> must not promote
    require(_run_case(cold_ok=False)["go_publish_hf"] is False, "G7_COLD", "cold fail must not promote")
    # 8. Numina NLL regression -> must not promote
    require(_run_case(nll_override={"numina": {"nll": 1.031}})["go_publish_hf"] is False, "G8_NLL_NUM", "numina NLL regress")
    # 9. Pure-Init masked NLL regression -> must not promote
    require(_run_case(nll_override={"pure_init_masked": {"nll": 0.360}})["go_publish_hf"] is False, "G9_NLL_PURE", "pure NLL regress")
    # 10. Bad NVML disclaimer -> must not promote
    require(_run_case(bad_disc=True)["go_publish_hf"] is False, "G10_NVML", "bad disclaimer must not promote")
    # 11. Archive > 8.0 GiB -> must not promote
    require(_run_case(gib=8.05)["go_publish_hf"] is False, "G11_GIB", ">8GiB must not promote")
    # 12. Schmitt audit must read n_interventions & n_latches accurately (regression check)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p_anc = Path(td) / "anc.jsonl"
        p_cnd = Path(td) / "cnd.jsonl"
        p_anc.write_text(
            json.dumps({"record_id": "r1", "sample_idx": 0, "schmitt": {"n_interventions": 0, "n_latches": 0}}) + "\n",
            encoding="utf-8",
        )
        p_cnd.write_text(
            json.dumps({"record_id": "r1", "sample_idx": 0, "schmitt": {"n_interventions": 8, "n_latches": 1}}) + "\n",
            encoding="utf-8",
        )
        aud = compute_schmitt_intervention_audit(
            {"Arm_V32_Anchor_Repro": p_anc, "Arm_V32_SNREM_USWS": p_cnd},
            {
                "summary_by_group": {
                    "Arm_V32_Anchor_Repro": {"solved_record_ids": ["r1"]},
                    "Arm_V32_SNREM_USWS": {"solved_record_ids": []},
                }
            },
        )
        require(aud["Arm_V32_SNREM_USWS"]["total_schmitt_interventions"] == 8, "G12_SCH_IV", "must read n_interventions")
        require(aud["Arm_V32_SNREM_USWS"]["total_schmitt_latches"] == 1, "G12_SCH_LAT", "must read n_latches")
        require(aud["Arm_V32_SNREM_USWS"]["schmitt_fp_disruptions_vs_anchor_solved"] == 1, "G12_SCH_FP", "must flag FP")
    print("GRADE_V33_UNIT_SELFTEST_OK (12/12 promote-gate + Schmitt audit boundaries verified)")


def main() -> None:
    p = argparse.ArgumentParser(description="Grade SiliGoedel-V3.3 cloud receipts via lean 4.36.0 + leanchecker --fresh")
    p.add_argument("--unit-selftest-only", action="store_true")
    p.add_argument("--receipts-dir", type=str, default="")
    p.add_argument("--split-file", type=str, default="test_eval_80.jsonl")
    p.add_argument("--out-file", type=str, default="")
    p.add_argument("--reuse-eval80-report", type=str, default="")
    args = p.parse_args()

    if args.unit_selftest_only:
        run_unit_selftest()
        return

    from grade_lean_candidates import grade_candidates

    require(bool(args.receipts_dir) and bool(args.out_file), "MISSING_ARGS", "pass --receipts-dir and --out-file")
    r_dir = Path(args.receipts_dir)
    cloud_receipt = json.loads((r_dir / "v33_cloud_receipt.json").read_text(encoding="utf-8"))

    arm_order = [
        "Arm_V32_Anchor_Repro",
        "Arm_V32_SNREM_USWS",
        "Arm_V33_FWHT_DC_SleepReplay_K2",
        "Arm_Null_MatchedCompute_K2",
    ]
    cand_files_by_arm: dict[str, Path] = {}
    cand_files: list[Path] = []
    for arm_name in arm_order:
        cf = r_dir / f"candidates_{arm_name}.jsonl"
        if cf.exists():
            cand_files_by_arm[arm_name] = cf
            cand_files.append(cf)
    require("Arm_V32_Anchor_Repro" in cand_files_by_arm, "MISSING_ARM0_CANDS", "Arm 0 candidates missing")
    require("Arm_V32_SNREM_USWS" in cand_files_by_arm, "MISSING_ARM1_CANDS", "Arm 1 candidates missing")
    require("Arm_V33_FWHT_DC_SleepReplay_K2" in cand_files_by_arm, "MISSING_ARM2_CANDS", "Arm 2 candidates missing")

    p6_memo: dict[tuple[str, str], dict[str, Any]] = {}
    p6_graded: dict[str, Any] = {}
    for arm_name, items in cloud_receipt.get("p6_by_arm", {}).items():
        if items:
            p6_graded[arm_name] = grade_p6_arm(items, memo=p6_memo)

    out_path = Path(args.out_file)
    if args.reuse_eval80_report:
        from siligoedel_v32b_core import canonical_json_bytes
        import hashlib
        rep_path = Path(args.reuse_eval80_report)
        raw_rep = json.loads(rep_path.read_text(encoding="utf-8"))
        claimed_sha = str(raw_rep.get("receipt_sha256", ""))
        body = {k: v for k, v in raw_rep.items() if k != "receipt_sha256"}
        actual_sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
        require(claimed_sha == actual_sha, "REUSE_REPORT_SHA_MISMATCH", f"{claimed_sha} != {actual_sha}")
        eval80_summary = raw_rep
    else:
        merged_path = out_path.parent / "merged_v33_candidates_for_grading.jsonl"
        merge_candidate_jsonls(cand_files, merged_path)

        eval80_report_path = out_path.parent / "lean_eval_80_report.json"
        split_stem = Path(args.split_file).stem
        canonical_split_name = "test_pure_init" if split_stem == "test_eval_80" else split_stem
        eval80_summary = grade_candidates(
            candidates_path=merged_path,
            split_name=canonical_split_name,
            group_key="arm",
            report_out=eval80_report_path,
            lean_timeout_s=20.0,
            leanchecker_timeout_s=90.0,
        )

    schmitt_audit = compute_schmitt_intervention_audit(cand_files_by_arm, eval80_summary)
    diversity_diag = compute_rollout_diversity_diagnostics(cand_files_by_arm, eval80_summary)
    pairwise_causal = compute_pairwise_causal_comparisons(eval80_summary)
    gate_eval = evaluate_v33_promote_gates(
        cloud_receipt=cloud_receipt,
        eval80_summary=eval80_summary,
        p6_graded=p6_graded,
        schmitt_audit=schmitt_audit,
    )

    final_doc: dict[str, Any] = {
        "schema": "siligoedel_v33_stage1_verdict.v1",
        "split_file": str(Path(args.split_file).name),
        "p6_leanchecker_fresh": p6_graded,
        "eval80_summary_by_group": eval80_summary["summary_by_group"],
        "eval80_total_axiom_violations": eval80_summary["total_axiom_violations"],
        "eval80_unique_verified": eval80_summary["unique_candidates_verified"],
        "schmitt_intervention_audit": schmitt_audit,
        "rollout_diversity_diagnostics": diversity_diag,
        "pairwise_causal_comparisons": pairwise_causal,
        "release_decision": gate_eval,
    }
    sha = write_sealed_json(out_path, final_doc)
    print(
        f"V33_DECISION={gate_eval['decision']} GO={gate_eval['go_publish_hf']} "
        f"WINNING_ARM={gate_eval['winning_arm']} sha256={sha[:16]}"
    )
    for arm_name in arm_order:
        if arm_name not in eval80_summary["summary_by_group"]:
            continue
        st = eval80_summary["summary_by_group"][arm_name]
        p6s = p6_graded.get(arm_name, {})
        sc = schmitt_audit.get(arm_name, {})
        print(
            f"  {arm_name:32s}: Pass@1={st['pass_at_1_count']:2d}/80 ({100*st['pass_at_1_rate']:5.2f}%) "
            f"Pass@4={st['pass_at_k_count']:2d}/80 ({100*st['pass_at_k_rate']:5.2f}%) "
            f"att={st['verified_attempts']:3d}/320 loops_rej={st['tactic_loop_rejected_count']:2d} "
            f"schmitt_fp={sc.get('schmitt_fp_disruptions_vs_anchor_solved', 0)} "
            f"p6={p6s.get('passed','-')}/{p6s.get('total','-')}"
        )


if __name__ == "__main__":
    main()
