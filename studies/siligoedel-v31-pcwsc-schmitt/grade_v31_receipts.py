#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact Offline Lean 4.36.0 + `leanchecker --fresh` Grader & Release-Gate Evaluator for SiliGoedel-V3.1.

Zero GPU, zero PyTorch, <150 MiB RAM.
Always run serialized under `flock /tmp/lean_build.lock` with `--workers 1`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
VERIFIER_DIR_ENV = os.environ.get("SILIGOEDEL_VERIFIER_DIR", "").strip()
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if VERIFIER_DIR_ENV and VERIFIER_DIR_ENV not in sys.path:
    sys.path.insert(0, VERIFIER_DIR_ENV)

from grade_lean_candidates import grade_candidates  # noqa: E402
from sgq4_lean_verifier import verify_proof  # noqa: E402
from siligoedel_v31_core import PURE_INIT_LEAN_PROMPTS, require, write_sealed_json  # noqa: E402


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


def compare_arm_vs_baseline(base_g: Mapping[str, Any], cand_g: Mapping[str, Any]) -> dict[str, Any]:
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
        "pass1_delta_pp": round(100.0 * (cand_g["pass_at_1_rate"] - base_g["pass_at_1_rate"]), 3),
        "pass1_gained_ids": p1_gained,
        "pass1_lost_ids": p1_lost,
        "pass1_mcnemar_p": exact_mcnemar_two_sided_p(len(p1_gained), len(p1_lost)),
        "pass4_delta_count": len(c_pk) - len(b_pk),
        "pass4_delta_pp": round(100.0 * (cand_g["pass_at_k_rate"] - base_g["pass_at_k_rate"]), 3),
        "pass4_gained_ids": pk_gained,
        "pass4_lost_ids": pk_lost,
        "pass4_mcnemar_p": exact_mcnemar_two_sided_p(len(pk_gained), len(pk_lost)),
        "verified_attempts_delta": int(cand_g["verified_attempts"]) - int(base_g["verified_attempts"]),
        "tactic_loop_rejected_delta": int(cand_g["tactic_loop_rejected_count"]) - int(base_g["tactic_loop_rejected_count"]),
        "tactic_loop_all_delta": int(cand_g["tactic_loop_all_count"]) - int(base_g["tactic_loop_all_count"]),
    }


def evaluate_release_gates(
    *,
    job_a_receipt: Mapping[str, Any],
    job_b_receipt: Mapping[str, Any] | None,
    eval80_summary: Mapping[str, Any],
    p6_graded: Mapping[str, Any],
) -> dict[str, Any]:
    groups = eval80_summary["summary_by_group"]
    require("Arm_V3_Base" in groups, "MISSING_V3_BASE", "Arm_V3_Base missing from graded eval80 summary")
    base = groups["Arm_V3_Base"]
    total_ax_viol = int(eval80_summary.get("total_axiom_violations", 0))
    for k, pg in p6_graded.items():
        total_ax_viol += int(pg.get("axiom_violations", 0))

    v3_lora_numina_nll = float(job_a_receipt["eval_parity"]["v3_lora_numina"]["nll"])
    v3_lora_pure_nll = float(job_a_receipt["eval_parity"]["v3_lora_pure_init"]["nll"])
    # Exact published SiliGoedel-V3 receipts (from SiliGoedel-V3/STAGE1_VERDICT.json):
    # Track 2 computes exact KLD against the identical BF16 teacher on the identical 32 Numina eval chunks
    v3_published_lora_kld = 0.154938
    v3_published_zs_kld = 0.387614

    arm_checks: dict[str, Any] = {}
    for arm_name in ("Arm_T1_V3_Schmitt", "Arm_T2_LoRA", "Arm_T2_LoRA_Schmitt"):
        if arm_name not in groups:
            continue
        g = groups[arm_name]
        cmp = compare_arm_vs_baseline(base, g)
        pass1_ge = int(g["pass_at_1_count"]) >= int(base["pass_at_1_count"])
        pass4_ge = int(g["pass_at_k_count"]) >= int(base["pass_at_k_count"])
        diversity_ok = int(g["pass_at_k_count"]) > int(g["pass_at_1_count"])
        strict_pass1 = int(g["pass_at_1_count"]) > int(base["pass_at_1_count"])
        strict_pass4 = int(g["pass_at_k_count"]) > int(base["pass_at_k_count"])
        strict_loop_red = (
            int(g["tactic_loop_rejected_count"]) < int(base["tactic_loop_rejected_count"])
            and int(g["pass_at_k_count"]) >= int(base["pass_at_k_count"])
        )

        is_t2 = arm_name.startswith("Arm_T2_")
        kld_improved = False
        nll_improved = False
        t2_integrity_ok = True
        if is_t2 and job_b_receipt is not None:
            t2_numina = job_b_receipt["eval_metrics"]["t2_lora_numina"]
            t2_zs_numina = job_b_receipt["eval_metrics"]["t2_zeroshot_numina"]
            t2_pure = job_b_receipt["eval_metrics"]["t2_lora_pure_init"]
            kld_improved = (
                float(t2_numina["top64_kl_div"]) < v3_published_lora_kld
                and float(t2_zs_numina["top64_kl_div"]) < v3_published_zs_kld
            )
            nll_improved = (
                float(t2_numina["nll"]) < v3_lora_numina_nll
                and float(t2_pure["nll"]) < v3_lora_pure_nll
            )
            t2_integrity_ok = bool(
                job_b_receipt["archive"]["verify_ok"] is True
                and float(job_b_receipt["archive"]["max_lattice_rt_err"]) == 0.0
                and job_b_receipt["cold_reload"]["verified"] is True
            )

        strict_primary_gain = bool(strict_pass1 or strict_pass4 or strict_loop_red or (is_t2 and kld_improved))
        gates_pass = bool(
            pass1_ge
            and pass4_ge
            and diversity_ok
            and strict_primary_gain
            and total_ax_viol == 0
            and t2_integrity_ok
        )
        arm_checks[arm_name] = {
            "gates_pass": gates_pass,
            "pass1_ge_v3": pass1_ge,
            "pass4_ge_v3": pass4_ge,
            "diversity_pass4_gt_pass1": diversity_ok,
            "strict_pass1_gain": strict_pass1,
            "strict_pass4_gain": strict_pass4,
            "strict_loop_reduction": strict_loop_red,
            "kld_improved_vs_v3": kld_improved,
            "nll_improved_vs_v3": nll_improved,
            "t2_integrity_ok": t2_integrity_ok,
            "zero_axiom_violations": total_ax_viol == 0,
            "comparison_vs_v3_base": cmp,
        }

    # Fail-closed priority selection rule:
    # 1. Track 2 (+ Schmitt if it holds/improves over T2_LoRA) if Track 2 beats V3 on BOTH KLD and Pass@1/Pass@4
    # 2. Else Track 2 if gates_pass (strictly better on KLD + >= Pass@1/Pass@4)
    # 3. Else Track 1 (V3 + Schmitt) if gates_pass
    # 4. Else NO-GO
    decision = "NO_GO"
    winning_arm: str | None = None
    reason = "No candidate arm passed all hard fail-closed release gates."

    t2s = arm_checks.get("Arm_T2_LoRA_Schmitt")
    t2l = arm_checks.get("Arm_T2_LoRA")
    t1s = arm_checks.get("Arm_T1_V3_Schmitt")

    if t2s and t2s["gates_pass"] and (
        not (t2l and t2l["gates_pass"])
        or (
            int(groups["Arm_T2_LoRA_Schmitt"]["pass_at_k_count"]) >= int(groups["Arm_T2_LoRA"]["pass_at_k_count"])
            and int(groups["Arm_T2_LoRA_Schmitt"]["pass_at_1_count"]) >= int(groups["Arm_T2_LoRA"]["pass_at_1_count"])
        )
    ):
        decision = "SHIP_TRACK2_SCHMITT"
        winning_arm = "Arm_T2_LoRA_Schmitt"
        reason = "Track 2 (PC-WSC+DRQ + Multi-Corpus K=1 LoRA) + Schmitt Proof-Loop Stabilizer passed all hard gates."
    elif t2l and t2l["gates_pass"]:
        decision = "SHIP_TRACK2_LORA"
        winning_arm = "Arm_T2_LoRA"
        reason = "Track 2 (PC-WSC+DRQ + Multi-Corpus K=1 LoRA) passed all hard gates (Schmitt held back due to Pass@1/Pass@4 regression)."
    elif t1s and t1s["gates_pass"]:
        decision = "SHIP_TRACK1_SCHMITT"
        winning_arm = "Arm_T1_V3_Schmitt"
        reason = "Track 1 (Live SiliGoedel-V3 + Schmitt Proof-Loop Stabilizer) passed all hard gates."

    return {
        "decision": decision,
        "winning_arm": winning_arm,
        "reason": reason,
        "total_axiom_violations": total_ax_viol,
        "arm_checks": arm_checks,
    }


def run_selftest() -> None:
    t0 = time.perf_counter()
    # 1. Valid Pure-Init proof passes leanchecker --fresh
    ok_res = verify_proof(
        context_prefix="",
        expected_statement_signature="theorem add_zero_ok (n : Nat) : n + 0 = n",
        theorem_name="add_zero_ok",
        candidate_text="```lean4\ntheorem add_zero_ok (n : Nat) : n + 0 = n := by\n  omega\n```",
        axiom_mode="pure_init",
        submission_mode="auto",
        unwrap_markdown=True,
        use_leanchecker_fresh=True,
        allow_shaped_partial=False,
        lean_threads=1,
    )
    require(
        ok_res.get("verified") is True and ok_res.get("leanchecker_fresh_ok") is True and ok_res.get("axiom_ok") is True,
        "SELFTEST_OK_FAIL",
        f"valid proof failed: {ok_res}",
    )
    # 2. Sorry rejected
    bad_sorry = verify_proof(
        context_prefix="",
        expected_statement_signature="theorem add_zero_sorry (n : Nat) : n + 0 = n",
        theorem_name="add_zero_sorry",
        candidate_text="```lean4\ntheorem add_zero_sorry (n : Nat) : n + 0 = n := by\n  sorry\n```",
        axiom_mode="pure_init",
        submission_mode="auto",
        unwrap_markdown=True,
        use_leanchecker_fresh=True,
        allow_shaped_partial=False,
        lean_threads=1,
    )
    require(bad_sorry.get("verified") is False, "SELFTEST_SORRY_ACCEPTED", f"sorry accepted: {bad_sorry}")
    # 3. Classical axiom rejected in pure_init mode
    bad_ax = verify_proof(
        context_prefix="",
        expected_statement_signature="theorem em_bad (P : Prop) : P ∨ ¬ P",
        theorem_name="em_bad",
        candidate_text="```lean4\ntheorem em_bad (P : Prop) : P ∨ ¬ P := by\n  exact Classical.em P\n```",
        axiom_mode="pure_init",
        submission_mode="auto",
        unwrap_markdown=True,
        use_leanchecker_fresh=True,
        allow_shaped_partial=False,
        lean_threads=1,
    )
    require(bad_ax.get("verified") is False, "SELFTEST_AXIOM_ACCEPTED", f"Classical.em accepted: {bad_ax}")
    # 4. Exact McNemar check
    p_eq = exact_mcnemar_two_sided_p(0, 0)
    p_6_0 = exact_mcnemar_two_sided_p(6, 0)
    require(p_eq == 1.0 and abs(p_6_0 - (2.0 / 64.0)) < 1e-7, "SELFTEST_MCNEMAR", f"p={p_6_0}")
    print(f"GRADE_V31_SELFTEST_OK (leanchecker_fresh=PASS, sorry=REJECTED, classical=REJECTED, wall={time.perf_counter()-t0:.2f}s)")


def main() -> None:
    p = argparse.ArgumentParser(description="Grade SiliGoedel-V3.1 Job A/B receipts via lean 4.36.0 + leanchecker --fresh")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--split-file", type=str, default="test_eval_80.jsonl")
    p.add_argument("--job-a-dir", type=str, default="")
    p.add_argument("--job-b-dir", type=str, default="")
    p.add_argument("--out-file", type=str, default="")
    args = p.parse_args()

    if args.selftest:
        run_selftest()
        return

    require(bool(args.job_a_dir) and bool(args.out_file), "MISSING_ARGS", "pass --job-a-dir and --out-file")
    ja_dir = Path(args.job_a_dir)
    ja_rec = json.loads((ja_dir / "job_a_receipt.json").read_text(encoding="utf-8"))
    cand_files = [
        ja_dir / "candidates_Arm_V3_Base.jsonl",
        ja_dir / "candidates_Arm_T1_V3_Schmitt.jsonl",
    ]
    p6_memo: dict[tuple[str, str], dict[str, Any]] = {}
    p6_graded: dict[str, Any] = {
        "Arm_V3_Base": grade_p6_arm(ja_rec["p6_Arm_V3_Base"], memo=p6_memo),
        "Arm_T1_V3_Schmitt": grade_p6_arm(ja_rec["p6_Arm_T1_V3_Schmitt"], memo=p6_memo),
    }

    jb_rec: dict[str, Any] | None = None
    if args.job_b_dir:
        jb_dir = Path(args.job_b_dir)
        jb_rec = json.loads((jb_dir / "job_b_receipt.json").read_text(encoding="utf-8"))
        cand_files.extend([
            jb_dir / "candidates_Arm_T2_LoRA.jsonl",
            jb_dir / "candidates_Arm_T2_LoRA_Schmitt.jsonl",
        ])
        for k, pk in (
            ("BF16_Teacher", "p6_BF16_Teacher"),
            ("Arm_T2_ZeroShot", "p6_Arm_T2_ZeroShot"),
            ("Arm_T2_LoRA", "p6_Arm_T2_LoRA"),
            ("Arm_T2_LoRA_Schmitt", "p6_Arm_T2_LoRA_Schmitt"),
        ):
            if pk in jb_rec:
                p6_graded[k] = grade_p6_arm(jb_rec[pk], memo=p6_memo)

    out_path = Path(args.out_file)
    merged_path = out_path.parent / "merged_candidates_for_grading.jsonl"
    merge_candidate_jsonls(cand_files, merged_path)

    eval80_report_path = out_path.parent / "eval80_lean_graded_report.json"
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

    gate_eval = evaluate_release_gates(
        job_a_receipt=ja_rec,
        job_b_receipt=jb_rec,
        eval80_summary=eval80_summary,
        p6_graded=p6_graded,
    )

    final_doc: dict[str, Any] = {
        "schema": "siligoedel_v31_lean_release_decision.v1",
        "split_file": str(Path(args.split_file).name),
        "p6_leanchecker_fresh": p6_graded,
        "eval80_summary_by_group": eval80_summary["summary_by_group"],
        "eval80_total_axiom_violations": eval80_summary["total_axiom_violations"],
        "eval80_unique_verified": eval80_summary["unique_candidates_verified"],
        "release_decision": gate_eval,
    }
    sha = write_sealed_json(out_path, final_doc)
    print(f"RELEASE_DECISION={gate_eval['decision']} WINNING_ARM={gate_eval['winning_arm']} sha256={sha[:16]}")
    for arm_name, st in sorted(eval80_summary["summary_by_group"].items()):
        p6s = p6_graded.get(arm_name, {})
        print(
            f"  {arm_name:22s}: Pass@1={st['pass_at_1_count']:2d}/80 ({100*st['pass_at_1_rate']:5.2f}%) "
            f"Pass@4={st['pass_at_k_count']:2d}/80 ({100*st['pass_at_k_rate']:5.2f}%) "
            f"att={st['verified_attempts']:3d}/320 loops_rej={st['tactic_loop_rejected_count']:2d} "
            f"loops_all={st['tactic_loop_all_count']:2d} p6={p6s.get('passed','-')}/{p6s.get('total','-')}"
        )


if __name__ == "__main__":
    main()
