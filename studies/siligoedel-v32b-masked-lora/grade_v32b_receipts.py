#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact Offline Lean 4.36.0 + `leanchecker --fresh` Grader & Release-Gate Evaluator for SiliGoedel-V3.2b (Masked LoRA).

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


def compare_arm_vs_anchor(anchor_g: Mapping[str, Any], cand_g: Mapping[str, Any]) -> dict[str, Any]:
    b_p1 = set(anchor_g["pass1_record_ids"])
    c_p1 = set(cand_g["pass1_record_ids"])
    b_pk = set(anchor_g["solved_record_ids"])
    c_pk = set(cand_g["solved_record_ids"])

    p1_gained = sorted(c_p1 - b_p1)
    p1_lost = sorted(b_p1 - c_p1)
    pk_gained = sorted(c_pk - b_pk)
    pk_lost = sorted(b_pk - c_pk)

    return {
        "pass1_delta_count": len(c_p1) - len(b_p1),
        "pass1_delta_pp": round(100.0 * (cand_g["pass_at_1_rate"] - anchor_g["pass_at_1_rate"]), 3),
        "pass1_gained_ids": p1_gained,
        "pass1_lost_ids": p1_lost,
        "pass1_mcnemar_p": exact_mcnemar_two_sided_p(len(p1_gained), len(p1_lost)),
        "pass4_delta_count": len(c_pk) - len(b_pk),
        "pass4_delta_pp": round(100.0 * (cand_g["pass_at_k_rate"] - anchor_g["pass_at_k_rate"]), 3),
        "pass4_gained_ids": pk_gained,
        "pass4_lost_ids": pk_lost,
        "pass4_mcnemar_p": exact_mcnemar_two_sided_p(len(pk_gained), len(pk_lost)),
        "verified_attempts_delta": int(cand_g["verified_attempts"]) - int(anchor_g["verified_attempts"]),
        "tactic_loop_rejected_delta": int(cand_g["tactic_loop_rejected_count"]) - int(anchor_g["tactic_loop_rejected_count"]),
        "tactic_loop_all_delta": int(cand_g["tactic_loop_all_count"]) - int(anchor_g["tactic_loop_all_count"]),
    }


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


def evaluate_v32b_release_gates(
    *,
    job_a_receipt: Mapping[str, Any],
    job_b_receipt: Mapping[str, Any],
    eval80_summary: Mapping[str, Any],
    p6_graded: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail-closed SiliGoedel-V3.2b GO gate vs live ahrazzle/SiliGoedel-V3.1 (Arm_T1_V3_Schmitt).

    GO to publish ahrazzle/SiliGoedel-V3.2 ONLY IF ALL hold:
      1. Matches or beats SiliGoedel-V3.1 on leanchecker --fresh:
         Pass@4 >= Pass@4(V3.1) AND Pass@1 >= Pass@1(V3.1)
      2. Strictly improves over SiliGoedel-V3.1 on at least one primary metric:
         Pass@1 > Pass@1(V3.1) OR Pass@4 > Pass@4(V3.1) OR
         Verif/320 > Verif/320(V3.1) OR Loops < Loops(V3.1)
      3. Pass@4 > Pass@1 (zero diversity collapse)
      4. total_axiom_violations == 0 (0 FP on leanchecker --fresh [])
      5. RTX 3080 (< 8.0 GiB .slqw v4, verify_ok=True, max_lattice_rt_err == 0.0)
      6. Cold subprocess reload parity verified (delta_max_abs == 0.0)
      7. Real 10 Hz NVML + verbatim disclaimer on the winning arm
    """
    groups = eval80_summary["summary_by_group"]
    require("Arm_V3_Base" in groups, "MISSING_V3_BASE", "Arm_V3_Base missing from graded eval80 summary")
    require("Arm_T1_V3_Schmitt" in groups, "MISSING_V31_ANCHOR", "Arm_T1_V3_Schmitt (V3.1 anchor) missing")
    v3_base = groups["Arm_V3_Base"]
    v31_anchor = groups["Arm_T1_V3_Schmitt"]

    total_ax_viol = int(eval80_summary.get("total_axiom_violations", 0))
    for pg in p6_graded.values():
        total_ax_viol += int(pg.get("axiom_violations", 0))

    archive = job_b_receipt.get("archive", {})
    cold = job_b_receipt.get("cold_reload", {})
    rtx3080_ok = bool(
        archive.get("verify_ok") is True
        and float(archive.get("max_lattice_rt_err", 1.0)) == 0.0
        and float(archive.get("gib", 99.0)) < 8.0
        and float(archive.get("gpu_payload_gib", 99.0)) < 8.0
    )
    cold_reload_ok = bool(
        cold.get("verified") is True and float(cold.get("delta_max_abs", 1.0)) == 0.0
    )

    v3_lora_numina_nll = float(job_a_receipt["eval_parity"]["v3_lora_numina"]["nll"])
    v3_lora_pure_nll = float(job_a_receipt["eval_parity"]["v3_lora_pure_init"]["nll"])
    v3_published_lora_kld = 0.154938
    v3_published_zs_kld = 0.387614

    t2_numina = job_b_receipt["eval_metrics"]["t2_lora_numina"]
    t2_zs_numina = job_b_receipt["eval_metrics"]["t2_zeroshot_numina"]
    t2_pure = job_b_receipt["eval_metrics"]["t2_lora_pure_init"]
    kld_improved = bool(
        float(t2_numina["top64_kl_div"]) < v3_published_lora_kld
        and float(t2_zs_numina["top64_kl_div"]) < v3_published_zs_kld
    )
    nll_improved = bool(
        float(t2_numina["nll"]) < v3_lora_numina_nll
        and float(t2_pure["nll"]) < v3_lora_pure_nll
    )

    jb_arms = job_b_receipt.get("arms", {})
    arm_checks: dict[str, Any] = {}
    for arm_name in ("Arm_T2_LoRA_Schmitt", "Arm_T2_LoRA"):
        if arm_name not in groups:
            continue
        g = groups[arm_name]
        cmp_v3 = compare_arm_vs_anchor(v3_base, g)
        cmp_v31 = compare_arm_vs_anchor(v31_anchor, g)

        p1 = int(g["pass_at_1_count"])
        p4 = int(g["pass_at_k_count"])
        verif = int(g["verified_attempts"])
        loops = int(g["tactic_loop_rejected_count"])

        v31_p1 = int(v31_anchor["pass_at_1_count"])
        v31_p4 = int(v31_anchor["pass_at_k_count"])
        v31_verif = int(v31_anchor["verified_attempts"])
        v31_loops = int(v31_anchor["tactic_loop_rejected_count"])

        matches_v31_pass = bool(p4 >= v31_p4 and p1 >= v31_p1)
        strict_primary_gain = bool(
            (p1 > v31_p1) or (p4 > v31_p4) or (verif > v31_verif) or (loops < v31_loops)
        )
        beats_v31_oracle = bool(matches_v31_pass and strict_primary_gain)
        diversity_ok = bool(p4 > p1)
        nvml_ok = _nvml_telemetry_ok(jb_arms.get(arm_name))

        gates_pass = bool(
            beats_v31_oracle
            and diversity_ok
            and total_ax_viol == 0
            and rtx3080_ok
            and cold_reload_ok
            and nvml_ok
        )
        arm_checks[arm_name] = {
            "gates_pass": gates_pass,
            "matches_v31_pass1_and_pass4": matches_v31_pass,
            "strict_primary_improvement_vs_v31": strict_primary_gain,
            "strictly_beats_v31_leanchecker": beats_v31_oracle,
            "diversity_pass4_gt_pass1": diversity_ok,
            "zero_axiom_violations": total_ax_viol == 0,
            "rtx3080_under_8gib_verified": rtx3080_ok,
            "cold_reload_bit_exact": cold_reload_ok,
            "nvml_10hz_with_disclaimer": nvml_ok,
            "surrogate_kld_improved_vs_v3": kld_improved,
            "surrogate_nll_improved_vs_v3": nll_improved,
            "comparison_vs_v3_base": cmp_v3,
            "comparison_vs_v31_anchor": cmp_v31,
        }

    decision = "NO_GO"
    winning_arm: str | None = None
    reason = "No Track 2 masked-LoRA candidate met all hard release gates over SiliGoedel-V3.1 on leanchecker --fresh."

    t2s = arm_checks.get("Arm_T2_LoRA_Schmitt")
    t2l = arm_checks.get("Arm_T2_LoRA")

    def _arm_rank(name: str) -> tuple[int, int, int, int]:
        g = groups[name]
        return (
            int(g["pass_at_k_count"]),
            int(g["pass_at_1_count"]),
            int(g["verified_attempts"]),
            -int(g["tactic_loop_rejected_count"]),
        )

    if t2s and t2s["gates_pass"] and (
        not (t2l and t2l["gates_pass"])
        or _arm_rank("Arm_T2_LoRA_Schmitt") >= _arm_rank("Arm_T2_LoRA")
    ):
        decision = "GO_SHIP_V32_MASKED_LORA_SCHMITT"
        winning_arm = "Arm_T2_LoRA_Schmitt"
        reason = "Masked K=1 LoRA on PC-WSC+DRQ + Schmitt Proof-Loop Stabilizer met all hard release gates over SiliGoedel-V3.1 on leanchecker --fresh."
    elif t2l and t2l["gates_pass"]:
        decision = "GO_SHIP_V32_MASKED_LORA"
        winning_arm = "Arm_T2_LoRA"
        reason = "Masked K=1 LoRA on PC-WSC+DRQ met all hard release gates over SiliGoedel-V3.1 on leanchecker --fresh (outperformed Schmitt arm on primary rank)."

    return {
        "decision": decision,
        "go_publish_hf": decision.startswith("GO_"),
        "winning_arm": winning_arm,
        "reason": reason,
        "v31_anchor": {
            "arm": "Arm_T1_V3_Schmitt",
            "pass_at_1_count": int(v31_anchor["pass_at_1_count"]),
            "pass_at_k_count": int(v31_anchor["pass_at_k_count"]),
            "verified_attempts": int(v31_anchor["verified_attempts"]),
            "tactic_loop_rejected_count": int(v31_anchor["tactic_loop_rejected_count"]),
        },
        "total_axiom_violations": total_ax_viol,
        "rtx3080_under_8gib_verified": rtx3080_ok,
        "cold_reload_bit_exact": cold_reload_ok,
        "arm_checks": arm_checks,
    }


def _mock_group(p1_n: int, p4_n: int, verif: int = 30, loops: int = 15) -> dict[str, Any]:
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
    }


def run_gate_unit_selftest() -> None:
    """Pure-CPU unit + boundary tests for V3.2b fail-closed GO gate and Schmitt max_banned >= 1 guard."""
    for bad_mb in (0, -1):
        rejected = False
        try:
            SchmittConfig(max_banned=bad_mb).validate()
        except SiliGoedelError as exc:
            rejected = exc.code == "BAD_SCHMITT_MAX_BANNED"
        require(rejected, "SELFTEST_MAX_BANNED_GUARD", f"max_banned={bad_mb} was not rejected")

    require(exact_mcnemar_two_sided_p(0, 0) == 1.0, "SELFTEST_MCNEMAR_0", "p(0,0)!=1")
    require(abs(exact_mcnemar_two_sided_p(6, 0) - (2.0 / 64.0)) < 1e-7, "SELFTEST_MCNEMAR_6", "p(6,0) mismatch")

    ja_mock = {"eval_parity": {"v3_lora_numina": {"nll": 1.07}, "v3_lora_pure_init": {"nll": 0.94}}}
    nvml_ok = {
        "nvml_available": True,
        "nvml_samples": 1000,
        "nvml_avg_power_w": 250.0,
        "energy_j_per_tok": 2.1,
        "energy_tok_per_j": 0.47,
        "energy_wh_run": 55.0,
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    jb_base = {
        "archive": {"verify_ok": True, "max_lattice_rt_err": 0.0, "gib": 7.56, "gpu_payload_gib": 6.45},
        "cold_reload": {"verified": True, "delta_max_abs": 0.0},
        "eval_metrics": {
            "t2_lora_numina": {"nll": 1.0078, "top64_kl_div": 0.0649},
            "t2_zeroshot_numina": {"nll": 1.03, "top64_kl_div": 0.0769},
            "t2_lora_pure_init": {"nll": 0.9189, "top64_kl_div": 0.0581},
        },
        "arms": {"Arm_T2_LoRA_Schmitt": {"nvml": nvml_ok}},
    }

    def _eval(
        p1: int,
        p4: int,
        verif: int = 30,
        loops: int = 15,
        ax: int = 0,
        gib: float = 7.56,
        cold_ok: bool = True,
        bad_disc: bool = False,
    ) -> dict[str, Any]:
        jb = json.loads(json.dumps(jb_base))
        jb["archive"]["gib"] = gib
        jb["cold_reload"]["verified"] = cold_ok
        if bad_disc:
            jb["arms"]["Arm_T2_LoRA_Schmitt"]["nvml"]["energy_disclaimer"] = "missing"
        ev = {
            "total_axiom_violations": ax,
            "summary_by_group": {
                "Arm_V3_Base": _mock_group(8, 20, 30, 21),
                "Arm_T1_V3_Schmitt": _mock_group(8, 20, 30, 15),
                "Arm_T2_LoRA_Schmitt": _mock_group(p1, p4, verif, loops),
            },
        }
        return evaluate_v32b_release_gates(job_a_receipt=ja_mock, job_b_receipt=jb, eval80_summary=ev, p6_graded={})

    # 1. Exact tie across ALL 4 primary metrics -> NO_GO
    require(_eval(8, 20, 30, 15)["go_publish_hf"] is False, "GATE_TIE_SHOULD_NOGO", "exact tie should be NO_GO")
    # 2. Pass@4 > 20 -> GO
    require(_eval(8, 21, 30, 15)["go_publish_hf"] is True, "GATE_P4_WIN_SHOULD_GO", "8/21 should be GO")
    # 3. Pass@1 > 8 with Pass@4 >= 20 -> GO
    require(_eval(9, 20, 30, 15)["go_publish_hf"] is True, "GATE_P1_WIN_SHOULD_GO", "9/20 should be GO")
    # 4. Verif/320 > 30 with Pass@1 >= 8 and Pass@4 >= 20 -> GO
    require(_eval(8, 20, 31, 15)["go_publish_hf"] is True, "GATE_VERIF_WIN_SHOULD_GO", "verif=31 should be GO")
    # 5. Loops < 15 at equal Pass@1/Pass@4 -> GO
    require(_eval(8, 20, 30, 12)["go_publish_hf"] is True, "GATE_LOOPS_WIN_SHOULD_GO", "loops=12 at 8/20 should be GO")
    # 6. Pass@4 < 20 even if Pass@1 > 8 & Loops < 15 -> NO_GO
    require(_eval(9, 19, 35, 5)["go_publish_hf"] is False, "GATE_P4_DROP_SHOULD_NOGO", "9/19 should be NO_GO")
    # 7. Pass@1 < 8 even if Pass@4 > 20 & Verif > 30 -> NO_GO
    require(_eval(7, 22, 35, 5)["go_publish_hf"] is False, "GATE_P1_DROP_SHOULD_NOGO", "7/22 should be NO_GO")
    # 8. Diversity collapse Pass@4 == Pass@1 -> NO_GO
    require(_eval(21, 21, 40, 5)["go_publish_hf"] is False, "GATE_COLLAPSE_SHOULD_NOGO", "21/21 should be NO_GO")
    # 9. Axiom violation -> NO_GO
    require(_eval(10, 22, 36, 8, ax=1)["go_publish_hf"] is False, "GATE_AXIOM_SHOULD_NOGO", "axiom viol should be NO_GO")
    # 10. > 8.0 GiB archive -> NO_GO
    require(_eval(10, 22, 36, 8, gib=8.05)["go_publish_hf"] is False, "GATE_RTX3080_SHOULD_NOGO", ">8GiB should be NO_GO")
    # 11. Cold reload fail -> NO_GO
    require(_eval(10, 22, 36, 8, cold_ok=False)["go_publish_hf"] is False, "GATE_COLD_SHOULD_NOGO", "cold fail should be NO_GO")
    # 12. Missing/tampered NVML disclaimer -> NO_GO
    require(_eval(10, 22, 36, 8, bad_disc=True)["go_publish_hf"] is False, "GATE_NVML_SHOULD_NOGO", "bad disc should be NO_GO")


def run_selftest(*, include_lean: bool = True) -> None:
    t0 = time.perf_counter()
    run_gate_unit_selftest()
    if include_lean:
        from sgq4_lean_verifier import verify_proof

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
    print(
        f"GRADE_V32B_SELFTEST_OK (gates=12/12, max_banned_guard=OK, "
        f"lean={include_lean}, wall={time.perf_counter()-t0:.2f}s)"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Grade SiliGoedel-V3.2b Job A/B receipts via lean 4.36.0 + leanchecker --fresh")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--unit-selftest-only", action="store_true")
    p.add_argument("--split-file", type=str, default="test_eval_80.jsonl")
    p.add_argument("--job-a-dir", type=str, default="")
    p.add_argument("--job-b-dir", type=str, default="")
    p.add_argument("--out-file", type=str, default="")
    args = p.parse_args()

    if args.unit_selftest_only:
        run_selftest(include_lean=False)
        return
    if args.selftest:
        run_selftest(include_lean=True)
        return

    from grade_lean_candidates import grade_candidates

    require(bool(args.job_a_dir) and bool(args.job_b_dir) and bool(args.out_file), "MISSING_ARGS", "pass --job-a-dir, --job-b-dir, --out-file")
    ja_dir = Path(args.job_a_dir)
    jb_dir = Path(args.job_b_dir)
    ja_rec = json.loads((ja_dir / "job_a_receipt.json").read_text(encoding="utf-8"))
    jb_rec = json.loads((jb_dir / "job_b_receipt.json").read_text(encoding="utf-8"))

    cand_files = [
        ja_dir / "candidates_Arm_V3_Base.jsonl",
        ja_dir / "candidates_Arm_T1_V3_Schmitt.jsonl",
        jb_dir / "candidates_Arm_T2_LoRA_Schmitt.jsonl",
    ]
    t2_lora_cands = jb_dir / "candidates_Arm_T2_LoRA.jsonl"
    if t2_lora_cands.exists():
        cand_files.append(t2_lora_cands)
    for cf in cand_files:
        require(cf.exists(), "MISSING_CANDIDATES", f"missing candidates file: {cf}")

    p6_memo: dict[tuple[str, str], dict[str, Any]] = {}
    p6_graded: dict[str, Any] = {
        "Arm_V3_Base": grade_p6_arm(ja_rec["p6_Arm_V3_Base"], memo=p6_memo),
        "Arm_T1_V3_Schmitt": grade_p6_arm(ja_rec["p6_Arm_T1_V3_Schmitt"], memo=p6_memo),
    }
    for k, pk in (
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

    gate_eval = evaluate_v32b_release_gates(
        job_a_receipt=ja_rec,
        job_b_receipt=jb_rec,
        eval80_summary=eval80_summary,
        p6_graded=p6_graded,
    )

    final_doc: dict[str, Any] = {
        "schema": "siligoedel_v32b_lean_release_decision.v1",
        "split_file": str(Path(args.split_file).name),
        "p6_leanchecker_fresh": p6_graded,
        "eval80_summary_by_group": eval80_summary["summary_by_group"],
        "eval80_total_axiom_violations": eval80_summary["total_axiom_violations"],
        "eval80_unique_verified": eval80_summary["unique_candidates_verified"],
        "release_decision": gate_eval,
    }
    sha = write_sealed_json(out_path, final_doc)
    print(f"RELEASE_DECISION={gate_eval['decision']} GO={gate_eval['go_publish_hf']} WINNING_ARM={gate_eval['winning_arm']} sha256={sha[:16]}")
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
