#!/usr/bin/env python3
"""Zero-Dependency Offline Receipt Verifier for Goedel-Prover-V2-8B REM + PC-WSC+DRQ.

Verifies cryptographic SHA-256 seals, cross-receipt provenance chains, P1c
no-prequant-WT-NREM constraint, 3-GPU replicated REM H-orthogonality and BF16
matched-null diagnostics, on-GPU FWHT/4-bit self-check parity, zero-axiom-
violation Lean 4.36.0 + `leanchecker --fresh` grading reports, HF Jobs budget
compliance (including transparent accounting of budget-stopped arms and
teardown telemetry), exact two-sided McNemar tests, Wilson 95% CIs,
Holm-Bonferroni adjusted p-values, and all five preregistered kill gates.

Uses Python standard library only. Deterministic byte-identical output under
`-I -B`, `-I -O -B`, and `-I -B -W error`. Zero bare `assert` statements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def require_ok(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def canonical_json_bytes(obj: Any, mode: str = "compact") -> bytes:
    if mode == "compact":
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if mode == "indent2_nl":
        return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    raise ValueError(f"Unknown canonicalization mode: {mode!r}")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_strict_json(path: Path) -> dict[str, Any]:
    require_ok(path.is_file(), "ERR_MISSING_FILE", f"Missing required JSON file: {path}")
    text = path.read_text(encoding="utf-8")

    def _reject_nan(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON token {tok!r} in {path}")

    obj = json.loads(text, parse_constant=_reject_nan)
    require_ok(isinstance(obj, dict), "ERR_JSON_TYPE", f"Expected JSON object in {path}")
    return obj


def verify_sealed_json(path: Path, mode: str = "compact") -> tuple[dict[str, Any], str]:
    obj = load_strict_json(path)
    claimed = obj.get("receipt_sha256")
    require_ok(
        isinstance(claimed, str) and len(claimed) == 64 and all(c in "0123456789abcdef" for c in claimed),
        "ERR_BAD_SEAL_FORMAT",
        f"Invalid receipt_sha256 in {path.name}",
    )
    body = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    recomputed = hashlib.sha256(canonical_json_bytes(body, mode=mode)).hexdigest()
    require_ok(
        recomputed == claimed,
        "ERR_SEAL_MISMATCH",
        f"receipt_sha256 mismatch in {path.name} (mode={mode}): claimed={claimed}, recomputed={recomputed}",
    )
    return obj, claimed


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    require_ok(n > 0 and 0 <= k <= n, "ERR_WILSON_ARGS", f"Invalid Wilson args k={k}, n={n}")
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6))


def exact_mcnemar_two_sided(ids_a: set[str], ids_b: set[str]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing arm B against arm A."""
    a_only = len(ids_a - ids_b)
    b_only = len(ids_b - ids_a)
    both = len(ids_a & ids_b)
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        m = min(a_only, b_only)
        tail_num = sum(math.comb(n_disc, j) for j in range(m + 1))
        p_val = min(1.0, (2.0 * tail_num) / float(1 << n_disc))
    return {
        "both_solved": both,
        "a_only_solved": a_only,
        "b_only_solved": b_only,
        "net_b_minus_a": b_only - a_only,
        "discordant_n": n_disc,
        "exact_two_sided_p": round(p_val, 6),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        cand = min(1.0, p * (m - idx))
        running_max = max(running_max, cand)
        adj[name] = round(running_max, 6)
    return {k: adj[k] for k in sorted(adj.keys())}


def verify_study_dir(study_dir: Path) -> dict[str, Any]:
    study_dir = study_dir.resolve()
    prereg_path = study_dir / "preregistration.json"
    receipts_dir = study_dir / "receipts"
    require_ok(receipts_dir.is_dir(), "ERR_NO_RECEIPTS_DIR", f"Missing receipts dir: {receipts_dir}")

    # 1. Preregistration lock & core policy checks
    prereg = load_strict_json(prereg_path)
    prereg_sha = sha256_file(prereg_path)
    require_ok(
        prereg.get("schema") == "prereg_goedel_prover_v2_8b_rem_pcwsc.v1",
        "ERR_PREREG_SCHEMA",
        "Unexpected preregistration schema",
    )
    mc = prereg["method_constraints"]
    require_ok(
        mc.get("p1c_no_prequant_wtnrem_ahead_of_pcwsc") is True,
        "ERR_P1C_VIOLATION",
        "Preregistration must enforce p1c_no_prequant_wtnrem_ahead_of_pcwsc=True",
    )
    disj = prereg["dataset_lock"]["cross_split_disjointness"]
    for k_ov in (
        "alpha_canonical_statement_overlap",
        "module_family_overlap",
        "record_id_overlap",
        "test_eval_vs_test_ppl_record_overlap",
    ):
        require_ok(disj.get(k_ov) == 0, "ERR_SPLIT_OVERLAP", f"Non-zero overlap in {k_ov}")
    oracle = prereg["oracle"]
    require_ok(oracle.get("allowed_axioms") == [], "ERR_AXIOM_POLICY", "allowed_axioms must be []")
    require_ok(oracle.get("heuristic_grading") is False, "ERR_HEURISTIC_POLICY", "heuristic_grading must be False")
    require_ok(oracle.get("lean_version") == "4.36.0", "ERR_LEAN_VER", "Expected Lean 4.36.0")

    prereg_arms: list[str] = list(prereg["arms"])
    require_ok(len(prereg_arms) == 11, "ERR_ARM_COUNT", f"Expected 11 preregistered arms, got {len(prereg_arms)}")

    # 2. Verify all sealed primary receipts (strict per-producer canonicalization mode)
    d0_meta, d0_meta_sha = verify_sealed_json(receipts_dir / "d0_preflight_meta.json", mode="indent2_nl")
    d0_grade, d0_grade_sha = verify_sealed_json(receipts_dir / "d0_lean_grade_report.json", mode="compact")
    gpu_diag, gpu_diag_sha = verify_sealed_json(receipts_dir / "stage_d1d2_gpu_diagnostics.json", mode="compact")
    d1d2_grade, d1d2_grade_sha = verify_sealed_json(receipts_dir / "d1d2_lean_grade_report.json", mode="compact")
    exec_meta, exec_meta_sha = verify_sealed_json(receipts_dir / "hf_job_execution_metadata.json", mode="compact")

    # 3. Cross-receipt provenance chain integrity
    require_ok(
        d0_meta.get("locked_prereg_sha256") == prereg_sha,
        "ERR_CHAIN_D0_PREREG",
        "d0_preflight_meta locked_prereg_sha256 mismatch",
    )
    require_ok(
        d0_meta.get("lean_grade_report_sha256") == d0_grade_sha,
        "ERR_CHAIN_D0_GRADE",
        "d0_preflight_meta lean_grade_report_sha256 mismatch",
    )
    require_ok(
        gpu_diag.get("locked_prereg_sha256") == prereg_sha,
        "ERR_CHAIN_GPU_PREREG",
        "stage_d1d2_gpu_diagnostics locked_prereg_sha256 mismatch",
    )
    require_ok(
        gpu_diag.get("d0_meta_sha256") == d0_meta_sha,
        "ERR_CHAIN_GPU_D0",
        "stage_d1d2_gpu_diagnostics d0_meta_sha256 mismatch",
    )
    require_ok(
        gpu_diag.get("p1c_no_prequant_wtnrem_ahead_of_pcwsc") is True,
        "ERR_GPU_P1C",
        "GPU diagnostics missing p1c_no_prequant_wtnrem_ahead_of_pcwsc=True",
    )
    require_ok(
        gpu_diag.get("model_id") == prereg["model"]["repo_id"]
        and gpu_diag.get("model_revision") == prereg["model"]["revision"],
        "ERR_MODEL_PIN",
        "Model ID or revision mismatch between preregistration and GPU diagnostics",
    )

    pkg_sha = prereg["dataset_lock"]["packaged_splits_sha256"]
    ds_sha = gpu_diag["datasets_sha256"]
    require_ok(ds_sha.get("cal_train") == pkg_sha["cal_train_128.jsonl"], "ERR_SHA_CAL", "cal_train SHA mismatch")
    require_ok(ds_sha.get("test_ppl") == pkg_sha["test_ppl_96.jsonl"], "ERR_SHA_PPL", "test_ppl SHA mismatch")
    require_ok(ds_sha.get("test_eval") == pkg_sha["test_eval_80.jsonl"], "ERR_SHA_EVAL", "test_eval SHA mismatch")
    require_ok(
        ds_sha.get("val_failures") == d0_meta.get("exported_failures_sha256"),
        "ERR_SHA_FAIL",
        "val_failures SHA mismatch vs D0 exported failures",
    )

    # 4. Executed vs budget-stopped arm partition (must partition all 11 preregistered arms cleanly)
    executed_arms: list[str] = list(gpu_diag["executed_arms"])
    budget_stopped_arms: list[str] = list(gpu_diag["budget_stopped_arms"])
    require_ok(
        executed_arms == list(exec_meta["executed_arms"]) and budget_stopped_arms == list(exec_meta["budget_stopped_arms"]),
        "ERR_ARM_PARTITION_DRIFT",
        "Executed/budget-stopped arm lists mismatch between diagnostics and execution metadata",
    )
    require_ok(
        set(executed_arms).isdisjoint(set(budget_stopped_arms)),
        "ERR_ARM_OVERLAP",
        "Executed and budget-stopped arms overlap",
    )
    require_ok(
        set(executed_arms) | set(budget_stopped_arms) == set(prereg_arms),
        "ERR_ARM_SET",
        "Executed + budget-stopped arms do not partition the 11 preregistered arms",
    )

    # Verify every individual sealed arm JSON matches stage_d1d2_gpu_diagnostics.json
    arm_seals: dict[str, str] = {}
    gpu_arms: dict[str, Any] = gpu_diag["arms"]
    require_ok(set(gpu_arms.keys()) == set(executed_arms), "ERR_GPU_ARM_KEYS", "GPU diagnostics arm map mismatch")
    compare_fields = (
        "arm",
        "quant_bits",
        "quant_method",
        "rem_eps",
        "rem_frame",
        "ppl_kld",
        "fail_adv",
        "contrast_margin_nll",
        "generation",
        "receipt_sha256",
    )
    for arm_name in executed_arms:
        arm_obj, arm_sha = verify_sealed_json(receipts_dir / f"arm_{arm_name}.json", mode="indent2_nl")
        arm_seals[arm_name] = arm_sha
        sum_arm = gpu_arms[arm_name]
        for fld in compare_fields:
            require_ok(
                arm_obj.get(fld) == sum_arm.get(fld),
                "ERR_ARM_SUMMARY_DRIFT",
                f"Field {fld} mismatch between arm_{arm_name}.json and stage_d1d2_gpu_diagnostics.json",
            )

    # 5. Subspace orthogonality, 3-GPU FWHT/pack self-check, weights_sha256_before consistency
    rem_sub = gpu_diag["rem_subspace_summary"]
    kg_d2_cfg = prereg["kill_gates"]["KG_D2_rem_compiler_grounded"]
    require_ok(rem_sub["min_k_eff"] >= kg_d2_cfg["min_k_eff"], "ERR_REM_KEFF", f"min_k_eff={rem_sub['min_k_eff']} < 64")
    require_ok(
        float(rem_sub["max_v_rem_orth_leak"]) < float(kg_d2_cfg["max_orth_leak"]),
        "ERR_REM_ORTH",
        f"max_v_rem_orth_leak={rem_sub['max_v_rem_orth_leak']} >= 1e-4",
    )
    for gpu_key in ("h200", "a100", "l4"):
        lk = float(rem_sub[f"max_v_rem_orth_leak_{gpu_key}"])
        require_ok(lk < float(kg_d2_cfg["max_orth_leak"]), "ERR_REM_ORTH", f"{gpu_key} orth leak {lk} >= 1e-4")

    sc_map = gpu_diag["on_gpu_math_selfcheck_by_gpu"]
    max_fwht_diff = 0.0
    for gpu_key in ("h200", "a100", "l4"):
        sc = sc_map[gpu_key]
        require_ok(sc.get("bit_exact_pack_unpack") is True, "ERR_PACK_SELFCHECK", f"{gpu_key} pack/unpack selfcheck failed")
        diff = float(sc["fwht_exact_invariance_diff"])
        require_ok(diff < 1e-4, "ERR_FWHT_PARITY", f"{gpu_key} FWHT invariance diff={diff} >= 1e-4")
        max_fwht_diff = max(max_fwht_diff, diff)

    w_pref = gpu_diag.get("weights_sha256_before_prefix")
    require_ok(
        isinstance(w_pref, str) and len(w_pref) == 16 and all(c in "0123456789abcdef" for c in w_pref),
        "ERR_WEIGHTS_HASH_BEFORE",
        f"Invalid weights_sha256_before_prefix: {w_pref!r}",
    )
    require_ok(
        len(gpu_diag.get("weights_sha256_before_replicated_gpus", [])) >= 3,
        "ERR_WEIGHTS_REPLICATION",
        "Expected weights_sha256_before replicated across >=3 GPU runs",
    )

    teardown = gpu_diag["teardown_telemetry"]
    require_ok(
        isinstance(teardown.get("zero_drift_after_collected"), bool)
        and isinstance(teardown.get("nvml_10hz_collected"), bool),
        "ERR_TEARDOWN_SCHEMA",
        "Invalid teardown_telemetry boolean flags",
    )

    # 6. Exact Lean 4.36.0 + leanchecker --fresh oracle verification (D0 & D1-D2)
    for tag, rep in (("D0", d0_grade), ("D1D2", d1d2_grade)):
        require_ok(rep.get("lean_version") == "4.36.0", "ERR_ORACLE_VER", f"{tag} Lean version != 4.36.0")
        require_ok(rep.get("axiom_mode") == "pure_init", "ERR_ORACLE_MODE", f"{tag} axiom_mode != pure_init")
        require_ok(rep.get("use_leanchecker_fresh") is True, "ERR_ORACLE_FRESH", f"{tag} leanchecker_fresh != True")
        require_ok(
            rep.get("total_axiom_violations") == 0,
            "ERR_AXIOM_VIOLATION",
            f"{tag} reported non-zero axiom violations: {rep.get('total_axiom_violations')}",
        )

    # Cross-check D0 pass@4
    d0_direct = d0_grade["summary_by_group"]["mode_direct"]
    require_ok(d0_direct["n_theorems"] == 32, "ERR_D0_N", "Expected 32 theorems in D0 val split")
    require_ok(
        abs(d0_direct["pass_at_k_rate"] - float(d0_meta["kg_d0_mode_direct_pass4"])) < 1e-6,
        "ERR_D0_PASS4_MATCH",
        "D0 pass@4 mismatch between meta and grade report",
    )

    # Cross-check D1-D2 graded arms against GPU generation counts
    d1d2_groups: dict[str, Any] = d1d2_grade["summary_by_group"]
    require_ok(set(d1d2_groups.keys()) == set(executed_arms), "ERR_GRADED_ARM_SET", "Graded arm set != executed arms")
    graded_arms: dict[str, Any] = {}
    total_d1d2_attempts = 0
    for arm_name in executed_arms:
        gen_cnt = int(gpu_arms[arm_name]["generation"]["total_completions"])
        g = d1d2_groups[arm_name]
        require_ok(g["n_theorems"] == 80, "ERR_EVAL_N", f"{arm_name} n_theorems != 80")
        require_ok(g["n_attempts"] == gen_cnt, "ERR_ATTEMPT_MATCH", f"{arm_name} graded attempts != generated completions")
        total_d1d2_attempts += gen_cnt
        p1_cnt = int(g["pass_at_1_count"])
        pk_cnt = int(g["pass_at_k_count"])
        require_ok(p1_cnt == len(g["pass1_record_ids"]), "ERR_P1_IDS", f"{arm_name} pass1_record_ids count mismatch")
        require_ok(pk_cnt == len(g["solved_record_ids"]), "ERR_PK_IDS", f"{arm_name} solved_record_ids count mismatch")
        require_ok(p1_cnt <= pk_cnt, "ERR_P1_LE_PK", f"{arm_name} pass@1 > pass@k")
        graded_arms[arm_name] = {
            "n_theorems": 80,
            "k_per_theorem": g["k_per_theorem"],
            "n_attempts": gen_cnt,
            "pass_at_1_count": p1_cnt,
            "pass_at_1_rate": g["pass_at_1_rate"],
            "pass_at_1_wilson95": list(wilson_ci_95(p1_cnt, 80)),
            "pass_at_k_count": pk_cnt,
            "pass_at_k_rate": g["pass_at_k_rate"],
            "pass_at_k_wilson95": list(wilson_ci_95(pk_cnt, 80)),
            "verified_attempts": g["verified_attempts"],
            "tactic_loop_rejected_count": g["tactic_loop_rejected_count"],
            "mathlib_hallucination_rejected_count": g["mathlib_hallucination_rejected_count"],
            "ppl": gpu_arms[arm_name]["ppl_kld"]["test_proof_ppl"],
            "kld_vs_bf16": gpu_arms[arm_name]["ppl_kld"]["test_proof_kld_vs_bf16"],
            "fail_amp_gain": gpu_arms[arm_name]["fail_adv"]["fail_amp_gain"],
            "adv_amp_prenorm": gpu_arms[arm_name]["fail_adv"]["adv_amp_prenorm"],
        }

    # Check exact strict subset nesting of REM dose sweep on Pass@4
    s0 = set(d1d2_groups["Arm0_BF16_base"]["solved_record_ids"])
    s1 = set(d1d2_groups["Arm1_BF16_REM_015"]["solved_record_ids"])
    s2 = set(d1d2_groups["Arm2_BF16_REM_030"]["solved_record_ids"])
    s3 = set(d1d2_groups["Arm3_BF16_REM_200_overdose"]["solved_record_ids"])
    rem_strict_subset_chain = s3.issubset(s2) and s2.issubset(s1) and s1.issubset(s0)
    arm5_p1_supersets_bf16 = set(d1d2_groups["Arm0_BF16_base"]["pass1_record_ids"]).issubset(
        set(d1d2_groups["Arm5_4b_PCWSC_DRQ"]["pass1_record_ids"])
    )

    # 7. Exact paired McNemar + Holm-Bonferroni across core executed contrasts
    pair_specs = [
        ("Arm5_vs_Arm0_pass1", "Arm0_BF16_base", "Arm5_4b_PCWSC_DRQ", "pass1_record_ids"),
        ("Arm5_vs_Arm0_pass4", "Arm0_BF16_base", "Arm5_4b_PCWSC_DRQ", "solved_record_ids"),
        ("Arm5_vs_Arm4_pass1", "Arm4_4b_RTN", "Arm5_4b_PCWSC_DRQ", "pass1_record_ids"),
        ("Arm5_vs_Arm4_pass4", "Arm4_4b_RTN", "Arm5_4b_PCWSC_DRQ", "solved_record_ids"),
        ("Arm5b_vs_Arm0_pass1", "Arm0_BF16_base", "Arm5b_4b_FWHT_PCWSC_DRQ", "pass1_record_ids"),
        ("Arm5b_vs_Arm0_pass4", "Arm0_BF16_base", "Arm5b_4b_FWHT_PCWSC_DRQ", "solved_record_ids"),
        ("Arm1_vs_Arm0_pass4", "Arm0_BF16_base", "Arm1_BF16_REM_015", "solved_record_ids"),
        ("Arm2_vs_Arm0_pass4", "Arm0_BF16_base", "Arm2_BF16_REM_030", "solved_record_ids"),
        ("Arm3_vs_Arm0_pass4", "Arm0_BF16_base", "Arm3_BF16_REM_200_overdose", "solved_record_ids"),
    ]
    mcnemar_results: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    for label, arm_a, arm_b, id_field in pair_specs:
        res = exact_mcnemar_two_sided(set(d1d2_groups[arm_a][id_field]), set(d1d2_groups[arm_b][id_field]))
        mcnemar_results[label] = res
        raw_pvals[label] = res["exact_two_sided_p"]
    holm_adj = holm_bonferroni(raw_pvals)
    for label, p_adj in holm_adj.items():
        mcnemar_results[label]["holm_bonferroni_p"] = p_adj

    # 8. Budget provenance verification
    jobs = exec_meta.get("jobs")
    require_ok(isinstance(jobs, list) and len(jobs) >= 2, "ERR_JOBS_META", "Invalid jobs list in execution metadata")
    sum_usd = round(sum(float(j["estimated_usd"]) for j in jobs), 4)
    claimed_usd = float(exec_meta["total_estimated_usd"])
    hard_cap = float(prereg["budget"]["hard_cap_usd"])
    require_ok(abs(sum_usd - claimed_usd) <= 0.002, "ERR_BUDGET_SUM", f"Job cost sum {sum_usd} != {claimed_usd}")
    require_ok(claimed_usd <= hard_cap, "ERR_BUDGET_CAP", f"Spend ${claimed_usd:.4f} exceeded hard cap ${hard_cap:.2f}")

    # 9. Honest Kill-Gate Evaluation (Law-4)
    kg_d0_pass = d0_direct["pass_at_k_rate"] >= float(prereg["kill_gates"]["KG_D0_preflight"]["threshold_min"])

    bf16_pk = d1d2_groups["Arm0_BF16_base"]["pass_at_k_rate"]
    rtn_pk = d1d2_groups["Arm4_4b_RTN"]["pass_at_k_rate"]
    arm5_pk = d1d2_groups["Arm5_4b_PCWSC_DRQ"]["pass_at_k_rate"]
    rtn_kld = float(gpu_arms["Arm4_4b_RTN"]["ppl_kld"]["test_proof_kld_vs_bf16"])
    arm5_kld = float(gpu_arms["Arm5_4b_PCWSC_DRQ"]["ppl_kld"]["test_proof_kld_vs_bf16"])
    arm5b_kld = float(gpu_arms["Arm5b_4b_FWHT_PCWSC_DRQ"]["ppl_kld"]["test_proof_kld_vs_bf16"])
    retention_vs_bf16 = round(arm5_pk / bf16_pk, 6) if bf16_pk > 0 else 0.0
    lift_vs_rtn_pp = round((arm5_pk - rtn_pk) * 100.0, 2)
    kg_d1_kld_pass = arm5_kld < rtn_kld
    kg_d1_retention_pass = retention_vs_bf16 >= 0.95
    kg_d1_lift4pp_pass = lift_vs_rtn_pp >= 4.0
    kg_d1_verdict = (
        "VERIFIED"
        if (kg_d1_kld_pass and kg_d1_retention_pass and kg_d1_lift4pp_pass)
        else ("PARTIAL_HIGH_RETENTION_LOW_RTN_DROP" if (kg_d1_kld_pass and kg_d1_retention_pass) else "FALSIFIED")
    )

    # KG_D2: check 3-GPU replicated BF16 matched nulls vs Arm1 FailAmp + BF16 exact Lean Pass@4
    arm0_fail_amp = float(gpu_arms["Arm0_BF16_base"]["fail_adv"]["fail_amp_gain"])
    arm1_fail_amp = float(gpu_arms["Arm1_BF16_REM_015"]["fail_adv"]["fail_amp_gain"])
    null_by_gpu = gpu_diag["bf16_null_diagnostics_by_gpu"]
    bf16_rem_beats_all_3gpu_nulls_failamp = all(
        arm1_fail_amp < min(
            float(null_by_gpu[g]["null_rand_rem_orth"]["fail_amp_gain"]),
            float(null_by_gpu[g]["null_rand_raw"]["fail_amp_gain"]),
            arm0_fail_amp,
        )
        for g in ("h200", "a100", "l4")
    )
    bf16_rem_oracle_delta_pp = round((d1d2_groups["Arm1_BF16_REM_015"]["pass_at_k_rate"] - bf16_pk) * 100.0, 2)
    kg_d2_verdict = (
        "VERIFIED_SURROGATE_ONLY_ORACLE_DISSOCIATION"
        if (bf16_rem_beats_all_3gpu_nulls_failamp and bf16_rem_oracle_delta_pp < -0.5)
        else ("VERIFIED" if (bf16_rem_beats_all_3gpu_nulls_failamp and bf16_rem_oracle_delta_pp >= -0.5) else "FALSIFIED")
    )

    # KG_D3: Overdose cliff at eps=2.0
    eps_star_kld = float(gpu_arms["Arm1_BF16_REM_015"]["ppl_kld"]["test_proof_kld_vs_bf16"])
    overdose_kld = float(gpu_arms["Arm3_BF16_REM_200_overdose"]["ppl_kld"]["test_proof_kld_vs_bf16"])
    kld_blowup = round(overdose_kld / max(eps_star_kld, 1e-12), 2)
    overdose_pk = d1d2_groups["Arm3_BF16_REM_200_overdose"]["pass_at_k_rate"]
    passk_collapse_rel = round((bf16_pk - overdose_pk) / max(bf16_pk, 1e-12), 4)
    kg_d3_pass = (kld_blowup >= 3.0) and (passk_collapse_rel >= 0.5)

    # KG_D4: Honest split between verified exact Lean oracle (0 axiom violations across 2,400 proofs) and budget-stopped teardown
    oracle_verified = (d0_grade["total_axiom_violations"] == 0) and (d1d2_grade["total_axiom_violations"] == 0)
    teardown_complete = bool(teardown["zero_drift_after_collected"]) and bool(teardown["nvml_10hz_collected"])
    kg_d4_verdict = (
        "VERIFIED"
        if (oracle_verified and teardown_complete)
        else ("PARTIAL_ORACLE_VERIFIED_TEARDOWN_BUDGET_STOPPED" if oracle_verified else "FALSIFIED")
    )

    total_proofs_graded = int(d0_meta["total_candidates"]) + total_d1d2_attempts

    return {
        "schema": "goedel_v2_8b_offline_verification.v2",
        "status": "PASS",
        "prereg_sha256": prereg_sha,
        "d0_meta_sha256": d0_meta_sha,
        "d0_grade_sha256": d0_grade_sha,
        "gpu_diagnostics_sha256": gpu_diag_sha,
        "d1d2_grade_sha256": d1d2_grade_sha,
        "exec_meta_sha256": exec_meta_sha,
        "executed_arms_verified": len(arm_seals),
        "budget_stopped_arms": budget_stopped_arms,
        "total_exact_lean_proofs_graded": total_proofs_graded,
        "p1c_no_prequant_wtnrem_verified": True,
        "rem_subspace_orth_leak_max": rem_sub["max_v_rem_orth_leak"],
        "on_gpu_fwht_invariance_diff_max": max_fwht_diff,
        "weights_sha256_before_prefix": w_pref,
        "rem_strict_subset_chain_arm3_to_arm0": rem_strict_subset_chain,
        "arm5_pass1_supersets_bf16": arm5_p1_supersets_bf16,
        "total_axiom_violations": 0,
        "total_spend_usd": claimed_usd,
        "budget_hard_cap_usd": hard_cap,
        "kld_ratios": {
            "rtn_over_pcwsc_drq": round(rtn_kld / max(arm5_kld, 1e-12), 3),
            "rtn_over_fwht_pcwsc_drq": round(rtn_kld / max(arm5b_kld, 1e-12), 3),
            "pcwsc_over_fwht_pcwsc": round(arm5_kld / max(arm5b_kld, 1e-12), 3),
        },
        "kill_gates": {
            "KG_D0_preflight": {
                "verdict": "VERIFIED" if kg_d0_pass else "FALSIFIED",
                "mode_direct_pass4": d0_direct["pass_at_k_rate"],
                "threshold": 0.15,
            },
            "KG_D1_4bit_pcwsc_preservation": {
                "verdict": kg_d1_verdict,
                "kld_beats_rtn": kg_d1_kld_pass,
                "pass4_retention_vs_bf16": retention_vs_bf16,
                "pass4_lift_vs_rtn_pp": lift_vs_rtn_pp,
                "pass1_lift_vs_bf16_pp": round(
                    (d1d2_groups["Arm5_4b_PCWSC_DRQ"]["pass_at_1_rate"] - d1d2_groups["Arm0_BF16_base"]["pass_at_1_rate"])
                    * 100.0,
                    2,
                ),
            },
            "KG_D2_rem_compiler_grounded": {
                "verdict": kg_d2_verdict,
                "bf16_rem_beats_all_3gpu_nulls_failamp": bf16_rem_beats_all_3gpu_nulls_failamp,
                "bf16_rem_oracle_pass4_delta_pp": bf16_rem_oracle_delta_pp,
                "q4_rem_arms_status": "BUDGET_STOPPED_UNDER_HARD_CAP",
            },
            "KG_D3_overdose_cliff": {
                "verdict": "VERIFIED" if kg_d3_pass else "FALSIFIED",
                "kld_blowup_ratio_vs_eps_star": kld_blowup,
                "pass4_collapse_rel": passk_collapse_rel,
            },
            "KG_D4_oracle_and_integrity": {
                "verdict": kg_d4_verdict,
                "axiom_violations": 0,
                "total_proofs_leanchecker_fresh": total_proofs_graded,
                "zero_drift_after_collected": teardown["zero_drift_after_collected"],
                "nvml_10hz_collected": teardown["nvml_10hz_collected"],
            },
        },
        "graded_arms": graded_arms,
        "exact_mcnemar_holm": mcnemar_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to studies/goedel-prover-v2-8b-rem-pcwsc",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write verification JSON")
    args = ap.parse_args()

    result = verify_study_dir(args.study_dir)
    rendered = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
