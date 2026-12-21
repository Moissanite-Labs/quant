#!/usr/bin/env python3
"""Independent zero-dependency stdlib verifier for SiliNanbeige-4.3-3B-v2 study receipts.

Audits the recorded NVIDIA L4 verification receipt and execution metadata without
sharing any evaluation code with the build pipeline:
  1. Recomputes every v1 -> v2 delta, null margin, and fail-closed release gate
     directly from raw benchmark fields.
  2. Verifies zero-double-quantisation Route B selection, zero WT-NREM double-counting,
     cold subprocess reload parity (<= 1e-4), and 154 SymInt4Linear + 88 REMInputProjector counts.
  3. Independently executes a reference Schmitt hysteresis state machine on the
     17-step oscillating stress sequence (verifying 16 -> 1 flips, 93.75% reduction).
  4. Executes 9 single-gate kill mutants proving fail-closed gate sensitivity.
  5. Audits all study Python sources for clean compilation and zero bare `assert` statements.
"""

from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path
from typing import Any


STUDY_DIR = Path(__file__).resolve().parent.parent
RECEIPT_PATH = STUDY_DIR / "receipts" / "evaluation_receipt.json"
META_PATH = STUDY_DIR / "receipts" / "hf_job_execution_metadata.json"
PYTHON_DIR = STUDY_DIR / "python"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def approx_eq(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(float(a) - float(b)) <= tol


def independent_schmitt_sm(
    scores: list[float], theta_high: float, theta_low: float, dwell_min: int
) -> tuple[list[int], int]:
    """Zero-shared-code reference Schmitt hysteresis automaton."""
    state = 0
    dwell = 0
    flips = 0
    states: list[int] = []
    for s in scores:
        if state == 0:
            if s >= theta_high:
                state = 1
                dwell = 1
                flips += 1
        else:
            if dwell < dwell_min:
                dwell += 1
            elif s <= theta_low:
                state = 0
                dwell = 0
                flips += 1
            else:
                dwell += 1
        states.append(state)
    return states, flips


def independent_gate_eval(rec: dict[str, Any]) -> dict[str, Any]:
    """Recompute all fail-closed release gates strictly from raw benchmark numbers."""
    b = rec["benchmarks"]
    bf16 = b["bf16_teacher"]
    v1 = b["v1_parent_live"]
    cold = b["cold_reload_verified"]
    null_b = b["route_b_null_pre_schmitt"]
    in_mem = b["winning_v2_in_memory_with_schmitt"]
    pre_b = b["route_b_rem_pre_schmitt"]

    wt2_kld_delta = float(cold["wt2"]["kld_vs_bf16"]) - float(v1["wt2"]["kld_vs_bf16"])
    c4_kld_delta = float(cold["c4"]["kld_vs_bf16"]) - float(v1["c4"]["kld_vs_bf16"])

    v1_dream = float(v1["dream_adv"]["dream_amplification_norm"])
    v2_dream = float(cold["dream_adv"]["dream_amplification_norm"])
    null_dream = float(null_b["dream_adv"]["dream_amplification_norm"])
    dream_red_pct = (1.0 - v2_dream / v1_dream) * 100.0
    null_dream_red_pct = (1.0 - null_dream / v1_dream) * 100.0

    v1_adv_post = float(v1["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
    v2_adv_post = float(cold["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
    null_adv_post = float(null_b["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
    adv_post_red_pct = (1.0 - v2_adv_post / v1_adv_post) * 100.0
    null_adv_post_red_pct = (1.0 - null_adv_post / v1_adv_post) * 100.0

    v1_adv_gain = float(v1["dream_adv"]["adv_pert_gain_l2_over_input"])
    v2_adv_gain = float(cold["dream_adv"]["adv_pert_gain_l2_over_input"])
    adv_gain_red_pct = (1.0 - v2_adv_gain / v1_adv_gain) * 100.0

    bf16_adv_pre = float(bf16["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
    v2_adv_pre = float(cold["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
    adv_pre_red_vs_bf16_pct = (1.0 - v2_adv_pre / bf16_adv_pre) * 100.0

    ss = cold["schmitt_suite"]
    clean_fpr_zero = (
        int(ss["held_out_clean_prompts"]["n_latched"]) == 0
        and int(cold["wt2"]["schmitt_latched_chunks"]) == 0
        and int(cold["c4"]["schmitt_latched_chunks"]) == 0
        and int(cold["prompts_triton"]["schmitt_latched_prompts"]) == 0
    )
    chatter_ok = (
        float(ss["chattering_stress_test"]["flip_reduction_pct"]) >= 50.0
        and bool(ss["chattering_stress_test"]["schmitt_latched_all_steps"])
    )
    ood_ok = float(ss["combined_ood_adv_latch"]["latch_rate"]) >= 0.75

    wt2_drift = abs(float(in_mem["wt2"]["kld_vs_bf16"]) - float(pre_b["wt2"]["kld_vs_bf16"]))
    c4_drift = abs(float(in_mem["c4"]["kld_vs_bf16"]) - float(pre_b["c4"]["kld_vs_bf16"]))

    cold_deltas = [
        abs(float(cold["wt2"]["ppl"]) - float(in_mem["wt2"]["ppl"])),
        abs(float(cold["wt2"]["kld_vs_bf16"]) - float(in_mem["wt2"]["kld_vs_bf16"])),
        abs(float(cold["c4"]["ppl"]) - float(in_mem["c4"]["ppl"])),
        abs(float(cold["c4"]["kld_vs_bf16"]) - float(in_mem["c4"]["kld_vs_bf16"])),
        abs(
            float(cold["dream_adv"]["dream_amplification_norm"])
            - float(in_mem["dream_adv"]["dream_amplification_norm"])
        ),
        abs(
            float(cold["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
            - float(in_mem["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
        ),
        abs(
            float(cold["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
            - float(in_mem["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
        ),
    ]
    cold_parity_ok = max(cold_deltas) <= 1e-4 and (
        int(cold["prompts_triton"]["n_correct"]) == int(in_mem["prompts"]["n_correct"])
    )

    gates = {
        "kld_pass": (wt2_kld_delta <= 0.010) and (c4_kld_delta <= 0.010),
        "dream_red_ge_5pct": dream_red_pct >= 5.0,
        "dream_beats_null": v2_dream < null_dream,
        "adv_post_pass": v2_adv_post <= v1_adv_post + 1e-4,
        "adv_pre_below_bf16": v2_adv_pre <= bf16_adv_pre + 1e-4,
        "schmitt_clean_fpr_zero": clean_fpr_zero,
        "schmitt_chatter_pass": chatter_ok,
        "schmitt_ood_latch_pass": ood_ok,
        "schmitt_zero_drift": (wt2_drift <= 1e-6) and (c4_drift <= 1e-6),
        "cold_parity_pass": cold_parity_ok,
        "load_and_infer_smoke_pass": bool(cold["load_and_infer_smoke"]["pass"]),
    }
    gates["all_pass"] = all(gates.values())
    return {
        "gates": gates,
        "metrics": {
            "wt2_kld_delta_vs_v1": round(wt2_kld_delta, 6),
            "c4_kld_delta_vs_v1": round(c4_kld_delta, 6),
            "dream_amp_reduction_pct": round(dream_red_pct, 4),
            "null_dream_amp_reduction_pct": round(null_dream_red_pct, 4),
            "adv_post_reduction_pct": round(adv_post_red_pct, 4),
            "null_adv_post_reduction_pct": round(null_adv_post_red_pct, 4),
            "adv_gain_reduction_pct": round(adv_gain_red_pct, 4),
            "adv_pre_reduction_vs_bf16_pct": round(adv_pre_red_vs_bf16_pct, 4),
            "cold_max_float_abs_diff": round(max(cold_deltas), 8),
        },
    }


def run_kill_mutants(base_rec: dict[str, Any]) -> int:
    """Apply 9 single-gate corruptions and prove every mutant fails `all_pass`."""
    mutations: list[tuple[str, Any]] = []

    def add_mut(name: str, fn: Any) -> None:
        mutations.append((name, fn))

    add_mut("wt2_kld_over_budget", lambda r: r["benchmarks"]["cold_reload_verified"]["wt2"].__setitem__("kld_vs_bf16", 0.25))
    add_mut("dream_red_below_5pct", lambda r: r["benchmarks"]["cold_reload_verified"]["dream_adv"].__setitem__("dream_amplification_norm", 0.57))
    add_mut("null_beats_rem", lambda r: r["benchmarks"]["route_b_null_pre_schmitt"]["dream_adv"].__setitem__("dream_amplification_norm", 0.50))
    add_mut("adv_post_regressed", lambda r: r["benchmarks"]["cold_reload_verified"]["dream_adv"].__setitem__("adv_pert_l2_over_l1_postnorm", 4.10))
    add_mut("adv_pre_above_bf16", lambda r: r["benchmarks"]["cold_reload_verified"]["dream_adv"].__setitem__("adv_pert_l2_over_l1_prenorm", 0.40))
    add_mut("clean_fpr_nonzero", lambda r: r["benchmarks"]["cold_reload_verified"]["schmitt_suite"]["held_out_clean_prompts"].__setitem__("n_latched", 1))
    add_mut("chatter_below_50pct", lambda r: r["benchmarks"]["cold_reload_verified"]["schmitt_suite"]["chattering_stress_test"].__setitem__("flip_reduction_pct", 25.0))
    add_mut("ood_latch_below_75pct", lambda r: r["benchmarks"]["cold_reload_verified"]["schmitt_suite"]["combined_ood_adv_latch"].__setitem__("latch_rate", 0.50))
    add_mut("cold_parity_broken", lambda r: r["benchmarks"]["cold_reload_verified"]["wt2"].__setitem__("ppl", 31.25))

    killed = 0
    for name, fn in mutations:
        mut = copy.deepcopy(base_rec)
        fn(mut)
        res = independent_gate_eval(mut)
        require(not res["gates"]["all_pass"], f"Mutant survived fail-closed gate check: {name}")
        killed += 1
    return killed


def audit_python_sources() -> int:
    py_files = sorted(PYTHON_DIR.glob("*.py"))
    require(len(py_files) == 7, f"Expected 7 python files in {PYTHON_DIR}, found {len(py_files)}")
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        compile(src, str(p), "exec")
        tree = ast.parse(src, filename=str(p))
        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        require(len(bare_asserts) == 0, f"Bare assert found in {p.name} at lines {bare_asserts}")
    return len(py_files)


def main() -> None:
    rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    # 1. Ancestry and structural invariants
    anc = rec["ancestry"]
    require(anc["selected_route"] == "route_b_frozen_v1_factorized_rem", "Unexpected selected_route")
    require(anc["wt_nrem_pre_quant_used"] is False, "WT-NREM must be disabled (prior falsification)")
    require(anc["v1_parent_model"] == meta["v1_parent_repo"], "v1 parent mismatch")
    require(anc["v1_parent_revision"] == meta["v1_parent_revision"], "v1 parent revision mismatch")
    require(
        rec["export_meta"]["model_safetensors_sha256"] == meta["model_safetensors_sha256"],
        "model.safetensors SHA-256 mismatch between receipt and execution metadata",
    )
    require(
        int(rec["export_meta"]["model_safetensors_bytes"]) == int(meta["model_safetensors_bytes"]),
        "model.safetensors byte size mismatch",
    )

    cold = rec["benchmarks"]["cold_reload_verified"]
    require(int(cold["packed_linears_verified"]) == 154, "Expected 154 packed SymInt4Linear modules")
    require(int(cold["rem_projectors_verified"]) == 88, "Expected 88 REMInputProjector modules")
    require(int(cold["rem_projectors_bytes"]) == 64880640, "Unexpected REM projector byte count")

    # 2. Independent recomputation of gates & cross-check against stored receipt
    recomp = independent_gate_eval(rec)
    require(recomp["gates"]["all_pass"], f"Independent release gates FAILED: {recomp}")
    stored_g = rec["release_gates"]
    require(stored_g["all_pass"] is True, "Stored release_gates.all_pass is not True")
    require(
        approx_eq(recomp["metrics"]["wt2_kld_delta_vs_v1"], stored_g["wt2_kld_delta_vs_v1"], 1e-6),
        "WT2 KLD delta mismatch",
    )
    require(
        approx_eq(recomp["metrics"]["c4_kld_delta_vs_v1"], stored_g["c4_kld_delta_vs_v1"], 1e-6),
        "C4 KLD delta mismatch",
    )
    require(
        approx_eq(recomp["metrics"]["dream_amp_reduction_pct"], stored_g["dream_amp_reduction_pct_vs_v1"], 1e-3),
        "DreamAmp reduction mismatch",
    )
    require(
        approx_eq(recomp["metrics"]["adv_post_reduction_pct"], stored_g["adv_postnorm_reduction_pct_vs_v1"], 1e-3),
        "AdvPost reduction mismatch",
    )
    require(
        approx_eq(recomp["metrics"]["adv_gain_reduction_pct"], stored_g["adv_gain_reduction_pct_vs_v1"], 1e-3),
        "AdvGain reduction mismatch",
    )

    # 3. Independent Schmitt chattering state-machine verification
    scfg = rec["schmitt_guard_config"]
    th = float(scfg["theta_high"])
    tl = float(scfg["theta_low"])
    dwell = int(scfg["dwell_min"])
    tau = 0.5 * (th + tl)
    osc = [th + 0.15] + [tau + 0.08 if i % 2 == 0 else tau - 0.08 for i in range(16)]
    states, sch_flips = independent_schmitt_sm(osc, th, tl, dwell)
    single_states = [1 if x >= tau else 0 for x in osc]
    prev_s = 0
    single_flips = 0
    for st in single_states:
        if st != prev_s:
            single_flips += 1
        prev_s = st
    flip_red = round((1.0 - sch_flips / float(single_flips)) * 100.0, 2)
    require(all(s == 1 for s in states), "Schmitt failed to stay latched across oscillation band")
    require(sch_flips == 1 and single_flips == 16 and approx_eq(flip_red, 93.75, 1e-6), "Chatter test mismatch")

    # 4. Budget & job execution arithmetic audit
    sum_run_secs = sum(int(j["running_secs"]) for j in meta["jobs"])
    calc_usd = round(sum_run_secs / 3600.0 * float(meta["hourly_rate_usd"]), 4)
    require(sum_run_secs == int(meta["total_billed_running_secs"]), "Job running_secs sum mismatch")
    require(approx_eq(calc_usd, float(meta["total_billed_usd"]), 1e-4), "Job total USD arithmetic mismatch")
    require(calc_usd <= float(meta["budget_cap_usd"]), f"Budget cap exceeded: {calc_usd}")

    # 5. Kill mutants + Python source AST/compile audit
    mutants_killed = run_kill_mutants(rec)
    py_audited = audit_python_sources()

    # 6. Verify NVML disclaimer is present verbatim on all NVML records
    expected_prefix = (
        "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
        "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
    )
    for tel in (
        rec["nvml_build_pipeline_telemetry"],
        cold["nvml_eval_suite_telemetry"],
        cold["decode_benchmark_triton_3x128"]["nvml_telemetry"],
    ):
        require(tel.get("nvml_available") is True, "Missing NVML availability")
        require(
            str(tel.get("nvml_methodology_disclaimer", "")).startswith(expected_prefix),
            "Missing verbatim NVML methodology disclaimer",
        )

    out = {
        "status": "PASS",
        "artifact_repo": meta["artifact_repo"],
        "live_commit_sha": meta["live_commit_sha"],
        "selected_route": anc["selected_route"],
        "metrics": recomp["metrics"],
        "schmitt_reference_chatter_flip_reduction_pct": flip_red,
        "mutants_killed": f"{mutants_killed}/9",
        "python_files_audited": py_audited,
        "total_billed_running_secs": sum_run_secs,
        "total_billed_usd": calc_usd,
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
