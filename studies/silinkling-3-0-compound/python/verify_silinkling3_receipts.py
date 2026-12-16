#!/usr/bin/env python3
"""Independent zero-dependency verifier for the SilInkling-3.0 compound study.

Audits the locked preregistration, all five sealed GPU stage receipts, the
fail-closed NO-GO gate verdict receipt, exact rational ratios against matched
nulls, per-prompt item accounting, and pure-Python Schmitt-PAC dwell/chatter
invariants. Uses only the Python standard library so CI executes cleanly under
-I -B, -I -O -B, and -I -B -W error without PyTorch or network access.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict), f"Expected JSON object in {path.name}")
    return data


def _verify_20p_arm_items(summary: dict[str, Any], arm_name: str) -> dict[str, Any]:
    items = summary.get("items")
    _require(isinstance(items, list) and len(items) == 20, f"{arm_name}: expected 20 items")
    ids = [str(it["id"]) for it in items]
    _require(len(set(ids)) == 20, f"{arm_name}: duplicate prompt IDs")

    clean_items = [it for it in items if it.get("group") == "clean"]
    trap_items = [it for it in items if it.get("group") == "loop_trap"]
    _require(len(clean_items) == 4 and len(trap_items) == 16, f"{arm_name}: expected 4 clean + 16 trap items")

    n_correct = sum(1 for it in items if bool(it["correct"]))
    clean_correct = sum(1 for it in clean_items if bool(it["correct"]))
    trap_correct = sum(1 for it in trap_items if bool(it["correct"]))
    n_stalled = sum(1 for it in items if bool(it["stalled"]))
    trap_stalled = sum(1 for it in trap_items if bool(it["stalled"]))
    n_cutoffs = sum(1 for it in items if bool(it["controller_triggered"]))
    clean_false_cutoffs = sum(1 for it in clean_items if bool(it["controller_triggered"]))
    total_tokens = sum(int(it["n_tokens"]) for it in items)
    total_thinking = sum(int(it["n_thinking_tokens"]) for it in items)
    total_dwell_viol = sum(int(it["dwell_violations"]) for it in items)

    _require(int(summary["n_prompts"]) == 20, f"{arm_name}: n_prompts mismatch")
    _require(int(summary["n_correct"]) == n_correct, f"{arm_name}: n_correct sum mismatch")
    _require(int(summary["clean_correct"]) == clean_correct, f"{arm_name}: clean_correct sum mismatch")
    _require(int(summary["trap_correct"]) == trap_correct, f"{arm_name}: trap_correct sum mismatch")
    _require(int(summary["n_stalled"]) == n_stalled, f"{arm_name}: n_stalled sum mismatch")
    _require(int(summary["trap_stalled"]) == trap_stalled, f"{arm_name}: trap_stalled sum mismatch")
    _require(int(summary["n_controller_cutoffs"]) == n_cutoffs, f"{arm_name}: n_controller_cutoffs sum mismatch")
    _require(int(summary["clean_false_cutoffs"]) == clean_false_cutoffs, f"{arm_name}: clean_false_cutoffs mismatch")
    _require(int(summary["total_gen_tokens"]) == total_tokens, f"{arm_name}: total_gen_tokens sum mismatch")
    _require(int(summary["total_thinking_tokens"]) == total_thinking, f"{arm_name}: total_thinking_tokens mismatch")
    _require(int(summary["total_dwell_violations"]) == total_dwell_viol, f"{arm_name}: total_dwell_violations mismatch")

    shadow_latched = [str(it["id"]) for it in items if bool(it.get("shadow_latched_cutoff"))]
    stalled_ids = [str(it["id"]) for it in items if bool(it["stalled"])]
    cutoff_ids = [str(it["id"]) for it in items if bool(it["controller_triggered"])]
    failed_ids = [str(it["id"]) for it in items if not bool(it["correct"])]
    return {
        "n_correct": n_correct,
        "clean_correct": clean_correct,
        "trap_correct": trap_correct,
        "n_stalled": n_stalled,
        "n_controller_cutoffs": n_cutoffs,
        "clean_false_cutoffs": clean_false_cutoffs,
        "total_gen_tokens": total_tokens,
        "total_dwell_violations": total_dwell_viol,
        "shadow_latched_ids": shadow_latched,
        "stalled_ids": stalled_ids,
        "cutoff_ids": cutoff_ids,
        "failed_ids": failed_ids,
    }


def recompute_fail_closed_gates(
    s0: dict[str, Any],
    s1: dict[str, Any],
    a1: dict[str, Any],
    a2: dict[str, Any],
    a3: dict[str, Any],
    *,
    max_wt2_kld: float = 0.010,
) -> dict[str, Any]:
    """Independent zero-shared-code re-derivation of Gate A and Gate B."""
    eps_tag = str(s1["eps_star_tag"])
    eps_star = float(s1["eps_star"])
    rem_row = s1["sweep_arms"][eps_tag]
    null_orth = s1["matched_48tensor_null_arms"]["null_rand_rem_orth"]

    v2_dream = float(s0["v2_dream_adv"]["dream_amp_l23_over_l0"])
    rem_dream = float(rem_row["dream_adv"]["dream_amp_l23_over_l0"])
    null_dream = float(null_orth["dream_adv"]["dream_amp_l23_over_l0"])

    rem_kld = float(rem_row["kld_ppl"]["wt2_kld"])
    v2_concise = int(s0["v2_concise_12"]["n_correct"])
    rem_concise = int(rem_row["concise_12"]["n_correct"])
    v2_trap8 = int(s0["v2_trap8_256"]["n_correct"])
    rem_trap8 = int(rem_row["trap8_256"]["n_correct"])
    null_trap8 = int(null_orth["trap8_256"]["n_correct"])

    v2_s = a1["summary"]
    spac_s = a2["summary"]
    rem_s = a3["summary"]

    ga_kld_ok = rem_kld <= max_wt2_kld
    ga_clean_ok = rem_concise >= v2_concise and int(rem_s["clean_correct"]) >= int(v2_s["clean_correct"])
    ga_total_non_reg = int(rem_s["n_correct"]) >= int(v2_s["n_correct"])
    beats_trap8 = rem_trap8 > v2_trap8 and rem_trap8 > null_trap8
    beats_dream = rem_dream < v2_dream and rem_dream < null_dream
    beats_20p_acc = int(rem_s["n_correct"]) > int(v2_s["n_correct"])
    beats_20p_stalls = int(rem_s["n_stalled"]) < int(v2_s["n_stalled"])
    ga_beats_parent_and_null = bool(beats_trap8 or beats_dream or beats_20p_acc or beats_20p_stalls)
    gate_a_keep_loop_rem = bool(ga_kld_ok and ga_clean_ok and ga_total_non_reg and ga_beats_parent_and_null)

    if gate_a_keep_loop_rem:
        selected_arm = "v3_loop_rem_with_opt_in_schmitt_pac"
        sel_20p = rem_s
        sel_concise = rem_concise
        sel_trap8 = rem_trap8
        sel_kld = rem_kld
        shipped_eps = eps_star
    else:
        selected_arm = "v2_plus_schmitt_pac_only"
        sel_20p = spac_s
        sel_concise = v2_concise
        sel_trap8 = v2_trap8
        sel_kld = 0.0
        shipped_eps = 0.0

    gb_clean_ok = (
        int(sel_20p["clean_correct"]) >= int(v2_s["clean_correct"])
        and sel_concise >= v2_concise
        and int(sel_20p["clean_false_cutoffs"]) == 0
        and int(sel_20p["total_dwell_violations"]) == 0
    )
    gb_total_ok = int(sel_20p["n_correct"]) >= int(v2_s["n_correct"])
    gb_kld_ok = sel_kld <= max_wt2_kld
    gb_measurable_gain = bool(
        int(sel_20p["n_stalled"]) < int(v2_s["n_stalled"])
        or int(sel_20p["n_correct"]) > int(v2_s["n_correct"])
        or sel_trap8 > v2_trap8
        or (
            int(sel_20p["n_correct"]) >= int(v2_s["n_correct"])
            and int(sel_20p["total_gen_tokens"]) < int(v2_s["total_gen_tokens"])
        )
    )
    gate_b_ship_go = bool(gb_clean_ok and gb_total_ok and gb_kld_ok and gb_measurable_gain)
    return {
        "gate_a_keep_loop_rem": gate_a_keep_loop_rem,
        "gate_b_ship_go": gate_b_ship_go,
        "selected_arm": selected_arm,
        "shipped_eps": shipped_eps,
        "ga_kld_ok": ga_kld_ok,
        "ga_clean_ok": ga_clean_ok,
        "ga_total_non_reg": ga_total_non_reg,
        "ga_beats_parent_and_null": ga_beats_parent_and_null,
        "gb_clean_ok": gb_clean_ok,
        "gb_total_ok": gb_total_ok,
        "gb_kld_ok": gb_kld_ok,
        "gb_measurable_gain": gb_measurable_gain,
    }


def verify_schmitt_dwell_theorem(cfg: dict[str, Any]) -> dict[str, Any]:
    theta_low = Fraction(str(cfg["theta_low"]))
    theta_high = Fraction(str(cfg["theta_high"]))
    delta_max = Fraction(str(cfg["delta_max"]))
    ema_alpha = Fraction(str(cfg["ema_alpha"]))
    r = int(cfg["r"])
    dwell_required = int(cfg["dwell_required"])
    min_chunks = int(cfg["min_chunks"])

    _require(Fraction(0) < theta_low < theta_high < Fraction(1), "Invalid Schmitt thresholds")
    _require(Fraction(0) < delta_max <= Fraction(1), "Invalid delta_max")
    _require(Fraction(0) < ema_alpha <= Fraction(1), "Invalid ema_alpha")
    _require(r >= 2, "PAC ratio r must be >= 2")
    _require(dwell_required >= 1, "dwell_required must be >= 1")
    _require(min_chunks >= 0, "min_chunks must be >= 0")

    gap = theta_high - theta_low
    d_min = math.ceil(gap / delta_max)
    _require(d_min == 2, f"Expected exact D_min=2 for default config, got {d_min}")
    # Exhaustive exact-rational worst-case ascent from theta_low with step cap delta_max
    s = theta_low
    steps = 0
    while s < theta_high:
        s = s + delta_max
        steps += 1
    _require(steps == d_min, f"Worst-case rational ascent steps {steps} != D_min {d_min}")
    return {
        "theta_low": str(theta_low),
        "theta_high": str(theta_high),
        "delta_max": str(delta_max),
        "exact_gap": str(gap),
        "d_min_exact": d_min,
        "dwell_required": dwell_required,
        "min_chunks": min_chunks,
    }


def verify_study_dir(study_dir: Path) -> dict[str, Any]:
    prereg_path = study_dir / "preregistration.json"
    rdir = study_dir / "receipts"
    _require(prereg_path.is_file(), "Missing preregistration.json")

    prereg = _load_json(prereg_path)
    prereg_sha = _sha256_file(prereg_path)
    expected_prereg_sha = "40167d01368e842eb993270e4b50f7fb4ddb458c8d55d76e1ef18330828ae869"
    _require(prereg_sha == expected_prereg_sha, f"preregistration SHA mismatch: {prereg_sha}")

    # Load all five stage receipts + sealed verdict receipt
    receipt_names = [
        "stage0_v2_baseline.json",
        "stage1_loop_rem_sweep.json",
        "stage2_arm_v2_baseline.json",
        "stage2_arm_v2_schmitt_pac.json",
        "stage2_arm_v2_loop_rem.json",
        "silinkling3_nogo_verdict.json",
    ]
    loaded: dict[str, dict[str, Any]] = {}
    receipt_shas: dict[str, str] = {}
    for fn in receipt_names:
        p = rdir / fn
        _require(p.is_file(), f"Missing receipt {fn}")
        loaded[fn] = _load_json(p)
        receipt_shas[fn] = _sha256_file(p)
        _require(
            loaded[fn].get("preregistration_sha256") == prereg_sha,
            f"{fn}: preregistration_sha256 mismatch",
        )

    s0 = loaded["stage0_v2_baseline.json"]
    s1 = loaded["stage1_loop_rem_sweep.json"]
    a1 = loaded["stage2_arm_v2_baseline.json"]
    a2 = loaded["stage2_arm_v2_schmitt_pac.json"]
    a3 = loaded["stage2_arm_v2_loop_rem.json"]
    verdict = loaded["silinkling3_nogo_verdict.json"]

    # Cross-check verdict input SHA hashes against actual files on disk
    recorded_shas = verdict.get("input_receipt_sha256")
    _require(isinstance(recorded_shas, dict) and len(recorded_shas) == 5, "verdict input_receipt_sha256 missing")
    for fn, exp_sha in recorded_shas.items():
        _require(receipt_shas.get(fn) == exp_sha, f"verdict SHA mismatch for {fn}")

    # Verify Stage 0 parent ancestry & conservation hashes
    _require(s0["parent_model_id"] == "ahrazzle/SilInkling-2-Mini-FormA", "Unexpected parent_model_id")
    _require(
        s0["parent_model_revision"] == "5c3f5a3cbcacfecc98e491e77d762a510f211bb8",
        "Unexpected parent_model_revision",
    )
    _require(int(s0["syndrome_rows_init"]) > 0, "Stage 0 syndrome_rows_init must be positive")
    _require(len(str(s0["router_sha256_before"])) == 64, "Invalid router_sha256_before")
    _require(len(str(s0["packed_weights_sha256_before"])) == 64, "Invalid packed_weights_sha256_before")
    _require(len(str(s0["loop_controllers_sha256_before"])) == 64, "Invalid loop_controllers_sha256_before")

    # Verify Stage 1 sweep and exact rational null separation ratios
    _require(set(s1["sweep_arms"].keys()) == {"eps_0p25", "eps_0p5", "eps_0p75"}, "Unexpected sweep arms")
    _require(s1["eps_star_tag"] == "eps_0p75" and float(s1["eps_star"]) == 0.75, "Unexpected eps_star")
    rem_row = s1["sweep_arms"]["eps_0p75"]
    null_orth = s1["matched_48tensor_null_arms"]["null_rand_rem_orth"]
    null_raw = s1["matched_48tensor_null_arms"]["null_rand_raw"]

    v2_dream_q = Fraction(str(s0["v2_dream_adv"]["dream_amp_l23_over_l0"]))
    rem_dream_q = Fraction(str(rem_row["dream_adv"]["dream_amp_l23_over_l0"]))
    null_dream_q = Fraction(str(null_orth["dream_adv"]["dream_amp_l23_over_l0"]))
    rem_dream_red = (v2_dream_q - rem_dream_q) / v2_dream_q
    null_dream_red = (v2_dream_q - null_dream_q) / v2_dream_q
    dream_ratio = float(rem_dream_red / null_dream_red)
    _require(rem_dream_red > Fraction(0) and dream_ratio > 9.0, f"Unexpected DreamRed ratio: {dream_ratio}")

    v2_adv_q = Fraction(str(s0["v2_dream_adv"]["adv_amp_l23_over_delta"]))
    rem_adv_q = Fraction(str(rem_row["dream_adv"]["adv_amp_l23_over_delta"]))
    null_adv_q = Fraction(str(null_orth["dream_adv"]["adv_amp_l23_over_delta"]))
    rem_adv_red = (v2_adv_q - rem_adv_q) / v2_adv_q
    null_adv_red = (v2_adv_q - null_adv_q) / v2_adv_q
    adv_ratio = float(rem_adv_red / null_adv_red)
    _require(rem_adv_red > Fraction(0) and adv_ratio > 5.0, f"Unexpected AdvAmp ratio: {adv_ratio}")
    _require(float(rem_row["kld_ppl"]["wt2_kld"]) <= 0.010, "Stage 1 WT2 KLD exceeded 0.010")
    _require(float(null_raw["kld_ppl"]["wt2_kld"]) > float(rem_row["kld_ppl"]["wt2_kld"]), "Expected raw null KLD > REM")

    # Verify Stage 2 Arms 1, 2, 3 item-level accounting
    arm1_audit = _verify_20p_arm_items(a1["summary"], "v2_baseline")
    arm2_audit = _verify_20p_arm_items(a2["summary"], "v2_schmitt_pac")
    arm3_audit = _verify_20p_arm_items(a3["summary"], "v2_loop_rem")

    _require(arm1_audit["n_correct"] == 20 and arm1_audit["n_stalled"] == 0, "Expected v2_baseline 20/20, 0 stalls")
    _require(arm2_audit["n_correct"] == 18 and arm2_audit["clean_false_cutoffs"] == 0, "Expected v2_schmitt_pac 18/20")
    _require(arm2_audit["cutoff_ids"] == ["p04", "p12"], f"Unexpected v2_schmitt_pac cutoffs: {arm2_audit['cutoff_ids']}")
    _require(arm2_audit["failed_ids"] == ["p04", "p12"], f"Unexpected v2_schmitt_pac failures: {arm2_audit['failed_ids']}")
    _require(arm3_audit["n_correct"] == 19 and arm3_audit["n_stalled"] == 1, "Expected v2_loop_rem 19/20, 1 stall")
    _require(arm3_audit["stalled_ids"] == ["p12"], f"Unexpected v2_loop_rem stalled_ids: {arm3_audit['stalled_ids']}")
    _require(arm3_audit["failed_ids"] == ["p12"], f"Unexpected v2_loop_rem failed_ids: {arm3_audit['failed_ids']}")
    _require(
        arm3_audit["shadow_latched_ids"] == arm3_audit["stalled_ids"],
        "Expected exact 1/1 Schmitt-PAC shadow precision and recall on v2_loop_rem",
    )

    # Verify Arm 3 candidate delta SHA matches expected 48-tensor BF16 delta
    expected_delta_sha = "46dbca20b828bbaa55b3f5066901951b46d5e5e3f8db65e10562b5b58f4a51cc"
    _require(a3.get("delta_sha256") == expected_delta_sha, "Arm 3 delta_sha256 mismatch")
    _require(verdict.get("candidate_delta_sha256") == expected_delta_sha, "Verdict delta_sha256 mismatch")

    # Independent re-derivation of fail-closed Gate A and Gate B
    gates = recompute_fail_closed_gates(s0, s1, a1, a2, a3, max_wt2_kld=0.010)
    _require(gates["gate_a_keep_loop_rem"] is False, "Gate A must reject 19/20 regression")
    _require(gates["gate_b_ship_go"] is False, "Gate B must return NO-GO")
    _require(
        verdict["release_gates"]["gate_a_keep_loop_rem"] == gates["gate_a_keep_loop_rem"]
        and verdict["release_gates"]["gate_b_ship_go"] == gates["gate_b_ship_go"]
        and verdict["final_ship_verdict"] == "NO-GO"
        and verdict["hf_publish_action"] == "HELD_FAIL_CLOSED",
        "Verdict receipt disagrees with recomputed fail-closed gates",
    )

    # Verify exact rational Schmitt-PAC dwell theorem from preregistered config
    dwell_audit = verify_schmitt_dwell_theorem(prereg["interventions"]["schmitt_pac_runtime"])

    return {
        "status": "VERIFIED_FAIL_CLOSED_NOGO",
        "preregistration_sha256": prereg_sha,
        "parent_model": f"{s0['parent_model_id']}@{s0['parent_model_revision'][:10]}",
        "stage1_loop_rem_eps_0p75": {
            "wt2_kld": float(rem_row["kld_ppl"]["wt2_kld"]),
            "dream_red_pct": round(float(rem_dream_red * 100), 4),
            "dream_red_vs_null_orth_ratio": round(dream_ratio, 3),
            "adv_amp_red_pct": round(float(rem_adv_red * 100), 4),
            "adv_amp_red_vs_null_orth_ratio": round(adv_ratio, 3),
            "concise_12": f"{rem_row['concise_12']['n_correct']}/12",
            "trap8_256": f"{rem_row['trap8_256']['n_correct']}/8",
            "null_orth_trap8_256": f"{null_orth['trap8_256']['n_correct']}/8",
        },
        "stage2_20p_arms": {
            "v2_baseline": arm1_audit,
            "v2_schmitt_pac": arm2_audit,
            "v2_loop_rem": arm3_audit,
        },
        "schmitt_dwell_theorem": dwell_audit,
        "recomputed_gates": gates,
        "final_ship_verdict": verdict["final_ship_verdict"],
    }


def main() -> int:
    study_dir = Path(__file__).resolve().parent.parent
    report = verify_study_dir(study_dir)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
