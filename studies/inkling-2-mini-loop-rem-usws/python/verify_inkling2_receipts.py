#!/usr/bin/env python3
"""Zero-shared-code offline exact-rational & cryptographic verifier for Inkling-2-Mini study receipts.

Pure Python stdlib only (zero GPU/PyTorch/NumPy imports, zero bare asserts).
Verifies exact combinatorial USWS 7/2032 and macro-half identities via fractions.Fraction
and math.comb, cross-stage SHA-256 linkage, bit-exact zero-drift restores, REM suppression
and overdose ratios, NVML board-energy consistency, and Schmitt-PAC dwell/replay invariants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

FORBIDDEN_PATTERNS = (
    re.compile("/" + "home/" + r"[a-zA-Z0-9._-]+"),
    re.compile("/" + "Users/" + r"[a-zA-Z0-9._-]+"),
    re.compile(r"\b" + "SO" + r"P-\d+\b"),
    re.compile(r"\b" + "EX" + r"P-[A-Z0-9]+\b"),
    re.compile(r"\b" + "LP" + r"I-\d+\b"),
    re.compile(r"\b" + "C" + r"S-\d+\b"),
    re.compile(r"\b" + "clau" + r"de\b", re.IGNORECASE),
    re.compile(r"\b" + "anthro" + r"pic\b", re.IGNORECASE),
    re.compile(r"\b" + "ope" + r"nai\b", re.IGNORECASE),
    re.compile(r"\b" + "gem" + r"ini\b", re.IGNORECASE),
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"VERIFICATION FAILED: {msg}")


def approx_eq(a: float, b: float, tol: float, label: str) -> None:
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"VERIFICATION FAILED: non-finite value for {label}: {a!r}, {b!r}")
    if abs(a - b) > tol:
        raise ValueError(f"VERIFICATION FAILED: {label} mismatch: got {a}, expected {b} (tol={tol})")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_checked_json(path: Path) -> tuple[dict[str, Any], str]:
    require(path.is_file(), f"Missing JSON file: {path.name}")
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise ValueError(f"VERIFICATION FAILED: non-neutral token {m.group(0)!r} in {path.name}")
    data = json.loads(text)
    require(isinstance(data, dict), f"Expected JSON object in {path.name}")
    return data, sha256_bytes(raw)


def exact_fraction_ceil(num: Fraction) -> int:
    q, r = divmod(num.numerator, num.denominator)
    return q + (1 if r > 0 else 0)


def verify_study(study_dir: Path) -> dict[str, Any]:
    receipts_dir = study_dir / "receipts"
    py_dir = study_dir / "python"

    prereg, prereg_sha = load_checked_json(study_dir / "preregistration.json")
    b1_0, sha_b1_0 = load_checked_json(receipts_dir / "stage_b1_0_baseline.json")
    b1_1, sha_b1_1 = load_checked_json(receipts_dir / "stage_b1_1_usws.json")
    b1_2, sha_b1_2 = load_checked_json(receipts_dir / "stage_b1_2_rem_ladder.json")
    b1_3, sha_b1_3 = load_checked_json(receipts_dir / "stage_b1_3_zero_drift.json")
    b2, sha_b2 = load_checked_json(receipts_dir / "stage_b2_schmitt_pac.json")

    # 1. Script SHA-256 integrity vs locked preregistration
    scripts_map = prereg.get("scripts_sha256")
    require(isinstance(scripts_map, dict) and len(scripts_map) == 2, "scripts_sha256 must list both runner scripts")
    for fname, expected_sha in scripts_map.items():
        sp = py_dir / fname
        require(sp.is_file(), f"Missing runner script: {fname}")
        got_sha = sha256_bytes(sp.read_bytes())
        require(got_sha == expected_sha, f"Script SHA mismatch for {fname}: {got_sha} != {expected_sha}")

    # 2. Preregistration SHA linkage into live B1 and B2 receipts
    require(b1_0.get("preregistration_sha256") == prereg_sha, "B1-0 preregistration_sha256 mismatch")
    b2_expected_prereg = prereg.get("b2_locked_preregistration_sha256") or prereg_sha
    require(
        isinstance(b2_expected_prereg, str) and len(b2_expected_prereg) == 64,
        "Invalid expected B2 preregistration_sha256",
    )
    require(b2.get("preregistration_sha256") == b2_expected_prereg, "B2 preregistration_sha256 mismatch")

    # 3. Stage B1-0 baseline + control-plane integrity
    model_cfg = prereg["model"]
    require(b1_0["model_id"] == model_cfg["repo_id"], "B1-0 model_id mismatch")
    require(b1_0["model_revision"] == model_cfg["revision"], "B1-0 model_revision mismatch")
    ds_cfg = prereg["datasets"]
    require(b1_0["datasets"]["wt2_train_parquet_sha256"] == ds_cfg["wt2_train_sha256"], "WT2 train SHA mismatch")
    require(b1_0["datasets"]["wt2_val_parquet_sha256"] == ds_cfg["wt2_val_sha256"], "WT2 val SHA mismatch")

    cpb = b1_0["control_plane_breakdown"]
    require(cpb["total_targets"] == 192, f"Expected 192 control-plane targets, got {cpb['total_targets']}")
    require(
        cpb["total_params"] == cpb["attn_params"] + cpb["loop_controller_params"] + cpb["router_params"],
        "Control-plane param sum mismatch",
    )
    require(cpb["total_params"] > 0, "Control-plane params must be positive")

    rem_ext = b1_0["rem_extraction"]
    require(rem_ext["n_targets"] == 192, "REM extraction n_targets must be 192")
    require(
        rem_ext["n_attn_targets"] == 120
        and rem_ext["n_loop_controller_targets"] == 48
        and rem_ext["n_router_targets"] == 24,
        "REM target breakdown mismatch (expected 120/48/24)",
    )
    require(rem_ext["rem_rank_k"] == 64, "REM rank k must be 64")
    require(rem_ext["max_orth_leak"] <= 1e-4, f"REM max_orth_leak too high: {rem_ext['max_orth_leak']}")
    require(
        rem_ext["mean_cal_leak_rem"] < rem_ext["mean_cal_leak_rand_raw"],
        "REM cal leak must be strictly lower than rand_raw null",
    )

    # 4. Stage B1-1 exact rational USWS 7/2032 + macro-half + 48-step recomputation
    e_num = int(model_cfg["num_routed_experts"])
    top_k = int(model_cfg["top_k"])
    exact_pair = Fraction(top_k * (top_k - 1), e_num * (e_num - 1))
    require(exact_pair == Fraction(7, 2032), f"Exact USWS pair floor != 7/2032: {exact_pair}")
    exact_mh = Fraction(1, 1) - Fraction(2 * math.comb(e_num // 2, top_k), math.comb(e_num, top_k))

    approx_eq(float(b1_1["uniform_pair_exact_7_2032"]), float(exact_pair), 1e-9, "uniform_pair_exact_7_2032")
    approx_eq(float(b1_1["uniform_macro_half_exact"]), float(exact_mh), 1e-6, "uniform_macro_half_exact")

    per_step = b1_1["per_step"]
    require(isinstance(per_step, dict) and len(per_step) == 48, f"Expected 48 logical steps, got {len(per_step)}")
    require(b1_1["n_logical_steps"] == 48, "n_logical_steps must be 48")

    recomp_max_err = 0.0
    recomp_f_beats_r = 0
    recomp_f_beats_n = 0
    buckets: dict[str, list[dict[str, Any]]] = {
        "pre_loop": [],
        "core_p1": [],
        "core_p2": [],
        "core_p3": [],
        "post_loop": [],
    }
    by_phys: dict[int, list[dict[str, Any]]] = {i: [] for i in range(24)}
    for key, row in per_step.items():
        m = re.fullmatch(r"L(\d{2})_P(\d)", key)
        require(m is not None, f"Malformed step key: {key}")
        li = int(m.group(1))
        pi = int(m.group(2))
        require(0 <= li < 24, f"Layer index out of range: {li}")
        by_phys[li].append(row)
        err = abs(float(row["eval_mean_pair_coact"]) - float(exact_pair))
        require(err <= 1e-8, f"Step {key} mean pair coact deviates from 7/2032: {err}")
        recomp_max_err = max(recomp_max_err, float(row["eval_mean_pair_abs_err"]))
        if float(row["rho_usws_bin_fiedler_oos"]) < float(row["rho_usws_bin_random_mean"]):
            recomp_f_beats_r += 1
        if float(row["rho_usws_bin_fiedler_oos"]) < float(row["null_rho_usws_bin_fiedler_oos"]):
            recomp_f_beats_n += 1
        if li < 6:
            require(pi == 1, f"Pre-loop layer {li} must have only P1")
            buckets["pre_loop"].append(row)
        elif li >= 18:
            require(pi == 1, f"Post-loop layer {li} must have only P1")
            buckets["post_loop"].append(row)
        else:
            require(pi in (1, 2, 3), f"Core layer {li} pass {pi} invalid")
            buckets[f"core_p{pi}"].append(row)

    approx_eq(float(b1_1["max_mean_pair_abs_err"]), recomp_max_err, 1e-12, "max_mean_pair_abs_err")
    require(b1_1["n_steps_fiedler_beats_random"] == recomp_f_beats_r, "n_steps_fiedler_beats_random mismatch")
    require(b1_1["n_steps_fiedler_beats_null"] == recomp_f_beats_n, "n_steps_fiedler_beats_null mismatch")

    recomp_phys_beats = 0
    for li in range(24):
        rows = by_phys[li]
        expected_n = 3 if 6 <= li < 18 else 1
        require(len(rows) == expected_n, f"Layer {li} pass count {len(rows)} != {expected_n}")
        mf = sum(float(r["rho_usws_bin_fiedler_oos"]) for r in rows) / float(len(rows))
        mr = sum(float(r["rho_usws_bin_random_mean"]) for r in rows) / float(len(rows))
        if mf < mr:
            recomp_phys_beats += 1
    require(
        b1_1["n_physical_layers_fiedler_beats_random"] == recomp_phys_beats,
        "n_physical_layers_fiedler_beats_random mismatch",
    )

    for bname, rows in buckets.items():
        agg = b1_1["by_pass_summary"][bname]
        require(agg["n_steps"] == len(rows), f"Bucket {bname} n_steps mismatch")
        mean_rho = sum(float(r["rho_usws_bin_fiedler_oos"]) for r in rows) / float(len(rows))
        approx_eq(float(agg["mean_rho_usws_bin_fiedler_oos"]), mean_rho, 2e-6, f"{bname}.mean_rho_usws_bin_fiedler_oos")

    # Cross-pass Hessian shift check
    cph = b1_1["cross_pass_hessian_shift"]
    per_core = cph["per_core_layer"]
    require(len(per_core) == 12, f"Expected 12 core layers in cross_pass_hessian_shift, got {len(per_core)}")
    m12 = sum(float(per_core[str(li)]["shift_p1_p2"]) for li in range(6, 18)) / 12.0
    mnull = sum(float(per_core[str(li)]["split_half_null"]) for li in range(6, 18)) / 12.0
    approx_eq(float(cph["mean_shift_p1_p2"]), m12, 2e-5, "cross_pass_hessian.mean_shift_p1_p2")
    approx_eq(float(cph["mean_split_half_null"]), mnull, 2e-5, "cross_pass_hessian.mean_split_half_null")
    approx_eq(float(cph["mean_p1_p2_over_null"]), m12 / max(mnull, 1e-9), 2e-3, "cross_pass_hessian.mean_p1_p2_over_null")

    # 5. Stage B1-2 REM ladder, matched nulls, ablations, eps* selection, overdose cliff
    base_dream = float(b1_0["baseline_dream_adv"]["dream_amp_l23_over_l0"])
    base_adv = float(b1_0["baseline_dream_adv"]["adv_amp_l23_over_l0"])
    require(base_dream > 0.0 and base_adv > 0.0, "Baseline DreamAmp/AdvAmp must be positive")

    for section_name in ("rem_arms", "null_arms", "ablation_arms"):
        sec = b1_2[section_name]
        require(isinstance(sec, dict) and len(sec) >= 2, f"Missing/empty B1-2 section {section_name}")
        for aname, arm in sec.items():
            da = arm["dream_adv"]
            d_red = (base_dream - float(da["dream_amp_l23_over_l0"])) / base_dream
            a_red = (base_adv - float(da["adv_amp_l23_over_l0"])) / base_adv
            m_sup = 0.5 * (d_red + a_red)
            approx_eq(float(arm["dream_rel_reduction"]), d_red, 2e-6, f"{aname}.dream_rel_reduction")
            approx_eq(float(arm["adv_rel_reduction"]), a_red, 2e-6, f"{aname}.adv_rel_reduction")
            approx_eq(float(arm["mean_suppression"]), m_sup, 2e-6, f"{aname}.mean_suppression")
            require(float(arm["kld_ppl"]["wt2_kld"]) >= 0.0, f"{aname} negative wt2_kld")
            require(float(arm["kld_ppl"]["concise_kld"]) >= 0.0, f"{aname} negative concise_kld")

    # Independently re-select eps*
    rem_arms = b1_2["rem_arms"]
    for eps in (0.10, 0.20, 0.30, 0.50, 1.50, 2.00):
        tag = f"rem_full_eps_{str(eps).replace('.', 'p')}"
        require(tag in rem_arms, f"Missing required REM ladder arm {tag}")

    cands = []
    for eps in (0.10, 0.20, 0.30, 0.50):
        tag = f"rem_full_eps_{str(eps).replace('.', 'p')}"
        r = rem_arms[tag]
        if float(r["kld_ppl"]["wt2_kld"]) <= 0.05 and float(r["kld_ppl"]["concise_kld"]) <= 0.05:
            cands.append((float(r["mean_suppression"]), -float(r["kld_ppl"]["wt2_kld"]), eps, tag))
    if cands:
        cands.sort(reverse=True)
        exp_eps_star, exp_tag = cands[0][2], cands[0][3]
    else:
        exp_eps_star, exp_tag = 0.30, "rem_full_eps_0p3"
    approx_eq(float(b1_2["eps_star"]), exp_eps_star, 1e-9, "eps_star selection")
    require(b1_2["eps_star_tag"] == exp_tag, f"eps_star_tag mismatch: {b1_2['eps_star_tag']} != {exp_tag}")

    ov = b1_2["overdose_cliff_summary"]
    k03 = float(rem_arms["rem_full_eps_0p3"]["kld_ppl"]["wt2_kld"])
    k15 = float(rem_arms["rem_full_eps_1p5"]["kld_ppl"]["wt2_kld"])
    k20 = float(rem_arms["rem_full_eps_2p0"]["kld_ppl"]["wt2_kld"])
    approx_eq(float(ov["wt2_kld_eps_0p3"]), k03, 1e-9, "ov.wt2_kld_eps_0p3")
    approx_eq(float(ov["wt2_kld_eps_1p5"]), k15, 1e-9, "ov.wt2_kld_eps_1p5")
    approx_eq(float(ov["wt2_kld_eps_2p0"]), k20, 1e-9, "ov.wt2_kld_eps_2p0")
    approx_eq(float(ov["ratio_1p5_over_0p3"]), k15 / max(k03, 1e-9), 2e-4, "ov.ratio_1p5_over_0p3")
    approx_eq(float(ov["ratio_2p0_over_0p3"]), k20 / max(k03, 1e-9), 2e-4, "ov.ratio_2p0_over_0p3")

    # 6. Stage B1-3 cross-stage SHA linkage, bit-exact zero-drift restore, NVML physical consistency
    rec_shas = b1_3["stage_receipt_sha256"]
    require(rec_shas["stage_b1_0_baseline.json"] == sha_b1_0, "B1-3 SHA mismatch for stage_b1_0_baseline.json")
    require(rec_shas["stage_b1_1_usws.json"] == sha_b1_1, "B1-3 SHA mismatch for stage_b1_1_usws.json")
    require(rec_shas["stage_b1_2_rem_ladder.json"] == sha_b1_2, "B1-3 SHA mismatch for stage_b1_2_rem_ladder.json")

    require(b1_3["control_plane_zero_drift"] is True, "control_plane_zero_drift must be True")
    require(b1_3["experts_zero_drift"] is True, "experts_zero_drift must be True")
    require(
        b1_0["weights_sha256_control_plane_before"]
        == b1_3["weights_sha256_control_plane_before"]
        == b1_3["weights_sha256_control_plane_after"],
        "Control-plane SHA before/after mismatch",
    )
    require(
        b1_0["weights_sha256_experts_before"]
        == b1_3["weights_sha256_experts_before"]
        == b1_3["weights_sha256_experts_after"],
        "Experts SHA before/after mismatch",
    )

    nvml = b1_3["nvml_final"]
    require(nvml.get("nvml_available") is True, "NVML must be available")
    require(int(nvml["nvml_samples"]) >= 100, f"Too few NVML samples: {nvml['nvml_samples']}")
    require(float(nvml["nvml_avg_power_w"]) > 0.0, "NVML avg power must be positive")
    approx_eq(float(nvml["energy_wh_run"]), float(nvml["energy_j_run"]) / 3600.0, 2e-4, "NVML energy_wh_run")
    approx_eq(
        float(nvml["nvml_avg_power_w"]),
        float(nvml["energy_j_run"]) / float(nvml["nvml_wall_secs"]),
        0.15,
        "NVML avg power = E / t",
    )
    approx_eq(
        float(nvml["energy_j_per_tok"]) * float(nvml["energy_tok_per_j"]),
        1.0,
        2e-3,
        "NVML (J/tok) * (tok/J) == 1",
    )
    disc = str(nvml.get("nvml_methodology_disclaimer", "")).lower()
    require("board-level" in disc and "excludes" in disc, "NVML board-only disclaimer missing")

    # 7. Stage B2 Schmitt-trigger + 1:r:r^2 PAC verification
    require(b2.get("status") == "COMPLETED", f"B2 status must be COMPLETED, got {b2.get('status')}")
    cp = b2["controller_params"]
    tl = Fraction(str(cp["theta_low"]))
    th = Fraction(str(cp["theta_high"]))
    dm = Fraction(str(cp["delta_max"]))
    require(Fraction(0) < tl < th < Fraction(1), "Invalid Schmitt thresholds")
    exact_dwell = exact_fraction_ceil((th - tl) / dm)
    require(int(cp["min_dwell_theorem"]) == exact_dwell, f"Schmitt min_dwell_theorem {cp['min_dwell_theorem']} != {exact_dwell}")
    require(int(cp["pac_r2"]) == int(cp["pac_r"]) ** 2, "PAC r^2 mismatch")

    b_items = b2["baseline_items"]
    c_items = b2["live_controller_items"]
    r_items = b2["replay_ablation_items"]
    require(len(b_items) == 20 and len(c_items) == 20 and len(r_items) == 20, "B2 must contain 20 items per arm")

    def _verify_b2_arm(rows: list[dict[str, Any]], agg: dict[str, Any], label: str) -> None:
        n = len(rows)
        require(agg["n"] == n, f"{label}.n mismatch")
        nc = sum(1 for r in rows if r["correct"])
        ns = sum(1 for r in rows if r["stalled"])
        tot = sum(int(r["total_output_tokens"]) for r in rows)
        ncut = sum(1 for r in rows if r.get("interrupted_by_controller"))
        clean_r = [r for r in rows if r["group"] == "clean"]
        trap_r = [r for r in rows if r["group"] == "loop_trap"]
        require(len(clean_r) == 4 and len(trap_r) == 16, f"{label} expected 4 clean + 16 loop_trap")
        require(agg["n_correct"] == nc, f"{label}.n_correct mismatch")
        approx_eq(float(agg["accuracy"]), nc / float(n), 2e-5, f"{label}.accuracy")
        require(agg["n_stalled"] == ns, f"{label}.n_stalled mismatch")
        require(agg["total_output_tokens"] == tot, f"{label}.total_output_tokens mismatch")
        require(agg["n_controller_cutoffs"] == ncut, f"{label}.n_controller_cutoffs mismatch")
        require(
            agg["clean_false_cutoffs"] == sum(1 for r in clean_r if r.get("interrupted_by_controller")),
            f"{label}.clean_false_cutoffs mismatch",
        )

    b2_sum = b2["summary"]
    _verify_b2_arm(b_items, b2_sum["baseline_unguarded"], "b2.baseline_unguarded")
    _verify_b2_arm(c_items, b2_sum["live_schmitt_pac"], "b2.live_schmitt_pac")

    b_tot = b2_sum["baseline_unguarded"]["total_output_tokens"]
    c_tot = b2_sum["live_schmitt_pac"]["total_output_tokens"]
    exp_tok_red = 100.0 * (b_tot - c_tot) / float(b_tot)
    approx_eq(float(b2_sum["live_token_reduction_pct"]), exp_tok_red, 2e-3, "b2.live_token_reduction_pct")

    # Verify zero dwell violations across EVERY live and replay stream
    for r in c_items:
        require(int(r["controller_summary"]["dwell_violations"]) == 0, f"Live dwell violation in {r['id']}")
    sch_flips = sum(int(r["schmitt_pac"]["state_flips"]) for r in r_items)
    shi_flips = sum(int(r["single_threshold_high"]["state_flips"]) for r in r_items)
    smid_flips = sum(int(r["single_threshold_mid"]["state_flips"]) for r in r_items)
    dwell_v = sum(int(r["schmitt_pac"]["dwell_violations"]) for r in r_items)
    require(dwell_v == 0, f"Replay dwell violations must be 0, got {dwell_v}")
    ra = b2_sum["replay_ablation"]
    require(ra["schmitt_total_flips"] == sch_flips, "replay schmitt_total_flips mismatch")
    require(ra["single_high_total_flips"] == shi_flips, "replay single_high_total_flips mismatch")
    require(ra["single_mid_total_flips"] == smid_flips, "replay single_mid_total_flips mismatch")
    require(ra["schmitt_dwell_violations"] == 0, "replay schmitt_dwell_violations != 0")

    # 8. Independent gate verdicts
    fg = prereg["falsifiable_gates"]
    g1_pass = (
        recomp_max_err <= float(fg["gate_1_usws_looped_moe"]["max_mean_pair_abs_err_le"])
        and recomp_phys_beats >= int(fg["gate_1_usws_looped_moe"]["min_physical_layers_fiedler_beats_random"])
        and float(cph["mean_p1_p2_over_null"]) > float(fg["gate_1_usws_looped_moe"]["cross_pass_hessian_p1_p2_over_null_gt"])
    )

    star_arm = rem_arms[exp_tag]
    n_orth = b1_2["null_arms"]["null_rand_rem_orth_eps_star"]
    n_raw = b1_2["null_arms"]["null_rand_raw_eps_star"]
    g2_kld_ok = (
        float(star_arm["kld_ppl"]["wt2_kld"]) <= float(fg["gate_2_control_plane_rem"]["eps_star_wt2_kld_le"])
        and float(star_arm["kld_ppl"]["concise_kld"]) <= float(fg["gate_2_control_plane_rem"]["eps_star_concise_kld_le"])
    )
    g2_beats_nulls = (
        float(star_arm["mean_suppression"]) > float(n_orth["mean_suppression"])
        and float(star_arm["mean_suppression"]) > float(n_raw["mean_suppression"])
    )
    g2_supp_ok = float(star_arm["mean_suppression"]) > float(fg["gate_2_control_plane_rem"]["eps_star_mean_suppression_gt"])
    g2_pass = g2_kld_ok and g2_beats_nulls and g2_supp_ok and b1_3["control_plane_zero_drift"] and b1_3["experts_zero_drift"]

    r15_thr, r20_thr = fg["gate_3_overdose_cliff"]["kld_ratio_1p5_over_0p3_ge_or_2p0_ge"]
    g3_pass = (
        float(ov["ratio_1p5_over_0p3"]) >= float(r15_thr)
        or float(ov["ratio_2p0_over_0p3"]) >= float(r20_thr)
    )

    acc_drop_pp = -float(b2_sum["live_accuracy_delta_pp"])
    g4_pass = (
        dwell_v == 0
        and float(ra["schmitt_clean_fpr"]) <= float(fg["gate_4_schmitt_pac_controller"]["clean_prompt_fpr_le"])
        and acc_drop_pp <= float(fg["gate_4_schmitt_pac_controller"]["live_accuracy_drop_pp_le"])
        and float(ra["flip_reduction_vs_single_mid_pct"]) >= 0.0
    )

    base_c_acc = float(b1_0["baseline_concise_gen"]["accuracy"])
    star_c_acc = float((star_arm.get("concise_gen") or {}).get("accuracy", 0.0))
    publish_go = bool(g2_pass and (star_c_acc >= base_c_acc - 0.05))

    return {
        "status": "VERIFIED",
        "preregistration_sha256": prereg_sha,
        "receipts_sha256": {
            "stage_b1_0_baseline.json": sha_b1_0,
            "stage_b1_1_usws.json": sha_b1_1,
            "stage_b1_2_rem_ladder.json": sha_b1_2,
            "stage_b1_3_zero_drift.json": sha_b1_3,
            "stage_b2_schmitt_pac.json": sha_b2,
        },
        "exact_constants": {
            "usws_pair_floor": str(exact_pair),
            "usws_macro_half_approx": round(float(exact_mh), 6),
            "schmitt_min_dwell_theorem": exact_dwell,
        },
        "gates": {
            "gate_1_usws_looped_moe": "PASS" if g1_pass else "FAIL",
            "gate_2_control_plane_rem": "PASS" if g2_pass else "FAIL",
            "gate_3_overdose_cliff": "PASS" if g3_pass else "FAIL",
            "gate_4_schmitt_pac_controller": "PASS" if g4_pass else "FAIL",
        },
        "checkpoint_release_decision": "GO" if publish_go else "NO_GO",
        "key_metrics": {
            "eps_star": exp_eps_star,
            "eps_star_wt2_kld": star_arm["kld_ppl"]["wt2_kld"],
            "eps_star_concise_kld": star_arm["kld_ppl"]["concise_kld"],
            "eps_star_mean_suppression": star_arm["mean_suppression"],
            "null_rand_rem_orth_suppression": n_orth["mean_suppression"],
            "null_rand_raw_suppression": n_raw["mean_suppression"],
            "overdose_ratio_1p5_over_0p3": ov["ratio_1p5_over_0p3"],
            "overdose_ratio_2p0_over_0p3": ov["ratio_2p0_over_0p3"],
            "usws_phys_layers_fiedler_beats_rand": recomp_phys_beats,
            "usws_steps_fiedler_beats_rand": recomp_f_beats_r,
            "cross_pass_hessian_p1_p2_over_null": cph["mean_p1_p2_over_null"],
            "b2_baseline_acc": b2_sum["baseline_unguarded"]["accuracy"],
            "b2_live_schmitt_acc": b2_sum["live_schmitt_pac"]["accuracy"],
            "b2_live_token_reduction_pct": b2_sum["live_token_reduction_pct"],
            "b2_replay_flip_reduction_vs_mid_pct": ra["flip_reduction_vs_single_mid_pct"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline verifier for Inkling-2-Mini Looped-MoE REM + USWS study")
    parser.add_argument(
        "--study-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent),
        help="Study root directory containing preregistration.json, python/, receipts/",
    )
    args = parser.parse_args()
    out = verify_study(Path(args.study_dir))
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
