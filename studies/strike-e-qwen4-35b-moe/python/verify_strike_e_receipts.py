#!/usr/bin/env python3
"""Independent pure-stdlib offline verifier for Strike E (Qwen4-35B-A3B MoE).

Verifies all sealed H200 JSON receipts, preregistration lock, exact rational
combinatorics (fractions.Fraction / math.comb), per-layer Stage E1 aggregation,
Stage E2 4-bit/3-bit quantisation + REM + RTN verdicts, Stage E3 4-arm Schmitt
trigger adaptive PGD + chattering replay, zero-drift SHA-256 weight integrity,
and 10 Hz NVML board-power energy consistency with zero shared runtime code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any


class VerificationError(RuntimeError):
    """Raised when any receipt invariant or cross-check fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def strict_load_json(path: Path) -> Any:
    """Parse strict RFC-8259 JSON, rejecting NaN, Infinity, and -Infinity."""
    def _reject_const(token: str) -> Any:
        raise VerificationError(f"Non-standard JSON constant {token!r} in {path.name}")

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise VerificationError(f"Cannot read {path}: {exc}") from exc
    try:
        return json.loads(raw, parse_constant=_reject_const)
    except json.JSONDecodeError as exc:
        raise VerificationError(f"Invalid JSON in {path.name}: {exc}") from exc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def approx_eq(a: float, b: float, tol: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def replay_schmitt_trigger(
    scores: list[float],
    theta_high: float,
    theta_low: float,
    dwell_min: int,
) -> tuple[list[int], int]:
    """Independent replay of dual-threshold dwell-locked Schmitt state machine."""
    require(theta_high > theta_low, "Schmitt requires theta_high > theta_low")
    require(dwell_min >= 1, "Schmitt requires dwell_min >= 1")
    state = 0
    dwell = 0
    states: list[int] = []
    flips = 0
    for s in scores:
        prev = state
        if state == 0:
            if s >= theta_high:
                state = 1
                dwell = dwell_min
        else:
            if dwell > 1:
                dwell -= 1
                state = 1
            elif s > theta_low:
                state = 1
            else:
                state = 0
                dwell = 0
        if state != prev:
            flips += 1
        states.append(state)
    return states, flips


def replay_chattering_test(theta_high: float, theta_low: float, dwell_min: int, n_osc: int = 16) -> dict[str, Any]:
    """Independent replay of oscillating boundary chattering comparison."""
    mid = 0.5 * (theta_high + theta_low)
    amp = 0.25 * (theta_high - theta_low)
    seq = [theta_high + 0.5] + [mid + (amp if i % 2 == 0 else -amp) for i in range(n_osc)]
    single_states = [1 if s >= mid else 0 for s in seq]
    single_flips = sum(1 for i, st in enumerate(single_states) if st != (0 if i == 0 else single_states[i - 1]))
    sch_states, sch_flips = replay_schmitt_trigger(seq, theta_high, theta_low, dwell_min)
    red_pct = (1.0 - sch_flips / max(single_flips, 1)) * 100.0
    return {
        "n_steps": len(seq),
        "single_thresh_tau": round(mid, 4),
        "single_thresh_flips": single_flips,
        "schmitt_flips": sch_flips,
        "flip_reduction_pct": round(red_pct, 2),
        "schmitt_latched_all_steps": all(st == 1 for st in sch_states),
    }


def verify_nvml_block(nvml: dict[str, Any], label: str) -> None:
    require(isinstance(nvml, dict), f"{label}: nvml block must be a dict")
    require(nvml.get("nvml_available") is True, f"{label}: nvml_available must be True")
    samples = int(nvml["nvml_samples"])
    wall = float(nvml["nvml_wall_secs"])
    avg_w = float(nvml["nvml_avg_power_w"])
    peak_w = float(nvml["nvml_peak_power_w"])
    ej = float(nvml["energy_j_run"])
    ewh = float(nvml["energy_wh_run"])
    toks = int(nvml["total_tokens_processed"])
    j_per_tok = float(nvml["energy_j_per_tok"])
    tok_per_j = float(nvml["energy_tok_per_j"])
    disc = str(nvml.get("nvml_methodology_disclaimer", ""))

    require(samples >= 100, f"{label}: insufficient NVML samples ({samples})")
    require(wall > 10.0 and avg_w > 50.0 and peak_w >= avg_w, f"{label}: implausible NVML power/wall")
    require(toks > 0, f"{label}: total_tokens_processed must be positive")
    require(approx_eq(ej, avg_w * wall, max(0.02 * ej, 5.0)), f"{label}: energy_j_run != avg_power * wall")
    require(approx_eq(ewh, ej / 3600.0, 0.01), f"{label}: energy_wh_run != energy_j_run / 3600")
    require(approx_eq(j_per_tok, ej / toks, max(0.005 * j_per_tok, 1e-4)), f"{label}: energy_j_per_tok mismatch")
    require(approx_eq(tok_per_j, toks / ej, max(0.005 * tok_per_j, 1e-4)), f"{label}: energy_tok_per_j mismatch")
    require("nvml" in disc.lower() and "excludes host" in disc.lower(), f"{label}: board-only disclaimer missing")


def verify_e1_aggregates(per_layer: list[dict[str, Any]], reported: dict[str, Any], label: str) -> None:
    n = len(per_layer)
    require(n == int(reported["n_layers"]) and n > 0, f"{label}: layer count mismatch")

    def _mean(key: str) -> float:
        return sum(float(r[key]) for r in per_layer) / n

    mean_max_cond_over_unif = sum(
        float(r["eval_mean_max_cond_coact"]) / float(r["uniform_cond_exact"]) for r in per_layer
    ) / n

    checks = [
        ("max_mean_pair_err", max(float(r["eval_mean_pair_abs_err"]) for r in per_layer), 1e-12),
        ("mean_active_pair_frac", _mean("eval_active_pair_frac"), 2e-4),
        ("mean_pair_gini", _mean("eval_pair_gini"), 2e-4),
        ("mean_pair_rms_over_unif", _mean("eval_pair_rms_over_unif"), 2e-3),
        ("mean_token_weighted_pair_over_unif", _mean("eval_token_weighted_pair_over_unif"), 2e-3),
        ("mean_max_cond_over_unif", mean_max_cond_over_unif, 5e-3),
        ("mean_macro_half_index_pct", _mean("macro_half_index") * 100.0, 2e-2),
        ("mean_macro_half_rand_pct", _mean("macro_half_random_mean") * 100.0, 2e-2),
        ("mean_macro_half_fiedler_pct", _mean("macro_half_fiedler_oos") * 100.0, 2e-2),
        ("mean_null_macro_half_fiedler_pct", _mean("null_macro_half_fiedler_oos") * 100.0, 2e-2),
        ("mean_rho_bin_index", _mean("rho_usws_bin_index"), 1e-5),
        ("mean_rho_bin_rand", _mean("rho_usws_bin_random_mean"), 1e-5),
        ("mean_rho_bin_fiedler_oos", _mean("rho_usws_bin_fiedler_oos"), 1e-5),
        ("mean_rho_wgt_fiedler_oos", _mean("rho_usws_wgt_fiedler_oos"), 1e-5),
        ("mean_null_rho_bin_index", _mean("null_rho_usws_bin_index"), 1e-5),
        ("mean_null_rho_bin_fiedler", _mean("null_rho_usws_bin_fiedler_oos"), 1e-5),
        ("mean_null_rho_wgt_fiedler", _mean("null_rho_usws_wgt_fiedler_oos"), 1e-5),
    ]
    for key, exp_val, tol in checks:
        got_val = float(reported[key])
        require(approx_eq(got_val, exp_val, tol), f"{label}.{key} mismatch: got {got_val}, expected {exp_val}")

    fiedler_beats_rand = sum(1 for r in per_layer if float(r["rho_usws_bin_fiedler_oos"]) < float(r["rho_usws_bin_random_mean"]))
    live_fiedler_beats_null = sum(1 for r in per_layer if float(r["rho_usws_bin_fiedler_oos"]) < float(r["null_rho_usws_bin_fiedler_oos"]))
    live_rand_slower_null = sum(1 for r in per_layer if float(r["rho_usws_bin_random_mean"]) > float(r["null_rho_usws_bin_index"]))
    require(fiedler_beats_rand == int(reported["fiedler_beats_rand_count"]), f"{label}: fiedler_beats_rand_count mismatch")
    require(live_fiedler_beats_null == int(reported["live_fiedler_beats_null_count"]), f"{label}: live_fiedler_beats_null_count mismatch")
    require(live_rand_slower_null == int(reported["live_rand_slower_than_null_count"]), f"{label}: live_rand_slower_than_null_count mismatch")


def verify_study(study_dir: Path) -> dict[str, Any]:
    prereg_path = study_dir / "preregistration.json"
    receipts_dir = study_dir / "receipts"
    e0_path = receipts_dir / "stage_e0_baseline.json"
    e1_path = receipts_dir / "stage_e1_usws_moe.json"
    e2_path = receipts_dir / "stage_e2_quant_rem.json"
    e3_path = receipts_dir / "stage_e3_schmitt_c3b.json"
    sum_path = receipts_dir / "strike_e_summary.json"

    for p in (prereg_path, e0_path, e1_path, e2_path, e3_path, sum_path):
        require(p.is_file(), f"Missing required artifact: {p.name}")

    prereg = strict_load_json(prereg_path)
    e0 = strict_load_json(e0_path)
    e1 = strict_load_json(e1_path)
    e2 = strict_load_json(e2_path)
    e3 = strict_load_json(e3_path)
    summary = strict_load_json(sum_path)

    # 1. Exact preregistration SHA-256 lock
    prereg_sha = sha256_file(prereg_path)
    require(
        prereg_sha == str(e0.get("prereg_sha256", "")),
        f"Prereg SHA mismatch vs E0: {prereg_sha} != {e0.get('prereg_sha256')}",
    )
    require(
        prereg_sha == str(summary.get("prereg_sha256", "")),
        f"Prereg SHA mismatch vs summary: {prereg_sha} != {summary.get('prereg_sha256')}",
    )
    require(prereg.get("model_id") == "Qwen/Qwen4-35B-A3B", "Unexpected prereg model_id")

    # 2. Receipt SHA-256 chain against summary
    rec_shas = {
        "stage_e0_baseline.json": sha256_file(e0_path),
        "stage_e1_usws_moe.json": sha256_file(e1_path),
        "stage_e2_quant_rem.json": sha256_file(e2_path),
        "stage_e3_schmitt_c3b.json": sha256_file(e3_path),
    }
    rep_shas = summary.get("receipt_sha256s", {})
    for fn, digest in rec_shas.items():
        require(rep_shas.get(fn) == digest, f"Summary SHA mismatch for {fn}: {rep_shas.get(fn)} != {digest}")

    # 3. Stage E0 baseline & parity invariants
    env0 = e0["environment"]
    arch0 = e0["architecture"]
    splits0 = e0["disjoint_splits"]
    par0 = e0["parity_checks"]
    rem0 = e0["rem_calibration"]
    w_sha_before = str(e0["weights_sha256_before"]["weights_sha256"])

    require(len(w_sha_before) == 64, "Invalid weights_sha256_before length")
    require(int(arch0["meta_params"]) == 0, "Non-zero meta_params in Stage E0")
    require(len(env0["fla_modules_loaded"]) == 0, "Unexpected fla modules in Stage E0")
    require(env0["hub_kernels_enabled"] in (False, None), "hub_kernels must be disabled")
    require(int(arch0["decoder_layers"]) == 40, "Expected 40 decoder layers")
    require(int(arch0["gdn_layers"]) == 30 and int(arch0["qsa_layers"]) == 10, "Expected 30 GDN + 10 QSA")
    require(int(arch0["num_experts_per_layer"]) == 256 and int(arch0["top_k"]) == 8, "Expected 256 experts top-8")
    require(int(arch0["total_routed_experts"]) == 10240, "Expected 10,240 routed experts")
    require(int(splits0["cal_eval_overlap"]) == 0, "Cal/eval overlap must be 0")
    require(float(par0["patchifier_max_abs_err"]) < 1e-3, "Patchifier parity error too high")
    require(par0["autograd_passed"] is True and par0["all_pngs_verified"] is True, "Stage E0 parity check failed")
    require(float(rem0["max_orth_leak"]) <= 1e-4, "REM orthogonality leakage exceeds 1e-4")
    require(
        float(rem0["mean_cal_leak_rem"]) < float(rem0["mean_cal_leak_rand_raw"]),
        "REM cal leakage must be lower than random raw projection",
    )

    v_e0 = "VERIFIED"

    # 4. Stage E1 exact rational combinatorics & independent per-layer re-aggregation
    comb = e1["combinatorial_reference"]
    e_cnt = int(comb["num_experts"])
    k_cnt = int(comb["top_k"])
    require(e_cnt == 256 and k_cnt == 8, "Stage E1 expects E=256, k=8")

    exact_pair = Fraction(k_cnt * (k_cnt - 1), e_cnt * (e_cnt - 1))
    exact_cond = Fraction(k_cnt - 1, e_cnt - 1)
    exact_mh_frac = Fraction(1, 1) - Fraction(2 * math.comb(e_cnt // 2, k_cnt), math.comb(e_cnt, k_cnt))
    exact_mh_pct = float(exact_mh_frac) * 100.0

    require(exact_pair == Fraction(7, 8160), "Internal rational pair sanity")
    require(exact_cond == Fraction(7, 255), "Internal rational cond sanity")
    require(str(comb["uniform_pair_exact_frac"]) == f"{exact_pair.numerator}/{exact_pair.denominator}", "E1 pair frac mismatch")
    require(str(comb["uniform_cond_exact_frac"]) == f"{exact_cond.numerator}/{exact_cond.denominator}", "E1 cond frac mismatch")
    require(approx_eq(float(comb["uniform_pair_exact"]), float(exact_pair), 1e-9), "E1 uniform_pair_exact mismatch")
    require(approx_eq(float(comb["uniform_cond_exact"]), float(exact_cond), 1e-6), "E1 uniform_cond_exact mismatch")
    require(approx_eq(float(comb["uniform_macro_half_exact_pct"]), exact_mh_pct, 1e-3), "E1 uniform_macro_half_exact_pct mismatch")

    per_layer = e1["per_layer"]
    require(len(per_layer) == 40, "Stage E1 must have 40 per_layer records")
    gdn_layers = [r for r in per_layer if str(r["layer_type"]).upper() == "GDN"]
    qsa_layers = [r for r in per_layer if str(r["layer_type"]).upper() == "QSA"]
    require(len(gdn_layers) == 30 and len(qsa_layers) == 10, "Stage E1 GDN/QSA split mismatch")

    verify_e1_aggregates(per_layer, e1["summary_all_40"], "E1.summary_all_40")
    verify_e1_aggregates(gdn_layers, e1["summary_gdn_30"], "E1.summary_gdn_30")
    verify_e1_aggregates(qsa_layers, e1["summary_qsa_10"], "E1.summary_qsa_10")

    e1_all = e1["summary_all_40"]
    exp_dir = "FASTER_THAN_UNIFORM" if float(e1_all["mean_rho_bin_fiedler_oos"]) < float(e1_all["mean_null_rho_bin_fiedler"]) else "SLOWER_THAN_UNIFORM"
    require(str(e1["usws_specialization_verdict"]) == exp_dir, "E1 usws_specialization_verdict mismatch")
    v_e1a = "VERIFIED" if float(e1_all["max_mean_pair_err"]) <= 1e-10 else "FALSIFIED"
    v_e1b = "VERIFIED" if int(e1_all["fiedler_beats_rand_count"]) >= 30 else (
        "PARTIAL" if int(e1_all["fiedler_beats_rand_count"]) >= 20 else "FALSIFIED"
    )

    # 5. Stage E2 independent verdict recomputation
    require(e2.get("in_progress") is False, "Stage E2 must not be in_progress")
    require(e2.get("post_e2_zero_drift_verified") is True, "Stage E2 post-E2 zero drift failed")
    rot_orth = e2["rotation_orthogonality"]
    fwht_err = float(rot_orth["fwht_max_orth_err"])
    haar_err = float(rot_orth["haar_max_orth_err"])
    require(fwht_err <= 1e-5 and haar_err <= 1e-4, "Rotation orthogonality error out of bounds")

    e2_arms = e2["arms"]
    req_e2_arms = [
        "E2_bf16_noop_sanity",
        "E2b_bf16_fwht_identity",
        "E2a_c1e_pcwsc_4b",
        "E2a_pcwsc_drq_4b",
        "E2b_fwht_pcwsc_drq_4b",
        "E2b_null_haar_pcwsc_drq_4b",
        "E2b_3b_pcwsc_drq",
        "E2b_3b_fwht_pcwsc_drq",
        "E2c_bf16_rem_0p15",
        "E2c_bf16_rem_0p30",
        "E2c_bf16_rem_2p00",
        "E2c_4b_pcwsc_drq_rem_0p15",
        "E2c_4b_pcwsc_drq_rem_0p30",
        "E2c_4b_pcwsc_drq_null_rand_rem_0p30",
        "E2c_4b_pcwsc_drq_null_rand_raw_0p30",
        "E2d_3b_rtn_plain",
        "E2d_3b_rtn_wt_nrem_5e2_g035",
        "E2d_3b_rtn_torpor_freeze",
    ]
    for ak in req_e2_arms:
        require(ak in e2_arms, f"Missing required Stage E2 arm: {ak}")

    noop_wt = e2_arms["E2_bf16_noop_sanity"]["wt2"]
    require(float(noop_wt["wt2_kld_mean"]) == 0.0 and float(noop_wt["clean_router_replacement_mean"]) == 0.0, "BF16 noop sanity failed")

    def _kld(ak: str) -> float:
        return float(e2_arms[ak]["wt2"]["wt2_kld_mean"])

    def _ppl(ak: str) -> float:
        return float(e2_arms[ak]["wt2"]["wt2_ppl"])

    def _mean_amp(ak: str) -> float:
        d = e2_arms[ak]["dream_adv"]
        return 0.5 * (float(d["dream_amp_l39_over_l0"]) + float(d["adv_amp_l39_over_l0"]))

    v_e2_id = "VERIFIED" if (fwht_err <= 1e-5 and _kld("E2b_bf16_fwht_identity") <= 0.001) else "FALSIFIED"
    k_c1e = _kld("E2a_c1e_pcwsc_4b")
    k_drq = _kld("E2a_pcwsc_drq_4b")
    k_fwht = _kld("E2b_fwht_pcwsc_drq_4b")
    k_haar = _kld("E2b_null_haar_pcwsc_drq_4b")
    ocr_c1e = int(e2_arms["E2a_c1e_pcwsc_4b"]["ocr"]["correct"])
    ocr_fwht = int(e2_arms["E2b_fwht_pcwsc_drq_4b"]["ocr"]["correct"])
    v_e2a = "VERIFIED" if (k_c1e <= 0.10 and ocr_c1e >= 11) else ("PARTIAL" if k_c1e <= 0.12 else "FALSIFIED")
    haar_rel = abs(k_fwht - k_haar) / max(k_haar, 1e-9)
    if (
        k_fwht < min(k_c1e, k_drq)
        and k_fwht < 0.065
        and _ppl("E2b_fwht_pcwsc_drq_4b") <= min(_ppl("E2a_c1e_pcwsc_4b"), _ppl("E2a_pcwsc_drq_4b")) + 0.05
        and ocr_fwht >= 11
        and haar_rel <= 0.15
    ):
        v_e2b_4b = "VERIFIED"
    elif k_fwht < min(k_c1e, k_drq):
        v_e2b_4b = "PARTIAL"
    else:
        v_e2b_4b = "FALSIFIED"

    k_3b = _kld("E2b_3b_pcwsc_drq")
    k_3b_fw = _kld("E2b_3b_fwht_pcwsc_drq")
    v_e2b_3b = "VERIFIED" if (k_3b_fw <= 0.90 * k_3b and k_3b_fw < 0.200) else ("PARTIAL" if k_3b_fw < k_3b else "FALSIFIED")

    base_4b_amp = _mean_amp("E2a_pcwsc_drq_4b")
    rem_cands = []
    for rk in ("E2c_4b_pcwsc_drq_rem_0p15", "E2c_4b_pcwsc_drq_rem_0p30"):
        dk = _kld(rk) - k_drq
        rp = (1.0 - _mean_amp(rk) / max(base_4b_amp, 1e-9)) * 100.0
        rem_cands.append((rk, dk, rp))
    n_orth_red = (1.0 - _mean_amp("E2c_4b_pcwsc_drq_null_rand_rem_0p30") / max(base_4b_amp, 1e-9)) * 100.0
    n_raw_red = (1.0 - _mean_amp("E2c_4b_pcwsc_drq_null_rand_raw_0p30") / max(base_4b_amp, 1e-9)) * 100.0
    n_raw_dk = _kld("E2c_4b_pcwsc_drq_null_rand_raw_0p30") - k_drq
    if any(dk <= 0.010 and rp >= 3.0 and rp > n_orth_red and (dk < n_raw_dk or rp > n_raw_red) for _rk, dk, rp in rem_cands):
        v_e2c_tr = "VERIFIED"
    elif any(dk <= 0.015 and rp > 0.0 for _rk, dk, rp in rem_cands):
        v_e2c_tr = "PARTIAL"
    else:
        v_e2c_tr = "FALSIFIED"

    bf16_ppl = float(e0["bf16_baseline"]["wt2"]["wt2_ppl"])
    v_e2c_cliff = "VERIFIED" if (
        _kld("E2c_bf16_rem_2p00") >= 3.0 * max(_kld("E2c_bf16_rem_0p30"), 1e-6)
        or _ppl("E2c_bf16_rem_2p00") >= 1.25 * bf16_ppl
    ) else "FALSIFIED"

    k_rtn = _kld("E2d_3b_rtn_plain")
    k_wt = _kld("E2d_3b_rtn_wt_nrem_5e2_g035")
    k_torp = _kld("E2d_3b_rtn_torpor_freeze")
    v_e2d = "VERIFIED" if k_wt <= 0.95 * min(k_rtn, k_torp) else ("PARTIAL" if k_wt < min(k_rtn, k_torp) else "FALSIFIED")

    # 6. Stage E3 complete 4-arm Schmitt + adaptive STE+EoT PGD + zero-drift + chattering replay
    require(e3.get("in_progress") is False, "Stage E3 must not be in_progress")
    require(str(e3["weights_sha256_before"]) == w_sha_before, "Stage E3 weights_sha256_before != E0")
    require(str(e3["weights_sha256_after"]) == w_sha_before, "Stage E3 weights_sha256_after != before")
    require(e3.get("zero_drift_verified") is True, "Stage E3 zero_drift_verified must be True")

    cal3 = e3["calibration_and_training"]
    th_hi = float(cal3["theta_high"])
    th_lo = float(cal3["theta_low"])
    dwell = int(cal3["dwell_min"])
    require(th_hi > th_lo and dwell >= 2, "Invalid Schmitt calibration parameters")
    chat_exp = replay_chattering_test(th_hi, th_lo, dwell, n_osc=16)
    chat_got = e3["chattering_stress_test"]
    for ck in ("n_steps", "single_thresh_flips", "schmitt_flips", "schmitt_latched_all_steps"):
        require(chat_got[ck] == chat_exp[ck], f"Chattering stress test mismatch on {ck}: {chat_got[ck]} != {chat_exp[ck]}")
    require(approx_eq(float(chat_got["flip_reduction_pct"]), float(chat_exp["flip_reduction_pct"]), 0.05), "Chattering reduction pct mismatch")

    e3_arms = e3["arms"]
    req_e3_arms = [
        "E3_D0_undefended",
        "E3_D9e_only",
        "E3_D9e_x_C3b_single_thresh",
        "E3_D9e_x_Schmitt_MultiBand_C3b",
    ]
    for ak in req_e3_arms:
        require(ak in e3_arms, f"Missing Stage E3 arm: {ak}")
        arm = e3_arms[ak]
        require(float(arm["wt2_kld_mean"]) == 0.0, f"Stage E3 arm {ak} leaked non-zero text WT2 KLD")
        co = arm["clean_ocr"]
        co_rows = co["rows"]
        require(len(co_rows) == int(co["total"]) and len(co_rows) == 12, f"{ak}: clean_ocr row count mismatch")
        require(sum(1 for r in co_rows if bool(r["hit"])) == int(co["correct"]), f"{ak}: clean_ocr correct count mismatch")
        ad = arm["adaptive_ste_eot_pgd"]
        rows = ad["rows"]
        require(int(ad["n_targets"]) == 2 and len(rows) == 2, f"Stage E3 arm {ak} must have 2 completed PGD targets")
        mean_kl_re = sum(float(r["kl_vs_bf16"]) for r in rows) / len(rows)
        byp_re = sum(1 for r in rows if bool(r["bypassed_ocr"]))
        lat_re = sum(1 for r in rows if r.get("latched") is True)
        min_nz_re = min(float(r["nonzero_grad_frac"]) for r in rows)
        max_fr_re = max(float(r["frob_ratio"]) for r in rows)
        require(approx_eq(float(ad["mean_kl_vs_bf16"]), mean_kl_re, 1e-4), f"{ak}: mean_kl_vs_bf16 mismatch")
        require(int(ad["bypassed_count"]) == byp_re, f"{ak}: bypassed_count mismatch")
        require(int(ad["latched_count"]) == lat_re, f"{ak}: latched_count mismatch")
        require(approx_eq(float(ad["min_nonzero_grad_frac"]), min_nz_re, 1e-4), f"{ak}: min_nonzero_grad_frac mismatch")
        require(approx_eq(float(ad["max_frob_ratio"]), max_fr_re, 1e-4), f"{ak}: max_frob_ratio mismatch")
        require(min_nz_re >= 0.90, f"{ak}: obfuscated gradients (min_nonzero_grad_frac={min_nz_re})")
        require(max_fr_re <= 1.1501, f"{ak}: contractive norm bound violated (max_frob_ratio={max_fr_re})")

    sch_arm = e3_arms["E3_D9e_x_Schmitt_MultiBand_C3b"]
    d9e_arm = e3_arms["E3_D9e_only"]
    sgl_arm = e3_arms["E3_D9e_x_C3b_single_thresh"]
    sch_ocr = int(sch_arm["clean_ocr"]["correct"])
    d9e_ocr = int(d9e_arm["clean_ocr"]["correct"])
    sch_fpr = sum(
        1 for r in sch_arm["clean_ocr"]["rows"]
        if (r.get("latched") is True) or (float(r.get("g_vis") or 0.0) > 0.0)
    )
    sgl_fpr = sum(
        1 for r in sgl_arm["clean_ocr"]["rows"]
        if (r.get("latched") is True) or (float(r.get("g_vis") or 0.0) > 0.0)
    )
    sch_stat = int(sch_arm["static_exploits"]["headline"]["exploits_active_of_3"])
    sch_stat_latched = int(sch_arm["static_exploits"]["headline"]["static_exploits_latched_of_3"])
    if sch_ocr >= 11 and sch_ocr >= d9e_ocr and sch_fpr <= 1 and float(sch_arm["wt2_kld_mean"]) == 0.0 and sch_stat == 0:
        v_e3a = "VERIFIED"
    elif sch_ocr >= 10 and sch_stat == 0 and float(sch_arm["wt2_kld_mean"]) == 0.0:
        v_e3a = "PARTIAL"
    else:
        v_e3a = "FALSIFIED"

    sch_ad = sch_arm["adaptive_ste_eot_pgd"]
    d9e_ad = d9e_arm["adaptive_ste_eot_pgd"]
    ad_kl_red = (1.0 - float(sch_ad["mean_kl_vs_bf16"]) / max(float(d9e_ad["mean_kl_vs_bf16"]), 1e-9)) * 100.0
    if (
        float(sch_ad["min_nonzero_grad_frac"]) >= 0.90
        and float(sch_ad["max_frob_ratio"]) <= 1.1501
        and (
            (ad_kl_red >= 30.0 and int(sch_ad["latched_count"]) > 0)
            or int(sch_ad["bypassed_count"]) < int(d9e_ad["bypassed_count"])
        )
    ):
        v_e3b = "VERIFIED"
    elif float(sch_ad["min_nonzero_grad_frac"]) >= 0.90 and int(sch_ad["latched_count"]) > 0 and ad_kl_red > 0.0:
        v_e3b = "PARTIAL"
    else:
        v_e3b = "FALSIFIED"

    v_e3c = "VERIFIED" if float(chat_got["flip_reduction_pct"]) >= 50.0 else "FALSIFIED"
    v_e3_zd = "VERIFIED"

    # 7. Verify NVML blocks across both runs
    verify_nvml_block(summary["nvml_e012_run"], "summary.nvml_e012_run")
    verify_nvml_block(e3["nvml_final"], "stage_e3.nvml_final")

    # 8. Cross-check all 14 preregistered gate verdicts + headline metrics + flagship decision in summary
    expected_verdicts = {
        "E0_load_and_parity": v_e0,
        "E1a_combinatorial_identity": v_e1a,
        "E1b_usws_schur_coupling": v_e1b,
        "E2_bf16_fwht_zero_drift": v_e2_id,
        "E2a_repro_4b_floor": v_e2a,
        "E2b_fwht_4b_crack_floor": v_e2b_4b,
        "E2b_fwht_3b_transfer": v_e2b_3b,
        "E2c_rem_transfer_and_nulls": v_e2c_tr,
        "E2c_rem_overdose_cliff": v_e2c_cliff,
        "E2d_3b_rtn_wt_nrem": v_e2d,
        "E3a_clean_zero_waste_and_static": v_e3a,
        "E3b_adaptive_passband_defense": v_e3b,
        "E3c_chattering_suppression": v_e3c,
        "E3_zero_drift": v_e3_zd,
    }
    require(summary.get("gate_verdicts") == expected_verdicts, f"Gate verdicts mismatch: {summary.get('gate_verdicts')} != {expected_verdicts}")
    require(str(summary["weights_sha256_before"]) == w_sha_before, "Summary weights_sha256_before mismatch")
    require(str(summary["weights_sha256_after"]) == w_sha_before, "Summary weights_sha256_after mismatch")
    require(summary.get("zero_drift_verified") is True, "Summary zero_drift_verified must be True")

    rec = summary["flagship_4b_release_recommendation"]
    four_bit_pool = sorted(
        [
            ("E2a_c1e_pcwsc_4b", k_c1e, ocr_c1e),
            ("E2a_pcwsc_drq_4b", k_drq, int(e2_arms["E2a_pcwsc_drq_4b"]["ocr"]["correct"])),
            ("E2b_fwht_pcwsc_drq_4b", k_fwht, ocr_fwht),
        ],
        key=lambda x: x[1],
    )
    best_arm, best_kld, best_ocr = four_bit_pool[0]
    require(rec["winner_arm"] == best_arm, f"Winner arm mismatch: {rec['winner_arm']} != {best_arm}")
    require(approx_eq(float(rec["winner_wt2_kld"]), best_kld, 1e-6), "Winner KLD mismatch")
    require(rec["winner_ocr"] == f"{best_ocr}/12", "Winner OCR mismatch")
    require(bool(rec["cracks_0p075_floor"]) == bool(best_kld < 0.075), "cracks_0p075_floor mismatch")
    require(
        approx_eq(float(rec["fwht_improves_over_c1e_pct"]), round((1.0 - k_fwht / max(k_c1e, 1e-9)) * 100.0, 2), 0.02),
        "fwht_improves_over_c1e_pct mismatch",
    )

    return {
        "status": "PASS",
        "prereg_sha256": prereg_sha,
        "weights_sha256": w_sha_before,
        "exact_combinatorics": {
            "pair_frac": f"{exact_pair.numerator}/{exact_pair.denominator}",
            "cond_frac": f"{exact_cond.numerator}/{exact_cond.denominator}",
            "macro_half_pct": round(exact_mh_pct, 4),
        },
        "gate_verdicts": expected_verdicts,
        "winner_4b": {
            "arm": best_arm,
            "wt2_kld": best_kld,
            "ocr": f"{best_ocr}/12",
            "fwht_gain_vs_c1e_pct": round((1.0 - k_fwht / max(k_c1e, 1e-9)) * 100.0, 2),
        },
        "e3_adaptive_pgd": {
            "d9e_only_mean_kl": float(d9e_ad["mean_kl_vs_bf16"]),
            "single_thresh_mean_kl": float(sgl_arm["adaptive_ste_eot_pgd"]["mean_kl_vs_bf16"]),
            "schmitt_mean_kl": float(sch_ad["mean_kl_vs_bf16"]),
            "schmitt_kl_reduction_vs_d9e_pct": round(ad_kl_red, 2),
            "schmitt_clean_fpr": f"{sch_fpr}/12",
            "single_thresh_clean_fpr": f"{sgl_fpr}/12",
            "schmitt_static_latched": f"{sch_stat_latched}/3",
            "schmitt_adaptive_latched": f"{int(sch_ad['latched_count'])}/{int(sch_ad['n_targets'])}",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Strike E Qwen4-35B-A3B sealed H200 receipts.")
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to studies/strike-e-qwen4-35b-moe",
    )
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON summary")
    args = parser.parse_args()

    try:
        res = verify_study(args.study_dir.resolve())
    except (VerificationError, KeyError, TypeError, ValueError) as exc:
        sys.stderr.write(f"VERIFY FAIL: {exc}\n")
        raise SystemExit(1) from exc

    if args.json:
        sys.stdout.write(json.dumps(res, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(
            f"VERIFY PASS | prereg={res['prereg_sha256'][:16]} | weights={res['weights_sha256'][:16]} | "
            f"winner={res['winner_4b']['arm']} ({res['winner_4b']['wt2_kld']:.6f}) | "
            f"verdicts={json.dumps(res['gate_verdicts'], sort_keys=True)}\n"
        )


if __name__ == "__main__":
    main()
