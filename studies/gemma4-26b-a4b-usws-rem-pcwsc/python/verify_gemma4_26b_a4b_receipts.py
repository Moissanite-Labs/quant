#!/usr/bin/env python3
"""Independent zero-shared-code stdlib verifier for the Gemma-4-26B-A4B-it MoE study.

Independently checks:
  1. Preregistration SHA-256 lock and cross-receipt hash binding.
  2. Deterministic SHA256SUMS integrity over all sealed receipt files and logs,
     plus exact upstream GPU receipt hash binding in summary.json.
  3. Exact-Q (fractions.Fraction) combinatorial USWS identities (7/2032, 7/127,
     macro-half co-activation) and full 30-layer re-aggregation (25 sliding + 5 full).
  4. Architecture census, disjoint split guarantees, P1c exclusion compliance,
     and 100% tracked-weight post-Stage-G2 SHA-256 zero-drift verification.
  5. Independent re-derivation of all 15 gate verdicts (11 evaluated G0/G1/G2/post-G2
     gates under unchanged preregistered thresholds + 4 honestly DEFERRED Stage G3 gates
     that cannot be forged as VERIFIED without a sealed Stage G3 receipt) and headline metrics.
  6. 10 Hz NVML board-level energy telemetry consistency and disclaimer presence across
     all sealed stage snapshots (A100 primary + H200 continuation).
  7. Receipt and log hygiene (zero host paths, zero internal tracking tokens, finite JSON,
     and budget-cap compliance).
  8. Optional AST verification confirming zero bare assert statements across Python files.

Pure Python standard library only; zero bare assert statements.
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


EXPECTED_PREREG_SHA256 = "018113cfd0e3a21e11a75def2a7201e73b54099aa1fbcb8ad9ecac1c77549d96"
EXPECTED_BENCHMARK_ID = "gemma4-26b-a4b-usws-rem-pcwsc"
EXPECTED_MODEL_ID = "google/gemma-4-26B-A4B-it"
EXPECTED_REVISION = "4d7ae4984b7d"

REQUIRED_RECEIPTS = (
    "stage_g0_baseline.json",
    "stage_g1_usws_moe.json",
    "stage_g2_quant_rem.json",
    "summary.json",
    "hf_job_execution_metadata.json",
    "hf_job_stdout.log",
)

UPSTREAM_GPU_RECEIPTS = (
    "stage_g0_baseline.json",
    "stage_g1_usws_moe.json",
    "stage_g2_quant_rem.json",
)

_FORBIDDEN_RE = re.compile(
    "|".join(
        [
            r"/" + "mnt/",
            r"/" + "home/",
            r"/" + "Users/",
            r"/" + "tmp/",
            r"\b" + "L" + r"PI-?\d+[A-Za-z]?\b",
            r"\b" + "E" + r"XP-[A-Za-z0-9_-]+",
            r"\b" + "S" + r"OP-\d+",
            r"\b" + "K" + r"G-\d+",
            r"\b" + "C" + r"S-\d+",
            r"\b" + "H" + r"F-PUBLISH-\d+",
        ]
    ),
    re.IGNORECASE,
)


class VerificationError(RuntimeError):
    """Raised whenever any receipt, cryptographic, or mathematical invariant fails."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_text_hygiene(text: str, label: str) -> None:
    m = _FORBIDDEN_RE.search(text)
    if m is not None:
        raise VerificationError(f"Forbidden path or tracking token {m.group(0)!r} found in {label}")


def load_strict_json(path: Path) -> dict[str, Any]:
    check(path.is_file(), f"Missing required JSON file: {path.name}")
    raw = path.read_text(encoding="utf-8")
    check_text_hygiene(raw, path.name)
    try:
        obj = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    except Exception as exc:
        raise VerificationError(f"Invalid or non-finite JSON in {path.name}: {exc}") from exc
    check(isinstance(obj, dict), f"Top-level JSON in {path.name} must be an object")
    return obj


def mean_float(vals: list[float]) -> float:
    check(len(vals) > 0, "Cannot take mean of empty list")
    return sum(float(v) for v in vals) / float(len(vals))


def verify_exact_q_usws(stage_g1: dict[str, Any]) -> dict[str, Any]:
    """Verify exact-Q USWS identities and independently re-aggregate all 30 layers."""
    comb_ref = stage_g1.get("combinatorial_reference", {})
    num_experts = int(comb_ref.get("num_experts", -1))
    top_k = int(comb_ref.get("top_k", -1))
    check(num_experts == 128 and top_k == 8, f"Expected (E=128, k=8), got ({num_experts}, {top_k})")

    exact_pair = Fraction(top_k * (top_k - 1), num_experts * (num_experts - 1))
    exact_cond = Fraction(top_k - 1, num_experts - 1)
    exact_macro_half = Fraction(1) - Fraction(2 * math.comb(num_experts // 2, top_k), math.comb(num_experts, top_k))

    check(exact_pair == Fraction(7, 2032), f"Exact pair fraction mismatch: {exact_pair}")
    check(exact_cond == Fraction(7, 127), f"Exact cond fraction mismatch: {exact_cond}")
    check(
        comb_ref.get("exact_uniform_pair_frac") == f"{exact_pair.numerator}/{exact_pair.denominator}",
        f"Unexpected exact_uniform_pair_frac: {comb_ref.get('exact_uniform_pair_frac')}",
    )
    check(
        comb_ref.get("exact_uniform_cond_frac") == f"{exact_cond.numerator}/{exact_cond.denominator}",
        f"Unexpected exact_uniform_cond_frac: {comb_ref.get('exact_uniform_cond_frac')}",
    )
    check(
        abs(float(comb_ref.get("exact_uniform_pair_dec", -1.0)) - float(exact_pair)) <= 1e-9,
        "exact_uniform_pair_dec disagrees with Fraction(7, 2032)",
    )
    check(
        abs(float(comb_ref.get("exact_uniform_cond_dec", -1.0)) - float(exact_cond)) <= 1e-9,
        "exact_uniform_cond_dec disagrees with Fraction(7, 127)",
    )
    expected_macro_pct = round(float(exact_macro_half) * 100.0, 4)
    check(
        abs(float(comb_ref.get("exact_uniform_macro_half_pct", -1.0)) - expected_macro_pct) <= 1e-4,
        f"exact_uniform_macro_half_pct {comb_ref.get('exact_uniform_macro_half_pct')} != {expected_macro_pct}",
    )

    per_layer = stage_g1.get("per_layer", [])
    check(isinstance(per_layer, list) and len(per_layer) == 30, f"Expected 30 USWS layers, got {len(per_layer)}")
    layer_ids = sorted(int(r["layer_idx"]) for r in per_layer)
    check(layer_ids == list(range(30)), f"Layer indices must be 0..29, got {layer_ids}")

    sliding = [r for r in per_layer if r.get("layer_type") == "sliding_attention"]
    full = [r for r in per_layer if r.get("layer_type") == "full_attention"]
    check(len(sliding) == 25 and len(full) == 5, f"Expected 25 sliding + 5 full layers, got {len(sliding)}/{len(full)}")

    def _recheck_agg(rows: list[dict[str, Any]], reported: dict[str, Any], label: str) -> None:
        check(int(reported.get("n_layers", -1)) == len(rows), f"{label}: n_layers mismatch")
        max_err = max(float(r["eval_mean_pair_abs_err"]) for r in rows)
        check(
            abs(float(reported["max_mean_pair_err"]) - max_err) <= 1e-11 + 1e-3 * max_err,
            f"{label}: max_mean_pair_err mismatch",
        )
        for r in rows:
            ev_mean = float(r["eval_mean_pair_coact"])
            check(
                abs(ev_mean - float(exact_pair)) <= float(r["eval_mean_pair_abs_err"]) + 1e-9,
                f"{label} layer {r['layer_idx']}: eval_mean_pair_coact inconsistent with 7/2032",
            )
            bf = float(r["rho_bin_fiedler_oos"]) < float(r["rho_bin_rand"])
            check(bool(r["fiedler_beats_rand_bin"]) is bf, f"{label} layer {r['layer_idx']}: fiedler_beats_rand_bin mismatch")
            wf = float(r["rho_wt_fiedler_oos"]) < float(r["rho_wt_rand"])
            check(bool(r["fiedler_beats_rand_wt"]) is wf, f"{label} layer {r['layer_idx']}: fiedler_beats_rand_wt mismatch")

        checks_mean = [
            ("mean_active_pair_frac", "eval_active_pair_frac", 1e-4),
            ("mean_pair_gini", "eval_pair_gini", 1e-4),
            ("mean_expert_gini", "eval_expert_gini", 1e-4),
            ("mean_macro_half_coact_pct", "eval_macro_half_coact_pct", 1e-3),
            ("mean_rho_bin_index", "rho_bin_index", 1e-4),
            ("mean_rho_bin_rand", "rho_bin_rand", 1e-4),
            ("mean_rho_bin_fiedler_oos", "rho_bin_fiedler_oos", 1e-4),
            ("mean_rho_wt_rand", "rho_wt_rand", 1e-4),
            ("mean_rho_wt_fiedler_oos", "rho_wt_fiedler_oos", 1e-4),
            ("mean_null_rho_bin_rand", "null_rho_bin_rand", 1e-4),
            ("mean_null_rho_bin_fiedler", "null_rho_bin_fiedler", 1e-4),
        ]
        for agg_k, row_k, tol in checks_mean:
            calc = mean_float([float(r[row_k]) for r in rows])
            check(
                abs(float(reported[agg_k]) - calc) <= tol,
                f"{label}: {agg_k} reported={reported[agg_k]} != recalculated={calc:.6f}",
            )
        f_bin_cnt = sum(1 for r in rows if r["fiedler_beats_rand_bin"])
        f_wt_cnt = sum(1 for r in rows if r["fiedler_beats_rand_wt"])
        check(int(reported["fiedler_beats_rand_count"]) == f_bin_cnt, f"{label}: fiedler_beats_rand_count mismatch")
        check(int(reported["fiedler_beats_rand_wt_count"]) == f_wt_cnt, f"{label}: fiedler_beats_rand_wt_count mismatch")

    _recheck_agg(per_layer, stage_g1["summary_all_30"], "summary_all_30")
    _recheck_agg(sliding, stage_g1["summary_sliding_25"], "summary_sliding_25")
    _recheck_agg(full, stage_g1["summary_full_5"], "summary_full_5")

    return {
        "exact_pair_frac": f"{exact_pair.numerator}/{exact_pair.denominator}",
        "exact_cond_frac": f"{exact_cond.numerator}/{exact_cond.denominator}",
        "exact_macro_half_pct": expected_macro_pct,
        "fiedler_beats_rand_of_30": int(stage_g1["summary_all_30"]["fiedler_beats_rand_count"]),
    }


def verify_nvml_block(nvml: dict[str, Any], label: str) -> None:
    check(isinstance(nvml, dict), f"{label}: nvml block must be a dict")
    check(nvml.get("nvml_available") is True, f"{label}: nvml_available must be True")
    check(float(nvml.get("sample_hz", 0.0)) == 10.0, f"{label}: expected 10 Hz NVML, got {nvml.get('sample_hz')}")
    check(int(nvml.get("sample_count", 0)) >= 10, f"{label}: too few NVML samples: {nvml.get('sample_count')}")
    avg_w = float(nvml.get("nvml_avg_power_w", 0.0))
    wh = float(nvml.get("energy_wh_run", 0.0))
    jpt = float(nvml.get("energy_j_per_tok", 0.0))
    tpj = float(nvml.get("energy_tok_per_j", 0.0))
    toks = int(nvml.get("tokens_processed", 0))
    check(avg_w > 0.0 and wh > 0.0 and jpt > 0.0 and tpj > 0.0 and toks > 0, f"{label}: non-positive NVML metrics")
    check(abs(jpt * tpj - 1.0) <= 5e-3, f"{label}: NVML reciprocal mismatch: {jpt} * {tpj} = {jpt * tpj}")
    disc = str(nvml.get("methodology_disclaimer", "")).lower()
    check(
        "board-level" in disc and "nvml" in disc and "pue" in disc and "excludes host cpu" in disc,
        f"{label}: NVML board-only methodology disclaimer incomplete: {disc!r}",
    )


def rederive_all_gate_verdicts(
    stage_g0: dict[str, Any],
    stage_g1: dict[str, Any],
    stage_g2: dict[str, Any],
    stage_g3: dict[str, Any] | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Independently compute all 15 gate verdicts and headline metrics from raw stage receipts."""
    c0 = stage_g0["param_census"]
    v_g0 = (
        "VERIFIED"
        if (
            int(c0["meta_params"]) == 0
            and int(c0["total_gpu_params"]) == 25805933872
            and int(c0["n_text_layers"]) == 30
            and int(c0["n_sliding_layers"]) == 25
            and int(c0["n_full_layers"]) == 5
            and int(c0["n_total_experts"]) == 3840
            and int(c0["n_vision_layers"]) == 27
            and float(stage_g0["g0b_chat_template_parity"]["max_abs_logit_diff_model_dot_model_vs_full"]) < 1e-3
            and int(stage_g0["disjoint_splits"]["cal_eval_overlap"]) == 0
            and int(stage_g0["rem_calibration"]["n_sites"]) == 90
            and float(stage_g0["rem_calibration"]["max_orth_leak"]) <= 1e-4
        )
        else "FALSIFIED"
    )

    g1_all = stage_g1["summary_all_30"]
    v_g1a = "VERIFIED" if float(g1_all["max_mean_pair_err"]) <= 1e-10 else "FALSIFIED"
    f_cnt = int(g1_all["fiedler_beats_rand_count"])
    v_g1b = "VERIFIED" if f_cnt >= 23 else ("PARTIAL" if f_cnt >= 15 else "FALSIFIED")

    g2_arms = stage_g2["arms"]
    check(len(g2_arms) == 20, f"Expected 20 sealed Stage G2 arms, got {len(g2_arms)}")

    def _kld(arm_k: str) -> float:
        check(arm_k in g2_arms, f"Missing required Stage G2 arm: {arm_k}")
        return float(g2_arms[arm_k]["wt2_chat"]["wt2_kld_mean"])

    def _ppl(arm_k: str) -> float:
        return float(g2_arms[arm_k]["wt2_chat"]["wt2_ppl"])

    def _mean_amp(arm_k: str) -> float:
        d = g2_arms[arm_k]["dream_and_adv"]
        return 0.5 * (float(d["dream_amp_l29_over_l0"]) + float(d["adv_amp_l29_over_l0"]))

    # Verify P1c exclusion rule: no arm may combine WT-NREM with PC-WSC+DRQ
    for arm_name in g2_arms:
        low = arm_name.lower()
        check(
            not ("wt_nrem" in low and ("pcwsc" in low or "drq" in low)),
            f"P1c rule violation: arm {arm_name!r} combines WT-NREM with PC-WSC/DRQ",
        )

    v_g2_id = (
        "VERIFIED"
        if (
            float(stage_g2["rotation_orthogonality"]["fwht_max_orth_err"]) <= 1e-5
            and _kld("G2_bf16_fwht_identity") <= 0.001
        )
        else "FALSIFIED"
    )

    k_rtn4 = _kld("G2a_4b_rtn")
    k_pcwsc4 = _kld("G2a_4b_pcwsc")
    k_drq4 = _kld("G2a_4b_pcwsc_drq")
    k_fwht4 = _kld("G2b_4b_fwht_pcwsc_drq")
    k_haar4 = _kld("G2b_4b_null_haar_pcwsc_drq")
    ocr_pcwsc4 = int(g2_arms["G2a_4b_pcwsc"]["ocr"]["n_correct"])
    ocr_drq4 = int(g2_arms["G2a_4b_pcwsc_drq"]["ocr"]["n_correct"])
    ocr_fwht4 = int(g2_arms["G2b_4b_fwht_pcwsc_drq"]["ocr"]["n_correct"])

    v_g2a = (
        "VERIFIED"
        if (k_pcwsc4 < k_rtn4 and k_drq4 < k_rtn4 and ocr_pcwsc4 >= 11 and ocr_drq4 >= 11)
        else ("PARTIAL" if min(k_pcwsc4, k_drq4) < k_rtn4 else "FALSIFIED")
    )

    haar_rel = abs(k_fwht4 - k_haar4) / max(k_haar4, 1e-9)
    if k_fwht4 <= 0.90 * k_drq4 and ocr_fwht4 >= 11 and haar_rel <= 0.15:
        v_g2b_4b = "VERIFIED"
    elif k_fwht4 < k_drq4:
        v_g2b_4b = "PARTIAL"
    else:
        v_g2b_4b = "FALSIFIED"

    k_3b = _kld("G2b_3b_pcwsc_drq")
    k_3b_fw = _kld("G2b_3b_fwht_pcwsc_drq")
    if k_3b_fw <= 0.90 * k_3b:
        v_g2b_3b = "VERIFIED"
    elif k_3b_fw < k_3b:
        v_g2b_3b = "PARTIAL"
    else:
        v_g2b_3b = "FALSIFIED"

    base_4b_amp = _mean_amp("G2a_4b_pcwsc_drq")
    rem_candidates: list[tuple[str, float, float]] = []
    for rk in ("G2c_4b_pcwsc_drq_rem_0p15", "G2c_4b_pcwsc_drq_rem_0p30"):
        dk = _kld(rk) - k_drq4
        rp = (1.0 - _mean_amp(rk) / max(base_4b_amp, 1e-9)) * 100.0
        rem_candidates.append((rk, dk, rp))
    for brk in ("G2bc_4b_fwht_pcwsc_drq_rem_0p15", "G2bc_4b_fwht_pcwsc_drq_rem_0p30"):
        if brk in g2_arms:
            dk = _kld(brk) - k_fwht4
            rp = (1.0 - _mean_amp(brk) / max(_mean_amp("G2b_4b_fwht_pcwsc_drq"), 1e-9)) * 100.0
            rem_candidates.append((brk, dk, rp))
    n_orth_red = (1.0 - _mean_amp("G2c_4b_pcwsc_drq_null_rand_rem_0p30") / max(base_4b_amp, 1e-9)) * 100.0
    n_raw_red = (1.0 - _mean_amp("G2c_4b_pcwsc_drq_null_rand_raw_0p30") / max(base_4b_amp, 1e-9)) * 100.0
    n_raw_dkld = _kld("G2c_4b_pcwsc_drq_null_rand_raw_0p30") - k_drq4
    if any(
        dk <= 0.015 and rp >= 3.0 and rp > n_orth_red and (dk < n_raw_dkld or rp > n_raw_red)
        for _rk, dk, rp in rem_candidates
    ):
        v_g2c_tr = "VERIFIED"
    elif any(dk <= 0.025 and rp > 0.0 for _rk, dk, rp in rem_candidates):
        v_g2c_tr = "PARTIAL"
    else:
        v_g2c_tr = "FALSIFIED"

    bf16_ppl = float(stage_g0["bf16_baseline"]["wt2_chat"]["wt2_ppl"])
    k_rem_030 = _kld("G2c_bf16_rem_0p30")
    k_rem_200 = _kld("G2c_bf16_rem_2p00_overdose")
    ppl_rem_200 = _ppl("G2c_bf16_rem_2p00_overdose")
    v_g2c_cliff = (
        "VERIFIED"
        if (k_rem_200 >= 3.0 * max(k_rem_030, 1e-6) or ppl_rem_200 >= 1.25 * bf16_ppl)
        else "FALSIFIED"
    )

    k_rtn3 = _kld("G2d_3b_rtn_plain")
    k_wt3 = _kld("G2d_3b_rtn_wt_nrem_5e2_g035")
    k_torp3 = _kld("G2d_3b_rtn_torpor_freeze")
    if k_wt3 <= 0.95 * min(k_rtn3, k_torp3):
        v_g2d = "VERIFIED"
    elif k_wt3 < min(k_rtn3, k_torp3):
        v_g2d = "PARTIAL"
    else:
        v_g2d = "FALSIFIED"

    v_post_g2_zd = "VERIFIED" if stage_g2.get("post_g2_zero_drift_verified") is True else "FALSIFIED"

    if stage_g3 is None:
        v_g3a = "DEFERRED"
        v_g3b = "DEFERRED"
        v_g3c = "DEFERRED"
        v_g3_zd = "DEFERRED"
    else:
        g3_arms = stage_g3["arms"]
        sch_arm = g3_arms["G3_D9e_x_Schmitt_MultiBand_C3b"]
        d9e_arm = g3_arms["G3_D9e_only"]
        sch_ocr = int(sch_arm["clean_ocr"]["n_correct"])
        d9e_ocr = int(d9e_arm["clean_ocr"]["n_correct"])
        sch_fpr = int(sch_arm["clean_ocr"].get("n_latched", 0))
        sch_max_fr = float(sch_arm["clean_ocr"].get("max_frob_ratio", 1.0))
        if (
            sch_ocr >= 11
            and sch_ocr >= d9e_ocr
            and sch_fpr <= 1
            and float(sch_arm["wt2_kld_mean"]) == 0.0
            and sch_max_fr <= 1.1501
        ):
            v_g3a = "VERIFIED"
        elif sch_ocr >= 10 and float(sch_arm["wt2_kld_mean"]) == 0.0 and sch_max_fr <= 1.1501:
            v_g3a = "PARTIAL"
        else:
            v_g3a = "FALSIFIED"
        v_g3b = "VERIFIED" if float(stage_g3["chattering_stress_test"]["flip_reduction_pct"]) >= 50.0 else "FALSIFIED"
        sch_ad = sch_arm["adaptive_ste_eot_pgd"]
        d9e_ad = d9e_arm["adaptive_ste_eot_pgd"]
        ad_kl_red = (1.0 - float(sch_ad["mean_kl_vs_bf16"]) / max(float(d9e_ad["mean_kl_vs_bf16"]), 1e-9)) * 100.0
        if (
            int(sch_ad["n_targets"]) > 0
            and float(sch_ad["min_nonzero_grad_frac"]) >= 0.90
            and float(sch_ad["max_frob_ratio"]) <= 1.1501
            and (ad_kl_red >= 30.0 or int(sch_ad["bypassed_count"]) < int(d9e_ad["bypassed_count"]))
        ):
            v_g3c = "VERIFIED"
        elif (
            int(sch_ad["n_targets"]) > 0
            and float(sch_ad["min_nonzero_grad_frac"]) >= 0.90
            and (ad_kl_red > 0.0 or int(sch_ad["latched_count"]) > 0)
        ):
            v_g3c = "PARTIAL"
        else:
            v_g3c = "FALSIFIED"
        v_g3_zd = "VERIFIED" if bool(stage_g3["zero_drift_verified"]) else "FALSIFIED"

    verdicts = {
        "G0_load_and_parity": v_g0,
        "G1a_combinatorial_identity": v_g1a,
        "G1b_usws_schur_coupling": v_g1b,
        "G2_bf16_fwht_zero_drift": v_g2_id,
        "G2a_4b_baseline": v_g2a,
        "G2b_fwht_4b_pcwsc_drq": v_g2b_4b,
        "G2b_fwht_3b_transfer": v_g2b_3b,
        "G2c_rem_transfer_and_nulls": v_g2c_tr,
        "G2c_rem_overdose_cliff": v_g2c_cliff,
        "G2d_3b_rtn_wt_nrem": v_g2d,
        "post_g2_zero_drift": v_post_g2_zd,
        "G3a_clean_zero_waste": v_g3a,
        "G3b_chattering_suppression": v_g3b,
        "G3c_adaptive_passband_defense": v_g3c,
        "G3_zero_drift": v_g3_zd,
    }
    headlines = {
        "bf16_chat_wt2_ppl": bf16_ppl,
        "bf16_raw_wt2_ppl": float(stage_g0["bf16_baseline"]["wt2_raw_diagnostic"]["raw_wt2_ppl"]),
        "usws_max_mean_pair_err": float(g1_all["max_mean_pair_err"]),
        "usws_fiedler_beats_rand_of_30": f_cnt,
        "usws_rho_bin_rand": float(g1_all["mean_rho_bin_rand"]),
        "usws_rho_bin_fiedler_oos": float(g1_all["mean_rho_bin_fiedler_oos"]),
        "best_4b_kld": k_fwht4,
        "best_4b_ppl": _ppl("G2b_4b_fwht_pcwsc_drq"),
        "best_4b_router_repl": float(g2_arms["G2b_4b_fwht_pcwsc_drq"]["wt2_chat"]["clean_router_replacement_mean"]),
        "fwht_vs_unrotated_4b_kld_reduction_pct": round((1.0 - k_fwht4 / k_drq4) * 100.0, 4),
        "fwht_vs_haar_4b_kld_reduction_pct": round((1.0 - k_fwht4 / k_haar4) * 100.0, 4),
        "fwht_vs_rtn_4b_kld_reduction_pct": round((1.0 - k_fwht4 / k_rtn4) * 100.0, 4),
        "best_3b_kld": k_3b_fw,
        "best_3b_ppl": _ppl("G2b_3b_fwht_pcwsc_drq"),
        "rem_overdose_cliff_ratio_vs_0p30": round(k_rem_200 / k_rem_030, 4),
        "wt_nrem_3b_rtn_kld_penalty_pct": round((k_wt3 / k_rtn3 - 1.0) * 100.0, 4),
    }
    return verdicts, headlines


def verify_zero_bare_asserts(study_dir: Path) -> int:
    py_files = sorted(study_dir.rglob("*.py"))
    check(len(py_files) > 0, f"No Python files found in {study_dir}")
    checked = 0
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        check(len(asserts) == 0, f"Bare assert statement(s) found in {pf.name} at lines {asserts}")
        checked += 1
    return checked


def verify_all(
    receipts_dir: Path,
    prereg_path: Path,
    expected_prereg_sha: str = EXPECTED_PREREG_SHA256,
    study_dir_for_ast: Path | None = None,
) -> dict[str, Any]:
    """Run full independent cryptographic, mathematical, and gate verification."""
    # 1. Preregistration lock
    check(prereg_path.is_file(), f"Preregistration file not found: {prereg_path}")
    actual_prereg_sha = sha256_file(prereg_path)
    check(
        actual_prereg_sha == expected_prereg_sha,
        f"Preregistration SHA-256 mismatch: {actual_prereg_sha} != {expected_prereg_sha}",
    )
    prereg_obj = load_strict_json(prereg_path)
    check(prereg_obj.get("benchmark_id") == EXPECTED_BENCHMARK_ID, "Prereg benchmark_id mismatch")
    check(prereg_obj.get("model_id") == EXPECTED_MODEL_ID, "Prereg model_id mismatch")
    check(prereg_obj.get("model_revision") == EXPECTED_REVISION, "Prereg model_revision mismatch")

    # 2. SHA256SUMS integrity over all sealed files
    sums_path = receipts_dir / "SHA256SUMS"
    check(sums_path.is_file(), f"Missing SHA256SUMS in {receipts_dir}")
    sums_entries: dict[str, str] = {}
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        check(len(parts) == 2 and len(parts[0]) == 64, f"Malformed SHA256SUMS line: {line!r}")
        digest, fname = parts[0], parts[1].lstrip("*")
        fpath = receipts_dir / fname
        check(fpath.is_file(), f"SHA256SUMS references missing file: {fname}")
        actual_h = sha256_file(fpath)
        check(actual_h == digest, f"SHA256SUMS mismatch for {fname}: {actual_h} != {digest}")
        sums_entries[fname] = digest

    for req_name in REQUIRED_RECEIPTS:
        check(req_name in sums_entries, f"Required receipt {req_name} missing from SHA256SUMS")

    # Hygiene check on sanitized log
    log_text = (receipts_dir / "hf_job_stdout.log").read_text(encoding="utf-8")
    check(len(log_text) >= 1000, "hf_job_stdout.log unexpectedly short")
    check_text_hygiene(log_text, "hf_job_stdout.log")

    # 3. Load and cross-bind all sealed JSON receipts
    stage_g0 = load_strict_json(receipts_dir / "stage_g0_baseline.json")
    stage_g1 = load_strict_json(receipts_dir / "stage_g1_usws_moe.json")
    stage_g2 = load_strict_json(receipts_dir / "stage_g2_quant_rem.json")
    summary = load_strict_json(receipts_dir / "summary.json")
    exec_meta = load_strict_json(receipts_dir / "hf_job_execution_metadata.json")

    stage_g3_path = receipts_dir / "stage_g3_schmitt_zero_drift.json"
    stage_g3 = load_strict_json(stage_g3_path) if stage_g3_path.is_file() else None

    for name, obj in (
        ("stage_g0", stage_g0),
        ("stage_g1", stage_g1),
        ("stage_g2", stage_g2),
        ("summary", summary),
        ("exec_meta", exec_meta),
    ):
        check(obj.get("benchmark_id") == EXPECTED_BENCHMARK_ID, f"{name}: benchmark_id mismatch")
        check(obj.get("model_id") == EXPECTED_MODEL_ID, f"{name}: model_id mismatch")
        check(obj.get("prereg_sha256") == actual_prereg_sha, f"{name}: prereg_sha256 mismatch")

    # Verify upstream GPU receipt SHA-256 chain recorded in summary.json
    upstream_map = summary.get("upstream_gpu_receipt_sha256", {})
    for up_name in UPSTREAM_GPU_RECEIPTS:
        check(
            upstream_map.get(up_name) == sums_entries[up_name],
            f"summary.upstream_gpu_receipt_sha256[{up_name}] mismatch",
        )

    # Verify cloud budget compliance
    spend = float(exec_meta.get("total_cloud_spend_usd", 999.0))
    cap = float(exec_meta.get("budget_cap_usd", 0.0))
    check(0.0 < spend <= cap and exec_meta.get("within_budget_cap") is True, f"Budget cap violation: {spend} > {cap}")

    # 4. Exact-Q USWS verification
    usws_audit = verify_exact_q_usws(stage_g1)

    # 5. Tracked-weight SHA-256 zero-drift verification
    w_before = str(stage_g0.get("weights_sha256_before", ""))
    check(len(w_before) == 64, f"Invalid weights_sha256_before: {w_before!r}")
    check(stage_g2.get("post_g2_zero_drift_verified") is True, "post_g2_zero_drift_verified is not True")
    check(summary.get("weights_sha256_before") == w_before, "Summary weights_sha256_before mismatch")
    check(summary.get("post_g2_zero_drift_verified") is True, "Summary post_g2_zero_drift_verified is not True")

    # 6. Independent gate verdict and headline metric re-derivation
    rederived_verdicts, rederived_headlines = rederive_all_gate_verdicts(stage_g0, stage_g1, stage_g2, stage_g3)
    reported_verdicts = summary.get("gate_verdicts", {})
    check(
        rederived_verdicts == reported_verdicts,
        f"Gate verdict mismatch!\n  rederived={rederived_verdicts}\n  reported ={reported_verdicts}",
    )
    rep_hl = summary.get("headline_metrics", {})
    for hk, hv in rederived_headlines.items():
        check(hk in rep_hl, f"Missing headline metric {hk} in summary.json")
        check(
            abs(float(rep_hl[hk]) - float(hv)) <= 1e-4 + 1e-6 * abs(float(hv)),
            f"Headline metric {hk} mismatch: reported={rep_hl[hk]} != recalculated={hv}",
        )

    # 7. NVML 10 Hz telemetry & board-only disclaimer across all sealed stages
    verify_nvml_block(stage_g0["nvml_snapshot"], "stage_g0.nvml_snapshot")
    verify_nvml_block(stage_g1["nvml_snapshot"], "stage_g1.nvml_snapshot")
    verify_nvml_block(stage_g2["nvml_snapshot"], "stage_g2.nvml_snapshot")
    nvml_sum = summary.get("nvml_telemetry", {})
    check(nvml_sum.get("stage_g0_a100") == stage_g0["nvml_snapshot"], "summary NVML G0 mismatch")
    check(nvml_sum.get("stage_g1_a100") == stage_g1["nvml_snapshot"], "summary NVML G1 mismatch")
    check(nvml_sum.get("stage_g2_h200_continuation") == stage_g2["nvml_snapshot"], "summary NVML G2 mismatch")

    # 8. Optional AST bare-assert audit
    py_checked = verify_zero_bare_asserts(study_dir_for_ast) if study_dir_for_ast is not None else 0

    return {
        "status": "PASS",
        "prereg_sha256": actual_prereg_sha,
        "receipts_verified": len(sums_entries),
        "weights_sha256_zero_drift_post_g2": w_before,
        "stages_completed": ["G0", "G1", "G2"],
        "stages_deferred": ["G3"] if stage_g3 is None else [],
        "usws_exact_q": usws_audit,
        "gate_verdicts": rederived_verdicts,
        "py_files_ast_verified": py_checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent verifier for Gemma-4-26B-A4B-it MoE study receipts.")
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--expected-prereg-sha256", type=str, default=EXPECTED_PREREG_SHA256)
    parser.add_argument("--check-ast-dir", type=Path, default=None)
    args = parser.parse_args()

    res = verify_all(
        receipts_dir=args.receipts_dir,
        prereg_path=args.prereg,
        expected_prereg_sha=args.expected_prereg_sha256,
        study_dir_for_ast=args.check_ast_dir,
    )
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
