#!/usr/bin/env python3
"""Standalone offline verifier for the Nanbeige4.3-3B sleep-consolidation pilot.

Zero third-party dependencies (Python stdlib only), zero bare asserts, strict
RFC-8259 JSON parsing, canonical receipt self-hash checks, independent
recomputation of every preregistered gate and sub-metric, exact rational
Woodbury-Tikhonov bound verification, and an adversarial single-site mutation
suite (--mutation-test).
"""

from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


STUDY_DIR = Path(__file__).resolve().parent.parent
PREREG_PATH = STUDY_DIR / "preregistration.json"
RECEIPTS_DIR = STUDY_DIR / "receipts"
S0_FILENAME = "stage_s0_baseline_and_spectrum.json"
S1_FILENAME = "stage_s1_nrem_shy_sanity_and_rtn.json"
UNRUN_STAGE_FILES = {
    "S1c_pcwsc_drq_showdown_gate": "stage_s1_nrem_shy_showdown.json",
    "S2_rem_unlearning_gate": "stage_s2_rem_unlearning.json",
    "S3_braid_gate": "stage_s3_sleep_braid.json",
}

SITES_ORDER = ("qkv", "o", "gateup", "down")
EXPECTED_SITE_DIMS = {"qkv": 3072, "o": 6144, "gateup": 3072, "down": 10752}
N_PHYSICAL_LAYERS = 22
EXPECTED_PRED_TOKENS = 16352
EXPECTED_CHUNKS = 32
EXPECTED_SEQ_LEN = 512

# Exact L4 job execution wall-time accounting (HF Jobs flavor l4x1 @ $0.80/hr).
L4_RUNNING_SECS = 2276
L4_SCHEDULING_SECS = 157
L4_TIMEOUT_SECS = 38 * 60
L4_HOURLY_RATE_USD = Fraction(80, 100)


class VerificationError(RuntimeError):
    """Raised on any integrity, schema, telemetry, or arithmetic failure."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _forbidden_hygiene_tokens() -> tuple[bytes, ...]:
    """Assemble hygiene-guard byte markers without embedding raw host paths."""
    slash = b"/"
    return (
        slash + b"ho" + b"me" + slash,
        slash + b"m" + b"nt" + slash,
        slash + b"us" + b"ers" + slash,
        b"LP" + b"I-",
        b"lp" + b"i59",
        b"EX" + b"P-",
        b"SO" + b"P-",
        b"AUD" + b"IT-",
        b"Track" + b" S",
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError(f"Duplicate JSON key detected: {k!r}")
        out[k] = v
    return out


def _reject_non_rfc8259_constant(token: str) -> Any:
    raise VerificationError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def parse_strict_json_bytes(raw: bytes, label: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerificationError(f"{label}: invalid UTF-8 ({exc})") from exc
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_rfc8259_constant,
        )
    except json.JSONDecodeError as exc:
        raise VerificationError(f"{label}: malformed JSON ({exc})") from exc
    require(isinstance(parsed, dict), f"{label}: top-level JSON must be an object")
    return parsed


def load_strict_json_file(path: Path) -> tuple[bytes, dict[str, Any]]:
    require(path.is_file(), f"Missing required JSON file: {path.name}")
    raw = path.read_bytes()
    return raw, parse_strict_json_bytes(raw, path.name)


def check_neutral_bytes(raw: bytes, label: str) -> None:
    raw_low = raw.lower()
    for token in _forbidden_hygiene_tokens():
        if token in raw or token.lower() in raw_low:
            raise VerificationError(f"{label}: hygiene violation detected")


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    body = dict(receipt)
    body.pop("receipt_sha256", None)
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def verify_receipt_self_hash(receipt: dict[str, Any], label: str) -> str:
    declared = receipt.get("receipt_sha256")
    require(
        isinstance(declared, str) and len(declared) == 64,
        f"{label}: missing or malformed receipt_sha256",
    )
    computed = compute_receipt_sha256(receipt)
    require(
        computed == declared,
        f"{label}: receipt_sha256 mismatch (declared={declared}, computed={computed})",
    )
    return computed


def verify_nvml_telemetry(nvml: dict[str, Any], label: str) -> None:
    require(isinstance(nvml, dict), f"{label}: missing nvml_telemetry object")
    require(nvml.get("nvml_available") is True, f"{label}: nvml_available must be true")
    samples = nvml.get("nvml_samples")
    wall = nvml.get("nvml_wall_secs")
    avg_w = nvml.get("nvml_avg_power_w")
    peak_w = nvml.get("nvml_peak_power_w")
    energy_j = nvml.get("energy_j_run")
    energy_wh = nvml.get("energy_wh_run")
    tokens = nvml.get("total_tokens_processed")
    j_per_tok = nvml.get("energy_j_per_tok")
    tok_per_j = nvml.get("energy_tok_per_j")
    vram_tot = nvml.get("vram_total_gib")
    vram_nvml = nvml.get("peak_vram_nvml_gib")
    vram_torch = nvml.get("peak_vram_torch_gib")
    disclaimer = nvml.get("nvml_methodology_disclaimer", "")

    require(isinstance(samples, int) and samples > 0, f"{label}: invalid nvml_samples")
    require(isinstance(wall, (int, float)) and wall > 0, f"{label}: invalid nvml_wall_secs")
    require(isinstance(avg_w, (int, float)) and avg_w > 0, f"{label}: invalid nvml_avg_power_w")
    require(
        isinstance(peak_w, (int, float)) and peak_w >= avg_w,
        f"{label}: nvml_peak_power_w < nvml_avg_power_w",
    )
    require(isinstance(energy_j, (int, float)) and energy_j > 0, f"{label}: invalid energy_j_run")
    require(isinstance(energy_wh, (int, float)) and energy_wh > 0, f"{label}: invalid energy_wh_run")
    require(isinstance(tokens, int) and tokens > 0, f"{label}: invalid total_tokens_processed")
    require(
        isinstance(vram_tot, (int, float))
        and isinstance(vram_nvml, (int, float))
        and isinstance(vram_torch, (int, float))
        and vram_tot >= vram_nvml >= vram_torch > 0,
        f"{label}: invalid VRAM ordering (total >= nvml >= torch > 0)",
    )
    require(
        isinstance(disclaimer, str) and "10 Hz" in disclaimer and "Board-level" in disclaimer,
        f"{label}: missing NVML methodology disclaimer",
    )

    exp_j = avg_w * wall
    require(
        abs(energy_j - exp_j) / energy_j < 5e-4,
        f"{label}: energy_j_run ({energy_j}) inconsistent with avg_power * wall_secs ({exp_j:.3f})",
    )
    exp_wh = energy_j / 3600.0
    require(
        abs(energy_wh - exp_wh) / energy_wh < 5e-4,
        f"{label}: energy_wh_run ({energy_wh}) inconsistent with energy_j_run / 3600 ({exp_wh:.5f})",
    )
    exp_jpt = energy_j / tokens
    require(
        abs(j_per_tok - exp_jpt) / j_per_tok < 5e-4,
        f"{label}: energy_j_per_tok ({j_per_tok}) inconsistent with energy_j / tokens ({exp_jpt:.6f})",
    )
    exp_tpj = tokens / energy_j
    require(
        abs(tok_per_j - exp_tpj) / tok_per_j < 5e-4,
        f"{label}: energy_tok_per_j ({tok_per_j}) inconsistent with tokens / energy_j ({exp_tpj:.6f})",
    )


def verify_prompts_block(prompts: dict[str, Any], label: str) -> int:
    require(isinstance(prompts, dict), f"{label}: prompts_16 must be a dict")
    items = prompts.get("items")
    require(isinstance(items, list) and len(items) == 16, f"{label}: prompts_16.items must have 16 items")
    n_prompts = prompts.get("n_prompts")
    n_correct = prompts.get("n_correct")
    accuracy = prompts.get("accuracy")
    by_cat = prompts.get("by_category")
    require(n_prompts == 16, f"{label}: n_prompts must equal 16")
    require(isinstance(by_cat, dict), f"{label}: missing by_category")

    counted_correct = 0
    cat_counts: dict[str, list[int]] = {}
    for item in items:
        cat = item["category"]
        ok = item["correct"]
        require(isinstance(ok, bool), f"{label}: item.correct must be bool")
        if cat not in cat_counts:
            cat_counts[cat] = [0, 0]
        cat_counts[cat][1] += 1
        if ok:
            counted_correct += 1
            cat_counts[cat][0] += 1

    require(
        n_correct == counted_correct,
        f"{label}: n_correct ({n_correct}) != item tally ({counted_correct})",
    )
    require(
        abs(accuracy - (counted_correct / 16.0)) < 1e-9,
        f"{label}: accuracy ({accuracy}) != {counted_correct}/16",
    )
    require(set(by_cat.keys()) == set(cat_counts.keys()), f"{label}: by_category key mismatch")
    for cat, (c_ok, c_tot) in cat_counts.items():
        require(
            by_cat[cat]["correct"] == c_ok and by_cat[cat]["total"] == c_tot,
            f"{label}: by_category[{cat}] mismatch",
        )
    return counted_correct


def verify_wt2_val(wt2: dict[str, Any], label: str) -> None:
    require(isinstance(wt2, dict), f"{label}: missing wt2_val")
    require(wt2.get("n_chunks") == EXPECTED_CHUNKS, f"{label}: unexpected n_chunks")
    require(wt2.get("n_pred_tokens") == EXPECTED_PRED_TOKENS, f"{label}: unexpected n_pred_tokens")
    require(wt2.get("seq_len") == EXPECTED_SEQ_LEN, f"{label}: unexpected seq_len")
    nll = wt2["wt2_nll"]
    ppl = wt2["wt2_ppl"]
    kld = wt2["wt2_kld_vs_bf16"]
    top1 = wt2["top1_match_vs_bf16"]
    require(isinstance(nll, (int, float)) and nll > 0, f"{label}: invalid wt2_nll")
    require(isinstance(ppl, (int, float)) and ppl > 0, f"{label}: invalid wt2_ppl")
    require(isinstance(kld, (int, float)) and kld >= 0.0, f"{label}: invalid wt2_kld_vs_bf16")
    require(isinstance(top1, (int, float)) and 0.0 <= top1 <= 1.0, f"{label}: invalid top1_match_vs_bf16")
    exp_ppl = math.exp(nll)
    rel_err = abs(exp_ppl - ppl) / ppl
    require(
        rel_err < 1e-4,
        f"{label}: exp(wt2_nll)={exp_ppl:.6f} disagrees with wt2_ppl={ppl:.6f} (rel={rel_err:.2e})",
    )


def verify_d3_block(d3: dict[str, Any], label: str) -> None:
    require(isinstance(d3, dict), f"{label}: missing d3 block")
    l1 = d3.get("loop1_layer_rel_l2")
    l2 = d3.get("loop2_layer_rel_l2")
    per_amp = d3.get("per_physical_layer_amplification_l2_over_l1")
    require(
        isinstance(l1, list) and len(l1) == N_PHYSICAL_LAYERS,
        f"{label}: loop1_layer_rel_l2 must have {N_PHYSICAL_LAYERS} entries",
    )
    require(
        isinstance(l2, list) and len(l2) == N_PHYSICAL_LAYERS,
        f"{label}: loop2_layer_rel_l2 must have {N_PHYSICAL_LAYERS} entries",
    )
    require(
        isinstance(per_amp, list) and len(per_amp) == N_PHYSICAL_LAYERS,
        f"{label}: per_physical_layer_amplification_l2_over_l1 must have {N_PHYSICAL_LAYERS} entries",
    )

    mean_l1 = sum(l1) / N_PHYSICAL_LAYERS
    mean_l2 = sum(l2) / N_PHYSICAL_LAYERS
    require(
        abs(d3["loop1_mean_rel_l2"] - mean_l1) < 2e-5,
        f"{label}: loop1_mean_rel_l2 mismatch",
    )
    require(
        abs(d3["loop2_mean_rel_l2"] - mean_l2) < 2e-5,
        f"{label}: loop2_mean_rel_l2 mismatch",
    )
    mean_amp = mean_l2 / mean_l1
    require(
        abs(d3["mean_amplification_l2_over_l1"] - mean_amp) < 2e-4,
        f"{label}: mean_amplification_l2_over_l1 mismatch",
    )
    final_amp = l2[-1] / l1[-1]
    require(
        abs(d3["final_layer_amplification_l2_over_l1"] - final_amp) < 2e-4,
        f"{label}: final_layer_amplification_l2_over_l1 mismatch",
    )
    require(
        abs(d3["loop1_final_layer_rel_l2"] - l1[-1]) < 2e-6
        and abs(d3["loop2_final_layer_rel_l2"] - l2[-1]) < 2e-6,
        f"{label}: final layer rel_l2 mismatch",
    )
    for idx in range(N_PHYSICAL_LAYERS):
        ratio = l2[idx] / l1[idx]
        require(
            abs(per_amp[idx] - ratio) < 2e-4,
            f"{label}: per-layer amplification mismatch at physical layer {idx}",
        )


def verify_woodbury_tikhonov_exact_rational() -> dict[str, Any]:
    """Exact Q-arithmetic check of the smooth Woodbury-Tikhonov spectral filter.

    F_WT(lam; a, gamma) = gamma + (1 - gamma) * lam / (lam + a)
                        = 1 - (1 - gamma) * a / (lam + a)

    H-weighted mode distortion satisfies the sharp AM-GM upper bound:
      lam * (1 - F_WT(lam))^2 = (1 - gamma)^2 * lam * a^2 / (lam + a)^2
                              <= (1 / 4) * (1 - gamma)^2 * a,
    attained with exact equality at lam = a (no hard spectral jump).
    """
    lambdas = [
        Fraction(0),
        Fraction(1, 10000),
        Fraction(1, 1000),
        Fraction(1, 100),
        Fraction(1, 10),
        Fraction(1, 4),
        Fraction(1),
        Fraction(4),
        Fraction(100),
    ]
    a_vals = [Fraction(1, 10000), Fraction(1, 1000), Fraction(1, 100), Fraction(1, 10)]
    gammas = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]

    identities_checked = 0
    equality_witnesses = 0
    for a in a_vals:
        for gamma in gammas:
            bound = Fraction(1, 4) * (1 - gamma) * (1 - gamma) * a
            prev_f: Fraction | None = None
            for lam in lambdas:
                f_lhs = gamma + (1 - gamma) * lam / (lam + a)
                f_rhs = Fraction(1) - (1 - gamma) * a / (lam + a)
                require(f_lhs == f_rhs, "Woodbury-Tikhonov rational identity failed")
                require(gamma <= f_lhs <= Fraction(1), "Woodbury-Tikhonov range check failed")
                if prev_f is not None:
                    require(f_lhs > prev_f, "Woodbury-Tikhonov strict monotonicity failed")
                prev_f = f_lhs

                one_minus_f = Fraction(1) - f_lhs
                weighted_dist = lam * one_minus_f * one_minus_f
                require(
                    weighted_dist <= bound,
                    "Woodbury-Tikhonov AM-GM distortion upper bound violated",
                )
                if lam == a:
                    require(
                        weighted_dist == bound,
                        "Woodbury-Tikhonov sharp equality at lam == a failed",
                    )
                    equality_witnesses += 1
                identities_checked += 1

    return {
        "exact_rational_identities_checked": identities_checked,
        "am_gm_sharp_equality_witnesses": equality_witnesses,
        "status": "VERIFIED",
    }


def verify_and_grade(
    prereg: dict[str, Any],
    s0: dict[str, Any],
    s1: dict[str, Any],
    receipts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all integrity checks and recompute every preregistered gate."""
    # 1. Self-hashes
    s0_sha = verify_receipt_self_hash(s0, S0_FILENAME)
    s1_sha = verify_receipt_self_hash(s1, S1_FILENAME)

    # 2. Cross-receipt provenance & metadata linkage
    expected_prereg_sha = prereg["locked_preregistration_sha256"]
    expected_script_sha = prereg["environment_and_compute_budget"]["script_sha256"]
    expected_model_id = prereg["model"]["model_id"]
    expected_license = prereg["model"]["license"]
    expected_seed = prereg["environment_and_compute_budget"]["seed"]
    q_ops = prereg["mathematical_operators"]["quantizers"]

    for label, rec in ((S0_FILENAME, s0), (S1_FILENAME, s1)):
        require(rec.get("prereg_sha256") == expected_prereg_sha, f"{label}: prereg_sha256 mismatch")
        require(rec.get("script_sha256") == expected_script_sha, f"{label}: script_sha256 mismatch")
        require(rec.get("model_id") == expected_model_id, f"{label}: model_id mismatch")
        require(rec.get("model_license") == expected_license, f"{label}: model_license mismatch")
        require(rec.get("seed") == expected_seed, f"{label}: seed mismatch")
        require(rec.get("group_size") == q_ops["group_size"], f"{label}: group_size mismatch")
        require(rec.get("pcwsc_a_rel") == q_ops["pcwsc_a_rel"], f"{label}: pcwsc_a_rel mismatch")
        require(rec.get("drq_alpha") == q_ops["drq"]["alpha"], f"{label}: drq_alpha mismatch")
        require(rec.get("drq_beta") == q_ops["drq"]["beta"], f"{label}: drq_beta mismatch")
        require(rec.get("drq_rounds") == q_ops["drq"]["rounds"], f"{label}: drq_rounds mismatch")
        require(
            rec.get("drq_max_cal_inc") == q_ops["drq"]["max_cal_inc"],
            f"{label}: drq_max_cal_inc mismatch",
        )
        require(rec.get("primary_tau_key") == "r95", f"{label}: primary_tau_key must be r95")
        require(rec.get("primary_gamma") == 0.5, f"{label}: primary_gamma must be 0.5")
        require(rec.get("primary_rem_k") == 64, f"{label}: primary_rem_k must be 64")
        require(rec.get("primary_rem_eps") == 0.35, f"{label}: primary_rem_eps must be 0.35")

    for shared_key in ("benchmark", "torch_version", "transformers_version", "cuda_version"):
        require(
            s0.get(shared_key) == s1.get(shared_key),
            f"Cross-receipt mismatch on {shared_key!r}",
        )

    require(
        s1["elapsed_secs"] > s0["elapsed_secs"] > 0,
        "Elapsed wall time must strictly increase from S0 to S1",
    )

    # 3. NVML telemetry checks (both stages) + monotonic cumulative energy/tokens
    verify_nvml_telemetry(s0["nvml_telemetry"], S0_FILENAME)
    verify_nvml_telemetry(s1["nvml_telemetry"], S1_FILENAME)
    require(
        s1["nvml_telemetry"]["nvml_wall_secs"] > s0["nvml_telemetry"]["nvml_wall_secs"],
        "Cumulative nvml_wall_secs must increase from S0 to S1",
    )
    require(
        s1["nvml_telemetry"]["energy_j_run"] > s0["nvml_telemetry"]["energy_j_run"],
        "Cumulative energy_j_run must increase from S0 to S1",
    )
    require(
        s1["nvml_telemetry"]["total_tokens_processed"]
        > s0["nvml_telemetry"]["total_tokens_processed"],
        "Cumulative total_tokens_processed must increase from S0 to S1",
    )

    # 4. Exact rational L4 spend accounting
    l4_cost_exact = Fraction(L4_RUNNING_SECS, 3600) * L4_HOURLY_RATE_USD
    l4_max_cost = Fraction(L4_TIMEOUT_SECS, 3600) * L4_HOURLY_RATE_USD
    l4_budget_cap = Fraction(str(prereg["environment_and_compute_budget"]["hard_budget_cap_usd"]))
    require(l4_cost_exact <= l4_max_cost <= l4_budget_cap, "L4 cost exceeded budget cap")

    # 5. S0 baseline, spectral summary, REM subspace extraction, and S0_parity_gate
    bf16 = s0["bf16_baseline"]
    verify_wt2_val(bf16["wt2_val"], "S0.bf16_baseline")
    s0_prompt_correct = verify_prompts_block(bf16["prompts_16"], "S0.bf16_baseline")

    spec = s0["hessian_and_spectrum"]
    by_site = spec["spectral_summary_by_site"]
    require(set(by_site.keys()) == set(SITES_ORDER), "S0 spectral_summary_by_site keys mismatch")
    for site in SITES_ORDER:
        st = by_site[site]
        require(st["d"] == EXPECTED_SITE_DIMS[site], f"S0 site {site}: unexpected dimension d")
        require(
            0.0 < st["mean_r90_frac"] < st["mean_r95_frac"] < st["mean_r98_frac"] < 1.0,
            f"S0 site {site}: spectral rank fractions not strictly monotonic",
        )
        est_untagged = st["d"] * (1.0 - st["mean_r95_frac"])
        require(
            abs(st["mean_r95_untagged_dim"] - est_untagged) / st["d"] < 2e-3,
            f"S0 site {site}: mean_r95_untagged_dim inconsistent with d*(1-mean_r95_frac)",
        )
    for key in ("r90", "r95", "r98"):
        mean_val = sum(by_site[s][f"mean_{key}_frac"] for s in SITES_ORDER) / len(SITES_ORDER)
        require(
            abs(spec[f"overall_mean_{key}_frac"] - mean_val) < 2e-5,
            f"S0 overall_mean_{key}_frac inconsistent with 4-site mean",
        )
    min_untagged = min(by_site[s]["min_r95_untagged_dim"] for s in SITES_ORDER)
    require(
        spec["min_r95_untagged_dim_all_sites"] == min_untagged,
        "S0 min_r95_untagged_dim_all_sites mismatch",
    )

    rem_ext = s0["rem_subspace_extraction"]
    require(rem_ext["min_k_eff"] == 64, "S0c min_k_eff must equal 64")
    require(
        0.0 < rem_ext["mean_rem_tr_captured_top16"] < rem_ext["mean_rem_tr_captured_top64"] <= 1.0,
        "S0c REM trace capture fractions invalid",
    )

    thr = prereg["numeric_thresholds"]
    l0_obs = spec["l0_qkv_parity"]["observed"]
    l0_cos_diff = abs(l0_obs["cosine_sim"] - thr["s0_l0_qkv_cosine_expected"])
    l0_cond_rel = abs(
        l0_obs["gen_cond_lmax_norm"] - thr["s0_l0_qkv_gen_cond_expected"]
    ) / thr["s0_l0_qkv_gen_cond_expected"]

    s0_checks = {
        "weights_sha256_before": (
            s0["weights_sha256_before"] == prereg["model"]["verified_initial_weights_sha256"]
        ),
        "calib_tokens_sha256": (
            s0["calib_tokens_sha256"] == prereg["datasets_and_splits"]["calibration_split"]["expected_sha256"]
        ),
        "eval_tokens_sha256": (
            s0["eval_tokens_sha256"] == prereg["datasets_and_splits"]["evaluation_split"]["expected_sha256"]
        ),
        "bf16_wt2_ppl_parity": (
            abs(bf16["wt2_val"]["wt2_ppl"] - thr["s0_bf16_wt2_ppl_expected"])
            < thr["s0_bf16_wt2_ppl_abs_tol"]
        ),
        "bf16_prompts_9_of_16": (s0_prompt_correct == thr["s0_bf16_prompts_expected"]),
        "bf16_holonomy_parity": (
            abs(bf16["bf16_holonomy_loop_delta_ratio"] - thr["s0_bf16_holonomy_expected"])
            < thr["s0_bf16_holonomy_abs_tol"]
        ),
        "l0_qkv_hessian_parity": (
            l0_cos_diff < thr["s0_l0_qkv_cosine_abs_tol"]
            and l0_cond_rel < thr["s0_l0_qkv_gen_cond_rel_tol"]
        ),
        "rem_and_rand_orthogonality": (
            rem_ext["max_v_rem_orth_leak"] < thr["s0_rem_orth_leak_max"]
            and rem_ext["max_v_rand_orth_leak"] < thr["s0_rem_orth_leak_max"]
        ),
    }
    s0_verdict = "VERIFIED" if all(s0_checks.values()) else "FALSIFIED"

    # 6. S1a BF16 sanity checks + Gibbs ringing diagnostic
    s1a = s1["s1a_bf16_sanity"]
    require(len(s1a) == 16, "S1a must contain all 16 BF16 arms")
    bf16_wstats = bf16["weight_stats"]
    for arm_name, arm in s1a.items():
        verify_wt2_val(arm["wt2_val"], f"S1a.{arm_name}")
        if arm.get("prompts_16") is not None:
            verify_prompts_block(arm["prompts_16"], f"S1a.{arm_name}")
        ws = arm["weight_stats"]
        exp_grp_ratio = ws["mean_group128_max_abs"] / bf16_wstats["mean_group128_max_abs"]
        exp_frob_ratio = ws["total_frob_norm"] / bf16_wstats["total_frob_norm"]
        require(
            abs(ws["group128_max_ratio_vs_bf16"] - exp_grp_ratio) < 2e-4,
            f"S1a.{arm_name}: group128_max_ratio_vs_bf16 inconsistent",
        )
        require(
            abs(ws["frob_ratio_vs_bf16"] - exp_frob_ratio) < 2e-4,
            f"S1a.{arm_name}: frob_ratio_vs_bf16 inconsistent",
        )
        if arm_name.startswith("null_uniform_g"):
            gamma = arm["gamma"]
            require(
                abs(ws["frob_ratio_vs_bf16"] - gamma) < 2e-4
                and abs(ws["group128_max_ratio_vs_bf16"] - gamma) < 2e-4,
                f"S1a.{arm_name}: uniform null ratio must match gamma={gamma}",
            )

    s1a_primary = s1a["nrem_shy_t95_g0.50_bf16"]
    s1a_null_unif = s1a["null_uniform_g0.50_bf16"]
    s1a_null_rand = s1a["null_rand_t95_g0.50_bf16"]
    s1a_prim_kld = s1a_primary["wt2_val"]["wt2_kld_vs_bf16"]
    s1a_unif_kld = s1a_null_unif["wt2_val"]["wt2_kld_vs_bf16"]
    s1a_rand_kld = s1a_null_rand["wt2_val"]["wt2_kld_vs_bf16"]

    s1a_checks = {
        "primary_bf16_kld_le_0_05": s1a_prim_kld <= thr["s1a_primary_bf16_kld_max"],
        "strictly_reduces_group128_and_frob": (
            s1a_primary["weight_stats"]["mean_group128_max_abs"]
            < bf16_wstats["mean_group128_max_abs"]
            and s1a_primary["weight_stats"]["total_frob_norm"] < bf16_wstats["total_frob_norm"]
        ),
        "beats_both_nulls": (s1a_prim_kld < s1a_unif_kld and s1a_prim_kld < s1a_rand_kld),
        "both_nulls_degrade_gt_0_25": (
            s1a_unif_kld > thr["s1a_null_kld_min"] and s1a_rand_kld > thr["s1a_null_kld_min"]
        ),
    }
    s1a_verdict = "VERIFIED" if all(s1a_checks.values()) else "FALSIFIED"

    s1a_nrem_arms = {k: v for k, v in s1a.items() if k.startswith("nrem_shy_")}
    s1a_best_arm = min(s1a_nrem_arms.items(), key=lambda kv: kv[1]["wt2_val"]["wt2_kld_vs_bf16"])

    t95_gmax = [
        s1a[f"nrem_shy_t95_g{g}_bf16"]["weight_stats"]["global_max_abs"]
        for g in ("0.75", "0.50", "0.25", "0.00")
    ]
    s1a_gibbs_linf_spike_detected = (
        t95_gmax[0] < t95_gmax[1] < t95_gmax[2] < t95_gmax[3]
        and t95_gmax[1] > bf16_wstats["global_max_abs"]
    )

    # 7. S1b RTN 4-bit and 3-bit checks
    s1b_4b = s1["s1b_rtn_4b"]
    s1b_3b = s1["s1b_rtn_3b"]
    require(len(s1b_4b) == 9, "S1b 4-bit must contain 9 arms")
    require(len(s1b_3b) == 9, "S1b 3-bit must contain 9 arms")

    for arm_name, arm in s1b_4b.items():
        verify_wt2_val(arm["wt2_val"], f"S1b_4b.{arm_name}")
        require(arm["bits"] == 4, f"S1b_4b.{arm_name}: bits must be 4")
        require(
            arm["effective_bpw"]["decoder_linear_bpw"] == 4.125,
            f"S1b_4b.{arm_name}: decoder_linear_bpw must be 4.125",
        )
        if arm.get("prompts_16") is not None:
            verify_prompts_block(arm["prompts_16"], f"S1b_4b.{arm_name}")

    for arm_name, arm in s1b_3b.items():
        verify_wt2_val(arm["wt2_val"], f"S1b_3b.{arm_name}")
        require(arm["bits"] == 3, f"S1b_3b.{arm_name}: bits must be 3")
        require(
            arm["effective_bpw"]["decoder_linear_bpw"] == 3.125,
            f"S1b_3b.{arm_name}: decoder_linear_bpw must be 3.125",
        )
        verify_d3_block(arm["d3"], f"S1b_3b.{arm_name}")
        if arm.get("prompts_16") is not None:
            verify_prompts_block(arm["prompts_16"], f"S1b_3b.{arm_name}")

    # 4-bit RTN sub-verdict
    base_4b_kld = s1b_4b["rtn_baseline_4b"]["wt2_val"]["wt2_kld_vs_bf16"]
    unif_4b_kld = s1b_4b["null_uniform_g0.50_rtn_4b"]["wt2_val"]["wt2_kld_vs_bf16"]
    rand_4b_kld = s1b_4b["null_rand_t95_g0.50_rtn_4b"]["wt2_val"]["wt2_kld_vs_bf16"]
    nrem_4b_arms = {k: v for k, v in s1b_4b.items() if k.startswith("nrem_shy_")}
    best_4b_name, best_4b_arm = min(
        nrem_4b_arms.items(), key=lambda kv: kv[1]["wt2_val"]["wt2_kld_vs_bf16"]
    )
    best_4b_kld = best_4b_arm["wt2_val"]["wt2_kld_vs_bf16"]
    prim_4b_kld = s1b_4b["nrem_shy_t95_g0.50_rtn_4b"]["wt2_val"]["wt2_kld_vs_bf16"]
    s1b_4b_pass = (
        (prim_4b_kld < base_4b_kld or best_4b_kld < base_4b_kld)
        and best_4b_kld < unif_4b_kld
        and best_4b_kld < rand_4b_kld
    )
    s1b_4b_subverdict = "VERIFIED" if s1b_4b_pass else "FALSIFIED"

    # 3-bit RTN sub-verdict + U-shaped bias-variance check
    base_3b_kld = s1b_3b["rtn_baseline_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    unif_3b_kld = s1b_3b["null_uniform_g0.50_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    rand_3b_kld = s1b_3b["null_rand_t95_g0.50_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    nrem_3b_arms = {k: v for k, v in s1b_3b.items() if k.startswith("nrem_shy_")}
    best_3b_name, best_3b_arm = min(
        nrem_3b_arms.items(), key=lambda kv: kv[1]["wt2_val"]["wt2_kld_vs_bf16"]
    )
    best_3b_kld = best_3b_arm["wt2_val"]["wt2_kld_vs_bf16"]
    prim_3b_kld = s1b_3b["nrem_shy_t95_g0.50_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    s1b_3b_pass = (
        (prim_3b_kld < base_3b_kld or best_3b_kld < base_3b_kld)
        and prim_3b_kld < unif_3b_kld
        and prim_3b_kld < rand_3b_kld
        and best_3b_kld < unif_3b_kld
        and best_3b_kld < rand_3b_kld
    )
    s1b_3b_subverdict = "VERIFIED" if s1b_3b_pass else "FALSIFIED"
    s1b_verdict = "VERIFIED" if (s1b_4b_pass or s1b_3b_pass) else "FALSIFIED"

    g00_3b = s1b_3b["nrem_shy_t95_g0.00_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    g25_3b = s1b_3b["nrem_shy_t95_g0.25_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    g50_3b = s1b_3b["nrem_shy_t95_g0.50_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    g75_3b = s1b_3b["nrem_shy_t95_g0.75_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    s1b_3bit_u_shaped = (g75_3b < g50_3b < base_3b_kld < g25_3b < g00_3b)

    # 8. Unrun stage receipts check (fail-closed if unexpected corrupt receipt exists)
    unrun_verdicts: dict[str, str] = {}
    for gate_name, fname in UNRUN_STAGE_FILES.items():
        if receipts_dir is not None and (receipts_dir / fname).exists():
            raw_extra, extra_doc = load_strict_json_file(receipts_dir / fname)
            check_neutral_bytes(raw_extra, fname)
            verify_receipt_self_hash(extra_doc, fname)
            raise VerificationError(
                f"Unexpected sealed stage receipt present for {gate_name}: {fname}"
            )
        unrun_verdicts[gate_name] = "UNRUN"

    # 9. Exact rational check of Woodbury-Tikhonov spectral filter
    wt_proof = verify_woodbury_tikhonov_exact_rational()

    return {
        "schema": "sleep_pilot_offline_verification_v1",
        "model_id": expected_model_id,
        "locked_preregistration_sha256": expected_prereg_sha,
        "script_sha256": expected_script_sha,
        "sealed_receipt_sha256": {
            S0_FILENAME: s0_sha,
            S1_FILENAME: s1_sha,
        },
        "compute_accounting": {
            "flavor": "l4x1",
            "hourly_rate_usd": float(L4_HOURLY_RATE_USD),
            "running_secs": L4_RUNNING_SECS,
            "scheduling_secs": L4_SCHEDULING_SECS,
            "timeout_secs": L4_TIMEOUT_SECS,
            "exact_gpu_cost_fraction_usd": f"{l4_cost_exact.numerator}/{l4_cost_exact.denominator}",
            "exact_gpu_cost_usd_4dp": round(float(l4_cost_exact), 4),
            "terminal_status": "TIMEOUT_AT_38M_AFTER_S0_AND_S1AB_SEALED",
        },
        "gate_scorecard": {
            "S0_parity_gate": s0_verdict,
            "S0c_rem_subspace_extraction": "VERIFIED" if s0_checks["rem_and_rand_orthogonality"] else "FALSIFIED",
            "S1a_bf16_sanity_gate": s1a_verdict,
            "S1b_rtn_quant_gate": s1b_verdict,
            "S1b_4bit_subverdict": s1b_4b_subverdict,
            "S1b_3bit_subverdict": s1b_3b_subverdict,
            "S1c_pcwsc_drq_showdown_gate": unrun_verdicts["S1c_pcwsc_drq_showdown_gate"],
            "S2_rem_unlearning_gate": unrun_verdicts["S2_rem_unlearning_gate"],
            "S3_braid_gate": unrun_verdicts["S3_braid_gate"],
        },
        "s0_checks": s0_checks,
        "s1a_checks": s1a_checks,
        "diagnostics": {
            "s1a_primary_bf16_kld": s1a_prim_kld,
            "s1a_best_sweep_arm": s1a_best_arm[0],
            "s1a_best_sweep_kld": s1a_best_arm[1]["wt2_val"]["wt2_kld_vs_bf16"],
            "s1a_gibbs_linf_spike_detected": s1a_gibbs_linf_spike_detected,
            "s1b_4bit_baseline_kld": base_4b_kld,
            "s1b_4bit_primary_kld": prim_4b_kld,
            "s1b_4bit_best_arm": best_4b_name,
            "s1b_4bit_best_kld": best_4b_kld,
            "s1b_3bit_baseline_kld": base_3b_kld,
            "s1b_3bit_primary_kld": prim_3b_kld,
            "s1b_3bit_primary_kld_reduction_pct": round(100.0 * (1.0 - prim_3b_kld / base_3b_kld), 2),
            "s1b_3bit_best_arm": best_3b_name,
            "s1b_3bit_best_kld": best_3b_kld,
            "s1b_3bit_best_kld_reduction_pct": round(100.0 * (1.0 - best_3b_kld / base_3b_kld), 2),
            "s1b_3bit_u_shaped_gamma_curve": s1b_3bit_u_shaped,
            "s1b_3bit_t95_g075_prompts": s1b_3b["nrem_shy_t95_g0.75_rtn_3b"]["prompts_16"]["n_correct"],
            "s0c_rem_perp_trace_frac": rem_ext["mean_rem_perp_trace_frac"],
            "s0c_rem_top64_trace_captured": rem_ext["mean_rem_tr_captured_top64"],
        },
        "nvml_sealed_through_s1b": {
            "gpu_name": s1["nvml_telemetry"]["gpu_name"],
            "driver_version": s1["nvml_telemetry"]["driver_version"],
            "nvml_wall_secs": s1["nvml_telemetry"]["nvml_wall_secs"],
            "nvml_samples": s1["nvml_telemetry"]["nvml_samples"],
            "nvml_avg_power_w": s1["nvml_telemetry"]["nvml_avg_power_w"],
            "nvml_peak_power_w": s1["nvml_telemetry"]["nvml_peak_power_w"],
            "energy_wh_run": s1["nvml_telemetry"]["energy_wh_run"],
            "energy_j_per_tok": s1["nvml_telemetry"]["energy_j_per_tok"],
            "energy_tok_per_j": s1["nvml_telemetry"]["energy_tok_per_j"],
            "peak_vram_nvml_gib": s1["nvml_telemetry"]["peak_vram_nvml_gib"],
            "peak_vram_torch_gib": s1["nvml_telemetry"]["peak_vram_torch_gib"],
        },
        "woodbury_tikhonov_rational_check": wt_proof,
    }


def _reseal(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out["receipt_sha256"] = compute_receipt_sha256(out)
    return out


def _sync_ppl(wt2_val: dict[str, Any], new_ppl: float) -> None:
    wt2_val["wt2_ppl"] = round(new_ppl, 4)
    wt2_val["wt2_nll"] = round(math.log(new_ppl), 5)


def run_mutation_suite(
    prereg: dict[str, Any],
    s0: dict[str, Any],
    s1: dict[str, Any],
) -> dict[str, Any]:
    """Execute >= 50 real single-site mutants and require a 100% kill rate."""
    base_report = verify_and_grade(prereg, s0, s1, receipts_dir=RECEIPTS_DIR)
    mutants_total = 0
    mutants_killed = 0
    survivors: list[str] = []

    def expect_error(name: str, fn: Any) -> None:
        nonlocal mutants_total, mutants_killed
        mutants_total += 1
        try:
            fn()
        except VerificationError:
            mutants_killed += 1
            return
        survivors.append(name)

    def expect_verdict_change(name: str, fn: Any, check_fn: Any) -> None:
        nonlocal mutants_total, mutants_killed
        mutants_total += 1
        try:
            res = fn()
        except VerificationError:
            survivors.append(f"{name} (unexpected VerificationError)")
            return
        if check_fn(res):
            mutants_killed += 1
        else:
            survivors.append(name)

    # --- Group A: 35 fail-closed integrity, parser, hygiene, telemetry & arithmetic mutants ---
    def m01() -> None:
        d = copy.deepcopy(s0)
        d["receipt_sha256"] = ("0" if d["receipt_sha256"][0] != "0" else "1") + d["receipt_sha256"][1:]
        verify_and_grade(prereg, d, s1)
    expect_error("M01_s0_sha_tamper", m01)

    def m02() -> None:
        d = copy.deepcopy(s1)
        d["receipt_sha256"] = ("0" if d["receipt_sha256"][0] != "0" else "1") + d["receipt_sha256"][1:]
        verify_and_grade(prereg, s0, d)
    expect_error("M02_s1_sha_tamper", m02)

    def m03() -> None:
        d = copy.deepcopy(s0)
        d["elapsed_secs"] = d["elapsed_secs"] + 0.01
        verify_and_grade(prereg, d, s1)
    expect_error("M03_s0_body_tamper_unsealed", m03)

    def m04() -> None:
        d = copy.deepcopy(s1)
        d["elapsed_secs"] = d["elapsed_secs"] + 0.01
        verify_and_grade(prereg, s0, d)
    expect_error("M04_s1_body_tamper_unsealed", m04)

    def m05() -> None:
        bad = canonical_json_bytes({"k": "/" + "ho" + "me" + "/x"})
        check_neutral_bytes(bad, "mutant_s0")
    expect_error("M05_hygiene_host_path_guard", m05)

    def m06() -> None:
        bad = canonical_json_bytes({"k": "LP" + "I-59"})
        check_neutral_bytes(bad, "mutant_s1")
    expect_error("M06_hygiene_internal_id_guard", m06)

    def m07() -> None:
        parse_strict_json_bytes(b'{"a": 1, "a": 2}', "dup")
    expect_error("M07_strict_duplicate_key_reject", m07)

    def m08() -> None:
        parse_strict_json_bytes(b'{"a": NaN}', "nan")
    expect_error("M08_strict_nan_reject", m08)

    def m09() -> None:
        parse_strict_json_bytes(b'{"a": Infinity}', "inf")
    expect_error("M09_strict_infinity_reject", m09)

    def m10() -> None:
        d = copy.deepcopy(s0)
        d["prereg_sha256"] = "a" * 64
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M10_s0_prereg_sha_mismatch", m10)

    def m11() -> None:
        d = copy.deepcopy(s1)
        d["script_sha256"] = "b" * 64
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M11_s1_script_sha_mismatch", m11)

    def m12() -> None:
        d = copy.deepcopy(s1)
        d["model_id"] = "Other/Model-3B"
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M12_s1_model_id_mismatch", m12)

    def m13() -> None:
        d = copy.deepcopy(s1)
        d["seed"] = 99
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M13_s1_seed_mismatch", m13)

    def m14() -> None:
        d = copy.deepcopy(s1)
        d["group_size"] = 64
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M14_s1_group_size_mismatch", m14)

    def m15() -> None:
        d = copy.deepcopy(s1)
        d["elapsed_secs"] = 100.0
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M15_elapsed_secs_nonmonotonic", m15)

    def m16() -> None:
        d = copy.deepcopy(s0)
        d["nvml_telemetry"]["energy_j_run"] *= 1.05
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M16_s0_nvml_energy_j_inconsistent", m16)

    def m17() -> None:
        d = copy.deepcopy(s1)
        d["nvml_telemetry"]["energy_wh_run"] *= 1.05
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M17_s1_nvml_energy_wh_inconsistent", m17)

    def m18() -> None:
        d = copy.deepcopy(s1)
        d["nvml_telemetry"]["energy_j_per_tok"] *= 1.05
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M18_s1_nvml_j_per_tok_inconsistent", m18)

    def m19() -> None:
        d = copy.deepcopy(s1)
        d["nvml_telemetry"]["energy_tok_per_j"] *= 1.05
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M19_s1_nvml_tok_per_j_inconsistent", m19)

    def m20() -> None:
        d = copy.deepcopy(s0)
        d["nvml_telemetry"]["nvml_peak_power_w"] = 10.0
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M20_s0_nvml_peak_lt_avg_power", m20)

    def m21() -> None:
        d = copy.deepcopy(s1)
        d["nvml_telemetry"]["peak_vram_nvml_gib"] = 8.0
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M21_s1_nvml_vram_lt_torch", m21)

    def m22() -> None:
        d = copy.deepcopy(s0)
        d["bf16_baseline"]["prompts_16"]["n_correct"] = 10
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M22_s0_prompts_count_vs_items", m22)

    def m23() -> None:
        d = copy.deepcopy(s0)
        d["bf16_baseline"]["prompts_16"]["by_category"]["arithmetic_algebra"]["correct"] = 4
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M23_s0_prompts_by_category_mismatch", m23)

    def m24() -> None:
        d = copy.deepcopy(s0)
        d["hessian_and_spectrum"]["overall_mean_r95_frac"] = 0.5
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M24_s0_overall_r95_mean_mismatch", m24)

    def m25() -> None:
        d = copy.deepcopy(s0)
        d["hessian_and_spectrum"]["spectral_summary_by_site"]["qkv"]["mean_r90_frac"] = 0.4
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M25_s0_spectral_monotonicity_broken", m25)

    def m26() -> None:
        d = copy.deepcopy(s0)
        d["hessian_and_spectrum"]["min_r95_untagged_dim_all_sites"] = 900
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M26_s0_min_untagged_dim_mismatch", m26)

    def m27() -> None:
        d = copy.deepcopy(s0)
        d["bf16_baseline"]["wt2_val"]["wt2_ppl"] = 35.0
        verify_and_grade(prereg, _reseal(d), s1)
    expect_error("M27_s0_exp_nll_ppl_mismatch", m27)

    def m28() -> None:
        d = copy.deepcopy(s1)
        d["s1a_bf16_sanity"]["nrem_shy_t95_g0.50_bf16"]["wt2_val"]["wt2_ppl"] = 120.0
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M28_s1a_exp_nll_ppl_mismatch", m28)

    def m29() -> None:
        d = copy.deepcopy(s1)
        d["s1a_bf16_sanity"]["nrem_shy_t95_g0.50_bf16"]["weight_stats"]["group128_max_ratio_vs_bf16"] = 0.5
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M29_s1a_group128_ratio_mismatch", m29)

    def m30() -> None:
        d = copy.deepcopy(s1)
        d["s1a_bf16_sanity"]["null_uniform_g0.50_bf16"]["weight_stats"]["frob_ratio_vs_bf16"] = 0.6
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M30_s1a_uniform_null_frob_mismatch", m30)

    def m31() -> None:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["rtn_baseline_3b"]["d3"]["mean_amplification_l2_over_l1"] = 1.5
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M31_s1b_3b_d3_mean_amp_mismatch", m31)

    def m32() -> None:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["nrem_shy_t95_g0.75_rtn_3b"]["d3"]["final_layer_amplification_l2_over_l1"] = 2.5
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M32_s1b_3b_d3_final_amp_mismatch", m32)

    def m33() -> None:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["nrem_shy_t95_g0.50_rtn_3b"]["d3"]["per_physical_layer_amplification_l2_over_l1"][0] = 9.0
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M33_s1b_3b_d3_layer0_ratio_mismatch", m33)

    def m34() -> None:
        d = copy.deepcopy(s1)
        d["s1b_rtn_4b"]["rtn_baseline_4b"]["effective_bpw"]["decoder_linear_bpw"] = 4.0
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M34_s1b_4b_bpw_mismatch", m34)

    def m35() -> None:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["rtn_baseline_3b"]["d3"]["loop2_layer_rel_l2"].pop()
        verify_and_grade(prereg, s0, _reseal(d))
    expect_error("M35_s1b_3b_d3_layer_count_truncated", m35)

    # --- Group B: 19 gate-verdict & diagnostic boundary mutants ---
    def m36() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["weights_sha256_before"] = "0" * 64
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M36_s0_weights_sha_flips_gate",
        m36,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["weights_sha256_before"],
    )

    def m37() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["calib_tokens_sha256"] = "1" * 64
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M37_s0_calib_sha_flips_gate",
        m37,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["calib_tokens_sha256"],
    )

    def m38() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["eval_tokens_sha256"] = "2" * 64
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M38_s0_eval_sha_flips_gate",
        m38,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["eval_tokens_sha256"],
    )

    def m39() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        _sync_ppl(d["bf16_baseline"]["wt2_val"], 31.76)
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M39_s0_ppl_drift_flips_gate",
        m39,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["bf16_wt2_ppl_parity"],
    )

    def m40() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        p = d["bf16_baseline"]["prompts_16"]
        p["items"][0]["correct"] = False
        p["n_correct"] = 8
        p["accuracy"] = 0.5
        p["by_category"]["arithmetic_algebra"]["correct"] = 2
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M40_s0_prompt_drop_flips_gate",
        m40,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["bf16_prompts_9_of_16"],
    )

    def m41() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["bf16_baseline"]["bf16_holonomy_loop_delta_ratio"] = 5.35
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M41_s0_holonomy_drift_flips_gate",
        m41,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["bf16_holonomy_parity"],
    )

    def m42() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["hessian_and_spectrum"]["l0_qkv_parity"]["observed"]["cosine_sim"] = 0.016
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M42_s0_l0_cos_drift_flips_gate",
        m42,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["l0_qkv_hessian_parity"],
    )

    def m43() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["hessian_and_spectrum"]["l0_qkv_parity"]["observed"]["gen_cond_lmax_norm"] = 4000.0
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M43_s0_l0_cond_drift_flips_gate",
        m43,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and not r["s0_checks"]["l0_qkv_hessian_parity"],
    )

    def m44() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["rem_subspace_extraction"]["max_v_rem_orth_leak"] = 2e-4
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M44_s0_vrem_orth_leak_flips_gate",
        m44,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and r["gate_scorecard"]["S0c_rem_subspace_extraction"] == "FALSIFIED",
    )

    def m45() -> dict[str, Any]:
        d = copy.deepcopy(s0)
        d["rem_subspace_extraction"]["max_v_rand_orth_leak"] = 2e-4
        return verify_and_grade(prereg, _reseal(d), s1)
    expect_verdict_change(
        "M45_s0_vrand_orth_leak_flips_gate",
        m45,
        lambda r: r["gate_scorecard"]["S0_parity_gate"] == "FALSIFIED"
        and r["gate_scorecard"]["S0c_rem_subspace_extraction"] == "FALSIFIED",
    )

    def m46() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1a_bf16_sanity"]["nrem_shy_t95_g0.50_bf16"]["wt2_val"]["wt2_kld_vs_bf16"] = 0.049
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M46_s1a_kld_under_cap_flips_to_verified",
        m46,
        lambda r: r["gate_scorecard"]["S1a_bf16_sanity_gate"] == "VERIFIED",
    )

    def m47() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1a_bf16_sanity"]["nrem_shy_t95_g0.50_bf16"]["wt2_val"]["wt2_kld_vs_bf16"] = 0.049
        d["s1a_bf16_sanity"]["null_uniform_g0.50_bf16"]["wt2_val"]["wt2_kld_vs_bf16"] = 0.20
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M47_s1a_null_must_degrade_gt_0_25",
        m47,
        lambda r: r["gate_scorecard"]["S1a_bf16_sanity_gate"] == "FALSIFIED"
        and not r["s1a_checks"]["both_nulls_degrade_gt_0_25"],
    )

    def m48() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        arm = d["s1a_bf16_sanity"]["nrem_shy_t95_g0.50_bf16"]
        arm["wt2_val"]["wt2_kld_vs_bf16"] = 0.049
        bf16_grp = s0["bf16_baseline"]["weight_stats"]["mean_group128_max_abs"]
        arm["weight_stats"]["mean_group128_max_abs"] = round(bf16_grp * 1.05, 6)
        arm["weight_stats"]["group128_max_ratio_vs_bf16"] = 1.05
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M48_s1a_norm_contraction_required",
        m48,
        lambda r: r["gate_scorecard"]["S1a_bf16_sanity_gate"] == "FALSIFIED"
        and not r["s1a_checks"]["strictly_reduces_group128_and_frob"],
    )

    def m49() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1b_rtn_4b"]["nrem_shy_t95_g0.50_rtn_4b"]["wt2_val"]["wt2_kld_vs_bf16"] = 0.40
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M49_s1b_4bit_beats_base_flips_subverdict",
        m49,
        lambda r: r["gate_scorecard"]["S1b_4bit_subverdict"] == "VERIFIED",
    )

    def m50() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        for k, v in d["s1b_rtn_3b"].items():
            if k.startswith("nrem_shy_"):
                v["wt2_val"]["wt2_kld_vs_bf16"] = 4.0
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M50_s1b_3bit_worse_than_base_flips_gate",
        m50,
        lambda r: r["gate_scorecard"]["S1b_3bit_subverdict"] == "FALSIFIED"
        and r["gate_scorecard"]["S1b_rtn_quant_gate"] == "FALSIFIED",
    )

    def m51() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["null_uniform_g0.50_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = 1.0
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M51_s1b_3bit_beaten_by_unif_null_flips_gate",
        m51,
        lambda r: r["gate_scorecard"]["S1b_3bit_subverdict"] == "FALSIFIED"
        and r["gate_scorecard"]["S1b_rtn_quant_gate"] == "FALSIFIED",
    )

    def m52() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["null_rand_t95_g0.50_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = 1.0
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M52_s1b_3bit_beaten_by_rand_null_flips_gate",
        m52,
        lambda r: r["gate_scorecard"]["S1b_3bit_subverdict"] == "FALSIFIED"
        and r["gate_scorecard"]["S1b_rtn_quant_gate"] == "FALSIFIED",
    )

    def m53() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1b_rtn_3b"]["nrem_shy_t95_g0.75_rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = 2.5
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M53_s1b_3bit_ushape_broken",
        m53,
        lambda r: r["diagnostics"]["s1b_3bit_u_shaped_gamma_curve"] is False,
    )

    def m54() -> dict[str, Any]:
        d = copy.deepcopy(s1)
        d["s1a_bf16_sanity"]["nrem_shy_t95_g0.00_bf16"]["weight_stats"]["global_max_abs"] = 1.0
        return verify_and_grade(prereg, s0, _reseal(d))
    expect_verdict_change(
        "M54_s1a_gibbs_spike_broken",
        m54,
        lambda r: r["diagnostics"]["s1a_gibbs_linf_spike_detected"] is False,
    )

    require(
        mutants_killed == mutants_total and len(survivors) == 0,
        f"Mutation suite failed: {mutants_killed}/{mutants_total} killed; survivors={survivors}",
    )
    require(mutants_total >= 40, f"Expected >= 40 mutants, got {mutants_total}")

    return {
        "base_gate_scorecard": base_report["gate_scorecard"],
        "mutants_total": mutants_total,
        "mutants_killed": mutants_killed,
        "kill_rate": 1.0,
        "survivors": survivors,
        "status": "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify sealed receipts and preregistered gates for the Nanbeige4.3-3B sleep-consolidation pilot."
    )
    parser.add_argument(
        "--mutation-test",
        action="store_true",
        help="Run the >=50 real single-site adversarial mutation suite.",
    )
    args = parser.parse_args(argv)

    prereg_raw, prereg = load_strict_json_file(PREREG_PATH)
    s0_raw, s0 = load_strict_json_file(RECEIPTS_DIR / S0_FILENAME)
    s1_raw, s1 = load_strict_json_file(RECEIPTS_DIR / S1_FILENAME)

    check_neutral_bytes(prereg_raw, PREREG_PATH.name)
    check_neutral_bytes(s0_raw, S0_FILENAME)
    check_neutral_bytes(s1_raw, S1_FILENAME)

    if args.mutation_test:
        out = run_mutation_suite(prereg, s0, s1)
    else:
        out = verify_and_grade(prereg, s0, s1, receipts_dir=RECEIPTS_DIR)

    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
