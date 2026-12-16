#!/usr/bin/env python3
"""Standalone offline receipt verifier for the Nanbeige/Nanbeige4.3-3B
cached-Cholesky smooth WT-NREM, rank-64 REM ladder, PC-WSC+DRQ showdown,
and bidirectional braid live-GPU study (Part 2B).

Zero third-party dependencies. Zero bare assert statements.
Byte-identical JSON output under `python3 -I -B`, `python3 -I -O -B`,
and `python3 -I -B -W error`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from typing import Any


STUDY_DIR = pathlib.Path(__file__).resolve().parent.parent

# Locked cryptographic provenance constants (verbatim from pre-execution lock)
EXPECTED_LOCKED_PREREG_SHA256 = "3e209837f179b0275282bdb4546073791541707b28f487e26640c0559ef3fd99"
EXPECTED_STAGE1_SCRIPT_SHA256 = "3b837909f6c6a2ac83cab88698cd47b4dc09c90779a29249dfc4f44667f8a87a"
EXPECTED_STAGE2_SCRIPT_SHA256 = "631bad91b51a4af52b1d08248d5731347b2eb72b7a31c6a451af15d114a55c33"
EXPECTED_WEIGHTS_SHA256 = "f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415"
EXPECTED_CALIB_SHA256 = "c7e619174d02a923c890afbf0eb970ac5afb29bc0350fa31f32a61d99d8407e4"
EXPECTED_EVAL_SHA256 = "d05ef39ba38c6c9d1aa8e27177b48784ffb6875999902661035ceac3e4e7dd29"

EXPECTED_MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
EXPECTED_DATASET_ID = "Salesforce/wikitext"
EXPECTED_TRANSFORMERS_VER = "4.51.1"
EXPECTED_SEED = 42
EXPECTED_GROUP_SIZE = 128

# Preregistered reference parity anchors
REF_BF16_PPL = 31.7334
REF_BF16_PROMPTS = 9
REF_BF16_HOLONOMY = 5.341537
REF_BF16_DREAM_AMP = 0.571383
REF_BF16_ADV_AMP = 0.366706
REF_L0_QKV_COS = 0.014497
REF_L0_QKV_GEN_COND = 3987.686279
REF_HARD_SHY_3B_RTN_KLD = 1.6794
REF_HARD_SHY_3B_RTN_PPL = 76.45
REF_PART2_CAPPED_3B_RTN_KLD = 2.33749

# Tolerances & preregistered thresholds
P0_PPL_TOL = 0.02
P0_SCALAR_TOL = 0.005
P0_COS_TOL = 1e-3
P0_GEN_COND_REL_TOL = 1e-3
P0_ORTH_TOL = 1e-4
AMGM_MAX_RATIO_TOL = 1.0005
GIBBS_CEILING = 1.45
FLOAT_CHECK_TOL = 2e-5
SPEND_CHECK_TOL = 2e-5

REM_EPS_LADDER = (0.05, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50)
REM_NULL_BASE = (0.30, 1.00, 2.00)
UNCAPPED_3B_KEYS = (
    "wt_a5e-2_g0.50",
    "wt_a5e-2_g0.35",
    "wt_a1.5e-1_g0.50",
    "wt_a1.5e-1_g0.35",
)
ALL_5_WT_KEYS = ("wt_a1e-2_g0.75",) + UNCAPPED_3B_KEYS

RECEIPT_SPECS = (
    ("stage_p0_parity.json", "P0_parity_and_fast_hessian_rem_prep", EXPECTED_STAGE1_SCRIPT_SHA256),
    ("stage_p2_rem_ladder.json", "P2_rem_ladder_and_overdose_cliff", EXPECTED_STAGE1_SCRIPT_SHA256),
    ("stage_p1c_uncapped_rtn.json", "P1c_uncapped_3bit_rtn_and_torpor_freeze", EXPECTED_STAGE1_SCRIPT_SHA256),
    ("stage_p1c_pcwsc_uncapped.json", "P1c_pcwsc_drq_showdown_and_uncapped_summary", EXPECTED_STAGE2_SCRIPT_SHA256),
    ("stage_p3_braid.json", "P3_bidirectional_braid_and_zero_drift", EXPECTED_STAGE2_SCRIPT_SHA256),
)

# Neutral-hygiene patterns built programmatically to avoid self-matching literals.
_SLASH = chr(47)
FORBIDDEN_LOWER_TOKENS: tuple[bytes, ...] = (
    (_SLASH + "ho" + "me" + _SLASH).encode("ascii"),
    (_SLASH + "mn" + "t" + _SLASH).encode("ascii"),
    (_SLASH + "us" + "ers" + _SLASH).encode("ascii"),
    b"lp" + b"i59",
    b"lp" + b"i-59",
    b"ex" + b"p-lpi",
    b"so" + b"p-",
    b"au" + b"dit-",
    b"tra" + b"ck s",
    b"ale" + b"theia",
    b"ahr" + b"azzle",
    b"bill" + b"ing_usd",
)


class VerificationError(RuntimeError):
    """Fail-closed exception raised on any cryptographic, schema, or gate violation."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_receipt_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def canonical_prereg_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def fmt_eps_key(eps: float) -> str:
    return f"eps_{eps:.2f}"


def check_neutral_bytes(raw: bytes, label: str) -> None:
    low = raw.lower()
    for tok in FORBIDDEN_LOWER_TOKENS:
        if tok in low:
            raise VerificationError(f"Neutral hygiene violation in {label}")


def check_neutral_tree(study_dir: pathlib.Path) -> int:
    count = 0
    for path in sorted(study_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(study_dir)
        if "__pycache__" in rel.parts or path.suffix == ".pyc":
            raise VerificationError(f"Forbidden bytecode artifact in study tree: {rel}")
        check_neutral_bytes(path.read_bytes(), str(rel))
        count += 1
    require(count > 0, "Study directory contains no files")
    return count


def load_json_dict(path: pathlib.Path) -> tuple[bytes, dict[str, Any]]:
    require(path.exists(), f"Missing required file: {path.name}")
    raw = path.read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    require(isinstance(obj, dict), f"Expected JSON object in {path.name}")
    return raw, obj


# ---------------------------------------------------------------------------
# Pure Preregistered Gate Classifiers (Independent Recomputation)
# ---------------------------------------------------------------------------


def classify_p2a(
    rem_kld: float,
    rem_prompts: int,
    rem_dred: float,
    rem_ared: float,
    orth_dred: float,
    orth_ared: float,
    raw_kld: float,
    raw_dred: float,
    raw_ared: float,
) -> tuple[str, bool, bool]:
    beats_orth = (rem_dred > orth_dred) or (rem_ared > orth_ared)
    beats_raw = (rem_kld < raw_kld) and (
        (rem_dred >= raw_dred - 0.01)
        or (rem_ared >= raw_ared - 0.01)
        or (rem_kld <= 0.05 < raw_kld)
    )
    strict_pass = (
        rem_kld <= 0.05
        and rem_prompts >= REF_BF16_PROMPTS
        and max(rem_dred, rem_ared) >= 0.05
        and beats_orth
        and beats_raw
    )
    if strict_pass:
        return "VERIFIED", beats_orth, beats_raw
    partial_pass = (rem_kld <= 0.05) and (max(rem_dred, rem_ared) > 0.0) and (rem_kld < raw_kld)
    if partial_pass:
        return "PARTIAL", beats_orth, beats_raw
    return "FALSIFIED", beats_orth, beats_raw


def classify_p2b(
    max_kld_high: float,
    max_step_ratio: float,
    kld_jump_2p5: float,
    ppl_ratio_high: float,
    min_prompts_high: int,
) -> str:
    sharp_cliff = (max_kld_high > 0.50) or (max_step_ratio >= 3.0) or (kld_jump_2p5 >= 3.0)
    collapse = (ppl_ratio_high >= 1.50) or (min_prompts_high <= 5)
    if sharp_cliff and (max_kld_high > 0.50 or collapse):
        return "VERIFIED"
    if sharp_cliff or collapse or kld_jump_2p5 >= 2.0:
        return "PARTIAL"
    return "FALSIFIED"


def classify_uncapped_3b(
    all_gibbs_free: bool,
    best_kld: float,
    best_ppl: float,
    torpor_kld: float,
    base_kld: float,
) -> str:
    beats_hard_shy = (best_kld < REF_HARD_SHY_3B_RTN_KLD) and (best_ppl < REF_HARD_SHY_3B_RTN_PPL)
    beats_capped = best_kld < (REF_PART2_CAPPED_3B_RTN_KLD - 0.05)
    if all_gibbs_free and beats_hard_shy and best_kld < torpor_kld:
        return "VERIFIED"
    if all_gibbs_free and beats_capped and best_kld < torpor_kld and best_kld < base_kld:
        return "PARTIAL"
    return "FALSIFIED"


def classify_torpor(
    best_3b_kld: float,
    torp_3b_kld: float,
    wt15_3b_kld: float,
    nu15_3b_kld: float,
    wt_s1_bf16_kld: float,
    torp_4b_bf16_kld: float,
    wt_s1_4b_rtn_kld: float,
    torp_4b_rtn_kld: float,
) -> tuple[str, bool, bool]:
    pass_3b = (best_3b_kld < torp_3b_kld) and (wt15_3b_kld < nu15_3b_kld)
    pass_4b = (wt_s1_bf16_kld < torp_4b_bf16_kld) and (wt_s1_4b_rtn_kld < torp_4b_rtn_kld)
    if pass_3b and pass_4b:
        return "VERIFIED", pass_3b, pass_4b
    if pass_3b or pass_4b:
        return "PARTIAL", pass_3b, pass_4b
    return "FALSIFIED", pass_3b, pass_4b


def classify_p1c_4b(wt_kld: float, base_kld: float, torpor_kld: float) -> str:
    if wt_kld < base_kld and wt_kld < torpor_kld:
        return "VERIFIED"
    if wt_kld < torpor_kld and wt_kld <= base_kld + 0.02:
        return "PARTIAL"
    return "FALSIFIED"


def classify_p1c_3b(wt_kld: float, base_kld: float, torpor_kld: float) -> str:
    if wt_kld < base_kld and wt_kld < torpor_kld:
        return "VERIFIED"
    if wt_kld < torpor_kld:
        return "PARTIAL"
    return "FALSIFIED"


def classify_p3_braid(
    bf16_kld_wr: float,
    bf16_int_wr: float,
    pc4_kld_wr: float,
    pc4_kld_base: float,
    pc4_int_wr: float,
) -> str:
    bf16_ok = (bf16_kld_wr <= 0.06) and (bf16_int_wr <= 0.01)
    pc4_beats = pc4_kld_wr < pc4_kld_base
    pc4_non_dest = pc4_int_wr <= 0.01
    if pc4_beats and pc4_non_dest and bf16_ok:
        return "VERIFIED"
    if pc4_non_dest and bf16_ok:
        return "PARTIAL"
    return "FALSIFIED"


# ---------------------------------------------------------------------------
# Stage-by-Stage Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_nvml_block(nvml: dict[str, Any], label: str) -> None:
    require(isinstance(nvml, dict), f"Missing nvml_telemetry in {label}")
    require(nvml.get("nvml_available") is True, f"nvml_available must be True in {label}")
    for key in (
        "nvml_avg_power_w",
        "nvml_peak_power_w",
        "energy_j_per_tok",
        "energy_tok_per_j",
        "energy_wh_run",
        "nvml_samples",
        "total_tokens_processed",
    ):
        val = nvml.get(key)
        require(isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0, f"Invalid NVML {key} in {label}")
    disc = str(nvml.get("nvml_methodology_disclaimer", ""))
    require("Board-level GPU power" in disc and "excludes host CPU" in disc, f"Incomplete NVML disclaimer in {label}")


def verify_preregistration(study_dir: pathlib.Path) -> tuple[str, dict[str, Any]]:
    raw, prereg = load_json_dict(study_dir / "preregistration.json")
    claimed = str(prereg.get("locked_preregistration_sha256", ""))
    require(claimed == EXPECTED_LOCKED_PREREG_SHA256, "Locked preregistration SHA mismatch")
    body = {k: v for k, v in prereg.items() if k != "locked_preregistration_sha256"}
    recomp = sha256_bytes(canonical_prereg_bytes(body))
    require(recomp == claimed, "Preregistration canonical SHA-256 verification failed")
    require(
        prereg.get("environment_and_compute_budget", {}).get("script_sha256") == EXPECTED_STAGE1_SCRIPT_SHA256,
        "Preregistration Stage-1 script_sha256 mismatch",
    )
    require(
        prereg.get("model_and_architecture", {}).get("expected_weights_sha256_before") == EXPECTED_WEIGHTS_SHA256,
        "Preregistration expected_weights_sha256_before mismatch",
    )
    return sha256_bytes(raw), prereg


def verify_sealed_receipt(
    path: pathlib.Path,
    expected_stage: str,
    expected_script_sha: str,
) -> tuple[str, dict[str, Any]]:
    raw, obj = load_json_dict(path)
    claimed = str(obj.get("receipt_sha256", ""))
    no_hash = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    recomp = sha256_bytes(canonical_receipt_bytes(no_hash))
    require(claimed == recomp, f"Self-hash receipt_sha256 mismatch in {path.name}")
    require(obj.get("stage") == expected_stage, f"Unexpected stage in {path.name}")
    require(obj.get("preregistration_sha256") == EXPECTED_LOCKED_PREREG_SHA256, f"Prereg SHA mismatch in {path.name}")
    require(obj.get("script_sha256") == expected_script_sha, f"Script SHA mismatch in {path.name}")
    require(obj.get("model_id") == EXPECTED_MODEL_ID, f"model_id mismatch in {path.name}")
    require(obj.get("dataset_id") == EXPECTED_DATASET_ID, f"dataset_id mismatch in {path.name}")
    require(obj.get("transformers_version") == EXPECTED_TRANSFORMERS_VER, f"transformers_version mismatch in {path.name}")
    require(obj.get("seed") == EXPECTED_SEED, f"seed mismatch in {path.name}")
    require(obj.get("group_size") == EXPECTED_GROUP_SIZE, f"group_size mismatch in {path.name}")
    verify_nvml_block(obj.get("nvml_telemetry", {}), path.name)
    return sha256_bytes(raw), obj


def verify_stage_p0(p0: dict[str, Any]) -> dict[str, Any]:
    require(p0.get("weights_sha256_before") == EXPECTED_WEIGHTS_SHA256, "P0 weights_sha256_before mismatch")
    require(p0.get("calib_tokens_sha256") == EXPECTED_CALIB_SHA256, "P0 calib_tokens_sha256 mismatch")
    require(p0.get("eval_tokens_sha256") == EXPECTED_EVAL_SHA256, "P0 eval_tokens_sha256 mismatch")
    require(p0.get("prompt_bs4_exact_16_match") is True, "P0 prompt_bs4_exact_16_match must be True")
    require(p0.get("bf16_parity_pass") is True, "P0 bf16_parity_pass must be True")

    base = p0["bf16_baseline"]
    ppl = float(base["wt2_val"]["wt2_ppl"])
    prompts_ok = int(base["prompts_16"]["n_correct"])
    hol = float(base["bf16_holonomy_loop_delta_ratio"])
    dream = float(base["dream_and_adv"]["dream_amplification_norm"])
    adv = float(base["dream_and_adv"]["adv_pert_l2_over_l1_prenorm"])

    require(abs(ppl - REF_BF16_PPL) <= P0_PPL_TOL, "P0 BF16 PPL parity tolerance exceeded")
    require(prompts_ok == REF_BF16_PROMPTS, "P0 BF16 16-prompt parity mismatch")
    require(abs(hol - REF_BF16_HOLONOMY) <= P0_SCALAR_TOL, "P0 BF16 holonomy parity tolerance exceeded")
    require(abs(dream - REF_BF16_DREAM_AMP) <= P0_SCALAR_TOL, "P0 BF16 DreamAmp parity tolerance exceeded")
    require(abs(adv - REF_BF16_ADV_AMP) <= P0_SCALAR_TOL, "P0 BF16 AdvAmp parity tolerance exceeded")

    fhr = p0["fast_hessian_and_rem"]
    require(fhr.get("full_eigh_used") is False, "P0 must use zero full d x d eigh")
    require(int(fhr.get("calib_batch_size_used", 0)) == 1, "P0 calib_batch_size_used must be 1")
    l0 = fhr["l0_qkv_parity"]
    require(l0.get("pass") is True, "P0 L0 qkv parity must pass")
    l0_obs = l0["observed"]
    require(abs(float(l0_obs["cosine_sim"]) - REF_L0_QKV_COS) <= P0_COS_TOL, "P0 L0 cosine tolerance exceeded")
    require(
        abs(float(l0_obs["gen_cond_lmax_norm"]) - REF_L0_QKV_GEN_COND) / REF_L0_QKV_GEN_COND <= P0_GEN_COND_REL_TOL,
        "P0 L0 gen_cond relative tolerance exceeded",
    )

    rem_sub = fhr["rem_subspace_extraction"]
    require(rem_sub.get("orthogonality_verified") is True, "P0 REM orthogonality_verified must be True")
    require(float(rem_sub["max_v_rem_orth_leak"]) < P0_ORTH_TOL, "P0 max_v_rem_orth_leak >= 1e-4")
    require(float(rem_sub["max_v_rand_rem_orth_leak"]) < P0_ORTH_TOL, "P0 max_v_rand_rem_orth_leak >= 1e-4")
    require(float(rem_sub["max_v_rem_gram_err"]) < P0_ORTH_TOL, "P0 max_v_rem_gram_err >= 1e-4")
    require(int(rem_sub["min_k_eff"]) == 64, "P0 min_k_eff must be 64")

    return {
        "verdict": "VERIFIED",
        "bf16_ppl": ppl,
        "bf16_prompts": prompts_ok,
        "bf16_dream_amp": dream,
        "bf16_adv_amp": adv,
        "max_v_rem_orth_leak": float(rem_sub["max_v_rem_orth_leak"]),
    }


def verify_stage_p2(p2: dict[str, Any], p0_info: dict[str, Any]) -> dict[str, Any]:
    rem_res = p2["rem_k64_results"]
    orth_res = p2["null_rand_rem_orth_results"]
    raw_res = p2["null_rand_raw_results"]
    bf16_ppl = p0_info["bf16_ppl"]
    bf16_dream = p0_info["bf16_dream_amp"]
    bf16_adv = p0_info["bf16_adv_amp"]

    for eps in REM_EPS_LADDER:
        ek = fmt_eps_key(eps)
        require(ek in rem_res, f"Missing REM ladder dose {ek}")
        rec = rem_res[ek]
        d_amp = float(rec["dream_and_adv"]["dream_amplification_norm"])
        a_amp = float(rec["dream_and_adv"]["adv_pert_l2_over_l1_prenorm"])
        recomp_dred = (bf16_dream - d_amp) / bf16_dream
        recomp_ared = (bf16_adv - a_amp) / bf16_adv
        require(abs(recomp_dred - float(rec["dream_rel_reduction_vs_bf16"])) <= FLOAT_CHECK_TOL, f"P2 dream_rel_reduction mismatch at {ek}")
        require(abs(recomp_ared - float(rec["adv_rel_reduction_vs_bf16"])) <= FLOAT_CHECK_TOL, f"P2 adv_rel_reduction mismatch at {ek}")

    for eps in REM_NULL_BASE:
        ek = fmt_eps_key(eps)
        require(ek in orth_res and ek in raw_res, f"Missing matched null dose {ek}")

    # Independently recompute eps* selection
    therapeutic_pool = [e for e in REM_EPS_LADDER if 0.0 < e <= 1.50]
    safe_p_cands = [
        e
        for e in therapeutic_pool
        if float(rem_res[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"]) <= 0.05
        and int(rem_res[fmt_eps_key(e)]["prompts_16"]["n_correct"]) >= REF_BF16_PROMPTS
        and max(
            float(rem_res[fmt_eps_key(e)]["dream_rel_reduction_vs_bf16"]),
            float(rem_res[fmt_eps_key(e)]["adv_rel_reduction_vs_bf16"]),
        )
        > 0.0
    ]
    require(len(safe_p_cands) > 0, "Expected at least one safe prompt-preserving REM dose")
    recomp_eps_star = max(
        safe_p_cands,
        key=lambda e: (
            0.5
            * (
                float(rem_res[fmt_eps_key(e)]["dream_rel_reduction_vs_bf16"])
                + float(rem_res[fmt_eps_key(e)]["adv_rel_reduction_vs_bf16"])
            ),
            -float(rem_res[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"]),
        ),
    )
    gates = p2["gates"]
    require(abs(float(gates["selected_eps_star"]) - recomp_eps_star) <= 1e-9, "P2 selected_eps_star mismatch")

    ek_star = fmt_eps_key(recomp_eps_star)
    r_star = rem_res[ek_star]
    o_star = orth_res[ek_star]
    u_star = raw_res[ek_star]

    p2a_verdict, beats_orth, beats_raw = classify_p2a(
        rem_kld=float(r_star["wt2_val"]["wt2_kld_vs_bf16"]),
        rem_prompts=int(r_star["prompts_16"]["n_correct"]),
        rem_dred=float(r_star["dream_rel_reduction_vs_bf16"]),
        rem_ared=float(r_star["adv_rel_reduction_vs_bf16"]),
        orth_dred=float(o_star["dream_rel_reduction_vs_bf16"]),
        orth_ared=float(o_star["adv_rel_reduction_vs_bf16"]),
        raw_kld=float(u_star["wt2_val"]["wt2_kld_vs_bf16"]),
        raw_dred=float(u_star["dream_rel_reduction_vs_bf16"]),
        raw_ared=float(u_star["adv_rel_reduction_vs_bf16"]),
    )
    g2a = gates["P2a_therapeutic_window"]
    require(g2a["verdict"] == p2a_verdict, "P2a verdict mismatch against independent recomputation")
    require(g2a["beats_orth_suppression"] is beats_orth, "P2a beats_orth_suppression mismatch")
    require(g2a["beats_raw_pareto"] is beats_raw, "P2a beats_raw_pareto mismatch")

    # Independently recompute P2b overdose cliff
    klds = {e: float(rem_res[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"]) for e in REM_EPS_LADDER}
    ppls = {e: float(rem_res[fmt_eps_key(e)]["wt2_val"]["wt2_ppl"]) for e in REM_EPS_LADDER}
    prs = {e: int(rem_res[fmt_eps_key(e)]["prompts_16"]["n_correct"]) for e in REM_EPS_LADDER}
    high = (1.50, 2.00, 2.50)
    max_kld_high = max(klds[e] for e in high)
    max_ppl_high = max(ppls[e] for e in high)
    min_pr_high = min(prs[e] for e in high)
    kld_jump_2p5 = klds[2.50] / klds[1.00]
    step_ratios = [
        klds[REM_EPS_LADDER[i]] / klds[REM_EPS_LADDER[i - 1]]
        for i in range(1, len(REM_EPS_LADDER))
        if REM_EPS_LADDER[i] >= 1.50
    ]
    max_step = max(step_ratios)
    ppl_ratio = max_ppl_high / bf16_ppl

    p2b_verdict = classify_p2b(max_kld_high, max_step, kld_jump_2p5, ppl_ratio, min_pr_high)
    g2b = gates["P2b_live_overdose_cliff"]
    require(g2b["verdict"] == p2b_verdict, "P2b verdict mismatch against independent recomputation")
    require(abs(float(g2b["kld_jump_2p5_over_1p0"]) - kld_jump_2p5) <= 1e-3, "P2b kld_jump_2p5_over_1p0 mismatch")
    require(abs(float(g2b["max_step_kld_ratio_high"]) - max_step) <= 1e-3, "P2b max_step_kld_ratio_high mismatch")
    require(abs(float(g2b["max_kld_high_dose"]) - max_kld_high) <= FLOAT_CHECK_TOL, "P2b max_kld_high_dose mismatch")

    return {
        "selected_eps_star": recomp_eps_star,
        "P2a_therapeutic_window": p2a_verdict,
        "P2b_live_overdose_cliff": p2b_verdict,
        "kld_jump_2p5_over_1p0": round(kld_jump_2p5, 4),
    }


def verify_stage_p1c_rtn(p1_rtn: dict[str, Any]) -> dict[str, Any]:
    cs = p1_rtn["cached_cholesky_summary"]
    require(int(cs["n_cholesky_passes_total"]) == 3, "Expected exactly 3 cached Cholesky passes")
    require(int(cs["z_cache_fp32_fallback_tensors"]) == 0, "Expected 0 fp32 Z-cache fallbacks")
    for ar_key, cnt in cs["fp64_fallbacks_by_arel"].items():
        require(int(cnt) == 0, f"Unexpected fp64 fallback for a_rel={ar_key}")

    amgm_map = cs["amgm_and_torpor_by_cfg"]
    for ck in ALL_5_WT_KEYS:
        require(ck in amgm_map, f"Missing AM-GM summary for {ck}")
        require(amgm_map[ck]["am_gm_bound_pass"] is True, f"AM-GM bound failed for {ck}")
        require(float(amgm_map[ck]["max_emp_over_theo_amgm_ratio"]) <= AMGM_MAX_RATIO_TOL, f"AM-GM ratio exceeded for {ck}")

    curve = p1_rtn["uncapped_3b_curve"]
    for ck in UNCAPPED_3B_KEYS:
        require(ck in curve, f"Missing uncapped 3-bit config {ck}")
        gmax = float(curve[ck]["weight_stats"]["global_max_abs"])
        gibbs_ok = gmax <= GIBBS_CEILING
        require(curve[ck]["gibbs_ringing_eliminated"] is gibbs_ok, f"Gibbs flag mismatch for {ck}")

    all_gibbs_free = all(float(curve[ck]["weight_stats"]["global_max_abs"]) <= GIBBS_CEILING for ck in UNCAPPED_3B_KEYS)
    recomp_best = min(
        UNCAPPED_3B_KEYS,
        key=lambda ck: (
            float(curve[ck]["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"]),
            -int(curve[ck]["rtn_3b"]["prompts_16"]["n_correct"]),
            float(curve[ck]["rtn_3b"]["wt2_val"]["wt2_ppl"]),
        ),
    )
    require(p1_rtn["selected_best_wt_3b"]["cfg_key"] == recomp_best, "selected_best_wt_3b mismatch")

    best_kld = float(curve[recomp_best]["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
    best_ppl = float(curve[recomp_best]["rtn_3b"]["wt2_val"]["wt2_ppl"])
    base_3b_kld = float(p1_rtn["rtn_3b"]["base"]["wt2_val"]["wt2_kld_vs_bf16"])
    torp_3b_kld = float(p1_rtn["rtn_3b"]["torpor_freeze_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
    wt15_kld = float(curve["wt_a1.5e-1_g0.50"]["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
    nu15_kld = float(p1_rtn["rtn_3b"]["null_unif_a1.5e-1_g0.50"]["wt2_val"]["wt2_kld_vs_bf16"])

    wt_s1_bf16 = float(p1_rtn["bf16_arms"]["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
    torp_4b_bf16 = float(p1_rtn["bf16_arms"]["torpor_freeze_4b"]["wt2_val"]["wt2_kld_vs_bf16"])
    wt_s1_4b_rtn = float(p1_rtn["rtn_4b"]["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
    torp_4b_rtn = float(p1_rtn["rtn_4b"]["torpor_freeze_4b"]["wt2_val"]["wt2_kld_vs_bf16"])

    uncapped_verdict = classify_uncapped_3b(all_gibbs_free, best_kld, best_ppl, torp_3b_kld, base_3b_kld)
    torpor_verdict, pass_3b, pass_4b = classify_torpor(
        best_kld, torp_3b_kld, wt15_kld, nu15_kld, wt_s1_bf16, torp_4b_bf16, wt_s1_4b_rtn, torp_4b_rtn
    )

    gates = p1_rtn["gates"]
    require(gates["uncapped_3b_vs_hard_shy"]["verdict"] == uncapped_verdict, "uncapped_3b verdict mismatch")
    require(gates["torpor_freeze_anti_example"]["verdict"] == torpor_verdict, "torpor verdict mismatch")
    require(gates["torpor_freeze_anti_example"]["torpor_3b_pass"] is pass_3b, "torpor_3b_pass mismatch")
    require(gates["torpor_freeze_anti_example"]["torpor_4b_pass"] is pass_4b, "torpor_4b_pass mismatch")

    return {
        "best_wt_3b_key": recomp_best,
        "best_wt_3b_rtn_kld": best_kld,
        "P1b_uncapped_3b_vs_hard_shy": uncapped_verdict,
        "torpor_freeze_anti_example": torpor_verdict,
    }


def verify_resume_links(obj: dict[str, Any], p0: dict[str, Any], p2: dict[str, Any], p1_rtn: dict[str, Any], label: str) -> None:
    rm = obj.get("resumed_from_sealed_receipts")
    require(isinstance(rm, dict), f"Missing resumed_from_sealed_receipts in {label}")
    require(rm.get("stage_p0_parity_receipt_sha256") == p0["receipt_sha256"], f"Resume P0 SHA mismatch in {label}")
    require(rm.get("stage_p2_rem_ladder_receipt_sha256") == p2["receipt_sha256"], f"Resume P2 SHA mismatch in {label}")
    require(rm.get("stage_p1c_uncapped_rtn_receipt_sha256") == p1_rtn["receipt_sha256"], f"Resume P1c-rtn SHA mismatch in {label}")


def verify_stage_p1c_pcwsc(
    p1_pcwsc: dict[str, Any],
    p0: dict[str, Any],
    p2: dict[str, Any],
    p1_rtn: dict[str, Any],
) -> dict[str, Any]:
    verify_resume_links(p1_pcwsc, p0, p2, p1_rtn, "stage_p1c_pcwsc_uncapped.json")
    require(
        p1_pcwsc["selected_best_wt_3b"]["cfg_key"] == p1_rtn["selected_best_wt_3b"]["cfg_key"],
        "P1c-pcwsc selected_best_wt_3b mismatch vs P1c-rtn",
    )

    pc4 = p1_pcwsc["pcwsc_drq_4b"]
    pc3 = p1_pcwsc["pcwsc_drq_3b"]
    b4 = float(pc4["base"]["wt2_val"]["wt2_kld_vs_bf16"])
    w4 = float(pc4["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
    t4 = float(pc4["torpor_freeze_4b"]["wt2_val"]["wt2_kld_vs_bf16"])
    b3 = float(pc3["base"]["wt2_val"]["wt2_kld_vs_bf16"])
    w3 = float(pc3["best_wt_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
    t3 = float(pc3["torpor_freeze_3b"]["wt2_val"]["wt2_kld_vs_bf16"])

    v4 = classify_p1c_4b(w4, b4, t4)
    v3 = classify_p1c_3b(w3, b3, t3)
    g4 = p1_pcwsc["gates"]["P1c_4b_pcwsc_drq"]
    g3 = p1_pcwsc["gates"]["P1c_3b_pcwsc_drq"]

    require(g4["verdict"] == v4, "P1c_4b_pcwsc_drq verdict mismatch")
    require(g3["verdict"] == v3, "P1c_3b_pcwsc_drq verdict mismatch")
    require(abs(float(g4["delta_kld_wt_minus_base"]) - (w4 - b4)) <= FLOAT_CHECK_TOL, "P1c 4b delta_base mismatch")
    require(abs(float(g4["delta_kld_wt_minus_torpor"]) - (w4 - t4)) <= FLOAT_CHECK_TOL, "P1c 4b delta_torpor mismatch")
    require(abs(float(g3["delta_kld_wt_minus_base"]) - (w3 - b3)) <= FLOAT_CHECK_TOL, "P1c 3b delta_base mismatch")
    require(abs(float(g3["delta_kld_wt_minus_torpor"]) - (w3 - t3)) <= FLOAT_CHECK_TOL, "P1c 3b delta_torpor mismatch")

    return {
        "P1c_4b_pcwsc_drq": v4,
        "P1c_3b_pcwsc_drq": v3,
        "delta_4b_wt_minus_base": round(w4 - b4, 6),
        "delta_3b_wt_minus_base": round(w3 - b3, 6),
    }


def verify_factorial_bucket(bucket: dict[str, Any], stored: dict[str, Any], label: str) -> None:
    kb = float(bucket["base"]["wt2_val"]["wt2_kld_vs_bf16"])
    kw = float(bucket["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
    kr = float(bucket["rem_only"]["wt2_val"]["wt2_kld_vs_bf16"])
    kwr = float(bucket["braid_wt_then_rem"]["wt2_val"]["wt2_kld_vs_bf16"])
    krw = float(bucket["braid_rem_then_wt"]["wt2_val"]["wt2_kld_vs_bf16"])
    pwr = float(bucket["braid_wt_then_rem"]["wt2_val"]["wt2_ppl"])
    prw = float(bucket["braid_rem_then_wt"]["wt2_val"]["wt2_ppl"])

    require(abs(float(stored["interaction_delta_kld_wt_then_rem"]) - (kwr - kw - kr + kb)) <= FLOAT_CHECK_TOL, f"P3 interaction_wr mismatch in {label}")
    require(abs(float(stored["interaction_delta_kld_rem_then_wt"]) - (krw - kw - kr + kb)) <= FLOAT_CHECK_TOL, f"P3 interaction_rw mismatch in {label}")
    require(abs(float(stored["order_abs_diff_kld"]) - abs(kwr - krw)) <= FLOAT_CHECK_TOL, f"P3 order_abs_diff_kld mismatch in {label}")
    require(abs(float(stored["order_abs_diff_ppl"]) - abs(pwr - prw)) <= FLOAT_CHECK_TOL, f"P3 order_abs_diff_ppl mismatch in {label}")


def verify_stage_p3(
    p3: dict[str, Any],
    p0: dict[str, Any],
    p2: dict[str, Any],
    p1_rtn: dict[str, Any],
    p1_pcwsc: dict[str, Any],
    prior_verdicts: dict[str, str],
) -> dict[str, Any]:
    verify_resume_links(p3, p0, p2, p1_rtn, "stage_p3_braid.json")
    require(
        abs(float(p3["braid_config"]["rem_eps_star"]) - float(p2["gates"]["selected_eps_star"])) <= 1e-9,
        "P3 braid rem_eps_star mismatch vs P2",
    )

    # Cross-stage consistency on base & wt_safe_1
    require(
        abs(
            float(p3["braid_4b_pcwsc_drq"]["base"]["wt2_val"]["wt2_kld_vs_bf16"])
            - float(p1_pcwsc["pcwsc_drq_4b"]["base"]["wt2_val"]["wt2_kld_vs_bf16"])
        )
        <= FLOAT_CHECK_TOL,
        "P3 vs P1c 4b PC-WSC base KLD mismatch",
    )

    fsum = p3["factorial_and_commutator_summary"]
    verify_factorial_bucket(p3["braid_bf16"], fsum["bf16"], "bf16")
    verify_factorial_bucket(p3["braid_4b_rtn"], fsum["rtn_4b"], "rtn_4b")
    verify_factorial_bucket(p3["braid_4b_pcwsc_drq"], fsum["pcwsc_drq_4b"], "pcwsc_drq_4b")
    verify_factorial_bucket(p3["braid_3b_rtn"], fsum["rtn_3b"], "rtn_3b")

    p3_verdict = classify_p3_braid(
        bf16_kld_wr=float(fsum["bf16"]["kld_braid_wt_then_rem"]),
        bf16_int_wr=float(fsum["bf16"]["interaction_delta_kld_wt_then_rem"]),
        pc4_kld_wr=float(fsum["pcwsc_drq_4b"]["kld_braid_wt_then_rem"]),
        pc4_kld_base=float(fsum["pcwsc_drq_4b"]["kld_base"]),
        pc4_int_wr=float(fsum["pcwsc_drq_4b"]["interaction_delta_kld_wt_then_rem"]),
    )
    require(p3["gates"]["P3_braid_synergy_and_commutator"]["verdict"] == p3_verdict, "P3 braid verdict mismatch")

    zd = p3["zero_drift_verification"]
    require(zd.get("weights_sha256_before") == EXPECTED_WEIGHTS_SHA256, "Zero-drift before SHA mismatch")
    require(zd.get("weights_sha256_after") == EXPECTED_WEIGHTS_SHA256, "Zero-drift after SHA mismatch")
    require(zd.get("exact_bit_match") is True, "Zero-drift exact_bit_match must be True")

    expected_all = {
        **prior_verdicts,
        "P3_braid": p3_verdict,
        "zero_drift": "VERIFIED",
    }
    require(p3["gates"]["all_stage_verdicts_summary"] == expected_all, "P3 all_stage_verdicts_summary mismatch")

    return {
        "P3_braid": p3_verdict,
        "zero_drift": "VERIFIED",
        "rel_frob_commutator": float(p3["commutator_exact_all_layers"]["rel_frob_commutator"]),
    }


def verify_execution_metadata(
    study_dir: pathlib.Path,
    file_shas: dict[str, str],
    receipt_self_shas: dict[str, str],
) -> dict[str, Any]:
    _, meta = load_json_dict(study_dir / "receipts" / "hf_job_execution_metadata.json")
    require(meta.get("schema") == "hf_job_execution_metadata_v2_resumed", "Unexpected execution metadata schema")
    rate = float(meta["hourly_rate_usd"])
    require(abs(rate - 0.8) <= 1e-9, "Expected L4 hourly rate 0.8 USD/hr")

    spend = meta["compute_spend_usd"]
    total_recomp = 0.0
    for key in ("stage1_running_cost_usd", "stage2_running_cost_usd", "prior_cancelled_attempt_cost_usd"):
        job_key = {
            "stage1_running_cost_usd": "stage1_job",
            "stage2_running_cost_usd": "stage2_job",
            "prior_cancelled_attempt_cost_usd": "prior_cancelled_attempt",
        }[key]
        run_secs = float(meta[job_key]["durations"]["running_secs"])
        recomp = run_secs * rate / 3600.0
        require(abs(float(spend[key]) - recomp) <= SPEND_CHECK_TOL, f"Compute spend arithmetic mismatch for {key}")
        total_recomp += recomp
    require(abs(float(spend["total_all_jobs_running_cost_usd"]) - total_recomp) <= SPEND_CHECK_TOL, "Total spend sum mismatch")

    prov = meta["provenance_hashes"]
    require(prov["locked_preregistration_sha256"] == EXPECTED_LOCKED_PREREG_SHA256, "Metadata prereg lock SHA mismatch")
    require(prov["stage1_script_sha256"] == EXPECTED_STAGE1_SCRIPT_SHA256, "Metadata stage1 script SHA mismatch")
    require(prov["stage2_script_sha256"] == EXPECTED_STAGE2_SCRIPT_SHA256, "Metadata stage2 script SHA mismatch")
    for rel, actual_sha in file_shas.items():
        require(prov["file_sha256"].get(rel) == actual_sha, f"Metadata file SHA mismatch for {rel}")
    for rname, self_sha in receipt_self_shas.items():
        require(prov["receipt_self_sha256"].get(rname) == self_sha, f"Metadata receipt self-SHA mismatch for {rname}")

    # Verify both stdout logs exist and match metadata SHA
    for log_name in ("receipts/hf_job_stage1_stdout.log", "receipts/hf_job_stage2_stdout.log"):
        log_path = study_dir / log_name
        require(log_path.exists(), f"Missing stdout log {log_name}")
        require(prov["file_sha256"].get(log_name) == sha256_bytes(log_path.read_bytes()), f"Metadata log SHA mismatch for {log_name}")

    return {
        "total_all_jobs_running_cost_usd": round(total_recomp, 6),
        "stage1_plus_stage2_cost_usd": round(
            float(spend["stage1_running_cost_usd"]) + float(spend["stage2_running_cost_usd"]), 6
        ),
    }


def verify_study(study_dir: pathlib.Path = STUDY_DIR) -> dict[str, Any]:
    neutral_files = check_neutral_tree(study_dir)
    prereg_file_sha, _ = verify_preregistration(study_dir)

    script_path = study_dir / "python" / "run_sleep_part2b.py"
    require(script_path.exists(), "Missing python/run_sleep_part2b.py")
    script_file_sha = sha256_bytes(script_path.read_bytes())
    require(script_file_sha == EXPECTED_STAGE2_SCRIPT_SHA256, "python/run_sleep_part2b.py SHA mismatch")

    receipts_dir = study_dir / "receipts"
    receipt_objs: dict[str, dict[str, Any]] = {}
    file_shas: dict[str, str] = {
        "preregistration.json": prereg_file_sha,
        "python/run_sleep_part2b.py": script_file_sha,
    }
    receipt_self_shas: dict[str, str] = {}

    for fname, expected_stage, expected_script_sha in RECEIPT_SPECS:
        fsha, obj = verify_sealed_receipt(receipts_dir / fname, expected_stage, expected_script_sha)
        receipt_objs[fname] = obj
        file_shas[f"receipts/{fname}"] = fsha
        receipt_self_shas[fname] = str(obj["receipt_sha256"])

    p0 = receipt_objs["stage_p0_parity.json"]
    p2 = receipt_objs["stage_p2_rem_ladder.json"]
    p1_rtn = receipt_objs["stage_p1c_uncapped_rtn.json"]
    p1_pcwsc = receipt_objs["stage_p1c_pcwsc_uncapped.json"]
    p3 = receipt_objs["stage_p3_braid.json"]

    p0_info = verify_stage_p0(p0)
    p2_info = verify_stage_p2(p2, p0_info)
    p1_rtn_info = verify_stage_p1c_rtn(p1_rtn)
    p1_pcwsc_info = verify_stage_p1c_pcwsc(p1_pcwsc, p0, p2, p1_rtn)

    prior_verdicts = {
        "P0_parity": p0_info["verdict"],
        "P2a_therapeutic_window": p2_info["P2a_therapeutic_window"],
        "P2b_live_overdose_cliff": p2_info["P2b_live_overdose_cliff"],
        "P1b_uncapped_3b_vs_hard_shy": p1_rtn_info["P1b_uncapped_3b_vs_hard_shy"],
        "torpor_freeze_anti_example": p1_rtn_info["torpor_freeze_anti_example"],
        "P1c_4b_pcwsc_drq": p1_pcwsc_info["P1c_4b_pcwsc_drq"],
        "P1c_3b_pcwsc_drq": p1_pcwsc_info["P1c_3b_pcwsc_drq"],
    }
    p3_info = verify_stage_p3(p3, p0, p2, p1_rtn, p1_pcwsc, prior_verdicts)
    meta_info = verify_execution_metadata(study_dir, file_shas, receipt_self_shas)

    return {
        "status": "PASS",
        "study_id": "sleep-consolidation-nanbeige43-part2b",
        "neutral_files_checked": neutral_files,
        "locked_preregistration_sha256": EXPECTED_LOCKED_PREREG_SHA256,
        "selected_eps_star": p2_info["selected_eps_star"],
        "selected_best_wt_3b": p1_rtn_info["best_wt_3b_key"],
        "verdicts": {
            **prior_verdicts,
            "P3_braid": p3_info["P3_braid"],
            "zero_drift": p3_info["zero_drift"],
        },
        "key_metrics": {
            "p2b_kld_jump_2p5_over_1p0": p2_info["kld_jump_2p5_over_1p0"],
            "best_wt_3b_rtn_kld": p1_rtn_info["best_wt_3b_rtn_kld"],
            "delta_4b_pcwsc_wt_minus_base": p1_pcwsc_info["delta_4b_wt_minus_base"],
            "delta_3b_pcwsc_wt_minus_base": p1_pcwsc_info["delta_3b_wt_minus_base"],
            "p3_rel_frob_commutator": p3_info["rel_frob_commutator"],
        },
        "compute_spend_usd": meta_info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Part-2B sleep-consolidation sealed receipts.")
    parser.add_argument("--study-dir", type=pathlib.Path, default=STUDY_DIR)
    args = parser.parse_args(argv)
    summary = verify_study(args.study_dir.resolve())
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
