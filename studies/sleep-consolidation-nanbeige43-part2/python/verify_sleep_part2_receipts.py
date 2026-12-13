#!/usr/bin/env python3
"""Standalone offline receipt verifier and AST mutation suite for the
Nanbeige/Nanbeige4.3-3B smooth Woodbury-Tikhonov WT-NREM, REM overdose,
and braid Part-2 live-GPU study.

Zero third-party dependencies. Zero bare assert statements.
Byte-identical under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import pathlib
import re
import sys
from typing import Any, Callable


STUDY_DIR = pathlib.Path(__file__).resolve().parent.parent
PREREG_PATH = STUDY_DIR / "preregistration.json"
RECEIPTS_DIR = STUDY_DIR / "receipts"

P0_FILENAME = "stage_p0_baseline.json"
STDOUT_FILENAME = "hf_job_stdout.log"
P1_LOG_FILENAME = "stage_p1a_p1b_log_receipt.json"
META_FILENAME = "hf_job_execution_metadata.json"

# Locked pre-execution constants (verbatim from preregistration.json)
EXPECTED_LOCKED_PREREG_SHA256 = "b9526051e642da7a6b5d3e0baefd8cc5f6c68ea033b985aef1d14990e42107f2"
EXPECTED_SCRIPT_SHA256 = "6b9b63002237c1e6908f1fe8ab20a03b8bd48a7a188df16b80c36ac383dd4301"
EXPECTED_WEIGHTS_SHA256 = "f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415"
EXPECTED_CALIB_SHA256 = "c7e619174d02a923c890afbf0eb970ac5afb29bc0350fa31f32a61d99d8407e4"
EXPECTED_EVAL_SHA256 = "d05ef39ba38c6c9d1aa8e27177b48784ffb6875999902661035ceac3e4e7dd29"

REF_BF16_PPL = 31.7334
REF_BF16_PROMPTS = 9
REF_BF16_TOTAL_PROMPTS = 16
REF_BF16_HOLONOMY = 5.341537
REF_BF16_DREAM_AMP = 0.571383
REF_BF16_ADV_AMP = 0.366706
REF_L0_QKV_COS = 0.014497
REF_L0_QKV_GEN_COND = 3987.686279
REF_PART1_HARD_SHY_GIBBS_MAX = 2.296875
REF_PART1_HARD_SHY_3B_KLD = 1.6794

P0_PPL_TOL = 0.02
P0_SCALAR_TOL = 0.005
P0_COS_TOL = 1e-3
P0_GEN_COND_REL_TOL = 1e-3
P0_ORTH_TOL = 1e-4
P0_MIN_K_EFF = 16

P1A_GIBBS_CEILING = 1.45
P1A_AMGM_CEILING = 1.001
P1A_BF16_SAFE_KLD = 0.05
P1A_AGGR_KLD_CAP = 1.0

# Neutral-hygiene patterns built programmatically to avoid self-matching literals.
SLASH = chr(47)
FORBIDDEN_LOWER_TOKENS: tuple[bytes, ...] = (
    (SLASH + "ho" + "me" + SLASH).encode("ascii"),
    (SLASH + "mn" + "t" + SLASH).encode("ascii"),
    (SLASH + "us" + "ers" + SLASH).encode("ascii"),
    b"lp" + b"i59",
    b"lp" + b"i-59",
    b"ex" + b"p-lpi",
    b"so" + b"p-",
    b"au" + b"dit-",
    b"tra" + b"ck s",
    b"ale" + b"theia",
)

RE_P0_PARITY = re.compile(
    r"^\[[^|]+\|\s*\+\s*[0-9.]+s\]\s+BF16 PARITY PASS:\s+"
    r"WT2 PPL=(?P<ppl>[0-9.]+)\s+\|\s+Prompts=(?P<p_ok>\d+)/(?P<p_tot>\d+)\s+\|\s+"
    r"Hol=(?P<hol>[0-9.]+)\s+\|\s+DreamAmp=(?P<dream>[0-9.]+)\s+\|\s+"
    r"AdvAmp=(?P<adv>[0-9.]+)\s+\|\s+global_max_abs=(?P<gmax>[0-9.]+)\s*$"
)
RE_P1A_GRID = re.compile(
    r"^\[(?P<ts>[^|]+)\|\s*\+\s*(?P<elapsed>[0-9.]+)s\]\s+P1a\s+(?P<key>wt_a(?P<arel>[0-9eE.-]+)_g(?P<gamma>[0-9.]+)):\s+"
    r"PPL=(?P<ppl>[0-9.]+)\s+KLD=(?P<kld>[0-9.]+)\s+Prompts=(?P<p_ok>\d+)/(?P<p_tot>\d+)\s+"
    r"max_abs=(?P<max_abs>[0-9.]+)\s+\(gibbs_ok=(?P<gibbs>True|False)\)\s+"
    r"g128=(?P<g128>[0-9.]+)\s+frob_r=(?P<frob>[0-9.]+)\s+amgm_max_r=(?P<amgm>[0-9.]+)\s*$"
)
RE_P1A_SEL = re.compile(
    r"^\[(?P<ts>[^|]+)\|\s*\+\s*(?P<elapsed>[0-9.]+)s\]\s+Selected WT-NREM configs:\s+"
    r"safe_1=(?P<s1>\S+),\s+safe_2=(?P<s2>\S+),\s+aggr=(?P<ag>\S+)\s+\(n_safe_kld_le_0\.05=(?P<nsafe>\d+)/(?P<ntot>\d+)\)\s*$"
)
RE_P1A_NULL = re.compile(
    r"^\[(?P<ts>[^|]+)\|\s*\+\s*(?P<elapsed>[0-9.]+)s\]\s+P1a\s+(?P<name>null_\S+):\s+"
    r"PPL=(?P<ppl>[0-9.]+)\s+KLD=(?P<kld>[0-9.]+)\s+Prompts=(?P<p_ok>\d+)/(?P<p_tot>\d+)"
    r"(?:\s+max_abs=(?P<max_abs>[0-9.]+))?\s+frob_r=(?P<frob>[0-9.]+)\s*$"
)
RE_P1B_RTN = re.compile(
    r"^\[(?P<ts>[^|]+)\|\s*\+\s*(?P<elapsed>[0-9.]+)s\]\s+P1b RTN \[(?P<arm>[^\]]+)\]:\s+"
    r"4b PPL=(?P<ppl4>[0-9.]+)\s+KLD=(?P<kld4>[0-9.]+)\s+P=(?P<p4_ok>\d+)/(?P<p4_tot>\d+)\s+\|\s+"
    r"3b PPL=(?P<ppl3>[0-9.]+)\s+KLD=(?P<kld3>[0-9.]+)\s+P=(?P<p3_ok>\d+)/(?P<p3_tot>\d+)\s*$"
)
RE_P1C_ENTER = re.compile(r"^\[(?P<ts>[^|]+)\|\s*\+\s*(?P<elapsed>[0-9.]+)s\]\s+=== STAGE P1c:")


class VerificationError(RuntimeError):
    """Fail-closed exception raised on any receipt, hash, or schema violation."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check_neutral_bytes(raw: bytes, label: str) -> None:
    low = raw.lower()
    for tok in FORBIDDEN_LOWER_TOKENS:
        if tok in low:
            raise VerificationError(f"Neutral hygiene violation in {label}: forbidden token {tok!r}")


def load_strict_json_file(path: pathlib.Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise VerificationError(f"Expected JSON object in {path.name}")
    return raw, obj


def parse_stdout_log(log_text: str) -> dict[str, Any]:
    """Independently parse Stage P0 summary, P1a grid/nulls, P1b RTN, and P1c timeout marker."""
    p0_line: dict[str, Any] = {}
    p1a_grid: dict[str, Any] = {}
    p1a_nulls: dict[str, Any] = {}
    p1b_4b: dict[str, Any] = {}
    p1b_3b: dict[str, Any] = {}
    selected: dict[str, Any] = {}
    p1c_enter: dict[str, Any] = {}

    for line in log_text.splitlines():
        m0 = RE_P0_PARITY.match(line)
        if m0:
            p0_line = {
                "wt2_ppl": float(m0.group("ppl")),
                "prompts_correct": int(m0.group("p_ok")),
                "prompts_total": int(m0.group("p_tot")),
                "holonomy": float(m0.group("hol")),
                "dream_amp": float(m0.group("dream")),
                "adv_amp": float(m0.group("adv")),
                "global_max_abs": float(m0.group("gmax")),
            }
            continue
        m1 = RE_P1A_GRID.match(line)
        if m1:
            p1a_grid[m1.group("key")] = {
                "a_rel": float(m1.group("arel")),
                "gamma": float(m1.group("gamma")),
                "wt2_ppl": float(m1.group("ppl")),
                "wt2_kld_vs_bf16": float(m1.group("kld")),
                "prompts_correct": int(m1.group("p_ok")),
                "prompts_total": int(m1.group("p_tot")),
                "global_max_abs": float(m1.group("max_abs")),
                "gibbs_ok": m1.group("gibbs") == "True",
                "mean_group128_max_abs": float(m1.group("g128")),
                "frob_ratio_vs_bf16": float(m1.group("frob")),
                "amgm_max_emp_over_theo_ratio": float(m1.group("amgm")),
                "log_ts_utc": m1.group("ts").strip(),
                "log_elapsed_secs": float(m1.group("elapsed")),
            }
            continue
        ms = RE_P1A_SEL.match(line)
        if ms:
            selected = {
                "wt_safe_1": ms.group("s1"),
                "wt_safe_2": ms.group("s2"),
                "wt_aggr": ms.group("ag"),
                "n_safe_kld_le_0_05": int(ms.group("nsafe")),
                "n_grid_total": int(ms.group("ntot")),
                "log_ts_utc": ms.group("ts").strip(),
                "log_elapsed_secs": float(ms.group("elapsed")),
            }
            continue
        mn = RE_P1A_NULL.match(line)
        if mn:
            name = mn.group("name")
            rec: dict[str, Any] = {
                "matched_to": "wt_safe_1" if name in ("null_unif_frob", "null_rand_spd") else "wt_aggr",
                "wt2_ppl": float(mn.group("ppl")),
                "wt2_kld_vs_bf16": float(mn.group("kld")),
                "prompts_correct": int(mn.group("p_ok")),
                "prompts_total": int(mn.group("p_tot")),
                "frob_ratio_vs_bf16": float(mn.group("frob")),
                "log_ts_utc": mn.group("ts").strip(),
                "log_elapsed_secs": float(mn.group("elapsed")),
            }
            if mn.group("max_abs") is not None:
                rec["global_max_abs"] = float(mn.group("max_abs"))
            p1a_nulls[name] = rec
            continue
        mr = RE_P1B_RTN.match(line)
        if mr:
            arm = mr.group("arm")
            p1b_4b[arm] = {
                "wt2_ppl": float(mr.group("ppl4")),
                "wt2_kld_vs_bf16": float(mr.group("kld4")),
                "prompts_correct": int(mr.group("p4_ok")),
                "prompts_total": int(mr.group("p4_tot")),
                "log_ts_utc": mr.group("ts").strip(),
                "log_elapsed_secs": float(mr.group("elapsed")),
            }
            p1b_3b[arm] = {
                "wt2_ppl": float(mr.group("ppl3")),
                "wt2_kld_vs_bf16": float(mr.group("kld3")),
                "prompts_correct": int(mr.group("p3_ok")),
                "prompts_total": int(mr.group("p3_tot")),
                "log_ts_utc": mr.group("ts").strip(),
                "log_elapsed_secs": float(mr.group("elapsed")),
            }
            continue
        mc = RE_P1C_ENTER.match(line)
        if mc:
            p1c_enter = {
                "log_ts_utc": mc.group("ts").strip(),
                "log_elapsed_secs": float(mc.group("elapsed")),
            }

    return {
        "p0_line": p0_line,
        "p1a_bf16_grid": p1a_grid,
        "selected_wt_configs": selected,
        "p1a_bf16_nulls": p1a_nulls,
        "p1b_rtn_4b": p1b_4b,
        "p1b_rtn_3b": p1b_3b,
        "p1c_enter": p1c_enter,
    }


def verify_stage_p0_integrity_and_gate(
    prereg: dict[str, Any],
    p0: dict[str, Any],
) -> dict[str, Any]:
    """Verify P0 self-seal hash, prereg provenance, NVML energy consistency, and 10 P0 parity checks."""
    # Self-seal check
    claimed_sha = p0.get("receipt_sha256")
    require(isinstance(claimed_sha, str), "Missing or invalid P0 receipt_sha256")
    body = dict(p0)
    body.pop("receipt_sha256", None)
    recomputed_sha = sha256_bytes(canonical_json_bytes(body))
    require(recomputed_sha == claimed_sha, f"P0 self-seal mismatch: {recomputed_sha} != {claimed_sha}")

    # Provenance hashes
    require(
        prereg.get("locked_preregistration_sha256") == EXPECTED_LOCKED_PREREG_SHA256,
        "Preregistration locked SHA-256 mismatch",
    )
    require(p0.get("prereg_sha256") == EXPECTED_LOCKED_PREREG_SHA256, "P0 prereg_sha256 mismatch")
    require(
        prereg.get("environment_and_compute_budget", {}).get("script_sha256") == EXPECTED_SCRIPT_SHA256,
        "Preregistration script_sha256 mismatch",
    )
    require(p0.get("script_sha256") == EXPECTED_SCRIPT_SHA256, "P0 script_sha256 mismatch")

    # 10 Preregistered P0 parity criteria
    c_weights = p0.get("weights_sha256_before") == EXPECTED_WEIGHTS_SHA256
    c_calib = p0.get("calib_tokens_sha256") == EXPECTED_CALIB_SHA256
    c_eval = p0.get("eval_tokens_sha256") == EXPECTED_EVAL_SHA256

    bf16 = p0["bf16_baseline"]
    wt2_ppl = float(bf16["wt2_val"]["wt2_ppl"])
    c_ppl = abs(wt2_ppl - REF_BF16_PPL) < P0_PPL_TOL

    prompts = bf16["prompts_16"]
    items = prompts["items"]
    item_correct_sum = sum(1 for it in items if it.get("correct") is True)
    c_prompts = (
        int(prompts["n_correct"]) == REF_BF16_PROMPTS
        and int(prompts["n_prompts"]) == REF_BF16_TOTAL_PROMPTS
        and len(items) == REF_BF16_TOTAL_PROMPTS
        and item_correct_sum == REF_BF16_PROMPTS
    )

    hol = float(bf16["bf16_holonomy_loop_delta_ratio"])
    c_hol = abs(hol - REF_BF16_HOLONOMY) < P0_SCALAR_TOL

    dream_amp = float(bf16["dream_and_adv"]["dream_amplification_norm"])
    c_dream = abs(dream_amp - REF_BF16_DREAM_AMP) < P0_SCALAR_TOL

    adv_amp = float(bf16["dream_and_adv"]["adv_pert_l2_over_l1_prenorm"])
    c_adv = abs(adv_amp - REF_BF16_ADV_AMP) < P0_SCALAR_TOL

    fast = p0["fast_hessian_and_rem"]
    l0 = fast["l0_qkv_parity"]["observed"]
    l0_cos = float(l0["cosine_sim"])
    l0_gc = float(l0["gen_cond_lmax_norm"])
    c_l0 = (
        abs(l0_cos - REF_L0_QKV_COS) <= P0_COS_TOL
        and abs(l0_gc - REF_L0_QKV_GEN_COND) / REF_L0_QKV_GEN_COND <= P0_GEN_COND_REL_TOL
    )

    rem = fast["rem_subspace_extraction"]
    c_orth = (
        float(rem["max_v_rem_orth_leak"]) < P0_ORTH_TOL
        and float(rem["max_v_rand_rem_orth_leak"]) < P0_ORTH_TOL
        and float(rem["max_v_rem_gram_err"]) < P0_ORTH_TOL
        and int(rem["min_k_eff"]) >= P0_MIN_K_EFF
        and fast.get("full_eigh_used") is False
    )

    # Sealed Stage P0 NVML telemetry arithmetic checks
    nvml = p0["nvml_telemetry"]
    e_j = float(nvml["energy_j_run"])
    e_wh = float(nvml["energy_wh_run"])
    toks = int(nvml["total_tokens_processed"])
    j_per_tok = float(nvml["energy_j_per_tok"])
    tok_per_j = float(nvml["energy_tok_per_j"])
    avg_w = float(nvml["nvml_avg_power_w"])
    wall_s = float(nvml["nvml_wall_secs"])
    require(toks > 0 and e_j > 0.0 and wall_s > 0.0, "Invalid P0 NVML positive counters")
    require(abs(e_j / 3600.0 - e_wh) <= 1e-4, "P0 NVML Wh/J mismatch")
    require(abs(e_j / toks - j_per_tok) <= 1e-5, "P0 NVML J/tok mismatch")
    require(abs(toks / e_j - tok_per_j) <= 1e-4, "P0 NVML tok/J mismatch")
    require(abs(avg_w * wall_s - e_j) / e_j <= 5e-3, "P0 NVML power*time vs energy mismatch")

    p0_checks = {
        "weights_sha256_before": c_weights,
        "calib_tokens_sha256": c_calib,
        "eval_tokens_sha256": c_eval,
        "bf16_wt2_ppl_parity": c_ppl,
        "bf16_prompts_parity": c_prompts,
        "bf16_holonomy_parity": c_hol,
        "bf16_dream_amp_parity": c_dream,
        "bf16_adv_amp_parity": c_adv,
        "l0_qkv_hessian_parity": c_l0,
        "rem_orthogonality_and_zero_eigh": c_orth,
    }
    verdict = "VERIFIED" if all(p0_checks.values()) else "FALSIFIED"
    return {
        "verdict": verdict,
        "receipt_sha256_verified": True,
        "checks": p0_checks,
        "nvml_p0_consistent": True,
    }


def select_wt_configs_deterministic(grid: dict[str, Any]) -> dict[str, Any]:
    """Recompute preregistered deterministic WT-NREM config selection independently."""
    all_keys = list(grid.keys())
    require(len(all_keys) == 10, f"Expected 10 P1a grid configs, found {len(all_keys)}")
    safe_keys = [k for k in all_keys if float(grid[k]["wt2_kld_vs_bf16"]) <= P1A_BF16_SAFE_KLD]
    safe_prompt_keys = [k for k in safe_keys if int(grid[k]["prompts_correct"]) >= REF_BF16_PROMPTS]

    if safe_prompt_keys:
        wt_safe_1 = min(
            safe_prompt_keys,
            key=lambda k: (float(grid[k]["frob_ratio_vs_bf16"]), float(grid[k]["wt2_kld_vs_bf16"])),
        )
    elif safe_keys:
        wt_safe_1 = min(
            safe_keys,
            key=lambda k: (float(grid[k]["frob_ratio_vs_bf16"]), float(grid[k]["wt2_kld_vs_bf16"])),
        )
    else:
        wt_safe_1 = min(all_keys, key=lambda k: float(grid[k]["wt2_kld_vs_bf16"]))

    rem_safe = [k for k in safe_keys if k != wt_safe_1]
    rem_safe_diff_a = [k for k in rem_safe if float(grid[k]["a_rel"]) != float(grid[wt_safe_1]["a_rel"])]
    if rem_safe_diff_a:
        wt_safe_2 = min(
            rem_safe_diff_a,
            key=lambda k: (
                float(grid[k]["frob_ratio_vs_bf16"]),
                -int(grid[k]["prompts_correct"]),
                float(grid[k]["wt2_kld_vs_bf16"]),
            ),
        )
    elif rem_safe:
        wt_safe_2 = min(
            rem_safe,
            key=lambda k: (
                float(grid[k]["frob_ratio_vs_bf16"]),
                -int(grid[k]["prompts_correct"]),
                float(grid[k]["wt2_kld_vs_bf16"]),
            ),
        )
    else:
        rem_all = [k for k in all_keys if k != wt_safe_1]
        wt_safe_2 = min(rem_all, key=lambda k: float(grid[k]["wt2_kld_vs_bf16"]))

    aggr_pool = [k for k in all_keys if k not in (wt_safe_1, wt_safe_2)]
    aggr_target = "wt_a1.5e-1_g0.50"
    if aggr_target in aggr_pool and float(grid[aggr_target]["wt2_kld_vs_bf16"]) <= P1A_AGGR_KLD_CAP:
        wt_aggr = aggr_target
    else:
        aggr_bounded = [k for k in aggr_pool if float(grid[k]["wt2_kld_vs_bf16"]) <= P1A_AGGR_KLD_CAP]
        pool = aggr_bounded if aggr_bounded else aggr_pool
        wt_aggr = min(
            pool,
            key=lambda k: (float(grid[k]["frob_ratio_vs_bf16"]), float(grid[k]["wt2_kld_vs_bf16"])),
        )

    return {
        "wt_safe_1": wt_safe_1,
        "wt_safe_2": wt_safe_2,
        "wt_aggr": wt_aggr,
        "n_safe_kld_le_0_05": len(safe_keys),
    }


def grade_stage_p1a_and_p1b(p1_rec: dict[str, Any]) -> dict[str, Any]:
    """Grade P1a (Gibbs elimination, AM-GM cap, BF16 null dominance) and P1b (4-bit & 3-bit RTN + bit-width law)."""
    grid = p1_rec["p1a_bf16_grid"]
    nulls = p1_rec["p1a_bf16_nulls"]
    rtn4 = p1_rec["p1b_rtn_4b"]
    rtn3 = p1_rec["p1b_rtn_3b"]
    sel_logged = p1_rec["selected_wt_configs"]

    sel_recomp = select_wt_configs_deterministic(grid)
    selection_matches = (
        sel_recomp["wt_safe_1"] == sel_logged["wt_safe_1"]
        and sel_recomp["wt_safe_2"] == sel_logged["wt_safe_2"]
        and sel_recomp["wt_aggr"] == sel_logged["wt_aggr"]
        and sel_recomp["n_safe_kld_le_0_05"] == int(sel_logged["n_safe_kld_le_0_05"])
    )
    require(selection_matches, f"WT-NREM selection mismatch: {sel_recomp} vs {sel_logged}")

    # P1a checks
    max_global_abs = max(float(v["global_max_abs"]) for v in grid.values())
    max_amgm_ratio = max(float(v["amgm_max_emp_over_theo_ratio"]) for v in grid.values())
    gibbs_all_ok = all(float(v["global_max_abs"]) <= P1A_GIBBS_CEILING for v in grid.values())
    amgm_all_ok = all(float(v["amgm_max_emp_over_theo_ratio"]) <= P1A_AMGM_CEILING for v in grid.values())

    s1_key = sel_recomp["wt_safe_1"]
    s2_key = sel_recomp["wt_safe_2"]
    ag_key = sel_recomp["wt_aggr"]

    wt_safe1_bf16_kld = float(grid[s1_key]["wt2_kld_vs_bf16"])
    wt_safe1_bf16_prompts = int(grid[s1_key]["prompts_correct"])
    null_unif_bf16_kld = float(nulls["null_unif_frob"]["wt2_kld_vs_bf16"])
    null_rand_bf16_kld = float(nulls["null_rand_spd"]["wt2_kld_vs_bf16"])

    bf16_safe_ok = wt_safe1_bf16_kld <= P1A_BF16_SAFE_KLD and wt_safe1_bf16_prompts >= REF_BF16_PROMPTS
    bf16_beats_unif = wt_safe1_bf16_kld < null_unif_bf16_kld
    bf16_beats_rand = wt_safe1_bf16_kld < null_rand_bf16_kld
    bf16_null_dom = bf16_beats_unif and bf16_beats_rand

    p1a_verdict = "VERIFIED" if (gibbs_all_ok and amgm_all_ok and bf16_safe_ok and bf16_null_dom) else "FALSIFIED"

    # Honest aggressive-regime diagnostic: in BF16, uniform scaling beats wt_aggr
    wt_aggr_bf16_kld = float(grid[ag_key]["wt2_kld_vs_bf16"])
    null_unif_aggr_bf16_kld = float(nulls["null_unif_aggr"]["wt2_kld_vs_bf16"])
    aggr_bf16_unif_crossover = null_unif_aggr_bf16_kld < wt_aggr_bf16_kld

    # P1b RTN checks (4-bit and 3-bit)
    wt_arms = ("wt_safe_1", "wt_safe_2", "wt_aggr")
    null_arms = ("null_unif_frob", "null_rand_spd", "null_unif_aggr", "null_rand_spd_aggr")
    arm_to_key = {"wt_safe_1": s1_key, "wt_safe_2": s2_key, "wt_aggr": ag_key}

    base_4b_kld = float(rtn4["base"]["wt2_kld_vs_bf16"])
    best_wt_4b_arm = min(wt_arms, key=lambda a: float(rtn4[a]["wt2_kld_vs_bf16"]))
    best_wt_4b_kld = float(rtn4[best_wt_4b_arm]["wt2_kld_vs_bf16"])
    best_null_4b_kld = min(float(rtn4[a]["wt2_kld_vs_bf16"]) for a in null_arms)

    p1b_4b_beats_base = best_wt_4b_kld < base_4b_kld
    p1b_4b_beats_nulls = best_wt_4b_kld < best_null_4b_kld
    p1b_4b_verdict = "VERIFIED" if (p1b_4b_beats_base and p1b_4b_beats_nulls) else "FALSIFIED"

    base_3b_kld = float(rtn3["base"]["wt2_kld_vs_bf16"])
    best_wt_3b_arm = min(wt_arms, key=lambda a: float(rtn3[a]["wt2_kld_vs_bf16"]))
    best_wt_3b_kld = float(rtn3[best_wt_3b_arm]["wt2_kld_vs_bf16"])
    best_null_3b_kld = min(float(rtn3[a]["wt2_kld_vs_bf16"]) for a in null_arms)

    p1b_3b_beats_base = best_wt_3b_kld < base_3b_kld
    p1b_3b_beats_nulls = best_wt_3b_kld < best_null_3b_kld
    p1b_3b_verdict = "VERIFIED" if (p1b_3b_beats_base and p1b_3b_beats_nulls) else "FALSIFIED"

    p1b_verdict = "VERIFIED" if (p1b_4b_verdict == "VERIFIED" or p1b_3b_verdict == "VERIFIED") else "FALSIFIED"

    # Bit-width scaling law a*(b) proportional to 4^(-b): optimal a_rel shifts up from 4b to 3b
    best_4b_arel = float(grid[arm_to_key[best_wt_4b_arm]]["a_rel"])
    best_3b_arel = float(grid[arm_to_key[best_wt_3b_arm]]["a_rel"])
    bitwidth_shift_up = best_3b_arel > best_4b_arel
    wt_aggr_sign_flip = (
        float(rtn4["wt_aggr"]["wt2_kld_vs_bf16"]) > base_4b_kld
        and float(rtn3["wt_aggr"]["wt2_kld_vs_bf16"]) < base_3b_kld
    )

    return {
        "P1a_verdict": p1a_verdict,
        "P1b_verdict": p1b_verdict,
        "P1b_4bit_subverdict": p1b_4b_verdict,
        "P1b_3bit_subverdict": p1b_3b_verdict,
        "selected_wt_configs": sel_recomp,
        "p1a_checks": {
            "gibbs_ringing_eliminated_all_10": gibbs_all_ok,
            "am_gm_cap_verified_all_10": amgm_all_ok,
            "bf16_safe_kld_and_prompts": bf16_safe_ok,
            "bf16_beats_null_unif_frob": bf16_beats_unif,
            "bf16_beats_null_rand_spd": bf16_beats_rand,
        },
        "p1b_checks": {
            "rtn_4b_best_wt_beats_base": p1b_4b_beats_base,
            "rtn_4b_best_wt_beats_all_nulls": p1b_4b_beats_nulls,
            "rtn_3b_best_wt_beats_base": p1b_3b_beats_base,
            "rtn_3b_best_wt_beats_all_nulls": p1b_3b_beats_nulls,
            "bitwidth_optimal_arel_shifts_up_4b_to_3b": bitwidth_shift_up,
            "wt_aggr_4b_to_3b_sign_flip": wt_aggr_sign_flip,
        },
        "metrics": {
            "max_global_max_abs_grid": round(max_global_abs, 6),
            "part1_hard_shy_gibbs_max_abs": REF_PART1_HARD_SHY_GIBBS_MAX,
            "max_amgm_emp_over_theo": round(max_amgm_ratio, 6),
            "wt_safe1_bf16_kld": wt_safe1_bf16_kld,
            "wt_safe1_kld_rel_vs_unif_pct": round(100.0 * (wt_safe1_bf16_kld - null_unif_bf16_kld) / null_unif_bf16_kld, 2),
            "wt_safe1_kld_rel_vs_rand_pct": round(100.0 * (wt_safe1_bf16_kld - null_rand_bf16_kld) / null_rand_bf16_kld, 2),
            "aggr_bf16_unif_beats_wt_aggr": aggr_bf16_unif_crossover,
            "best_wt_4b_arm": best_wt_4b_arm,
            "best_wt_4b_kld": best_wt_4b_kld,
            "rtn_4b_rel_kld_delta_pct": round(100.0 * (best_wt_4b_kld - base_4b_kld) / base_4b_kld, 2),
            "best_wt_3b_arm": best_wt_3b_arm,
            "best_wt_3b_kld": best_wt_3b_kld,
            "rtn_3b_rel_kld_delta_pct": round(100.0 * (best_wt_3b_kld - base_3b_kld) / base_3b_kld, 2),
            "best_4b_arel": best_4b_arel,
            "best_3b_arel": best_3b_arel,
            "arel_shift_ratio_3b_over_4b": round(best_3b_arel / best_4b_arel, 2),
            "wt_aggr_3b_beats_part1_hard_shy": best_wt_3b_kld < REF_PART1_HARD_SHY_3B_KLD,
        },
    }


def verify_compute_spend_and_unrun_stages(
    meta: dict[str, Any],
    p1_rec: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact HF Jobs compute-spend arithmetic and fail-closed UNRUN grading for timeout stages."""
    dur = meta["durations"]
    sched_s = int(dur["scheduling_secs"])
    run_s = int(dur["running_secs"])
    tot_s = int(dur["total_secs"])
    rate = float(meta["hourly_rate_usd"])

    require(sched_s >= 0 and run_s > 0 and tot_s == sched_s + run_s, "Job duration arithmetic mismatch")
    exp_run_usd = round(run_s * rate / 3600.0, 6)
    exp_tot_usd = round(tot_s * rate / 3600.0, 6)
    spend = meta["compute_spend_usd"]
    require(abs(float(spend["running_secs_cost_usd"]) - exp_run_usd) <= 1e-6, "Running cost USD mismatch")
    require(abs(float(spend["total_secs_cost_usd"]) - exp_tot_usd) <= 1e-6, "Total cost USD mismatch")

    status = meta["status"]
    timed_out = status.get("stage") == "ERROR" and status.get("message") == "Job timeout"
    require(timed_out, "Expected timeout status on truncated execution metadata")

    tb = p1_rec["timeout_boundary"]
    require(tb.get("stage_p1_json_flushed") is False, "stage_p1_json_flushed must be False")
    require(tb.get("stage_p2_json_flushed") is False, "stage_p2_json_flushed must be False")
    require(tb.get("stage_p3_json_flushed") is False, "stage_p3_json_flushed must be False")

    unrun = p1_rec["unrun_stages"]
    for gk in (
        "P1c_pcwsc_drq_showdown_gate",
        "P2a_therapeutic_window",
        "P2b_overdose_cliff",
        "P3_braid_synergy_vs_interference",
    ):
        require(unrun.get(gk) == "UNRUN", f"Unrun stage {gk} must be strictly labeled UNRUN")
    require(unrun.get("weights_sha256_after") is None, "weights_sha256_after must be None when Stage P3 is UNRUN")

    return {
        "P1c_pcwsc_drq_showdown_gate": "UNRUN",
        "P2a_therapeutic_window": "UNRUN",
        "P2b_overdose_cliff": "UNRUN",
        "P3_braid_synergy_vs_interference": "UNRUN",
        "P3_zero_weight_drift": "UNRUN",
        "compute_spend_verified": True,
        "running_secs": run_s,
        "total_secs": tot_s,
        "running_secs_cost_usd": exp_run_usd,
        "total_secs_cost_usd": exp_tot_usd,
    }


def verify_log_crosscheck(
    stdout_bytes: bytes,
    p0: dict[str, Any],
    p1_rec: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    """Verify exact byte SHA-256 and field-for-field parity between raw stdout log and parsed JSON receipt."""
    log_sha = sha256_bytes(stdout_bytes)
    require(p1_rec.get("source_stdout_log_sha256") == log_sha, "P1 log receipt stdout SHA-256 mismatch")
    require(meta.get("provenance_hashes", {}).get("stdout_log_sha256") == log_sha, "Meta stdout SHA-256 mismatch")

    parsed = parse_stdout_log(stdout_bytes.decode("utf-8"))
    require(parsed["p1a_bf16_grid"] == p1_rec["p1a_bf16_grid"], "P1a grid differs from raw stdout log")
    require(parsed["selected_wt_configs"] == p1_rec["selected_wt_configs"], "Selected WT configs differ from raw stdout log")
    require(parsed["p1a_bf16_nulls"] == p1_rec["p1a_bf16_nulls"], "P1a nulls differ from raw stdout log")
    require(parsed["p1b_rtn_4b"] == p1_rec["p1b_rtn_4b"], "P1b 4-bit RTN differs from raw stdout log")
    require(parsed["p1b_rtn_3b"] == p1_rec["p1b_rtn_3b"], "P1b 3-bit RTN differs from raw stdout log")

    p0_log = parsed["p0_line"]
    bf16 = p0["bf16_baseline"]
    require(abs(float(p0_log["wt2_ppl"]) - float(bf16["wt2_val"]["wt2_ppl"])) <= 1e-4, "Stdout vs P0 PPL mismatch")
    require(int(p0_log["prompts_correct"]) == int(bf16["prompts_16"]["n_correct"]), "Stdout vs P0 prompts mismatch")
    require(abs(float(p0_log["holonomy"]) - float(bf16["bf16_holonomy_loop_delta_ratio"])) <= 1e-6, "Stdout vs P0 holonomy mismatch")
    require(abs(float(p0_log["dream_amp"]) - float(bf16["dream_and_adv"]["dream_amplification_norm"])) <= 1e-6, "Stdout vs P0 dream mismatch")
    require(abs(float(p0_log["adv_amp"]) - float(bf16["dream_and_adv"]["adv_pert_l2_over_l1_prenorm"])) <= 1e-6, "Stdout vs P0 adv mismatch")
    require(
        parsed["p1c_enter"].get("log_elapsed_secs") == p1_rec["timeout_boundary"].get("log_elapsed_secs"),
        "Stdout vs P1c timeout elapsed mismatch",
    )


def verify_and_grade(
    prereg: dict[str, Any],
    p0: dict[str, Any],
    p1_rec: dict[str, Any],
    meta: dict[str, Any],
    stdout_bytes: bytes,
) -> dict[str, Any]:
    """Run full verification pipeline and return deterministic scorecard."""
    require(p1_rec.get("prereg_sha256") == EXPECTED_LOCKED_PREREG_SHA256, "P1 prereg_sha256 mismatch")
    require(p1_rec.get("script_sha256") == EXPECTED_SCRIPT_SHA256, "P1 script_sha256 mismatch")
    require(
        meta.get("provenance_hashes", {}).get("locked_preregistration_sha256") == EXPECTED_LOCKED_PREREG_SHA256,
        "Meta prereg SHA-256 mismatch",
    )
    require(
        meta.get("provenance_hashes", {}).get("locked_script_sha256") == EXPECTED_SCRIPT_SHA256,
        "Meta script SHA-256 mismatch",
    )
    require(
        meta.get("provenance_hashes", {}).get("sealed_stage_p0_receipt_sha256") == p0.get("receipt_sha256"),
        "Meta vs P0 receipt_sha256 mismatch",
    )

    verify_log_crosscheck(stdout_bytes, p0, p1_rec, meta)
    p0_res = verify_stage_p0_integrity_and_gate(prereg, p0)
    p1_res = grade_stage_p1a_and_p1b(p1_rec)
    unrun_res = verify_compute_spend_and_unrun_stages(meta, p1_rec)

    scorecard = {
        "P0_parity_gate": p0_res["verdict"],
        "P1a_gibbs_and_am_gm_gate": p1_res["P1a_verdict"],
        "P1b_rtn_quant_gate": p1_res["P1b_verdict"],
        "P1b_4bit_rtn_subverdict": p1_res["P1b_4bit_subverdict"],
        "P1b_3bit_rtn_subverdict": p1_res["P1b_3bit_subverdict"],
        "P1c_pcwsc_drq_showdown_gate": unrun_res["P1c_pcwsc_drq_showdown_gate"],
        "P2a_therapeutic_window": unrun_res["P2a_therapeutic_window"],
        "P2b_overdose_cliff": unrun_res["P2b_overdose_cliff"],
        "P3_braid_synergy_vs_interference": unrun_res["P3_braid_synergy_vs_interference"],
        "P3_zero_weight_drift": unrun_res["P3_zero_weight_drift"],
    }

    return {
        "status": "PASS",
        "model_id": p0["model_id"],
        "locked_preregistration_sha256": EXPECTED_LOCKED_PREREG_SHA256,
        "locked_script_sha256": EXPECTED_SCRIPT_SHA256,
        "gate_scorecard": scorecard,
        "p0_audit": p0_res,
        "p1_audit": p1_res,
        "compute_spend_and_timeout": unrun_res,
    }


def _reseal_p0(p0: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(p0)
    out.pop("receipt_sha256", None)
    out["receipt_sha256"] = sha256_bytes(canonical_json_bytes(out))
    return out


def _sync_p0_meta(p0_mod: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    m = copy.deepcopy(meta)
    m["provenance_hashes"]["sealed_stage_p0_receipt_sha256"] = p0_mod["receipt_sha256"]
    return m


def _build_negative_fixtures(
    prereg: dict[str, Any],
    p0: dict[str, Any],
    p1_rec: dict[str, Any],
    meta: dict[str, Any],
    stdout_bytes: bytes,
) -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bytes, str]]:
    """Build targeted single-fault negative fixtures covering every branch of core validators."""
    fixtures: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bytes, str]] = []

    def add_raise(
        name: str,
        fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bytes], tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bytes]],
    ) -> None:
        a, b, c, d, e = fn(
            copy.deepcopy(prereg),
            copy.deepcopy(p0),
            copy.deepcopy(p1_rec),
            copy.deepcopy(meta),
            stdout_bytes,
        )
        fixtures.append((name, a, b, c, d, e, "RAISE"))

    def add_flip(
        name: str,
        fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bytes], tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bytes]],
    ) -> None:
        a, b, c, d, e = fn(
            copy.deepcopy(prereg),
            copy.deepcopy(p0),
            copy.deepcopy(p1_rec),
            copy.deepcopy(meta),
            stdout_bytes,
        )
        fixtures.append((name, a, b, c, d, e, "FLIP"))

    # Raise fixtures (integrity, hashes, NVML, compute spend, timeout, log cross-check)
    add_raise("F01_p0_bad_seal", lambda pr, s0, p1, me, lg: (pr, {**s0, "receipt_sha256": "0" * 64}, p1, me, lg))
    def f02(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["receipt_sha256"] = 12345
        return pr, s0, p1, me, lg

    add_raise("F02_p0_nonstring_seal", f02)
    add_raise("F03_prereg_sha", lambda pr, s0, p1, me, lg: ({**pr, "locked_preregistration_sha256": "f" * 64}, s0, p1, me, lg))

    def f04(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["prereg_sha256"] = "1" * 64
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F04_p0_prereg_sha", f04)

    def f05(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        pr["environment_and_compute_budget"]["script_sha256"] = "2" * 64
        return pr, s0, p1, me, lg

    add_raise("F05_prereg_script_sha", f05)

    def f06(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["script_sha256"] = "3" * 64
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F06_p0_script_sha", f06)

    def f07(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["nvml_telemetry"]["total_tokens_processed"] = 0
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F07_nvml_zero_toks", f07)

    def f08(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["nvml_telemetry"]["energy_wh_run"] = 9.99
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F08_nvml_wh_mismatch", f08)

    def f09(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["nvml_telemetry"]["energy_j_per_tok"] = 0.5
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F09_nvml_jpt_mismatch", f09)

    def f10(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["nvml_telemetry"]["energy_tok_per_j"] = 1.0
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F10_nvml_tpj_mismatch", f10)

    def f11(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["nvml_telemetry"]["nvml_avg_power_w"] = 90.0
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_raise("F11_nvml_power_mismatch", f11)

    def f12(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        me["durations"]["total_secs"] = 1700
        return pr, s0, p1, me, lg

    add_raise("F12_spend_dur_sum", f12)

    def f13(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        me["compute_spend_usd"]["running_secs_cost_usd"] = 0.99
        return pr, s0, p1, me, lg

    add_raise("F13_spend_run_usd", f13)

    def f14(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        me["compute_spend_usd"]["total_secs_cost_usd"] = 0.99
        return pr, s0, p1, me, lg

    add_raise("F14_spend_tot_usd", f14)

    def f15(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        me["status"]["stage"] = "COMPLETED"
        return pr, s0, p1, me, lg

    add_raise("F15_status_not_timeout", f15)

    def f16(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["timeout_boundary"]["stage_p1_json_flushed"] = True
        return pr, s0, p1, me, lg

    add_raise("F16_p1_flushed_true", f16)

    def f17(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["timeout_boundary"]["stage_p2_json_flushed"] = True
        return pr, s0, p1, me, lg

    add_raise("F17_p2_flushed_true", f17)

    def f18(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["timeout_boundary"]["stage_p3_json_flushed"] = True
        return pr, s0, p1, me, lg

    add_raise("F18_p3_flushed_true", f18)

    def f19(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["unrun_stages"]["P2a_therapeutic_window"] = "VERIFIED"
        return pr, s0, p1, me, lg

    add_raise("F19_forged_unrun_p2a", f19)

    def f20(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["unrun_stages"]["weights_sha256_after"] = EXPECTED_WEIGHTS_SHA256
        return pr, s0, p1, me, lg

    add_raise("F20_forged_weights_after", f20)

    def f21(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        return pr, s0, p1, me, lg + b"\n"

    add_raise("F21_stdout_hash_tamper", f21)

    def f22(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["p1a_bf16_grid"]["wt_a1e-4_g0.50"]["wt2_kld_vs_bf16"] = 0.00999
        return pr, s0, p1, me, lg

    add_raise("F22_p1_grid_desync_log", f22)

    def f23(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["p1b_rtn_4b"]["wt_safe_1"]["wt2_kld_vs_bf16"] = 0.11111
        return pr, s0, p1, me, lg

    add_raise("F23_p1_rtn4_desync_log", f23)

    def f24(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["p1b_rtn_3b"]["wt_aggr"]["wt2_kld_vs_bf16"] = 1.11111
        return pr, s0, p1, me, lg

    add_raise("F24_p1_rtn3_desync_log", f24)

    def f25(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        p1["p1a_bf16_nulls"]["null_unif_frob"]["wt2_kld_vs_bf16"] = 0.01111
        return pr, s0, p1, me, lg

    add_raise("F25_p1_null_desync_log", f25)

    def f26(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        txt = lg.decode("utf-8").replace(
            "safe_1=wt_a1e-2_g0.75, safe_2=wt_a1e-3_g0.50, aggr=wt_a5e-2_g0.50",
            "safe_1=wt_a1e-4_g0.75, safe_2=wt_a1e-3_g0.50, aggr=wt_a5e-2_g0.50",
            1,
        )
        new_lg = txt.encode("utf-8")
        new_sha = sha256_bytes(new_lg)
        p1["source_stdout_log_sha256"] = new_sha
        p1["selected_wt_configs"]["wt_safe_1"] = "wt_a1e-4_g0.75"
        me["provenance_hashes"]["stdout_log_sha256"] = new_sha
        return pr, s0, p1, me, new_lg

    add_raise("F26_sel_mismatch_single", f26)

    def f27(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        me["durations"]["total_secs"] = 1700
        me["compute_spend_usd"]["total_secs_cost_usd"] = round(1700 * 0.80 / 3600.0, 6)
        return pr, s0, p1, me, lg

    add_raise("F27_spend_bad_dur_synced_cost", f27)

    # Verdict-flip fixtures (tampering both log + parsed JSON coherently so gate grading flips cleanly!)
    def replace_log_and_sync(
        old: str,
        new: str,
        s0: dict[str, Any],
        p1: dict[str, Any],
        me: dict[str, Any],
        lg: bytes,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], bytes]:
        txt = lg.decode("utf-8")
        require(old in txt, f"Fixture replace failed: {old!r} not in log")
        new_lg = txt.replace(old, new, 1).encode("utf-8")
        new_sha = sha256_bytes(new_lg)
        parsed = parse_stdout_log(new_lg.decode("utf-8"))
        p1["source_stdout_log_sha256"] = new_sha
        p1["p1a_bf16_grid"] = parsed["p1a_bf16_grid"]
        p1["selected_wt_configs"] = parsed["selected_wt_configs"]
        p1["p1a_bf16_nulls"] = parsed["p1a_bf16_nulls"]
        p1["p1b_rtn_4b"] = parsed["p1b_rtn_4b"]
        p1["p1b_rtn_3b"] = parsed["p1b_rtn_3b"]
        me["provenance_hashes"]["stdout_log_sha256"] = new_sha
        return s0, p1, me, new_lg

    def fl01(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["weights_sha256_before"] = "a" * 64
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL01_p0_weights_hash_flip", fl01)

    def fl02(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["calib_tokens_sha256"] = "b" * 64
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL02_p0_calib_hash_flip", fl02)

    def fl03(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["eval_tokens_sha256"] = "c" * 64
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL03_p0_eval_hash_flip", fl03)

    def fl04(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["bf16_baseline"]["wt2_val"]["wt2_ppl"] = 31.90
        s0 = _reseal_p0(s0)
        s0, p1, me, lg = replace_log_and_sync("WT2 PPL=31.7334", "WT2 PPL=31.9000", s0, p1, _sync_p0_meta(s0, me), lg)
        return pr, s0, p1, me, lg

    add_flip("FL04_p0_ppl_drift_flip", fl04)

    def fl05(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["bf16_baseline"]["prompts_16"]["n_correct"] = 8
        s0["bf16_baseline"]["prompts_16"]["items"][0]["correct"] = False
        s0 = _reseal_p0(s0)
        s0, p1, me, lg = replace_log_and_sync("Prompts=9/16 | Hol=", "Prompts=8/16 | Hol=", s0, p1, _sync_p0_meta(s0, me), lg)
        return pr, s0, p1, me, lg

    add_flip("FL05_p0_prompts_drift_flip", fl05)

    def fl06(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["bf16_baseline"]["bf16_holonomy_loop_delta_ratio"] = 5.40
        s0 = _reseal_p0(s0)
        s0, p1, me, lg = replace_log_and_sync("Hol=5.341537", "Hol=5.400000", s0, p1, _sync_p0_meta(s0, me), lg)
        return pr, s0, p1, me, lg

    add_flip("FL06_p0_holonomy_drift_flip", fl06)

    def fl07(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["bf16_baseline"]["dream_and_adv"]["dream_amplification_norm"] = 0.60
        s0 = _reseal_p0(s0)
        s0, p1, me, lg = replace_log_and_sync("DreamAmp=0.571383", "DreamAmp=0.600000", s0, p1, _sync_p0_meta(s0, me), lg)
        return pr, s0, p1, me, lg

    add_flip("FL07_p0_dream_drift_flip", fl07)

    def fl08(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["bf16_baseline"]["dream_and_adv"]["adv_pert_l2_over_l1_prenorm"] = 0.40
        s0 = _reseal_p0(s0)
        s0, p1, me, lg = replace_log_and_sync("AdvAmp=0.366706", "AdvAmp=0.400000", s0, p1, _sync_p0_meta(s0, me), lg)
        return pr, s0, p1, me, lg

    add_flip("FL08_p0_adv_drift_flip", fl08)

    def fl09(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["l0_qkv_parity"]["observed"]["cosine_sim"] = 0.05
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL09_p0_l0_cos_drift_flip", fl09)

    def fl10(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["l0_qkv_parity"]["observed"]["gen_cond_lmax_norm"] = 4200.0
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL10_p0_l0_cond_drift_flip", fl10)

    def fl11(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["rem_subspace_extraction"]["max_v_rem_orth_leak"] = 1e-2
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL11_p0_orth_leak_flip", fl11)

    def fl12(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["rem_subspace_extraction"]["max_v_rand_rem_orth_leak"] = 1e-2
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL12_p0_rand_orth_leak_flip", fl12)

    def fl13(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["rem_subspace_extraction"]["max_v_rem_gram_err"] = 1e-2
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL13_p0_gram_err_flip", fl13)

    def fl14(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["rem_subspace_extraction"]["min_k_eff"] = 8
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL14_p0_min_keff_flip", fl14)

    def fl15(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0["fast_hessian_and_rem"]["full_eigh_used"] = True
        s0 = _reseal_p0(s0)
        return pr, s0, p1, _sync_p0_meta(s0, me), lg

    add_flip("FL15_p0_eigh_used_flip", fl15)

    def fl16(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync(
            "P1a wt_a5e-2_g0.50: PPL=60.7971 KLD=0.94594 Prompts=4/16 max_abs=1.4219 (gibbs_ok=True)",
            "P1a wt_a5e-2_g0.50: PPL=60.7971 KLD=0.94594 Prompts=4/16 max_abs=1.9500 (gibbs_ok=False)",
            s0, p1, me, lg,
        )
        return pr, s0, p1, me, lg

    add_flip("FL16_p1a_gibbs_spike_flip", fl16)

    def fl17(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync("amgm_max_r=0.8173", "amgm_max_r=1.0500", s0, p1, me, lg)
        return pr, s0, p1, me, lg

    add_flip("FL17_p1a_amgm_violation_flip", fl17)

    def fl18(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync(
            "P1a null_unif_frob: PPL=35.5442 KLD=0.08252",
            "P1a null_unif_frob: PPL=35.5442 KLD=0.02000",
            s0, p1, me, lg,
        )
        return pr, s0, p1, me, lg

    add_flip("FL18_p1a_unif_null_beats_wt_flip", fl18)

    def fl19(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync(
            "P1a null_rand_spd: PPL=37.3233 KLD=0.15294",
            "P1a null_rand_spd: PPL=37.3233 KLD=0.02000",
            s0, p1, me, lg,
        )
        return pr, s0, p1, me, lg

    add_flip("FL19_p1a_rand_null_beats_wt_flip", fl19)

    def fl20(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync(
            "P1b RTN [wt_safe_1]: 4b PPL=35.7735 KLD=0.45929",
            "P1b RTN [wt_safe_1]: 4b PPL=35.7735 KLD=0.60000",
            s0, p1, me, lg,
        )
        s0, p1, me, lg = replace_log_and_sync(
            "P1b RTN [wt_safe_2]: 4b PPL=34.3582 KLD=0.46102",
            "P1b RTN [wt_safe_2]: 4b PPL=34.3582 KLD=0.61000",
            s0, p1, me, lg,
        )
        return pr, s0, p1, me, lg

    add_flip("FL20_p1b_4b_worse_than_base_flip", fl20)

    def fl21(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync(
            "P1b RTN [null_unif_frob]: 4b PPL=37.8767 KLD=0.49421",
            "P1b RTN [null_unif_frob]: 4b PPL=37.8767 KLD=0.40000",
            s0, p1, me, lg,
        )
        return pr, s0, p1, me, lg

    add_flip("FL21_p1b_4b_beaten_by_null_flip", fl21)

    def fl22(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync("3b PPL=256.2011 KLD=2.93313", "3b PPL=520.0000 KLD=4.10000", s0, p1, me, lg)
        s0, p1, me, lg = replace_log_and_sync("3b PPL=341.8744 KLD=3.29912", "3b PPL=520.0000 KLD=4.20000", s0, p1, me, lg)
        s0, p1, me, lg = replace_log_and_sync("3b PPL=137.7744 KLD=2.33749", "3b PPL=520.0000 KLD=4.30000", s0, p1, me, lg)
        return pr, s0, p1, me, lg

    add_flip("FL22_p1b_3b_worse_than_base_flip", fl22)

    def fl23(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync("3b PPL=321.9013 KLD=3.22529", "3b PPL=100.0000 KLD=1.50000", s0, p1, me, lg)
        return pr, s0, p1, me, lg

    add_flip("FL23_p1b_3b_beaten_by_null_flip", fl23)

    def fl24(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync("3b PPL=137.7744 KLD=2.33749", "3b PPL=350.0000 KLD=3.10000", s0, p1, me, lg)
        return pr, s0, p1, me, lg

    add_flip("FL24_p1b_bitwidth_shift_broken_flip", fl24)

    def fl25(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        txt = lg.decode("utf-8")
        for cfg in ("wt_a1e-4_g0.50", "wt_a1e-4_g0.75", "wt_a1e-3_g0.50", "wt_a1e-3_g0.75", "wt_a1e-2_g0.75"):
            txt = re.sub(
                rf"(P1a {re.escape(cfg)}: PPL=[0-9.]+ KLD=[0-9.]+ )Prompts=9/16",
                r"\1Prompts=8/16",
                txt,
                count=1,
            )
        new_lg = txt.encode("utf-8")
        new_sha = sha256_bytes(new_lg)
        parsed = parse_stdout_log(txt)
        p1["source_stdout_log_sha256"] = new_sha
        p1["p1a_bf16_grid"] = parsed["p1a_bf16_grid"]
        me["provenance_hashes"]["stdout_log_sha256"] = new_sha
        return pr, s0, p1, me, new_lg

    add_flip("FL25_p1a_safe1_prompts_fail_flip", fl25)

    def fl26(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync("4b PPL=35.7735 KLD=0.45929", "4b PPL=39.0000 KLD=0.60000", s0, p1, me, lg)
        s0, p1, me, lg = replace_log_and_sync("4b PPL=34.3582 KLD=0.46102", "4b PPL=39.0000 KLD=0.61000", s0, p1, me, lg)
        s0, p1, me, lg = replace_log_and_sync("3b PPL=256.2011 KLD=2.93313", "3b PPL=520.0000 KLD=4.10000", s0, p1, me, lg)
        s0, p1, me, lg = replace_log_and_sync("3b PPL=341.8744 KLD=3.29912", "3b PPL=520.0000 KLD=4.20000", s0, p1, me, lg)
        s0, p1, me, lg = replace_log_and_sync("3b PPL=137.7744 KLD=2.33749", "3b PPL=520.0000 KLD=4.30000", s0, p1, me, lg)
        return pr, s0, p1, me, lg

    add_flip("FL26_p1b_both_4b_3b_fail_flip", fl26)

    def fl27(pr: dict[str, Any], s0: dict[str, Any], p1: dict[str, Any], me: dict[str, Any], lg: bytes) -> tuple[Any, ...]:
        s0, p1, me, lg = replace_log_and_sync("4b PPL=65.7275 KLD=1.06903", "4b PPL=35.0000 KLD=0.46500", s0, p1, me, lg)
        return pr, s0, p1, me, lg

    add_flip("FL27_wt_aggr_4b_no_sign_flip", fl27)

    return fixtures


AST_MUTATION_TARGET_FUNCS: frozenset[str] = frozenset(
    {
        "verify_stage_p0_integrity_and_gate",
        "grade_stage_p1a_and_p1b",
        "verify_compute_spend_and_unrun_stages",
        "verify_log_crosscheck",
        "verify_and_grade",
    }
)


def _swap_cmp_op(op: ast.cmpop) -> ast.cmpop | None:
    if isinstance(op, ast.Eq):
        return ast.NotEq()
    if isinstance(op, ast.NotEq):
        return ast.Eq()
    if isinstance(op, ast.Lt):
        return ast.GtE()
    if isinstance(op, ast.LtE):
        return ast.Gt()
    if isinstance(op, ast.Gt):
        return ast.LtE()
    if isinstance(op, ast.GtE):
        return ast.Lt()
    if isinstance(op, ast.Is):
        return ast.IsNot()
    if isinstance(op, ast.IsNot):
        return ast.Is()
    return None


def _collect_ast_mutation_sites(tree: ast.Module) -> list[dict[str, Any]]:
    """Collect deterministic single-site AST mutation coordinates inside core verifier functions."""
    sites: list[dict[str, Any]] = []
    for fn_idx, node in enumerate(tree.body):
        if not isinstance(node, ast.FunctionDef) or node.name not in AST_MUTATION_TARGET_FUNCS:
            continue
        walk_nodes = list(ast.walk(node))
        for n_idx, sub in enumerate(walk_nodes):
            if isinstance(sub, ast.Compare) and len(sub.ops) == 1:
                swapped = _swap_cmp_op(sub.ops[0])
                if swapped is not None:
                    sites.append(
                        {
                            "kind": "CompareOp",
                            "func": node.name,
                            "fn_idx": fn_idx,
                            "n_idx": n_idx,
                            "lineno": getattr(sub, "lineno", -1),
                            "orig_op": type(sub.ops[0]).__name__,
                            "mut_op": type(swapped).__name__,
                        }
                    )
            elif isinstance(sub, ast.BoolOp):
                sites.append(
                    {
                        "kind": "BoolOp",
                        "func": node.name,
                        "fn_idx": fn_idx,
                        "n_idx": n_idx,
                        "lineno": getattr(sub, "lineno", -1),
                        "orig_op": type(sub.op).__name__,
                        "mut_op": "Or" if isinstance(sub.op, ast.And) else "And",
                    }
                )
    return sites


def _apply_single_site_ast_mutation(src_tree: ast.Module, site: dict[str, Any]) -> ast.Module:
    mut_tree = copy.deepcopy(src_tree)
    fn_node = mut_tree.body[site["fn_idx"]]
    walk_nodes = list(ast.walk(fn_node))
    target = walk_nodes[site["n_idx"]]
    if site["kind"] == "CompareOp":
        if not isinstance(target, ast.Compare):
            raise VerificationError("AST site drift on CompareOp")
        swapped = _swap_cmp_op(target.ops[0])
        if swapped is None:
            raise VerificationError("Unsupported CompareOp")
        target.ops[0] = swapped
    elif site["kind"] == "BoolOp":
        if not isinstance(target, ast.BoolOp):
            raise VerificationError("AST site drift on BoolOp")
        target.op = ast.Or() if isinstance(target.op, ast.And) else ast.And()
    else:
        raise VerificationError(f"Unknown AST site kind: {site['kind']}")
    ast.fix_missing_locations(mut_tree)
    return mut_tree


def _signature_for_report(rep: dict[str, Any]) -> tuple[Any, ...]:
    sc = rep["gate_scorecard"]
    p1c = rep["p1_audit"]["p1b_checks"]
    p1m = rep["p1_audit"]["metrics"]
    return (
        tuple(sorted(sc.items())),
        p1c["bitwidth_optimal_arel_shifts_up_4b_to_3b"],
        p1c["wt_aggr_4b_to_3b_sign_flip"],
        p1m["aggr_bf16_unif_beats_wt_aggr"],
        p1m["wt_aggr_3b_beats_part1_hard_shy"],
    )


def run_mutation_suite(
    prereg: dict[str, Any],
    p0: dict[str, Any],
    p1_rec: dict[str, Any],
    meta: dict[str, Any],
    stdout_bytes: bytes,
) -> dict[str, Any]:
    """Execute BOTH (1) receipt/log single-site tamper suite and (2) >=48 distinct single-site AST mutants."""
    base_report = verify_and_grade(prereg, p0, p1_rec, meta, stdout_bytes)
    base_sig = _signature_for_report(base_report)
    fixtures = _build_negative_fixtures(prereg, p0, p1_rec, meta, stdout_bytes)

    # 1. Verify every receipt/log tamper fixture against the unmutated verifier and record exact reference signatures
    receipt_killed = 0
    receipt_survivors: list[str] = []
    expected_fixture_sigs: dict[str, tuple[Any, ...] | None] = {}
    for fname, fpr, fp0, fp1, fme, flg, mode in fixtures:
        try:
            rep = verify_and_grade(fpr, fp0, fp1, fme, flg)
            sig = _signature_for_report(rep)
            if mode == "RAISE":
                receipt_survivors.append(f"{fname}:expected_raise_got_pass")
            elif sig != base_sig:
                receipt_killed += 1
                expected_fixture_sigs[fname] = sig
            else:
                receipt_survivors.append(f"{fname}:expected_flip_got_identical")
        except VerificationError:
            if mode == "RAISE":
                receipt_killed += 1
                expected_fixture_sigs[fname] = None
            else:
                receipt_survivors.append(f"{fname}:expected_flip_got_raise")

    require(
        len(receipt_survivors) == 0 and receipt_killed == len(fixtures),
        f"Receipt tamper suite had survivors: {receipt_survivors}",
    )

    # 2. Execute literal single-site AST mutation testing on verifier source code
    src_path = pathlib.Path(__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    src_tree = ast.parse(src_text, filename=str(src_path))
    sites = _collect_ast_mutation_sites(src_tree)

    ast_killed = 0
    ast_survivors: list[str] = []
    kill_reasons: dict[str, int] = {"positive_killed": 0, "negative_killed": 0}

    for idx, site in enumerate(sites):
        mut_tree = _apply_single_site_ast_mutation(src_tree, site)
        mut_ns: dict[str, Any] = {"__name__": f"_ast_mutant_{idx}", "__file__": str(src_path)}
        exec(compile(mut_tree, str(src_path), "exec"), mut_ns)
        mut_fn = mut_ns["verify_and_grade"]
        mut_err = mut_ns["VerificationError"]

        killed_by = ""
        # Check positive baseline first
        try:
            mut_rep = mut_fn(
                copy.deepcopy(prereg),
                copy.deepcopy(p0),
                copy.deepcopy(p1_rec),
                copy.deepcopy(meta),
                stdout_bytes,
            )
            if _signature_for_report(mut_rep) != base_sig:
                killed_by = "positive_killed"
        except Exception:
            killed_by = "positive_killed"

        # If positive passed unchanged, test negative fixtures against exact reference behavior
        if not killed_by:
            for fname, fpr, fp0, fp1, fme, flg, mode in fixtures:
                exp_sig = expected_fixture_sigs[fname]
                try:
                    mrep = mut_fn(fpr, fp0, fp1, fme, flg)
                    if mode == "RAISE":
                        killed_by = "negative_killed"
                        break
                    if _signature_for_report(mrep) != exp_sig:
                        killed_by = "negative_killed"
                        break
                except mut_err:
                    if mode == "FLIP":
                        killed_by = "negative_killed"
                        break
                except Exception:
                    killed_by = "negative_killed"
                    break

        if killed_by:
            ast_killed += 1
            kill_reasons[killed_by] += 1
        else:
            ast_survivors.append(
                f"AST_{idx:03d}:{site['func']}:L{site['lineno']}:{site['kind']}:{site['orig_op']}->{site['mut_op']}"
            )

    require(len(sites) >= 48, f"Expected >= 48 single-site AST mutants, found {len(sites)}")
    require(
        len(ast_survivors) == 0 and ast_killed == len(sites),
        f"AST mutation suite had survivors ({ast_killed}/{len(sites)}): {ast_survivors}",
    )

    return {
        "status": "PASS",
        "base_gate_scorecard": base_report["gate_scorecard"],
        "ast_mutants_total": len(sites),
        "ast_mutants_killed": ast_killed,
        "ast_kill_rate": 1.0,
        "ast_kill_breakdown": kill_reasons,
        "ast_survivors": ast_survivors,
        "receipt_tamper_mutants_total": len(fixtures),
        "receipt_tamper_mutants_killed": receipt_killed,
        "receipt_tamper_survivors": receipt_survivors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify receipts, preregistered gates, and AST mutation resilience for Nanbeige4.3-3B Part-2 sleep study."
    )
    parser.add_argument(
        "--mutation-test",
        action="store_true",
        help="Run the >=48 single-site AST mutation suite and single-field receipt tamper suite.",
    )
    args = parser.parse_args(argv)

    prereg_raw, prereg = load_strict_json_file(PREREG_PATH)
    p0_raw, p0 = load_strict_json_file(RECEIPTS_DIR / P0_FILENAME)
    p1_raw, p1_rec = load_strict_json_file(RECEIPTS_DIR / P1_LOG_FILENAME)
    meta_raw, meta = load_strict_json_file(RECEIPTS_DIR / META_FILENAME)
    stdout_bytes = (RECEIPTS_DIR / STDOUT_FILENAME).read_bytes()

    check_neutral_bytes(prereg_raw, PREREG_PATH.name)
    check_neutral_bytes(p0_raw, P0_FILENAME)
    check_neutral_bytes(p1_raw, P1_LOG_FILENAME)
    check_neutral_bytes(meta_raw, META_FILENAME)
    check_neutral_bytes(stdout_bytes, STDOUT_FILENAME)

    if args.mutation_test:
        out = run_mutation_suite(prereg, p0, p1_rec, meta, stdout_bytes)
    else:
        out = verify_and_grade(prereg, p0, p1_rec, meta, stdout_bytes)

    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
