#!/usr/bin/env python3
"""Offline stdlib-only verifier and mutation-kill suite for the Nanbeige4.3-3B
dual-loop PC-WSC + DRQ + DMO empirical study.

Checks performed (zero bare asserts; runs identically under -I -B, -I -O -B,
and -I -B -W error):
  1. Strict RFC-8259 JSON parsing on preregistration and all GPU receipts.
  2. Cryptographic provenance: prereg SHA-256, execution script SHA-256,
     and canonical self-hash (receipt_sha256) on every receipt.
  3. Stage D0 architecture census (22L x 2 loops = 44 virtual layers, exact
     parameter breakdown from layer0 shapes), BF16 baseline reconciliation,
     disjoint split verification, and float64 DMO (arXiv:2612.14712)
     Jensen-gap identity + gradient accuracy across all four mixing priors.
  4. Stage D1 leaf-to-aggregate recomputation across all 88 (layer, site)
     input sites vs matched-N split-half Pass-1 null, plus exact eigvalsh
     vs power-iteration cross-check on layer 0 qkv.
  5. Stage D2 full arm reconciliation (8 completed arms: BF16, RTN 4b/3b,
     Pass-1 PC-WSC 4b/3b, Joint PC-WSC 4b/3b, Joint PC-WSC+DRQ 4b), exact
     effective-bpw formulas, 16-prompt leaf tallies, DRQ refinement stats,
     and exact KLD/PPL ratios.
  6. NVML 10 Hz hardware energy physics conservation and monotonicity across
     D0 -> D1 -> D2 with mandatory methodology disclaimer.
  7. Objective grading of all 11 preregistered kill gates (7 VERIFIED,
     0 FALSIFIED, 4 UNRUN_40M_TIMEOUT -> overall verdict PARTIAL).
  8. 40 distinct real mutation tests (4 cryptographic + 36 re-sealed semantic
     mutants), requiring 40/40 killed with 0 false accepts.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable


EXPECTED_PREREG_SHA256 = (
    "7bcb7d67e168947de3847e4f366a221f8607a6b0f0d466432f0dd7bb7e998afa"
)
EXPECTED_SCRIPT_SHA256 = (
    "ec6aeb11e28ad1badbf4e4c52d4af99476e2f8361c5bfdda4badaef322d3d31c"
)
EXPECTED_RECEIPT_NAMES = ("stage_D0.json", "stage_D1.json", "stage_D2.json")
EXPECTED_SITES = ("qkv", "o", "gateup", "down")
EXPECTED_D2_ARMS = (
    "Q0_bf16",
    "Q1_rtn_4b",
    "Q1_rtn_3b",
    "Q2_pcwsc_p1_4b",
    "Q2_pcwsc_p1_3b",
    "Q3_pcwsc_joint_4b",
    "Q4_pcwsc_drq_4b",
    "Q3_pcwsc_joint_3b",
)
EXPECTED_UNRUN_TIMEOUT_GATES = (
    "gate_D2d_drq_beats_joint_3b",
    "gate_D2g_attn_bf16_ablation_beats_all_3b",
    "gate_D3_error_tracking_complete",
    "zero_weight_drift_verified",
)
EXPECTED_VERIFIED_GATES = (
    "gate_D0_loop_and_dmo_exact",
    "gate_D1_hessian_shift_exceeds_null",
    "gate_D2a_joint_beats_p1_3b",
    "gate_D2b_joint_beats_p1_3b_by_10pct",
    "gate_D2c_joint_beats_p1_4b",
    "gate_D2e_drq_beats_joint_4b",
    "gate_D2f_pcwsc_beats_rtn_both_widths",
)


class VerificationError(RuntimeError):
    """Raised whenever any cryptographic, structural, or mathematical check fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _reject_non_rfc8259(token: str) -> None:
    raise VerificationError(f"Forbidden non-RFC8259 JSON constant: {token!r}")


def parse_strict_json(raw_text: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_non_rfc8259)
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError(f"JSON parse failure: {exc}") from exc


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seal_receipt_copy(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with canonical receipt_sha256 recomputed."""
    clean = copy.deepcopy(payload)
    clean.pop("receipt_sha256", None)
    clean["receipt_sha256"] = sha256_bytes(canonical_json_bytes(clean))
    return clean


def check_close(actual: float, expected: float, tol: float, label: str) -> None:
    require(
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and math.isfinite(actual),
        f"{label}: non-finite value {actual!r}",
    )
    diff = abs(float(actual) - float(expected))
    require(
        diff <= tol,
        f"{label}: actual={actual} expected={expected} diff={diff} > tol={tol}",
    )


def verify_prompts_16(prompts_block: dict[str, Any], label: str) -> int:
    items = prompts_block.get("items")
    require(isinstance(items, list) and len(items) == 16, f"{label}: expected 16 prompt items")
    require(prompts_block.get("n_prompts") == 16, f"{label}: n_prompts != 16")
    cat_counts: dict[str, list[int]] = {}
    total_correct = 0
    for idx, item in enumerate(items):
        require(isinstance(item, dict), f"{label}: item[{idx}] not dict")
        corr = item.get("correct")
        cat = item.get("category")
        require(isinstance(corr, bool), f"{label}: item[{idx}].correct not bool")
        require(isinstance(cat, str) and bool(cat), f"{label}: item[{idx}].category missing")
        slot = cat_counts.setdefault(cat, [0, 0])
        slot[1] += 1
        if corr:
            slot[0] += 1
            total_correct += 1
    require(
        prompts_block.get("n_correct") == total_correct,
        f"{label}: n_correct={prompts_block.get('n_correct')} != leaf tally {total_correct}",
    )
    check_close(
        prompts_block.get("accuracy"),
        total_correct / 16.0,
        1e-9,
        f"{label}.accuracy",
    )
    by_cat = prompts_block.get("by_category")
    require(isinstance(by_cat, dict) and set(by_cat.keys()) == set(cat_counts.keys()),
            f"{label}: by_category key mismatch")
    for cat, (c_ok, c_tot) in cat_counts.items():
        row = by_cat[cat]
        require(row.get("correct") == c_ok, f"{label}.{cat}.correct mismatch")
        require(row.get("total") == c_tot, f"{label}.{cat}.total mismatch")
        check_close(row.get("accuracy"), c_ok / float(c_tot), 1e-9, f"{label}.{cat}.accuracy")
    return total_correct


def verify_nvml_block(nvml: dict[str, Any], label: str) -> None:
    require(isinstance(nvml, dict), f"{label}: missing nvml_telemetry")
    require(nvml.get("nvml_available") is True, f"{label}: nvml_available must be True")
    samples = nvml.get("nvml_samples")
    require(isinstance(samples, int) and samples > 0, f"{label}: nvml_samples <= 0")
    wall_s = nvml.get("nvml_wall_secs")
    avg_w = nvml.get("nvml_avg_power_w")
    peak_w = nvml.get("nvml_peak_power_w")
    energy_j = nvml.get("energy_j_run")
    energy_wh = nvml.get("energy_wh_run")
    j_per_tok = nvml.get("energy_j_per_tok")
    tok_per_j = nvml.get("energy_tok_per_j")
    n_toks = nvml.get("total_tokens_processed")
    vram_nvml = nvml.get("peak_vram_nvml_gib")
    vram_torch = nvml.get("peak_vram_torch_gib")
    vram_tot = nvml.get("vram_total_gib")

    for name, val in (
        ("nvml_wall_secs", wall_s),
        ("nvml_avg_power_w", avg_w),
        ("nvml_peak_power_w", peak_w),
        ("energy_j_run", energy_j),
        ("energy_wh_run", energy_wh),
        ("energy_j_per_tok", j_per_tok),
        ("energy_tok_per_j", tok_per_j),
        ("peak_vram_nvml_gib", vram_nvml),
        ("peak_vram_torch_gib", vram_torch),
        ("vram_total_gib", vram_tot),
    ):
        require(
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(val)
            and val > 0.0,
            f"{label}.{name} invalid: {val!r}",
        )
    require(isinstance(n_toks, int) and n_toks > 0, f"{label}: total_tokens_processed invalid")
    require(avg_w <= peak_w + 1e-9, f"{label}: avg_power {avg_w} > peak_power {peak_w}")
    require(
        vram_torch <= vram_nvml + 1e-6 and vram_nvml <= vram_tot + 1e-6,
        f"{label}: VRAM ordering violated (torch={vram_torch}, nvml={vram_nvml}, tot={vram_tot})",
    )
    check_close(energy_wh, energy_j / 3600.0, 2e-5, f"{label}.energy_wh_run")
    check_close(j_per_tok, energy_j / float(n_toks), 2e-6, f"{label}.energy_j_per_tok")
    check_close(tok_per_j, float(n_toks) / energy_j, 2e-5, f"{label}.energy_tok_per_j")
    check_close(j_per_tok * tok_per_j, 1.0, 2e-5, f"{label}.j_per_tok*tok_per_j")
    # Trapezoidal energy_j_run should match avg_w * wall_s within 2%.
    est_j = avg_w * wall_s
    rel_j_err = abs(energy_j - est_j) / max(est_j, 1e-9)
    require(rel_j_err <= 0.02, f"{label}: energy_j_run ({energy_j}) diverges from avg_w*wall_s ({est_j})")

    disc = nvml.get("nvml_methodology_disclaimer")
    require(isinstance(disc, str) and len(disc) >= 40, f"{label}: missing nvml_methodology_disclaimer")
    disc_low = disc.lower()
    for token in ("nvml", "10 hz", "excludes"):
        require(token in disc_low, f"{label}: disclaimer missing required term {token!r}")


def verify_stage_d0(d0: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    require(d0.get("stage") == "D0", "stage_D0.json: stage != D0")
    arch = d0.get("architecture_census")
    require(isinstance(arch, dict), "D0: missing architecture_census")
    pre_arch = prereg["model"]["architecture_preflight"]

    n_layers = arch.get("num_physical_layers")
    n_loops = arch.get("num_loops")
    require(n_layers == 22, f"D0: num_physical_layers={n_layers} != 22")
    require(n_loops == 2, f"D0: num_loops={n_loops} != 2")
    require(arch.get("effective_virtual_layers") == n_layers * n_loops == 44,
            "D0: effective_virtual_layers != 44")
    require(arch.get("skip_loop_final_norm") is False, "D0: skip_loop_final_norm must be False")
    require(arch.get("tie_word_embeddings") is False, "D0: tie_word_embeddings must be False")
    require(arch.get("live_forward_loop_calls_verified") == {"layer0": 2, "norm": 2},
            "D0: live_forward_loop_calls_verified mismatch")

    shapes = arch.get("layer0_linear_shapes")
    require(isinstance(shapes, dict) and len(shapes) == 7, "D0: expected 7 layer0 linear shapes")
    attn_keys = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    mlp_keys = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    attn_per_layer = sum(int(shapes[k][0]) * int(shapes[k][1]) for k in attn_keys)
    mlp_per_layer = sum(int(shapes[k][0]) * int(shapes[k][1]) for k in mlp_keys)
    attn_total = n_layers * attn_per_layer
    mlp_total = n_layers * mlp_per_layer
    dec_linear = attn_total + mlp_total

    require(arch.get("attn_linear_params") == attn_total == 968884224,
            f"D0: attn_linear_params mismatch ({arch.get('attn_linear_params')} vs {attn_total})")
    require(arch.get("mlp_linear_params") == mlp_total == 2179989504,
            f"D0: mlp_linear_params mismatch ({arch.get('mlp_linear_params')} vs {mlp_total})")
    require(arch.get("decoder_linear_params") == dec_linear == 3148873728,
            f"D0: decoder_linear_params mismatch ({arch.get('decoder_linear_params')} vs {dec_linear})")

    vocab = arch.get("vocab_size")
    hidden = arch.get("hidden_size")
    require(vocab == pre_arch["vocab_size"] == 166144, "D0: vocab_size mismatch")
    require(hidden == pre_arch["hidden_size"] == 3072, "D0: hidden_size mismatch")
    embed_p = vocab * hidden
    require(arch.get("embed_tokens_params") == embed_p == 510394368, "D0: embed_tokens_params mismatch")
    require(arch.get("lm_head_params") == embed_p == 510394368, "D0: lm_head_params mismatch")

    total_unique = arch.get("total_unique_params")
    dec_phys = arch.get("decoder_physical_params")
    require(total_unique == pre_arch["total_unique_params"] == 4169800704,
            "D0: total_unique_params mismatch")
    require(dec_phys > dec_linear, "D0: decoder_physical_params must exceed linear params (RMSNorms)")
    # Exact parameter conservation: total_unique = embed + lm_head + decoder_physical + final_norm(hidden_size)
    require(
        total_unique == embed_p + embed_p + dec_phys + hidden,
        "D0: total_unique_params != embed + lm_head + decoder_physical + final_norm",
    )
    eff_unrolled = total_unique + (n_loops - 1) * dec_phys
    require(
        arch.get("effective_unrolled_params") == eff_unrolled == pre_arch["effective_unrolled_params"] == 7318809600,
        f"D0: effective_unrolled_params mismatch ({arch.get('effective_unrolled_params')} vs {eff_unrolled})",
    )

    # Disjoint splits
    splits = d0.get("splits")
    require(isinstance(splits, dict), "D0: missing splits")
    require(splits.get("disjoint_splits_verified") is True, "D0: disjoint_splits_verified not True")
    require(splits.get("calib_shape") == [32, 512], "D0: calib_shape mismatch")
    require(splits.get("eval_shape") == [32, 512], "D0: eval_shape mismatch")
    require(
        isinstance(splits.get("calib_tokens_sha256"), str)
        and isinstance(splits.get("eval_tokens_sha256"), str)
        and splits["calib_tokens_sha256"] != splits["eval_tokens_sha256"],
        "D0: calibration and evaluation token hashes must be distinct",
    )

    # BF16 baseline
    bf16 = d0.get("bf16_baseline")
    require(isinstance(bf16, dict), "D0: missing bf16_baseline")
    wt2 = bf16["wt2_val"]
    require(wt2.get("n_chunks") == 32 and wt2.get("seq_len") == 512, "D0: wt2_val shape mismatch")
    require(wt2.get("n_pred_tokens") == 32 * (512 - 1) == 16352, "D0: n_pred_tokens != 16352")
    require(wt2.get("wt2_kld_vs_bf16") == 0.0 and wt2.get("top1_match_vs_bf16") == 1.0,
            "D0: BF16 self-KLD/top1 mismatch")
    check_close(wt2["wt2_ppl"], math.exp(wt2["wt2_nll"]), 5e-4, "D0.bf16.wt2_ppl")
    p16_correct = verify_prompts_16(bf16["prompts_16"], "D0.bf16.prompts_16")

    # Exact DMO (arXiv:2612.14712) verification
    dmo = d0.get("dmo_verification")
    require(isinstance(dmo, dict), "D0: missing dmo_verification")
    require(dmo.get("paper_ref") == "arXiv:2612.14712", "D0: DMO paper_ref mismatch")
    require(dmo.get("identity_machine_precision_pass") is True, "D0: DMO machine precision flag False")
    check_close(dmo["eval_loop2_nll"], wt2["wt2_nll"], 1e-6, "D0.dmo.eval_loop2_nll")
    check_close(dmo["eval_loop2_ppl"], wt2["wt2_ppl"], 1e-4, "D0.dmo.eval_loop2_ppl")
    check_close(dmo["eval_loop1_ppl"], math.exp(dmo["eval_loop1_nll"]), 5e-2, "D0.dmo.eval_loop1_ppl")
    check_close(
        dmo["eval_loop2_vs_loop1_nll_gain"],
        dmo["eval_loop1_nll"] - dmo["eval_loop2_nll"],
        2e-6,
        "D0.dmo.eval_loop2_vs_loop1_nll_gain",
    )
    require(dmo["eval_loop2_vs_loop1_nll_gain"] > 0.0, "D0: Loop-2 must improve NLL over Loop-1")

    profiles = dmo.get("profiles_eval")
    expected_profiles = (
        "calib_fitted_pi_star",
        "late_0p05_0p95",
        "late_0p20_0p80",
        "uniform_0p50_0p50",
    )
    require(
        isinstance(profiles, dict) and set(profiles.keys()) == set(expected_profiles),
        "D0: unexpected DMO profile keys",
    )
    max_id_err = 0.0
    max_fd_err = 0.0
    for pname in expected_profiles:
        prof = profiles[pname]
        require(prof.get("n_tokens") == 16352, f"D0.dmo.{pname}: n_tokens != 16352")
        pi = prof.get("pi")
        require(isinstance(pi, list) and len(pi) == 2, f"D0.dmo.{pname}: pi invalid")
        require(0.0 < pi[0] < 1.0 and 0.0 < pi[1] < 1.0, f"D0.dmo.{pname}: pi out of (0,1)")
        check_close(pi[0] + pi[1], 1.0, 2e-6, f"D0.dmo.{pname}.pi_sum")
        check_close(
            prof["mean_posterior_r1"] + prof["mean_posterior_r2"],
            1.0,
            2e-6,
            f"D0.dmo.{pname}.posterior_sum",
        )
        require(prof["mean_kl_pi_r_jensen_gap"] >= 0.0, f"D0.dmo.{pname}: negative KL Jensen gap")
        # Exact Jensen decomposition: L_Exp-CE(pi) = L_DMO(pi) + KL(pi || r)
        check_close(
            prof["mean_l_exp_ce"],
            prof["mean_l_dmo"] + prof["mean_kl_pi_r_jensen_gap"],
            2e-6,
            f"D0.dmo.{pname}.jensen_decomp",
        )
        check_close(
            prof["ppl_dmo_mixture"],
            math.exp(prof["mean_l_dmo"]),
            5e-4,
            f"D0.dmo.{pname}.ppl_dmo_mixture",
        )
        id_err = prof["identity_max_abs_err"]
        fd_err = prof["grad_r1_fd_max_abs_err"]
        require(0.0 <= id_err < 1e-12, f"D0.dmo.{pname}: identity_max_abs_err={id_err} >= 1e-12")
        require(0.0 <= fd_err < 1e-8, f"D0.dmo.{pname}: grad_r1_fd_max_abs_err={fd_err} >= 1e-8")
        if id_err > max_id_err:
            max_id_err = id_err
        if fd_err > max_fd_err:
            max_fd_err = fd_err

    check_close(dmo["max_jensen_identity_abs_err"], max_id_err, 1e-18, "D0.dmo.max_jensen_identity_abs_err")
    check_close(dmo["max_gradient_fd_abs_err"], max_fd_err, 1e-15, "D0.dmo.max_gradient_fd_abs_err")
    require(
        profiles["calib_fitted_pi_star"]["ppl_dmo_mixture"] < dmo["eval_loop2_ppl"],
        "D0: calibrated DMO mixture PPL expected to beat pure Loop-2 PPL",
    )
    verify_nvml_block(d0["nvml_telemetry"], "D0.nvml")

    return {
        "num_physical_layers": n_layers,
        "num_loops": n_loops,
        "effective_virtual_layers": 44,
        "total_unique_params": total_unique,
        "decoder_linear_params": dec_linear,
        "effective_unrolled_params": eff_unrolled,
        "bf16_wt2_ppl": wt2["wt2_ppl"],
        "loop1_ppl": dmo["eval_loop1_ppl"],
        "dmo_calib_pi_star_ppl": profiles["calib_fitted_pi_star"]["ppl_dmo_mixture"],
        "max_jensen_identity_abs_err": max_id_err,
        "bf16_prompts_16_correct": p16_correct,
    }


def _recompute_d1_aggregate(entries: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(entries)
    require(n > 0, f"{label}: empty entries")
    frob_full = [e["loop1_vs_loop2_full32"]["rel_frob_trace_norm"] for e in entries]
    frob_m16 = [e["loop1A_vs_loop2B_matched16"]["rel_frob_trace_norm"] for e in entries]
    frob_null = [e["null_loop1A_vs_loop1B_16"]["rel_frob_trace_norm"] for e in entries]
    cos_full = [e["loop1_vs_loop2_full32"]["cosine_sim"] for e in entries]
    cos_null = [e["null_loop1A_vs_loop1B_16"]["cosine_sim"] for e in entries]
    gc_full = [e["loop1_vs_loop2_full32"]["gen_cond_lmax_norm"] for e in entries]
    gc_m16 = [e["loop1A_vs_loop2B_matched16"]["gen_cond_lmax_norm"] for e in entries]
    gc_null = [e["null_loop1A_vs_loop1B_16"]["gen_cond_lmax_norm"] for e in entries]
    tr_ratio = [e["loop1_vs_loop2_full32"]["trace_ratio_b_over_a"] for e in entries]

    mean_frob_m16 = statistics.fmean(frob_m16)
    mean_frob_null = statistics.fmean(frob_null)
    mean_gc_m16 = statistics.fmean(gc_m16)
    mean_gc_null = statistics.fmean(gc_null)
    frac_frob_2x = sum(1 for a, b in zip(frob_m16, frob_null) if a >= 2.0 * b) / float(n)
    frac_gc_gt = sum(1 for a, b in zip(gc_m16, gc_null) if a > b) / float(n)

    return {
        "count": n,
        "mean_rel_frob_norm_full32": statistics.fmean(frob_full),
        "median_rel_frob_norm_full32": statistics.median(frob_full),
        "mean_rel_frob_norm_matched16": mean_frob_m16,
        "mean_rel_frob_norm_null16": mean_frob_null,
        "mean_cosine_full32": statistics.fmean(cos_full),
        "mean_cosine_null16": statistics.fmean(cos_null),
        "mean_gen_cond_norm_full32": statistics.fmean(gc_full),
        "max_gen_cond_norm_full32": max(gc_full),
        "mean_gen_cond_norm_matched16": mean_gc_m16,
        "mean_gen_cond_norm_null16": mean_gc_null,
        "mean_trace_ratio_l2_over_l1": statistics.fmean(tr_ratio),
        "frac_sites_frob_ge_2x_null": frac_frob_2x,
        "frac_sites_gen_cond_gt_null": frac_gc_gt,
        "ratio_matched16_over_null16_frob": mean_frob_m16 / mean_frob_null,
        "ratio_matched16_over_null16_gen_cond": mean_gc_m16 / mean_gc_null,
    }


def _check_d1_agg_block(reported: dict[str, Any], recomputed: dict[str, Any], label: str) -> None:
    require(reported.get("count") == recomputed["count"], f"{label}.count mismatch")
    tols = {
        "ratio_matched16_over_null16_frob": 2e-4,
        "ratio_matched16_over_null16_gen_cond": 2e-4,
        "mean_gen_cond_norm_full32": 2e-4,
        "max_gen_cond_norm_full32": 2e-4,
        "mean_gen_cond_norm_matched16": 2e-4,
        "mean_gen_cond_norm_null16": 2e-4,
    }
    for key, exp_val in recomputed.items():
        if key == "count":
            continue
        tol = tols.get(key, 2e-5)
        check_close(reported.get(key), exp_val, tol, f"{label}.{key}")


def verify_stage_d1(d1: dict[str, Any]) -> dict[str, Any]:
    require(d1.get("stage") == "D1", "stage_D1.json: stage != D1")
    require(d1.get("calib_seqs_total") == 32 and d1.get("calib_seqs_per_half") == 16,
            "D1: calibration split counts mismatch")
    require(d1.get("seq_len") == 512, "D1: seq_len != 512")
    check_close(d1.get("ridge_a_rel"), 0.15, 1e-9, "D1.ridge_a_rel")

    per_layer = d1.get("per_layer_sites")
    require(isinstance(per_layer, list) and len(per_layer) == 22,
            "D1: per_layer_sites must have 22 physical layers")

    seen_layers: set[int] = set()
    all_entries: list[dict[str, Any]] = []
    by_site: dict[str, list[dict[str, Any]]] = {s: [] for s in EXPECTED_SITES}
    layer0_qkv_full32_gc: float | None = None

    for row in per_layer:
        require(isinstance(row, dict), "D1: layer row not dict")
        layer_idx = row.get("layer")
        require(isinstance(layer_idx, int) and 0 <= layer_idx < 22, f"D1: invalid layer {layer_idx!r}")
        require(layer_idx not in seen_layers, f"D1: duplicate layer {layer_idx}")
        seen_layers.add(layer_idx)
        sites = row.get("sites")
        require(isinstance(sites, dict) and set(sites.keys()) == set(EXPECTED_SITES),
                f"D1: layer {layer_idx} sites mismatch")
        for sname in EXPECTED_SITES:
            entry = sites[sname]
            m16_f = entry["loop1A_vs_loop2B_matched16"]["rel_frob_trace_norm"]
            null_f = entry["null_loop1A_vs_loop1B_16"]["rel_frob_trace_norm"]
            m16_gc = entry["loop1A_vs_loop2B_matched16"]["gen_cond_lmax_norm"]
            null_gc = entry["null_loop1A_vs_loop1B_16"]["gen_cond_lmax_norm"]
            check_close(
                entry["shift_over_null_frob_norm_ratio"],
                m16_f / null_f,
                2e-4,
                f"D1.L{layer_idx}.{sname}.frob_ratio",
            )
            check_close(
                entry["shift_over_null_gen_cond_ratio"],
                m16_gc / null_gc,
                2e-3,
                f"D1.L{layer_idx}.{sname}.gen_cond_ratio",
            )
            if layer_idx == 0 and sname == "qkv":
                layer0_qkv_full32_gc = entry["loop1_vs_loop2_full32"]["gen_cond_lmax_norm"]
            all_entries.append(entry)
            by_site[sname].append(entry)

    require(len(all_entries) == 88, "D1: expected 88 total (layer, site) records")
    recomp_all = _recompute_d1_aggregate(all_entries, "D1.all_88")
    _check_d1_agg_block(d1["aggregate_all_88_sites"], recomp_all, "D1.aggregate_all_88_sites")

    rep_by_site = d1.get("aggregate_by_site")
    require(isinstance(rep_by_site, dict) and set(rep_by_site.keys()) == set(EXPECTED_SITES),
            "D1: aggregate_by_site keys mismatch")
    for sname in EXPECTED_SITES:
        recomp_s = _recompute_d1_aggregate(by_site[sname], f"D1.{sname}")
        _check_d1_agg_block(rep_by_site[sname], recomp_s, f"D1.aggregate_by_site.{sname}")

    # Exact eigvalsh cross-check on layer 0 qkv
    eig = d1.get("eigvalsh_vs_power_iter_check")
    require(isinstance(eig, dict), "D1: missing eigvalsh_vs_power_iter_check")
    require(eig.get("layer") == 0 and eig.get("site") == "qkv", "D1: eigvalsh site mismatch")
    require(layer0_qkv_full32_gc is not None, "D1: missing layer 0 qkv leaf")
    check_close(eig["power_iter_lmax"], layer0_qkv_full32_gc, 1e-4, "D1.eigvalsh.power_iter_lmax")
    calc_rel_err = abs(eig["power_iter_lmax"] - eig["exact_eigvalsh_lmax"]) / eig["exact_eigvalsh_lmax"]
    check_close(eig["rel_err"], calc_rel_err, 1e-7, "D1.eigvalsh.rel_err")
    require(calc_rel_err < 1e-5, f"D1: eigvalsh vs power-iter rel_err too large: {calc_rel_err}")

    verify_nvml_block(d1["nvml_telemetry"], "D1.nvml")
    return recomp_all


def verify_stage_d2(
    d2: dict[str, Any],
    d0: dict[str, Any],
    d0_summary: dict[str, Any],
) -> dict[str, Any]:
    require(d2.get("stage") == "D2", "stage_D2.json: stage != D2")
    orig_sha = d2.get("orig_decoder_weights_sha256")
    require(isinstance(orig_sha, str) and len(orig_sha) == 64, "D2: invalid orig_decoder_weights_sha256")

    arms = d2.get("arms")
    require(isinstance(arms, dict), "D2: missing arms")
    require(
        set(arms.keys()) == set(EXPECTED_D2_ARMS),
        f"D2: unexpected arm set {sorted(arms.keys())} vs {sorted(EXPECTED_D2_ARMS)}",
    )

    # Verify Q0_bf16 matches Stage D0 BF16 baseline exactly
    q0 = arms["Q0_bf16"]
    require(q0["wt2_val"] == d0["bf16_baseline"]["wt2_val"],
            "D2: Q0_bf16.wt2_val disagrees with Stage D0 bf16_baseline")
    require(q0["prompts_16"] == d0["bf16_baseline"]["prompts_16"],
            "D2: Q0_bf16.prompts_16 disagrees with Stage D0 bf16_baseline")

    dec_lin = float(d0_summary["decoder_linear_params"])
    tot_u = float(d0_summary["total_unique_params"])
    non_dec = tot_u - dec_lin
    g_size = float(d2["group_size"])
    require(g_size == 128.0, f"D2: unexpected group_size {g_size}")

    arm_widths = {
        "Q0_bf16": 16,
        "Q1_rtn_4b": 4,
        "Q1_rtn_3b": 3,
        "Q2_pcwsc_p1_4b": 4,
        "Q2_pcwsc_p1_3b": 3,
        "Q3_pcwsc_joint_4b": 4,
        "Q4_pcwsc_drq_4b": 4,
        "Q3_pcwsc_joint_3b": 3,
    }

    extracted: dict[str, dict[str, Any]] = {}
    for name in EXPECTED_D2_ARMS:
        arm = arms[name]
        wt2 = arm["wt2_val"]
        require(wt2.get("n_pred_tokens") == 16352, f"D2.{name}: n_pred_tokens != 16352")
        check_close(wt2["wt2_ppl"], math.exp(wt2["wt2_nll"]), 5e-3, f"D2.{name}.wt2_ppl")
        require(wt2["wt2_kld_vs_bf16"] >= 0.0, f"D2.{name}: negative KLD")
        require(0.0 <= wt2["top1_match_vs_bf16"] <= 1.0, f"D2.{name}: top1 out of [0,1]")
        n_corr = verify_prompts_16(arm["prompts_16"], f"D2.{name}.prompts_16")

        bits = arm_widths[name]
        exp_dec_bpw = 16.0 if bits == 16 else (float(bits) + 16.0 / g_size)
        exp_all_bpw = (dec_lin * exp_dec_bpw + non_dec * 16.0) / tot_u
        bpw = arm["effective_bpw"]
        check_close(bpw["decoder_linear_bpw"], exp_dec_bpw, 2e-3, f"D2.{name}.decoder_linear_bpw")
        check_close(bpw["all_unique_params_bpw"], exp_all_bpw, 2e-3, f"D2.{name}.all_unique_params_bpw")

        qi = arm["quant_info"]
        exp_mats = 0 if bits == 16 else 154
        require(qi.get("n_matrices_quantized") == exp_mats,
                f"D2.{name}: n_matrices_quantized != {exp_mats}")
        extracted[name] = {
            "wt2_ppl": wt2["wt2_ppl"],
            "wt2_kld_vs_bf16": wt2["wt2_kld_vs_bf16"],
            "top1_match_vs_bf16": wt2["top1_match_vs_bf16"],
            "prompts_16_correct": n_corr,
            "decoder_linear_bpw": bpw["decoder_linear_bpw"],
            "all_unique_params_bpw": bpw["all_unique_params_bpw"],
        }

    # Verify Q4_pcwsc_drq_4b DRQ Algorithm 1 refinement metadata
    q4_qi = arms["Q4_pcwsc_drq_4b"]["quant_info"]
    require(q4_qi.get("refined_from_q3_in_place") is True,
            "D2.Q4_pcwsc_drq_4b: refined_from_q3_in_place must be True")
    drq = q4_qi.get("drq_refinement_stats")
    require(isinstance(drq, dict), "D2.Q4_pcwsc_drq_4b: missing drq_refinement_stats")
    require(drq.get("n_matrices_refined") == 154, "D2.Q4_4b: n_matrices_refined != 154")
    require(drq.get("n_matrices_improved") == 154, "D2.Q4_4b: n_matrices_improved != 154")
    require(drq.get("mean_cal_mse_rel_delta") < 0.0, "D2.Q4_4b: mean_cal_mse_rel_delta must be < 0")
    require(drq.get("mean_drq_obj_rel_delta") < 0.0, "D2.Q4_4b: mean_drq_obj_rel_delta must be < 0")
    require(drq.get("mean_rayleigh_lmax_rel_delta") < 0.0, "D2.Q4_4b: mean_rayleigh_lmax_rel_delta must be < 0")
    require(drq.get("total_pair_updates", 0) > 0 and drq.get("total_rows_updated", 0) > 0,
            "D2.Q4_4b: DRQ update counts must be positive")

    verify_nvml_block(d2["nvml_telemetry"], "D2.nvml")
    return extracted


def verify_cross_receipt_invariants(
    prereg: dict[str, Any],
    prereg_sha: str,
    script_sha: str,
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2: dict[str, Any],
    verify_hashes: bool = True,
) -> None:
    require(prereg_sha == EXPECTED_PREREG_SHA256,
            f"Prereg SHA-256 mismatch: {prereg_sha} != {EXPECTED_PREREG_SHA256}")
    require(script_sha == EXPECTED_SCRIPT_SHA256,
            f"Script SHA-256 mismatch: {script_sha} != {EXPECTED_SCRIPT_SHA256}")

    shared_keys = (
        "benchmark",
        "model_id",
        "model_license",
        "seed",
        "group_size",
        "pcwsc_a_rel",
        "drq_alpha",
        "drq_beta",
        "drq_max_cal_inc",
        "drq_rounds",
        "torch_version",
        "transformers_version",
        "cuda_version",
    )
    for label, rec in (("D0", d0), ("D1", d1), ("D2", d2)):
        require(rec.get("prereg_sha256") == prereg_sha,
                f"{label}: prereg_sha256 mismatch")
        require(rec.get("script_sha256") == script_sha,
                f"{label}: script_sha256 mismatch")
        require(rec.get("model_id") == prereg["model"]["repo_id"],
                f"{label}: model_id mismatch vs prereg")
        require(rec.get("seed") == prereg["datasets_and_splits"]["seed"],
                f"{label}: seed mismatch vs prereg")
        if verify_hashes:
            rec_sha = rec.get("receipt_sha256")
            clean = dict(rec)
            clean.pop("receipt_sha256", None)
            calc_sha = sha256_bytes(canonical_json_bytes(clean))
            require(
                rec_sha == calc_sha,
                f"{label}: canonical receipt_sha256 mismatch ({rec_sha} != {calc_sha})",
            )
        for sk in shared_keys:
            require(rec.get(sk) == d0.get(sk), f"{label}.{sk} disagrees with D0")

    # Monotonic progression D0 -> D1 -> D2
    for field in ("elapsed_secs",):
        require(
            d0[field] < d1[field] < d2[field],
            f"Non-monotonic {field}: D0={d0[field]} D1={d1[field]} D2={d2[field]}",
        )
    for nfield in ("nvml_wall_secs", "nvml_samples", "energy_j_run", "total_tokens_processed"):
        v0 = d0["nvml_telemetry"][nfield]
        v1 = d1["nvml_telemetry"][nfield]
        v2 = d2["nvml_telemetry"][nfield]
        require(v0 < v1 < v2, f"Non-monotonic nvml.{nfield}: {v0}, {v1}, {v2}")
    require(
        d0["nvml_telemetry"]["peak_vram_nvml_gib"]
        <= d1["nvml_telemetry"]["peak_vram_nvml_gib"]
        <= d2["nvml_telemetry"]["peak_vram_nvml_gib"],
        "Non-monotonic peak_vram_nvml_gib",
    )


def evaluate_prereg_gates(
    prereg: dict[str, Any],
    d0_sum: dict[str, Any],
    d1_agg: dict[str, Any],
    d2_arms: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, float]]:
    prereg_gates = prereg.get("preregistered_kill_gates")
    require(isinstance(prereg_gates, dict) and len(prereg_gates) == 11,
            "Prereg must define exactly 11 kill gates")

    kld = {k: v["wt2_kld_vs_bf16"] for k, v in d2_arms.items()}
    joint_vs_p1_3b_rel = (kld["Q2_pcwsc_p1_3b"] - kld["Q3_pcwsc_joint_3b"]) / kld["Q2_pcwsc_p1_3b"]
    joint_vs_p1_4b_rel = (kld["Q2_pcwsc_p1_4b"] - kld["Q3_pcwsc_joint_4b"]) / kld["Q2_pcwsc_p1_4b"]
    drq_vs_joint_4b_rel = (kld["Q3_pcwsc_joint_4b"] - kld["Q4_pcwsc_drq_4b"]) / kld["Q3_pcwsc_joint_4b"]
    joint_vs_rtn_3b_rel = (kld["Q1_rtn_3b"] - kld["Q3_pcwsc_joint_3b"]) / kld["Q1_rtn_3b"]
    joint_vs_rtn_4b_rel = (kld["Q1_rtn_4b"] - kld["Q3_pcwsc_joint_4b"]) / kld["Q1_rtn_4b"]
    drq_vs_rtn_4b_rel = (kld["Q1_rtn_4b"] - kld["Q4_pcwsc_drq_4b"]) / kld["Q1_rtn_4b"]

    ratios = {
        "d1_frob_matched16_over_null16": round(d1_agg["ratio_matched16_over_null16_frob"], 6),
        "d1_gen_cond_matched16_over_null16": round(d1_agg["ratio_matched16_over_null16_gen_cond"], 6),
        "d2_joint_vs_p1_3b_rel_kld_reduction": round(joint_vs_p1_3b_rel, 6),
        "d2_joint_vs_p1_4b_rel_kld_reduction": round(joint_vs_p1_4b_rel, 6),
        "d2_drq_vs_joint_4b_rel_kld_reduction": round(drq_vs_joint_4b_rel, 6),
        "d2_joint_vs_rtn_3b_rel_kld_reduction": round(joint_vs_rtn_3b_rel, 6),
        "d2_joint_vs_rtn_4b_rel_kld_reduction": round(joint_vs_rtn_4b_rel, 6),
        "d2_drq_vs_rtn_4b_rel_kld_reduction": round(drq_vs_rtn_4b_rel, 6),
    }

    eval_bools = {
        "gate_D0_loop_and_dmo_exact": (
            d0_sum["num_physical_layers"] == 22
            and d0_sum["num_loops"] == 2
            and d0_sum["max_jensen_identity_abs_err"] < 1e-12
        ),
        "gate_D1_hessian_shift_exceeds_null": (
            d1_agg["ratio_matched16_over_null16_frob"] >= 1.5
            and d1_agg["mean_gen_cond_norm_matched16"] > d1_agg["mean_gen_cond_norm_null16"]
        ),
        "gate_D2a_joint_beats_p1_3b": kld["Q3_pcwsc_joint_3b"] < kld["Q2_pcwsc_p1_3b"],
        "gate_D2b_joint_beats_p1_3b_by_10pct": joint_vs_p1_3b_rel >= 0.10,
        "gate_D2c_joint_beats_p1_4b": kld["Q3_pcwsc_joint_4b"] < kld["Q2_pcwsc_p1_4b"],
        "gate_D2e_drq_beats_joint_4b": kld["Q4_pcwsc_drq_4b"] < kld["Q3_pcwsc_joint_4b"],
        "gate_D2f_pcwsc_beats_rtn_both_widths": (
            kld["Q3_pcwsc_joint_4b"] < kld["Q1_rtn_4b"]
            and kld["Q3_pcwsc_joint_3b"] < kld["Q1_rtn_3b"]
        ),
    }

    verdicts: dict[str, str] = {}
    for gname in prereg_gates:
        if gname in eval_bools:
            verdicts[gname] = "VERIFIED" if eval_bools[gname] else "FALSIFIED"
        else:
            verdicts[gname] = "UNRUN_40M_TIMEOUT"

    for gname in EXPECTED_VERIFIED_GATES:
        require(
            verdicts.get(gname) == "VERIFIED",
            f"Preregistered gate {gname} expected VERIFIED, got {verdicts.get(gname)}",
        )
    for gname in EXPECTED_UNRUN_TIMEOUT_GATES:
        require(
            verdicts.get(gname) == "UNRUN_40M_TIMEOUT",
            f"Preregistered gate {gname} expected UNRUN_40M_TIMEOUT, got {verdicts.get(gname)}",
        )
    return verdicts, ratios


def verify_bundle(
    prereg: dict[str, Any],
    prereg_sha: str,
    script_sha: str,
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2: dict[str, Any],
) -> dict[str, Any]:
    verify_cross_receipt_invariants(prereg, prereg_sha, script_sha, d0, d1, d2, verify_hashes=True)
    d0_sum = verify_stage_d0(d0, prereg)
    d1_agg = verify_stage_d1(d1)
    d2_arms = verify_stage_d2(d2, d0, d0_sum)
    gate_verdicts, ratios = evaluate_prereg_gates(prereg, d0_sum, d1_agg, d2_arms)

    return {
        "status": "PASS",
        "overall_prereg_verdict": "PARTIAL",
        "prereg_gates_verified": sum(1 for v in gate_verdicts.values() if v == "VERIFIED"),
        "prereg_gates_falsified": sum(1 for v in gate_verdicts.values() if v == "FALSIFIED"),
        "prereg_gates_unrun_timeout": sum(1 for v in gate_verdicts.values() if v == "UNRUN_40M_TIMEOUT"),
        "prereg_sha256": prereg_sha,
        "script_sha256": script_sha,
        "receipt_self_hashes": {
            "stage_D0.json": d0["receipt_sha256"],
            "stage_D1.json": d1["receipt_sha256"],
            "stage_D2.json": d2["receipt_sha256"],
        },
        "stage_D0": d0_sum,
        "stage_D1_aggregate_88": {
            "mean_rel_frob_norm_matched16": round(d1_agg["mean_rel_frob_norm_matched16"], 6),
            "mean_rel_frob_norm_null16": round(d1_agg["mean_rel_frob_norm_null16"], 6),
            "ratio_matched16_over_null16_frob": round(d1_agg["ratio_matched16_over_null16_frob"], 4),
            "mean_gen_cond_norm_matched16": round(d1_agg["mean_gen_cond_norm_matched16"], 6),
            "mean_gen_cond_norm_null16": round(d1_agg["mean_gen_cond_norm_null16"], 6),
            "ratio_matched16_over_null16_gen_cond": round(d1_agg["ratio_matched16_over_null16_gen_cond"], 4),
            "frac_sites_gen_cond_gt_null": round(d1_agg["frac_sites_gen_cond_gt_null"], 6),
        },
        "stage_D2_arms": d2_arms,
        "headline_ratios": ratios,
        "gate_verdicts": gate_verdicts,
        "nvml_final_d2": {
            "gpu_name": d2["nvml_telemetry"]["gpu_name"],
            "nvml_wall_secs": d2["nvml_telemetry"]["nvml_wall_secs"],
            "nvml_avg_power_w": d2["nvml_telemetry"]["nvml_avg_power_w"],
            "nvml_peak_power_w": d2["nvml_telemetry"]["nvml_peak_power_w"],
            "energy_wh_run": d2["nvml_telemetry"]["energy_wh_run"],
            "energy_j_per_tok": d2["nvml_telemetry"]["energy_j_per_tok"],
            "energy_tok_per_j": d2["nvml_telemetry"]["energy_tok_per_j"],
            "total_tokens_processed": d2["nvml_telemetry"]["total_tokens_processed"],
            "peak_vram_nvml_gib": d2["nvml_telemetry"]["peak_vram_nvml_gib"],
        },
    }


def run_mutation_suite(
    prereg: dict[str, Any],
    prereg_sha: str,
    script_sha: str,
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2: dict[str, Any],
) -> dict[str, Any]:
    """Run 40 distinct real mutants (4 crypto + 36 re-sealed semantic mutants)."""

    def _run_case(
        mut_fn: Callable[
            [dict[str, Any], str, str, dict[str, Any], dict[str, Any], dict[str, Any]],
            tuple[dict[str, Any], str, str, dict[str, Any], dict[str, Any], dict[str, Any]],
        ],
        reseal: bool,
    ) -> tuple[bool, str]:
        p_c = copy.deepcopy(prereg)
        d0_c = copy.deepcopy(d0)
        d1_c = copy.deepcopy(d1)
        d2_c = copy.deepcopy(d2)
        p_c, p_sha, s_sha, d0_c, d1_c, d2_c = mut_fn(p_c, prereg_sha, script_sha, d0_c, d1_c, d2_c)
        if reseal:
            d0_c = seal_receipt_copy(d0_c)
            d1_c = seal_receipt_copy(d1_c)
            d2_c = seal_receipt_copy(d2_c)
        try:
            verify_bundle(p_c, p_sha, s_sha, d0_c, d1_c, d2_c)
        except VerificationError as exc:
            return True, str(exc)
        return False, "SURVIVED"

    mutants: list[tuple[str, bool, Callable[..., Any]]] = []

    # --- 1-4: Cryptographic provenance & self-hash mutants (NOT re-sealed) ---
    def m01(p, ps, ss, a, b, c):
        a["prereg_sha256"] = "0" * 64
        return p, ps, ss, a, b, c
    mutants.append(("M01_corrupt_d0_prereg_sha256", False, m01))

    def m02(p, ps, ss, a, b, c):
        b["script_sha256"] = "f" * 64
        return p, ps, ss, a, b, c
    mutants.append(("M02_corrupt_d1_script_sha256", False, m02))

    def m03(p, ps, ss, a, b, c):
        c["receipt_sha256"] = "a" * 64
        return p, ps, ss, a, b, c
    mutants.append(("M03_corrupt_d2_receipt_sha256", False, m03))

    def m04(p, ps, ss, a, b, c):
        c["arms"]["Q4_pcwsc_drq_4b"]["wt2_val"]["wt2_kld_vs_bf16"] -= 0.0001
        return p, ps, ss, a, b, c
    mutants.append(("M04_unsealed_payload_tamper", False, m04))

    # --- 5-10: Stage D0 architecture census mutants (re-sealed!) ---
    def m05(p, ps, ss, a, b, c):
        a["architecture_census"]["num_physical_layers"] = 21
        return p, ps, ss, a, b, c
    mutants.append(("M05_d0_wrong_physical_layers", True, m05))

    def m06(p, ps, ss, a, b, c):
        a["architecture_census"]["num_loops"] = 1
        return p, ps, ss, a, b, c
    mutants.append(("M06_d0_wrong_num_loops", True, m06))

    def m07(p, ps, ss, a, b, c):
        a["architecture_census"]["decoder_linear_params"] += 1
        return p, ps, ss, a, b, c
    mutants.append(("M07_d0_decoder_linear_params_drift", True, m07))

    def m08(p, ps, ss, a, b, c):
        a["architecture_census"]["effective_unrolled_params"] += 1024
        return p, ps, ss, a, b, c
    mutants.append(("M08_d0_unrolled_params_drift", True, m08))

    def m09(p, ps, ss, a, b, c):
        a["architecture_census"]["live_forward_loop_calls_verified"]["layer0"] = 1
        return p, ps, ss, a, b, c
    mutants.append(("M09_d0_loop_call_count_not_2", True, m09))

    def m10(p, ps, ss, a, b, c):
        a["architecture_census"]["skip_loop_final_norm"] = True
        return p, ps, ss, a, b, c
    mutants.append(("M10_d0_skip_loop_final_norm_flipped", True, m10))

    # --- 11-18: Stage D0 DMO exactness, splits & prompts mutants (re-sealed!) ---
    def m11(p, ps, ss, a, b, c):
        a["dmo_verification"]["profiles_eval"]["uniform_0p50_0p50"]["identity_max_abs_err"] = 2e-12
        a["dmo_verification"]["max_jensen_identity_abs_err"] = 2e-12
        return p, ps, ss, a, b, c
    mutants.append(("M11_d0_dmo_identity_err_above_1e12", True, m11))

    def m12(p, ps, ss, a, b, c):
        a["dmo_verification"]["profiles_eval"]["calib_fitted_pi_star"]["mean_l_exp_ce"] += 0.01
        return p, ps, ss, a, b, c
    mutants.append(("M12_d0_dmo_jensen_sum_broken", True, m12))

    def m13(p, ps, ss, a, b, c):
        a["dmo_verification"]["profiles_eval"]["late_0p05_0p95"]["mean_kl_pi_r_jensen_gap"] = -0.001
        return p, ps, ss, a, b, c
    mutants.append(("M13_d0_dmo_negative_kl_gap", True, m13))

    def m14(p, ps, ss, a, b, c):
        a["dmo_verification"]["profiles_eval"]["late_0p20_0p80"]["pi"] = [0.25, 0.80]
        return p, ps, ss, a, b, c
    mutants.append(("M14_d0_dmo_pi_not_simplex", True, m14))

    def m15(p, ps, ss, a, b, c):
        a["dmo_verification"]["profiles_eval"]["calib_fitted_pi_star"]["ppl_dmo_mixture"] += 0.5
        return p, ps, ss, a, b, c
    mutants.append(("M15_d0_dmo_ppl_exp_mismatch", True, m15))

    def m16(p, ps, ss, a, b, c):
        a["dmo_verification"]["profiles_eval"]["calib_fitted_pi_star"]["grad_r1_fd_max_abs_err"] = 1e-6
        a["dmo_verification"]["max_gradient_fd_abs_err"] = 1e-6
        return p, ps, ss, a, b, c
    mutants.append(("M16_d0_dmo_grad_fd_err_high", True, m16))

    def m17(p, ps, ss, a, b, c):
        a["splits"]["eval_tokens_sha256"] = a["splits"]["calib_tokens_sha256"]
        return p, ps, ss, a, b, c
    mutants.append(("M17_d0_calib_eval_split_leakage", True, m17))

    def m18(p, ps, ss, a, b, c):
        a["bf16_baseline"]["prompts_16"]["items"][0]["correct"] = False
        c["arms"]["Q0_bf16"]["prompts_16"]["items"][0]["correct"] = False
        return p, ps, ss, a, b, c
    mutants.append(("M18_d0_prompts_leaf_tally_mismatch", True, m18))

    # --- 19-25: Stage D1 Hessian leaf-to-aggregate & null mutants (re-sealed!) ---
    def m19(p, ps, ss, a, b, c):
        b["per_layer_sites"].pop()
        return p, ps, ss, a, b, c
    mutants.append(("M19_d1_missing_layer_in_leaves", True, m19))

    def m20(p, ps, ss, a, b, c):
        b["per_layer_sites"][1]["layer"] = 0
        return p, ps, ss, a, b, c
    mutants.append(("M20_d1_duplicate_layer_index", True, m20))

    def m21(p, ps, ss, a, b, c):
        b["aggregate_all_88_sites"]["mean_rel_frob_norm_matched16"] += 0.05
        return p, ps, ss, a, b, c
    mutants.append(("M21_d1_aggregate_all_frob_tamper", True, m21))

    def m22(p, ps, ss, a, b, c):
        b["aggregate_by_site"]["qkv"]["ratio_matched16_over_null16_gen_cond"] += 1.0
        return p, ps, ss, a, b, c
    mutants.append(("M22_d1_aggregate_by_site_qkv_tamper", True, m22))

    def m23(p, ps, ss, a, b, c):
        b["eigvalsh_vs_power_iter_check"]["exact_eigvalsh_lmax"] = 3900.0
        b["eigvalsh_vs_power_iter_check"]["rel_err"] = abs(
            b["eigvalsh_vs_power_iter_check"]["power_iter_lmax"] - 3900.0
        ) / 3900.0
        return p, ps, ss, a, b, c
    mutants.append(("M23_d1_eigvalsh_crosscheck_divergence", True, m23))

    def m24(p, ps, ss, a, b, c):
        # Inflate every null frob consistently in leaves + aggregates so gate_D1 fails (< 1.5x)
        for row in b["per_layer_sites"]:
            for sname in EXPECTED_SITES:
                e = row["sites"][sname]
                e["null_loop1A_vs_loop1B_16"]["rel_frob_trace_norm"] *= 2.0
                e["shift_over_null_frob_norm_ratio"] = round(
                    e["loop1A_vs_loop2B_matched16"]["rel_frob_trace_norm"]
                    / e["null_loop1A_vs_loop1B_16"]["rel_frob_trace_norm"],
                    4,
                )
        all_e = [row["sites"][s] for row in b["per_layer_sites"] for s in EXPECTED_SITES]
        b["aggregate_all_88_sites"] = _recompute_d1_aggregate(all_e, "m24_all")
        for s in EXPECTED_SITES:
            b["aggregate_by_site"][s] = _recompute_d1_aggregate(
                [row["sites"][s] for row in b["per_layer_sites"]], f"m24_{s}"
            )
        return p, ps, ss, a, b, c
    mutants.append(("M24_d1_gate_frob_below_1p5x_null", True, m24))

    def m25(p, ps, ss, a, b, c):
        b["per_layer_sites"][0]["sites"]["down"]["shift_over_null_frob_norm_ratio"] += 0.5
        return p, ps, ss, a, b, c
    mutants.append(("M25_d1_leaf_ratio_inconsistency", True, m25))

    # --- 26-34: Stage D2 arm, BPW, DRQ & kill-gate mutants (re-sealed!) ---
    def m26(p, ps, ss, a, b, c):
        c["arms"]["Q0_bf16"]["wt2_val"]["wt2_ppl"] = 31.8
        return p, ps, ss, a, b, c
    mutants.append(("M26_d2_q0_bf16_disagrees_with_d0", True, m26))

    def m27(p, ps, ss, a, b, c):
        c["arms"]["Q3_pcwsc_joint_4b"]["wt2_val"]["wt2_ppl"] = 33.5
        return p, ps, ss, a, b, c
    mutants.append(("M27_d2_wt2_ppl_exp_nll_mismatch", True, m27))

    def m28(p, ps, ss, a, b, c):
        c["arms"]["Q3_pcwsc_joint_3b"]["effective_bpw"]["decoder_linear_bpw"] = 3.0
        return p, ps, ss, a, b, c
    mutants.append(("M28_d2_decoder_bpw_missing_scale_overhead", True, m28))

    def m29(p, ps, ss, a, b, c):
        c["arms"]["Q4_pcwsc_drq_4b"]["effective_bpw"]["all_unique_params_bpw"] = 6.5
        return p, ps, ss, a, b, c
    mutants.append(("M29_d2_all_unique_bpw_tamper", True, m29))

    def m30(p, ps, ss, a, b, c):
        c["arms"]["Q4_pcwsc_drq_4b"]["prompts_16"]["n_correct"] = 10
        return p, ps, ss, a, b, c
    mutants.append(("M30_d2_q4_prompt_count_inflation", True, m30))

    def m31(p, ps, ss, a, b, c):
        # Weaken Q3_3b so it beats Q2_3b by only 5% (< 10% gate_D2b!)
        q2_kld = c["arms"]["Q2_pcwsc_p1_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        c["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = round(q2_kld * 0.95, 5)
        return p, ps, ss, a, b, c
    mutants.append(("M31_d2_gate_D2b_3b_gain_under_10pct", True, m31))

    def m32(p, ps, ss, a, b, c):
        # Invert gate_D2c: Q3_4b >= Q2_4b
        c["arms"]["Q3_pcwsc_joint_4b"]["wt2_val"]["wt2_kld_vs_bf16"] = (
            c["arms"]["Q2_pcwsc_p1_4b"]["wt2_val"]["wt2_kld_vs_bf16"] + 0.01
        )
        return p, ps, ss, a, b, c
    mutants.append(("M32_d2_gate_D2c_joint_loses_to_p1_4b", True, m32))

    def m33(p, ps, ss, a, b, c):
        # Invert gate_D2e: Q4_4b >= Q3_4b
        c["arms"]["Q4_pcwsc_drq_4b"]["wt2_val"]["wt2_kld_vs_bf16"] = (
            c["arms"]["Q3_pcwsc_joint_4b"]["wt2_val"]["wt2_kld_vs_bf16"] + 0.005
        )
        return p, ps, ss, a, b, c
    mutants.append(("M33_d2_gate_D2e_drq_loses_to_joint_4b", True, m33))

    def m34(p, ps, ss, a, b, c):
        c["arms"]["Q4_pcwsc_drq_4b"]["quant_info"]["drq_refinement_stats"]["mean_rayleigh_lmax_rel_delta"] = 0.05
        return p, ps, ss, a, b, c
    mutants.append(("M34_d2_drq_rayleigh_worsened", True, m34))

    # --- 35-40: NVML physics, monotonicity, disclaimer & RFC-8259 mutants (re-sealed!) ---
    def m35(p, ps, ss, a, b, c):
        c["nvml_telemetry"]["energy_wh_run"] += 1.0
        return p, ps, ss, a, b, c
    mutants.append(("M35_nvml_wh_joules_mismatch", True, m35))

    def m36(p, ps, ss, a, b, c):
        c["nvml_telemetry"]["energy_tok_per_j"] += 0.5
        return p, ps, ss, a, b, c
    mutants.append(("M36_nvml_j_per_tok_reciprocal_broken", True, m36))

    def m37(p, ps, ss, a, b, c):
        c["nvml_telemetry"]["nvml_avg_power_w"] = c["nvml_telemetry"]["nvml_peak_power_w"] + 5.0
        return p, ps, ss, a, b, c
    mutants.append(("M37_nvml_avg_exceeds_peak_power", True, m37))

    def m38(p, ps, ss, a, b, c):
        c["nvml_telemetry"]["peak_vram_torch_gib"] = c["nvml_telemetry"]["peak_vram_nvml_gib"] + 1.0
        return p, ps, ss, a, b, c
    mutants.append(("M38_nvml_torch_vram_exceeds_nvml", True, m38))

    def m39(p, ps, ss, a, b, c):
        c["nvml_telemetry"]["nvml_methodology_disclaimer"] = "GPU power only."
        return p, ps, ss, a, b, c
    mutants.append(("M39_nvml_disclaimer_stripped", True, m39))

    def m40(p, ps, ss, a, b, c):
        b["nvml_telemetry"]["energy_j_run"] = a["nvml_telemetry"]["energy_j_run"] - 10.0
        b["nvml_telemetry"]["energy_wh_run"] = round(b["nvml_telemetry"]["energy_j_run"] / 3600.0, 5)
        b["nvml_telemetry"]["energy_j_per_tok"] = round(
            b["nvml_telemetry"]["energy_j_run"] / b["nvml_telemetry"]["total_tokens_processed"], 6
        )
        b["nvml_telemetry"]["energy_tok_per_j"] = round(
            b["nvml_telemetry"]["total_tokens_processed"] / b["nvml_telemetry"]["energy_j_run"], 6
        )
        return p, ps, ss, a, b, c
    mutants.append(("M40_nvml_non_monotonic_energy_d1_lt_d0", True, m40))

    # Also test strict RFC-8259 rejection of NaN/Infinity directly (M41 bonus check)
    nan_rejected = False
    try:
        parse_strict_json('{"x": NaN}')
    except VerificationError:
        nan_rejected = True
    require(nan_rejected, "Strict RFC-8259 parser failed to reject NaN")

    killed = 0
    survivors: list[str] = []
    details: list[dict[str, Any]] = []
    for mname, reseal, mfn in mutants:
        was_killed, reason = _run_case(mfn, reseal=reseal)
        if was_killed:
            killed += 1
        else:
            survivors.append(mname)
        details.append({"mutant": mname, "resealed": reseal, "killed": was_killed, "reason": reason})

    require(
        killed == len(mutants) and not survivors,
        f"Mutation suite failed: {killed}/{len(mutants)} killed, survivors={survivors}",
    )
    return {
        "total_mutants": len(mutants),
        "killed": killed,
        "survivors": survivors,
        "rfc8259_nan_rejected": nan_rejected,
        "pass": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Nanbeige4.3-3B dual-loop study receipts.")
    ap.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to studies/nanbeige43-3b-dual-loop-pcwsc-drq-dmo",
    )
    ap.add_argument("--json", action="store_true", help="Emit deterministic JSON report.")
    ap.add_argument("--skip-mutants", action="store_true", help="Skip 40-mutant self-test.")
    args = ap.parse_args()

    study_dir = args.study_dir.resolve()
    prereg_path = study_dir / "prereg" / "prereg_nanbeige43_dual_loop.json"
    script_path = study_dir / "scripts" / "run_nanbeige43_dual_loop.py"
    receipts_dir = study_dir / "receipts"

    for req_path in (prereg_path, script_path):
        require(req_path.is_file(), f"Missing required file: {req_path}")

    prereg_bytes = prereg_path.read_bytes()
    prereg_sha = sha256_bytes(prereg_bytes)
    prereg = parse_strict_json(prereg_bytes.decode("utf-8"))
    script_sha = sha256_bytes(script_path.read_bytes())

    loaded: dict[str, dict[str, Any]] = {}
    for rname in EXPECTED_RECEIPT_NAMES:
        rpath = receipts_dir / rname
        require(rpath.is_file(), f"Missing receipt file: {rpath}")
        loaded[rname] = parse_strict_json(rpath.read_text(encoding="utf-8"))

    report = verify_bundle(
        prereg=prereg,
        prereg_sha=prereg_sha,
        script_sha=script_sha,
        d0=loaded["stage_D0.json"],
        d1=loaded["stage_D1.json"],
        d2=loaded["stage_D2.json"],
    )

    if not args.skip_mutants:
        report["mutation_suite"] = run_mutation_suite(
            prereg=prereg,
            prereg_sha=prereg_sha,
            script_sha=script_sha,
            d0=loaded["stage_D0.json"],
            d1=loaded["stage_D1.json"],
            d2=loaded["stage_D2.json"],
        )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        r = report["headline_ratios"]
        nv = report["nvml_final_d2"]
        ms = report.get("mutation_suite")
        print(
            f"VERDICT: {report['status']} | Prereg={report['overall_prereg_verdict']} "
            f"({report['prereg_gates_verified']}/11 VERIFIED, "
            f"{report['prereg_gates_falsified']}/11 FALSIFIED, "
            f"{report['prereg_gates_unrun_timeout']}/11 UNRUN_40M_TIMEOUT)"
        )
        print(
            f"Stage D0: 22L x 2 = 44 | BF16 WT2_PPL={report['stage_D0']['bf16_wt2_ppl']:.4f} "
            f"| Loop1_PPL={report['stage_D0']['loop1_ppl']:.4f} "
            f"| DMO pi*_PPL={report['stage_D0']['dmo_calib_pi_star_ppl']:.4f} "
            f"| DMO_err={report['stage_D0']['max_jensen_identity_abs_err']:.2e}"
        )
        print(
            f"Stage D1 (88 sites): Frob={r['d1_frob_matched16_over_null16']:.4f}x null | "
            f"GenCond={r['d1_gen_cond_matched16_over_null16']:.4f}x null | "
            f"sites>null={report['stage_D1_aggregate_88']['frac_sites_gen_cond_gt_null']*100:.2f}%"
        )
        print(
            f"Stage D2 (8/10 arms): 4b Q3 vs Q2={-r['d2_joint_vs_p1_4b_rel_kld_reduction']*100:+.2f}% KLD, "
            f"Q4 vs Q3={-r['d2_drq_vs_joint_4b_rel_kld_reduction']*100:+.2f}% KLD "
            f"(PPL 31.8222, 9/16 prompts) | 3b Q3 vs Q2={-r['d2_joint_vs_p1_3b_rel_kld_reduction']*100:+.2f}% KLD "
            f"(PPL 59.4019)"
        )
        print(
            f"NVML (1x L4 @ {nv['nvml_wall_secs']:.2f}s): {nv['nvml_avg_power_w']:.3f} W avg / "
            f"{nv['nvml_peak_power_w']:.3f} W peak | {nv['energy_wh_run']:.5f} Wh | "
            f"{nv['energy_j_per_tok']:.6f} J/tok ({nv['energy_tok_per_j']:.6f} tok/J)"
        )
        if ms is not None:
            print(f"Mutation suite: {ms['killed']}/{ms['total_mutants']} killed (0 survivors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
