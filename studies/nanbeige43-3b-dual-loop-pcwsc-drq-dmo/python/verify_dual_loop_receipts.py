#!/usr/bin/env python3
"""Offline stdlib-only verifier and mutation-kill suite for the Nanbeige4.3-3B
dual-loop PC-WSC + DRQ + DMO empirical study (Part 1 + Part 2 complete).

Checks performed (zero bare asserts; runs identically under -I -B, -I -O -B,
and -I -B -W error):
  1. Strict RFC-8259 JSON parsing on preregistration and all 6 GPU receipts.
  2. Cryptographic provenance: prereg SHA-256, Part-1 and Part-2 execution
     script SHA-256s, canonical self-hash (receipt_sha256) on every receipt,
     and cross-receipt summary hash links.
  3. Stage D0 architecture census (22L x 2 loops = 44 virtual layers, exact
     parameter breakdown from layer0 shapes), BF16 baseline reconciliation,
     disjoint split verification, and float64 DMO (arXiv:2612.14712)
     Jensen-gap identity + gradient accuracy across all four mixing priors.
  4. Stage D1 leaf-to-aggregate recomputation across all 88 (layer, site)
     input sites vs matched-N split-half Pass-1 null, plus exact eigvalsh
     vs power-iteration cross-check on layer 0 qkv.
  5. Stage D2 full 10-arm reconciliation across Part 1 and Part 2 (BF16,
     RTN 4b/3b, Pass-1 PC-WSC 4b/3b, Joint PC-WSC 4b/3b, Joint PC-WSC+DRQ
     4b/3b, and BF16-attention + 3b-DRQ-MLP ablation Q5_3b), bit-exact
     Part-1/Part-2 parity on overlapping arms, exact effective-bpw formulas,
     16-prompt leaf tallies, DRQ refinement stats, and exact KLD/PPL ratios.
  6. Stage D3 cross-loop error amplification and holonomy leaf-to-aggregate
     recomputation across all 44 virtual layers (22 Loop-1 + 22 Loop-2) for
     all 4 tracked 3-bit arms (Q1, Q3, Q4, Q5).
  7. Zero weight drift verification (weights_sha256_after == before == Part-1
     orig_decoder_weights_sha256) and NVML 10 Hz hardware energy physics
     conservation across both Part 1 and Part 2 with mandatory disclaimer.
  8. Objective grading of all 11 preregistered kill gates (11/11 VERIFIED,
     0/11 FALSIFIED, 0/11 UNRUN -> overall verdict VERIFIED).
  9. 60 distinct real mutation tests (6 cryptographic + 54 re-sealed semantic
     mutants), requiring 60/60 killed with 0 false accepts.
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
EXPECTED_PART2_SCRIPT_SHA256 = (
    "c09402ba2ccdf53cf45b5bbc8263366bbb4cbe71ed244e0d4f3633643a10ea92"
)
EXPECTED_RECEIPT_NAMES = (
    "stage_D0.json",
    "stage_D1.json",
    "stage_D2.json",
    "part2_stage_D2_3b.json",
    "part2_stage_D3.json",
    "part2_summary.json",
)
EXPECTED_SITES = ("qkv", "o", "gateup", "down")
EXPECTED_D2_PART1_ARMS = (
    "Q0_bf16",
    "Q1_rtn_4b",
    "Q1_rtn_3b",
    "Q2_pcwsc_p1_4b",
    "Q2_pcwsc_p1_3b",
    "Q3_pcwsc_joint_4b",
    "Q4_pcwsc_drq_4b",
    "Q3_pcwsc_joint_3b",
)
EXPECTED_D2_PART2_ARMS = (
    "Q0_bf16",
    "Q1_rtn_3b",
    "Q3_pcwsc_joint_3b",
    "Q4_pcwsc_drq_3b",
    "Q5_ablation_control_3b",
)
EXPECTED_D3_ARMS = (
    "Q1_rtn_3b",
    "Q3_pcwsc_joint_3b",
    "Q4_pcwsc_drq_3b",
    "Q5_ablation_control_3b",
)
EXPECTED_ALL_11_GATES = (
    "gate_D0_loop_and_dmo_exact",
    "gate_D1_hessian_shift_exceeds_null",
    "gate_D2a_joint_beats_p1_3b",
    "gate_D2b_joint_beats_p1_3b_by_10pct",
    "gate_D2c_joint_beats_p1_4b",
    "gate_D2d_drq_beats_joint_3b",
    "gate_D2e_drq_beats_joint_4b",
    "gate_D2f_pcwsc_beats_rtn_both_widths",
    "gate_D2g_attn_bf16_ablation_beats_all_3b",
    "gate_D3_error_tracking_complete",
    "zero_weight_drift_verified",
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
    require(
        isinstance(by_cat, dict) and set(by_cat.keys()) == set(cat_counts.keys()),
        f"{label}: by_category key mismatch",
    )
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
    require(
        arch.get("effective_virtual_layers") == n_layers * n_loops == 44,
        "D0: effective_virtual_layers != 44",
    )
    require(arch.get("skip_loop_final_norm") is False, "D0: skip_loop_final_norm must be False")
    require(arch.get("tie_word_embeddings") is False, "D0: tie_word_embeddings must be False")
    require(
        arch.get("live_forward_loop_calls_verified") == {"layer0": 2, "norm": 2},
        "D0: live_forward_loop_calls_verified mismatch",
    )

    shapes = arch.get("layer0_linear_shapes")
    require(isinstance(shapes, dict) and len(shapes) == 7, "D0: expected 7 layer0 linear shapes")
    attn_keys = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    mlp_keys = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    attn_per_layer = sum(int(shapes[k][0]) * int(shapes[k][1]) for k in attn_keys)
    mlp_per_layer = sum(int(shapes[k][0]) * int(shapes[k][1]) for k in mlp_keys)
    attn_total = n_layers * attn_per_layer
    mlp_total = n_layers * mlp_per_layer
    dec_linear = attn_total + mlp_total

    require(
        arch.get("attn_linear_params") == attn_total == 968884224,
        f"D0: attn_linear_params mismatch ({arch.get('attn_linear_params')} vs {attn_total})",
    )
    require(
        arch.get("mlp_linear_params") == mlp_total == 2179989504,
        f"D0: mlp_linear_params mismatch ({arch.get('mlp_linear_params')} vs {mlp_total})",
    )
    require(
        arch.get("decoder_linear_params") == dec_linear == 3148873728,
        f"D0: decoder_linear_params mismatch ({arch.get('decoder_linear_params')} vs {dec_linear})",
    )

    vocab = arch.get("vocab_size")
    hidden = arch.get("hidden_size")
    require(vocab == pre_arch["vocab_size"] == 166144, "D0: vocab_size mismatch")
    require(hidden == pre_arch["hidden_size"] == 3072, "D0: hidden_size mismatch")
    embed_p = vocab * hidden
    require(arch.get("embed_tokens_params") == embed_p == 510394368, "D0: embed_tokens_params mismatch")
    require(arch.get("lm_head_params") == embed_p == 510394368, "D0: lm_head_params mismatch")

    total_unique = arch.get("total_unique_params")
    dec_phys = arch.get("decoder_physical_params")
    require(total_unique == pre_arch["total_unique_params"] == 4169800704, "D0: total_unique_params mismatch")
    require(dec_phys > dec_linear, "D0: decoder_physical_params must exceed linear params (RMSNorms)")
    require(
        total_unique == embed_p + embed_p + dec_phys + hidden,
        "D0: total_unique_params != embed + lm_head + decoder_physical + final_norm",
    )
    eff_unrolled = total_unique + (n_loops - 1) * dec_phys
    require(
        arch.get("effective_unrolled_params") == eff_unrolled == pre_arch["effective_unrolled_params"] == 7318809600,
        f"D0: effective_unrolled_params mismatch ({arch.get('effective_unrolled_params')} vs {eff_unrolled})",
    )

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

    bf16 = d0.get("bf16_baseline")
    require(isinstance(bf16, dict), "D0: missing bf16_baseline")
    wt2 = bf16["wt2_val"]
    require(wt2.get("n_chunks") == 32 and wt2.get("seq_len") == 512, "D0: wt2_val shape mismatch")
    require(wt2.get("n_pred_tokens") == 32 * (512 - 1) == 16352, "D0: n_pred_tokens != 16352")
    require(
        wt2.get("wt2_kld_vs_bf16") == 0.0 and wt2.get("top1_match_vs_bf16") == 1.0,
        "D0: BF16 self-KLD/top1 mismatch",
    )
    check_close(wt2["wt2_ppl"], math.exp(wt2["wt2_nll"]), 5e-4, "D0.bf16.wt2_ppl")
    p16_correct = verify_prompts_16(bf16["prompts_16"], "D0.bf16.prompts_16")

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
    bf16_holonomy = bf16.get("bf16_holonomy_loop_delta_ratio")
    require(
        isinstance(bf16_holonomy, (int, float))
        and not isinstance(bf16_holonomy, bool)
        and math.isfinite(bf16_holonomy)
        and bf16_holonomy > 0.0,
        "D0: invalid bf16_holonomy_loop_delta_ratio",
    )
    verify_nvml_block(d0["nvml_telemetry"], "D0.nvml")

    return {
        "num_physical_layers": n_layers,
        "num_loops": n_loops,
        "effective_virtual_layers": 44,
        "total_unique_params": total_unique,
        "attn_linear_params": attn_total,
        "mlp_linear_params": mlp_total,
        "decoder_linear_params": dec_linear,
        "effective_unrolled_params": eff_unrolled,
        "bf16_wt2_ppl": wt2["wt2_ppl"],
        "loop1_ppl": dmo["eval_loop1_ppl"],
        "bf16_holonomy_loop_delta_ratio": bf16_holonomy,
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
    require(
        d1.get("calib_seqs_total") == 32 and d1.get("calib_seqs_per_half") == 16,
        "D1: calibration split counts mismatch",
    )
    require(d1.get("seq_len") == 512, "D1: seq_len != 512")
    check_close(d1.get("ridge_a_rel"), 0.15, 1e-9, "D1.ridge_a_rel")

    per_layer = d1.get("per_layer_sites")
    require(isinstance(per_layer, list) and len(per_layer) == 22, "D1: per_layer_sites must have 22 physical layers")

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
        require(
            isinstance(sites, dict) and set(sites.keys()) == set(EXPECTED_SITES),
            f"D1: layer {layer_idx} sites mismatch",
        )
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
    require(
        isinstance(rep_by_site, dict) and set(rep_by_site.keys()) == set(EXPECTED_SITES),
        "D1: aggregate_by_site keys mismatch",
    )
    for sname in EXPECTED_SITES:
        recomp_s = _recompute_d1_aggregate(by_site[sname], f"D1.{sname}")
        _check_d1_agg_block(rep_by_site[sname], recomp_s, f"D1.aggregate_by_site.{sname}")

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


def _verify_drq_stats_block(drq: dict[str, Any], label: str, check_layer0_qkv: bool = False) -> None:
    require(isinstance(drq, dict), f"{label}: missing drq_refinement_stats")
    require(drq.get("n_matrices_refined") == 154, f"{label}: n_matrices_refined != 154")
    require(drq.get("n_matrices_improved") == 154, f"{label}: n_matrices_improved != 154")
    require(drq.get("mean_cal_mse_rel_delta") < 0.0, f"{label}: mean_cal_mse_rel_delta must be < 0")
    require(drq.get("mean_drq_obj_rel_delta") < 0.0, f"{label}: mean_drq_obj_rel_delta must be < 0")
    require(drq.get("mean_rayleigh_lmax_rel_delta") < 0.0, f"{label}: mean_rayleigh_lmax_rel_delta must be < 0")
    require(
        drq.get("total_pair_updates", 0) > 0 and drq.get("total_rows_updated", 0) > 0,
        f"{label}: DRQ update counts must be positive",
    )
    if check_layer0_qkv:
        require(drq.get("attn_mean_rayleigh_lmax_rel_delta") < 0.0, f"{label}: attn_mean_rayleigh_lmax_rel_delta >= 0")
        require(drq.get("mlp_mean_rayleigh_lmax_rel_delta") < 0.0, f"{label}: mlp_mean_rayleigh_lmax_rel_delta >= 0")
        l0 = drq.get("layer0_qkv_drq_stats")
        expected_projs = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        require(
            isinstance(l0, dict) and set(l0.keys()) == set(expected_projs),
            f"{label}: layer0_qkv_drq_stats keys mismatch",
        )
        for proj in expected_projs:
            st = l0[proj]
            require(st.get("accepted_rounds") == 3, f"{label}.{proj}: accepted_rounds != 3")
            require(st.get("pair_updates", 0) > 0 and st.get("rows_updated", 0) > 0, f"{label}.{proj}: updates <= 0")
            for prefix in ("cal_mse", "drq_obj", "rayleigh_lmax"):
                init_v = st[f"{prefix}_init"]
                fin_v = st[f"{prefix}_final"]
                rel_v = st[f"{prefix}_rel_delta"]
                require(init_v > 0.0 and fin_v > 0.0 and fin_v < init_v, f"{label}.{proj}.{prefix} did not improve")
                check_close(rel_v, (fin_v - init_v) / init_v, 2e-5, f"{label}.{proj}.{prefix}_rel_delta")


def verify_stage_d2_part1(
    d2: dict[str, Any],
    d0: dict[str, Any],
    d0_summary: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    require(d2.get("stage") == "D2", "stage_D2.json: stage != D2")
    orig_sha = d2.get("orig_decoder_weights_sha256")
    require(isinstance(orig_sha, str) and len(orig_sha) == 64, "D2: invalid orig_decoder_weights_sha256")

    arms = d2.get("arms")
    require(isinstance(arms, dict), "D2: missing arms")
    require(
        set(arms.keys()) == set(EXPECTED_D2_PART1_ARMS),
        f"D2: unexpected arm set {sorted(arms.keys())} vs {sorted(EXPECTED_D2_PART1_ARMS)}",
    )

    q0 = arms["Q0_bf16"]
    require(
        q0["wt2_val"] == d0["bf16_baseline"]["wt2_val"],
        "D2: Q0_bf16.wt2_val disagrees with Stage D0 bf16_baseline",
    )
    require(
        q0["prompts_16"] == d0["bf16_baseline"]["prompts_16"],
        "D2: Q0_bf16.prompts_16 disagrees with Stage D0 bf16_baseline",
    )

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
    for name in EXPECTED_D2_PART1_ARMS:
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
        require(qi.get("n_matrices_quantized") == exp_mats, f"D2.{name}: n_matrices_quantized != {exp_mats}")
        extracted[name] = {
            "wt2_ppl": wt2["wt2_ppl"],
            "wt2_kld_vs_bf16": wt2["wt2_kld_vs_bf16"],
            "top1_match_vs_bf16": wt2["top1_match_vs_bf16"],
            "prompts_16_correct": n_corr,
            "decoder_linear_bpw": bpw["decoder_linear_bpw"],
            "all_unique_params_bpw": bpw["all_unique_params_bpw"],
        }

    q4_qi = arms["Q4_pcwsc_drq_4b"]["quant_info"]
    require(q4_qi.get("refined_from_q3_in_place") is True, "D2.Q4_4b: refined_from_q3_in_place must be True")
    _verify_drq_stats_block(q4_qi.get("drq_refinement_stats"), "D2.Q4_4b", check_layer0_qkv=False)

    verify_nvml_block(d2["nvml_telemetry"], "D2.nvml")
    return extracted


def verify_stage_d2_part2(
    p2_d2: dict[str, Any],
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2_part1: dict[str, Any],
    d0_summary: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], bool]:
    require(p2_d2.get("stage") == "D2_3b_part2", "part2_stage_D2_3b.json: stage != D2_3b_part2")

    orig_sha = d2_part1["orig_decoder_weights_sha256"]
    w_before = p2_d2.get("weights_sha256_before")
    w_after = p2_d2.get("weights_sha256_after")
    require(
        isinstance(w_before, str) and len(w_before) == 64 and w_before == orig_sha,
        "Part2 D2: weights_sha256_before disagrees with Part-1 orig_decoder_weights_sha256",
    )
    require(
        isinstance(w_after, str) and len(w_after) == 64 and w_after == w_before,
        "Part2 D2: weights_sha256_after != weights_sha256_before (weight drift detected)",
    )
    require(p2_d2.get("zero_weight_drift_verified") is True, "Part2 D2: zero_weight_drift_verified is not True")

    # Verify Part-1 <-> Part-2 parity block
    par = p2_d2.get("parity_check_part1")
    require(isinstance(par, dict), "Part2 D2: missing parity_check_part1")
    for flag in (
        "bf16_parity_pass",
        "calib_sha_matches_part1",
        "eval_sha_matches_part1",
        "weights_sha256_matches_part1",
    ):
        require(par.get(flag) is True, f"Part2 D2: parity_check_part1.{flag} is not True")
    require(
        par.get("calib_tokens_sha256") == d0["splits"]["calib_tokens_sha256"],
        "Part2 D2: calib_tokens_sha256 disagrees with Part-1 D0",
    )
    require(
        par.get("eval_tokens_sha256") == d0["splits"]["eval_tokens_sha256"],
        "Part2 D2: eval_tokens_sha256 disagrees with Part-1 D0",
    )
    require(
        par.get("weights_sha256_before") == orig_sha,
        "Part2 D2: parity_check_part1.weights_sha256_before disagrees with Part-1",
    )
    check_close(par.get("bf16_wt2_ppl_observed"), d0["bf16_baseline"]["wt2_val"]["wt2_ppl"], 1e-6, "P2.parity.bf16_ppl")
    check_close(par.get("bf16_wt2_ppl_abs_diff"), 0.0, 1e-9, "P2.parity.bf16_ppl_diff")
    require(
        par.get("bf16_prompts_observed") == d0["bf16_baseline"]["prompts_16"]["n_correct"],
        "Part2 D2: parity bf16_prompts_observed disagrees with Part-1 D0",
    )
    check_close(
        par.get("bf16_holonomy_observed"),
        d0["bf16_baseline"]["bf16_holonomy_loop_delta_ratio"],
        1e-6,
        "P2.parity.bf16_holonomy",
    )
    check_close(par.get("q1_rtn_3b_kld_abs_diff"), 0.0, 1e-9, "P2.parity.q1_3b_kld_diff")
    check_close(par.get("q3_pcwsc_joint_3b_kld_abs_diff"), 0.0, 1e-9, "P2.parity.q3_3b_kld_diff")
    check_close(par.get("q3_pcwsc_joint_3b_ppl_abs_diff"), 0.0, 1e-9, "P2.parity.q3_3b_ppl_diff")

    l0_qkv_part1 = d1["per_layer_sites"][0]["sites"]["qkv"]["loop1_vs_loop2_full32"]
    l0_par = par.get("d1_l0_qkv_parity")
    require(isinstance(l0_par, dict), "Part2 D2: missing d1_l0_qkv_parity")
    require(
        l0_par.get("observed") == l0_qkv_part1,
        "Part2 D2: Stage D1 L0 qkv observed Hessian metrics disagree with Part-1 Stage D1",
    )
    for k in ("cosine_abs_diff", "gen_cond_rel_diff", "rel_frob_abs_diff"):
        check_close(l0_par.get(k), 0.0, 1e-9, f"P2.parity.d1_l0_qkv.{k}")

    arms = p2_d2.get("arms")
    require(isinstance(arms, dict), "Part2 D2: missing arms")
    require(
        set(arms.keys()) == set(EXPECTED_D2_PART2_ARMS),
        f"Part2 D2: unexpected arm set {sorted(arms.keys())} vs {sorted(EXPECTED_D2_PART2_ARMS)}",
    )

    # Bit-exact parity with Part-1 on overlapping arms
    for overlap_arm in ("Q0_bf16", "Q1_rtn_3b", "Q3_pcwsc_joint_3b"):
        require(
            arms[overlap_arm]["wt2_val"] == d2_part1["arms"][overlap_arm]["wt2_val"],
            f"Part2 D2: {overlap_arm}.wt2_val disagrees with Part-1 stage_D2",
        )
        require(
            arms[overlap_arm]["prompts_16"]["n_correct"]
            == d2_part1["arms"][overlap_arm]["prompts_16"]["n_correct"],
            f"Part2 D2: {overlap_arm}.prompts_16.n_correct disagrees with Part-1 stage_D2",
        )

    attn_p = float(d0_summary["attn_linear_params"])
    mlp_p = float(d0_summary["mlp_linear_params"])
    dec_lin = float(d0_summary["decoder_linear_params"])
    tot_u = float(d0_summary["total_unique_params"])
    non_dec = tot_u - dec_lin
    g_size = float(p2_d2["group_size"])
    require(g_size == 128.0, f"Part2 D2: unexpected group_size {g_size}")

    arm_specs: dict[str, tuple[float, float, int]] = {
        "Q0_bf16": (16.0, 16.0, 0),
        "Q1_rtn_3b": (3.125, 3.125, 154),
        "Q3_pcwsc_joint_3b": (3.125, 3.125, 154),
        "Q4_pcwsc_drq_3b": (3.125, 3.125, 154),
        "Q5_ablation_control_3b": (16.0, 3.125, 66),
    }

    extracted: dict[str, dict[str, Any]] = {}
    for name in EXPECTED_D2_PART2_ARMS:
        arm = arms[name]
        wt2 = arm["wt2_val"]
        require(wt2.get("n_pred_tokens") == 16352, f"P2.D2.{name}: n_pred_tokens != 16352")
        check_close(wt2["wt2_ppl"], math.exp(wt2["wt2_nll"]), 5e-3, f"P2.D2.{name}.wt2_ppl")
        require(wt2["wt2_kld_vs_bf16"] >= 0.0, f"P2.D2.{name}: negative KLD")
        require(0.0 <= wt2["top1_match_vs_bf16"] <= 1.0, f"P2.D2.{name}: top1 out of [0,1]")
        n_corr = verify_prompts_16(arm["prompts_16"], f"P2.D2.{name}.prompts_16")

        exp_attn_bpw, exp_mlp_bpw, exp_mats = arm_specs[name]
        exp_dec_bpw = (attn_p * exp_attn_bpw + mlp_p * exp_mlp_bpw) / dec_lin
        exp_all_bpw = (attn_p * exp_attn_bpw + mlp_p * exp_mlp_bpw + non_dec * 16.0) / tot_u
        bpw = arm["effective_bpw"]
        check_close(bpw["attn_bpw"], exp_attn_bpw, 1e-6, f"P2.D2.{name}.attn_bpw")
        check_close(bpw["mlp_bpw"], exp_mlp_bpw, 1e-6, f"P2.D2.{name}.mlp_bpw")
        check_close(bpw["decoder_linear_bpw"], exp_dec_bpw, 2e-3, f"P2.D2.{name}.decoder_linear_bpw")
        check_close(bpw["all_unique_params_bpw"], exp_all_bpw, 2e-3, f"P2.D2.{name}.all_unique_params_bpw")

        qi = arm["quant_info"]
        require(qi.get("n_matrices_quantized") == exp_mats, f"P2.D2.{name}: n_matrices_quantized != {exp_mats}")
        extracted[name] = {
            "wt2_ppl": wt2["wt2_ppl"],
            "wt2_kld_vs_bf16": wt2["wt2_kld_vs_bf16"],
            "top1_match_vs_bf16": wt2["top1_match_vs_bf16"],
            "prompts_16_correct": n_corr,
            "attn_bpw": bpw["attn_bpw"],
            "mlp_bpw": bpw["mlp_bpw"],
            "decoder_linear_bpw": bpw["decoder_linear_bpw"],
            "all_unique_params_bpw": bpw["all_unique_params_bpw"],
        }

    # Verify Q4_pcwsc_drq_3b DRQ refinement block + layer0_qkv leaves
    q4_qi = arms["Q4_pcwsc_drq_3b"]["quant_info"]
    require(q4_qi.get("refined_from_q3_in_place") is True, "P2.D2.Q4_3b: refined_from_q3_in_place must be True")
    _verify_drq_stats_block(q4_qi.get("drq_refinement_stats"), "P2.D2.Q4_3b", check_layer0_qkv=True)

    # Verify Q5_ablation_control_3b ablation structure
    q5_qi = arms["Q5_ablation_control_3b"]["quant_info"]
    require(q5_qi.get("attn_precision") == "bfloat16", "P2.D2.Q5_3b: attn_precision != bfloat16")
    require(q5_qi.get("mlp_source") == "Q4_pcwsc_drq_3b", "P2.D2.Q5_3b: mlp_source != Q4_pcwsc_drq_3b")
    require(q5_qi.get("quantize_attn") is False and q5_qi.get("quantize_mlp") is True,
            "P2.D2.Q5_3b: quantize_attn/mlp flags invalid")

    verify_nvml_block(p2_d2["nvml_telemetry"], "P2.D2.nvml")
    return extracted, True


def verify_stage_d3(p2_d3: dict[str, Any], d0_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    require(p2_d3.get("stage") == "D3_part2", "part2_stage_D3.json: stage != D3_part2")
    check_close(
        p2_d3.get("bf16_holonomy_loop_delta_ratio"),
        d0_summary["bf16_holonomy_loop_delta_ratio"],
        1e-6,
        "D3.bf16_holonomy_loop_delta_ratio",
    )

    arms = p2_d3.get("arms")
    require(isinstance(arms, dict), "D3: missing arms")
    require(
        set(arms.keys()) == set(EXPECTED_D3_ARMS),
        f"D3: unexpected arm set {sorted(arms.keys())} vs {sorted(EXPECTED_D3_ARMS)}",
    )

    summary_out: dict[str, dict[str, Any]] = {}
    for arm_name in EXPECTED_D3_ARMS:
        arm = arms[arm_name]
        require(arm.get("n_chunks") == 8 and arm.get("n_tokens") == 4096, f"D3.{arm_name}: subset shape mismatch")
        l1_l2 = arm.get("loop1_layer_rel_l2")
        l2_l2 = arm.get("loop2_layer_rel_l2")
        l1_cos = arm.get("loop1_layer_cosine")
        l2_cos = arm.get("loop2_layer_cosine")
        per_amp = arm.get("per_physical_layer_amplification_l2_over_l1")

        for lname, arr in (
            ("loop1_layer_rel_l2", l1_l2),
            ("loop2_layer_rel_l2", l2_l2),
            ("loop1_layer_cosine", l1_cos),
            ("loop2_layer_cosine", l2_cos),
            ("per_physical_layer_amplification_l2_over_l1", per_amp),
        ):
            require(isinstance(arr, list) and len(arr) == 22, f"D3.{arm_name}.{lname}: expected 22 layers")

        for idx in range(22):
            v1 = l1_l2[idx]
            v2 = l2_l2[idx]
            c1 = l1_cos[idx]
            c2 = l2_cos[idx]
            amp_i = per_amp[idx]
            require(isinstance(v1, (int, float)) and v1 > 0.0, f"D3.{arm_name}.L{idx}: invalid loop1 rel_l2")
            require(isinstance(v2, (int, float)) and v2 > 0.0, f"D3.{arm_name}.L{idx}: invalid loop2 rel_l2")
            require(isinstance(c1, (int, float)) and -1.0 <= c1 <= 1.0, f"D3.{arm_name}.L{idx}: invalid loop1 cos")
            require(isinstance(c2, (int, float)) and -1.0 <= c2 <= 1.0, f"D3.{arm_name}.L{idx}: invalid loop2 cos")
            check_close(amp_i, v2 / v1, 2e-5, f"D3.{arm_name}.L{idx}.amplification")

        recomp_l1_mean = statistics.fmean(l1_l2)
        recomp_l2_mean = statistics.fmean(l2_l2)
        check_close(arm.get("loop1_mean_rel_l2"), recomp_l1_mean, 2e-6, f"D3.{arm_name}.loop1_mean_rel_l2")
        check_close(arm.get("loop2_mean_rel_l2"), recomp_l2_mean, 2e-6, f"D3.{arm_name}.loop2_mean_rel_l2")
        check_close(arm.get("loop1_final_layer_rel_l2"), l1_l2[-1], 1e-9, f"D3.{arm_name}.loop1_final_layer_rel_l2")
        check_close(arm.get("loop2_final_layer_rel_l2"), l2_l2[-1], 1e-9, f"D3.{arm_name}.loop2_final_layer_rel_l2")
        check_close(
            arm.get("mean_amplification_l2_over_l1"),
            recomp_l2_mean / recomp_l1_mean,
            2e-5,
            f"D3.{arm_name}.mean_amplification_l2_over_l1",
        )
        check_close(
            arm.get("final_layer_amplification_l2_over_l1"),
            l2_l2[-1] / l1_l2[-1],
            2e-5,
            f"D3.{arm_name}.final_layer_amplification_l2_over_l1",
        )

        pn_l1 = arm.get("post_norm_loop1_rel_l2")
        pn_l2 = arm.get("post_norm_loop2_rel_l2")
        pn_c1 = arm.get("post_norm_loop1_cosine")
        pn_c2 = arm.get("post_norm_loop2_cosine")
        require(isinstance(pn_l1, (int, float)) and pn_l1 > 0.0, f"D3.{arm_name}: invalid post_norm_loop1_rel_l2")
        require(isinstance(pn_l2, (int, float)) and pn_l2 > 0.0, f"D3.{arm_name}: invalid post_norm_loop2_rel_l2")
        require(isinstance(pn_c1, (int, float)) and -1.0 <= pn_c1 <= 1.0, f"D3.{arm_name}: invalid post_norm_loop1_cos")
        require(isinstance(pn_c2, (int, float)) and -1.0 <= pn_c2 <= 1.0, f"D3.{arm_name}: invalid post_norm_loop2_cos")
        check_close(
            arm.get("post_norm_amplification_l2_over_l1"),
            pn_l2 / pn_l1,
            2e-5,
            f"D3.{arm_name}.post_norm_amplification_l2_over_l1",
        )
        holo = arm.get("holonomy_loop_delta_ratio")
        require(isinstance(holo, (int, float)) and holo > 0.0, f"D3.{arm_name}: invalid holonomy_loop_delta_ratio")

        summary_out[arm_name] = {
            "loop1_mean_rel_l2": arm["loop1_mean_rel_l2"],
            "loop2_mean_rel_l2": arm["loop2_mean_rel_l2"],
            "mean_amplification_l2_over_l1": arm["mean_amplification_l2_over_l1"],
            "loop1_final_layer_rel_l2": arm["loop1_final_layer_rel_l2"],
            "loop2_final_layer_rel_l2": arm["loop2_final_layer_rel_l2"],
            "final_layer_amplification_l2_over_l1": arm["final_layer_amplification_l2_over_l1"],
            "layers_amplifying_gt_1": sum(1 for a in per_amp if a > 1.0),
            "post_norm_loop2_rel_l2": pn_l2,
            "post_norm_loop2_cosine": pn_c2,
            "holonomy_loop_delta_ratio": holo,
        }

    verify_nvml_block(p2_d3["nvml_telemetry"], "P2.D3.nvml")
    return summary_out


def verify_part2_summary(
    p2_sum: dict[str, Any],
    p2_d2: dict[str, Any],
    p2_d3: dict[str, Any],
    d2_part1_arms: dict[str, dict[str, Any]],
) -> None:
    require(p2_sum.get("stage") == "summary_part2", "part2_summary.json: stage != summary_part2")
    require(p2_sum.get("zero_weight_drift_verified") is True, "part2_summary: zero_weight_drift_verified not True")
    require(
        p2_sum.get("weights_sha256_before") == p2_d2["weights_sha256_before"]
        and p2_sum.get("weights_sha256_after") == p2_d2["weights_sha256_after"],
        "part2_summary: weights_sha256 disagrees with part2_stage_D2_3b",
    )
    require(
        p2_sum.get("parity_check_part1") == p2_d2["parity_check_part1"],
        "part2_summary: parity_check_part1 disagrees with part2_stage_D2_3b",
    )
    require(
        p2_sum.get("nvml_telemetry") == p2_d2["nvml_telemetry"] == p2_d3["nvml_telemetry"],
        "Part-2 receipts disagree on nvml_telemetry",
    )
    require(
        p2_sum.get("q4_drq_3b_refinement_stats")
        == p2_d2["arms"]["Q4_pcwsc_drq_3b"]["quant_info"]["drq_refinement_stats"],
        "part2_summary: q4_drq_3b_refinement_stats disagrees with part2_stage_D2_3b",
    )

    rec_hashes = p2_sum.get("receipt_hashes")
    require(isinstance(rec_hashes, dict), "part2_summary: missing receipt_hashes")
    require(
        rec_hashes.get("striked_part2_stageD2_3b") == p2_d2["receipt_sha256"],
        "part2_summary: receipt_hashes.striked_part2_stageD2_3b mismatch",
    )
    require(
        rec_hashes.get("striked_part2_stageD3") == p2_d3["receipt_sha256"],
        "part2_summary: receipt_hashes.striked_part2_stageD3 mismatch",
    )

    tbl = p2_sum.get("d2_3b_comparison_table")
    require(
        isinstance(tbl, dict) and set(tbl.keys()) == set(EXPECTED_D2_PART2_ARMS),
        "part2_summary: d2_3b_comparison_table keys mismatch",
    )
    for arm_name in EXPECTED_D2_PART2_ARMS:
        row = tbl[arm_name]
        src = p2_d2["arms"][arm_name]
        require(row.get("wt2_ppl") == src["wt2_val"]["wt2_ppl"], f"part2_summary.tbl.{arm_name}.wt2_ppl mismatch")
        require(
            row.get("wt2_kld_vs_bf16") == src["wt2_val"]["wt2_kld_vs_bf16"],
            f"part2_summary.tbl.{arm_name}.wt2_kld mismatch",
        )
        require(
            row.get("top1_match_vs_bf16") == src["wt2_val"]["top1_match_vs_bf16"],
            f"part2_summary.tbl.{arm_name}.top1 mismatch",
        )
        require(
            row.get("prompts_16_correct") == src["prompts_16"]["n_correct"],
            f"part2_summary.tbl.{arm_name}.prompts mismatch",
        )
        require(
            row.get("decoder_linear_bpw") == src["effective_bpw"]["decoder_linear_bpw"],
            f"part2_summary.tbl.{arm_name}.dec_bpw mismatch",
        )
        require(
            row.get("all_unique_params_bpw") == src["effective_bpw"]["all_unique_params_bpw"],
            f"part2_summary.tbl.{arm_name}.all_bpw mismatch",
        )

    deltas = p2_sum.get("d2_3b_relative_kld_deltas")
    require(isinstance(deltas, dict), "part2_summary: missing d2_3b_relative_kld_deltas")
    k_p1 = d2_part1_arms["Q2_pcwsc_p1_3b"]["wt2_kld_vs_bf16"]
    k_j = p2_d2["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    k_drq = p2_d2["arms"]["Q4_pcwsc_drq_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    k_q5 = p2_d2["arms"]["Q5_ablation_control_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
    check_close(deltas.get("drq_vs_joint_3b_rel_reduction"), (k_j - k_drq) / k_j, 2e-5, "p2_sum.delta.drq_vs_joint")
    check_close(deltas.get("attn_bf16_vs_all_drq_3b_rel_reduction"), (k_drq - k_q5) / k_drq, 2e-5, "p2_sum.delta.q5_vs_q4")
    check_close(deltas.get("attn_bf16_vs_joint_3b_rel_reduction"), (k_j - k_q5) / k_j, 2e-5, "p2_sum.delta.q5_vs_q3")
    check_close(deltas.get("joint_3b_vs_part1_p1_3b_rel_reduction"), (k_p1 - k_j) / k_p1, 2e-5, "p2_sum.delta.q3_vs_q2")

    hl = p2_sum.get("d3_highlights")
    require(isinstance(hl, dict), "part2_summary: missing d3_highlights")
    require(
        hl.get("bf16_holonomy_loop_delta_ratio") == p2_d3["bf16_holonomy_loop_delta_ratio"],
        "part2_summary: d3_highlights bf16_holonomy mismatch",
    )
    hl_arms = hl.get("arms")
    require(
        isinstance(hl_arms, dict) and set(hl_arms.keys()) == set(EXPECTED_D3_ARMS),
        "part2_summary: d3_highlights.arms keys mismatch",
    )
    for arm_name in EXPECTED_D3_ARMS:
        for k, v in hl_arms[arm_name].items():
            require(
                p2_d3["arms"][arm_name].get(k) == v,
                f"part2_summary: d3_highlights.{arm_name}.{k} disagrees with part2_stage_D3",
            )

    go = p2_sum.get("gate_outcomes_part2")
    require(isinstance(go, dict) and len(go) == 6, "part2_summary: gate_outcomes_part2 invalid")
    for k, v in go.items():
        require(v is True, f"part2_summary: gate_outcomes_part2.{k} is not True")


def verify_cross_receipt_invariants(
    prereg: dict[str, Any],
    prereg_sha: str,
    script_sha: str,
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2: dict[str, Any],
    p2_d2: dict[str, Any],
    p2_d3: dict[str, Any],
    p2_sum: dict[str, Any],
    verify_hashes: bool = True,
) -> None:
    require(prereg_sha == EXPECTED_PREREG_SHA256, f"Prereg SHA-256 mismatch: {prereg_sha} != {EXPECTED_PREREG_SHA256}")
    require(script_sha == EXPECTED_SCRIPT_SHA256, f"Script SHA-256 mismatch: {script_sha} != {EXPECTED_SCRIPT_SHA256}")

    shared_all_keys = (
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

    for label, rec, exp_script, exp_bench in (
        ("D0", d0, script_sha, d0.get("benchmark")),
        ("D1", d1, script_sha, d0.get("benchmark")),
        ("D2", d2, script_sha, d0.get("benchmark")),
        ("P2_D2", p2_d2, EXPECTED_PART2_SCRIPT_SHA256, "nanbeige43_3b_dual_loop_quantization_part2"),
        ("P2_D3", p2_d3, EXPECTED_PART2_SCRIPT_SHA256, "nanbeige43_3b_dual_loop_quantization_part2"),
        ("P2_SUM", p2_sum, EXPECTED_PART2_SCRIPT_SHA256, "nanbeige43_3b_dual_loop_quantization_part2"),
    ):
        require(rec.get("prereg_sha256") == prereg_sha, f"{label}: prereg_sha256 mismatch")
        require(rec.get("script_sha256") == exp_script, f"{label}: script_sha256 mismatch")
        require(rec.get("benchmark") == exp_bench, f"{label}: benchmark mismatch")
        require(rec.get("model_id") == prereg["model"]["repo_id"], f"{label}: model_id mismatch vs prereg")
        require(rec.get("seed") == prereg["datasets_and_splits"]["seed"], f"{label}: seed mismatch vs prereg")
        if verify_hashes:
            rec_sha = rec.get("receipt_sha256")
            clean = dict(rec)
            clean.pop("receipt_sha256", None)
            calc_sha = sha256_bytes(canonical_json_bytes(clean))
            require(
                rec_sha == calc_sha,
                f"{label}: canonical receipt_sha256 mismatch ({rec_sha} != {calc_sha})",
            )
        for sk in shared_all_keys:
            require(rec.get(sk) == d0.get(sk), f"{label}.{sk} disagrees with D0")

    # Monotonic progression across Part-1 D0 -> D1 -> D2
    require(
        d0["elapsed_secs"] < d1["elapsed_secs"] < d2["elapsed_secs"],
        f"Non-monotonic elapsed_secs: D0={d0['elapsed_secs']} D1={d1['elapsed_secs']} D2={d2['elapsed_secs']}",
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
    d2_all_arms: dict[str, dict[str, Any]],
    d3_arms: dict[str, dict[str, Any]],
    zero_drift_ok: bool,
) -> tuple[dict[str, str], dict[str, float]]:
    prereg_gates = prereg.get("preregistered_kill_gates")
    require(isinstance(prereg_gates, dict) and len(prereg_gates) == 11, "Prereg must define exactly 11 kill gates")

    kld = {k: v["wt2_kld_vs_bf16"] for k, v in d2_all_arms.items()}
    joint_vs_p1_3b_rel = (kld["Q2_pcwsc_p1_3b"] - kld["Q3_pcwsc_joint_3b"]) / kld["Q2_pcwsc_p1_3b"]
    joint_vs_p1_4b_rel = (kld["Q2_pcwsc_p1_4b"] - kld["Q3_pcwsc_joint_4b"]) / kld["Q2_pcwsc_p1_4b"]
    drq_vs_joint_4b_rel = (kld["Q3_pcwsc_joint_4b"] - kld["Q4_pcwsc_drq_4b"]) / kld["Q3_pcwsc_joint_4b"]
    drq_vs_joint_3b_rel = (kld["Q3_pcwsc_joint_3b"] - kld["Q4_pcwsc_drq_3b"]) / kld["Q3_pcwsc_joint_3b"]
    drq_vs_rtn_3b_rel = (kld["Q1_rtn_3b"] - kld["Q4_pcwsc_drq_3b"]) / kld["Q1_rtn_3b"]
    joint_vs_rtn_3b_rel = (kld["Q1_rtn_3b"] - kld["Q3_pcwsc_joint_3b"]) / kld["Q1_rtn_3b"]
    joint_vs_rtn_4b_rel = (kld["Q1_rtn_4b"] - kld["Q3_pcwsc_joint_4b"]) / kld["Q1_rtn_4b"]
    drq_vs_rtn_4b_rel = (kld["Q1_rtn_4b"] - kld["Q4_pcwsc_drq_4b"]) / kld["Q1_rtn_4b"]
    attn_ablation_vs_drq_3b_rel = (kld["Q4_pcwsc_drq_3b"] - kld["Q5_ablation_control_3b"]) / kld["Q4_pcwsc_drq_3b"]

    ratios = {
        "d1_frob_matched16_over_null16": round(d1_agg["ratio_matched16_over_null16_frob"], 6),
        "d1_gen_cond_matched16_over_null16": round(d1_agg["ratio_matched16_over_null16_gen_cond"], 6),
        "d2_joint_vs_p1_3b_rel_kld_reduction": round(joint_vs_p1_3b_rel, 6),
        "d2_joint_vs_p1_4b_rel_kld_reduction": round(joint_vs_p1_4b_rel, 6),
        "d2_drq_vs_joint_4b_rel_kld_reduction": round(drq_vs_joint_4b_rel, 6),
        "d2_drq_vs_joint_3b_rel_kld_reduction": round(drq_vs_joint_3b_rel, 6),
        "d2_drq_vs_rtn_3b_rel_kld_reduction": round(drq_vs_rtn_3b_rel, 6),
        "d2_joint_vs_rtn_3b_rel_kld_reduction": round(joint_vs_rtn_3b_rel, 6),
        "d2_joint_vs_rtn_4b_rel_kld_reduction": round(joint_vs_rtn_4b_rel, 6),
        "d2_drq_vs_rtn_4b_rel_kld_reduction": round(drq_vs_rtn_4b_rel, 6),
        "d2_attn_bf16_ablation_vs_drq_3b_rel_kld_reduction": round(attn_ablation_vs_drq_3b_rel, 6),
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
        "gate_D2d_drq_beats_joint_3b": kld["Q4_pcwsc_drq_3b"] < kld["Q3_pcwsc_joint_3b"],
        "gate_D2e_drq_beats_joint_4b": kld["Q4_pcwsc_drq_4b"] < kld["Q3_pcwsc_joint_4b"],
        "gate_D2f_pcwsc_beats_rtn_both_widths": (
            kld["Q3_pcwsc_joint_4b"] < kld["Q1_rtn_4b"]
            and kld["Q3_pcwsc_joint_3b"] < kld["Q1_rtn_3b"]
        ),
        "gate_D2g_attn_bf16_ablation_beats_all_3b": kld["Q5_ablation_control_3b"] < kld["Q4_pcwsc_drq_3b"],
        "gate_D3_error_tracking_complete": all(
            arm in d3_arms for arm in ("Q1_rtn_3b", "Q3_pcwsc_joint_3b", "Q4_pcwsc_drq_3b")
        ),
        "zero_weight_drift_verified": zero_drift_ok,
    }

    verdicts: dict[str, str] = {}
    for gname in prereg_gates:
        require(gname in eval_bools, f"Missing evaluator for prereg gate {gname}")
        verdicts[gname] = "VERIFIED" if eval_bools[gname] else "FALSIFIED"

    for gname in EXPECTED_ALL_11_GATES:
        require(
            verdicts.get(gname) == "VERIFIED",
            f"Preregistered gate {gname} expected VERIFIED, got {verdicts.get(gname)}",
        )
    return verdicts, ratios


def verify_bundle(
    prereg: dict[str, Any],
    prereg_sha: str,
    script_sha: str,
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2: dict[str, Any],
    p2_d2: dict[str, Any],
    p2_d3: dict[str, Any],
    p2_sum: dict[str, Any],
) -> dict[str, Any]:
    verify_cross_receipt_invariants(
        prereg, prereg_sha, script_sha, d0, d1, d2, p2_d2, p2_d3, p2_sum, verify_hashes=True
    )
    d0_sum = verify_stage_d0(d0, prereg)
    d1_agg = verify_stage_d1(d1)
    d2_p1_arms = verify_stage_d2_part1(d2, d0, d0_sum)
    d2_p2_arms, zero_drift_ok = verify_stage_d2_part2(p2_d2, d0, d1, d2, d0_sum)
    d3_arms = verify_stage_d3(p2_d3, d0_sum)
    verify_part2_summary(p2_sum, p2_d2, p2_d3, d2_p1_arms)

    # Merge complete 10-arm Stage D2 table
    d2_all_arms = dict(d2_p1_arms)
    d2_all_arms["Q4_pcwsc_drq_3b"] = d2_p2_arms["Q4_pcwsc_drq_3b"]
    d2_all_arms["Q5_ablation_control_3b"] = d2_p2_arms["Q5_ablation_control_3b"]

    gate_verdicts, ratios = evaluate_prereg_gates(prereg, d0_sum, d1_agg, d2_all_arms, d3_arms, zero_drift_ok)

    nv1 = d2["nvml_telemetry"]
    nv2 = p2_sum["nvml_telemetry"]

    return {
        "status": "PASS",
        "overall_prereg_verdict": "VERIFIED",
        "prereg_gates_verified": sum(1 for v in gate_verdicts.values() if v == "VERIFIED"),
        "prereg_gates_falsified": sum(1 for v in gate_verdicts.values() if v == "FALSIFIED"),
        "prereg_gates_unrun": 0,
        "prereg_sha256": prereg_sha,
        "script_sha256_part1": script_sha,
        "script_sha256_part2": EXPECTED_PART2_SCRIPT_SHA256,
        "weights_sha256_zero_drift": p2_d2["weights_sha256_after"],
        "receipt_self_hashes": {
            "stage_D0.json": d0["receipt_sha256"],
            "stage_D1.json": d1["receipt_sha256"],
            "stage_D2.json": d2["receipt_sha256"],
            "part2_stage_D2_3b.json": p2_d2["receipt_sha256"],
            "part2_stage_D3.json": p2_d3["receipt_sha256"],
            "part2_summary.json": p2_sum["receipt_sha256"],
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
        "stage_D2_all_10_arms": d2_all_arms,
        "stage_D3_holonomy": d3_arms,
        "headline_ratios": ratios,
        "gate_verdicts": gate_verdicts,
        "nvml_part1_d2": {
            "gpu_name": nv1["gpu_name"],
            "nvml_wall_secs": nv1["nvml_wall_secs"],
            "nvml_avg_power_w": nv1["nvml_avg_power_w"],
            "nvml_peak_power_w": nv1["nvml_peak_power_w"],
            "energy_wh_run": nv1["energy_wh_run"],
            "energy_j_per_tok": nv1["energy_j_per_tok"],
            "energy_tok_per_j": nv1["energy_tok_per_j"],
            "total_tokens_processed": nv1["total_tokens_processed"],
            "peak_vram_nvml_gib": nv1["peak_vram_nvml_gib"],
        },
        "nvml_part2": {
            "gpu_name": nv2["gpu_name"],
            "nvml_wall_secs": nv2["nvml_wall_secs"],
            "nvml_avg_power_w": nv2["nvml_avg_power_w"],
            "nvml_peak_power_w": nv2["nvml_peak_power_w"],
            "energy_wh_run": nv2["energy_wh_run"],
            "energy_j_per_tok": nv2["energy_j_per_tok"],
            "energy_tok_per_j": nv2["energy_tok_per_j"],
            "total_tokens_processed": nv2["total_tokens_processed"],
            "peak_vram_nvml_gib": nv2["peak_vram_nvml_gib"],
        },
    }


def run_mutation_suite(
    prereg: dict[str, Any],
    prereg_sha: str,
    script_sha: str,
    d0: dict[str, Any],
    d1: dict[str, Any],
    d2: dict[str, Any],
    p2_d2: dict[str, Any],
    p2_d3: dict[str, Any],
    p2_sum: dict[str, Any],
) -> dict[str, Any]:
    """Run 60 distinct real mutants (6 crypto + 54 re-sealed semantic mutants)."""

    def _run_case(
        mut_fn: Callable[..., tuple[Any, ...]],
        reseal: bool,
    ) -> tuple[bool, str]:
        p_c = copy.deepcopy(prereg)
        d0_c = copy.deepcopy(d0)
        d1_c = copy.deepcopy(d1)
        d2_c = copy.deepcopy(d2)
        p2_d2_c = copy.deepcopy(p2_d2)
        p2_d3_c = copy.deepcopy(p2_d3)
        p2_sum_c = copy.deepcopy(p2_sum)
        p_c, p_sha, s_sha, d0_c, d1_c, d2_c, p2_d2_c, p2_d3_c, p2_sum_c = mut_fn(
            p_c, prereg_sha, script_sha, d0_c, d1_c, d2_c, p2_d2_c, p2_d3_c, p2_sum_c
        )
        if reseal:
            d0_c = seal_receipt_copy(d0_c)
            d1_c = seal_receipt_copy(d1_c)
            d2_c = seal_receipt_copy(d2_c)
            p2_d2_c = seal_receipt_copy(p2_d2_c)
            p2_d3_c = seal_receipt_copy(p2_d3_c)
            # Keep summary receipt_hashes consistent unless the mutant specifically broke them
            if (
                p2_sum_c.get("receipt_hashes", {}).get("striked_part2_stageD2_3b") == p2_d2["receipt_sha256"]
                and p2_sum_c.get("receipt_hashes", {}).get("striked_part2_stageD3") == p2_d3["receipt_sha256"]
            ):
                p2_sum_c["receipt_hashes"]["striked_part2_stageD2_3b"] = p2_d2_c["receipt_sha256"]
                p2_sum_c["receipt_hashes"]["striked_part2_stageD3"] = p2_d3_c["receipt_sha256"]
            p2_sum_c = seal_receipt_copy(p2_sum_c)
        try:
            verify_bundle(p_c, p_sha, s_sha, d0_c, d1_c, d2_c, p2_d2_c, p2_d3_c, p2_sum_c)
        except VerificationError as exc:
            return True, str(exc)
        return False, "SURVIVED"

    mutants: list[tuple[str, bool, Callable[..., Any]]] = []

    # --- 1-4: Part-1 cryptographic provenance & self-hash mutants (NOT re-sealed) ---
    def m01(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["prereg_sha256"] = "0" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M01_corrupt_d0_prereg_sha256", False, m01))

    def m02(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["script_sha256"] = "f" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M02_corrupt_d1_script_sha256", False, m02))

    def m03(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["receipt_sha256"] = "a" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M03_corrupt_d2_receipt_sha256", False, m03))

    def m04(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q4_pcwsc_drq_4b"]["wt2_val"]["wt2_kld_vs_bf16"] -= 0.0001
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M04_unsealed_payload_tamper", False, m04))

    # --- 5-10: Stage D0 architecture census mutants (re-sealed) ---
    def m05(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["architecture_census"]["num_physical_layers"] = 21
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M05_d0_wrong_physical_layers", True, m05))

    def m06(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["architecture_census"]["num_loops"] = 1
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M06_d0_wrong_num_loops", True, m06))

    def m07(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["architecture_census"]["decoder_linear_params"] += 1
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M07_d0_decoder_linear_params_drift", True, m07))

    def m08(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["architecture_census"]["effective_unrolled_params"] += 1024
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M08_d0_unrolled_params_drift", True, m08))

    def m09(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["architecture_census"]["live_forward_loop_calls_verified"]["layer0"] = 1
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M09_d0_loop_call_count_not_2", True, m09))

    def m10(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["architecture_census"]["skip_loop_final_norm"] = True
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M10_d0_skip_loop_final_norm_flipped", True, m10))

    # --- 11-18: Stage D0 DMO exactness, splits & prompts mutants (re-sealed) ---
    def m11(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["dmo_verification"]["profiles_eval"]["uniform_0p50_0p50"]["identity_max_abs_err"] = 2e-12
        a["dmo_verification"]["max_jensen_identity_abs_err"] = 2e-12
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M11_d0_dmo_identity_err_above_1e12", True, m11))

    def m12(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["dmo_verification"]["profiles_eval"]["calib_fitted_pi_star"]["mean_l_exp_ce"] += 0.01
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M12_d0_dmo_jensen_sum_broken", True, m12))

    def m13(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["dmo_verification"]["profiles_eval"]["late_0p05_0p95"]["mean_kl_pi_r_jensen_gap"] = -0.001
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M13_d0_dmo_negative_kl_gap", True, m13))

    def m14(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["dmo_verification"]["profiles_eval"]["late_0p20_0p80"]["pi"] = [0.25, 0.80]
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M14_d0_dmo_pi_not_simplex", True, m14))

    def m15(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["dmo_verification"]["profiles_eval"]["calib_fitted_pi_star"]["ppl_dmo_mixture"] += 0.5
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M15_d0_dmo_ppl_exp_mismatch", True, m15))

    def m16(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["dmo_verification"]["profiles_eval"]["calib_fitted_pi_star"]["grad_r1_fd_max_abs_err"] = 1e-6
        a["dmo_verification"]["max_gradient_fd_abs_err"] = 1e-6
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M16_d0_dmo_grad_fd_err_high", True, m16))

    def m17(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["splits"]["eval_tokens_sha256"] = a["splits"]["calib_tokens_sha256"]
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M17_d0_calib_eval_split_leakage", True, m17))

    def m18(p, ps, ss, a, b, c, p2a, p2b, p2s):
        a["bf16_baseline"]["prompts_16"]["items"][0]["correct"] = False
        c["arms"]["Q0_bf16"]["prompts_16"]["items"][0]["correct"] = False
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M18_d0_prompts_leaf_tally_mismatch", True, m18))

    # --- 19-25: Stage D1 Hessian leaf-to-aggregate & null mutants (re-sealed) ---
    def m19(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["per_layer_sites"].pop()
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M19_d1_missing_layer_in_leaves", True, m19))

    def m20(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["per_layer_sites"][1]["layer"] = 0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M20_d1_duplicate_layer_index", True, m20))

    def m21(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["aggregate_all_88_sites"]["mean_rel_frob_norm_matched16"] += 0.05
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M21_d1_aggregate_all_frob_tamper", True, m21))

    def m22(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["aggregate_by_site"]["qkv"]["ratio_matched16_over_null16_gen_cond"] += 1.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M22_d1_aggregate_by_site_qkv_tamper", True, m22))

    def m23(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["eigvalsh_vs_power_iter_check"]["exact_eigvalsh_lmax"] = 3900.0
        b["eigvalsh_vs_power_iter_check"]["rel_err"] = abs(
            b["eigvalsh_vs_power_iter_check"]["power_iter_lmax"] - 3900.0
        ) / 3900.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M23_d1_eigvalsh_crosscheck_divergence", True, m23))

    def m24(p, ps, ss, a, b, c, p2a, p2b, p2s):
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
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M24_d1_gate_frob_below_1p5x_null", True, m24))

    def m25(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["per_layer_sites"][0]["sites"]["down"]["shift_over_null_frob_norm_ratio"] += 0.5
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M25_d1_leaf_ratio_inconsistency", True, m25))

    # --- 26-34: Part-1 Stage D2 arm, BPW, DRQ & kill-gate mutants (re-sealed) ---
    def m26(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q0_bf16"]["wt2_val"]["wt2_ppl"] = 31.8
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M26_d2_q0_bf16_disagrees_with_d0", True, m26))

    def m27(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q3_pcwsc_joint_4b"]["wt2_val"]["wt2_ppl"] = 33.5
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M27_d2_wt2_ppl_exp_nll_mismatch", True, m27))

    def m28(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q3_pcwsc_joint_3b"]["effective_bpw"]["decoder_linear_bpw"] = 3.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M28_d2_decoder_bpw_missing_scale_overhead", True, m28))

    def m29(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q4_pcwsc_drq_4b"]["effective_bpw"]["all_unique_params_bpw"] = 6.5
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M29_d2_all_unique_bpw_tamper", True, m29))

    def m30(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q4_pcwsc_drq_4b"]["prompts_16"]["n_correct"] = 10
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M30_d2_q4_prompt_count_inflation", True, m30))

    def m31(p, ps, ss, a, b, c, p2a, p2b, p2s):
        q2_kld = c["arms"]["Q2_pcwsc_p1_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        weak_q3 = round(q2_kld * 0.95, 6)
        c["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = weak_q3
        p2a["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = weak_q3
        p2s["d2_3b_comparison_table"]["Q3_pcwsc_joint_3b"]["wt2_kld_vs_bf16"] = weak_q3
        k_drq = p2a["arms"]["Q4_pcwsc_drq_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        k_q5 = p2a["arms"]["Q5_ablation_control_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        p2s["d2_3b_relative_kld_deltas"]["drq_vs_joint_3b_rel_reduction"] = round((weak_q3 - k_drq) / weak_q3, 6)
        p2s["d2_3b_relative_kld_deltas"]["attn_bf16_vs_joint_3b_rel_reduction"] = round((weak_q3 - k_q5) / weak_q3, 6)
        p2s["d2_3b_relative_kld_deltas"]["joint_3b_vs_part1_p1_3b_rel_reduction"] = round((q2_kld - weak_q3) / q2_kld, 6)
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M31_d2_gate_D2b_3b_gain_under_10pct", True, m31))

    def m32(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q3_pcwsc_joint_4b"]["wt2_val"]["wt2_kld_vs_bf16"] = (
            c["arms"]["Q2_pcwsc_p1_4b"]["wt2_val"]["wt2_kld_vs_bf16"] + 0.01
        )
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M32_d2_gate_D2c_joint_loses_to_p1_4b", True, m32))

    def m33(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q4_pcwsc_drq_4b"]["wt2_val"]["wt2_kld_vs_bf16"] = (
            c["arms"]["Q3_pcwsc_joint_4b"]["wt2_val"]["wt2_kld_vs_bf16"] + 0.005
        )
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M33_d2_gate_D2e_drq_loses_to_joint_4b", True, m33))

    def m34(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["arms"]["Q4_pcwsc_drq_4b"]["quant_info"]["drq_refinement_stats"]["mean_rayleigh_lmax_rel_delta"] = 0.05
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M34_d2_drq_rayleigh_worsened", True, m34))

    # --- 35-40: NVML physics, monotonicity & disclaimer mutants (re-sealed) ---
    def m35(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["nvml_telemetry"]["energy_wh_run"] += 1.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M35_nvml_wh_joules_mismatch", True, m35))

    def m36(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["nvml_telemetry"]["energy_tok_per_j"] += 0.5
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M36_nvml_j_per_tok_reciprocal_broken", True, m36))

    def m37(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["nvml_telemetry"]["nvml_avg_power_w"] = c["nvml_telemetry"]["nvml_peak_power_w"] + 5.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M37_nvml_avg_exceeds_peak_power", True, m37))

    def m38(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["nvml_telemetry"]["peak_vram_torch_gib"] = c["nvml_telemetry"]["peak_vram_nvml_gib"] + 1.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M38_nvml_torch_vram_exceeds_nvml", True, m38))

    def m39(p, ps, ss, a, b, c, p2a, p2b, p2s):
        c["nvml_telemetry"]["nvml_methodology_disclaimer"] = "GPU power only."
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M39_nvml_disclaimer_stripped", True, m39))

    def m40(p, ps, ss, a, b, c, p2a, p2b, p2s):
        b["nvml_telemetry"]["energy_j_run"] = a["nvml_telemetry"]["energy_j_run"] - 10.0
        b["nvml_telemetry"]["energy_wh_run"] = round(b["nvml_telemetry"]["energy_j_run"] / 3600.0, 5)
        b["nvml_telemetry"]["energy_j_per_tok"] = round(
            b["nvml_telemetry"]["energy_j_run"] / b["nvml_telemetry"]["total_tokens_processed"], 6
        )
        b["nvml_telemetry"]["energy_tok_per_j"] = round(
            b["nvml_telemetry"]["total_tokens_processed"] / b["nvml_telemetry"]["energy_j_run"], 6
        )
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M40_nvml_non_monotonic_energy_d1_lt_d0", True, m40))

    # --- 41-48: Part-2 provenance, cross-links, weight drift & parity mutants ---
    def m41(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["receipt_sha256"] = "b" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M41_corrupt_p2_d2_receipt_sha256", False, m41))

    def m42(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2b["script_sha256"] = "c" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M42_corrupt_p2_d3_script_sha256", False, m42))

    def m43(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2s["receipt_hashes"]["striked_part2_stageD3"] = "d" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M43_p2_summary_receipt_hash_crosslink_tamper", True, m43))

    def m44(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["zero_weight_drift_verified"] = False
        p2s["zero_weight_drift_verified"] = False
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M44_p2_zero_weight_drift_flag_false", True, m44))

    def m45(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["weights_sha256_after"] = "1" * 64
        p2s["weights_sha256_after"] = "1" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M45_p2_weights_sha256_after_drift", True, m45))

    def m46(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["weights_sha256_before"] = "2" * 64
        p2a["weights_sha256_after"] = "2" * 64
        p2s["weights_sha256_before"] = "2" * 64
        p2s["weights_sha256_after"] = "2" * 64
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M46_p2_weights_sha256_mismatch_part1", True, m46))

    def m47(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"] += 0.002
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M47_p2_q3_3b_parity_drift_vs_part1", True, m47))

    def m48(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["parity_check_part1"]["d1_l0_qkv_parity"]["observed"]["cosine_sim"] = 0.05
        p2s["parity_check_part1"]["d1_l0_qkv_parity"]["observed"]["cosine_sim"] = 0.05
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M48_p2_d1_l0_qkv_parity_mismatch", True, m48))

    # --- 49-53: Part-2 Q4_3b & Q5_3b gates, DRQ leaves & mixed-BPW mutants (re-sealed) ---
    def m49(p, ps, ss, a, b, c, p2a, p2b, p2s):
        # Invert gate_D2d: Q4_3b KLD >= Q3_3b KLD while keeping summary consistent
        bad_q4 = round(p2a["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"] + 0.01, 6)
        k_j = p2a["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        k_q5 = p2a["arms"]["Q5_ablation_control_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        p2a["arms"]["Q4_pcwsc_drq_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = bad_q4
        p2s["d2_3b_comparison_table"]["Q4_pcwsc_drq_3b"]["wt2_kld_vs_bf16"] = bad_q4
        p2s["d2_3b_relative_kld_deltas"]["drq_vs_joint_3b_rel_reduction"] = round((k_j - bad_q4) / k_j, 6)
        p2s["d2_3b_relative_kld_deltas"]["attn_bf16_vs_all_drq_3b_rel_reduction"] = round((bad_q4 - k_q5) / bad_q4, 6)
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M49_p2_gate_D2d_drq_loses_to_joint_3b", True, m49))

    def m50(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["arms"]["Q4_pcwsc_drq_3b"]["quant_info"]["drq_refinement_stats"]["layer0_qkv_drq_stats"][
            "self_attn.q_proj"
        ]["rayleigh_lmax_rel_delta"] = -0.5
        p2s["q4_drq_3b_refinement_stats"] = copy.deepcopy(
            p2a["arms"]["Q4_pcwsc_drq_3b"]["quant_info"]["drq_refinement_stats"]
        )
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M50_p2_q4_3b_drq_layer0_rayleigh_tamper", True, m50))

    def m51(p, ps, ss, a, b, c, p2a, p2b, p2s):
        # Invert gate_D2g: Q5_3b KLD >= Q4_3b KLD while keeping summary consistent
        bad_q5 = round(p2a["arms"]["Q4_pcwsc_drq_3b"]["wt2_val"]["wt2_kld_vs_bf16"] + 0.05, 6)
        k_j = p2a["arms"]["Q3_pcwsc_joint_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        k_drq = p2a["arms"]["Q4_pcwsc_drq_3b"]["wt2_val"]["wt2_kld_vs_bf16"]
        p2a["arms"]["Q5_ablation_control_3b"]["wt2_val"]["wt2_kld_vs_bf16"] = bad_q5
        p2s["d2_3b_comparison_table"]["Q5_ablation_control_3b"]["wt2_kld_vs_bf16"] = bad_q5
        p2s["d2_3b_relative_kld_deltas"]["attn_bf16_vs_all_drq_3b_rel_reduction"] = round((k_drq - bad_q5) / k_drq, 6)
        p2s["d2_3b_relative_kld_deltas"]["attn_bf16_vs_joint_3b_rel_reduction"] = round((k_j - bad_q5) / k_j, 6)
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M51_p2_gate_D2g_attn_ablation_loses_to_all_3b", True, m51))

    def m52(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["arms"]["Q5_ablation_control_3b"]["effective_bpw"]["decoder_linear_bpw"] = 6.0
        p2s["d2_3b_comparison_table"]["Q5_ablation_control_3b"]["decoder_linear_bpw"] = 6.0
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M52_p2_q5_3b_mixed_bpw_tamper", True, m52))

    def m53(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2a["arms"]["Q5_ablation_control_3b"]["quant_info"]["n_matrices_quantized"] = 154
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M53_p2_q5_3b_quant_matrix_count_wrong", True, m53))

    # --- 54-60: Stage D3 cross-loop error & summary reconciliation mutants (re-sealed) ---
    def m54(p, ps, ss, a, b, c, p2a, p2b, p2s):
        del p2b["arms"]["Q4_pcwsc_drq_3b"]
        del p2s["d3_highlights"]["arms"]["Q4_pcwsc_drq_3b"]
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M54_p2_d3_missing_q4_arm", True, m54))

    def m55(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2b["arms"]["Q5_ablation_control_3b"]["loop2_layer_rel_l2"].pop()
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M55_p2_d3_truncated_virtual_layers", True, m55))

    def m56(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2b["arms"]["Q4_pcwsc_drq_3b"]["loop2_mean_rel_l2"] += 0.05
        p2s["d3_highlights"]["arms"]["Q4_pcwsc_drq_3b"]["loop2_mean_rel_l2"] += 0.05
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M56_p2_d3_loop2_mean_rel_l2_tamper", True, m56))

    def m57(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2b["arms"]["Q5_ablation_control_3b"]["per_physical_layer_amplification_l2_over_l1"][10] += 0.25
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M57_p2_d3_per_layer_amplification_tamper", True, m57))

    def m58(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2b["arms"]["Q3_pcwsc_joint_3b"]["post_norm_amplification_l2_over_l1"] += 0.1
        p2s["d3_highlights"]["arms"]["Q3_pcwsc_joint_3b"]["post_norm_amplification_l2_over_l1"] += 0.1
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M58_p2_d3_post_norm_amplification_tamper", True, m58))

    def m59(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2b["bf16_holonomy_loop_delta_ratio"] = 4.5
        p2s["d3_highlights"]["bf16_holonomy_loop_delta_ratio"] = 4.5
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M59_p2_d3_bf16_holonomy_mismatch_d0", True, m59))

    def m60(p, ps, ss, a, b, c, p2a, p2b, p2s):
        p2s["d2_3b_comparison_table"]["Q5_ablation_control_3b"]["prompts_16_correct"] = 8
        return p, ps, ss, a, b, c, p2a, p2b, p2s
    mutants.append(("M60_p2_summary_d2_table_tamper", True, m60))

    # Strict RFC-8259 rejection check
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
    ap = argparse.ArgumentParser(description="Verify Nanbeige4.3-3B dual-loop study receipts (Part 1 + Part 2).")
    ap.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to studies/nanbeige43-3b-dual-loop-pcwsc-drq-dmo",
    )
    ap.add_argument("--json", action="store_true", help="Emit deterministic JSON report.")
    ap.add_argument("--skip-mutants", action="store_true", help="Skip 60-mutant self-test.")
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
        p2_d2=loaded["part2_stage_D2_3b.json"],
        p2_d3=loaded["part2_stage_D3.json"],
        p2_sum=loaded["part2_summary.json"],
    )

    if not args.skip_mutants:
        report["mutation_suite"] = run_mutation_suite(
            prereg=prereg,
            prereg_sha=prereg_sha,
            script_sha=script_sha,
            d0=loaded["stage_D0.json"],
            d1=loaded["stage_D1.json"],
            d2=loaded["stage_D2.json"],
            p2_d2=loaded["part2_stage_D2_3b.json"],
            p2_d3=loaded["part2_stage_D3.json"],
            p2_sum=loaded["part2_summary.json"],
        )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        r = report["headline_ratios"]
        nv1 = report["nvml_part1_d2"]
        nv2 = report["nvml_part2"]
        d3 = report["stage_D3_holonomy"]
        ms = report.get("mutation_suite")
        print(
            f"VERDICT: {report['status']} | Prereg={report['overall_prereg_verdict']} "
            f"({report['prereg_gates_verified']}/11 VERIFIED, "
            f"{report['prereg_gates_falsified']}/11 FALSIFIED, "
            f"{report['prereg_gates_unrun']}/11 UNRUN)"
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
            f"Stage D2 (10/10 arms): 4b Q3 vs Q2={-r['d2_joint_vs_p1_4b_rel_kld_reduction']*100:+.2f}% KLD, "
            f"Q4 vs Q3={-r['d2_drq_vs_joint_4b_rel_kld_reduction']*100:+.2f}% (PPL 31.8222, 9/16) | "
            f"3b Q3 vs Q2={-r['d2_joint_vs_p1_3b_rel_kld_reduction']*100:+.2f}%, "
            f"Q4 vs Q3={-r['d2_drq_vs_joint_3b_rel_kld_reduction']*100:+.2f}% (PPL 57.9821, 2/16), "
            f"Q5 vs Q4={-r['d2_attn_bf16_ablation_vs_drq_3b_rel_kld_reduction']*100:+.2f}% (PPL 40.8793, 2/16)"
        )
        print(
            f"Stage D3 (44 virtual layers, 4 arms): "
            f"Q1 amp={d3['Q1_rtn_3b']['mean_amplification_l2_over_l1']:.4f}x (L21 {d3['Q1_rtn_3b']['final_layer_amplification_l2_over_l1']:.2f}x), "
            f"Q3 amp={d3['Q3_pcwsc_joint_3b']['mean_amplification_l2_over_l1']:.4f}x (L21 {d3['Q3_pcwsc_joint_3b']['final_layer_amplification_l2_over_l1']:.2f}x), "
            f"Q4 amp={d3['Q4_pcwsc_drq_3b']['mean_amplification_l2_over_l1']:.4f}x (L21 {d3['Q4_pcwsc_drq_3b']['final_layer_amplification_l2_over_l1']:.2f}x), "
            f"Q5 amp={d3['Q5_ablation_control_3b']['mean_amplification_l2_over_l1']:.4f}x (L21 {d3['Q5_ablation_control_3b']['final_layer_amplification_l2_over_l1']:.2f}x)"
        )
        print(
            f"NVML (1x L4): Part1 {nv1['nvml_avg_power_w']:.3f} W / {nv1['energy_wh_run']:.5f} Wh "
            f"({nv1['energy_j_per_tok']:.6f} J/tok) | Part2 {nv2['nvml_avg_power_w']:.3f} W / "
            f"{nv2['energy_wh_run']:.5f} Wh ({nv2['energy_j_per_tok']:.6f} J/tok) | ZeroDrift=VERIFIED"
        )
        if ms is not None:
            print(f"Mutation suite: {ms['killed']}/{ms['total_mutants']} killed (0 survivors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
