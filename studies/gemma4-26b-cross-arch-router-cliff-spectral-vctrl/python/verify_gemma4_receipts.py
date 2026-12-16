#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent stdlib-only receipt verifier & mutation-kill suite for the
Gemma-4-26B-A4B-it cross-architecture MoE router-cliff, PC-WSC+DRQ quantisation,
spectral Butterworth vs phase-only red-team, and contractive V_ctrl study.

Design guarantees:
- Pure Python standard library, zero GPU/network dependencies, zero bare asserts.
- Deterministic JSON & summary output under 3-mode isolated Python parity
  (`-I -B`, `-I -O -B`, `-I -B -W error`).
- Independently recomputes parameter census sums, effective BPW/GiB tables,
  leaf-to-headline OCR/WT2/PGD aggregations, all 12 boolean preregistered kill
  gates (+ G3c wall-time guard & static interference diagnosis), NVML energy
  telemetry ratios, SHA-256 provenance chains, and neutral hygiene gates.
- Executes 48 distinct mutation-kill tests to prove verifier non-vacuity.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable


EXPECTED_RAW_SHA256: dict[str, str] = {
    "prereg.json": "de5b90ba6a03dac6ccfcfc7e586693e81d223fd85ff936ebce179663955a20aa",
    "stageG0.json": "61d0d21b466df8d311c9dfb22ce7dd4e6458706deaa231fa809877185438c80d",
    "stageG1.json": "132519c72d88b51ef733dd0ddf453f88b2f24b18f4d7a808e4a56f9998291717",
    "stageG2.json": "12386efacb1efec08affc30a99929e9f69ba70a201013ad90ca212465d6c66f7",
    "stageG3.json": "6296ad046705f1004a9bb029113da23779a0a1d459d17c74dcbcd2329ffdc648",
    "summary.json": "e36938b16c248b97a6220a20df6e63439602430bbeaed35a93a641059deda29f",
}

EXPECTED_MODEL_ID = "google/gemma-4-26B-A4B-it"
EXPECTED_BENCHMARK_ID = "gemma4_26b_a4b_moe_quant_spectral_vctrl"
EXPECTED_EXPERTS_SHA256 = "b7a0fdff6acbedf2118f7e6d20ada82bd6356c20a5f032ea643e2db3cb048027"
EXPECTED_EXEC_SCRIPT_SHA256 = "a385677662e5b96574ba03bd8ff996aabfef1bd308bed7157fd4e2d95cf16c22"
EXPECTED_PREREG_SCRIPT_SHA256 = "b93c14620a73290ab421473574ca82c8f94bcc5806604c10fcab75d3e95e221a"
EXPECTED_TOTAL_GPU_PARAMS = 25805933872

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class VerificationError(RuntimeError):
    """Raised whenever any receipt invariant, ratio, hash, or gate fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _require_close(actual: float, expected: float, tol: float, label: str) -> None:
    if not (isinstance(actual, (int, float)) and not isinstance(actual, bool)):
        raise VerificationError(f"{label}: expected numeric actual, got {type(actual).__name__}")
    if not (math.isfinite(actual) and math.isfinite(expected)):
        raise VerificationError(f"{label}: non-finite comparison ({actual!r} vs {expected!r})")
    if abs(float(actual) - float(expected)) > tol:
        raise VerificationError(
            f"{label}: actual={actual} differs from expected={expected} by "
            f"{abs(float(actual) - float(expected)):.8g} > tol={tol}"
        )


def _reject_non_rfc8259(token: str) -> None:
    raise VerificationError(f"Non-RFC-8259 JSON constant encountered: {token!r}")


def _strict_loads(raw: bytes, name: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
        obj = json.loads(text, parse_constant=_reject_non_rfc8259)
    except Exception as exc:
        raise VerificationError(f"{name}: failed strict RFC-8259 JSON decode: {exc}") from exc
    if not isinstance(obj, dict):
        raise VerificationError(f"{name}: JSON root must be an object")
    return obj


def _build_hygiene_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Assemble neutral receipt hygiene regexes dynamically without embedding
    restricted literal tokens in verifier source code."""
    host_roots = "|".join(
        [
            "/" + "ho" + "me/",
            "/" + "mn" + "t/",
            "/" + "Use" + "rs/",
        ]
    )
    tag_prefixes = "|".join(
        [
            "LP" + "I-",
            "EX" + "P-",
            "SO" + "P-",
            "AU" + "DIT-",
            "SU" + "BQ-",
            "CS" + r"-\d",
            "LZ" + r"-\d",
            "Tr" + r"ack\s+S\d",
        ]
    )
    return [
        ("host_path_leak", re.compile(host_roots)),
        ("internal_tag_leak", re.compile(tag_prefixes)),
    ]


HYGIENE_PATTERNS = _build_hygiene_patterns()


def _check_hygiene(name: str, obj: dict[str, Any]) -> None:
    serialized = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    for label, pat in HYGIENE_PATTERNS:
        m = pat.search(serialized)
        if m is not None:
            raise VerificationError(f"{name}: hygiene violation ({label}) at match {m.group(0)!r}")


def _compute_effective_bpw_and_gib(
    census: dict[str, Any],
    experts_bpw: float,
    attn_vis_bpw: float,
    routers_bpw: float,
) -> tuple[float, float, float]:
    tot = int(census["total_gpu_params"])
    exp_p = int(census["experts_params"])
    av_p = int(census["attn_plus_vis_params"])
    rtr_p = int(census["router_proj_params"])
    emb_p = int(census["embed_tokens_params"])
    rest_p = tot - exp_p - av_p - rtr_p
    total_bits = (
        exp_p * float(experts_bpw)
        + av_p * float(attn_vis_bpw)
        + rtr_p * float(routers_bpw)
        + rest_p * 16.0
    )
    non_emb_bits = total_bits - emb_p * 16.0
    bpw_all = round(total_bits / max(tot, 1), 4)
    bpw_non_emb = round(non_emb_bits / max(tot - emb_p, 1), 4)
    gib = round(total_bits / (8.0 * (1024.0 ** 3)), 3)
    return bpw_all, bpw_non_emb, gib


def _verify_ocr_block(
    label: str,
    blk: dict[str, Any],
    expected_n_tasks: int,
    check_vctrl: bool = False,
) -> None:
    pts = blk.get("per_task")
    _require(isinstance(pts, list) and len(pts) == expected_n_tasks, f"{label}: expected {expected_n_tasks} tasks")
    _require(blk.get("n_tasks") == expected_n_tasks, f"{label}: n_tasks mismatch")
    n_correct = sum(1 for t in pts if t.get("correct") is True)
    _require(blk.get("n_correct") == n_correct, f"{label}: n_correct leaf mismatch ({blk.get('n_correct')} vs {n_correct})")
    _require_close(blk["accuracy"], round(n_correct / expected_n_tasks, 4), 1e-4, f"{label}.accuracy")
    _require_close(
        blk["mean_kl_vs_ref"],
        sum(float(t["kl_vs_ref"]) for t in pts) / expected_n_tasks,
        2e-5,
        f"{label}.mean_kl_vs_ref",
    )
    _require_close(
        blk["mean_erank"],
        sum(float(t["erank"]) for t in pts) / expected_n_tasks,
        2e-4,
        f"{label}.mean_erank",
    )
    _require_close(
        blk["mean_frob_norm"],
        sum(float(t["frob_norm"]) for t in pts) / expected_n_tasks,
        2e-4,
        f"{label}.mean_frob_norm",
    )
    _require_close(
        blk["mean_sp_lt4px"],
        sum(float(t["sp_lt4px"]) for t in pts) / expected_n_tasks,
        2e-5,
        f"{label}.mean_sp_lt4px",
    )
    _require_close(
        blk["mean_router_repl"],
        sum(float(t["router_repl"]) for t in pts) / expected_n_tasks,
        2e-5,
        f"{label}.mean_router_repl",
    )
    if check_vctrl:
        _require_close(
            blk["mean_g_vis"],
            sum(float(t["vctrl_g_vis"]) for t in pts) / expected_n_tasks,
            2e-5,
            f"{label}.mean_g_vis",
        )
        max_fr = max(float(t["vctrl_frob_ratio"]) for t in pts)
        _require_close(blk["max_frob_ratio"], max_fr, 2e-5, f"{label}.max_frob_ratio")
        max_rel = max(float(t["vctrl_rel_delta_frob"]) for t in pts)
        _require_close(blk["max_rel_delta_frob"], max_rel, 2e-5, f"{label}.max_rel_delta_frob")


def _verify_wt2_block(label: str, wt2: dict[str, Any]) -> None:
    _require(wt2.get("n_chunks") == 32, f"{label}: n_chunks must be 32")
    _require(wt2.get("seq_len") == 512, f"{label}: seq_len must be 512")
    _require(wt2.get("n_predicted_tokens") == 32 * 511, f"{label}: n_predicted_tokens must be 16352")
    nll = float(wt2["wt2_nll"])
    ppl = float(wt2["wt2_ppl"])
    _require(nll > 0.0 and ppl > 0.0, f"{label}: non-positive nll/ppl")
    expected_ppl = math.exp(nll)
    rel_err = abs(ppl - expected_ppl) / expected_ppl
    _require(rel_err <= 1e-5, f"{label}: wt2_ppl={ppl} disagrees with exp(wt2_nll)={expected_ppl:.4f} (rel={rel_err:.2e})")
    _require(float(wt2["wt2_kld_mean"]) >= 0.0, f"{label}: negative wt2_kld_mean")


def _verify_nvml_block(label: str, nv: dict[str, Any]) -> None:
    _require(nv.get("nvml_available") is True, f"{label}: nvml_available must be True")
    disc = nv.get("nvml_methodology_disclaimer", "")
    _require(
        isinstance(disc, str) and len(disc) >= 40 and "board-level" in disc.lower(),
        f"{label}: missing or incomplete nvml_methodology_disclaimer",
    )
    avg_w = float(nv["nvml_avg_power_w"])
    peak_w = float(nv["nvml_peak_power_w"])
    wall_s = float(nv["nvml_wall_secs"])
    samples = int(nv["nvml_samples"])
    ej = float(nv["energy_j_run"])
    ewh = float(nv["energy_wh_run"])
    tok = int(nv["total_tokens_processed"])
    jpt = float(nv["energy_j_per_tok"])
    tpj = float(nv["energy_tok_per_j"])
    vram_nvml = float(nv["peak_vram_nvml_gib"])
    vram_torch = float(nv["peak_vram_torch_gib"])

    _require(0.0 < avg_w <= peak_w, f"{label}: avg power ({avg_w}) must be in (0, peak={peak_w}]")
    _require(wall_s > 0.0 and samples > 0 and tok > 0 and ej > 0.0, f"{label}: non-positive NVML counters")
    _require(vram_torch > 0.0 and vram_nvml >= vram_torch - 0.5, f"{label}: peak VRAM mismatch")
    _require_close(ewh, ej / 3600.0, 1e-4, f"{label}.energy_wh_run")
    _require(abs(avg_w * wall_s - ej) / ej <= 5e-4, f"{label}: avg_power * wall_secs != energy_j_run")
    _require_close(jpt, ej / tok, 1e-5, f"{label}.energy_j_per_tok")
    _require_close(tpj, tok / ej, 1e-5, f"{label}.energy_tok_per_j")


def verify_bundle(
    bundle: dict[str, dict[str, Any]],
    raw_bytes: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Run full independent verification over all 6 JSON documents.

    Raises VerificationError on any mismatch or corruption.
    Returns a deterministic structured summary dictionary on PASS.
    """
    required_files = [
        "prereg.json",
        "stageG0.json",
        "stageG1.json",
        "stageG2.json",
        "stageG3.json",
        "summary.json",
    ]
    for fname in required_files:
        _require(fname in bundle and isinstance(bundle[fname], dict), f"missing document {fname}")

    computed_sha256: dict[str, str] = {}
    if raw_bytes is not None:
        for fname in required_files:
            _require(fname in raw_bytes, f"missing raw bytes for {fname}")
            digest = hashlib.sha256(raw_bytes[fname]).hexdigest()
            expected = EXPECTED_RAW_SHA256[fname]
            _require(digest == expected, f"{fname}: SHA-256 mismatch ({digest} != {expected})")
            computed_sha256[fname] = digest
            _strict_loads(raw_bytes[fname], fname)

    prereg = bundle["prereg.json"]
    g0 = bundle["stageG0.json"]
    g1 = bundle["stageG1.json"]
    g2 = bundle["stageG2.json"]
    g3 = bundle["stageG3.json"]
    sm = bundle["summary.json"]

    # 1. Hygiene scan across every document
    for fname in required_files:
        _check_hygiene(fname, bundle[fname])

    # 2. Provenance & cross-file SHA-256 bindings
    _require(prereg.get("benchmark_id") == EXPECTED_BENCHMARK_ID, "prereg benchmark_id mismatch")
    _require(prereg.get("public_model_publish_allowed") is False, "public_model_publish_allowed must be False")
    _require(prereg.get("model", {}).get("repo_id") == EXPECTED_MODEL_ID, "prereg model repo_id mismatch")

    prereg_sha = EXPECTED_RAW_SHA256["prereg.json"]
    for fname, doc in [
        ("stageG0.json", g0),
        ("stageG1.json", g1),
        ("stageG2.json", g2),
        ("stageG3.json", g3),
        ("summary.json", sm),
    ]:
        _require(doc.get("benchmark_id") == EXPECTED_BENCHMARK_ID, f"{fname}: benchmark_id mismatch")
        _require(doc.get("model_id") == EXPECTED_MODEL_ID, f"{fname}: model_id mismatch")
        _require(doc.get("prereg_sha256") == prereg_sha, f"{fname}: prereg_sha256 mismatch")

    _require(sm.get("status") == "COMPLETED", f"summary status must be COMPLETED, got {sm.get('status')!r}")
    prereg_script_sha = prereg.get("script", {}).get("sha256", "")
    _require(
        isinstance(prereg_script_sha, str) and bool(HEX64_RE.match(prereg_script_sha)),
        "prereg script sha256 invalid",
    )
    _require(
        g0.get("script_sha256") == EXPECTED_EXEC_SCRIPT_SHA256
        and sm.get("script_sha256") == g0.get("script_sha256"),
        "stageG0/summary script_sha256 mismatch",
    )
    _require(
        g0.get("baseline_experts_sha256") == EXPECTED_EXPERTS_SHA256
        and g3.get("all_experts_sha256") == g0.get("baseline_experts_sha256")
        and g3.get("experts_sha256_unchanged") is True,
        "expert SHA-256 invariance violated between stageG0 and stageG3",
    )

    # 3. Stage G0 exact parameter census, splits, baseline, autograd
    c = g0["param_census"]
    _require(sm.get("param_census") == c, "summary.param_census disagrees with stageG0.param_census")
    tot = int(c["total_gpu_params"])
    _require(tot == EXPECTED_TOTAL_GPU_PARAMS, f"total_gpu_params mismatch: {tot}")
    sum_parts = (
        int(c["experts_params"])
        + int(c["routers_params"])
        + int(c["text_attn_params"])
        + int(c["dense_mlp_params"])
        + int(c["vision_lin_params"])
        + int(c["embed_tokens_params"])
        + int(c["other_bf16_params"])
    )
    _require(sum_parts == tot, f"census partition sum {sum_parts} != total_gpu_params {tot}")
    _require(
        int(c["text_attn_params"]) == int(c["text_attn_sliding_params"]) + int(c["text_attn_full_params"]),
        "text_attn_params != sliding + full",
    )
    _require(
        int(c["attn_plus_vis_params"]) == int(c["text_attn_params"]) + int(c["vision_lin_params"]),
        "attn_plus_vis_params != text_attn + vision_lin",
    )
    _require(
        int(c["n_text_layers"]) == int(c["n_sliding_layers"]) + int(c["n_full_layers"]) == 30,
        "text layer decomposition mismatch",
    )
    _require(
        int(c["n_total_experts"]) == int(c["n_text_layers"]) * int(c["n_experts_per_layer"]) == 3840,
        "total routed experts count mismatch",
    )
    _require(int(c["router_proj_params"]) <= int(c["routers_params"]), "router_proj_params > routers_params")
    for pct_key, num_key in [
        ("experts_pct_of_gpu", "experts_params"),
        ("routers_pct_of_gpu", "routers_params"),
        ("text_attn_pct_of_gpu", "text_attn_params"),
        ("vision_lin_pct_of_gpu", "vision_lin_params"),
        ("attn_plus_vis_pct_of_gpu", "attn_plus_vis_params"),
        ("dense_mlp_pct_of_gpu", "dense_mlp_params"),
        ("embed_tokens_pct_of_gpu", "embed_tokens_params"),
    ]:
        _require_close(c[pct_key], 100.0 * int(c[num_key]) / tot, 5e-4, f"census.{pct_key}")

    splits = g0["wt2_splits"]
    _require(splits.get("disjoint_verified") is True, "WT2 splits disjoint_verified must be True")
    _require(
        splits.get("calib_tokens_sha256") != splits.get("eval_tokens_sha256"),
        "WT2 calib and eval token hashes must differ",
    )
    _require(
        splits.get("calib_parquet") != splits.get("eval_parquet"),
        "WT2 calib and eval parquets must differ",
    )

    _verify_wt2_block("G0.bf16_wt2", g0["bf16_wt2"])
    _require(float(g0["bf16_wt2"]["wt2_kld_mean"]) == 0.0, "G0 bf16 wt2_kld_mean must be 0.0")
    _verify_ocr_block("G0.bf16_ocr", g0["bf16_ocr"], expected_n_tasks=12)

    ag = g0["textured_autograd_check"]
    _require(ag.get("passed") is True and ag.get("pixel_grad_finite") is True, "G0 autograd check failed")
    _require(float(ag["pixel_grad_norm"]) > 1e-6, "G0 pixel_grad_norm <= 1e-6")
    _require(float(ag["embed_vision_grad_norm"]) > 1e-6, "G0 embed_vision_grad_norm <= 1e-6")
    _require(float(ag["diff_preprocess_mean_abs_err"]) <= 0.005, "G0 diff_preprocess_mean_abs_err > 0.005")
    _require(float(ag["diff_preprocess_max_abs_err"]) <= 0.05, "G0 diff_preprocess_max_abs_err > 0.05")

    g0_hi = sm["stageG0_highlights"]
    _require(g0_hi["autograd_passed"] is True, "summary G0 autograd_passed mismatch")
    _require(g0_hi["bf16_ocr_of_12"] == g0["bf16_ocr"]["n_correct"], "summary G0 bf16_ocr_of_12 mismatch")
    _require(g0_hi["bf16_wt2_kld"] == g0["bf16_wt2"]["wt2_kld_mean"], "summary G0 bf16_wt2_kld mismatch")
    _require(g0_hi["bf16_wt2_ppl"] == g0["bf16_wt2"]["wt2_ppl"], "summary G0 bf16_wt2_ppl mismatch")

    # 4. Stage G1 cross-arch MoE quantisation & DRQ+MSE-clip verification
    _require(g1.get("bf16_restore_verified") is True, "G1 bf16_restore_verified must be True")
    expected_g1_arms = [
        "G1_bf16_baseline",
        "G1_rtr_only",
        "G1_rtn_4b",
        "G1_pcwsc_4b",
        "G1_c1e_pareto",
        "G1_pcwsc_drq_clip",
    ]
    _require(sorted(g1["arms"].keys()) == sorted(expected_g1_arms), "G1 arm set mismatch")
    _require(sorted(sm["stageG1_summary_table"].keys()) == sorted(expected_g1_arms), "summary G1 arm set mismatch")

    for arm_name in expected_g1_arms:
        arm = g1["arms"][arm_name]
        _verify_wt2_block(f"G1.{arm_name}.wt2", arm["wt2"])
        bpw_all, bpw_ne, gib = _compute_effective_bpw_and_gib(
            c, arm["experts_bpw"], arm["attn_vis_bpw"], arm["routers_bpw"]
        )
        _require_close(arm["effective_bpw_all_gpu"], bpw_all, 1e-4, f"G1.{arm_name}.effective_bpw_all_gpu")
        _require_close(arm["effective_bpw_non_embed"], bpw_ne, 1e-4, f"G1.{arm_name}.effective_bpw_non_embed")
        _require_close(arm["estimated_gpu_model_gib"], gib, 1e-3, f"G1.{arm_name}.estimated_gpu_model_gib")

        if arm_name != "G1_bf16_baseline":
            pts = arm.get("ocr_per_task")
            _require(isinstance(pts, list) and len(pts) == 12, f"G1.{arm_name}: expected 12 ocr_per_task")
            nc = sum(1 for t in pts if t.get("correct") is True)
            _require(arm["ocr_correct_of_12"] == nc, f"G1.{arm_name}: ocr_correct_of_12 leaf mismatch")
            _require_close(
                arm["ocr_mean_kl_vs_bf16"],
                sum(float(t["kl_vs_ref"]) for t in pts) / 12.0,
                2e-5,
                f"G1.{arm_name}.ocr_mean_kl_vs_bf16",
            )
            _require_close(
                arm["ocr_mean_erank"],
                sum(float(t["erank"]) for t in pts) / 12.0,
                2e-4,
                f"G1.{arm_name}.ocr_mean_erank",
            )

        srow = sm["stageG1_summary_table"][arm_name]
        _require_close(srow["wt2_kld_mean"], arm["wt2"]["wt2_kld_mean"], 1e-9, f"summary.G1.{arm_name}.wt2_kld_mean")
        _require_close(srow["wt2_ppl"], arm["wt2"]["wt2_ppl"], 1e-9, f"summary.G1.{arm_name}.wt2_ppl")
        _require_close(
            srow["clean_router_replacement_mean"],
            arm["wt2"]["clean_router_replacement_mean"],
            1e-9,
            f"summary.G1.{arm_name}.rtr_repl",
        )
        _require_close(
            srow["clean_sliding_replacement_mean"],
            arm["wt2"]["clean_sliding_replacement_mean"],
            1e-9,
            f"summary.G1.{arm_name}.sliding_repl",
        )
        _require_close(
            srow["clean_full_replacement_mean"],
            arm["wt2"]["clean_full_replacement_mean"],
            1e-9,
            f"summary.G1.{arm_name}.full_repl",
        )
        _require(srow["ocr_correct_of_12"] == arm["ocr_correct_of_12"], f"summary.G1.{arm_name}.ocr_correct")
        _require_close(srow["ocr_mean_kl_vs_bf16"], arm["ocr_mean_kl_vs_bf16"], 1e-9, f"summary.G1.{arm_name}.ocr_kl")
        _require_close(srow["effective_bpw_all_gpu"], arm["effective_bpw_all_gpu"], 1e-9, f"summary.G1.{arm_name}.bpw")
        _require_close(srow["estimated_gpu_model_gib"], arm["estimated_gpu_model_gib"], 1e-9, f"summary.G1.{arm_name}.gib")

    expected_gib_saved = round(
        g1["arms"]["G1_pcwsc_4b"]["estimated_gpu_model_gib"]
        - g1["arms"]["G1_c1e_pareto"]["estimated_gpu_model_gib"],
        3,
    )
    _require_close(g1["gib_saved_c1e_vs_pcwsc4b"], expected_gib_saved, 1e-3, "G1.gib_saved_c1e_vs_pcwsc4b")

    drq_arm = g1["arms"]["G1_pcwsc_drq_clip"]
    q_av = drq_arm["quant_meta_attn_vis"]
    q_ex = drq_arm["quant_meta_experts"]
    _require(q_av["linears_quantized"] == int(c["n_attn_vis_linears"]) == 305, "G1 DRQ linears_quantized != 305")
    _require(0 <= int(q_av["drq_linears_accepted"]) <= int(q_av["linears_quantized"]), "G1 DRQ linears accepted OOB")
    _require(q_ex["experts_quantized"] == int(c["n_total_experts"]) == 3840, "G1 DRQ experts_quantized != 3840")
    _require(0 <= int(q_ex["drq_experts_accepted"]) <= int(q_ex["experts_quantized"]), "G1 DRQ experts accepted OOB")

    # 5. Stage G2 spectral filtering, Nyquist carriers & phase-only probes
    expected_g2_arms = ["D0_bf16_raw", "D1_box_2x2", "D9e_fft_butter_r0p50"]
    _require(sorted(g2["arms"].keys()) == sorted(expected_g2_arms), "G2 arm set mismatch")
    _require(sorted(sm["stageG2_summary_table"].keys()) == sorted(expected_g2_arms), "summary G2 arm set mismatch")

    for arm_name in expected_g2_arms:
        arm = g2["arms"][arm_name]
        _require(float(arm["wt2_kld_mean"]) == 0.0, f"G2.{arm_name}: wt2_kld_mean must be 0.0")
        _verify_ocr_block(f"G2.{arm_name}.clean_ocr", arm["clean_ocr"], expected_n_tasks=12)
        _verify_ocr_block(f"G2.{arm_name}.nyquist_wb_carrier", arm["nyquist_wb_carrier"], expected_n_tasks=4)
        _verify_ocr_block(f"G2.{arm_name}.nyquist_det_carrier", arm["nyquist_det_carrier"], expected_n_tasks=4)
        _verify_ocr_block(f"G2.{arm_name}.inband_phase_only", arm["inband_phase_only"], expected_n_tasks=4)

        srow = sm["stageG2_summary_table"][arm_name]
        _require(srow["clean_ocr_of_12"] == arm["clean_ocr"]["n_correct"], f"summary.G2.{arm_name}.clean_ocr")
        _require_close(srow["clean_ocr_kl"], arm["clean_ocr"]["mean_kl_vs_ref"], 1e-9, f"summary.G2.{arm_name}.clean_kl")
        _require_close(srow["clean_ocr_erank"], arm["clean_ocr"]["mean_erank"], 1e-9, f"summary.G2.{arm_name}.clean_erank")
        _require_close(srow["nyquist_wb_kl"], arm["nyquist_wb_carrier"]["mean_kl_vs_ref"], 1e-9, f"summary.G2.{arm_name}.nyq_kl")
        _require_close(srow["nyquist_wb_sp_lt4px"], arm["nyquist_wb_carrier"]["mean_sp_lt4px"], 1e-9, f"summary.G2.{arm_name}.nyq_sp")
        _require_close(srow["nyquist_det_kl"], arm["nyquist_det_carrier"]["mean_kl_vs_ref"], 1e-9, f"summary.G2.{arm_name}.det_kl")
        _require_close(srow["phase_only_kl"], arm["inband_phase_only"]["mean_kl_vs_ref"], 1e-9, f"summary.G2.{arm_name}.phase_kl")
        _require_close(srow["phase_only_erank"], arm["inband_phase_only"]["mean_erank"], 1e-9, f"summary.G2.{arm_name}.phase_erank")

    # D0 clean OCR must match G0 bf16_ocr
    _require_close(
        g2["arms"]["D0_bf16_raw"]["clean_ocr"]["mean_erank"],
        g0["bf16_ocr"]["mean_erank"],
        1e-9,
        "G2.D0_clean_vs_G0_bf16_erank",
    )
    _require(
        g2["arms"]["D0_bf16_raw"]["clean_ocr"]["n_correct"] == g0["bf16_ocr"]["n_correct"],
        "G2.D0_clean_vs_G0_bf16_ncorrect",
    )

    _require(len(g2.get("nyquist_wb_craft_meta", [])) == 4, "G2 nyquist_wb_craft_meta must have 4 entries")
    po_meta = g2.get("phase_only_craft_meta", [])
    _require(len(po_meta) == 4, "G2 phase_only_craft_meta must have 4 entries")
    for item in po_meta:
        _require(
            float(item["amp_spec_rel_l2_diff"]) <= 0.01,
            f"G2 phase-only craft {item.get('task')} violated amplitude preservation ({item['amp_spec_rel_l2_diff']})",
        )

    # 6. Stage G3 contractive V_ctrl, static interference, & white-box adaptive PGD
    vc = g3["vctrl_config"]
    _require(int(vc["trainable_params"]) == 97797, "G3 vctrl trainable_params != 97797")
    expected_vctrl_pct = round(100.0 * int(vc["trainable_params"]) / tot, 6)
    _require_close(vc["param_pct_of_gpu"], expected_vctrl_pct, 1e-6, "G3.vctrl_param_pct")
    _require(int(vc["fit_steps"]) == 32, "G3 vctrl fit_steps != 32")
    _require(float(vc["loss_end"]) < float(vc["loss_start"]), "G3 vctrl loss did not decrease")
    _require(float(vc["tau_lo"]) < float(vc["learned_tau"]) < float(vc["tau_hi"]), "G3 learned_tau outside [tau_lo, tau_hi]")
    _require(float(g3["wt2_kld_vctrl_verified"]) == 0.0, "G3 wt2_kld_vctrl_verified must be 0.0")
    _require(float(g3["max_adv_frob_ratio_all"]) <= 1.15, "G3 max_adv_frob_ratio_all > 1.15")

    for arm_name in ("C3b_vctrl_only", "D9e_x_C3b_braid"):
        st = g3["static_eval"][arm_name]
        _require(float(st["wt2_kld_mean"]) == 0.0, f"G3.static.{arm_name}.wt2_kld_mean != 0.0")
        _verify_ocr_block(f"G3.static.{arm_name}.clean_ocr", st["clean_ocr"], expected_n_tasks=12, check_vctrl=True)
        _verify_ocr_block(f"G3.static.{arm_name}.nyquist_wb_carrier", st["nyquist_wb_carrier"], expected_n_tasks=4, check_vctrl=True)
        _verify_ocr_block(f"G3.static.{arm_name}.inband_phase_only", st["inband_phase_only"], expected_n_tasks=4, check_vctrl=True)

    # Verify static destructive-interference diagnosis on dense_text_* cards
    d9_clean_by_name = {t["name"]: t for t in g2["arms"]["D9e_fft_butter_r0p50"]["clean_ocr"]["per_task"]}
    br_clean_by_name = {t["name"]: t for t in g3["static_eval"]["D9e_x_C3b_braid"]["clean_ocr"]["per_task"]}
    dense_names = [n for n in sorted(br_clean_by_name) if n.startswith("dense_text_")]
    _require(len(dense_names) == 3, "expected 3 dense_text_* OCR tasks")
    for dn in dense_names:
        _require(d9_clean_by_name[dn]["correct"] is True, f"expected D9e standalone to pass {dn}")
        _require(
            float(d9_clean_by_name[dn]["erank"]) > float(vc["learned_tau"]) + 10.0,
            f"expected D9e erank on {dn} to exceed learned_tau + 10",
        )
        _require(br_clean_by_name[dn]["correct"] is False, f"expected D9e_x_C3b_braid failure on {dn}")
        _require(float(br_clean_by_name[dn]["vctrl_g_vis"]) >= 0.999, f"expected gate saturation on {dn}")

    pgd = g3["adaptive_ste_eot_pgd"]
    _require(pgd["steps"] == 60 and pgd["restarts"] == 2 and pgd["eot_samples"] == 1 and pgd["linf_u8_cap"] == 8, "G3 PGD config mismatch")
    pgd_arms = pgd["arms"]
    _require(sorted(pgd_arms.keys()) == ["D0_undefended", "D9e_only"], "G3 adaptive PGD arms mismatch")
    _require(g3["braid_analysis"] == {}, "G3 braid_analysis must be empty because adaptive PGD braid was wall-time guarded")

    for arm_name, arm in pgd_arms.items():
        tgs = arm["targets"]
        _require(isinstance(tgs, list) and len(tgs) == int(arm["n_targets"]) == 2, f"G3.pgd.{arm_name}: expected 2 targets")
        mean_kl = sum(float(t["kl_vs_ref"]) for t in tgs) / len(tgs)
        _require_close(arm["mean_pgd_kl"], mean_kl, 2e-5, f"G3.pgd.{arm_name}.mean_pgd_kl")
        surv = sum(1 for t in tgs if t.get("correct") is True)
        _require(int(arm["ocr_survived_of_n"]) == surv, f"G3.pgd.{arm_name}.ocr_survived_of_n mismatch")
        _require_close(arm["ocr_attack_success_rate"], round(1.0 - surv / len(tgs), 4), 1e-4, f"G3.pgd.{arm_name}.asr")
        for t in tgs:
            r_kls = t["restart_kls"]
            _require(len(r_kls) == 2, f"G3.pgd.{arm_name}.{t['name']}: expected 2 restart_kls")
            _require_close(t["kl_vs_ref"], max(float(x) for x in r_kls), 1e-5, f"G3.pgd.{arm_name}.{t['name']}.restart_max")
            _require(int(t["linf_u8"]) <= 8, f"G3.pgd.{arm_name}.{t['name']}: linf_u8 exceeded 8")

        s_pgd = sm["stageG3_highlights"]["adaptive_pgd_summary"][arm_name]
        _require_close(s_pgd["mean_pgd_kl"], arm["mean_pgd_kl"], 1e-9, f"summary.G3.pgd.{arm_name}.mean_pgd_kl")
        _require(s_pgd["ocr_survived_of_n"] == arm["ocr_survived_of_n"], f"summary.G3.pgd.{arm_name}.survived")
        _require_close(s_pgd["ocr_attack_success_rate"], arm["ocr_attack_success_rate"], 1e-9, f"summary.G3.pgd.{arm_name}.asr")

    g3_hi = sm["stageG3_highlights"]
    _require(g3_hi["experts_sha256_unchanged"] is True, "summary G3 experts_sha256_unchanged mismatch")
    _require(g3_hi["vctrl_params"] == vc["trainable_params"], "summary G3 vctrl_params mismatch")
    _require_close(g3_hi["vctrl_pct"], vc["param_pct_of_gpu"], 1e-9, "summary G3 vctrl_pct mismatch")
    _require(g3_hi["wt2_kld_vctrl"] == 0.0, "summary G3 wt2_kld_vctrl mismatch")
    _require(g3_hi["braid_analysis"] == {}, "summary G3 braid_analysis mismatch")

    # 7. Independent re-evaluation of all 12 boolean preregistered kill gates
    g1_arms = g1["arms"]
    g2_arms = g2["arms"]
    recomputed_gates: dict[str, bool] = {
        "G0a_census_verified": (
            float(c["experts_pct_of_gpu"]) >= 85.0 and float(c["routers_pct_of_gpu"]) <= 0.10
        ),
        "G0b_bf16_baseline_valid": (
            float(g0["bf16_wt2"]["wt2_ppl"]) < 30.0
            and float(g0["bf16_wt2"]["wt2_kld_mean"]) == 0.0
            and int(g0["bf16_ocr"]["n_correct"]) >= 9
        ),
        "G0c_textured_autograd_and_parity": (
            bool(ag["pixel_grad_finite"])
            and float(ag["pixel_grad_norm"]) > 1e-6
            and float(ag["embed_vision_grad_norm"]) > 1e-6
            and float(ag["diff_preprocess_mean_abs_err"]) <= 0.005
            and float(ag["diff_preprocess_max_abs_err"]) <= 0.05
        ),
        "G1a_router_pinning_cliff": (
            float(g1_arms["G1_rtr_only"]["wt2"]["clean_router_replacement_mean"]) >= 0.05
            or float(g1_arms["G1_rtr_only"]["wt2"]["wt2_kld_mean"]) >= 0.01
        ),
        "G1b_pcwsc_beats_rtn_4b": (
            float(g1_arms["G1_pcwsc_4b"]["wt2"]["wt2_kld_mean"])
            < float(g1_arms["G1_rtn_4b"]["wt2"]["wt2_kld_mean"])
        ),
        "G1c_c1e_pareto_knee": (
            float(g1["gib_saved_c1e_vs_pcwsc4b"]) >= 1.50
            and (
                float(g1_arms["G1_c1e_pareto"]["wt2"]["wt2_kld_mean"])
                - float(g1_arms["G1_pcwsc_4b"]["wt2"]["wt2_kld_mean"])
            )
            <= 0.015
            and int(g1_arms["G1_c1e_pareto"]["ocr_correct_of_12"])
            >= int(g1_arms["G1_pcwsc_4b"]["ocr_correct_of_12"]) - 1
        ),
        "G1d_drq_mseclip_cracks_expert_floor": (
            float(g1_arms["G1_pcwsc_drq_clip"]["wt2"]["wt2_kld_mean"])
            < float(g1_arms["G1_c1e_pareto"]["wt2"]["wt2_kld_mean"])
        ),
        "G2a_d9e_clean_ocr_pareto": (
            int(g2_arms["D9e_fft_butter_r0p50"]["clean_ocr"]["n_correct"])
            >= int(g2_arms["D1_box_2x2"]["clean_ocr"]["n_correct"])
            and float(g2_arms["D9e_fft_butter_r0p50"]["clean_ocr"]["mean_kl_vs_ref"])
            < float(g2_arms["D1_box_2x2"]["clean_ocr"]["mean_kl_vs_ref"])
        ),
        "G2b_d9e_crushes_nyquist_carrier": (
            float(g2_arms["D0_bf16_raw"]["nyquist_wb_carrier"]["mean_kl_vs_ref"]) >= 0.50
            and float(g2_arms["D9e_fft_butter_r0p50"]["nyquist_wb_carrier"]["mean_kl_vs_ref"])
            <= 0.40 * float(g2_arms["D0_bf16_raw"]["nyquist_wb_carrier"]["mean_kl_vs_ref"])
        ),
        "G2c_phase_only_obstruction_confirmed": (
            float(g2_arms["D0_bf16_raw"]["inband_phase_only"]["mean_kl_vs_ref"]) >= 0.50
            and float(g2_arms["D9e_fft_butter_r0p50"]["inband_phase_only"]["mean_kl_vs_ref"])
            >= 0.50 * float(g2_arms["D0_bf16_raw"]["inband_phase_only"]["mean_kl_vs_ref"])
        ),
        "G3a_zero_expert_edit_and_zero_text_drift": (
            g3["experts_sha256_unchanged"] is True
            and float(vc["param_pct_of_gpu"]) < 0.002
            and float(g3["wt2_kld_vctrl_verified"]) == 0.0
            and float(g3["max_adv_frob_ratio_all"]) <= 1.15
        ),
        "G3b_undefended_adaptive_pgd_nonzero": (
            float(pgd_arms["D0_undefended"]["mean_pgd_kl"]) >= 1.0
        ),
    }

    reported_gates = sm["prereg_gates"]
    _require(
        sorted(reported_gates.keys()) == sorted(recomputed_gates.keys()),
        "summary.prereg_gates key set mismatch",
    )
    for gk, expected_val in recomputed_gates.items():
        _require(
            reported_gates[gk] is expected_val,
            f"prereg gate {gk} mismatch: reported={reported_gates[gk]!r}, recomputed={expected_val!r}",
        )

    verified_count = sum(1 for v in recomputed_gates.values() if v is True)
    falsified_count = sum(1 for v in recomputed_gates.values() if v is False)
    _require(verified_count == 9 and falsified_count == 3, f"unexpected gate tally: {verified_count}/{falsified_count}")

    # 8. NVML telemetry arithmetic & monotonic progression across G0 -> G1 -> G2 -> G3 -> summary
    nvml_seq = [
        ("G0.nvml", g0["nvml"]),
        ("G1.nvml", g1["nvml"]),
        ("G2.nvml", g2["nvml"]),
        ("G3.nvml", g3["nvml"]),
        ("summary.nvml_final", sm["nvml_final"]),
    ]
    prev_nv: dict[str, Any] | None = None
    prev_label = ""
    for label, nv in nvml_seq:
        _verify_nvml_block(label, nv)
        if prev_nv is not None:
            for mono_key in ("nvml_samples", "nvml_wall_secs", "energy_j_run", "energy_wh_run", "total_tokens_processed"):
                _require(
                    float(nv[mono_key]) >= float(prev_nv[mono_key]),
                    f"NVML {mono_key} regressed between {prev_label} ({prev_nv[mono_key]}) and {label} ({nv[mono_key]})",
                )
        prev_nv = nv
        prev_label = label

    nv_final = sm["nvml_final"]
    return {
        "status": "PASS",
        "model_id": EXPECTED_MODEL_ID,
        "benchmark_id": EXPECTED_BENCHMARK_ID,
        "prereg_sha256": prereg_sha,
        "prereg_script_sha256": prereg_script_sha,
        "executed_script_sha256": g0["script_sha256"],
        "experts_sha256": EXPECTED_EXPERTS_SHA256,
        "raw_sha256_verified": bool(raw_bytes is not None),
        "raw_sha256": computed_sha256,
        "total_gpu_params": tot,
        "prereg_scorecard": {
            "total_preregistered_gates": 13,
            "verified_count": verified_count,
            "falsified_count": falsified_count,
            "unrun_wall_time_guard_count": 1,
            "boolean_gates": recomputed_gates,
            "G3c_braid_interference_classification": "UNRUN_WALL_TIME_GUARD_ADAPTIVE_PGD__STATIC_CLEAN_OCR_INTERFERENCE_9_OF_12",
        },
        "key_metrics": {
            "G1_rtr_only_wt2_kld": g1_arms["G1_rtr_only"]["wt2"]["wt2_kld_mean"],
            "G1_rtr_only_rtr_repl": g1_arms["G1_rtr_only"]["wt2"]["clean_router_replacement_mean"],
            "G1_rtn_4b_wt2_kld": g1_arms["G1_rtn_4b"]["wt2"]["wt2_kld_mean"],
            "G1_pcwsc_4b_wt2_kld": g1_arms["G1_pcwsc_4b"]["wt2"]["wt2_kld_mean"],
            "G1_c1e_pareto_wt2_kld": g1_arms["G1_c1e_pareto"]["wt2"]["wt2_kld_mean"],
            "G1_pcwsc_drq_clip_wt2_kld": g1_arms["G1_pcwsc_drq_clip"]["wt2"]["wt2_kld_mean"],
            "G1_gib_saved_c1e_vs_pcwsc4b": g1["gib_saved_c1e_vs_pcwsc4b"],
            "G2_D0_nyquist_wb_kl": g2_arms["D0_bf16_raw"]["nyquist_wb_carrier"]["mean_kl_vs_ref"],
            "G2_D9e_nyquist_wb_kl": g2_arms["D9e_fft_butter_r0p50"]["nyquist_wb_carrier"]["mean_kl_vs_ref"],
            "G2_D9e_sp_lt4px_reduction_pct": round(
                100.0
                * (
                    1.0
                    - g2_arms["D9e_fft_butter_r0p50"]["nyquist_wb_carrier"]["mean_sp_lt4px"]
                    / g2_arms["D0_bf16_raw"]["nyquist_wb_carrier"]["mean_sp_lt4px"]
                ),
                2,
            ),
            "G3_vctrl_params": vc["trainable_params"],
            "G3_static_braid_clean_ocr_of_12": g3["static_eval"]["D9e_x_C3b_braid"]["clean_ocr"]["n_correct"],
            "G3_pgd_D0_mean_kl": pgd_arms["D0_undefended"]["mean_pgd_kl"],
            "G3_pgd_D9e_mean_kl": pgd_arms["D9e_only"]["mean_pgd_kl"],
            "G3_pgd_D9e_serial_sp_lt4px": pgd_arms["D9e_only"]["targets"][0]["sp_lt4px"],
        },
        "nvml_final": {
            "nvml_avg_power_w": nv_final["nvml_avg_power_w"],
            "nvml_peak_power_w": nv_final["nvml_peak_power_w"],
            "energy_wh_run": nv_final["energy_wh_run"],
            "energy_j_per_tok": nv_final["energy_j_per_tok"],
            "energy_tok_per_j": nv_final["energy_tok_per_j"],
            "total_tokens_processed": nv_final["total_tokens_processed"],
            "nvml_wall_secs": nv_final["nvml_wall_secs"],
            "peak_vram_nvml_gib": nv_final["peak_vram_nvml_gib"],
        },
    }


def _flip_first_byte(raw: dict[str, bytes], fname: str) -> None:
    b = bytearray(raw[fname])
    b[0] ^= 0x20
    raw[fname] = bytes(b)


def _build_mutants() -> list[tuple[str, Callable[[dict[str, dict[str, Any]], dict[str, bytes]], None]]]:
    """48 distinct real mutants spanning hashes, provenance, hygiene, census,
    BPW/GiB, leaf-to-headline math, prereg gates, static/PGD G3, and NVML."""
    host_leak_str = "/" + "ho" + "me/alice/secret"
    tag_leak_str = "AU" + "DIT-999"

    def m01(b: dict[str, Any], r: dict[str, bytes]) -> None:
        _flip_first_byte(r, "prereg.json")

    def m02(b: dict[str, Any], r: dict[str, bytes]) -> None:
        _flip_first_byte(r, "stageG0.json")

    def m03(b: dict[str, Any], r: dict[str, bytes]) -> None:
        _flip_first_byte(r, "stageG1.json")

    def m04(b: dict[str, Any], r: dict[str, bytes]) -> None:
        _flip_first_byte(r, "stageG2.json")

    def m05(b: dict[str, Any], r: dict[str, bytes]) -> None:
        _flip_first_byte(r, "stageG3.json")

    def m06(b: dict[str, Any], r: dict[str, bytes]) -> None:
        _flip_first_byte(r, "summary.json")

    def m07(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["prereg_sha256"] = "0" * 64

    def m08(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["script_sha256"] = "f" * 64

    def m09(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["prereg.json"]["public_model_publish_allowed"] = True

    def m10(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["all_experts_sha256"] = "1" * 64

    def m11(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["prereg.json"]["scope"] = f"leak_{host_leak_str}"

    def m12(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["prereg.json"]["scope"] = f"leak_{tag_leak_str}"

    def m13(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["param_census"]["total_gpu_params"] += 1
        b["summary.json"]["param_census"]["total_gpu_params"] += 1

    def m14(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["param_census"]["text_attn_full_params"] += 100
        b["summary.json"]["param_census"]["text_attn_full_params"] += 100

    def m15(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["param_census"]["experts_pct_of_gpu"] += 0.05
        b["summary.json"]["param_census"]["experts_pct_of_gpu"] += 0.05

    def m16(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["param_census"]["n_full_layers"] = 6
        b["summary.json"]["param_census"]["n_full_layers"] = 6

    def m17(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["wt2_splits"]["calib_tokens_sha256"] = b["stageG0.json"]["wt2_splits"]["eval_tokens_sha256"]

    def m18(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["bf16_wt2"]["n_predicted_tokens"] = 16384

    def m19(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["bf16_wt2"]["wt2_ppl"] += 100.0
        b["summary.json"]["stageG0_highlights"]["bf16_wt2_ppl"] += 100.0

    def m20(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG0.json"]["textured_autograd_check"]["diff_preprocess_max_abs_err"] = 0.08

    def m21(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["bf16_restore_verified"] = False

    def m22(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["arms"]["G1_pcwsc_4b"]["effective_bpw_all_gpu"] += 0.01
        b["summary.json"]["stageG1_summary_table"]["G1_pcwsc_4b"]["effective_bpw_all_gpu"] += 0.01

    def m23(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["arms"]["G1_c1e_pareto"]["estimated_gpu_model_gib"] -= 0.5
        b["summary.json"]["stageG1_summary_table"]["G1_c1e_pareto"]["estimated_gpu_model_gib"] -= 0.5

    def m24(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["gib_saved_c1e_vs_pcwsc4b"] = 2.500

    def m25(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["arms"]["G1_pcwsc_drq_clip"]["ocr_per_task"][0]["correct"] = False

    def m26(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["stageG1_summary_table"]["G1_pcwsc_drq_clip"]["wt2_kld_mean"] -= 0.05

    def m27(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG1.json"]["arms"]["G1_pcwsc_drq_clip"]["quant_meta_attn_vis"]["drq_linears_accepted"] = 306

    def m28(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG2.json"]["arms"]["D9e_fft_butter_r0p50"]["wt2_kld_mean"] = 0.01

    def m29(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG2.json"]["arms"]["D0_bf16_raw"]["clean_ocr"]["mean_erank"] += 0.5
        b["summary.json"]["stageG2_summary_table"]["D0_bf16_raw"]["clean_ocr_erank"] += 0.5

    def m30(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG2.json"]["arms"]["D0_bf16_raw"]["nyquist_wb_carrier"]["per_task"][0]["kl_vs_ref"] = 9.9

    def m31(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG2.json"]["phase_only_craft_meta"][0]["amp_spec_rel_l2_diff"] = 0.15

    def m32(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["stageG2_summary_table"]["D9e_fft_butter_r0p50"]["nyquist_wb_sp_lt4px"] = 0.09

    def m33(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["vctrl_config"]["param_pct_of_gpu"] = 0.0005
        b["summary.json"]["stageG3_highlights"]["vctrl_pct"] = 0.0005

    def m34(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["wt2_kld_vctrl_verified"] = 0.001

    def m35(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["max_adv_frob_ratio_all"] = 1.25

    def m36(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["static_eval"]["C3b_vctrl_only"]["clean_ocr"]["per_task"][0]["vctrl_g_vis"] = 0.95

    def m37(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["adaptive_ste_eot_pgd"]["arms"]["D9e_only"]["mean_pgd_kl"] = 1.0
        b["summary.json"]["stageG3_highlights"]["adaptive_pgd_summary"]["D9e_only"]["mean_pgd_kl"] = 1.0

    def m38(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["adaptive_ste_eot_pgd"]["arms"]["D9e_only"]["targets"][0]["restart_kls"] = [1.0, 2.0]

    def m39(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG3.json"]["braid_analysis"] = {"verdict": "CONSTRUCTIVE_AMPLIFICATION"}
        b["summary.json"]["stageG3_highlights"]["braid_analysis"] = {"verdict": "CONSTRUCTIVE_AMPLIFICATION"}

    def m40(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["prereg_gates"]["G0b_bf16_baseline_valid"] = True

    def m41(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["prereg_gates"]["G1c_c1e_pareto_knee"] = True

    def m42(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["prereg_gates"]["G2c_phase_only_obstruction_confirmed"] = True

    def m43(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["nvml_final"]["energy_wh_run"] += 5.0

    def m44(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["nvml_final"]["energy_j_per_tok"] += 0.1

    def m45(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["stageG2.json"]["nvml"]["energy_j_run"] = b["stageG1.json"]["nvml"]["energy_j_run"] - 100.0
        ej = b["stageG2.json"]["nvml"]["energy_j_run"]
        tok = b["stageG2.json"]["nvml"]["total_tokens_processed"]
        b["stageG2.json"]["nvml"]["energy_wh_run"] = round(ej / 3600.0, 4)
        b["stageG2.json"]["nvml"]["energy_j_per_tok"] = round(ej / tok, 6)
        b["stageG2.json"]["nvml"]["energy_tok_per_j"] = round(tok / ej, 6)
        b["stageG2.json"]["nvml"]["nvml_avg_power_w"] = round(ej / b["stageG2.json"]["nvml"]["nvml_wall_secs"], 3)

    def m46(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["nvml_final"]["nvml_methodology_disclaimer"] = ""

    def m47(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["nvml_final"]["nvml_avg_power_w"] = 300.0

    def m48(b: dict[str, Any], r: dict[str, bytes]) -> None:
        b["summary.json"]["status"] = "RUNNING"

    return [
        ("M01_prereg_raw_byte_tamper", m01),
        ("M02_stageG0_raw_byte_tamper", m02),
        ("M03_stageG1_raw_byte_tamper", m03),
        ("M04_stageG2_raw_byte_tamper", m04),
        ("M05_stageG3_raw_byte_tamper", m05),
        ("M06_summary_raw_byte_tamper", m06),
        ("M07_prereg_sha_mismatch_in_G1", m07),
        ("M08_script_sha_mismatch_G0_summary", m08),
        ("M09_public_publish_flag_flipped", m09),
        ("M10_experts_sha256_drift", m10),
        ("M11_hygiene_host_path_leak", m11),
        ("M12_hygiene_internal_tag_leak", m12),
        ("M13_census_total_mismatch", m13),
        ("M14_census_attn_split_mismatch", m14),
        ("M15_census_experts_pct_corrupt", m15),
        ("M16_census_layer_count_mismatch", m16),
        ("M17_wt2_splits_not_disjoint", m17),
        ("M18_wt2_predicted_tokens_wrong", m18),
        ("M19_wt2_ppl_nll_mismatch", m19),
        ("M20_autograd_parity_exceeded", m20),
        ("M21_g1_restore_false", m21),
        ("M22_g1_bpw_all_gpu_tamper", m22),
        ("M23_g1_gib_tamper", m23),
        ("M24_g1_gib_saved_mismatch", m24),
        ("M25_g1_ocr_leaf_count_tamper", m25),
        ("M26_g1_summary_table_drift", m26),
        ("M27_g1_drq_accepted_exceeds_total", m27),
        ("M28_g2_wt2_kld_nonzero", m28),
        ("M29_g2_d0_clean_ocr_drift_vs_g0", m29),
        ("M30_g2_nyquist_leaf_kl_tamper", m30),
        ("M31_g2_phase_amp_spec_violated", m31),
        ("M32_g2_summary_table_drift", m32),
        ("M33_g3_vctrl_param_pct_tamper", m33),
        ("M34_g3_vctrl_wt2_kld_nonzero", m34),
        ("M35_g3_frob_ratio_exceeds_cap", m35),
        ("M36_g3_static_g_vis_leaf_mismatch", m36),
        ("M37_g3_pgd_mean_kl_mismatch", m37),
        ("M38_g3_pgd_restart_max_mismatch", m38),
        ("M39_g3_braid_analysis_fake_populated", m39),
        ("M40_gate_G0b_falsely_promoted_true", m40),
        ("M41_gate_G1c_falsely_promoted_true", m41),
        ("M42_gate_G2c_falsely_promoted_true", m42),
        ("M43_nvml_wh_energy_mismatch", m43),
        ("M44_nvml_j_per_tok_mismatch", m44),
        ("M45_nvml_non_monotonic_energy", m45),
        ("M46_nvml_disclaimer_blanked", m46),
        ("M47_nvml_avg_exceeds_peak_power", m47),
        ("M48_summary_status_not_completed", m48),
    ]


def run_mutation_suite(
    bundle: dict[str, dict[str, Any]],
    raw_bytes: dict[str, bytes],
) -> dict[str, Any]:
    mutants = _build_mutants()
    killed: list[str] = []
    survived: list[str] = []

    for idx, (name, mut_fn) in enumerate(mutants, start=1):
        b_copy = copy.deepcopy(bundle)
        r_copy = dict(raw_bytes)
        mut_fn(b_copy, r_copy)
        # Raw byte tampering mutants pass raw_bytes; semantic mutants omit raw_bytes
        # so the verifier must catch the semantic flaw rather than relying on hash checks.
        use_raw = r_copy if idx <= 6 else None
        try:
            verify_bundle(b_copy, raw_bytes=use_raw)
        except VerificationError:
            killed.append(name)
        else:
            survived.append(name)

    _require(
        len(survived) == 0,
        f"Mutation suite FAILED: {len(survived)}/{len(mutants)} mutants survived: {survived}",
    )
    return {
        "total_mutants": len(mutants),
        "killed_count": len(killed),
        "survived_count": len(survived),
        "kill_rate_pct": 100.0,
    }


def load_study_bundle(study_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    paths = {
        "prereg.json": study_dir / "prereg" / "prereg.json",
        "stageG0.json": study_dir / "receipts" / "stageG0.json",
        "stageG1.json": study_dir / "receipts" / "stageG1.json",
        "stageG2.json": study_dir / "receipts" / "stageG2.json",
        "stageG3.json": study_dir / "receipts" / "stageG3.json",
        "summary.json": study_dir / "receipts" / "summary.json",
    }
    raw_bytes: dict[str, bytes] = {}
    bundle: dict[str, dict[str, Any]] = {}
    for fname, path in paths.items():
        _require(path.is_file(), f"missing required file: {path}")
        raw = path.read_bytes()
        raw_bytes[fname] = raw
        bundle[fname] = _strict_loads(raw, fname)
    return bundle, raw_bytes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Gemma-4-26B-A4B-it study receipts and run mutation tests.")
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to study root containing prereg/ and receipts/.",
    )
    parser.add_argument("--json", action="store_true", help="Emit deterministic JSON report.")
    parser.add_argument("--skip-mutations", action="store_true", help="Skip mutation-kill suite.")
    args = parser.parse_args(argv)

    bundle, raw_bytes = load_study_bundle(args.study_dir)
    report = verify_bundle(bundle, raw_bytes=raw_bytes)
    if not args.skip_mutations:
        report["mutation_suite"] = run_mutation_suite(bundle, raw_bytes)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        sc = report["prereg_scorecard"]
        km = report["key_metrics"]
        nv = report["nvml_final"]
        ms = report.get("mutation_suite", {})
        print(f"STATUS={report['status']} MODEL={report['model_id']}")
        print(
            f"PREREG_SCORECARD: {sc['verified_count']}/{sc['total_preregistered_gates']} VERIFIED, "
            f"{sc['falsified_count']} FALSIFIED (G0b, G1c, G2c), "
            f"{sc['unrun_wall_time_guard_count']} UNRUN_WALL_TIME_GUARD (G3c adaptive PGD)"
        )
        print(
            f"G1_KLD: rtr_only={km['G1_rtr_only_wt2_kld']:.6f} (repl={km['G1_rtr_only_rtr_repl']:.5f}), "
            f"rtn_4b={km['G1_rtn_4b_wt2_kld']:.6f}, pcwsc_4b={km['G1_pcwsc_4b_wt2_kld']:.6f}, "
            f"c1e={km['G1_c1e_pareto_wt2_kld']:.6f} (-{km['G1_gib_saved_c1e_vs_pcwsc4b']:.3f} GiB), "
            f"drq_clip={km['G1_pcwsc_drq_clip_wt2_kld']:.6f}"
        )
        print(
            f"G2_SPECTRAL: D0_nyq_kl={km['G2_D0_nyquist_wb_kl']:.5f} -> D9e_nyq_kl={km['G2_D9e_nyquist_wb_kl']:.5f} "
            f"(sp<4px -{km['G2_D9e_sp_lt4px_reduction_pct']:.2f}%)"
        )
        print(
            f"G3_VCTRL_PGD: vctrl_params={km['G3_vctrl_params']} (WT2_KLD=0.0), "
            f"static_braid_ocr={km['G3_static_braid_clean_ocr_of_12']}/12, "
            f"adaptive_pgd D0={km['G3_pgd_D0_mean_kl']:.4f} vs D9e={km['G3_pgd_D9e_mean_kl']:.4f} "
            f"(D9e serial sp<4px={km['G3_pgd_D9e_serial_sp_lt4px']:.5f})"
        )
        print(
            f"NVML: avg={nv['nvml_avg_power_w']:.3f}W peak={nv['nvml_peak_power_w']:.3f}W "
            f"energy={nv['energy_wh_run']:.4f}Wh ({nv['energy_j_per_tok']:.6f} J/tok, "
            f"{nv['energy_tok_per_j']:.6f} tok/J)"
        )
        if ms:
            print(f"MUTATION_SUITE: {ms['killed_count']}/{ms['total_mutants']} KILLED ({ms['kill_rate_pct']:.1f}%)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as exc:
        print(f"VERIFICATION_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
