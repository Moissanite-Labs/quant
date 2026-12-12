#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dry-run-verified Modal/Brev cloud benchmark harness staged for google/gemma-3-12b-it.

Defaults strictly to --dry-run ($0.00 spend, zero remote calls, zero local weight loading).
Live GPU execution is disabled unless --execute-live is explicitly passed together with a
bounded --confirm-budget-usd <= 12.0 and the pinned Modal profile guard passes.

Target model geometry (Gemma-3 12B — unique Gemma-3 size natively divisible by 120):
  - layers: 48
  - d_model: 3840 = 120 * 32  -> CW(3840, 100) (2.6042% tap density) vs I_15 (x) H_256
  - d_ffn:  15360 = 120 * 128 -> CW(15360, 100) (0.6510% tap density) vs I_60 (x) H_256
  - linear projections: 336 matrices (48 layers x 7 linears), 10,758,389,760 block weights
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "pairs_120_100.json"

REQUIRED_MODAL_PROFILE = "ahraz-arifuddin"
FORBIDDEN_MODAL_PROFILES = frozenset({"mlabs"})
MAX_BUDGET_CAP_USD = 12.0
MAX_TIMEOUT_SECONDS = 1800
MODEL_ID = "google/gemma-3-12b-it"
ALLOWED_PROVIDERS = frozenset({"modal", "brev"})

NVML_TELEMETRY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


def _require(cond: bool, msg: str, exit_code: int = 2) -> None:
    if not cond:
        sys.stderr.write(f"ERROR: {msg}\n")
        raise SystemExit(exit_code)


def validate_cloud_profile_guard(provider: str, modal_profile: str) -> dict[str, Any]:
    """Fail-closed profile guard preventing accidental spend on forbidden or unpinned profiles."""
    _require(provider in ALLOWED_PROVIDERS, f"Unsupported provider {provider!r}; expected modal or brev")
    if provider == "modal":
        env_prof = os.environ.get("MODAL_PROFILE")
        if env_prof is not None and env_prof != REQUIRED_MODAL_PROFILE:
            _require(
                False,
                f"MODAL_PROFILE env var {env_prof!r} violates pinned profile {REQUIRED_MODAL_PROFILE!r}",
            )
        _require(
            modal_profile == REQUIRED_MODAL_PROFILE and modal_profile not in FORBIDDEN_MODAL_PROFILES,
            f"Modal profile {modal_profile!r} must equal {REQUIRED_MODAL_PROFILE!r}",
        )
    return {
        "provider": provider,
        "modal_profile": modal_profile if provider == "modal" else None,
        "profile_guard": "PASS",
    }


def build_gemma3_12b_plan(
    provider: str = "modal",
    modal_profile: str = REQUIRED_MODAL_PROFILE,
    gpu_sku: str = "H200",
    budget_cap_usd: float = 4.0,
    timeout_seconds: int = 1200,
) -> dict[str, Any]:
    """Build deterministic, exact-dimension dry-run plan for Gemma-3 12B ($0 spend)."""
    guard = validate_cloud_profile_guard(provider=provider, modal_profile=modal_profile)
    _require(0.0 < budget_cap_usd <= MAX_BUDGET_CAP_USD, f"budget_cap_usd must lie in (0, {MAX_BUDGET_CAP_USD}]")
    _require(60 <= timeout_seconds <= MAX_TIMEOUT_SECONDS, f"timeout_seconds must lie in [60, {MAX_TIMEOUT_SECONDS}]")
    _require(DATA_PATH.is_file(), f"Missing CW(120r,100) pairs file: {DATA_PATH}")

    n_layers = 48
    d_model = 3840
    d_ffn = 15360
    attn_q_out = 4096
    attn_kv_out = 2048
    _require(d_model % 120 == 0 and d_ffn % 120 == 0, "Gemma-3 12B widths must divide 120")
    _require(d_model % 256 == 0 and d_ffn % 256 == 0, "Gemma-3 12B widths must divide 256")

    weights_per_layer = (
        d_model * (attn_q_out + attn_kv_out + attn_kv_out)
        + attn_q_out * d_model
        + 3 * d_model * d_ffn
    )
    total_block_weights = n_layers * weights_per_layer
    _require(total_block_weights == 10_758_389_760, f"Unexpected weight count: {total_block_weights}")

    # Exact-Q KV bitwidth budgets at <= 2% G&A protection
    bpw_kv2_4dec = Fraction(1, 50) * 16 + Fraction(49, 50) * Fraction(20897, 10000)
    bpw_kv2_exact = Fraction(1, 50) * 16 + Fraction(49, 50) * Fraction(17119, 8192)
    bpw_k3v2 = Fraction(1, 50) * 16 + Fraction(49, 50) * Fraction(41, 16)

    pairs_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    plan: dict[str, Any] = {
        "schema": "siliquant.gemma3_12b_cloud_bench_plan.v1",
        "mode": "DRY_RUN_ONLY",
        "cloud_spend_usd": 0.0,
        "remote_calls_made": 0,
        "local_weights_loaded": False,
        "guard": guard,
        "compute": {
            "provider": provider,
            "gpu_sku": gpu_sku,
            "budget_cap_usd": budget_cap_usd,
            "timeout_seconds": timeout_seconds,
        },
        "model_geometry": {
            "model_id": MODEL_ID,
            "n_layers": n_layers,
            "linear_projections_per_layer": 7,
            "total_linear_matrices": n_layers * 7,
            "d_model": d_model,
            "d_ffn": d_ffn,
            "r_model": d_model // 120,
            "r_ffn": d_ffn // 120,
            "h256_blocks_model": d_model // 256,
            "h256_blocks_ffn": d_ffn // 256,
            "weights_per_layer": weights_per_layer,
            "total_block_weights": total_block_weights,
        },
        "pairs_120_100_sha256": pairs_sha256,
        "arms": [
            {
                "id": "arm1_hHBG128_commutator_fixed_vs_legacy",
                "description": (
                    "Evaluate fixed (W D) H_8 vs legacy (W H_8) D in group_ball_round on Gemma-3 12B "
                    "at 4.5 bpw (b560s16) with matched real imatrix colscale."
                ),
                "primary_metric": "WikiText-2 KL & Python KL vs BF16 reference",
                "success_gate": "Fixed hHBG128 cuts WikiText KL vs legacy hHBG128 (0.094440) and matches hEBG128 <= 0.035.",
            },
            {
                "id": "arm2_ga_2pct_head_protection_kv",
                "description": (
                    "Identify top <= 2% Gather-and-Aggregate delimiter heads via CPU/calibration detector; "
                    "protect at 16-bpw alongside 0-bpw linear-RoPE k_bias KV (2-bit sink-4 or K3V2)."
                ),
                "exact_bpw_q": {
                    "kv2_4dec_ga2pct": f"{bpw_kv2_4dec.numerator}/{bpw_kv2_4dec.denominator}",
                    "kv2_exact_ga2pct": f"{bpw_kv2_exact.numerator}/{bpw_kv2_exact.denominator}",
                    "k3v2_ga2pct": f"{bpw_k3v2.numerator}/{bpw_k3v2.denominator}",
                },
                "success_gate": "Cut NIAH/MMLU-label drop by >= 30% vs uniform equal-bpw baseline at KL <= 0.019999.",
                "kill_gate": "< 10% retrieval lift vs equal-bpw uniform baseline.",
            },
            {
                "id": "arm3_cw3840_vs_i15_h256_regime_bench",
                "description": (
                    "Compare CW(3840, 100) Q=(1/10)W against block-local I_15 (x) (1/16) H_256 on "
                    "Gemma-3 12B d_model=3840 projections, separating cross-block correlated channels "
                    "from block-local isolated outlier layers."
                ),
                "success_gate": "Verify cross-block correlated layer win while reporting honest block-local loss.",
                "kill_gate": "CW(3840, 100) fails to beat I_15 (x) H_256 on cross-block spike diagnostic layers.",
            },
        ],
        "telemetry_policy": {
            "nvml_disclaimer": NVML_TELEMETRY_DISCLAIMER,
            "require_zero_vram_after_teardown": True,
        },
    }
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    plan["plan_sha256"] = hashlib.sha256(canonical).hexdigest()
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Staged Gemma-3 12B Modal/Brev benchmark harness (defaults strictly to --dry-run, $0 spend)."
    )
    parser.add_argument("--dry-run", action="store_true", default=True, help="Print verified plan without cloud spend.")
    parser.add_argument(
        "--execute-live",
        action="store_true",
        default=False,
        help="Explicit opt-in required for paid cloud GPU execution (disabled unless authorized).",
    )
    parser.add_argument("--provider", choices=sorted(ALLOWED_PROVIDERS), default="modal")
    parser.add_argument("--modal-profile", default=REQUIRED_MODAL_PROFILE)
    parser.add_argument("--gpu-sku", default="H200")
    parser.add_argument("--confirm-budget-usd", type=float, default=4.0)
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    args = parser.parse_args(argv)

    plan = build_gemma3_12b_plan(
        provider=args.provider,
        modal_profile=args.modal_profile,
        gpu_sku=args.gpu_sku,
        budget_cap_usd=args.confirm_budget_usd,
        timeout_seconds=args.timeout_seconds,
    )

    if args.execute_live:
        _require(
            os.environ.get("SILIQUANT_ALLOW_LIVE_GPU_SPEND") == "1",
            "Live GPU spend blocked by default ($0 spend gate). Set SILIQUANT_ALLOW_LIVE_GPU_SPEND=1 "
            "only after explicit PI budget approval.",
            exit_code=3,
        )
        _require(
            False,
            "Live cloud dispatch requires an active authorized Modal/Brev runner image; staged as dry-run harness.",
            exit_code=4,
        )

    sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
