#!/usr/bin/env python3
"""Fail-closed negative/mutation test suite for `verify_all.py` (24 strict mutations).

Pure Python 3 standard library, zero bare `assert` statements (identical behavior
under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from verify_all import (  # noqa: E402
    VerificationError,
    oracle_exact_mcnemar_p,
    oracle_holm_bonferroni,
    oracle_wilson_ci,
    require,
    verify_receipt_data,
    verify_sha256sums,
    verify_zero_bare_asserts,
)


def _expect_fail(name: str, fn: Callable[[], Any], expected_substr: str = "") -> Dict[str, str]:
    try:
        fn()
    except VerificationError as exc:
        msg = str(exc)
        if expected_substr and (expected_substr.lower() not in msg.lower()):
            raise VerificationError(
                f"Mutation {name} raised VerificationError, but message {msg!r} lacked {expected_substr!r}"
            ) from exc
        return {"mutation": name, "status": "REJECTED_AS_EXPECTED", "error": msg[:140]}
    except Exception as exc:  # noqa: BLE001
        raise VerificationError(f"Mutation {name} raised unexpected {type(exc).__name__}: {exc}") from exc
    raise VerificationError(f"Mutation {name} unexpectedly PASSED instead of failing closed!")


def run_receipt_mutations(base_receipt: Dict[str, Any]) -> List[Dict[str, str]]:
    # Sanity check: unmodified receipt MUST pass first
    verify_receipt_data(base_receipt)

    results: List[Dict[str, str]] = []

    def _mut(name: str, mutator: Callable[[Dict[str, Any]], None], substr: str = "") -> None:
        cloned = copy.deepcopy(base_receipt)
        mutator(cloned)
        results.append(_expect_fail(name, lambda: verify_receipt_data(cloned), substr))

    # M01: Schema version tamper
    _mut("M01_bad_schema_version", lambda d: d.__setitem__("schema_version", "tampered_v0"), "schema_version")

    # M02: PPL vs exp(NLL) inconsistency
    def _m02(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["wt2_ppl"] = round(d["arms"]["arm4_joint1b_46"]["wt2_ppl"] - 0.15, 4)
    _mut("M02_tampered_ppl_vs_nll", _m02, "wt2_ppl")

    # M03: Tampered % degradation recovered
    def _m03(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["wt2_pct_degradation_recovered"] = 99.99
    _mut("M03_tampered_pct_recovered", _m03, "pct_recovered")

    # M04: Tampered delta_vs_bf16
    def _m04(d: Dict[str, Any]) -> None:
        d["arms"]["arm3_mcfwht16_nvfp4"]["wt2_ppl_delta_vs_bf16"] += 0.05
    _mut("M04_tampered_ppl_delta_bf16", _m04, "delta_vs_bf16")

    # M05: Tampered router_any_flip_rate
    def _m05(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["router_profile"]["router_any_flip_rate"] -= 0.05
    _mut("M05_tampered_router_flip_rate", _m05, "router_any_flip_rate")

    # M06: Tampered GDN subgroup router average
    def _m06(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["router_profile"]["gdn_mean_any_flip_rate"] += 0.02
    _mut("M06_tampered_gdn_router_avg", _m06, "gdn_mean_any_flip_rate")

    # M07: Tampered SQNR vs -20*log10(weight_rel_rmse)
    def _m07(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["quant_stats"]["weight_sqnr_db"] += 0.5
    _mut("M07_tampered_weight_sqnr_db", _m07, "weight_sqnr_db")

    # M08: Invalid DeLong AUROC CI ordering
    def _m08(d: Dict[str, Any]) -> None:
        au = d["arms"]["arm4_joint1b_46"]["tubeguard_64tok"]["auroc_margin"]
        au["ci95_low"] = min(1.0, au["auroc"] + 0.05)
    _mut("M08_invalid_auroc_ci_order", _m08, "invalid CI order")

    # M09: Tampered TubeGuard survival rate vs integer survived count
    def _m09(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"] = 0.999
    _mut("M09_tampered_tg_survival", _m09, "tg_survival")

    # M10: Tampered 5-seed Random null mean
    def _m10(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]["random_5seed_survival_mean"] -= 0.05
    _mut("M10_tampered_random_mean", _m10, "rand mean")

    # M11: Tampered delta_tg_minus_random_pp
    def _m11(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]["delta_tg_minus_random_pp"] += 5.0
    _mut("M11_tampered_delta_pp", _m11, "delta_tg_minus_random_pp")

    # M12: Discordant count (b, c) violates b - c == k_tg - k_rand
    def _m12(d: Dict[str, Any]) -> None:
        blk = d["arms"]["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]
        blk["mcnemar_tg_vs_random_5seed_pairs"][0][0] += 3
    _mut("M12_discordant_pair_inconsistency", _m12, "b-c !=")

    # M13: Tampered McNemar p-value vs exact binomial oracle
    def _m13(d: Dict[str, Any]) -> None:
        blk = d["arms"]["arm4_joint1b_46"]["tubeguard_64tok"]["matched_budget"]["10pct"]
        blk["mcnemar_tg_vs_random_5seed_pvals"][0] = 0.5
    _mut("M13_tampered_mcnemar_pval", _m13, "McNemar p")

    # M14: Tampered Holm-Bonferroni adjusted p-value
    def _m14(d: Dict[str, Any]) -> None:
        d["gates"]["holm_bonferroni_adjusted_pvals"]["arm4_tg10_matched_vs_rand5"] = 0.0
        if d["gates"]["holm_bonferroni_planned_pvals"]["arm4_tg10_matched_vs_rand5"] == 0.0:
            d["gates"]["holm_bonferroni_adjusted_pvals"]["arm4_tg10_matched_vs_rand5"] = 0.5
    _mut("M14_tampered_holm_adjusted_p", _m14, "holm_adjusted")

    # M15: Inverted gate_quant_dominance boolean
    def _m15(d: Dict[str, Any]) -> None:
        d["gates"]["gate_quant_dominance"]["pass"] = not d["gates"]["gate_quant_dominance"]["pass"]
    _mut("M15_inverted_gate1_bool", _m15, "gate_quant_dominance")

    # M16: Inverted gate_tubeguard_survival boolean
    def _m16(d: Dict[str, Any]) -> None:
        d["gates"]["gate_tubeguard_survival"]["pass"] = not d["gates"]["gate_tubeguard_survival"]["pass"]
    _mut("M16_inverted_gate2_bool", _m16, "gate_tubeguard_survival")

    # M17: Tampered gate_usws_moe_braid verdict string
    def _m17(d: Dict[str, Any]) -> None:
        cur = d["gates"]["gate_usws_moe_braid"]["verdict"]
        d["gates"]["gate_usws_moe_braid"]["verdict"] = (
            "DESTRUCTIVE_INTERFERENCE_ON_MOE" if cur != "DESTRUCTIVE_INTERFERENCE_ON_MOE" else "PROMOTE_FULL_MOE"
        )
    _mut("M17_tampered_gate3_verdict", _m17, "gate_usws_moe_braid")

    # M18: Tampered NVML energy_wh_run vs energy_j_total / 3600
    def _m18(d: Dict[str, Any]) -> None:
        d["nvml_telemetry"]["energy_wh_run"] = round(d["nvml_telemetry"]["energy_wh_run"] * 0.5, 5)
    _mut("M18_tampered_nvml_energy_wh", _m18, "energy_wh_run")

    # M19: Tampered NVML energy_j_per_tok
    def _m19(d: Dict[str, Any]) -> None:
        d["nvml_telemetry"]["energy_j_per_tok"] = round(d["nvml_telemetry"]["energy_j_per_tok"] * 2.0, 6)
    _mut("M19_tampered_nvml_j_per_tok", _m19, "energy_j_per_tok")

    # M20: Stripped Landauer limit disclosure from NVML disclaimer
    def _m20(d: Dict[str, Any]) -> None:
        d["nvml_telemetry"]["nvml_methodology_disclaimer"] = "Board-rail GPU power only, thermal checked."
    _mut("M20_missing_landauer_disclaimer", _m20, "Landauer")

    # M21: Dataset split leakage (test SHA-256 == cal SHA-256)
    def _m21(d: Dict[str, Any]) -> None:
        d["datasets"]["wikitext2_cal_sha256"] = d["datasets"]["wikitext2_test_sha256"]
    _mut("M21_dataset_split_leakage", _m21, "not disjoint")

    # M22: Tampered Arm 4 bpw
    def _m22(d: Dict[str, Any]) -> None:
        d["arms"]["arm4_joint1b_46"]["quant_stats"]["bpw"] = 4.5
    _mut("M22_tampered_arm4_bpw", _m22, "bpw mismatch")

    return results


def run_filesystem_mutations() -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []

    # M23: AST check rejects a synthetic module with a bare `assert`
    def _m23() -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for idx in range(4):
                (p / f"m{idx}.py").write_text("x = 1\n", encoding="utf-8")
            (p / "bad.py").write_text("def f(x):\n    assert x > 0\n", encoding="utf-8")
            verify_zero_bare_asserts(p)
    results.append(_expect_fail("M23_bare_assert_rejected", _m23, "assert"))

    # M24: SHA256SUMS check rejects a tampered file byte
    def _m24() -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "receipts").mkdir()
            req_files = [
                "quant_joint1b46_core.py",
                "usws_mlp_core.py",
                "run_qwen4_joint1b46_stack_cloud.py",
                "launch_h200_stack.sh",
                "verify_all.py",
                "test_mutations.py",
                "STUDY.md",
                "receipts/qwen4_35b_joint1b46_stack_receipt.json",
            ]
            lines = []
            for rel in req_files:
                fp = p / rel
                content = f"content:{rel}\n".encode("utf-8")
                fp.write_bytes(content)
                lines.append(f"{hashlib.sha256(content).hexdigest()}  {rel}")
            (p / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
            # Tamper one byte in STUDY.md after writing SHA256SUMS
            (p / "STUDY.md").write_bytes(b"tampered!\n")
            verify_sha256sums(p)
    results.append(_expect_fail("M24_sha256sums_tamper_rejected", _m24, "SHA-256 mismatch"))

    return results


def run_oracle_sanity_checks() -> Dict[str, Any]:
    # Exact check of McNemar & Holm oracles on closed-form integer examples
    require(abs(oracle_exact_mcnemar_p(10, 0) - (2.0 / 1024.0)) < 1e-15, "McNemar(10,0) != 2/1024")
    require(oracle_exact_mcnemar_p(0, 0) == 1.0, "McNemar(0,0) != 1.0")
    require(abs(oracle_exact_mcnemar_p(5, 5) - 1.0) < 1e-15, "McNemar(5,5) != 1.0")
    h = oracle_holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    require(abs(h["a"] - 0.03) < 1e-15 and abs(h["c"] - 0.06) < 1e-15 and abs(h["b"] - 0.06) < 1e-15, "Holm mismatch")
    w = oracle_wilson_ci(64, 128)
    require(w[0] == 0.5 and 0.40 < w[1] < 0.5 < w[2] < 0.60, "Wilson CI sanity failed")
    return {"oracle_checks": "PASS"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 24 fail-closed mutation tests against verify_all.py")
    p.add_argument("--receipt", default="", help="Override path to JSON receipt")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    receipt_path = Path(args.receipt) if args.receipt else (SCRIPT_DIR / "receipts" / "qwen4_35b_joint1b46_stack_receipt.json")
    require(receipt_path.is_file(), f"Receipt not found for mutation suite: {receipt_path}")
    base_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    oracle_res = run_oracle_sanity_checks()
    mut_res = run_receipt_mutations(base_receipt) + run_filesystem_mutations()
    require(len(mut_res) >= 24, f"Expected >=24 mutations, ran {len(mut_res)}")
    print(
        json.dumps(
            {
                "status": "PASS",
                "oracle_sanity": oracle_res,
                "mutations_executed": len(mut_res),
                "mutations_rejected": len(mut_res),
                "mutations": [m["mutation"] for m in mut_res],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
