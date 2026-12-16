#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""12/12 semantic mutation-kill suite for verify_tubeguard_e2e_lean4.py.

Mutants 5-12 re-seal receipt_sha256 after corruption so they strictly verify that
exact-Q statistical, budget, verdict, H6, and NVML checks catch semantic tampering
independently of cryptographic hashing. Zero bare `assert`s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_tubeguard_e2e_lean4 as verifier  # noqa: E402


def _reseal(path: Path, data: dict[str, Any]) -> None:
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(verifier.canonical_json_bytes(body)).hexdigest()
    body["receipt_sha256"] = sha
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _m01_tampered_sha256_seal(rdir: Path) -> None:
    p = rdir / "tubeguard_e2e_lean4_master_receipt.json"
    d = _load(p)
    d["hardware"]["lean_version"] = "4.35.0"
    # Deliberately do NOT re-seal
    p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _m02_axiom_violation(rdir: Path) -> None:
    for fn in ("stage1_pass1_receipt.json", "tubeguard_e2e_lean4_master_receipt.json"):
        p = rdir / fn
        d = _load(p)
        if fn == "stage1_pass1_receipt.json":
            d["lean_grade"]["total_axiom_violations"] = 1
        else:
            d["stage1_pass1"]["total_axiom_violations"] = 1
        _reseal(p, d)


def _m03_bf16_peeking_enabled(rdir: Path) -> None:
    p = rdir / "tubeguard_e2e_lean4_master_receipt.json"
    d = _load(p)
    d["preregistered_gates"]["zero_bf16_peeking"] = False
    _reseal(p, d)


def _m04_dev_test_leakage(rdir: Path) -> None:
    p = rdir / "tubeguard_e2e_lean4_master_receipt.json"
    d = _load(p)
    d["data_audit"]["dev_test_overlap"] = 1
    _reseal(p, d)


def _m05_escalation_cap_breach(rdir: Path) -> None:
    p = rdir / "stage1_pass1_receipt.json"
    d = _load(p)
    arm = d["arm_telemetry"]["Arm_C_TubeGuard10"]
    steps = int(arm["total_steps"])
    new_esc = int(steps * 0.14)
    arm["escalated_steps"] = new_esc
    arm["empirical_escalation_rate"] = round(new_esc / float(steps), 6)
    arm["escalated_token_change_rate"] = round(int(arm["escalated_token_changed"]) / float(max(new_esc, 1)), 6)
    _reseal(p, d)


def _m06_tampered_gap_recovery(rdir: Path) -> None:
    for fn in ("stage1_pass1_receipt.json", "tubeguard_e2e_lean4_master_receipt.json"):
        p = rdir / fn
        d = _load(p)
        comp = d["comparisons"] if fn == "stage1_pass1_receipt.json" else d["stage1_pass1"]["comparisons"]
        cur = comp["gap_recovery_tubeguard_10"]
        comp["gap_recovery_tubeguard_10"] = round((0.0 if cur is None else float(cur)) + 0.05, 6)
        _reseal(p, d)


def _m07_tampered_mcnemar_p(rdir: Path) -> None:
    for fn in ("stage1_pass1_receipt.json", "tubeguard_e2e_lean4_master_receipt.json"):
        p = rdir / fn
        d = _load(p)
        comp = d["comparisons"] if fn == "stage1_pass1_receipt.json" else d["stage1_pass1"]["comparisons"]
        mc = comp["mcnemar_exact"]["tg10_vs_random10"]
        mc["p_two_sided"] = round(float(mc["p_two_sided"]) * 0.5 + 1e-4, 8)
        _reseal(p, d)


def _m08_tampered_holm_p(rdir: Path) -> None:
    for fn in ("stage1_pass1_receipt.json", "tubeguard_e2e_lean4_master_receipt.json"):
        p = rdir / fn
        d = _load(p)
        comp = d["comparisons"] if fn == "stage1_pass1_receipt.json" else d["stage1_pass1"]["comparisons"]
        mc = comp["mcnemar_exact"]["tg10_vs_quant"]
        mc["p_two_sided_holm"] = max(0.0, round(float(mc["p_two_sided_holm"]) - 0.01, 8))
        if abs(mc["p_two_sided_holm"] - float(comp["mcnemar_exact"]["tg10_vs_quant"]["p_two_sided"])) < 1e-7:
            mc["p_two_sided_holm"] = round(float(mc["p_two_sided"]) + 0.123456, 8)
        _reseal(p, d)


def _m09_dishonest_primary_verdict(rdir: Path) -> None:
    p = rdir / "tubeguard_e2e_lean4_master_receipt.json"
    d = _load(p)
    cur = d["verdicts"]["primary_pass1_e2e_tubeguard"]
    d["verdicts"]["primary_pass1_e2e_tubeguard"] = "FALSIFIED" if cur != "FALSIFIED" else "SUPPORTED"
    _reseal(p, d)


def _m10_h6_non_mlp_adapter_or_verdict(rdir: Path) -> None:
    for fn in ("stage3_h6_sleep_margin_receipt.json", "tubeguard_e2e_lean4_master_receipt.json"):
        p = rdir / fn
        d = _load(p)
        h6 = d if fn == "stage3_h6_sleep_margin_receipt.json" else d["stage3_h6_sleep_margin"]
        h6["usws_audit"]["all_changed_are_mlp_down_proj"] = False
        _reseal(p, d)


def _m11_corrupted_nvml_arithmetic(rdir: Path) -> None:
    p = rdir / "stage1_pass1_receipt.json"
    d = _load(p)
    nv = d["arm_telemetry"]["Arm_A_BF16"]["nvml"]
    nv["energy_j_per_tok"] = round(float(nv["energy_j_per_tok"]) * 2.0 + 0.5, 6)
    _reseal(p, d)


def _m12_altered_nvml_disclaimer(rdir: Path) -> None:
    p = rdir / "stage1_pass1_receipt.json"
    d = _load(p)
    d["arm_telemetry"]["Arm_A_BF16"]["nvml"]["nvml_methodology_disclaimer"] = "Energy readings are exact."
    _reseal(p, d)


MUTANTS: list[tuple[str, Callable[[Path], None]]] = [
    ("M01_tampered_sha256_seal", _m01_tampered_sha256_seal),
    ("M02_axiom_violation", _m02_axiom_violation),
    ("M03_bf16_peeking_enabled", _m03_bf16_peeking_enabled),
    ("M04_dev_test_leakage", _m04_dev_test_leakage),
    ("M05_escalation_cap_breach", _m05_escalation_cap_breach),
    ("M06_tampered_gap_recovery", _m06_tampered_gap_recovery),
    ("M07_tampered_mcnemar_p", _m07_tampered_mcnemar_p),
    ("M08_tampered_holm_p", _m08_tampered_holm_p),
    ("M09_dishonest_primary_verdict", _m09_dishonest_primary_verdict),
    ("M10_h6_non_mlp_adapter", _m10_h6_non_mlp_adapter_or_verdict),
    ("M11_corrupted_nvml_arithmetic", _m11_corrupted_nvml_arithmetic),
    ("M12_altered_nvml_disclaimer", _m12_altered_nvml_disclaimer),
]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run 12/12 semantic mutation-kill suite.")
    ap.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args(argv)

    src_study = args.study_dir.resolve()
    # Baseline must PASS
    verifier.verify_study(src_study, check_hygiene=False, check_sha256sums=False)

    killed = 0
    survived: list[str] = []
    for name, mutator in MUTANTS:
        with tempfile.TemporaryDirectory(prefix=f"tg_mut_{name}_") as td:
            tmp_study = Path(td) / "study"
            shutil.copytree(src_study / "receipts", tmp_study / "receipts")
            mutator(tmp_study / "receipts")
            try:
                verifier.verify_study(tmp_study, check_hygiene=False, check_sha256sums=False)
                survived.append(name)
            except verifier.VerificationError:
                killed += 1

    if survived:
        raise RuntimeError(f"Mutants SURVIVED ({len(survived)}/{len(MUTANTS)}): {survived}")
    print(f"MUTATION SUITE PASS: {killed}/{len(MUTANTS)} semantic mutants killed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
