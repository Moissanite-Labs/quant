#!/usr/bin/env python3
"""100% mutation-kill test suite for verify_wilkinson_tubeguard.py.

Every single mathematical mutant and tampered-receipt mutant MUST trigger
VerificationError. Zero bare `assert` statements (3x -I / -O / -W error parity).
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import verify_wilkinson_tubeguard as V


def expect_fail(name: str, fn) -> None:
    try:
        fn()
    except V.VerificationError:
        return
    raise RuntimeError(f"MUTANT SURVIVED: {name}")


def run_mutation_suite() -> int:
    # Baseline must pass
    base = V.run_all_checks()
    if base["status"] != "PASS":
        raise RuntimeError("Baseline verification failed")

    killed = 0

    # Mutant 1: Break H_16 normalization (1/4 -> 1/2)
    orig_h16 = V.sylvester_h16_exact
    try:
        V.sylvester_h16_exact = lambda: [[v * Fraction(2) for v in r] for r in orig_h16()]
        expect_fail("M01_H16_wrong_scale", V.verify_section4_nvfp4_and_mcfwht)
        killed += 1
    finally:
        V.sylvester_h16_exact = orig_h16

    # Mutant 2: Corrupt E2M1 level grid (replace 6 with 5)
    orig_levels = V.E2M1_LEVELS_Q
    try:
        V.E2M1_LEVELS_Q = tuple(Fraction(5) if x == Fraction(6) else x for x in orig_levels)
        expect_fail("M02_E2M1_bad_max_level", V.verify_section4_nvfp4_and_mcfwht)
        killed += 1
    finally:
        V.E2M1_LEVELS_Q = orig_levels

    # Mutant 3: Wrong phi16_sq_q factor (16 -> 8)
    orig_phi = V.phi16_sq_q
    try:
        V.phi16_sq_q = lambda x: orig_phi(x) / Fraction(2)
        expect_fail("M03_phi16_wrong_factor", V.verify_section4_nvfp4_and_mcfwht)
        killed += 1
    finally:
        V.phi16_sq_q = orig_phi

    # Mutant 4: Corrupt Schur pivot sign (drop off-diagonal subtraction)
    orig_schur = V.schur_pivots_2x2_q
    try:
        V.schur_pivots_2x2_q = lambda M: (M[0][0], M[1][1])
        expect_fail("M04_schur_missing_cross_term", V.verify_section1_pcwsc_cholesky)
        killed += 1
    finally:
        V.schur_pivots_2x2_q = orig_schur

    # Mutant 5: Corrupt mat_vec_q (sign flip)
    orig_mv = V.mat_vec_q
    try:
        V.mat_vec_q = lambda A, x: [-v for v in orig_mv(A, x)]
        expect_fail("M05_mat_vec_sign_flip", V.verify_section2_moe_router_cliff)
        killed += 1
    finally:
        V.mat_vec_q = orig_mv

    # Mutant 6: Corrupt Holm-Bonferroni (no step-down monotonicity)
    orig_hb = V.holm_bonferroni_adjust
    try:
        V.holm_bonferroni_adjust = lambda ps: [float(p) for p in ps]
        expect_fail("M06_holm_unadjusted", V.run_all_checks)
        killed += 1
    finally:
        V.holm_bonferroni_adjust = orig_hb

    # Receipt mutants (M07-M10)
    good_receipt = {
        "nvml_telemetry": {
            "nvml_avg_power_w": 245.2,
            "energy_j_per_tok": 0.042,
            "energy_tok_per_j": 23.81,
            "energy_wh_run": 55.3,
            "nvml_samples": 1200,
            "nvml_methodology_disclaimer": "Board-level NVML telemetry excluding host CPU/cooling/PUE.",
        }
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rdir = root / "receipts"
        rdir.mkdir()
        p1a = rdir / "tubeguard_1a_siligoedel_receipt.json"
        p1b = rdir / "tubeguard_1b_qwen4_moe_receipt.json"
        p1a.write_text(json.dumps(good_receipt), encoding="utf-8")
        p1b.write_text(json.dumps(good_receipt), encoding="utf-8")
        # Baseline with valid synthetic receipts must pass
        res = V.verify_receipts_dir(rdir)
        if "study_1a" not in res or "study_1b" not in res:
            raise RuntimeError("Valid receipt directory rejected")

        # Mutant 7: Missing NVML field
        bad1 = copy.deepcopy(good_receipt)
        del bad1["nvml_telemetry"]["energy_tok_per_j"]
        p1a.write_text(json.dumps(bad1), encoding="utf-8")
        expect_fail("M07_missing_nvml_field", lambda: V.verify_receipts_dir(rdir))
        killed += 1

        # Mutant 8: Zero NVML power (fabricating/disabled NVML)
        bad2 = copy.deepcopy(good_receipt)
        bad2["nvml_telemetry"]["nvml_avg_power_w"] = 0.0
        p1a.write_text(json.dumps(bad2), encoding="utf-8")
        expect_fail("M08_zero_nvml_power", lambda: V.verify_receipts_dir(rdir))
        killed += 1

        # Mutant 9: Missing study_1b receipt file
        p1a.write_text(json.dumps(good_receipt), encoding="utf-8")
        p1b.unlink()
        expect_fail("M09_missing_receipt_file", lambda: V.verify_receipts_dir(rdir))
        killed += 1

        # Mutant 10: Tampered SHA256SUMS manifest
        p1b.write_text(json.dumps(good_receipt), encoding="utf-8")
        (root / "SHA256SUMS").write_text("0" * 64 + "  receipts/tubeguard_1a_siligoedel_receipt.json\n", encoding="utf-8")
        expect_fail("M10_tampered_sha256sums", lambda: V.verify_receipts_dir(rdir))
        killed += 1

    if killed != 10:
        raise RuntimeError(f"Expected 10 mutants killed, got {killed}")
    print(f"MUTATION_SUITE_PASS: {killed}/10 mutants killed (100%)")
    return killed


if __name__ == "__main__":
    run_mutation_suite()
