#!/usr/bin/env python3
"""Genuine 13-mutant adversarial tamper and AST test suite for the Gemma-4-26B-A4B-it verifier.

Requires 100% mutant kill rate (13/13 killed) on isolated temporary copies of the sealed receipts.
Pure Python standard library only; zero bare assert statements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from verify_gemma4_26b_a4b_receipts import (  # noqa: E402
    EXPECTED_PREREG_SHA256,
    VerificationError,
    verify_all,
    verify_zero_bare_asserts,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reseal_sums(rdir: Path) -> None:
    files = sorted(p.name for p in rdir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256_file(rdir / fn)}  {fn}" for fn in files]
    (rdir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def edit_json(path: Path, fn: Callable[[dict], None], rdir: Path, reseal: bool = True) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    fn(obj)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    if reseal:
        # Also keep summary.upstream_gpu_receipt_sha256 synchronized when resealing
        sum_p = rdir / "summary.json"
        if path.name in ("stage_g0_baseline.json", "stage_g1_usws_moe.json", "stage_g2_quant_rem.json") and sum_p.is_file():
            s_obj = json.loads(sum_p.read_text(encoding="utf-8"))
            if "upstream_gpu_receipt_sha256" in s_obj:
                s_obj["upstream_gpu_receipt_sha256"][path.name] = sha256_file(path)
                sum_p.write_text(json.dumps(s_obj, indent=2) + "\n", encoding="utf-8")
        reseal_sums(rdir)


def run_mutants(receipts_dir: Path, prereg_path: Path) -> dict[str, object]:
    # Baseline must PASS cleanly first
    base_res = verify_all(receipts_dir=receipts_dir, prereg_path=prereg_path, expected_prereg_sha=EXPECTED_PREREG_SHA256)
    if base_res.get("status") != "PASS":
        raise RuntimeError(f"Baseline verification failed before mutation testing: {base_res}")

    def m01_corrupt_sha256sums(rdir: Path, _prereg: Path) -> None:
        sp = rdir / "SHA256SUMS"
        txt = sp.read_text(encoding="utf-8")
        first = "1" if txt[0] != "1" else "2"
        sp.write_text(first + txt[1:], encoding="utf-8")

    def m02_prereg_hash_drift(rdir: Path, _prereg: Path) -> None:
        edit_json(rdir / "stage_g1_usws_moe.json", lambda o: o.__setitem__("prereg_sha256", "0" * 64), rdir)

    def m03_inflate_fwht_kld(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["arms"]["G2b_4b_fwht_pcwsc_drq"]["wt2_chat"]["wt2_kld_mean"] = 0.095000
        edit_json(rdir / "stage_g2_quant_rem.json", _mut, rdir)

    def m04_tamper_falsified_verdict(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["gate_verdicts"]["G2d_3b_rtn_wt_nrem"] = "VERIFIED"
        edit_json(rdir / "summary.json", _mut, rdir)

    def m05_inject_p1c_violation(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            arm = o["arms"].pop("G2a_4b_pcwsc_drq")
            o["arms"]["G2a_4b_wt_nrem_pcwsc_drq"] = arm
        edit_json(rdir / "stage_g2_quant_rem.json", _mut, rdir)

    def m06_break_post_g2_zero_drift(rdir: Path, _prereg: Path) -> None:
        edit_json(rdir / "stage_g2_quant_rem.json", lambda o: o.__setitem__("post_g2_zero_drift_verified", False), rdir)

    def m07_corrupt_usws_exact_q(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["combinatorial_reference"]["exact_uniform_pair_frac"] = "7/2031"
        edit_json(rdir / "stage_g1_usws_moe.json", _mut, rdir)

    def m08_corrupt_usws_layer_reagg(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["per_layer"][0]["rho_bin_fiedler_oos"] = 0.9900
        edit_json(rdir / "stage_g1_usws_moe.json", _mut, rdir)

    def m09_strip_nvml_pue_disclaimer(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["nvml_snapshot"]["methodology_disclaimer"] = "GPU power measured."
        edit_json(rdir / "stage_g2_quant_rem.json", _mut, rdir)
        edit_json(
            rdir / "summary.json",
            lambda o: o["nvml_telemetry"]["stage_g2_h200_continuation"].__setitem__(
                "methodology_disclaimer", "GPU power measured."
            ),
            rdir,
        )

    def m10_break_nvml_reciprocal(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["nvml_snapshot"]["energy_j_per_tok"] = 99.0
        edit_json(rdir / "stage_g0_baseline.json", _mut, rdir)
        edit_json(
            rdir / "summary.json",
            lambda o: o["nvml_telemetry"]["stage_g0_a100"].__setitem__("energy_j_per_tok", 99.0),
            rdir,
        )

    def m11_inject_host_path_leak(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["stage_g3_disposition"] = "Saved under /" + "home/alice/secret_run"
        edit_json(rdir / "hf_job_execution_metadata.json", _mut, rdir)

    def m12_forge_deferred_g3_as_verified(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["gate_verdicts"]["G3c_adaptive_passband_defense"] = "VERIFIED"
        edit_json(rdir / "summary.json", _mut, rdir)

    def m13_exceed_budget_cap(rdir: Path, _prereg: Path) -> None:
        def _mut(o: dict) -> None:
            o["total_cloud_spend_usd"] = 12.50
        edit_json(rdir / "hf_job_execution_metadata.json", _mut, rdir)

    receipt_mutants: list[tuple[str, Callable[[Path, Path], None]]] = [
        ("M01_corrupt_sha256sums", m01_corrupt_sha256sums),
        ("M02_prereg_hash_drift", m02_prereg_hash_drift),
        ("M03_inflate_fwht_kld", m03_inflate_fwht_kld),
        ("M04_tamper_falsified_verdict", m04_tamper_falsified_verdict),
        ("M05_inject_p1c_violation", m05_inject_p1c_violation),
        ("M06_break_post_g2_zero_drift", m06_break_post_g2_zero_drift),
        ("M07_corrupt_usws_exact_q", m07_corrupt_usws_exact_q),
        ("M08_corrupt_usws_layer_reagg", m08_corrupt_usws_layer_reagg),
        ("M09_strip_nvml_pue_disclaimer", m09_strip_nvml_pue_disclaimer),
        ("M10_break_nvml_reciprocal", m10_break_nvml_reciprocal),
        ("M11_inject_host_path_leak", m11_inject_host_path_leak),
        ("M12_forge_deferred_g3_as_verified", m12_forge_deferred_g3_as_verified),
        ("M13_exceed_budget_cap", m13_exceed_budget_cap),
    ]

    killed: list[dict[str, str]] = []
    survived: list[str] = []

    for m_name, mut_fn in receipt_mutants:
        with tempfile.TemporaryDirectory(prefix="mut_gemma4_26b_") as td:
            td_p = Path(td)
            r_copy = td_p / "receipts"
            shutil.copytree(receipts_dir, r_copy)
            p_copy = td_p / prereg_path.name
            shutil.copy2(prereg_path, p_copy)
            mut_fn(r_copy, p_copy)
            try:
                verify_all(receipts_dir=r_copy, prereg_path=p_copy, expected_prereg_sha=EXPECTED_PREREG_SHA256)
                survived.append(m_name)
            except VerificationError as exc:
                killed.append({"mutant": m_name, "error": str(exc)[:140]})

    # M14: AST bare-assert mutant
    with tempfile.TemporaryDirectory(prefix="mut_ast_gemma4_26b_") as td:
        td_p = Path(td)
        (td_p / "bad_sample.py").write_text("def f(x):\n    assert x > 0\n    return x\n", encoding="utf-8")
        try:
            verify_zero_bare_asserts(td_p)
            survived.append("M14_bare_assert_ast")
        except VerificationError as exc:
            killed.append({"mutant": "M14_bare_assert_ast", "error": str(exc)[:140]})

    total = len(receipt_mutants) + 1
    if survived:
        raise RuntimeError(f"Mutants survived ({len(survived)}/{total}): {survived}")

    return {
        "status": "PASS",
        "mutants_killed": len(killed),
        "mutants_total": total,
        "kill_rate_pct": round(100.0 * len(killed) / float(total), 2),
        "details": killed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 14-mutant verification test suite.")
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    args = parser.parse_args()
    res = run_mutants(receipts_dir=args.receipts_dir, prereg_path=args.prereg)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
