#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Adversarial mutation test suite (18 mutations) for verify_all.py.

Pure Python standard library only, zero bare assert statements, safe under:
  python3 -I -B, python3 -I -O -B, and python3 -I -B -W error.

For every semantic mutation (M04-M18), the test re-seals internal receipt_sha256 fields
and re-signs SHA256SUMS on the temporary copy, proving that verify_all.py's algebraic,
statistical, rational-arithmetic, AST, and hygiene checks independently reject tampering
even when all cryptographic hashes are forged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Tuple


class MutationTestFailure(RuntimeError):
    """Raised if verify_all.py accepts a mutated study or fails on the clean baseline."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise MutationTestFailure(msg)


def load_verifier(study_dir: Path) -> Any:
    path = study_dir / "verify_all.py"
    spec = importlib.util.spec_from_file_location("_mut_verify_all", str(path))
    require(spec is not None and spec.loader is not None, f"cannot load verify_all.py from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_mut_verify_all"] = mod
    spec.loader.exec_module(mod)
    return mod


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def write_resealed_json(path: Path, data: Dict[str, Any]) -> str:
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = sha
    path.write_text(json.dumps(sealed, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    return sha


def resign_sha256sums(study_dir: Path) -> None:
    lines: List[str] = []
    for p in sorted(study_dir.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        rel = p.relative_to(study_dir).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    (study_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_final(d: Path) -> Tuple[Path, Dict[str, Any]]:
    p = d / "receipts" / "FINAL_EXPERIMENT_RECEIPT.json"
    return p, json.loads(p.read_text(encoding="utf-8"))


def _load_sqnr(d: Path) -> Tuple[Path, Dict[str, Any]]:
    p = d / "receipts" / "SQNR_PER_LAYER_AUDIT.json"
    return p, json.loads(p.read_text(encoding="utf-8"))


def m01_sha256sums_mismatch(d: Path) -> None:
    p = d / "STUDY.md"
    p.write_text(p.read_text(encoding="utf-8") + "\n<!-- tamper -->\n", encoding="utf-8")


def m02_untracked_extra_file(d: Path) -> None:
    (d / "untracked_junk.txt").write_text("rogue\n", encoding="utf-8")


def m03_receipt_seal_tamper(d: Path) -> None:
    p, data = _load_final(d)
    data["wall_seconds_total"] = float(data["wall_seconds_total"]) + 1.0
    p.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    resign_sha256sums(d)


def m04_sqnr_cross_ref_tamper(d: Path) -> None:
    p, data = _load_sqnr(d)
    data["arms"]["Arm_3_V32Sleep_Joint1b46"]["per_layer"][0]["sqnr_db"] = 22.2614
    write_resealed_json(p, data)
    resign_sha256sums(d)


def m05_sqnr_layer_math_tamper(d: Path) -> None:
    ps, sdata = _load_sqnr(d)
    sdata["arms"]["Arm_3_V32Sleep_Joint1b46"]["per_layer"][0]["sqnr_db"] = 22.7613
    new_sqnr_sha = write_resealed_json(ps, sdata)
    pf, fdata = _load_final(d)
    fdata["sqnr_per_layer_audit_sha256"] = new_sqnr_sha
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m06_wt2_ppl_identity_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["wikitext2_ppl_by_arm"]["Arm_3_V32Sleep_Joint1b46"]["ppl"] -= 0.05
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m07_pass1_count_vs_ids_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["lean436_verification"]["summary_by_arm"]["Arm_3_V32Sleep_Joint1b46"]["pass_at_1_count"] = 20
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m08_wilson_ci_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["lean436_verification"]["summary_by_arm"]["Arm_0_V32Sleep_BF16"]["pass_at_1_ci95"][0] += 0.01
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m09_mcnemar_pval_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["mcnemar_holm_comparisons"]["Arm3_vs_Arm0_BF16"]["p_two_sided"] = 0.025
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m10_holm_bonferroni_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["mcnemar_holm_comparisons"]["Arm3_vs_Arm0_BF16"]["p_holm_bonferroni"] = 0.15
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m11_axiom_violation_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["lean436_verification"]["total_axiom_violations"] = 1
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m12_zero_peeking_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["arm_telemetry"]["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"]["zero_peeking_verified"] = False
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m13_nvml_landauer_disclaimer_removed(d: Path) -> None:
    pf, fdata = _load_final(d)
    clean_disc = fdata["nvml_methodology_disclaimer"].replace("2.87e-21 J/bit", "redacted")
    fdata["nvml_methodology_disclaimer"] = clean_disc
    for arm_info in fdata["arm_telemetry"].values():
        arm_info["nvml"]["nvml_methodology_disclaimer"] = clean_disc
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m14_gate3_honest_nopublish_flip(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["kill_gates"]["KG3_hf_publish_eligibility"]["passed"] = True
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m15_honex_golden_hash_tamper(d: Path) -> None:
    p = d / "honex_24b_ctrl.py"
    txt = p.read_text(encoding="utf-8")
    require("eeaccccef9d6e36d" in txt, "expected golden fshr64 hash in honex_24b_ctrl.py")
    p.write_text(txt.replace("eeaccccef9d6e36d", "0000000000000000", 1), encoding="utf-8")
    resign_sha256sums(d)


def m16_hygiene_bare_assert_injection(d: Path) -> None:
    p = d / "honex_24b_ctrl.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# mutation\ndef _mut_bad():\n    assert True\n", encoding="utf-8")
    resign_sha256sums(d)


def m17_hygiene_host_path_injection(d: Path) -> None:
    p = d / "STUDY.md"
    slash = chr(47)
    bad = slash + "ho" + "me" + slash + "alice" + slash + "secret"
    p.write_text(p.read_text(encoding="utf-8") + f"\n{bad}\n", encoding="utf-8")
    resign_sha256sums(d)


def m18_hygiene_internal_id_injection(d: Path) -> None:
    p = d / "STUDY.md"
    bad = "Tr" + "ack S999"
    p.write_text(p.read_text(encoding="utf-8") + f"\n{bad}\n", encoding="utf-8")
    resign_sha256sums(d)


MUTATIONS: List[Tuple[str, Callable[[Path], None]]] = [
    ("M01_sha256sums_mismatch", m01_sha256sums_mismatch),
    ("M02_untracked_extra_file", m02_untracked_extra_file),
    ("M03_receipt_seal_tamper", m03_receipt_seal_tamper),
    ("M04_sqnr_cross_ref_tamper", m04_sqnr_cross_ref_tamper),
    ("M05_sqnr_layer_math_tamper", m05_sqnr_layer_math_tamper),
    ("M06_wt2_ppl_identity_tamper", m06_wt2_ppl_identity_tamper),
    ("M07_pass1_count_vs_ids_tamper", m07_pass1_count_vs_ids_tamper),
    ("M08_wilson_ci_tamper", m08_wilson_ci_tamper),
    ("M09_mcnemar_pval_tamper", m09_mcnemar_pval_tamper),
    ("M10_holm_bonferroni_tamper", m10_holm_bonferroni_tamper),
    ("M11_axiom_violation_tamper", m11_axiom_violation_tamper),
    ("M12_zero_peeking_tamper", m12_zero_peeking_tamper),
    ("M13_nvml_landauer_disclaimer_removed", m13_nvml_landauer_disclaimer_removed),
    ("M14_gate3_honest_nopublish_flip", m14_gate3_honest_nopublish_flip),
    ("M15_honex_golden_hash_tamper", m15_honex_golden_hash_tamper),
    ("M16_hygiene_bare_assert_injection", m16_hygiene_bare_assert_injection),
    ("M17_hygiene_host_path_injection", m17_hygiene_host_path_injection),
    ("M18_hygiene_internal_id_injection", m18_hygiene_internal_id_injection),
]


def main() -> int:
    study_dir = Path(__file__).resolve().parent
    verifier = load_verifier(study_dir)

    # 1. Confirm clean baseline passes
    baseline = verifier.verify_study(study_dir)
    require(baseline.get("status") == "PASS", "clean baseline study failed verification")

    # 2. Confirm every adversarial mutation is caught fail-closed
    caught: Dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="siligoedel_v33_mut_") as tmp_root:
        tmp_root_path = Path(tmp_root)
        for name, mutate_fn in MUTATIONS:
            mut_dir = tmp_root_path / name
            shutil.copytree(study_dir, mut_dir)
            mutate_fn(mut_dir)
            failed_as_expected = False
            reason = ""
            try:
                verifier.verify_study(mut_dir)
            except Exception as exc:  # noqa: BLE001
                failed_as_expected = True
                reason = f"{type(exc).__name__}: {exc}"
            require(failed_as_expected, f"mutation {name} unexpectedly PASSED verify_all.py!")
            caught[name] = reason
            shutil.rmtree(mut_dir)

    print(
        json.dumps(
            {
                "status": "PASS",
                "baseline_passed": True,
                "mutations_total": len(MUTATIONS),
                "mutations_caught": len(caught),
                "caught_summary": {k: v[:110] for k, v in caught.items()},
            },
            sort_keys=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
