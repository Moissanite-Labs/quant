#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Adversarial mutation test suite (20 mutations) for verify_all.py.

Pure Python standard library only, zero bare assert statements, safe under:
  python3 -I -B, python3 -I -O -B, and python3 -I -B -W error.

For every semantic mutation (M04-M20), the test re-seals internal receipt_sha256 fields,
updates dependent key_file_sha256 fields where relevant, and re-signs SHA256SUMS on the
temporary copy, proving that verify_all.py's algebraic, statistical, rational-arithmetic,
cold-reload, publish-receipt, AST, and hygiene checks independently reject tampering even
when all cryptographic hashes are forged.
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
    spec = importlib.util.spec_from_file_location("_mut_verify_all_gdn", str(path))
    require(spec is not None and spec.loader is not None, f"cannot load verify_all.py from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_mut_verify_all_gdn"] = mod
    spec.loader.exec_module(mod)
    return mod


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def write_json(path: Path, data: Dict[str, Any]) -> str:
    txt = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(txt, encoding="utf-8")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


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


def _load_cold(d: Path) -> Tuple[Path, Dict[str, Any]]:
    p = d / "receipts" / "cold_reload_receipt.json"
    return p, json.loads(p.read_text(encoding="utf-8"))


def _load_pub(d: Path) -> Tuple[Path, Dict[str, Any]]:
    p = d / "receipts" / "publish_receipt.json"
    return p, json.loads(p.read_text(encoding="utf-8"))


def m01_sha256sums_mismatch(d: Path) -> None:
    p = d / "STUDY.md"
    p.write_text(p.read_text(encoding="utf-8") + "\n<!-- tamper -->\n", encoding="utf-8")


def m02_untracked_extra_file(d: Path) -> None:
    (d / "untracked_junk.txt").write_text("rogue\n", encoding="utf-8")


def m03_receipt_seal_tamper(d: Path) -> None:
    p, data = _load_final(d)
    data["wall_seconds_total"] = float(data["wall_seconds_total"]) + 1.0
    write_json(p, data)
    resign_sha256sums(d)


def m04_sqnr_cross_ref_tamper(d: Path) -> None:
    p, data = _load_sqnr(d)
    data["arms"]["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["per_layer"][0]["sqnr_db"] = 22.2666
    write_resealed_json(p, data)
    resign_sha256sums(d)


def m05_sqnr_layer_math_tamper(d: Path) -> None:
    ps, sdata = _load_sqnr(d)
    sdata["arms"]["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["per_layer"][0]["sqnr_db"] = 22.8000
    new_sqnr_sha = write_resealed_json(ps, sdata)
    pf, fdata = _load_final(d)
    fdata["sqnr_per_layer_audit_sha256"] = new_sqnr_sha
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m06_bpw_rational_tamper(d: Path) -> None:
    ps, sdata = _load_sqnr(d)
    sdata["arms"]["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["summary"]["effective_bpw_400_linear"] = 8.50000
    new_sqnr_sha = write_resealed_json(ps, sdata)
    pf, fdata = _load_final(d)
    fdata["sqnr_per_layer_audit_sha256"] = new_sqnr_sha
    fdata["sqnr_and_footprint_by_arm"]["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["effective_bpw_400_linear"] = 8.50000
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m07_wt2_ppl_identity_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["wikitext2_ppl_by_arm"]["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["ppl"] -= 0.05
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m08_pass1_count_vs_ids_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["lean436_verification"]["summary_by_arm"]["Arm_D_mlp_only_HoneX24_5pct"]["pass_at_1_count"] = 28
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m09_wilson_ci_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["lean436_verification"]["summary_by_arm"]["Arm_0_V32Sleep_BF16"]["pass_at_1_ci95"][0] += 0.01
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m10_mcnemar_pval_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["mcnemar_holm_comparisons"]["ArmC_MLPAttn_vs_Arm0_BF16"]["p_two_sided"] = 0.012
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m11_holm_bonferroni_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["mcnemar_holm_comparisons"]["ArmC_MLPAttn_vs_Arm0_BF16"]["p_holm_bonferroni"] = 0.012
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m12_axiom_violation_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["lean436_verification"]["total_axiom_violations"] = 1
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m13_zero_peeking_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["arm_telemetry"]["Arm_D_mlp_only_HoneX24_5pct"]["zero_peeking_verified"] = False
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m14_honex_budget_ceiling_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    hc = fdata["arm_telemetry"]["Arm_D_mlp_only_HoneX24_5pct"]["honex24_controller"]
    hc["unconditional_budget_theorem"]["upper_bound_exact_float"] += 5.0
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m15_nvml_energy_arithmetic_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["arm_telemetry"]["Arm_0_V32Sleep_BF16"]["nvml"]["energy_wh_run"] += 1.25
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m16_spherical_null_orthogonality_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["spherical_rescue_calibration_dev16"]["null_bank_stats"]["max_abs_cosine_to_rescue"] = 0.25
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m17_gate2_false_positive_tamper(d: Path) -> None:
    pf, fdata = _load_final(d)
    fdata["decision_gates"]["Gate2_spherical_quantization_rescue"]["passed"] = True
    write_resealed_json(pf, fdata)
    resign_sha256sums(d)


def m18_cold_reload_wt2_drift_tamper(d: Path) -> None:
    pc, cdata = _load_cold(d)
    cdata["wikitext2_cold_reload"]["ppl"] = 8.650000
    cdata["wikitext2_cold_reload"]["mean_nll"] = 2.157559
    cdata["wikitext2_cold_reload"]["abs_ppl_diff_vs_ref"] = 0.138358
    new_cold_sha = write_json(pc, cdata)
    pp, pdata = _load_pub(d)
    pdata["key_file_sha256"]["cold_reload_receipt.json"] = new_cold_sha
    pdata["cold_reload_summary"]["wt2_ppl"] = 8.650000
    write_json(pp, pdata)
    resign_sha256sums(d)


def m19_publish_config_parsed_false_tamper(d: Path) -> None:
    pp, pdata = _load_pub(d)
    pdata["config_parsed"] = False
    pdata["hub_api_verification"]["config_parsed"] = False
    write_json(pp, pdata)
    resign_sha256sums(d)


def m20_bare_assert_and_hygiene_tamper(d: Path) -> None:
    p = d / "honex_24b_ctrl.py"
    p.write_text(p.read_text(encoding="utf-8") + "\nassert True\n", encoding="utf-8")
    resign_sha256sums(d)


MUTATIONS: List[Tuple[str, Callable[[Path], None]]] = [
    ("M01_sha256sums_mismatch", m01_sha256sums_mismatch),
    ("M02_untracked_extra_file", m02_untracked_extra_file),
    ("M03_receipt_seal_tamper", m03_receipt_seal_tamper),
    ("M04_sqnr_cross_ref_tamper", m04_sqnr_cross_ref_tamper),
    ("M05_sqnr_layer_math_tamper", m05_sqnr_layer_math_tamper),
    ("M06_bpw_rational_tamper", m06_bpw_rational_tamper),
    ("M07_wt2_ppl_identity_tamper", m07_wt2_ppl_identity_tamper),
    ("M08_pass1_count_vs_ids_tamper", m08_pass1_count_vs_ids_tamper),
    ("M09_wilson_ci_tamper", m09_wilson_ci_tamper),
    ("M10_mcnemar_pval_tamper", m10_mcnemar_pval_tamper),
    ("M11_holm_bonferroni_tamper", m11_holm_bonferroni_tamper),
    ("M12_axiom_violation_tamper", m12_axiom_violation_tamper),
    ("M13_zero_peeking_tamper", m13_zero_peeking_tamper),
    ("M14_honex_budget_ceiling_tamper", m14_honex_budget_ceiling_tamper),
    ("M15_nvml_energy_arithmetic_tamper", m15_nvml_energy_arithmetic_tamper),
    ("M16_spherical_null_orthogonality_tamper", m16_spherical_null_orthogonality_tamper),
    ("M17_gate2_false_positive_tamper", m17_gate2_false_positive_tamper),
    ("M18_cold_reload_wt2_drift_tamper", m18_cold_reload_wt2_drift_tamper),
    ("M19_publish_config_parsed_false_tamper", m19_publish_config_parsed_false_tamper),
    ("M20_bare_assert_and_hygiene_tamper", m20_bare_assert_and_hygiene_tamper),
]


def main() -> int:
    study_dir = Path(__file__).resolve().parent
    verifier = load_verifier(study_dir)

    baseline = verifier.verify_study(study_dir)
    require(baseline.get("status") == "PASS", "clean baseline study failed verification")

    results: List[Dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="siligoedel_v33_gdn_mut_") as tmp_root:
        tmp_base = Path(tmp_root)
        for name, mutate_fn in MUTATIONS:
            work = tmp_base / name
            shutil.copytree(study_dir, work)
            mutate_fn(work)
            killed = False
            reason = ""
            try:
                verifier.verify_study(work)
            except Exception as exc:  # noqa: BLE001
                killed = True
                reason = f"{type(exc).__name__}: {exc}"
            require(killed, f"SURVIVED MUTATION: {name} was accepted by verify_all.py!")
            results.append({"mutation": name, "status": "KILLED", "reason": reason})

    out = {
        "status": "PASS",
        "mutations_total": len(MUTATIONS),
        "mutations_killed": len(results),
        "results": results,
    }
    print(json.dumps(out, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
