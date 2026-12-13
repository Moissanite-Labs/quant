#!/usr/bin/env python3
"""Negative mutation tests proving verify_siliqwen4_v3_receipts.py fails closed."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from verify_siliqwen4_v3_receipts import VerificationError, verify_receipts  # noqa: E402


def run_mutant(
    base_receipts: Path,
    name: str,
    mutate_fn: Callable[[Path], None],
) -> None:
    with tempfile.TemporaryDirectory(prefix="sq4v3_mut_") as td:
        tmp_study = Path(td)
        tmp_rec = tmp_study / "receipts"
        shutil.copytree(base_receipts, tmp_rec)
        mutate_fn(tmp_rec)
        try:
            verify_receipts(tmp_rec, study_dir=tmp_study)
        except VerificationError:
            return
        raise RuntimeError(f"Mutant {name!r} was NOT caught by verify_siliqwen4_v3_receipts.py!")


def _edit_json(path: Path, fn: Callable[[dict], None]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    study_dir = SCRIPT_DIR.parent
    receipts_dir = study_dir / "receipts"

    # Baseline must pass
    verify_receipts(receipts_dir, study_dir=study_dir)

    mutants: list[tuple[str, Callable[[Path], None]]] = [
        (
            "kld_above_target",
            lambda r: (
                _edit_json(r / "evaluation_receipt.json", lambda d: d["cold_subprocess_verification"]["wt2_disjoint_test"].__setitem__("wt2_kld_mean", 0.081)),
                _edit_json(r / "cold_verify_result.json", lambda d: d["wt2_disjoint_test"].__setitem__("wt2_kld_mean", 0.081)),
            ),
        ),
        (
            "cal_eval_overlap_nonzero",
            lambda r: _edit_json(r / "evaluation_receipt.json", lambda d: d["disjoint_splits"].__setitem__("cal_eval_overlap", 1)),
        ),
        (
            "quantized_router",
            lambda r: _edit_json(r / "evaluation_receipt.json", lambda d: d["cold_subprocess_verification"]["structure"].__setitem__("routers_unquantized_bf16", 39)),
        ),
        (
            "nvml_unknown_bits_nonzero",
            lambda r: _edit_json(r / "evaluation_receipt.json", lambda d: d["nvml_telemetry"]["decode_window_triton"].__setitem__("unknown_bits", "0x4")),
        ),
        (
            "missing_nvml_disclaimer",
            lambda r: _edit_json(r / "evaluation_receipt.json", lambda d: d["nvml_telemetry"].__setitem__("disclaimer", "shortened")),
        ),
        (
            "vision_guard_fpr_nonzero",
            lambda r: _edit_json(r / "evaluation_receipt.json", lambda d: d["companion_vision_guard"]["cold_verification"].__setitem__("clean_ocr_fpr_latched", 1)),
        ),
        (
            "missing_pgd_caveat",
            lambda r: _edit_json(r / "evaluation_receipt.json", lambda d: d["companion_vision_guard"]["cold_verification"].__setitem__("white_box_adaptive_pgd_caveat", "100% secure")),
        ),
        (
            "tampered_shard_sha256",
            lambda r: _edit_json(
                r / "hub_publish_receipt.json",
                lambda d: d["verified_shard_sha256"].__setitem__(
                    next(iter(d["verified_shard_sha256"])), "0" * 64
                ),
            ),
        ),
        (
            "parity_drift",
            lambda r: _edit_json(
                r / "evaluation_receipt.json",
                lambda d: d["cold_subprocess_verification"]["upload_run_parity_check"]["wt2_parity"].__setitem__("delta_wt2_ppl", 0.05),
            ),
        ),
        (
            "host_path_leak",
            lambda r: (r / "leaked_note.txt").write_text("built at /home/alice/work\n", encoding="utf-8"),
        ),
    ]

    for name, fn in mutants:
        run_mutant(receipts_dir, name, fn)

    print(f"ALL {len(mutants)}/{len(mutants)} MUTANTS CAUGHT (fail-closed verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
