#!/usr/bin/env python3
"""Negative mutation tests proving verify_siligemma4_26b_receipts.py fails closed."""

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

from verify_siligemma4_26b_receipts import VerificationError, verify_receipts  # noqa: E402


def run_mutant(
    base_receipts: Path,
    name: str,
    mutate_fn: Callable[[Path], None],
) -> None:
    with tempfile.TemporaryDirectory(prefix="sg4_26b_mut_") as td:
        tmp_study = Path(td)
        tmp_rec = tmp_study / "receipts"
        shutil.copytree(base_receipts, tmp_rec)
        mutate_fn(tmp_rec)
        try:
            verify_receipts(tmp_rec, study_dir=tmp_study)
        except VerificationError:
            return
        raise RuntimeError(f"Mutant {name!r} was NOT caught by verify_siligemma4_26b_receipts.py!")


def _edit_json(path: Path, fn: Callable[[dict], None]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    study_dir = SCRIPT_DIR.parent
    receipts_dir = study_dir / "receipts"

    # Baseline must pass cleanly
    verify_receipts(receipts_dir, study_dir=study_dir)

    mutants: list[tuple[str, Callable[[Path], None]]] = [
        (
            "kld_above_gate",
            lambda r: (
                _edit_json(
                    r / "evaluation_receipt.json",
                    lambda d: d["cold_subprocess_verification"]["wt2_disjoint_test"].__setitem__("wt2_kld_mean", 0.066),
                ),
                _edit_json(
                    r / "cold_verify_result.json",
                    lambda d: d["wt2_disjoint_test"].__setitem__("wt2_kld_mean", 0.066),
                ),
            ),
        ),
        (
            "vram_above_16gib",
            lambda r: (
                _edit_json(
                    r / "evaluation_receipt.json",
                    lambda d: d["cold_subprocess_verification"].__setitem__("resident_vram_gib", 16.25),
                ),
                _edit_json(
                    r / "cold_verify_result.json",
                    lambda d: d.__setitem__("resident_vram_gib", 16.25),
                ),
            ),
        ),
        (
            "cal_eval_overlap_nonzero",
            lambda r: _edit_json(
                r / "evaluation_receipt.json",
                lambda d: d["disjoint_splits"].__setitem__("cal_eval_overlap", 1),
            ),
        ),
        (
            "wt_nrem_enabled",
            lambda r: _edit_json(
                r / "evaluation_receipt.json",
                lambda d: d["quantization_config"].__setitem__("wt_nrem_applied", True),
            ),
        ),
        (
            "rem_enabled",
            lambda r: _edit_json(
                r / "evaluation_receipt.json",
                lambda d: d["quantization_config"].__setitem__("rem_applied", True),
            ),
        ),
        (
            "quantized_router",
            lambda r: (
                _edit_json(
                    r / "evaluation_receipt.json",
                    lambda d: d["cold_subprocess_verification"]["structure"].__setitem__("bf16_routers", 29),
                ),
                _edit_json(
                    r / "cold_verify_result.json",
                    lambda d: d["structure"].__setitem__("bf16_routers", 29),
                ),
            ),
        ),
        (
            "triton_parity_drift",
            lambda r: (
                _edit_json(
                    r / "evaluation_receipt.json",
                    lambda d: d["cold_subprocess_verification"]["triton_vs_pytorch_parity"].__setitem__("moe_l0_max_abs", 0.12),
                ),
                _edit_json(
                    r / "cold_verify_result.json",
                    lambda d: d["triton_vs_pytorch_parity"].__setitem__("moe_l0_max_abs", 0.12),
                ),
            ),
        ),
        (
            "ocr_below_11_of_12",
            lambda r: _edit_json(
                r / "cold_verify_result.json",
                lambda d: d["highres_ocr_12"].__setitem__("correct", 10),
            ),
        ),
        (
            "nvml_unknown_bits_nonzero",
            lambda r: _edit_json(
                r / "evaluation_receipt.json",
                lambda d: d["nvml_telemetry"]["decode_window_triton"].__setitem__("unknown_bits", "0x4"),
            ),
        ),
        (
            "missing_nvml_disclaimer",
            lambda r: _edit_json(
                r / "evaluation_receipt.json",
                lambda d: d["nvml_telemetry"].__setitem__("disclaimer", "shortened"),
            ),
        ),
        (
            "private_repo_flag",
            lambda r: _edit_json(
                r / "hub_publish_receipt.json",
                lambda d: d.__setitem__("private", True),
            ),
        ),
        (
            "host_path_leak",
            lambda r: (r / "leaked_note.txt").write_text(
                "saved under " + "/" + "home" + "/example/model\n",
                encoding="utf-8",
            ),
        ),
    ]

    for name, mutate_fn in mutants:
        run_mutant(receipts_dir, name, mutate_fn)

    print(f"ALL {len(mutants)}/{len(mutants)} NEGATIVE MUTANTS CAUGHT FAIL-CLOSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
