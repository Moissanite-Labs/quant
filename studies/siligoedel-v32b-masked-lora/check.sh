#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

sha256sum -c SHA256SUMS

out_b="$(mktemp)"
out_ob="$(mktemp)"
out_we="$(mktemp)"
mut_b="$(mktemp)"
mut_ob="$(mktemp)"
mut_we="$(mktemp)"
trap 'rm -f "${out_b:?}" "${out_ob:?}" "${out_we:?}" "${mut_b:?}" "${mut_ob:?}" "${mut_we:?}"' EXIT

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_study_cpu.py > "$out_b"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_study_cpu.py > "$out_ob"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_study_cpu.py > "$out_we"

cmp -s "$out_b" "$out_ob"
cmp -s "$out_b" "$out_we"
cat "$out_b"

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_study_cpu.py --run-mutants > "$mut_b"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_study_cpu.py --run-mutants > "$mut_ob"
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_study_cpu.py --run-mutants > "$mut_we"

cmp -s "$mut_b" "$mut_ob"
cmp -s "$mut_b" "$mut_we"
cat "$mut_b"

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B grade_v32b_receipts.py --unit-selftest-only
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B grade_v32b_receipts.py --unit-selftest-only
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error grade_v32b_receipts.py --unit-selftest-only

CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B - <<'PY'
import ast
from pathlib import Path

for py_path in sorted(Path(".").glob("*.py")):
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if asserts:
        raise SystemExit(f"bare assert in {py_path}: {asserts}")
print("SYNTAX_AND_NO_BARE_ASSERT=PASS")
PY

echo "SILIGOEDEL_V32B_MASKED_LORA_STUDY_CHECK=PASS"
