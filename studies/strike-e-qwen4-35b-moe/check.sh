#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${STUDY_DIR}"

echo "[1/5] Checking zero bare asserts and syntax across all Python files..."
python3 -I -B - <<'PY'
import ast
from pathlib import Path

py_files = sorted(Path("python").glob("*.py"))
if not py_files:
    raise SystemExit("No Python files found under python/")
for pf in py_files:
    tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
    bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if bare:
        raise SystemExit(f"Bare assert(s) found in {pf}: lines {bare}")
print(f"OK: {len(py_files)} Python files parsed cleanly with 0 bare asserts.")
PY

echo "[2/5] Verifying SHA256SUMS manifest..."
sha256sum -c SHA256SUMS

echo "[3/5] Running 3-mode isolated verifier parity (-I -B, -I -O -B, -I -B -W error)..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

python3 -I -B python/verify_strike_e_receipts.py --json > "${TMP_DIR}/v1.json"
python3 -I -O -B python/verify_strike_e_receipts.py --json > "${TMP_DIR}/v2.json"
python3 -I -B -W error python/verify_strike_e_receipts.py --json > "${TMP_DIR}/v3.json"
cmp -s "${TMP_DIR}/v1.json" "${TMP_DIR}/v2.json"
cmp -s "${TMP_DIR}/v1.json" "${TMP_DIR}/v3.json"
echo "OK: 3-mode isolated verifier outputs are byte-identical."

echo "[4/5] Running 3-mode isolated adversarial tamper + AST mutant suite..."
python3 -I -B python/test_mutants.py > "${TMP_DIR}/m1.json"
python3 -I -O -B python/test_mutants.py > "${TMP_DIR}/m2.json"
python3 -I -B -W error python/test_mutants.py > "${TMP_DIR}/m3.json"
cmp -s "${TMP_DIR}/m1.json" "${TMP_DIR}/m2.json"
cmp -s "${TMP_DIR}/m1.json" "${TMP_DIR}/m3.json"
cat "${TMP_DIR}/m1.json"

echo "[5/5] Confirming zero __pycache__ artifacts..."
if find "${STUDY_DIR}" -name "__pycache__" -o -name "*.pyc" | grep -q .; then
    echo "ERROR: Found stray bytecode artifacts" >&2
    exit 1
fi
echo "ALL STRIKE E OFFLINE CHECKS PASSED."
