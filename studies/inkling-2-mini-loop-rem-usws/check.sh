#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "[1/6] Checking zero bare asserts across all study Python files..."
python3 -I -B - << 'PY'
import ast, pathlib, sys
py_files = sorted(pathlib.Path("python").glob("*.py"))
if not py_files:
    sys.stderr.write("No Python files found under python/\n")
    raise SystemExit(1)
for p in py_files:
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if asserts:
        sys.stderr.write(f"Bare assert found in {p} at lines: {asserts}\n")
        raise SystemExit(1)
print(f"OK: 0 bare asserts across {len(py_files)} Python files")
PY

echo "[2/6] Running B2 pure-Python controller selftest..."
python3 -I -B python/run_b2_schmitt_pac_commandcode.py --selftest > /dev/null
echo "OK: B2 selftest passed"

echo "[3/6] Checking SHA256SUMS..."
sha256sum -c SHA256SUMS

echo "[4/6] Running 3-mode isolated verifier parity (-I -B, -I -O -B, -I -B -W error)..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

python3 -I -B python/verify_inkling2_receipts.py > "${TMP_DIR}/v1.json"
python3 -I -O -B python/verify_inkling2_receipts.py > "${TMP_DIR}/v2.json"
python3 -I -B -W error python/verify_inkling2_receipts.py > "${TMP_DIR}/v3.json"
cmp -s "${TMP_DIR}/v1.json" "${TMP_DIR}/v2.json"
cmp -s "${TMP_DIR}/v1.json" "${TMP_DIR}/v3.json"
echo "OK: 3-mode verifier output byte-identical"

echo "[5/6] Running 3-mode adversarial AST + receipt tamper mutation suite..."
python3 -I -B python/test_mutants.py > "${TMP_DIR}/m1.json"
python3 -I -O -B python/test_mutants.py > "${TMP_DIR}/m2.json"
python3 -I -B -W error python/test_mutants.py > "${TMP_DIR}/m3.json"
cmp -s "${TMP_DIR}/m1.json" "${TMP_DIR}/m2.json"
cmp -s "${TMP_DIR}/m1.json" "${TMP_DIR}/m3.json"
cat "${TMP_DIR}/m1.json"

echo "[6/6] Verifying clean bytecode-free study tree..."
if find . -name "__pycache__" -o -name "*.pyc" | grep -q .; then
    echo "ERROR: bytecode artifacts found" >&2
    exit 1
fi
echo "ALL CHECKS PASSED"
