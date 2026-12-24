#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "[1/5] Checking zero bare asserts in verifier..."
python3 -I -B - << 'PY'
import ast, pathlib, sys
src = pathlib.Path("python/verify_sleep_part2_receipts.py").read_text(encoding="utf-8")
tree = ast.parse(src)
asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
if asserts:
    sys.stderr.write(f"Bare assert found at lines: {asserts}\n")
    raise SystemExit(1)
print("OK: 0 bare asserts")
PY

echo "[2/5] Checking SHA256SUMS..."
sha256sum -c SHA256SUMS

echo "[3/5] Running 3-mode isolated verifier parity (-I -B, -I -O -B, -I -B -W error)..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

python3 -I -B python/verify_sleep_part2_receipts.py > "${TMP_DIR}/v1.json"
python3 -I -O -B python/verify_sleep_part2_receipts.py > "${TMP_DIR}/v2.json"
python3 -I -B -W error python/verify_sleep_part2_receipts.py > "${TMP_DIR}/v3.json"
cmp -s "${TMP_DIR}/v1.json" "${TMP_DIR}/v2.json"
cmp -s "${TMP_DIR}/v1.json" "${TMP_DIR}/v3.json"
echo "OK: 3-mode verifier output byte-identical"

echo "[4/5] Running 3-mode adversarial AST + receipt mutation suite..."
python3 -I -B python/verify_sleep_part2_receipts.py --mutation-test > "${TMP_DIR}/m1.json"
python3 -I -O -B python/verify_sleep_part2_receipts.py --mutation-test > "${TMP_DIR}/m2.json"
python3 -I -B -W error python/verify_sleep_part2_receipts.py --mutation-test > "${TMP_DIR}/m3.json"
cmp -s "${TMP_DIR}/m1.json" "${TMP_DIR}/m2.json"
cmp -s "${TMP_DIR}/m1.json" "${TMP_DIR}/m3.json"
cat "${TMP_DIR}/m1.json"

echo "[5/5] Verifying clean bytecode-free study tree..."
if find . -name "__pycache__" -o -name "*.pyc" | grep -q .; then
    echo "ERROR: bytecode artifacts found" >&2
    exit 1
fi
echo "ALL CHECKS PASSED"
