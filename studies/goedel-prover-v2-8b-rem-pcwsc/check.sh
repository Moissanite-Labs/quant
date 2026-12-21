#!/usr/bin/env bash
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$STUDY_DIR"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE="1"

echo "[1/5] Checking AST zero bare assert statements across python/*.py ..."
python3 -I -B - <<'PY'
import ast
from pathlib import Path

bad = []
for p in sorted(Path("python").glob("*.py")):
    tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            bad.append(f"{p}:{node.lineno}")
if bad:
    raise SystemExit(f"Bare assert(s) found: {bad}")
print("AST_ZERO_BARE_ASSERTS_OK")
PY

echo "[2/5] Checking SHA256SUMS integrity ..."
sha256sum -c SHA256SUMS

echo "[3/5] Checking 3-mode isolated grader selftest & offline verifier byte-parity ..."
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

python3 -I -B python/grade_lean_candidates.py --selftest > "$tmp_dir/g1.txt"
python3 -I -O -B python/grade_lean_candidates.py --selftest > "$tmp_dir/g2.txt"
python3 -I -B -W error python/grade_lean_candidates.py --selftest > "$tmp_dir/g3.txt"
cmp -s "$tmp_dir/g1.txt" "$tmp_dir/g2.txt"
cmp -s "$tmp_dir/g1.txt" "$tmp_dir/g3.txt"

python3 -I -B python/verify_goedel_rem_pcwsc_receipts.py --study-dir "$STUDY_DIR" --out "$tmp_dir/v1.json" > "$tmp_dir/vo1.txt"
python3 -I -O -B python/verify_goedel_rem_pcwsc_receipts.py --study-dir "$STUDY_DIR" --out "$tmp_dir/v2.json" > "$tmp_dir/vo2.txt"
python3 -I -B -W error python/verify_goedel_rem_pcwsc_receipts.py --study-dir "$STUDY_DIR" --out "$tmp_dir/v3.json" > "$tmp_dir/vo3.txt"
cmp -s "$tmp_dir/v1.json" "$tmp_dir/v2.json"
cmp -s "$tmp_dir/v1.json" "$tmp_dir/v3.json"
cmp -s "$tmp_dir/vo1.txt" "$tmp_dir/vo2.txt"
cmp -s "$tmp_dir/vo1.txt" "$tmp_dir/vo3.txt"
echo "VERIFIER_3MODE_BYTE_PARITY_OK"

if python3 -I -B -c "import torch, numpy" >/dev/null 2>&1; then
  echo "[3b/5] Torch detected: running 3-mode isolated GPU runner --cpu-selftest ..."
  python3 -I -B python/run_d1_d2_goedel_rem_pcwsc.py --cpu-selftest >/dev/null
  python3 -I -O -B python/run_d1_d2_goedel_rem_pcwsc.py --cpu-selftest >/dev/null
  python3 -I -B -W error python/run_d1_d2_goedel_rem_pcwsc.py --cpu-selftest >/dev/null
  echo "RUNNER_CPU_SELFTEST_3MODE_OK"
else
  echo "[3b/5] Torch not installed in CI env: skipping optional torch --cpu-selftest (offline receipt suite ran in full)"
fi

echo "[4/5] Running 3-mode isolated 100%-killed tamper & AST mutation suite ..."
python3 -I -B python/test_mutants.py > "$tmp_dir/m1.json"
python3 -I -O -B python/test_mutants.py > "$tmp_dir/m2.json"
python3 -I -B -W error python/test_mutants.py > "$tmp_dir/m3.json"
cmp -s "$tmp_dir/m1.json" "$tmp_dir/m2.json"
cmp -s "$tmp_dir/m1.json" "$tmp_dir/m3.json"
echo "MUTANT_SUITE_3MODE_100PCT_KILLED_OK"

echo "[5/5] Checking zero __pycache__ / *.pyc / model weights ..."
if find "$STUDY_DIR" \( -name "__pycache__" -o -name "*.pyc" -o -name "*.safetensors" -o -name "*.bin" -o -name "*.pt" \) | grep -q .; then
  echo "ERROR: Forbidden cache or binary weight artifact detected!" >&2
  exit 1
fi
echo "ALL_5_GATES_PASS"
