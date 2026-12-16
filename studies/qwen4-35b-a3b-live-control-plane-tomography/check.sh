#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE="1"

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[1/5] Compiling Python sources into temporary bytecode directory and checking AST (0 bare asserts)..."
python3 -I -B - "${STUDY_DIR}" "${TMP_DIR}" <<'PY'
import ast
import py_compile
import sys
from pathlib import Path

study_dir = Path(sys.argv[1])
tmp_dir = Path(sys.argv[2])

py_files = [
    study_dir / "scripts" / "run_strikeA_qwen4_genjutsu.py",
    study_dir / "scripts" / "run_strikeB_qwen4_genjutsu.py",
    study_dir / "scripts" / "run_strikeC_qwen4_genjutsu.py",
    study_dir / "python" / "verify_gpu_receipts.py",
]

for idx, path in enumerate(py_files):
    if not path.is_file():
        raise SystemExit(f"missing expected Python file: {path}")
    py_compile.compile(str(path), cfile=str(tmp_dir / f"mod_{idx}.pyc"), doraise=True)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    if asserts:
        raise SystemExit(f"bare assert found in {path} at lines {asserts}")

print(f"OK: compiled {len(py_files)} Python files cleanly with 0 bare asserts.")
PY

echo "[2/5] Validating strict RFC-8259 JSON compliance on prereg/ and receipts/..."
python3 -I -B - "${STUDY_DIR}" <<'PY'
import json
import sys
from pathlib import Path

study_dir = Path(sys.argv[1])

def _reject(token: str) -> None:
    raise ValueError(f"forbidden non-RFC8259 constant: {token!r}")

json_files = sorted((study_dir / "prereg").glob("*.json")) + sorted((study_dir / "receipts").glob("*.json"))
if len(json_files) != 16:
    raise SystemExit(f"expected 16 JSON files (3 prereg + 13 receipts), found {len(json_files)}")

for path in json_files:
    json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)

print(f"OK: {len(json_files)} JSON files parsed strictly under RFC-8259.")
PY

echo "[3/5] Verifying SHA256SUMS manifest..."
(cd "${STUDY_DIR}" && sha256sum -c SHA256SUMS)

echo "[4/5] Running 3-mode isolated verifier parity (-I -B / -I -O -B / -I -B -W error) with 55 mutation tests..."
python3 -I -B "${STUDY_DIR}/python/verify_gpu_receipts.py" --json > "${TMP_DIR}/out_b.json"
python3 -I -O -B "${STUDY_DIR}/python/verify_gpu_receipts.py" --json > "${TMP_DIR}/out_ob.json"
python3 -I -B -W error "${STUDY_DIR}/python/verify_gpu_receipts.py" --json > "${TMP_DIR}/out_we.json"

cmp -s "${TMP_DIR}/out_b.json" "${TMP_DIR}/out_ob.json"
cmp -s "${TMP_DIR}/out_b.json" "${TMP_DIR}/out_we.json"

echo "[5/5] Summary verdict:"
python3 -I -B "${STUDY_DIR}/python/verify_gpu_receipts.py"
echo "ALL CHECKS PASSED."
