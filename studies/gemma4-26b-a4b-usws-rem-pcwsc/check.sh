#!/usr/bin/env bash
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

PREREG="${STUDY_DIR}/PREREG_GEMMA4_26B_A4B_USWS_REM_PCWSC.json"
RECEIPTS="${STUDY_DIR}/receipts"
VERIFIER="${STUDY_DIR}/python/verify_gemma4_26b_a4b_receipts.py"
MUTANTS="${STUDY_DIR}/python/test_mutants.py"
RUNNER="${STUDY_DIR}/python/run_gemma4_26b_a4b_study.py"

echo "[1/5] Checking SHA256SUMS over sealed receipts..."
(cd "${RECEIPTS}" && sha256sum -c SHA256SUMS)

echo "[2/5] Checking preregistration and runner SHA-256 locks..."
echo "018113cfd0e3a21e11a75def2a7201e73b54099aa1fbcb8ad9ecac1c77549d96  ${PREREG}" | sha256sum -c -
echo "8bd1799d0acd4e2a14f95a02b2aac76f661f6ac52fa8171e13619770397fb887  ${RUNNER}" | sha256sum -c -

echo "[3/5] Compiling all Python sources in-memory under -I -B -W error (zero bytecode artifacts)..."
python3 -I -B -W error - "${RUNNER}" "${VERIFIER}" "${MUTANTS}" << 'PY'
import pathlib, sys
for p in sys.argv[1:]:
    src = pathlib.Path(p).read_text(encoding="utf-8")
    compile(src, p, "exec")
PY

echo "[4/5] Running independent verifier across 3 isolated modes (-I -B, -I -O -B, -I -B -W error)..."
TMP_OUT_1="$(mktemp)"
TMP_OUT_2="$(mktemp)"
TMP_OUT_3="$(mktemp)"
trap 'rm -f "${TMP_OUT_1}" "${TMP_OUT_2}" "${TMP_OUT_3}"' EXIT

python3 -I -B "${VERIFIER}" --receipts-dir "${RECEIPTS}" --prereg "${PREREG}" --check-ast-dir "${STUDY_DIR}/python" > "${TMP_OUT_1}"
python3 -I -O -B "${VERIFIER}" --receipts-dir "${RECEIPTS}" --prereg "${PREREG}" --check-ast-dir "${STUDY_DIR}/python" > "${TMP_OUT_2}"
python3 -I -B -W error "${VERIFIER}" --receipts-dir "${RECEIPTS}" --prereg "${PREREG}" --check-ast-dir "${STUDY_DIR}/python" > "${TMP_OUT_3}"

cmp -s "${TMP_OUT_1}" "${TMP_OUT_2}"
cmp -s "${TMP_OUT_1}" "${TMP_OUT_3}"
cat "${TMP_OUT_1}"

echo "[5/5] Running 14-mutant tamper and AST kill-rate suite..."
python3 -I -B "${MUTANTS}" --receipts-dir "${RECEIPTS}" --prereg "${PREREG}"
echo "ALL CHECKS PASSED."
