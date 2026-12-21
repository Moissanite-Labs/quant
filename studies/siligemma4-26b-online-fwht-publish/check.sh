#!/usr/bin/env bash
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$STUDY_DIR"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

echo "=== [1/4] SHA256SUMS integrity ==="
sha256sum -c SHA256SUMS

echo "=== [2/4] Mode 1: python3 -I -B ==="
python3 -I -B python/verify_siligemma4_26b_receipts.py
python3 -I -B python/test_mutants.py

echo "=== [3/4] Mode 2: python3 -I -O -B ==="
python3 -I -O -B python/verify_siligemma4_26b_receipts.py
python3 -I -O -B python/test_mutants.py

echo "=== [4/4] Mode 3: python3 -I -B -W error ==="
python3 -I -B -W error python/verify_siligemma4_26b_receipts.py
python3 -I -B -W error python/test_mutants.py

echo "ALL CHECKS PASSED."
