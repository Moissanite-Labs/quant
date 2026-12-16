#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE="1"

sha256sum -c SHA256SUMS

out_b="$(mktemp)"
out_ob="$(mktemp)"
out_we="$(mktemp)"
trap 'rm -f "${out_b:?}" "${out_ob:?}" "${out_we:?}"' EXIT

python3 -I -B verify_study_cpu.py > "$out_b"
python3 -I -O -B verify_study_cpu.py > "$out_ob"
python3 -I -B -W error verify_study_cpu.py > "$out_we"

cmp -s "$out_b" "$out_ob"
cmp -s "$out_b" "$out_we"
cat "$out_b"

python3 -I -B grade_v33_receipts.py --unit-selftest-only
python3 -I -O -B grade_v33_receipts.py --unit-selftest-only
python3 -I -B -W error grade_v33_receipts.py --unit-selftest-only

echo "SILIGOEDEL_V33_CHECK_SH_3MODE_PASS=1"
