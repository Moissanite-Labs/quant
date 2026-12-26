#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0
python=${PYTHON:-python3}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$python" -I -B verify_stage2b_exact.py > "$work/normal"
"$python" -I -O -B verify_stage2b_exact.py > "$work/optimized"
"$python" -I -B -W error verify_stage2b_exact.py > "$work/warnings"
cmp "$work/normal" "$work/optimized"
cmp "$work/normal" "$work/warnings"
cat "$work/normal"
