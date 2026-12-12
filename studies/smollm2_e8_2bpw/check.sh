#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${PYTHON:-python3}"
audit_mode() {
    "$python_bin" "$@" numeric.py
    "$python_bin" "$@" native/mutants.py
    "$python_bin" "$@" native/audit.py
    "$python_bin" "$@" verify.py
}
audit_mode -I -B >build/check.default
audit_mode -I -O -B >build/check.optimized
audit_mode -I -B -W error >build/check.strict
cmp build/check.default build/check.optimized
cmp build/check.default build/check.strict
{
    cat build/check.default
    sha256sum build/check.default build/check.optimized build/check.strict
} >results/check.log
cat results/check.log
