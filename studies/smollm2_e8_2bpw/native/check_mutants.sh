#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin="${PYTHON:-python3}"
"$python_bin" -I -B mutants.py --record > ../build/mutants.default
"$python_bin" -I -O -B mutants.py > ../build/mutants.optimized
"$python_bin" -I -B -W error mutants.py > ../build/mutants.strict
cmp ../build/mutants.default ../build/mutants.optimized
cmp ../build/mutants.default ../build/mutants.strict
{
    printf '%s ' '-I -B'
    cat ../build/mutants.default
    printf '%s ' '-I -O -B'
    cat ../build/mutants.optimized
    printf '%s ' '-I -B -W error'
    cat ../build/mutants.strict
} > ../results/mutation_modes.txt
cat ../results/mutation_modes.txt
