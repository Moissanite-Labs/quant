#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
TMPDIR="$(mktemp -d "$PWD/../sm4-test.XXXXXX")"
export TMPDIR
cleanup_sm4_tests() {
    cd "$TMPDIR/.."
    find "$TMPDIR" -type f -delete
    find "$TMPDIR" -depth -type d -empty -delete
}
trap cleanup_sm4_tests EXIT
export SM4_TEST_BIN="$TMPDIR"
python3 -W error -c 'import device; print(device.CPU)' > "$TMPDIR/lane.cpp"
flags=(-O3 -std=c++17 -Wall -Wextra -Werror)
g++ "${flags[@]}" interop.cpp -o "$TMPDIR/interop"
g++ "${flags[@]}" -shared -fPIC "$TMPDIR/lane.cpp" -o "$TMPDIR/lane.so"
python3 -W error test_cpu.py
python3 -W error geometry.py
python3 -W error audit.py
cp -r lean "$TMPDIR/"
cd "$TMPDIR/lean"
lake build --wfail
lake env "$HOME/.local/bin/leanchecker" --fresh -v SphereMap
