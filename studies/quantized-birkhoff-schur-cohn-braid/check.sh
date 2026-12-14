#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT INT TERM

echo "== Python three-mode parity =="
python3 -I -B python/verify_birkhoff_schur_cohn.py > "$TMPD/py1.txt"
HASH1="$(sha256sum certificate.json | cut -d' ' -f1)"
python3 -I -O -B python/verify_birkhoff_schur_cohn.py > "$TMPD/py2.txt"
python3 -I -B -W error python/verify_birkhoff_schur_cohn.py > "$TMPD/py3.txt"
HASH2="$(sha256sum certificate.json | cut -d' ' -f1)"
cmp "$TMPD/py1.txt" "$TMPD/py2.txt"
cmp "$TMPD/py1.txt" "$TMPD/py3.txt"
if [ "$HASH1" != "$HASH2" ]; then echo "certificate.json changed between runs" >&2; exit 1; fi
echo "python parity OK, certificate sha256=$HASH1"

echo "== C O3 =="
gcc -std=c11 -pedantic -Wall -Wextra -Werror -O3 -o "$TMPD/cert_o3" src/birkhoff_schur_cohn_cert.c
"$TMPD/cert_o3" > "$TMPD/c_o3.txt"
cmp "$TMPD/py1.txt" "$TMPD/c_o3.txt"
echo "C O3 output identical to Python"

echo "== C ASan/UBSan =="
gcc -std=c11 -pedantic -Wall -Wextra -Werror -O1 -fsanitize=address,undefined -o "$TMPD/cert_asan" src/birkhoff_schur_cohn_cert.c
ASAN_OPTIONS=detect_leaks=0 "$TMPD/cert_asan" > "$TMPD/c_asan.txt"
cmp "$TMPD/py1.txt" "$TMPD/c_asan.txt"
echo "C sanitizer output identical to Python"

echo "== C throughput =="
BENCH_OUT="$("$TMPD/cert_o3" --bench)"
echo "$BENCH_OUT"
RATE="$(printf '%s' "$BENCH_OUT" | sed -n 's/.*checks_per_sec=\([0-9][0-9]*\).*/\1/p')"
if [ -z "$RATE" ] || [ "$RATE" -lt 20000000 ]; then echo "throughput below 20M checks/s: $RATE" >&2; exit 1; fi

echo "== Lean =="
(cd lean && lake build)
(cd lean && lake env leanchecker --fresh BirkhoffSchurCohnCert)

echo "== Forbidden-token scans =="
if grep -n "assert" python/verify_birkhoff_schur_cohn.py > /dev/null; then echo "python assert token found" >&2; exit 1; fi
for TOK in "sorry" "Classical.choice" "sorryAx" "native_decide"; do
  if grep -n "$TOK" lean/BirkhoffSchurCohnCert.lean > /dev/null; then echo "lean token found: $TOK" >&2; exit 1; fi
done
echo "ALL CHECKS PASSED"
