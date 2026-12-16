#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

tmp=${TMPDIR:-/tmp}/sixhundred-cell-check-$$
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

python3 -I -B python/verify_600cell_codebook.py --core-json > "$tmp/python-a.json"
python3 -I -O -B python/verify_600cell_codebook.py --core-json > "$tmp/python-b.json"
python3 -I -B -W error python/verify_600cell_codebook.py --core-json > "$tmp/python-c.json"
python3 -I -B python/verify_600cell_codebook.py --output "$tmp/certificate.json"

cc -std=c11 -pedantic -Wall -Wextra -Werror -O3 src/sixhundred_cell_cert.c -lm -o "$tmp/sixcert"
cc -std=c11 -pedantic -Wall -Wextra -Werror -O1 -fsanitize=address,undefined src/sixhundred_cell_cert.c -lm -o "$tmp/sixcert-asan"
"$tmp/sixcert" > "$tmp/c.json"
"$tmp/sixcert-asan" > "$tmp/c-asan.json"
"$tmp/sixcert" --bench > "$tmp/bench.json"
"$tmp/sixcert-asan" --bench > "$tmp/bench-asan.json"
cmp "$tmp/python-a.json" "$tmp/python-b.json"
cmp "$tmp/python-a.json" "$tmp/python-c.json"
cmp "$tmp/python-a.json" "$tmp/c.json"
cmp "$tmp/python-a.json" "$tmp/c-asan.json"
cmp certificate.json "$tmp/certificate.json"
sha256sum "$tmp/python-a.json" "$tmp/c.json" certificate.json
cat "$tmp/bench.json"

cd lean
lake build
lc=$(command -v leanchecker || true)
if [ -z "$lc" ]; then
  echo "leanchecker not found" >&2
  exit 1
fi
lake env "$lc" --fresh SixHundredCellCodebookCert
