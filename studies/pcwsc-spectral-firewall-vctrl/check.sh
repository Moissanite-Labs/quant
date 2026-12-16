#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT INT TERM

echo "== Python three-mode parity =="
python3 -I -B python/verify_pcwsc_firewall.py > "$TMPD/py1.txt"
python3 -I -O -B python/verify_pcwsc_firewall.py > "$TMPD/py2.txt"
python3 -I -B -W error python/verify_pcwsc_firewall.py > "$TMPD/py3.txt"
cmp "$TMPD/py1.txt" "$TMPD/py2.txt"
cmp "$TMPD/py1.txt" "$TMPD/py3.txt"
python3 -I -B python/verify_pcwsc_firewall.py --output "$TMPD/certificate.json" >/dev/null
cmp certificate.json "$TMPD/certificate.json"
echo "python parity and deterministic certificate OK"

echo "== C O3 and sanitizers =="
cc -std=c11 -pedantic -Wall -Wextra -Werror -O3 src/pcwsc_firewall_cert.c -o "$TMPD/pcwsc-o3"
cc -std=c11 -pedantic -Wall -Wextra -Werror -O1 -fsanitize=address,undefined src/pcwsc_firewall_cert.c -o "$TMPD/pcwsc-asan"
"$TMPD/pcwsc-o3" certificate.json > "$TMPD/c-o3.txt"
ASAN_OPTIONS=detect_leaks=0 "$TMPD/pcwsc-asan" certificate.json > "$TMPD/c-asan.txt"
cmp "$TMPD/py1.txt" "$TMPD/c-o3.txt"
cmp "$TMPD/py1.txt" "$TMPD/c-asan.txt"
echo "C/Python byte parity OK"

echo "== throughput =="
"$TMPD/pcwsc-o3" --bench certificate.json > "$TMPD/bench.txt"
cat "$TMPD/bench.txt"
RATE="$(sed -n 's/^checks_per_sec=//p' "$TMPD/bench.txt")"
if [ -z "$RATE" ] || [ "$RATE" -lt 20000000 ]; then
  echo "throughput below 20M checks/s" >&2
  exit 1
fi

echo "== 72-case adversarial mutant battery =="
mkdir "$TMPD/mutants"
python3 -I -B python/verify_pcwsc_firewall.py --write-mutants "$TMPD/mutants" >/dev/null
COUNT=0
for f in "$TMPD"/mutants/*.json; do
  if python3 -I -B python/verify_pcwsc_firewall.py --verify "$f" > "$TMPD/pyreject" 2>/dev/null; then
    echo "python accepted mutant $f" >&2
    exit 1
  fi
  if "$TMPD/pcwsc-o3" --verify "$f" > "$TMPD/creject" 2>/dev/null; then
    echo "C accepted mutant $f" >&2
    exit 1
  fi
  cmp "$TMPD/pyreject" "$TMPD/creject"
  COUNT=$((COUNT+1))
done
[ "$COUNT" -eq 72 ]
python3 -I -B python/verify_pcwsc_firewall.py --verify certificate.json > "$TMPD/pyaccept"
"$TMPD/pcwsc-o3" --verify certificate.json > "$TMPD/caccept"
cmp "$TMPD/pyaccept" "$TMPD/caccept"
echo "72/72 mutants killed with byte-identical REJECT output"

echo "== Lean kernel =="
(cd lean && lake build)
(cd lean && lake env leanchecker --fresh PcWscFirewallCert)

echo "== static scans =="
if grep -n '^[[:space:]]*assert\>' python/verify_pcwsc_firewall.py >/dev/null; then
  echo "bare assert found" >&2
  exit 1
fi
for TOK in sorry Classical.choice sorryAx native_decide; do
  if grep -n "$TOK" lean/PcWscFirewallCert.lean >/dev/null; then
    echo "forbidden Lean token: $TOK" >&2
    exit 1
  fi
done
echo "ALL CHECKS PASSED"
