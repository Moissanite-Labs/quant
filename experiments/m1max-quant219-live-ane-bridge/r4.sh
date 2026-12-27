#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

python3 -I -B src/verify_quant219_ane.py > "$TMP/1.json" || { cat "$TMP/1.json"; exit 1; }
python3 -I -O -B src/verify_quant219_ane.py > "$TMP/2.json"
python3 -I -B -W error src/verify_quant219_ane.py > "$TMP/3.json"
cmp "$TMP/1.json" "$TMP/2.json"
cmp "$TMP/1.json" "$TMP/3.json"
cat "$TMP/1.json"

python3 -I -B src/verify_quant219_ane.py --fault-test
shasum -a 256 -c SHA256SUMS
echo "r4.sh: 3-mode -I byte-identical parity + fault test + SHA256SUMS PASS"
