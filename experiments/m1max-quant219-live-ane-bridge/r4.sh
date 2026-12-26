#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$SCRIPT_DIR"

python3 -I -B src/verify_quant219_ane.py --out-json /tmp/q219_ane_mode1.json
python3 -I -O -B src/verify_quant219_ane.py --out-json /tmp/q219_ane_mode2.json
python3 -I -B -W error src/verify_quant219_ane.py --out-json /tmp/q219_ane_mode3.json

cmp -s /tmp/q219_ane_mode1.json /tmp/q219_ane_mode2.json
cmp -s /tmp/q219_ane_mode1.json /tmp/q219_ane_mode3.json
rm -f /tmp/q219_ane_mode1.json /tmp/q219_ane_mode2.json /tmp/q219_ane_mode3.json

if [ -f SHA256SUMS ]; then
    shasum -a 256 -c SHA256SUMS
fi
echo "r4.sh: 3-mode -I byte-identical parity + SHA256SUMS PASS"
