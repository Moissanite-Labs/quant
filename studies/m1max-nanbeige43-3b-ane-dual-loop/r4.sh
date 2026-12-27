#!/bin/sh
# r4.sh - 3-mode isolated Python determinism, 88-case negative fault-injection, & SHA256SUMS verifier.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT"

TMPDIR_R4="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_R4"' EXIT

run_mode() {
    out="$1"
    shift
    if ! python3 "$@" src/verify_nanbeige43_3b_ane.py --out-json "$out"; then
        if [ -f "$out" ]; then
            cat "$out" >&2
        fi
        exit 1
    fi
}

run_mode "$TMPDIR_R4/m1.json" -I -B
run_mode "$TMPDIR_R4/m2.json" -I -O -B
run_mode "$TMPDIR_R4/m3.json" -I -B -W error

cmp -s "$TMPDIR_R4/m1.json" "$TMPDIR_R4/m2.json"
cmp -s "$TMPDIR_R4/m1.json" "$TMPDIR_R4/m3.json"

python3 -I -B src/verify_nanbeige43_3b_ane.py --fault-test > "$TMPDIR_R4/faults.json"

if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c SHA256SUMS
else
    sha256sum -c SHA256SUMS
fi

echo "r4.sh: 3-mode -I byte-identical parity + 88/88 fault-injection + SHA256SUMS PASS"
