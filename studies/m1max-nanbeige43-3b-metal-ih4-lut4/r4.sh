#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v shasum >/dev/null 2>&1; then
  SHA_CMD=(shasum -a 256)
else
  SHA_CMD=(sha256sum)
fi

"${SHA_CMD[@]}" -c SHA256SUMS

run_mode() {
  local out
  if ! out=$(python3 "$@" verify_nanbeige_metal_ih4_lut4.py); then
    echo "FAIL: python3 $* verify_nanbeige_metal_ih4_lut4.py failed:" >&2
    printf '%s\n' "$out" >&2
    exit 1
  fi
  printf '%s\n' "$out" | "${SHA_CMD[@]}" | awk '{print $1}'
}

h1=$(run_mode -I -B)
h2=$(run_mode -I -O -B)
h3=$(run_mode -I -B -W error)

if [ "$h1" != "$h2" ] || [ "$h1" != "$h3" ]; then
  echo "FAIL: 3-mode stdout hashes diverged: $h1 $h2 $h3" >&2
  exit 1
fi

python3 -I -B verify_nanbeige_metal_ih4_lut4.py --fault-test

echo "PASS: 3-mode -I parity + fault-injection verified (stdout sha256: $h1)"
