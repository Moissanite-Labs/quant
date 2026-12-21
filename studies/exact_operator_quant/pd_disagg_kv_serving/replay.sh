#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
temp=$(mktemp -d ./outputs.XXXXXXXX)
trap 'rm -rf -- "$temp"' EXIT
sha256sum -c SHA256SUMS
for script in verify oracle mutations; do
    python3 -I -B "$script.py" > "$temp/normal"
    python3 -I -O -B "$script.py" > "$temp/optimised"
    python3 -I -B -W error "$script.py" > "$temp/strict"
    python3 -I -O -B -W error "$script.py" > "$temp/both"
    for mode in optimised strict both; do
        cmp "$temp/normal" "$temp/$mode"
    done
    cat "$temp/normal"
done
sha256sum -c SHA256SUMS
