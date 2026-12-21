#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

# 1. Verify WEIGHTS=0 invariant in git repository
weight_hits="$(find . -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.pth' -o -name '*.gguf' -o -name '*.slqi' -o -name '*.slgb' -o -name '*.slqw' -o -name '*.slhs' \))"
if [[ -n "${weight_hits}" ]]; then
  echo "FAIL: binary weight files found in study directory: ${weight_hits}" >&2
  exit 1
fi

# 2. Verify SHA256SUMS manifest integrity
sha256sum -c SHA256SUMS

# 3. Run independent receipt + mutant + AST verifier across 3 isolated Python modes (R4 parity)
tmp1="$(mktemp)"
tmp2="$(mktemp)"
tmp3="$(mktemp)"
trap 'rm -f "${tmp1}" "${tmp2}" "${tmp3}"' EXIT

python3 -I -B python/verify_silinanbeige_v2_receipts.py > "${tmp1}"
python3 -I -O -B python/verify_silinanbeige_v2_receipts.py > "${tmp2}"
python3 -I -B -W error python/verify_silinanbeige_v2_receipts.py > "${tmp3}"

cmp -s "${tmp1}" "${tmp2}"
cmp -s "${tmp1}" "${tmp3}"

cat "${tmp1}"
echo "CHECK_SILINANBEIGE_V2=PASS"
