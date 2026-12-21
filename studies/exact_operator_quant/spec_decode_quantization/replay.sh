#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

for script in oracle.py verify.py ablation.py; do
    python3 -I -B "$script" | tee "$scratch/plain"
    python3 -I -O -B "$script" > "$scratch/optimised"
    python3 -I -B -W error "$script" > "$scratch/strict" 2> "$scratch/errors"
    if [[ -s "$scratch/errors" ]]; then
        cat "$scratch/errors" >&2
        exit 1
    fi
    cmp "$scratch/plain" "$scratch/optimised"
    cmp "$scratch/plain" "$scratch/strict"
done

cp certificate.json ablation.csv summary.json "$scratch/"
reject() {
    local script=$1 edit=$2 reason=$3 status=0
    sed "$edit" "$script" > "$scratch/$script"
    if cmp -s "$script" "$scratch/$script"; then
        echo "Missing edit in $script" >&2
        exit 1
    fi
    python3 -I -O -B "$scratch/$script" > "$scratch/log" 2>&1 || status=$?
    if [[ $status != 1 ]] || ! grep -Fxq "RuntimeError: $reason" "$scratch/log"; then
        cat "$scratch/log" >&2
        exit 1
    fi
    echo "Rejected $script at $reason"
}
reject verify.py 's/map(min, p, q)/map(max, p, q)/' 'coupling mass'
reject verify.py 's/ceiling = (t-1)\/(t+1)/ceiling = (t*t-1)\/(t*t+1)/' 'chord gap'
reject verify.py 's/z.count(max(z)))/1)/' 'tie limit'
reject verify.py 's/gap > 2\*e/gap >= 2*e/' 'box boundary'
reject verify.py 's/> c\*tokens(a, g)/>= c*tokens(a, g)/' 'marginal'
reject verify.py 's/for bits in (4, 2)/for bits in (4, 3)/' 'head flip'
reject verify.py 's/if w <= k:/if w < k or w == 0:/' 'robust allocation'
reject verify.py 's/schedule(values, slack, k, "pages")/schedule(values, slack, k, "nearest")/' 'page budget'
reject oracle.py 's/0, 1, 1, 1, 2/0, 0, 1, 1, 2/' 'enumerated plans'
reject oracle.py 's/(costs\[fmt\], 8)/(costs[fmt], 7)/' 'pooled scores'
reject ablation.py 's/round(x\*limit)/math.floor(x*limit)/' 'rounding cells'
reject ablation.py 's/scale = math.sqrt/scale = 2*math.sqrt/' 'matched rows'
reject ablation.py 's/x+y, x-y/x+y, x+y/' 'change of basis'
reject ablation.py 's/peak\*code(v\/peak, fmt)/peak*code(v\/peak, "INT3")/' 'ablation.csv mismatch'
echo 'PASS 14 negative controls'
