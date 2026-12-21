#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

for script in oracle.py verify.py ablation.py; do
    python3 -I -B "$script" > "$scratch/plain"
    python3 -I -O -B "$script" > "$scratch/opt"
    python3 -I -B -W error "$script" > "$scratch/strict"
    cmp "$scratch/plain" "$scratch/opt"
    cmp "$scratch/plain" "$scratch/strict"
    cat "$scratch/plain"
done

cp certificate.json ablation.csv summary.json "$scratch/"
reject_change() {
    local script=$1 edit=$2 marker=$3 status=0
    sed "$edit" "$script" > "$scratch/$script"
    if cmp -s "$scratch/$script" "$script"; then
        echo "Unused edit in $script" >&2
        exit 1
    fi
    python3 -I -O -B "$scratch/$script" > "$scratch/log" 2>&1 || status=$?
    if [[ $status != 1 ]] || ! grep -Fqx "RuntimeError: $marker" "$scratch/log"; then
        cat "$scratch/log" >&2
        exit 1
    fi
    echo "Rejected $script at $marker"
}

reject_change oracle.py 's/25, 9/25, 8/' 'closed forms or exhaustive search'
reject_change oracle.py 's/(73, 146, 292)/(73, 146, 146)/' 'closed forms or exhaustive search'
reject_change verify.py 's/i < j)/i > j)/' 'box corner'
reject_change verify.py 's/s\[i\]+s\[j\]),/s[i]+s[j]+1),/' 'box corner'
reject_change verify.py 's/(3, 4), (0, 0)/(4, 4), (0, 0)/' 'direct certificate mismatch'
reject_change verify.py 's/2\*dot(route, error)/dot(route, error)/' 'cross term'
reject_change verify.py 's/br+ff\*be/br+be/' 'budget equality'
reject_change verify.py 's/total+gain > following/total+gain < following/' 'FIFO displacement'
reject_change ablation.py 's/x+y, x-y/x+y, y-x/' 'Walsh inverse'
reject_change ablation.py 's/axis = \[x \/\/ v\[0\]/axis = [abs(x) \/\/ v[0]/' 'principal component'
reject_change ablation.py 's/load\[j\] < C/load[j] <= C/' 'buffer capacity'
reject_change ablation.py 's/scale = 2\*N/scale = N/' 'direct ablation'
echo 'PASS 12 negative controls'
