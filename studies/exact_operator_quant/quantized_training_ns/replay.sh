#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS

for script in oracle.py verify.py ablation.py; do
    python3 -I -B "$script"
    python3 -I -O -B "$script"
    python3 -I -B -W error "$script"
done

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp certificate.json ablation.csv summary.json "$scratch/"
reject() {
    local script=$1 edit=$2 marker=$3 status=0
    sed "$edit" "$script" > "$scratch/$script"
    if cmp -s "$script" "$scratch/$script"; then
        echo "No edit in $script" >&2
        exit 1
    fi
    python3 -I -O -B "$scratch/$script" > "$scratch/log" 2>&1 || status=$?
    if [[ $status != 1 ]] || ! grep -Fq "RuntimeError: $marker" "$scratch/log"; then
        cat "$scratch/log" >&2
        exit 1
    fi
    echo "Rejected $script at $marker"
}
reject oracle.py 's/h < Q(2, 3)/h <= Q(2, 3)/' 'closed forms'
reject verify.py 's/(i+1, u)/(i-1, u)/' 'unbiased'
reject verify.py 's/left = back\*right/left = 0/' 'stationarity'
reject verify.py 's/1.26373/1.26372/' 'outer repeller'
reject verify.py 's/(3\*u-v)/(3*u+v)/' 'escape'
reject verify.py 's/F(1, 400)/F(1, 200)/' 'Gram perturbation'
reject verify.py 's/fp(256\*v/fp(128*v/' 'certificate mismatch'
reject ablation.py 's/round(x \/ step)/math.floor(x \/ step)/' 'rounding cells'
reject ablation.py 's/s\/kappa/s*kappa/g' 'spectrum'
reject ablation.py 's/<= budget/<= 100/' 'guard crossing'
reject ablation.py 's/\.99\*x + \.01\*y\*y/.99*x + .01*y*y*2/' 'ablation.csv mismatch'
echo 'PASS 11 negative controls'
