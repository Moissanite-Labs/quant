#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
work=$(mktemp -d)
trap 'rm -f "$work/out" "$work/probe.py" "$work/error"; rmdir "$work"' EXIT

for program in oracle ablation; do
    expected=certificate.json
    if [[ $program == ablation ]]; then expected=ablation.csv; fi
    python3 -I -B "$program.py" > "$work/out"
    cmp "$work/out" "$expected"
    python3 -I -O -B "$program.py" > "$work/out"
    cmp "$work/out" "$expected"
    python3 -I -B -W error "$program.py" > "$work/out"
    cmp "$work/out" "$expected"
    echo "Three matching runs of $program"
done

# A syntax failure or a different refusal does not count as catching the change.
reject_edit() {
    sed "$2" "$1.py" > "$work/probe.py"
    if cmp -s "$1.py" "$work/probe.py"; then exit 1; fi
    if python3 -I -O -B "$work/probe.py" > "$work/out" 2> "$work/error"; then
        exit 1
    fi
    grep -Fx "RuntimeError: $3" "$work/error"
}

reject_edit oracle 's/key + value + cross/key + value/' 'finite decomposition'
reject_edit oracle 's/(1+t2)\*u2/1*u2/' 'eight corners'
reject_edit oracle 's/widths\[i\]+widths\[j\]/widths[i]/' 'box support'
reject_edit oracle 's/prefix\[-1\]-prior <= cap/prefix[-1]-prior < cap/' 'strict deadline'
reject_edit oracle 's/weight\*size/weight*size+1/' 'exhaustive states'
reject_edit ablation 's/round(x \* limit/math.floor(x * limit/' 'rounding'
reject_edit ablation 's/reverse=True/reverse=False/' 'ties'
reject_edit ablation 's/return walsh(\[x\*y/return walsh([2*x*y/' 'clean score drift'
echo 'Eight deliberate edits rejected under optimisation'
