#!/usr/bin/env bash
# Run one command while holding a lock folder, so two benchmarks never overlap.
# Set BENCH_LOCK_DIR to share a lock with other benchmark suites.
set -euo pipefail

LOCK_DIR="${BENCH_LOCK_DIR:-${TMPDIR:-/tmp}/ane_bench_lock}"
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <command...>" >&2
    exit 2
fi

LOCK_HELD=0
cleanup() {
    if [[ "$LOCK_HELD" -eq 1 ]]; then
        rm -f "$LOCK_DIR/owner"
        rmdir "$LOCK_DIR" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM HUP

until mkdir "$LOCK_DIR" 2>/dev/null; do
    sleep 0.5
done
LOCK_HELD=1
echo "pid=$$" > "$LOCK_DIR/owner"
"$@"
