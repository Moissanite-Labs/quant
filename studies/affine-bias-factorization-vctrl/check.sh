#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

LEANCHECKER="$(command -v leanchecker || printf '%s/.local/bin/leanchecker' "$HOME")"
if [ ! -x "$LEANCHECKER" ]; then
    echo "ERROR: leanchecker binary not found or not executable" >&2
    exit 1
fi

LEAN_BUILD_LOCK="${LEAN_BUILD_LOCK:-/tmp/siliquant_lean_build.lock}"

echo "=== [1/3] Lean 4.36.0 pure-Init build, leanchecker --fresh, RSS < 250 MiB, [] axioms ==="
flock "$LEAN_BUILD_LOCK" python3 -I -B - "$SCRIPT_DIR/lean" "$LEANCHECKER" << 'PY'
import os
import re
import subprocess
import sys

lean_dir = sys.argv[1]
leanchecker = sys.argv[2]
os.chdir(lean_dir)

src = open("AffineBiasCert.lean", encoding="utf-8").read()
code_only = re.sub(r"/-.*?-/", "", src, flags=re.S)
code_only = re.sub(r"--[^\n]*", "", code_only)
for forbidden in ("sorry", "admit", "native_decide", "set_option", "Mathlib"):
    if re.search(rf"\b{forbidden}\b", code_only):
        sys.stderr.write(f"FORBIDDEN token in AffineBiasCert.lean: {forbidden}\n")
        sys.exit(1)
if re.search(r"^\s*axiom\b", code_only, flags=re.M):
    sys.stderr.write("FORBIDDEN axiom declaration in AffineBiasCert.lean\n")
    sys.exit(1)

thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", src, flags=re.M)
if len(thms) < 60:
    sys.stderr.write(f"Expected >= 60 public theorems, found {len(thms)}\n")
    sys.exit(1)

def run_measured(label, cmd, rss_limit_mib, stdin_text=None):
    code = (
        "import resource, subprocess, sys, time\n"
        "t0 = time.monotonic()\n"
        "r = subprocess.run(sys.argv[1:])\n"
        "dt = time.monotonic() - t0\n"
        "rss_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0\n"
        "sys.stderr.write(f'__METRIC__ {r.returncode} {dt:.3f} {rss_mib:.2f}\\n')\n"
        "sys.exit(r.returncode)\n"
    )
    p = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, *cmd],
        input=stdin_text,
        text=True,
        capture_output=True,
    )
    m = re.search(r"__METRIC__\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)", p.stderr)
    if p.returncode != 0 or not m:
        sys.stderr.write(f"FAILED {label} rc={p.returncode}\n{p.stdout}\n{p.stderr}\n")
        sys.exit(1)
    dt = float(m.group(2))
    rss = float(m.group(3))
    print(f"  {label}: rc=0 dt={dt:.3f}s peak_rss={rss:.2f} MiB (limit < {rss_limit_mib:.0f} MiB)")
    if rss >= rss_limit_mib:
        sys.stderr.write(f"RSS LIMIT EXCEEDED for {label}: {rss:.2f} >= {rss_limit_mib:.2f} MiB\n")
        sys.exit(1)
    return p.stdout

run_measured("lake build", ["lake", "build"], 250.0)
run_measured("leanchecker --fresh", ["lake", "env", leanchecker, "--fresh", "AffineBiasCert"], 250.0)

stdin_ax = (
    "prelude\nimport AffineBiasCert\n"
    + "\n".join(f"#print axioms AffineBiasCert.{t}" for t in thms)
    + "\n"
)
ax_out = run_measured("axiom audit", ["lake", "env", "lean", "--stdin"], 250.0, stdin_text=stdin_ax)
ax_lines = [line.strip() for line in ax_out.splitlines() if line.strip()]
bad = [line for line in ax_lines if "does not depend on any axioms" not in line]
if len(ax_lines) != len(thms) or bad:
    sys.stderr.write(f"AXIOM AUDIT FAILED: checked={len(ax_lines)} expected={len(thms)} bad={bad[:5]}\n")
    sys.exit(1)
print(f"  public_theorems={len(thms)} axiom_free={len(ax_lines)}/{len(thms)} (axioms=[])")
PY

echo "=== [2/3] Python exact verifier: 0 bare asserts, R4 3x -I parity, mutation suite ==="
python3 -I -B - "$SCRIPT_DIR/python/verify_affine_bias.py" "$SCRIPT_DIR/certificate.json" << 'PY'
import ast
import hashlib
import subprocess
import sys

py_path = sys.argv[1]
cert_path = sys.argv[2]

tree = ast.parse(open(py_path, encoding="utf-8").read())
bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
if bare_asserts:
    sys.stderr.write(f"Bare assert found at lines: {bare_asserts}\n")
    sys.exit(1)
print("  bare_asserts=0")

outs = []
for flags in (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"]):
    r = subprocess.run([sys.executable, *flags, py_path], capture_output=True, text=True)
    if r.returncode != 0 or r.stderr:
        sys.stderr.write(f"Python run {flags} failed rc={r.returncode}\n{r.stderr}\n")
        sys.exit(1)
    outs.append(r.stdout)

if not (outs[0] == outs[1] == outs[2]):
    sys.stderr.write("R4 3x -I stdout parity mismatch\n")
    sys.exit(1)

r_json = subprocess.run([sys.executable, "-I", "-B", py_path, "--emit-json"], capture_output=True)
if r_json.returncode != 0 or r_json.stderr:
    sys.stderr.write("Python --emit-json failed\n")
    sys.exit(1)

disk_bytes = open(cert_path, "rb").read()
if r_json.stdout != disk_bytes:
    sys.stderr.write("certificate.json does not match Python --emit-json byte-for-byte\n")
    sys.exit(1)

digest = hashlib.sha256(disk_bytes).hexdigest()
print(f"  r4_3x_parity=EXACT certificate_bytes={len(disk_bytes)} sha256={digest}")
for line in outs[0].strip().splitlines():
    print(f"  {line}")
PY

echo "=== [3/3] Strict C11 (-O3 & ASan/UBSan): exact byte parity + un-hoistable benchmark ==="
gcc -std=c11 -O3 -Wall -Wextra -Werror -pedantic \
    "$SCRIPT_DIR/src/affine_bias_cert.c" -o "$TMPD/affine_bias_cert_o3"
gcc -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -pedantic \
    "$SCRIPT_DIR/src/affine_bias_cert.c" -o "$TMPD/affine_bias_cert_asan"

"$TMPD/affine_bias_cert_o3" --emit-json > "$TMPD/c_o3.json"
"$TMPD/affine_bias_cert_asan" --emit-json > "$TMPD/c_asan.json"
cmp -s "$TMPD/c_o3.json" "$SCRIPT_DIR/certificate.json"
cmp -s "$TMPD/c_asan.json" "$SCRIPT_DIR/certificate.json"

"$TMPD/affine_bias_cert_o3" --verify "$SCRIPT_DIR/certificate.json" --bench > "$TMPD/o3.out"
"$TMPD/affine_bias_cert_asan" --verify "$SCRIPT_DIR/certificate.json" --bench > "$TMPD/asan.out"

cat "$TMPD/o3.out"
cat "$TMPD/asan.out"

SINK_O3="$(sed -n 's/.*sink=\([0-9]*\).*/\1/p' "$TMPD/o3.out")"
SINK_ASAN="$(sed -n 's/.*sink=\([0-9]*\).*/\1/p' "$TMPD/asan.out")"
if [ -z "$SINK_O3" ] || [ "$SINK_O3" != "$SINK_ASAN" ]; then
    echo "ERROR: C benchmark sink mismatch: o3=$SINK_O3 asan=$SINK_ASAN" >&2
    exit 1
fi
echo "  c11_o3_asan_byte_parity=EXACT bench_sink=$SINK_O3"
echo "ALL_CHECKS_PASSED"
