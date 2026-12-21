"""Replay both programs under the caller's interpreter flags and check the record."""

import argparse
import ast
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def replay(upstream=None):
    flags = [sys.executable, "-I", "-B"]
    if sys.flags.optimize:
        flags.append("-O")
    if "error" in sys.warnoptions:
        flags.extend(["-W", "error"])

    def call(script, data=None):
        return subprocess.run([*flags, str(HERE/script)], input=data,
                              stdout=subprocess.PIPE, check=True).stdout

    for path in HERE.glob("*.py"):
        nodes = ast.walk(ast.parse(path.read_bytes()))
        if any(isinstance(n, ast.Assert) or
               (isinstance(n, ast.Constant) and isinstance(n.value, (float, complex))) or
               (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "float")
               for n in nodes):
            raise ValueError(f"inexact literal, cast or assertion: {path.name}")
    if call("corpus.py") != (HERE/"blocks.jsonl").read_bytes():
        raise ValueError("frozen input mismatch")
    rows = call("study.py")
    summary = call("verify.py", rows)
    if summary != (HERE/"results.json").read_bytes():
        raise ValueError("frozen result mismatch")
    if upstream:
        if hashlib.sha256(upstream.read_bytes()).hexdigest() != (
                "b59856c44f03349c0a22aecfaf4d3852295faa3955197c8b55a4856fb4c91f47"):
            raise ValueError("unexpected upstream revision")
        guard = runpy.run_path(str(upstream))["verify_two_qr"]
        study = runpy.run_path(str(HERE/"study.py"))
        identity = study["I"]
        qr = study["qr_results"](lambda b, q, r: guard(b, identity, q, r, identity, identity).gram_polynomial)
        if qr != json.loads(rows)["qr"]:
            raise ValueError("upstream QR disagreement")
    count = runpy.run_path(str(HERE/"mutants.py"))["exercise"]()
    print(f"OK: {count} mutants; transcript {hashlib.sha256(rows).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, help="optional pinned lowrank_spectral_guards.py from #203")
    replay(parser.parse_args().upstream)
