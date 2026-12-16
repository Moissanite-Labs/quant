"""Offline, CPU-only SmolLM2-135M calibration and factorial. See docs/core_braid.md."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siliquant.braid.compact import pack_compact
from siliquant.braid.joint import evaluate, peak_kib
from siliquant.braid.model import Checkpoint, calibrate
from siliquant.braid.q3 import Q3
from siliquant.gguf import read_gguf
from siliquant.gguf.bpe import encode_text
from siliquant.gguf.convert import convert

MIX = {"rtn": ("full_rtn", None), "pc0": ("full_no_refit", 0), "pc1": ("full_text", 1)}
SIZE = 91_726_208


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(work, expected):
    for book, target, start, length in (
            (84, "calib.txt", "You will rejoice", 5000),
            (11, "eval.txt", "Alice was beginning", 45000)):
        text = (work / f"pg{book}.txt").read_text(encoding="utf-8")
        i = text.index(start)
        (work / target).write_text(text[i:i+length], encoding="utf-8")
    for file, digest in expected.items():
        if sha(work / file) != digest:
            raise ValueError(f"unexpected SHA-256 for {file}")
    hf = work / "smollm2-135m"

    def ids(name, count):
        return np.array(encode_text(hf, (work / name).read_text(encoding="utf-8"), count))

    return hf, ids("calib.txt", 512).reshape(1, 512), ids("eval.txt", 2050).reshape(2, 1025)


def exports(work, hf, prior, reuse):
    paths, bpw, hashes = {"fp": hf}, {"fp": 32}, {}
    for name, (key, passes) in MIX.items():
        path = paths[name] = work / f"{name}.gguf"
        if not reuse:
            options = {} if passes is None else dict(calibration_text=work / "calib.txt",
                                                       calibration_tokens=512, passes=passes)
            convert(hf, path, hf=True, ridge=0.15, **options)
        hashes[name] = sha(path)
        if path.stat().st_size != SIZE or hashes[name] != prior["arms"][key]["sha256"]:
            raise ValueError(f"{name} file differs from the pinned PC-WSC-W run")
        types = Counter(t.kind for t in read_gguf(path).tensors.values())
        if types != {"F32": 61, "Q8_0": 1, "Q4_0": 180, "Q4_K": 30}:
            raise ValueError(f"unexpected {name} layout")
        bpw[name] = 8 * SIZE / prior["parameters"]
        print(name, hashes[name], peak_kib(), flush=True)
    return paths, bpw, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--stage", choices=("all", "joint", "white", "compact"), default="all")
    parser.add_argument("--reuse", action="store_true", help="verify existing GGUFs instead of repacking")
    args = parser.parse_args()
    work = args.work.resolve()
    if work.is_relative_to(ROOT) or not work.is_dir():
        parser.error("use an existing private directory outside the checkout")
    start = time.perf_counter()
    prior = json.loads((ROOT / "benchmarks/pcwsc-w-smollm2-135m.json").read_text())
    hf, calibration, sequences = inputs(work, prior["input_sha256"])
    if args.stage != "white":
        paths, bpw, hashes = exports(work, hf, prior, args.reuse)
        if args.stage in ("all", "compact"):
            path = work / "compact.sqb"
            pack_compact(hf, paths["pc1"], path, Q3(work))
            bpw["compact"] = 8 * path.stat().st_size / prior["parameters"]
            if bpw["compact"] >= 4:
                raise ValueError("sub-four-bit control exceeds its budget")
            hashes["compact"] = sha(path)
            print("compact", hashes["compact"], bpw["compact"], flush=True)
            if args.stage == "compact":
                paths = {"fp": hf}
            paths["compact"] = path
        result = evaluate(work, paths, calibration, sequences, bpw,
                          white_dir=work if args.stage == "all" else None)
        result.update(revision=prior["revision"], weight_sha256=hashes, inputs=prior["input_sha256"])
        filename = "compact.json" if args.stage == "compact" else "joint.json"
        (work / filename).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    if args.stage in ("white", "all"):
        from siliquant.braid.whitening import benchmark
        if args.stage == "white":
            calibrate(Checkpoint(hf), calibration, white_dir=work)
        benchmark(work)
    print(f"Peak {peak_kib()} KiB in {time.perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
