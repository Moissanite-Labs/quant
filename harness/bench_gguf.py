#!/usr/bin/env python3
"""Compare five packed representations at exactly 144 bytes per 256 weights."""

from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from harness.gguf_oracles import Oracle, fp4_map
from siliquant.gguf import Q4K

RIDGE = 0.15


def layer(rows, width, spiked, seed):
    rng = np.random.default_rng(seed)
    weights = np.empty((rows, width), dtype=np.float32)
    # Bound temporary storage independently of the total matrix size.
    for i in range(0, rows, 128):
        tile = weights[i:i+128]
        if spiked:
            x = rng.standard_t(4, size=tile.shape)
            x[rng.random(tile.shape) < 1/128] *= 8
            tile[:] = x
        else:
            tile[:] = rng.standard_normal(tile.shape)

    h = np.empty((width//256, 256, 256))
    eye = np.eye(256)
    for block in h:
        x = rng.standard_normal((512 if spiked else 2048, 256))
        if spiked:
            # Diagonal channel gains and one oblique high-variance direction.
            v = rng.standard_normal(256)
            v /= np.linalg.norm(v)
            x *= np.where(np.arange(256) % 64 == 0, 6.0, 1.0)
            x += 16 * (x @ v[:, None]) * v
        block[:] = x.T @ x / len(x)
        if spiked:
            # Retain sample eigenvectors and linearly rescale the spectrum to [1, 10000].
            lo, hi = np.linalg.eigvalsh(block)[[0, -1]]
            block[:] = eye + (block - lo*eye) * (9999/(hi-lo))
    return weights, h


def energies(w, ha, decoded=None):
    """Evaluate the complete quadratic form for a block diagonal H_a in FP64."""
    rows = np.zeros(len(w))
    weighted = 0.0
    for k, block in enumerate(ha):
        cols = slice(256*k, 256*(k+1))
        x = w[:, cols].astype(np.float64)
        if decoded is not None:
            x -= decoded[:, cols]
        rows += np.einsum("ij,ij->i", x, x)
        weighted += np.einsum("ij,ij->", x @ block, x)
    return float(weighted), rows


def measure(fn, arg, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn(arg)
        times.append(perf_counter() - start)
    return result, statistics.median(times)


def benchmark(rows, width, spiked, seed, repeats):
    w, h = layer(rows, width, spiked, seed)
    spectrum = np.linalg.eigvalsh(h)
    cond = float(spectrum.max() / spectrum.min())
    shift = RIDGE * (math.fsum(h.diagonal(axis1=1, axis2=2).flat) / width)
    ha = h + shift * np.eye(256)
    total, norm2 = energies(w, ha)
    src = array("f")
    src.frombytes(memoryview(w).cast("B"))
    start = perf_counter()
    calibrated = Q4K(width, hessian=h, ridge=RIDGE, mode="legacy")
    setup = perf_counter() - start
    codecs = {"RTN Q4_K": Q4K(width), "PC-WSC Q4_K": calibrated}
    codecs.update((k, Oracle(k)) for k in ("SQ4_E8Y", "PRQ", "E2M1"))
    for name, codec in codecs.items():
        codec.unpack(codec.pack(src[:width*8]))
        packed, pack_time = measure(codec.pack, src, repeats)
        if len(packed) * 16 != w.size * 9:
            raise RuntimeError(f"budget mismatch for {name}")
        y, unpack_time = measure(codec.unpack, packed, max(9, repeats))
        loss, err2 = energies(w, ha, np.frombuffer(y, np.float32).reshape(w.shape))
        yield {
            "layer": "spiked" if spiked else "gaussian", "shape": [rows, width],
            "seed": seed, "ridge": RIDGE, "condition": cond, "shift": shift,
            "codec": name, "bpw": 8*len(packed)/w.size,
            "sha256": hashlib.sha256(packed).hexdigest(),
            "weighted": loss / total, "frobenius": math.sqrt(err2.sum()/norm2.sum()),
            "worst_row": math.sqrt((err2/norm2).max()),
            "setup_ms": 1000*setup if codec is calibrated else 0,
            "pack_mparams_s": w.size / pack_time / 1e6,
            "unpack_mparams_s": w.size / unpack_time / 1e6,
            "pack_mb_s": len(packed) / pack_time / 1e6,
            "unpack_mb_s": len(packed) / unpack_time / 1e6,
        }
        del y, packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not (0 < args.rows <= 4096 and 0 < args.width <= 4096 and args.width % 256 == 0
            and args.repeats > 0):
        parser.error("use positive dimensions up to 4096, width divisible by 256 and positive repeats")
    if bytes(map(fp4_map, range(16))) != bytes.fromhex("0030383c4044484c80b0b8bcc0c4c8cc"):
        raise RuntimeError("incorrect FP4 widening")
    for spiked in (False, True):
        for record in benchmark(spiked=spiked, **vars(args)):
            print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
