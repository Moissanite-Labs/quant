"""Measure the calibrated C11 codecs and check their wire bytes against Python."""

import argparse
from array import array
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.gguf.q4k import Q40, Q4K


def upstream_decode(kind, packed):
    """Obtain raw FP32 bytes, preserving the sign of zero, from libggml-base."""
    n, size = {"Q4_0": (32, 18), "Q4_K": (256, 144)}[kind]
    if not packed or len(packed) % size:
        raise ValueError("expected complete GGML blocks")
    lib = ct.CDLL(os.environ["GGML_BASE"])
    decode = getattr(lib, "dequantize_row_" + kind.replace("Q", "q"))
    decode.argtypes = [ct.c_char_p, ct.POINTER(ct.c_float), ct.c_int64]
    decode.restype = None
    out = (ct.c_float * (len(packed) // size * n))()
    decode(packed, out, len(out))
    return bytes(out)


def measure(fn, arg, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        result = fn(arg)
        times.append(perf_counter_ns() - start)
    return result, median(times)


def benchmark(kind, codec, block, x, width, repeats, passes):
    # Diagonal noise plus a shared direction with variable channel gains.
    h = [[(i == j) + (i % 7 - 3)*(j % 7 - 3) for j in range(block)] for i in range(block)]
    options = dict(hessian=[h] * (width // block), mode="weighted", ridge=0.15, passes=passes)
    start = perf_counter_ns()
    native = codec(width, **options)
    setup_ns = perf_counter_ns() - start
    sample = x[:4*width]
    native.unpack(native.pack(sample))
    packed, pack_ns = measure(native.pack, x, repeats)
    decoded, decode_ns = measure(native.unpack, packed, max(9, repeats))
    if len(packed) * 16 != len(x) * 9 or len(decoded) != len(x):
        raise RuntimeError(f"invalid {kind} payload size")

    python = codec(width, native=False, **options)
    prefix = packed[:len(sample)*9//16]
    if prefix != python.pack(sample) or decoded[:len(sample)].tobytes() != python.unpack(prefix).tobytes():
        raise RuntimeError(f"{kind} Python and C11 disagree")
    result = dict(sha256=hashlib.sha256(packed).hexdigest(), setup_ns=setup_ns,
                  pack_ns=pack_ns, decode_ns=decode_ns, pack_mparams_s=len(x)*1000/pack_ns,
                  decode_mparams_s=len(x)*1000/decode_ns, python_pack_bytes=len(prefix),
                  python_decode_values=len(sample), python_mismatches=0)
    if os.environ.get("GGML_BASE"):
        if decoded.tobytes() != upstream_decode(kind, packed):
            raise RuntimeError(f"{kind} GGML and C11 disagree")
        result.update(ggml_decode_values=len(x), ggml_mismatches=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--passes", type=int, choices=(0, 1, 2), default=1)
    args = parser.parse_args()
    if not (0 < args.rows <= 4096 and 0 < args.width <= 4096 and args.width % 256 == 0
            and args.repeats > 0):
        parser.error("use positive dimensions up to 4096, width divisible by 256 and positive repeats")
    rng = random.Random(args.seed)
    x = array("f", (rng.gauss(0, 1) for _ in range(args.rows * args.width)))
    result = dict(shape=[args.rows, args.width], seed=args.seed, ridge=0.15, passes=args.passes,
                  pack_repeats=args.repeats, decode_repeats=max(9, args.repeats))
    for name, codec, block in (("Q4_K", Q4K, 256), ("Q4_0", Q40, 32)):
        result[name] = benchmark(name, codec, block, x, args.width, args.repeats, args.passes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
