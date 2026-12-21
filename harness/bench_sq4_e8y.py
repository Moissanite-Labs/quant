# SPDX-License-Identifier: Apache-2.0
"""Compare packed inference with dense projections, one layer at a time."""

import argparse
import json
import math
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.siliquant_e8y_runtime import SiliQuantE8YLinear, _native, unpack_sq4_e8y

SHAPES = ((4096, 4096), (12288, 4096), (4096, 12288), (2560, 10240))
ATOL = 1e-5
RTOL = 2 * torch.finfo(torch.float32).eps


def parse_shape(value):
    try:
        m, k = map(int, value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("Expected MxK, e.g. 4096x4096") from None
    if m < 1 or k < 1 or k % 256:
        raise argparse.ArgumentTypeError("Expected positive M and K with K divisible by 256")
    return m, k


def synthetic(m, k, seed):
    rng = np.random.default_rng(seed)
    p = rng.integers(0, 256, (m, k // 256, 144), dtype=np.uint8)
    p[..., :4] = rng.uniform(0.005, 0.04, (*p.shape[:2], 1)).astype("<f4").view("u1")
    groups = p[..., 16:].reshape(*p.shape[:2], 32, 4)
    folded = np.bitwise_xor.reduce(groups, axis=-1)
    groups[..., 0] ^= (folded ^ (folded >> 4)) & 1
    inv = rng.uniform(0.5, 1.5, k).astype(np.float16)
    return torch.from_numpy(p), torch.from_numpy(inv)


def locate(roots):
    """Index only headers. Read a single matching tensor pair on demand."""
    found = {}
    for root in roots:
        for path in sorted(root.glob("model*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as sf:
                for key in sorted(sf.keys()):
                    if key.endswith(".weight_e8y"):
                        m, n, _ = sf.get_slice(key).get_shape()
                        found.setdefault((m, n * 256), (path, key))
    return found


def read_pair(path, key, rows=None):
    with safe_open(path, framework="pt", device="cpu") as sf:
        return (
            sf.get_slice(key)[:rows],
            sf.get_tensor(key.removesuffix("weight_e8y") + "col_inv_scale"),
        )


def timed(ops, device, repeats, warmup=5):
    """Return median and p90 milliseconds per op, rotating the starting op each trial."""
    for _ in range(warmup):
        for fn in ops:
            fn()
    order = [(trial + j) % len(ops) for trial in range(repeats) for j in range(len(ops))]
    samples = [[] for _ in ops]
    if device.type == "cuda":
        # All operations, including the warmup, run on the same stream. Queue
        # the whole trial set before waiting for its final timestamp.
        stream = torch.cuda.current_stream(device)
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in order
        ]
        for i, (start, end) in zip(order, events):
            start.record(stream)
            ops[i]()
            end.record(stream)
        events[-1][1].synchronize()
        for i, (start, end) in zip(order, events):
            samples[i].append(start.elapsed_time(end))
    else:
        for i in order:
            start = perf_counter()
            ops[i]()
            samples[i].append((perf_counter() - start) * 1000)
    return [(median(times), float(np.percentile(times, 90))) for times in samples]


def fp32_errors(actual, ref):
    """Compare elements individually, including outputs near cancellation."""
    diff = (actual - ref).abs()
    mag = ref.abs()
    # Relative error is undefined at zero. All entries, including zero, must
    # pass the absolute test through unit magnitude. Larger values allow a
    # further two FP32 epsilons for differing FMA and summation orders.
    rel = torch.where(mag == 0, 0.0, diff / mag)
    limit = torch.where(mag <= 1, ATOL, ATOL + RTOL * mag)
    failed = (~(diff < limit)).sum().item()  # Nonfinite differences fail too.
    maximum = diff.max().item()
    scale = mag.max().item()
    return {
        "max_abs_fp32": maximum,
        "max_rel_fp32": rel.max().item(),
        "rel_linf_fp32": maximum / scale if scale else None,
        "fp32_outside_tolerance": failed,
    }


def metrics(timings, b, m, k, packed_bytes):
    """Count one weight read and 2BMK useful floating point operations per call."""
    result = {}
    for name, (ms, p90) in timings.items():
        result[f"{name}_ms"] = ms
        result[f"{name}_p90_ms"] = p90
        result[f"{name}_TFLOPs"] = 2 * b * m * k / (ms * 1e9)
        size = {"fp32": 4 * m * k, "bf16": 2 * m * k}.get(name, packed_bytes)
        key = "packed" if name == "fused" else name
        result[f"{key}_GBs"] = size / (ms * 1e6)
        if name != "fused":
            result[f"speedup_{name}"] = ms / timings["fused"][0]
    return result


def dense_oracle(p, inv, rows):
    if not rows:
        return unpack_sq4_e8y(p, inv, torch.float32)[0]
    w = torch.empty((len(p), len(inv)), dtype=torch.float32)
    for tile, dest in zip(p.split(rows), w.split(rows)):
        dest.copy_(unpack_sq4_e8y(tile, inv, torch.float32)[0])
    return w


def report(**record):
    # Keep a nonfinite projection failure readable as JSON.
    for key, value in record.items():
        if isinstance(value, float) and not math.isfinite(value):
            record[key] = None
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def compare(p, inv, name, args):
    device = torch.device(args.device)
    m, k = len(p), len(inv)
    backend = "triton" if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    layer = SiliQuantE8YLinear(p, inv, backend=backend, isa=args.isa).to(device)
    # The Python fallback unpacks 128 rows at a time in PyTorch on the same
    # device. The separate one-off CPU unpack below constructs the oracle.
    python_layer = SiliQuantE8YLinear(
        layer.weight_e8y, layer.col_inv_scale, backend="torch", verify=False
    )
    torch.set_num_threads(args.threads[0])
    start = perf_counter()
    weight = dense_oracle(p, inv, args.chunk_rows)
    rounded = weight.bfloat16()
    unpack_ms = (perf_counter() - start) * 1000
    report(layer=name, m=m, k=k, unpack_once_ms=unpack_ms, chunk_rows=args.chunk_rows)
    weight, rounded = weight.to(device), rounded.to(device)
    compat = None
    if args.compat:
        compat = SiliQuantE8YLinear(p, inv, backend="reference", verify=False).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    failures = 0
    for b in args.batches:
        x = torch.randn(b, k, generator=generator).to(device)
        xb = x.bfloat16()
        ref, ref_bf = F.linear(x, weight), F.linear(xb, rounded)
        errors = fp32_errors(layer(x), ref)
        got = layer(xb)
        # Compare the timed path against FP32 with the same rounded input.
        # The dense BF16 baseline also rounds each reconstructed weight.
        ideal = F.linear(xb.float(), weight)
        norm = ideal.norm().item()
        bf_rel = (got.float() - ideal).norm().item() / norm if norm else None
        bf_abs = (got.float() - ref_bf.float()).abs().max().item()
        bad = (got != ref_bf).sum().item()
        compat_bad = None if compat is None else (compat(xb) != ref_bf).sum().item()
        report(
            m=m,
            k=k,
            b=b,
            **errors,
            bf16_unequal=bad,
            bf16_elements=ref.numel(),
            compat_unequal=compat_bad,
            max_abs_bf16=bf_abs,
            bf16_rel_l2_vs_fp32=bf_rel,
        )
        failures += int(
            errors["fp32_outside_tolerance"] > 0
            or not math.isfinite(bf_abs)
            or bool(compat_bad)
            or (args.require_exact_bf16 and bad > 0)
        )
        if b not in args.time_batches:
            continue
        for threads in args.threads:
            torch.set_num_threads(threads)
            layer.threads = threads
            ops = {
                "fused": partial(layer, xb),
                "fp32": partial(F.linear, x, weight),
                "bf16": partial(F.linear, xb, rounded),
                "python": partial(python_layer, xb),
            }
            samples = timed(list(ops.values()), device, args.repeats, args.warmup)
            timings = dict(zip(ops, samples))
            report(
                m=m,
                k=k,
                b=b,
                threads=threads,
                unpack_to_fused_ratio=unpack_ms / timings["fused"][0],
                **metrics(timings, b, m, k, p.numel()),
            )
        torch.set_num_threads(args.threads[0])
        layer.threads = args.threads[0]
    if device.type == "cuda":
        report(m=m, k=k, peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return failures


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model-dir", action="append", type=Path, default=[])
    parser.add_argument(
        "--shape",
        action="append",
        type=parse_shape,
        metavar="MxK",
        help="Repeat for each projection",
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4, 8, 32, 128])
    parser.add_argument("--time-batches", type=int, nargs="*", default=[1, 32])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--warmup", type=int, default=5, help="Untimed calls per projection and batch"
    )
    parser.add_argument("--threads", type=int, nargs="+", default=[1])
    parser.add_argument("--isa", type=int, choices=range(4), default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=128,
        help="Dense oracle tile size in rows (0 for all rows)",
    )
    parser.add_argument("--rows", type=int, help="Read only the first N rows of each projection")
    parser.add_argument(
        "--compat", action="store_true", help="Also check the tiled BF16 compatibility backend"
    )
    parser.add_argument(
        "--require-exact-bf16", action="store_true", help="Fail on any fused BF16 difference"
    )
    args = parser.parse_args()
    if min(args.warmup, args.repeats, *args.batches, *args.threads) < 1 or args.chunk_rows < 0:
        parser.error(
            "Expected positive warmup, repeats, batches, threads and nonnegative chunk rows"
        )
    if args.rows is not None and args.rows < 1:
        parser.error("Expected a positive row count")
    settings = {
        "torch": torch.__version__,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "atol": ATOL,
        "rtol": RTOL,
    }
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        report(device=torch.cuda.get_device_name(), timing="cuda_event", **settings)
    else:
        if _native() is None:
            parser.error("Run make e8y before benchmarking the CPU")
        report(
            device="cpu", timing="perf_counter", isa=args.isa or _native().sq4_e8y_isa(), **settings
        )
    found = locate(args.model_dir)
    failures = tested = 0
    for m, k in args.shape or SHAPES:
        if args.model_dir:
            if (m, k) not in found:
                continue
            path, name = found[m, k]
            p, inv = read_pair(path, name, args.rows)
        else:
            name = "synthetic"
            p, inv = synthetic(args.rows or m, k, args.seed)
        failures += compare(p, inv, name, args)
        tested += 1
        del p, inv
        if args.device == "cuda":
            torch.cuda.empty_cache()  # Release dense baselines before the next shape.
    if not tested:
        parser.error("No matching SQ4_E8Y projections")
    if failures:
        raise SystemExit(f"{failures} numerical checks exceeded tolerance")


if __name__ == "__main__":
    main()
