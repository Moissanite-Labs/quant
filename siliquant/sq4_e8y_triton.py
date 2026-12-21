# SPDX-License-Identifier: Apache-2.0
"""CUDA inference for SQ4_E8Y-PCWSC-v2, with FP32 accumulation."""

import triton
import triton.language as tl


@triton.jit
def _butterfly(t):
    a, b = tl.split(t)
    return a + b, a - b


@triton.jit
def _transform(X, Inv, XT, K: tl.constexpr, BLOCK: tl.constexpr, DECODE: tl.constexpr):
    # BLOCK divides K. Each of the three splits removes one low index bit.
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offset).to(tl.float32) * tl.load(Inv + offset % K)
    p, n = _butterfly(tl.reshape(x, (BLOCK // 8, 2, 2, 2)))
    pp, pn = _butterfly(p)
    np, nn = _butterfly(n)
    a, e = _butterfly(pp)
    c, g = _butterfly(pn)
    b, f = _butterfly(np)
    d, h = _butterfly(nn)
    even = tl.join(tl.join(a, e), tl.join(c, g))
    odd = tl.join(tl.join(b, f), tl.join(d, h))
    y = tl.reshape(tl.join(even, odd), (BLOCK,))
    if DECODE:
        # Each lane can read the same coordinate of consecutive E8 groups.
        y = tl.reshape(tl.trans(tl.reshape(y, (32, 8))), (BLOCK,))
    tl.store(XT + offset, y * 0.3535533905932738)


@triton.jit
def _divide(x, D: tl.constexpr):
    # Correct the rounded reciprocal product with its exact residual. The odd
    # divisors 255 and 31 (15.5 = 31/2) leave at least 1/510 ulp to a midpoint.
    # This keeps the two rounding points without a divergent div.rn slow path.
    q = x * (1.0 / D)
    return tl.fma(tl.fma(-D, q, x), 1.0 / D, q)


@triton.jit
def _groups(Packed, rows, sb, first, M: tl.constexpr, K: tl.constexpr, GROUPS: tl.constexpr):
    # View each aligned 144-byte superblock as 4 header and 32 payload words.
    base = Packed + (rows.to(tl.int64) * (K // 256) + sb) * 36
    live = rows < M
    idx = first + tl.arange(0, GROUPS)
    data = tl.load(base[:, None] + 4 + idx[None, :], live[:, None], 0).to(tl.uint32)
    bits = tl.load(base + 3, live, 0).to(tl.uint32)
    bias = ((bits[:, None] >> idx[None, :]) & 1).to(tl.uint32)

    # One scale covers four consecutive words. Both divisions round to FP32.
    d = tl.load(base, live, 0).to(tl.float32, bitcast=True)
    sub = (base + 1).to(tl.pointer_type(tl.uint8))
    sc = tl.load(sub[:, None] + (first // 4 + tl.arange(0, GROUPS // 4))[None, :], live[:, None], 0)
    raw = d[:, None] * sc.to(tl.float32)
    step = _divide(_divide(raw, 255.0), 15.5)
    step = tl.where(tl.abs(raw) == float("inf"), raw, step)
    step = tl.where(sc == 0, 0.0, tl.maximum(step, 1.0e-12))
    return data, bias, step


def _decode_tiles(configs, args, **kwargs):
    return [c for c in configs if c.kwargs["SPLITS"] <= args["K"] // 256]


@triton.autotune(
    configs=[
        triton.Config({"ROWS": r, "SPLITS": s}, num_warps=r // 4, num_stages=1)
        for r, s in ((4, 1), (8, 1), (8, 2), (16, 4), (16, 8))
    ],
    key=["B", "M", "K", "SM"],
    prune_configs_by={"early_config_prune": _decode_tiles},
)
@triton.jit
def _decode(
    XT,
    Packed,
    Partial,
    B: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    SM: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
):
    split = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    # Eight lanes of a warp own a row. Each lane loads four adjacent
    # little-endian words (one subscale) and reuses them for all tokens.
    acc = ()
    for t in tl.static_range(B):
        acc += (tl.full((ROWS,), 0.0, tl.float32),)
    for sb in range(split, K // 256, SPLITS):
        data, bias, step = _groups(Packed, rows, sb, 0, M, K, 32)
        new = ()
        for t in tl.static_range(B):
            src = XT + t * K + sb * 256 + tl.arange(0, 32)
            dot = tl.full((ROWS, 32), 0.0, tl.float32)
            for i in tl.static_range(8):
                x = tl.load(tl.broadcast_to(src[None, :] + i * 32, (ROWS, 32)))
                # The FP32 spacing at 2**23 is one. Set mantissa bits
                # 1..4 to the nibble and bit 0 to its E8 coset. Subtracting
                # 2**23 + 16 gives exactly 2*n + c - 16 without int-to-float.
                if i == 0:
                    word = data << 1
                else:
                    word = data >> (4 * i - 1)
                z = ((word & 30) | (bias | 0x4B000000)).to(tl.float32, bitcast=True) - 8388624.0
                dot = tl.fma(z, x, dot)
            groups = tl.sum(tl.reshape(dot, (ROWS, 8, 4)), axis=2)
            new += (acc[t] + tl.sum(groups * step, axis=1),)
        acc = new
    for t in tl.static_range(B):
        dest = (split * B + t) * M + rows
        tl.store(Partial + dest, acc[t], rows < M)


@triton.jit
def _half_tile(tile, bound):
    # A finite half input can overflow after H8. Conversely the 1e-12
    # weight floor can round to zero. Move the leading bit of each row's
    # bound to bit 12 with a power of two, leaving headroom for rounding.
    exponent = tl.maximum(bound.to(tl.int32, bitcast=True) >> 23, 13) - 12
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    return (tile * reciprocal[:, None]).to(tl.float16), scale


def _prefill_tiles(configs, args, **kwargs):
    # Keep the IEEE path small. Hopper needs 64 output rows for WGMMA.
    if args["PRECISION"] == "fp32":
        return [c for c in configs if c.kwargs["ROWS"] == 16]
    if args["PRECISION"] == "fp16":
        # The FP16 normalisation needs extra live registers.
        return [c for c in configs if c.kwargs["ROWS"] == 64 and c.kwargs["BATCH"] <= 32]
    min_rows = 64 if args["SM"] >= 90 else 32
    return [
        c
        for c in configs
        if c.kwargs["ROWS"] >= min_rows and c.kwargs["BATCH"] <= max(32, args["BUCKET"])
    ]


@triton.autotune(
    configs=[
        triton.Config({"ROWS": r, "BATCH": b, "BLOCK": k}, num_warps=4, num_stages=s)
        for r, b, k, s in (
            (16, 16, 128, 1),
            (32, 16, 128, 2),
            (32, 32, 128, 2),
            (64, 16, 64, 3),
            (64, 32, 64, 3),
            (64, 64, 64, 3),
        )
    ],
    key=["BUCKET", "M", "K", "SM", "SPLITS", "PRECISION"],
    prune_configs_by={"early_config_prune": _prefill_tiles},
)
@triton.jit
def _prefill(
    XT,
    Packed,
    Out,
    B,
    M: tl.constexpr,
    K: tl.constexpr,
    SM: tl.constexpr,
    BUCKET: tl.constexpr,
    SPLITS: tl.constexpr,
    PRECISION: tl.constexpr,
    ROWS: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    tokens = tl.program_id(1) * BATCH + tl.arange(0, BATCH)
    acc = tl.zeros((ROWS, BATCH), tl.float32)
    split = tl.program_id(2)
    for start in range(split * BLOCK, K, SPLITS * BLOCK):
        data, bias, step = _groups(Packed, rows, start // 256, (start % 256) // 8, M, K, BLOCK // 8)
        shifts = 4 * tl.arange(0, 8)
        n = (data[:, :, None] >> shifts[None, None, :]) & 15
        bits = (n << 1) | (bias[:, :, None] | 0x4B000000)
        z = tl.reshape(bits.to(tl.float32, bitcast=True) - 8388624.0, (ROWS, BLOCK // 32, 32))
        q = tl.reshape(z * step[:, :, None], (ROWS, BLOCK))
        col = start + tl.arange(0, BLOCK)
        src = tokens.to(tl.int64)[:, None] * K + col[None, :]
        x = tl.load(XT + src, tokens[:, None] < B, 0.0)
        if PRECISION == "fp16":
            qh, qs = _half_tile(q, 16.0 * tl.max(step, axis=1))
            xh, xs = _half_tile(x, tl.max(tl.abs(x), axis=1))
            part = tl.dot(qh, tl.trans(xh))
            acc += part * qs[:, None] * xs[None, :]
        elif PRECISION == "fp32":
            # Bound the length of the FMA chain for FP32 oracle comparisons.
            part = tl.dot(q, tl.trans(x), input_precision="ieee")
            acc = tl.where(start == 0, part, acc + part)
        else:
            acc = tl.dot(q.to(XT.dtype.element_ty), tl.trans(x), acc)
    dest = (split * B + tokens.to(tl.int64)[:, None]) * M + rows[None, :]
    tl.store(Out + dest, tl.trans(acc), (tokens[:, None] < B) & (rows[None, :] < M))


def linear(x, packed, inv):
    """Multiply contiguous CUDA tensors [B,K], [M,K/256,144], [K] into FP32 [B,M]."""
    import torch

    b, k = x.shape
    m = packed.shape[0]
    if (
        k == 0
        or k % 256
        or packed.shape != (m, k // 256, 144)
        or inv.shape != (k,)
        or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or inv.dtype != torch.float32
        or packed.dtype != torch.uint8
        or not x.is_cuda
        or packed.device != x.device
        or inv.device != x.device
        or not all(t.is_contiguous() for t in (x, packed, inv))
    ):
        raise ValueError(
            "Expected contiguous activations, FP32 scales, and packed SQ4_E8Y CUDA weights"
        )
    if not b or not m:
        return x.new_empty((b, m), dtype=torch.float32)
    with torch.cuda.device(x.device):
        if packed.data_ptr() % 16:
            packed = packed.clone()
        words = packed.view(torch.int32)
        props = torch.cuda.get_device_properties(x.device)
        sm = 10 * props.major + props.minor
        decode = b <= 8
        xt = torch.empty_like(
            x, dtype=torch.float32 if decode or x.dtype == torch.float16 else x.dtype
        )
        _transform[(b * k // 256,)](x, inv, xt, k, 256, decode, num_warps=1)
        if decode:
            partial = torch.empty((min(8, k // 256), b, m), device=x.device, dtype=torch.float32)
            splits = 1

            def decode_grid(c):
                # The final launch uses the winning split count. Keep it local
                # to this call so other shapes cannot change the reduction.
                nonlocal splits
                splits = c["SPLITS"]
                return triton.cdiv(m, c["ROWS"]), splits

            _decode[decode_grid](xt, words, partial, b, m, k, sm)
        else:
            # Short prompts can leave most SMs idle with 64-row tiles.
            # Divide K only while the grid is small enough to benefit.
            bucket = min(64, triton.next_power_of_2(b))
            tiles = triton.cdiv(m, 64) * triton.cdiv(b, bucket)
            splits = min(4, max(1, k // 1024), triton.cdiv(2 * props.multi_processor_count, tiles))
            precision = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[
                x.dtype
            ]
            if x.dtype == torch.float32:
                splits = 1
            partial = torch.empty((splits, b, m), device=x.device, dtype=torch.float32)

            def prefill_grid(c):
                return triton.cdiv(m, c["ROWS"]), triton.cdiv(b, c["BATCH"]), splits

            _prefill[prefill_grid](xt, words, partial, b, m, k, sm, bucket, splits, precision)
        return partial[0] if splits == 1 else partial[:splits].sum(dim=0)
