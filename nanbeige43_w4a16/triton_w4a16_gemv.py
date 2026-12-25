"""Inference-only Ampere W4A16 for row-major signed nibbles and FP16 group scales."""

import torch
import triton
import triton.language as tl

GROUP_SIZE = 128
_GROUP = tl.constexpr(GROUP_SIZE)


@triton.jit
def _unpack_pair(packed):
    low = ((packed & 15) ^ 8).to(tl.int32) - 8
    high = ((packed >> 4) ^ 8).to(tl.int32) - 8
    return low, high


@triton.jit
def _gemv(X, W, S, Bias, Y, Partial, N: tl.constexpr, K: tl.constexpr,
          M: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, SPLITS: tl.constexpr,
          HAS_BIAS: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    p = tl.program_id(1) * BP + tl.arange(0, BP)
    valid = (n[:, None] < N) & (p[None, :] < K // 2)
    packed = tl.load(W + n[:, None] * (K // 2) + p[None, :], valid, 0)
    scale = tl.load(S + n[:, None] * (K // _GROUP) + p[None, :] // (_GROUP // 2),
                    valid, 0).to(tl.float32)
    low, high = _unpack_pair(packed)
    low = (low.to(tl.float32) * scale).to(tl.float16).to(tl.float32)
    high = (high.to(tl.float32) * scale).to(tl.float16).to(tl.float32)

    for m in tl.static_range(M):
        even = tl.load(X + m * K + 2 * p, p < K // 2, 0).to(tl.float32)
        odd = tl.load(X + m * K + 2 * p + 1, p < K // 2, 0).to(tl.float32)
        acc = tl.sum(tl.fma(low, even[None, :], high * odd[None, :]), axis=1)
        if SPLITS == 1:
            if HAS_BIAS:
                acc += tl.load(Bias + n, n < N, 0).to(tl.float32)
            tl.store(Y + m * N + n, acc, n < N)
        else:
            tl.store(Partial + (m * SPLITS + tl.program_id(1)) * N + n, acc, n < N)


@triton.jit
def _finish_gemv(Partial, Bias, Y, N: tl.constexpr, SPLITS: tl.constexpr,
                 BS: tl.constexpr, BN: tl.constexpr, HAS_BIAS: tl.constexpr):
    m = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    s = tl.arange(0, BS)
    acc = tl.sum(tl.load(Partial + (m * SPLITS + s[:, None]) * N + n[None, :],
                         (s[:, None] < SPLITS) & (n[None, :] < N), 0), axis=0)
    if HAS_BIAS:
        acc += tl.load(Bias + n, n < N, 0).to(tl.float32)
    tl.store(Y + m * N + n, acc, n < N)


@triton.jit
def _gemm(X, W, S, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_BIAS: tl.constexpr):
    # Adjacent programs reuse weight tiles across a group of four activation tiles.
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    block = tl.program_id(0)
    group = block // (4 * grid_n)
    active_m = tl.minimum(grid_m - group * 4, 4)
    m = (group * 4 + block % (4 * grid_n) % active_m) * BM + tl.arange(0, BM)
    n = (block % (4 * grid_n) // active_m) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    p = tl.arange(0, BK // 2)

    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        base = tile * BK
        a = tl.load(X + m[:, None] * K + base + k[None, :],
                    (m[:, None] < M) & (base + k[None, :] < K), 0)
        packed = tl.load(W + n[:, None] * (K // 2) + base // 2 + p[None, :],
                         (n[:, None] < N) & (base // 2 + p[None, :] < K // 2), 0)
        scale = tl.load(S + n * (K // _GROUP) + base // _GROUP,
                        n < N, 0).to(tl.float32)
        low, high = _unpack_pair(packed)
        low = (low.to(tl.float32) * scale[:, None]).to(tl.float16)
        high = (high.to(tl.float32) * scale[:, None]).to(tl.float16)
        b = tl.interleave(low, high).T
        acc = tl.dot(a, b, acc)

    if HAS_BIAS:
        acc += tl.load(Bias + n, n < N, 0)[None, :].to(tl.float32)
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def _launch_gemv(x, packed, scales, bias, y, block_n, block_pairs, warps):
    m, k = x.shape
    n = packed.shape[0]
    splits = triton.cdiv(k // 2, block_pairs)
    partial = torch.empty((m, splits, n), device=x.device, dtype=torch.float32) if splits > 1 else y
    _gemv[(triton.cdiv(n, block_n), splits)](
        x, packed, scales, bias, y, partial, n, k, m, block_n, block_pairs, splits,
        bias is not None, num_warps=warps,
    )
    if splits > 1:
        _finish_gemv[(triton.cdiv(n, 128), m)](
            partial, bias, y, n, splits, triton.next_power_of_2(splits), 128, bias is not None,
        )


def _decode_tile(n, k, m):
    if m == 1 and (n <= 1024 or (n == 6144 and k == 3072)):
        return 16, 256, 4
    return 8, 512, 4


def _launch_gemm(x, packed, scales, bias, y):
    m, k = x.shape
    n = packed.shape[0]
    bm, bn, bk = (16 if m <= 16 else 32), 64, 64
    _gemm[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        x, packed, scales, bias, y, m, n, k, bm, bn, bk, bias is not None,
        num_warps=4, num_stages=3,
    )


def w4a16_linear(x, packed, scales, bias=None):
    """Compute x @ W.T with FP16 dequantization rounding and FP32 accumulation."""
    if x.ndim == 0 or x.dtype != torch.float16 or not x.is_cuda:
        raise RuntimeError("Triton W4A16 requires a CUDA FP16 activation with at least one dimension.")
    k = x.shape[-1]
    if not k or k % GROUP_SIZE or packed.ndim != 2 or packed.shape[1] != k // 2:
        raise RuntimeError("W4A16 requires a complete group-128 packed matrix matching the activation.")
    n = packed.shape[0]
    if (packed.dtype != torch.uint8 or scales.dtype != torch.float16
            or scales.shape != (n, k // GROUP_SIZE)
            or any(t.device != x.device or not t.is_contiguous() for t in (packed, scales))):
        raise RuntimeError("W4A16 requires contiguous, same-device uint8 packed weights and FP16 scales.")
    if bias is not None and (bias.shape != (n,) or bias.device != x.device
                             or bias.dtype != x.dtype or not bias.is_contiguous()):
        raise RuntimeError("W4A16 bias must be a contiguous, same-device FP16 output vector.")
    output_shape = (*x.shape[:-1], n)
    x = x.reshape(-1, k).contiguous()
    m = x.shape[0]
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m and n:
        if m <= 8:
            _launch_gemv(x, packed, scales, bias, y, *_decode_tile(n, k, m))
        else:
            _launch_gemm(x, packed, scales, bias, y)
    return y.view(output_shape)


@triton.jit
def _rms_norm(X, W, Y, K: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
    square_mean = tl.sum(x * x, 0) / K
    normalized = (x * tl.rsqrt(square_mean + EPS)).to(tl.float16)
    w = tl.load(W + k, k < K, 0)
    # Match Nanbeige's FP16 cast before applying the learned weight.
    tl.store(Y + row * K + k, normalized * w, k < K)


def decode_rms_norm(x, weight, eps):
    """Fuse the per-token FP32 reduction and FP16 scaling on the decode path."""
    y = torch.empty_like(x)
    k = x.shape[-1]
    _rms_norm[(x.numel() // k,)](
        x, weight, y, k, triton.next_power_of_2(k), eps, num_warps=4, enable_fp_fusion=False,
    )
    return y
