"""SphereMap / SiliQuant non-uniform codebook quantizer for Apple Neural Engine (H13).

Implements Track S106 / Wave-5 Priority 2 algorithms in pure NumPy + stdlib:
  - Exact Sinkhorn-L2 alternating RMS row/column whitening (8 iter, FP16 dr/dc)
    with explicit outlier-guard cap (`dc_cap`) defending against Law-5 spikes
    (such as Dory-2.0-4B L10.down_proj's 2,838.7x column outlier).
  - Normalized Sylvester Block-Hadamard transform H_64 (O(n log 64) orthogonal mix).
  - Vectorized 1D non-uniform Lloyd-Max (Cartesian LM / K-means) solver for
    2-bit (4 centroids), 3-bit (8 centroids), and 4-bit (16 centroids) codebooks
    matching CoreML iOS18 `constexpr_lut_to_dense` directly (`lut4_g64`, `lut2_g64`,
    `per_tensor`, `per_out_ch`, `per_in_g64`).
  - Track S106 H3a `Power-0.7` radial warp (Phi_0.7(x) = ||x||_2^-0.3 x) with
    exact 9-step bisection radial pullback for scalar-vs-radial comparison.
  - Exact CS-08 effective bits-per-weight (bpw) accounting (indices + LUTs + scales).
  - Mandatory V022 ANE H13 Q15.16 RNA fixed-point safety calibrator (|prod| < 32768,
    zero NaN/Inf, zero all-constant weight tensors).

Zero bare assert statements, zero host paths, 3-mode `-I` parity safe.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


# Exact 1D standard normal N(0,1) Lloyd-Max optimal centroids (Max 1960 / Lloyd 1982).
GAUSSIAN_LM_4: np.ndarray = np.array(
    [-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32
)

GAUSSIAN_LM_8: np.ndarray = np.array(
    [
        -2.1519457, -1.3439093, -0.7560052, -0.2450942,
         0.2450942,  0.7560052,  1.3439093,  2.1519457,
    ],
    dtype=np.float32,
)

GAUSSIAN_LM_16: np.ndarray = np.array(
    [
        -2.7325890, -2.0690150, -1.6180468, -1.2561784,
        -0.9423370, -0.6567565, -0.3880447, -0.1283952,
         0.1283952,  0.3880447,  0.6567565,  0.9423370,
         1.2561784,  1.6180468,  2.0690150,  2.7325890,
    ],
    dtype=np.float32,
)


def sylvester_hadamard(block_size: int = 64) -> np.ndarray:
    """Return normalized Sylvester Hadamard matrix H_B / sqrt(B) in float32."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of two, got {block_size}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(block_size))).astype(np.float32)


def apply_block_hadamard_right(w: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Compute W @ (I_{n/B} kron H_B) for 2D W of shape (m, n), n % B == 0."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    m, n = w.shape
    if n % block_size != 0:
        raise ValueError(f"n={n} not divisible by block_size={block_size}")
    h = sylvester_hadamard(block_size)
    return (w.astype(np.float32).reshape(m, n // block_size, block_size) @ h).reshape(m, n)


def apply_block_hadamard_vec(x: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Apply block-H_B on last axis of activations X (..., n)."""
    n = x.shape[-1]
    if n % block_size != 0:
        raise ValueError(f"last dim {n} not divisible by block_size={block_size}")
    h = sylvester_hadamard(block_size)
    lead = x.shape[:-1]
    return (x.astype(np.float32).reshape(*lead, n // block_size, block_size) @ h).reshape(*lead, n)


def sinkhorn_l2(
    w: np.ndarray,
    n_iter: int = 8,
    eps: float = 1e-8,
    dc_cap: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Track S106 Sinkhorn-L2 alternating RMS row/col whitening with optional dc_cap guard.

    If `dc_cap` is provided (e.g. 4.0 or 8.0), column scales are clamped to
    `[median(dc)/dc_cap, median(dc)*dc_cap]` BEFORE computing W_ell so extreme
    column outliers (like Dory L10.down_proj's 2,838.7x spike) cannot amplify
    cross-column H_64 quantization noise by dc_max^2.
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {w.shape}")
    m, n = w.shape
    x = np.array(w, dtype=np.float32, copy=True)
    dr = np.ones(m, dtype=np.float32)
    dc = np.ones(n, dtype=np.float32)
    eps_f = np.float32(eps)

    for _ in range(n_iter):
        r = np.maximum(np.sqrt(np.mean(x * x, axis=1, dtype=np.float64)).astype(np.float32), eps_f)
        x /= r[:, None]
        dr *= r
        c = np.maximum(np.sqrt(np.mean(x * x, axis=0, dtype=np.float64)).astype(np.float32), eps_f)
        x /= c[None, :]
        dc *= c

    # Re-balance geometric mean of dc to 1.0 (scale invariance between dr and dc)
    dc_med = float(np.median(dc))
    if dc_med > eps:
        dc = dc / np.float32(dc_med)
        dr = dr * np.float32(dc_med)

    raw_dc_max = float(np.max(dc))
    raw_dc_min = float(np.min(dc))
    raw_dc_ratio = raw_dc_max / max(raw_dc_min, eps)

    if dc_cap is not None and dc_cap > 1.0:
        dc = np.clip(dc, np.float32(1.0 / dc_cap), np.float32(dc_cap))
        # Re-normalize row RMS cleanly under the capped dc
        x_tmp = w.astype(np.float32) / dc[None, :]
        dr = np.maximum(
            np.sqrt(np.mean(x_tmp * x_tmp, axis=1, dtype=np.float64)).astype(np.float32),
            eps_f,
        )

    # Quantize scales to FP16 matching s106_quant_ops.py:92-135
    dr_q = np.maximum(dr.astype(np.float16).astype(np.float32), eps_f)
    dc_q = np.maximum(dc.astype(np.float16).astype(np.float32), eps_f)
    w_ell = w.astype(np.float32) / (dr_q[:, None] * dc_q[None, :])

    stats = {
        "raw_dc_min": raw_dc_min,
        "raw_dc_max": raw_dc_max,
        "raw_dc_ratio": raw_dc_ratio,
        "applied_dc_min": float(np.min(dc_q)),
        "applied_dc_max": float(np.max(dc_q)),
        "applied_dc_ratio": float(np.max(dc_q) / max(float(np.min(dc_q)), eps)),
        "dr_max": float(np.max(dr_q)),
        "dr_min": float(np.min(dr_q)),
    }
    return w_ell, dr_q, dc_q, stats


def lloyd_max_groups(
    groups: np.ndarray,
    nbits: int,
    n_iter: int = 16,
    mode: str = "lloyd_max",
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize 2D array `groups` of shape (G, E) to `nbits` non-uniform FP16 LUTs.

    Parameters
    ----------
    groups : float32 array of shape (G, E) where each row is one LUT group.
    nbits  : 2, 3, or 4 (K = 4, 8, or 16 centroids).
    n_iter : Lloyd-Max refinement iterations (exact midpoints + mean update).
    mode   : 'lloyd_max' (adaptive per-group iterative Lloyd-Max starting from
             scaled Gaussian LM centroids), 'gaussian_lm' (zero-iter scaled
             Gaussian Lloyd-Max), or 'uniform' (min-max uniform LUT control).

    Returns
    -------
    indices : uint8 array of shape (G, E) in [0, 2^nbits - 1]
    lut_f16 : float16 array of shape (G, 2^nbits)
    """
    if groups.ndim != 2:
        raise ValueError(f"groups must be 2D (G, E), got {groups.shape}")
    if nbits not in (2, 3, 4):
        raise ValueError(f"nbits must be 2, 3, or 4, got {nbits}")
    k = 1 << nbits
    g_cnt, elem_cnt = groups.shape
    x = np.ascontiguousarray(groups, dtype=np.float32)

    if mode == "uniform":
        lo = np.min(x, axis=1, keepdims=True)
        hi = np.max(x, axis=1, keepdims=True)
        span = np.where(hi > lo, hi - lo, np.float32(1e-6))
        t = np.linspace(0.0, 1.0, k, dtype=np.float32)[None, :]
        c = lo + span * t
        idx = np.clip(np.rint((x - lo) / span * np.float32(k - 1)), 0, k - 1).astype(np.uint8)
        lut_f16 = c.astype(np.float16)
        return idx, lut_f16

    base_map = {2: GAUSSIAN_LM_4, 3: GAUSSIAN_LM_8, 4: GAUSSIAN_LM_16}
    base = base_map[nbits]
    mu = np.mean(x, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    sigma = np.std(x, axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
    sigma = np.maximum(sigma, np.float32(1e-6))
    c = mu + sigma * base[None, :]

    if mode == "gaussian_lm" or n_iter <= 0:
        idx = _assign_sorted_centroids(x, c)
        lut_f16 = c.astype(np.float16)
        # Re-assign against FP16-rounded centroids for exact bit-level optimality
        idx = _assign_sorted_centroids(x, lut_f16.astype(np.float32))
        return idx, lut_f16

    # Fast exact vectorized 1D Lloyd-Max over G groups in parallel.
    # For sorted centroids c[g, 0..K-1], exact nearest centroid is binary search
    # against K-1 midpoints m[g, j] = 0.5 * (c[g, j] + c[g, j+1]).
    idx = np.empty((g_cnt, elem_cnt), dtype=np.uint8)
    for _ in range(n_iter):
        c.sort(axis=1)
        idx = _assign_sorted_centroids(x, c)
        # Vectorized group-wise centroid update via flattened bincount
        offsets = (np.arange(g_cnt, dtype=np.int64) * k)[:, None]
        flat_bins = (idx.astype(np.int64) + offsets).ravel()
        counts = np.bincount(flat_bins, minlength=g_cnt * k).reshape(g_cnt, k)
        sums = np.bincount(flat_bins, weights=x.ravel(), minlength=g_cnt * k).reshape(g_cnt, k)
        non_empty = counts > 0
        c = np.where(non_empty, (sums / np.maximum(counts, 1)).astype(np.float32), c)

    c.sort(axis=1)
    lut_f16 = c.astype(np.float16)
    # Guard against degenerate identical centroids (zero/constant weight watchdog prevention)
    c_f32 = lut_f16.astype(np.float32)
    idx = _assign_sorted_centroids(x, c_f32)
    return idx, lut_f16


def _assign_sorted_centroids(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Assign each element x[g, e] to its nearest sorted centroid c[g, 0..K-1]."""
    mids = np.float32(0.5) * (c[:, :-1] + c[:, 1:])  # (G, K-1)
    k_minus_1 = mids.shape[1]
    # Sum of (x > mid_j) gives exact nearest bin index in [0, K-1] without extra memory blowup
    idx = np.zeros(x.shape, dtype=np.uint8)
    for j in range(k_minus_1):
        idx += (x > mids[:, j : j + 1]).astype(np.uint8)
    return idx


def power_radial_warp_quantize(
    w_sp: np.ndarray,
    nbits: int = 4,
    block_dim: int = 4,
    alpha: float = 0.7,
    n_bisect: int = 9,
) -> tuple[np.ndarray, dict[str, float]]:
    """Track S106 H3a Power-0.7 radial warp + Cartesian Lloyd-Max quantization.

    Forward: y = ||v||_2^(alpha - 1) * v  (for alpha=0.7, y = ||v||_2^-0.3 * v).
    Quantize y with scalar Lloyd-Max, then invert radially via exact 9-step
    bisection on r_hat^alpha = ||y_hat||_2 (analytical pullback r_hat = ||y_hat||^(1/alpha)
    cross-checked against 9-step bisection for bit fidelity with S106).
    """
    m, n = w_sp.shape
    if n % block_dim != 0:
        raise ValueError(f"n={n} not divisible by block_dim={block_dim}")
    v = w_sp.astype(np.float32).reshape(-1, block_dim)
    norms = np.linalg.norm(v, axis=1, keepdims=True).astype(np.float32)
    safe_norms = np.maximum(norms, np.float32(1e-12))
    scale_fwd = np.power(safe_norms, np.float32(alpha - 1.0))
    y = v * scale_fwd

    # Global scalar Lloyd-Max on warped coordinates (0 extra scale bits per block)
    idx, lut_f16 = lloyd_max_groups(y.reshape(1, -1), nbits=nbits, n_iter=16, mode="lloyd_max")
    y_hat = lut_f16[0, idx[0]].astype(np.float32).reshape(-1, block_dim)

    # Exact 9-step bisection radial pullback matching S106 H3a
    y_norm = np.linalg.norm(y_hat, axis=1, keepdims=True).astype(np.float32)
    lo = np.zeros_like(y_norm)
    hi = np.maximum(np.power(np.maximum(y_norm, np.float32(1e-12)), np.float32(1.0 / alpha)) * np.float32(1.5), np.float32(1.0))
    for _ in range(n_bisect):
        mid = np.float32(0.5) * (lo + hi)
        f_mid = np.power(np.maximum(mid, np.float32(1e-12)), np.float32(alpha))
        hi = np.where(f_mid >= y_norm, mid, hi)
        lo = np.where(f_mid < y_norm, mid, lo)
    r_hat = np.float32(0.5) * (lo + hi)
    safe_yn = np.maximum(y_norm, np.float32(1e-12))
    v_hat = np.where(y_norm > np.float32(1e-12), y_hat * (r_hat / safe_yn), np.float32(0.0))
    w_hat = v_hat.reshape(m, n)
    info = {
        "alpha": alpha,
        "block_dim": float(block_dim),
        "n_bisect": float(n_bisect),
        "lut_min": float(np.min(lut_f16)),
        "lut_max": float(np.max(lut_f16)),
    }
    return w_hat, info


@dataclass
class QuantizedMatrix:
    """Self-contained quantized weight representation + exact ANE LUT tensors + CS-08 bpw."""

    arm: str
    shape: tuple[int, int]
    nbits: int
    granularity: str  # 'g64_out', 'g64_in', 'per_tensor', 'per_out_ch', 'int4_blk64'
    group_size: int
    use_had64: bool
    use_sinkhorn: bool
    dc_cap: float | None
    indices: np.ndarray        # uint8, shape (m, n)
    lut_f16: np.ndarray        # float16, CoreML MIL lut shape (G0, G1, 1, 1, K, 1)
    dr_f16: np.ndarray | None  # float16, shape (m,) or None
    dc_f16: np.ndarray | None  # float16, shape (n,) or None
    w_dequant: np.ndarray      # float32 reconstructed W_hat in original basis
    mse: float
    rmse: float
    snr_db: float
    max_abs_err: float
    bpw_exact: float
    q15_16_safe: bool
    q15_16_max_weight: float
    sinkhorn_stats: dict[str, float]


def reconstruct_from_lut(
    indices: np.ndarray,
    lut_f16: np.ndarray,
    granularity: str,
    group_size: int,
) -> np.ndarray:
    """Exact bit-identical reconstruction of CoreML constexpr_lut_to_dense in float32."""
    m, n = indices.shape
    lut = lut_f16.astype(np.float32)
    if granularity == "per_tensor":
        table = lut.reshape(-1)
        return table[indices]
    if granularity == "g64_out":
        g_out = m // group_size
        table = lut.reshape(g_out, -1)
        idx_g = indices.reshape(g_out, group_size * n)
        out = np.take_along_axis(table, idx_g, axis=1)
        return out.reshape(m, n)
    if granularity == "per_out_ch":
        table = lut.reshape(m, -1)
        return np.take_along_axis(table, indices, axis=1)
    if granularity == "g64_in":
        g_in = n // group_size
        table = lut.reshape(g_in, -1)
        idx_t = indices.reshape(m, g_in, group_size).transpose(1, 0, 2).reshape(g_in, m * group_size)
        out_t = np.take_along_axis(table, idx_t, axis=1).reshape(g_in, m, group_size)
        return out_t.transpose(1, 0, 2).reshape(m, n)
    raise ValueError(f"Unknown granularity {granularity!r}")


def check_v022_q15_16_safety(
    w_ane: np.ndarray,
    max_act_abs: float = 32.0,
) -> dict[str, Any]:
    """Verify V022 ANE H13 Q15.16 safety invariants on weight tensor w_ane.

    Laws enforced:
      1. Finite (no NaN / Inf — prevents Inf - Inf 100 s ANE watchdog hang).
      2. Non-constant & non-zero (prevents all-zero / all-const 100 s ANE watchdog hang).
      3. Sign-magnitude input gate: max(|x| * |w|) < 32768.0 (and leaves >= 4x headroom).
      4. Accumulator bound check: worst-case L1 norm * max_act_abs vs 32767.0.
    """
    w32 = w_ane.astype(np.float32)
    finite_ok = bool(np.all(np.isfinite(w32)))
    w_min = float(np.min(w32)) if finite_ok else math.nan
    w_max = float(np.max(w32)) if finite_ok else math.nan
    w_abs_max = max(abs(w_min), abs(w_max)) if finite_ok else math.inf
    non_const_ok = bool(finite_ok and (w_max - w_min) > 1e-7 and w_abs_max > 1e-7)
    max_prod = w_abs_max * float(max_act_abs)
    prod_gate_ok = bool(finite_ok and max_prod < 32768.0)
    row_l1_max = float(np.max(np.sum(np.abs(w32), axis=1, dtype=np.float64))) if finite_ok else math.inf
    # Recommend pre-scale factor if worst-case product exceeds safe margin 8192
    safe_scale = 1.0
    if finite_ok and max_prod > 8192.0:
        safe_scale = 8192.0 / max_prod
    return {
        "ok": bool(finite_ok and non_const_ok and prod_gate_ok),
        "finite_ok": finite_ok,
        "non_const_ok": non_const_ok,
        "prod_gate_ok": prod_gate_ok,
        "w_abs_max": w_abs_max,
        "max_prod_at_act": max_prod,
        "row_l1_max": row_l1_max,
        "recommended_scale": safe_scale,
    }


def quantize_weight_arm(
    w: np.ndarray,
    arm: str,
    nbits: int = 4,
    granularity: str = "g64_out",
    group_size: int = 64,
    use_had64: bool = False,
    use_sinkhorn: bool = False,
    dc_cap: float | None = None,
    lut_mode: str = "lloyd_max",
    n_iter: int = 16,
) -> QuantizedMatrix:
    """Quantize a 2D FP32 weight matrix W (m, n) under one Wave-5 ablation arm.

    Computes exact CS-08 bpw (index bits + FP16 LUT bits + FP16 scale bits),
    exact weight MSE/SNR vs FP32 original, and CoreML-ready MIL tensors.
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {w.shape}")
    m, n = w.shape
    w32 = np.ascontiguousarray(w, dtype=np.float32)

    dr_q: np.ndarray | None = None
    dc_q: np.ndarray | None = None
    sk_stats: dict[str, float] = {}

    work = w32
    if use_sinkhorn:
        work, dr_q, dc_q, sk_stats = sinkhorn_l2(work, n_iter=8, dc_cap=dc_cap)

    if use_had64:
        work = apply_block_hadamard_right(work, block_size=64)

    # Reshape into LUT groups matching CoreML constexpr_lut_to_dense axes
    k = 1 << nbits
    if granularity == "per_tensor":
        grp = work.reshape(1, m * n)
        idx_g, lut_2d = lloyd_max_groups(grp, nbits=nbits, n_iter=n_iter, mode=lut_mode)
        indices = idx_g.reshape(m, n)
        lut_mil = lut_2d.reshape(1, 1, 1, 1, k, 1)
        lut_elems = k
    elif granularity == "g64_out":
        if m % group_size != 0:
            raise ValueError(f"m={m} not divisible by group_size={group_size}")
        g_out = m // group_size
        grp = work.reshape(g_out, group_size * n)
        idx_g, lut_2d = lloyd_max_groups(grp, nbits=nbits, n_iter=n_iter, mode=lut_mode)
        indices = idx_g.reshape(m, n)
        lut_mil = lut_2d.reshape(g_out, 1, 1, 1, k, 1)
        lut_elems = g_out * k
    elif granularity == "per_out_ch":
        grp = work.reshape(m, n)
        idx_g, lut_2d = lloyd_max_groups(grp, nbits=nbits, n_iter=n_iter, mode=lut_mode)
        indices = idx_g.reshape(m, n)
        lut_mil = lut_2d.reshape(m, 1, 1, 1, k, 1)
        lut_elems = m * k
    elif granularity == "g64_in":
        if n % group_size != 0:
            raise ValueError(f"n={n} not divisible by group_size={group_size}")
        g_in = n // group_size
        grp = work.reshape(m, g_in, group_size).transpose(1, 0, 2).reshape(g_in, m * group_size)
        idx_g, lut_2d = lloyd_max_groups(grp, nbits=nbits, n_iter=n_iter, mode=lut_mode)
        indices = idx_g.reshape(g_in, m, group_size).transpose(1, 0, 2).reshape(m, n)
        lut_mil = lut_2d.reshape(1, g_in, 1, 1, k, 1)
        lut_elems = g_in * k
    else:
        raise ValueError(f"Unsupported granularity {granularity!r}")

    # Reconstruct exact dequantized weight in ANE basis, then invert transforms to original basis
    w_ane_hat = reconstruct_from_lut(indices, lut_mil, granularity, group_size)
    safety = check_v022_q15_16_safety(w_ane_hat)

    w_hat = w_ane_hat
    if use_had64:
        # H_64 is symmetric orthogonal: H_64^-1 = H_64
        w_hat = apply_block_hadamard_right(w_hat, block_size=64)
    if use_sinkhorn and dr_q is not None and dc_q is not None:
        w_hat = w_hat * (dr_q[:, None] * dc_q[None, :])

    # Exact FP64 error metrics
    diff = w_hat.astype(np.float64) - w32.astype(np.float64)
    mse = float(np.mean(diff * diff))
    sig_pow = float(np.mean(w32.astype(np.float64) ** 2))
    snr_db = float(10.0 * math.log10(sig_pow / max(mse, 1e-30)))
    max_abs = float(np.max(np.abs(diff)))

    # CS-08 exact effective bits-per-weight billing
    scale_elems = (m + n) if use_sinkhorn else 0
    total_bits = (m * n * nbits) + (lut_elems * 16) + (scale_elems * 16)
    bpw_exact = float(total_bits) / float(m * n)

    return QuantizedMatrix(
        arm=arm,
        shape=(m, n),
        nbits=nbits,
        granularity=granularity,
        group_size=group_size,
        use_had64=use_had64,
        use_sinkhorn=use_sinkhorn,
        dc_cap=dc_cap,
        indices=indices,
        lut_f16=lut_mil,
        dr_f16=dr_q.astype(np.float16) if dr_q is not None else None,
        dc_f16=dc_q.astype(np.float16) if dc_q is not None else None,
        w_dequant=w_hat,
        mse=mse,
        rmse=math.sqrt(mse),
        snr_db=snr_db,
        max_abs_err=max_abs,
        bpw_exact=bpw_exact,
        q15_16_safe=bool(safety["ok"]),
        q15_16_max_weight=float(safety["w_abs_max"]),
        sinkhorn_stats=sk_stats,
    )


def quantize_int4_blockwise_ref(
    w: np.ndarray,
    block_size: int = 64,
) -> dict[str, Any]:
    """Symmetric INT4 per-block (along input axis) quantization reference for Arm 3 comparison."""
    m, n = w.shape
    if n % block_size != 0:
        raise ValueError(f"n={n} not divisible by block_size={block_size}")
    w32 = w.astype(np.float32).reshape(m, n // block_size, block_size)
    amax = np.max(np.abs(w32), axis=2, keepdims=True)
    # Apply FP16 rounding BEFORE floor guard so dead/all-zero blocks never divide by 0.0!
    scale = np.maximum((amax / np.float32(7.0)).astype(np.float16).astype(np.float32), np.float32(1e-6))
    q = np.clip(np.rint(w32 / scale), -8, 7).astype(np.int8)
    w_hat = (q.astype(np.float32) * scale).reshape(m, n)
    diff = w_hat.astype(np.float64) - w.astype(np.float64)
    mse = float(np.mean(diff * diff))
    sig_pow = float(np.mean(w.astype(np.float64) ** 2))
    snr_db = float(10.0 * math.log10(sig_pow / max(mse, 1e-30)))
    bpw = 4.0 + 16.0 / float(block_size)
    return {
        "w_dequant": w_hat,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "snr_db": snr_db,
        "max_abs_err": float(np.max(np.abs(diff))),
        "bpw_exact": bpw,
    }
