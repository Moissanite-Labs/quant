"""Beehive E8+H64 quantizer, exact RM(1,4)->E8->BW16 verifier, PostTrain-KN, and bent_4 NVFP4/INT4 benchmark.

Pure Python standard-library implementation (zero external dependencies, zero GPU):
1. Exact integer/Fraction lattice chain verifier: RM(1,4) -> E8 -> Lambda_A(RM(1,4)) vs true index-2 BW16.
2. Beehive E8 + H64 orthogonal Hadamard + Conway-Sloane E8 Voronoi code quantizer (bit-exact mod-M packing).
3. Boundary PostTrain-KN (diagonal & full GL(k) SPD Kempf-Ness harmonic gauge post-training balancer).
4. Maiorana-McFarland bent_4 16-D flat-spectrum orthogonal transform benchmark for NVFP4 & INT4 quantization.
"""

from __future__ import annotations

from bisect import bisect_left
from fractions import Fraction
import math
import random
from typing import Sequence


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _require_finite(val: float, name: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


# ---------------------------------------------------------------------------
# 1. Exact int/Fraction RM(1,4) -> E8 -> Lambda_A(RM(1,4)) vs True BW16 Verifier
# ---------------------------------------------------------------------------

def generate_rm14_codewords() -> tuple[tuple[int, ...], ...]:
    """Generate all 32 exact binary codewords of first-order Reed-Muller code RM(1,4) in F_2^16."""
    codewords: list[tuple[int, ...]] = []
    for c0 in (0, 1):
        for c1 in (0, 1):
            for c2 in (0, 1):
                for c3 in (0, 1):
                    for c4 in (0, 1):
                        cw = tuple(
                            c0
                            ^ (c1 & (x & 1))
                            ^ (c2 & ((x >> 1) & 1))
                            ^ (c3 & ((x >> 2) & 1))
                            ^ (c4 & ((x >> 3) & 1))
                            for x in range(16)
                        )
                        codewords.append(cw)
    return tuple(codewords)


def _exact_det_fraction(mat: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact Gaussian elimination determinant over Q (Fraction)."""
    n = len(mat)
    a = [list(row) for row in mat]
    sign = Fraction(1, 1)
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if a[r][col] != 0:
                piv = r
                break
        if piv == -1:
            return Fraction(0, 1)
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            sign = -sign
        pv = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / pv
            if factor != 0:
                for c in range(col, n):
                    a[r][c] -= factor * a[col][c]
    det = sign
    for i in range(n):
        det *= a[i][i]
    return det


def _build_e8_roots_exact() -> list[tuple[Fraction, ...]]:
    """Construct all 240 exact minimal roots (norm^2 = 2) of the Gosset lattice E8 over Q."""
    roots: list[tuple[Fraction, ...]] = []
    zero = Fraction(0, 1)
    one = Fraction(1, 1)
    half = Fraction(1, 2)
    # 112 integer roots: permutations of (+/-1, +/-1, 0^6)
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-one, one):
                for sj in (-one, one):
                    v = [zero] * 8
                    v[i] = si
                    v[j] = sj
                    roots.append(tuple(v))
    # 128 half-integer roots: (+/-1/2)^8 with even number of minus signs
    for mask in range(256):
        if mask.bit_count() % 2 == 0:
            v = tuple(-half if ((mask >> k) & 1) else half for k in range(8))
            roots.append(v)
    return roots


def verify_rm14_e8_bw16_chain() -> dict[str, object]:
    """Verify RM(1,4) -> E8 -> Lambda_A(RM(1,4)) vs true index-2 BW16 in exact int/Fraction arithmetic."""
    codewords = generate_rm14_codewords()
    _require(len(codewords) == 32, "RM(1,4) must have 32 codewords")
    cw_set = set(codewords)
    _require(len(cw_set) == 32, "RM(1,4) codewords must be distinct")

    # Verify linearity & weight enumerator
    weights: dict[int, int] = {}
    for cw in codewords:
        w = sum(cw)
        weights[w] = weights.get(w, 0) + 1
    _require(weights == {0: 1, 8: 30, 16: 1}, f"unexpected RM(1,4) weight enumerator: {weights}")
    for a in codewords:
        for b in codewords:
            xor_ab = tuple(x ^ y for x, y in zip(a, b))
            _require(xor_ab in cw_set, "RM(1,4) failed linear closure")

    # E8 exact basis determinant & 240 root verification
    e8_basis_rows = [
        [Fraction(2), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0)],
        [Fraction(1, 2)] * 8,
    ]
    e8_det = abs(_exact_det_fraction(e8_basis_rows))
    _require(e8_det == Fraction(1, 1), f"E8 must be unimodular, got det={e8_det}")
    e8_roots = _build_e8_roots_exact()
    _require(len(e8_roots) == 240, f"expected 240 E8 roots, got {len(e8_roots)}")
    for r in e8_roots:
        norm_sq = sum(c * c for c in r)
        _require(norm_sq == Fraction(2, 1), f"E8 root norm^2 mismatch: {norm_sq}")
        # Verify E8 membership: all integer or all half-integer, and sum is even integer
        coord_sum = sum(r)
        _require(coord_sum.denominator == 1 and coord_sum.numerator % 2 == 0, "E8 root parity failed")

    # Construction A: Lambda_A(RM(1,4)) = {v in Z^16 : v mod 2 in RM(1,4)}
    # Exact index [Z^16 : Lambda_A] = 2^(16-5) = 2048
    vol_lambda_a = Fraction(1 << (16 - 5), 1)
    # Minimal vectors in Lambda_A: (+/-2, 0^15) have norm^2 = 4, and no nonzero vector has norm^2 < 4
    # (any odd entry implies v mod 2 != 0, so weight >= 8 -> norm^2 >= 8; all even -> norm^2 >= 4)
    lambda_a_min_vecs: list[tuple[int, ...]] = []
    for i in range(16):
        for sgn in (-2, 2):
            v = [0] * 16
            v[i] = sgn
            t = tuple(v)
            _require(tuple(x & 1 for x in t) in cw_set, "Lambda_A membership failed")
            _require(sum(x * x for x in t) == 4, "Lambda_A norm^2 != 4")
            lambda_a_min_vecs.append(t)
    _require(len(lambda_a_min_vecs) == 32, "expected 32 norm^2=4 vectors in Lambda_A(RM(1,4))")

    # True index-2 Barnes-Wall lattice BW16 = {v in Lambda_A(RM(1,4)) : sum(v) == 0 mod 4}
    # Confirm EVERY norm^2=4 vector in Lambda_A is eliminated by sum(v) == 0 mod 4!
    surviving_norm4 = [v for v in lambda_a_min_vecs if sum(v) % 4 == 0]
    _require(len(surviving_norm4) == 0, "BW16 must eliminate all norm^2=4 vectors")

    # Construct and verify ALL 4,320 minimal vectors (norm^2 = 8) of true BW16:
    bw16_min_vecs: set[tuple[int, ...]] = set()
    # Type 1: (+/-2, +/-2, 0^14) -> 120 * 4 = 480 vectors
    for i in range(16):
        for j in range(i + 1, 16):
            for si in (-2, 2):
                for sj in (-2, 2):
                    v = [0] * 16
                    v[i] = si
                    v[j] = sj
                    t = tuple(v)
                    _require(sum(t) % 4 == 0 and sum(x * x for x in t) == 8, "BW16 Type 1 check failed")
                    _require(tuple(x & 1 for x in t) in cw_set, "BW16 Type 1 RM(1,4) check failed")
                    bw16_min_vecs.add(t)
    # Type 2: (+/-1) on support of each of the 30 weight-8 RM(1,4) codewords with even minus count -> 30 * 128 = 3840
    wt8_cws = [cw for cw in codewords if sum(cw) == 8]
    _require(len(wt8_cws) == 30, "expected 30 weight-8 RM(1,4) codewords")
    for cw in wt8_cws:
        supp = [idx for idx, bit in enumerate(cw) if bit == 1]
        for mask in range(256):
            if mask.bit_count() % 2 == 0:
                v = [0] * 16
                for bit_pos, coord_idx in enumerate(supp):
                    v[coord_idx] = -1 if ((mask >> bit_pos) & 1) else 1
                t = tuple(v)
                _require(sum(t) % 4 == 0 and sum(x * x for x in t) == 8, "BW16 Type 2 check failed")
                bw16_min_vecs.add(t)
    _require(len(bw16_min_vecs) == 4320, f"expected 4320 BW16 kissing vectors, got {len(bw16_min_vecs)}")

    # Exact Fraction packing center densities delta = (d_min^2 / 4)^(n/2) / vol
    vol_bw16 = vol_lambda_a * Fraction(2, 1)  # index-2 sublattice -> vol = 4096
    center_density_e8 = (Fraction(2, 4) ** 4) / e8_det  # 1/16
    center_density_lambda_a = (Fraction(4, 4) ** 8) / vol_lambda_a  # 1/2048
    center_density_bw16 = (Fraction(8, 4) ** 8) / vol_bw16  # 256/4096 = 1/16
    density_gain_bw16_over_lambda_a = center_density_bw16 / center_density_lambda_a  # 128/1
    _require(center_density_e8 == Fraction(1, 16), "E8 center density must be 1/16")
    _require(center_density_lambda_a == Fraction(1, 2048), "Lambda_A center density must be 1/2048")
    _require(center_density_bw16 == Fraction(1, 16), "BW16 center density must be 1/16")
    _require(density_gain_bw16_over_lambda_a == Fraction(128, 1), "BW16/Lambda_A density gain must be 128")

    return {
        "rm14_codewords": len(codewords),
        "rm14_d_min": 8,
        "rm14_weight_enumerator": {str(k): v for k, v in sorted(weights.items())},
        "e8_det": str(e8_det),
        "e8_kissing_number": len(e8_roots),
        "e8_center_density": str(center_density_e8),
        "lambda_a_vol": str(vol_lambda_a),
        "lambda_a_d_min_sq": 4,
        "lambda_a_kissing_number": len(lambda_a_min_vecs),
        "lambda_a_center_density": str(center_density_lambda_a),
        "bw16_vol": str(vol_bw16),
        "bw16_d_min_sq": 8,
        "bw16_kissing_number": len(bw16_min_vecs),
        "bw16_center_density": str(center_density_bw16),
        "bw16_over_lambda_a_density_ratio": str(density_gain_bw16_over_lambda_a),
    }


# ---------------------------------------------------------------------------
# 2. Beehive E8 + H64 Lattice Quantizer (Conway-Sloane E8 + Voronoi Codes)
# ---------------------------------------------------------------------------

def _round_shift_equiv(val: float) -> float:
    return math.floor(val + 0.5)


def decode_dn(vec: Sequence[float]) -> list[float]:
    """Exact Conway-Sloane Algorithm 2 nearest-point decoder for checkerboard lattice D_n."""
    n = len(vec)
    _require(n >= 2, "D_n requires dimension >= 2")
    f = [_round_shift_equiv(_require_finite(x, "vec")) for x in vec]
    s = int(round(sum(f)))
    if (s & 1) == 0:
        return f
    worst_idx = 0
    worst_err = -1.0
    for i in range(n):
        err = abs(vec[i] - f[i])
        if err > worst_err:
            worst_err = err
            worst_idx = i
    f[worst_idx] += 1.0 if (vec[worst_idx] - f[worst_idx]) >= 0.0 else -1.0
    return f


def decode_e8(vec: Sequence[float]) -> list[float]:
    """Exact Conway-Sloane nearest-point decoder for 8D Gosset lattice E8 = D8 U (D8 + 1/2)."""
    _require(len(vec) == 8, f"E8 requires 8D vector, got {len(vec)}")
    c1 = decode_dn(vec)
    shifted = [x - 0.5 for x in vec]
    c2 = [y + 0.5 for y in decode_dn(shifted)]
    d1 = sum((x - a) * (x - a) for x, a in zip(vec, c1))
    d2 = sum((x - b) * (x - b) for x, b in zip(vec, c2))
    return c2 if d2 < d1 else c1


def fwht_orth(vec: Sequence[float]) -> list[float]:
    """Exact orthogonal Sylvester Walsh-Hadamard transform (involution: H^T = H, H^2 = I)."""
    n = len(vec)
    _require(n > 0 and (n & (n - 1)) == 0, f"FWHT size must be power of 2, got {n}")
    out = [_require_finite(x, "vec") for x in vec]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = out[j]
                v = out[j + h]
                out[j] = u + v
                out[j + h] = u - v
        h = step
    inv_sqrt_n = 1.0 / math.sqrt(float(n))
    return [x * inv_sqrt_n for x in out]


# Exact Conway-Sloane E8 basis B and its exact integer/half-integer inverse B^{-1}
_E8_B: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0),
    (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
)


def _e8_to_integer_coords(c: Sequence[float]) -> list[int]:
    """Exact inverse z = c @ B^{-1} solving z @ B = c for any c in E8."""
    # From row structure of _E8_B:
    # c7 = 0.5 * z7 -> z7 = 2 * c7 (actually z7 is odd iff c is half-integer)
    # Wait: c[7] = z[6] + 0.5 * z[7]? Let's check exact row layout:
    # Row 0: (2,0,0,0,0,0,0,0) -> contributes 2*z0 to col 0
    # Row 1: (-1,1,0,...) -> -z1 to col 0, +z1 to col 1
    # ...
    # Row 6: (0,0,0,0,0,-1,1,0) -> -z6 to col 5, +z6 to col 6
    # Row 7: (0.5,...,0.5) -> 0.5*z7 to cols 0..7!
    # Therefore col 7 ONLY receives 0.5*z7! So z7 = 2*c[7]!
    z7 = int(round(2.0 * c[7]))
    half_z7 = 0.5 * z7
    # Col 6: z6 + 0.5*z7 = c[6] -> z6 = c[6] - 0.5*z7
    z6 = int(round(c[6] - half_z7))
    # Col 5: z5 - z6 + 0.5*z7 = c[5] -> z5 = c[5] + z6 - 0.5*z7
    z5 = int(round(c[5] + z6 - half_z7))
    z4 = int(round(c[4] + z5 - half_z7))
    z3 = int(round(c[3] + z4 - half_z7))
    z2 = int(round(c[2] + z3 - half_z7))
    z1 = int(round(c[1] + z2 - half_z7))
    z0 = int(round((c[0] + z1 - half_z7) / 2.0))
    return [z0, z1, z2, z3, z4, z5, z6, z7]


def _e8_from_integer_coords(z: Sequence[int]) -> list[float]:
    out = [0.0] * 8
    for r in range(8):
        zr = float(z[r])
        row = _E8_B[r]
        for j in range(8):
            out[j] += zr * row[j]
    return out


_E8_VORONOI_SHIFT: tuple[float, ...] = tuple(
    (0.5 if i == 0 else 0.0) + 1.37e-6 * (0.31 + (0.66 * i) / 7.0)
    for i in range(8)
)


def _in_e8_voronoi_m(c: Sequence[float], m_mod: int) -> bool:
    inv_m = 1.0 / float(m_mod)
    scaled = [(c[i] - _E8_VORONOI_SHIFT[i]) * inv_m for i in range(8)]
    q = decode_e8(scaled)
    return all(abs(v) < 1e-9 for v in q)


def voronoi_e8_quantize_blocks(
    blocks: Sequence[Sequence[float]],
    m_mod: int,
    scale: float,
) -> tuple[list[list[float]], list[list[int]], float]:
    """Bit-exact Conway-Sloane E8 Voronoi code quantizer Lambda / M*Lambda (log2(M) bpw).

    Returns (reconstructed_blocks, mod_m_indices, max_roundtrip_error).
    """
    _require(type(m_mod) is int and m_mod in (4, 8, 16), "m_mod must be 4 (2 bpw), 8 (3 bpw), or 16 (4 bpw)")
    sc = _require_finite(scale, "scale")
    _require(sc > 0.0, "scale must be positive")

    recons: list[list[float]] = []
    codes: list[list[int]] = []
    max_rt_err = 0.0

    for blk in blocks:
        _require(len(blk) == 8, "each E8 block must have length 8")
        y = [_require_finite(x, "blk") / sc for x in blk]
        c = decode_e8([y[i] + _E8_VORONOI_SHIFT[i] for i in range(8)])
        if not _in_e8_voronoi_m(c, m_mod):
            # Project radially inward until inside Voronoi shaping region M * V(E8)
            lo = 0.0
            hi = 1.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                cm = decode_e8([mid * y[i] + _E8_VORONOI_SHIFT[i] for i in range(8)])
                if _in_e8_voronoi_m(cm, m_mod):
                    lo = mid
                    c = cm
                else:
                    hi = mid
        z_int = _e8_to_integer_coords(c)
        c_check = _e8_from_integer_coords(z_int)
        for a, b in zip(c, c_check):
            err = abs(a - b)
            if err > max_rt_err:
                max_rt_err = err
        # Bit-exact Voronoi encoding: k = z mod M in {0..M-1}^8; decode recovers c exactly!
        k_idx = [zi % m_mod for zi in z_int]
        c_mod = _e8_from_integer_coords(k_idx)
        q_wrap = decode_e8([(c_mod[i] - _E8_VORONOI_SHIFT[i]) / float(m_mod) for i in range(8)])
        c_dec = [c_mod[i] - float(m_mod) * q_wrap[i] for i in range(8)]
        for a, b in zip(c, c_dec):
            err = abs(a - b)
            if err > max_rt_err:
                max_rt_err = err
        codes.append(k_idx)
        recons.append([(c_dec[i] - _E8_VORONOI_SHIFT[i]) * sc for i in range(8)])

    return recons, codes, max_rt_err


def _scalar_z1_quantize_row(row: Sequence[float], m_mod: int) -> list[float]:
    """Uniform symmetric scalar Z1 quantizer with exact M levels (log2(M) bpw).

    Uses symmetric levels `((k - (M - 1) / 2) * step)` for integer `k in 0..M-1`
    (mid-riser for even M such as M=4 and M=16; mid-tread for odd M).
    """
    _require(type(m_mod) is int and m_mod >= 2, f"m_mod must be int >= 2, got {m_mod!r}")
    _require(len(row) > 0, "row must be non-empty")
    vals = [_require_finite(x, "row") for x in row]
    amax = max(abs(x) for x in vals)
    if amax == 0.0:
        return [0.0] * len(vals)
    half_range = 0.5 * float(m_mod - 1)
    max_idx = m_mod - 1
    # Grid-search clipping multiplier for fair optimal-scale comparison
    best_mse = float("inf")
    best_rec: list[float] = list(vals)
    for clip_frac in (0.75, 0.85, 0.92, 1.0):
        step = (amax * clip_frac) / half_range
        rec: list[float] = []
        mse = 0.0
        for x in vals:
            idx = math.floor(x / step + half_range + 0.5)
            if idx > max_idx:
                idx = max_idx
            elif idx < 0:
                idx = 0
            r = (float(idx) - half_range) * step
            rec.append(r)
            d = x - r
            mse += d * d
        if mse < best_mse:
            best_mse = mse
            best_rec = rec
    return best_rec


def benchmark_beehive_e8_vs_z1(*, seed: int = 2026, n_rows: int = 12, bpw: int = 4) -> dict[str, object]:
    """Benchmark Beehive E8+H64 vs scalar Z1+H64 on 64-dim weight rows (B=64 > d=8 | d_in=64)."""
    _require(type(bpw) is int and bpw in (2, 4), "bpw must be 2 or 4")
    _require(type(n_rows) is int and n_rows > 0, "n_rows must be int > 0")
    m_mod = 1 << bpw
    rng = random.Random(seed)

    # Heavy-tailed Student-t-like mixture rows (d_in = 64)
    rows: list[list[float]] = []
    for _ in range(n_rows):
        row = [rng.gauss(0.0, 1.0) for _ in range(64)]
        # Inject realistic localized outlier channels
        row[rng.randrange(64)] *= 6.0
        row[rng.randrange(64)] *= 4.5
        rows.append(row)

    mse_z1_raw = 0.0
    mse_z1_h64 = 0.0
    mse_e8_h64 = 0.0
    max_rt_err = 0.0
    total_elems = n_rows * 64

    for row in rows:
        # 1. Raw Z1
        rec_raw = _scalar_z1_quantize_row(row, m_mod)
        mse_z1_raw += sum((a - b) ** 2 for a, b in zip(row, rec_raw))

        # 2. H64-rotated Z1 (exact orthogonal H64)
        rot = fwht_orth(row)
        rec_rot_z1 = _scalar_z1_quantize_row(rot, m_mod)
        rec_z1_h64 = fwht_orth(rec_rot_z1)
        mse_z1_h64 += sum((a - b) ** 2 for a, b in zip(row, rec_z1_h64))

        # 3. Beehive E8 + H64 (8 blocks of 8 per 64-D rotated row, exact Voronoi scale grid)
        blocks = [rot[8 * b : 8 * (b + 1)] for b in range(8)]
        rms = math.sqrt(sum(x * x for x in rot) / 64.0)
        base = (2.0 * rms) / float(m_mod)
        best_e8_mse = float("inf")
        best_e8_rt = 0.0
        for g_idx in range(11):
            mult = 1.2 * ((5.2 / 1.2) ** (g_idx / 10.0))
            sc = max(base * mult, 1e-6)
            recons_b, _, rt_err = voronoi_e8_quantize_blocks(blocks, m_mod=m_mod, scale=sc)
            flat_rot = [v for blk in recons_b for v in blk]
            rec_e8 = fwht_orth(flat_rot)
            cur_mse = sum((a - b) ** 2 for a, b in zip(row, rec_e8))
            if cur_mse < best_e8_mse:
                best_e8_mse = cur_mse
                best_e8_rt = rt_err
        mse_e8_h64 += best_e8_mse
        if best_e8_rt > max_rt_err:
            max_rt_err = best_e8_rt

    mse_z1_raw /= total_elems
    mse_z1_h64 /= total_elems
    mse_e8_h64 /= total_elems
    rel_gain_pct = 100.0 * (mse_z1_h64 - mse_e8_h64) / max(mse_z1_h64, 1e-12)

    return {
        "bpw": bpw,
        "m_mod": m_mod,
        "n_rows": n_rows,
        "mse_z1_raw": round(mse_z1_raw, 6),
        "mse_z1_h64": round(mse_z1_h64, 6),
        "mse_beehive_e8_h64": round(mse_e8_h64, 6),
        "e8_vs_z1_h64_reduction_pct": round(rel_gain_pct, 3),
        "max_voronoi_roundtrip_err": max_rt_err,
    }


# ---------------------------------------------------------------------------
# 3. Boundary PostTrain-KN (Kempf-Ness Harmonic Gauge Post-Training Balancer)
# ---------------------------------------------------------------------------

def _matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    _require(len(b) == k, "matmul dimension mismatch")
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            ait = ai[t]
            bt = b[t]
            for j in range(n):
                oi[j] += ait * bt[j]
    return out


def _transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    m = len(a)
    n = len(a[0])
    return [[a[i][j] for i in range(m)] for j in range(n)]


def _frob_sq(a: Sequence[Sequence[float]]) -> float:
    return sum(x * x for row in a for x in row)


def _max_abs_diff_mat(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    mx = 0.0
    for ra, rb in zip(a, b):
        for xa, xb in zip(ra, rb):
            d = abs(xa - xb)
            if d > mx:
                mx = d
    return mx


def _jacobi_eigh_sym(sym: Sequence[Sequence[float]], max_sweeps: int = 80) -> tuple[list[float], list[list[float]]]:
    """Exact pure-Python cyclic Jacobi symmetric eigensolver returning (eigenvalues, eigenvectors_cols)."""
    n = len(sym)
    a = [[0.5 * (sym[i][j] + sym[j][i]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-15:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = c * arp - s * arq
                        a[p][r] = a[r][p]
                        a[r][q] = s * arp + c * arq
                        a[q][r] = a[r][q]
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if max_off < 1e-14:
            break

    evals = [a[i][i] for i in range(n)]
    return evals, v


def _spd_pow(mat: Sequence[Sequence[float]], power: float, ridge_rel: float = 1e-9) -> list[list[float]]:
    n = len(mat)
    evals, vecs = _jacobi_eigh_sym(mat)
    vmax = max(max(evals), 1e-12)
    floor = ridge_rel * vmax
    scaled_cols = [
        [vecs[r][k] * (max(evals[k], floor) ** power) for k in range(n)]
        for r in range(n)
    ]
    return _matmul(scaled_cols, _transpose(vecs))


def kempf_ness_diag_balance(
    w1: Sequence[Sequence[float]],
    w2: Sequence[Sequence[float]],
    *,
    clamp_min: float = 1e-3,
    clamp_max: float = 1e3,
) -> dict[str, object]:
    """Closed-form diagonal Kempf-Ness PostTrain-KN balancer on (W1, W2) -> (D W1, W2 D^{-1}).

    Minimizes ||D W1||_F^2 + ||W2 D^{-1}||_F^2 while preserving exact matrix product W2 @ W1.
    """
    k_dim = len(w1)
    _require(k_dim > 0 and len(w2) > 0 and len(w2[0]) == k_dim, "compatible W1 (k x in), W2 (out x k) required")
    d_in = len(w1[0])
    d_out = len(w2)

    d_diag: list[float] = []
    for i in range(k_dim):
        n1 = math.sqrt(sum(w1[i][j] ** 2 for j in range(d_in)))
        n2 = math.sqrt(sum(w2[r][i] ** 2 for r in range(d_out)))
        if n1 > 1e-12 and n2 > 1e-12:
            ratio = math.sqrt(n2 / n1)
            d_i = clamp_min if ratio < clamp_min else (clamp_max if ratio > clamp_max else ratio)
        else:
            d_i = 1.0
        d_diag.append(d_i)

    w1_bal = [[d_diag[i] * w1[i][j] for j in range(d_in)] for i in range(k_dim)]
    w2_bal = [[w2[r][i] / d_diag[i] for i in range(k_dim)] for r in range(d_out)]

    prod_before = _matmul(w2, w1)
    prod_after = _matmul(w2_bal, w1_bal)
    inv_err = _max_abs_diff_mat(prod_before, prod_after)

    return {
        "w1_balanced": w1_bal,
        "w2_balanced": w2_bal,
        "diag": d_diag,
        "energy_before": _frob_sq(w1) + _frob_sq(w2),
        "energy_after": _frob_sq(w1_bal) + _frob_sq(w2_bal),
        "product_max_abs_err": inv_err,
    }


def kempf_ness_gl_balance(
    w1: Sequence[Sequence[float]],
    w2: Sequence[Sequence[float]],
) -> dict[str, object]:
    """Exact full GL(k) SPD Kempf-Ness harmonic gauge balancer (G W1, W2 G^{-1}).

    Solves S* P S* = K where P = W1 W1^T, K = W2^T W2, and sets G = (S*)^{1/2}.
    """
    k_dim = len(w1)
    _require(k_dim > 0 and len(w2) > 0 and len(w2[0]) == k_dim, "compatible W1 (k x in), W2 (out x k) required")

    p_gram = _matmul(w1, _transpose(w1))
    k_gram = _matmul(_transpose(w2), w2)
    tr_p = sum(p_gram[i][i] for i in range(k_dim)) / float(k_dim)
    tr_k = sum(k_gram[i][i] for i in range(k_dim)) / float(k_dim)
    reg_p = max(1e-7 * tr_p, 1e-12)
    reg_k = max(1e-7 * tr_k, 1e-12)
    p_reg = [[p_gram[i][j] + (reg_p if i == j else 0.0) for j in range(k_dim)] for i in range(k_dim)]
    k_reg = [[k_gram[i][j] + (reg_k if i == j else 0.0) for j in range(k_dim)] for i in range(k_dim)]

    p_half = _spd_pow(p_reg, 0.5)
    p_mhalf = _spd_pow(p_reg, -0.5)
    mid = _matmul(_matmul(p_half, k_reg), p_half)
    mid_half = _spd_pow(mid, 0.5)
    s_star = _matmul(_matmul(p_mhalf, mid_half), p_mhalf)

    evals, vecs = _jacobi_eigh_sym(s_star)
    clamped = [1e-4 if ev < 1e-4 else (1e4 if ev > 1e4 else ev) for ev in evals]
    g_cols = [[vecs[r][c] * math.sqrt(clamped[c]) for c in range(k_dim)] for r in range(k_dim)]
    ginv_cols = [[vecs[r][c] / math.sqrt(clamped[c]) for c in range(k_dim)] for r in range(k_dim)]
    vecs_t = _transpose(vecs)
    g_mat = _matmul(g_cols, vecs_t)
    g_inv = _matmul(ginv_cols, vecs_t)

    w1_bal = _matmul(g_mat, w1)
    w2_bal = _matmul(w2, g_inv)
    prod_before = _matmul(w2, w1)
    prod_after = _matmul(w2_bal, w1_bal)
    inv_err = _max_abs_diff_mat(prod_before, prod_after)

    return {
        "w1_balanced": w1_bal,
        "w2_balanced": w2_bal,
        "g": g_mat,
        "g_inv": g_inv,
        "energy_before": _frob_sq(w1) + _frob_sq(w2),
        "energy_after": _frob_sq(w1_bal) + _frob_sq(w2_bal),
        "product_max_abs_err": inv_err,
    }


# ---------------------------------------------------------------------------
# 4. bent_4 NVFP4 / INT4 Benchmark
# ---------------------------------------------------------------------------

def _build_fp8_e4m3_pos() -> tuple[float, ...]:
    vals: list[float] = [0.0]
    for code in range(1, 0x7F):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            vals.append((mant / 8.0) * (2.0 ** -6))
        else:
            vals.append((1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return tuple(vals)


_FP8_E4M3_POS = _build_fp8_e4m3_pos()
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _rtn_table(val: float, table: tuple[float, ...], cap: float) -> float:
    xc = 0.0 if val <= 0.0 else (cap if val >= cap else val)
    idx_hi = bisect_left(table, xc)
    if idx_hi >= len(table):
        idx_hi = len(table) - 1
    idx_lo = idx_hi - 1 if idx_hi > 0 else 0
    v_lo = table[idx_lo]
    v_hi = table[idx_hi]
    d_lo = xc - v_lo
    d_hi = v_hi - xc
    if d_lo == d_hi:
        return v_hi if (idx_hi & 1) == 0 else v_lo
    return v_hi if d_hi < d_lo else v_lo


def quantize_nvfp4_blocks16(vec: Sequence[float]) -> list[float]:
    """Block-16 NVFP4 (E2M1 + OCP FP8 E4M3 block scales) quantize-dequantize."""
    n = len(vec)
    _require(n > 0 and n % 16 == 0, "NVFP4 length must be positive multiple of 16")
    amax = max(abs(_require_finite(x, "vec")) for x in vec)
    if amax == 0.0:
        return [0.0] * n
    s_glob = amax / (6.0 * 448.0)
    out: list[float] = []
    for base in range(0, n, 16):
        blk = vec[base : base + 16]
        b_amax = max(abs(x) for x in blk)
        s_blk = _rtn_table(b_amax / (6.0 * s_glob), _FP8_E4M3_POS, 448.0)
        eff = s_glob * s_blk
        if eff > 0.0:
            for x in blk:
                q = _rtn_table(abs(x) / eff, _E2M1_POS, 6.0)
                out.append((-q if x < 0.0 else q) * eff)
        else:
            out.extend([0.0] * 16)
    return out


def quantize_int4_blocks16(vec: Sequence[float]) -> list[float]:
    """Symmetric block-16 INT4 ({-7..+7}) quantize-dequantize."""
    n = len(vec)
    _require(n > 0 and n % 16 == 0, "INT4 length must be positive multiple of 16")
    out: list[float] = []
    for base in range(0, n, 16):
        blk = [_require_finite(x, "vec") for x in vec[base : base + 16]]
        b_amax = max(abs(x) for x in blk)
        if b_amax == 0.0:
            out.extend([0.0] * 16)
            continue
        step = b_amax / 7.0
        for x in blk:
            q = int(round(x / step))
            if q > 7:
                q = 7
            elif q < -7:
                q = -7
            out.append(q * step)
    return out


def make_bent4_16() -> list[list[float]]:
    """Exact 16x16 orthogonal Maiorana-McFarland bent_4 Walsh-Hadamard matrix (|B_ij| = 1/4)."""
    signs = [
        -1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1))) else 1.0
        for x in range(16)
    ]
    # Build Sylvester H16 rows scaled by 1/4 and column-signed by bent_4
    mat: list[list[float]] = []
    for i in range(16):
        row: list[float] = []
        for j in range(16):
            h_ij = -0.25 if ((i & j).bit_count() & 1) else 0.25
            row.append(h_ij * signs[j])
        mat.append(row)
    return mat


def _apply_block16(vec: Sequence[float], mat16: Sequence[Sequence[float]]) -> list[float]:
    n = len(vec)
    _require(n > 0 and n % 16 == 0, "block16 requires multiple of 16")
    out: list[float] = []
    for base in range(0, n, 16):
        blk = vec[base : base + 16]
        for r in range(16):
            row = mat16[r]
            out.append(sum(row[c] * blk[c] for c in range(16)))
    return out


def benchmark_bent4_nvfp4_int4(*, seed: int = 2026, n_rows: int = 24) -> dict[str, object]:
    """Compare raw vs bent_4 orthogonal rotation under NVFP4 and INT4 across two complementary regimes.

    - Multi-outlier gap regime (values clustered in E2M1's coarse (4, 6) interval): bent_4
      flattens block spectra and cuts BOTH NVFP4 and INT4 quantization MSE strongly.
    - Single-spike sparse regime: uniform INT4 achieves large MSE reduction under bent_4,
      while logarithmic NVFP4 E2M1 exhibits its known sparsity trade-off (documented honestly).
    """
    b16 = make_bent4_16()
    b16_t = _transpose(b16)
    btb = _matmul(b16_t, b16)
    eye16 = [[1.0 if i == j else 0.0 for j in range(16)] for i in range(16)]
    orth_err = _max_abs_diff_mat(btb, eye16)
    _require(orth_err < 1e-14, f"bent_4 orthogonality error: {orth_err}")
    flat_ok = all(abs(abs(b16[i][j]) - 0.25) < 1e-15 for i in range(16) for j in range(16))
    _require(flat_ok, "bent_4 entries must have exact magnitude 1/4")

    def _eval_rows(rows: list[list[float]]) -> dict[str, float]:
        mse_raw_nvfp4 = 0.0
        mse_bent4_nvfp4 = 0.0
        mse_raw_int4 = 0.0
        mse_bent4_int4 = 0.0
        total = len(rows) * 64
        for row in rows:
            q_raw_fp4 = quantize_nvfp4_blocks16(row)
            mse_raw_nvfp4 += sum((a - b) ** 2 for a, b in zip(row, q_raw_fp4))

            rot = _apply_block16(row, b16)
            q_rot_fp4 = quantize_nvfp4_blocks16(rot)
            rec_bent4_fp4 = _apply_block16(q_rot_fp4, b16_t)
            mse_bent4_nvfp4 += sum((a - b) ** 2 for a, b in zip(row, rec_bent4_fp4))

            q_raw_i4 = quantize_int4_blocks16(row)
            mse_raw_int4 += sum((a - b) ** 2 for a, b in zip(row, q_raw_i4))

            q_rot_i4 = quantize_int4_blocks16(rot)
            rec_bent4_i4 = _apply_block16(q_rot_i4, b16_t)
            mse_bent4_int4 += sum((a - b) ** 2 for a, b in zip(row, rec_bent4_i4))

        mse_raw_nvfp4 /= total
        mse_bent4_nvfp4 /= total
        mse_raw_int4 /= total
        mse_bent4_int4 /= total
        return {
            "nvfp4_raw_mse": round(mse_raw_nvfp4, 6),
            "nvfp4_bent4_mse": round(mse_bent4_nvfp4, 6),
            "nvfp4_reduction_pct": round(100.0 * (mse_raw_nvfp4 - mse_bent4_nvfp4) / mse_raw_nvfp4, 3),
            "int4_raw_mse": round(mse_raw_int4, 6),
            "int4_bent4_mse": round(mse_bent4_int4, 6),
            "int4_reduction_pct": round(100.0 * (mse_raw_int4 - mse_bent4_int4) / mse_raw_int4, 3),
        }

    rng_gap = random.Random(seed)
    gap_rows: list[list[float]] = []
    for _ in range(n_rows):
        row = [rng_gap.gauss(0.0, 0.35) for _ in range(64)]
        for blk_idx in range(4):
            base = blk_idx * 16
            row[base + 0] = 6.0
            row[base + 1] = 4.95
            row[base + 2] = -4.95
            row[base + 3] = 5.05
        gap_rows.append(row)

    rng_spk = random.Random(seed + 1)
    spike_rows: list[list[float]] = []
    for _ in range(n_rows):
        row = [rng_spk.gauss(0.0, 0.7) for _ in range(64)]
        for blk_idx in range(4):
            row[blk_idx * 16 + rng_spk.randrange(16)] += rng_spk.choice((-1.0, 1.0)) * 8.5
        spike_rows.append(row)

    return {
        "orthogonality_err": orth_err,
        "flat_spectrum_abs_entry": 0.25,
        "multi_outlier_gap_regime": _eval_rows(gap_rows),
        "single_spike_regime": _eval_rows(spike_rows),
    }
