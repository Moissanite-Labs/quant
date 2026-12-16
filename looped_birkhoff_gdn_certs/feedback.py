"""Exact store-time error feedback on one row of a gated delta state.

The residual survives between updates. It costs no extra *persistent* cache
only while the row and its residual stay live inside the recurrent kernel.
"""

from fractions import Fraction as Q

TARGET = Q(47, 64)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _delta(row, key, value, alpha, beta):
    """Apply the rank-one correction before adding the write."""
    dot = sum(x * k for x, k in zip(row, key, strict=True))
    return tuple(alpha * (x - beta * dot * k) + beta * value * k
                 for x, k in zip(row, key, strict=True))


def _store(raw, bits):
    """Signed fixed point with two integer bits including sign. Ties go to even."""
    scale = 1 << (bits - 2)
    code = max(-2 * scale, min(2 * scale - 1, round(raw * scale)))
    stored = Q(code, scale)
    return stored, raw - stored


def _cancellation():
    # An asymmetric row separates pure decay from the projected residual term.
    alpha, key = Q(63, 64), (Q(3, 5), Q(4, 5))
    q, r = (Q(1, 4), Q(-1, 2)), (Q(1, 16), Q(-3, 32))
    truth = (Q(1, 8), Q(-1, 4))
    previous = tuple(q[i] + r[i] - truth[i] for i in range(2))
    for beta in (0, Q(1, 2)):
        raw = _delta(q, key, 1, alpha, beta)
        exact = _delta(truth, key, 1, alpha, beta)
        linear = _delta(previous, key, 0, alpha, beta)
        # The key is a unit vector. A rank-one write removes this much energy.
        projection = sum(previous[i] * key[i] for i in range(2))
        loss = alpha**2 * beta * (2 - beta) * projection**2
        require(sum((alpha * x)**2 - y**2 for x, y in zip(previous, linear)) == loss >= 0,
                "rank-one energy identity failed")
        dot = sum(r[i] * key[i] for i in range(2))
        for i in range(2):
            stored, residual = _store(raw[i] + alpha * r[i], 4)
            defect = stored - exact[i] + residual - linear[i]
            require(defect == alpha * beta * dot * key[i] and bool(defect) == bool(beta),
                    "incorrect cancellation on a rank-one write")


def _trace(d, bits, gain):
    # k=(1,1) preserves equal coordinates. The active eigenvalue is alpha².
    require(d >= 2 and bits >= 2, "invalid decay denominator or bit depth")
    alpha = Q(d - 1, d)
    b, beta, value = alpha**2, Q(1, 2 * d), 2 * (1 + alpha) * TARGET

    def advance(x):
        row = _delta((x, x), (1, 1), value, alpha, beta)
        require(row == (b * x + (1 - b) * TARGET,) * 2,
                "rank-one update disagrees with its eigenmode")
        return row[0]

    truth = naive = q = r = Q(0)
    for t in range(1, 3 * d + 1):
        next_truth = advance(truth)
        naive, local = _store(advance(naive), bits)
        stored, residual = _store(advance(q) + gain * r, bits)
        corrected = b * (q + r - truth) + (gain - b) * r
        require(stored - next_truth == corrected - residual,
                "store-time residual has the wrong sign or gain")
        truth, q, r = next_truth, stored, residual
        yield t, truth, naive, local, q, r


def _certify(d, bits):
    alpha, delta = Q(d - 1, d), Q(2, 1 << bits)
    b = alpha**2
    cap = delta / (1 - alpha)
    corrected_cap = delta + (alpha - b) * delta / (1 - b)
    envelope = Q(0)
    for t, truth, naive, local, q, r in _trace(d, bits, alpha):
        envelope = alpha * envelope + delta
        require(max(abs(local), abs(r)) <= delta, "clipping invalidates the half-step bound")
        require(abs(naive - truth) <= envelope and abs(q - truth) <= corrected_cap,
                "drift escaped the certified envelope")

        # At constant q the next residual is alpha*r + (1-alpha)*fixed.
        # Strict interior at both ends keeps every later store in this cell.
        fixed = (1 + alpha) * (TARGET - q)
        if max(abs(r), abs(fixed)) >= delta:
            continue
        require(_store(b * q + (1 - b) * TARGET + alpha * fixed, bits) == (q, fixed),
                "claimed limiting residual is not stationary")
        drift = abs(q - TARGET)
        if bits == 8:
            require(drift == 0, "protected first layer missed the target")
            return {"step": t, "stored": str(q)}
        # The naive map is autonomous. Its first write rounds back to zero.
        require(naive == _store((1 - b) * TARGET, bits)[0] == 0,
                "naive fixed point changed")
        require(0 < 3 * drift <= TARGET and 3 * corrected_cap <= cap,
                "expected a finite drift reduction of at least threefold")
        return {
            "step": t, "stored": str(q), "residual_limit": str(fixed),
            "naive_cap": str(cap), "feedback_cap": str(corrected_cap),
            "naive_drift": str(TARGET), "feedback_drift": str(drift),
            "factor": str(TARGET / drift),
        }
    raise ValueError("no invariant rounding cell reached within 3d steps")


def _near_tight():
    # A half-step write rounds to zero forever. The true limit remains in range.
    alpha, beta, delta = Q(63, 64), Q(1, 65536), Q(1, 32)
    drive = _delta((0, 0), (1, 0), -2048, alpha, beta)[0]
    limit = drive / (1 - alpha * (1 - beta))
    fraction = abs(limit) / (delta / (1 - alpha))
    require(_delta((limit, 0), (1, 0), -2048, alpha, beta) == (limit, 0),
            "unrounded recurrence has a different limit")
    require(_store(drive, 6) == (0, -delta) and -2 <= limit < 0 and
            Q(999, 1000) < fraction <= 1, "naive drift fell short of the geometric bound")
    return {"naive_limit": str(limit), "fraction_of_cap": str(fraction)}


def _failures():
    alpha = Q(127, 128)
    for t, _, _, _, q, r in _trace(128, 4, 4):
        if abs(r) <= Q(1, 8):
            continue
        # With gain 4 at the upper rail, r' - pivot = 4*(r - pivot).
        pivot = (1 - alpha**2) * (q - TARGET) / 3
        require(q == Q(7, 4) and r > max(pivot, Q(1, 8)),
                "clipping alone does not prove runaway feedback")
        break
    else:
        raise ValueError("overgain did not expose saturation")

    # At two bits even the nearest code needs a limiting residual outside its
    # cell. The target lies between the rails, so saturation cannot rescue it.
    distance = min(abs((1 + alpha) * (TARGET - code)) for code in range(-2, 2))
    tail = {int(code) for n, _, _, _, code, _ in _trace(128, 2, alpha) if n > 256}
    require(distance > Q(1, 2) and tail == {0, 1},
            "first-layer starvation control did not switch codes")
    return {
        "gain_4_clip_step": t, "residual_at_clip": str(r), "pivot": str(pivot),
        "layer_0_2bit_tail": sorted(tail), "layer_0_8bit": _certify(128, 8),
    }


def report():
    _cancellation()
    return {
        "stress": {f"{d}_{bits}": _certify(d, bits) for d in (64, 128) for bits in (4, 6)},
        "near_tight_6bit": _near_tight(),
        "failures": _failures(),
    }
