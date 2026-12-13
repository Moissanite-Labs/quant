"""Exact four-stream transport. Only the two binary64 screens use floats."""

from fractions import Fraction as Q


def require(condition, message):
    if not condition:
        raise ValueError(message)


def transpose(m):
    return tuple(zip(*m, strict=True))


def map_entries(m, f):
    return tuple(tuple(f(x) for x in row) for row in m)


def margins(m):
    require(len(m) == 4 and all(len(row) == 4 for row in m), "expected 4 by 4")
    require(all(x >= 0 for row in m for x in row), "negative mixing coefficient")
    return tuple(map(sum, m)), tuple(map(sum, transpose(m)))


def check(m, *, exact=False):
    rows, cols = margins(m)
    require(max(rows + cols) <= 1, "expanding row or column")
    if exact:
        require(min(rows + cols) == 1, "mass lost")


def normalise_rows(m):
    sums, _ = margins(m)
    require(min(sums) > 0, "empty row")
    return tuple(tuple(Q(x, s) for x in row) for row, s in zip(m, sums))


def sinkhorn(m, rounds):
    for _ in range(rounds):
        m = transpose(normalise_rows(transpose(normalise_rows(m))))
    return m


def project(m):
    """Least Frobenius change where the affine projection is non-negative."""
    rows, cols = margins(m)
    # The correction is a row term plus a column term, hence orthogonal
    # to every perturbation with zero row and column sums.
    total = Q(sum(rows) - 4, 16)
    out = tuple(tuple(x - Q(rows[i] + cols[j] - 2, 4) + total
                      for j, x in enumerate(row)) for i, row in enumerate(m))
    check(out, exact=True)  # Refuse an active inequality outside this case.
    return out


def spacing(x, fraction_bits):
    """Binade spacing for positive normal numbers in the fixture range."""
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    exponent -= x < Q(2) ** exponent
    require(-14 <= exponent <= 0, "outside shared normal range")
    return Q(2) ** (exponent - fraction_bits)


def nearest(x, bits):
    unit = spacing(x, bits)
    return round(x / unit) * unit  # nearest, ties to even


def integer_block(m, bits):
    scale = Q(max(map(max, m)), (1 << (bits - 1)) - 1)
    # All entries are non-negative. Half steps round up.
    return map_entries(m, lambda x: int(x / scale + Q(1, 2))), scale


def guard_q8(m):
    """One padded 32-code Q8_0 block, preserving the codes on repair."""
    check(m, exact=True)
    codes, scale = integer_block(m, 8)
    require(max(map(max, codes)) == 127, "unexpected signed byte range")
    stored = nearest(scale, 10)
    rows, cols = margins(codes)
    peak = max(rows + cols)
    cap = Q(1, peak)
    unit = spacing(cap, 10)
    safe = min(stored, (cap // unit) * unit)
    if safe < stored:
        require((safe + unit) * peak > 1, "a larger safe half scale exists")
    check(map_entries(codes, lambda x: x * safe))
    return {"scale": str(stored), "guard": str(safe), "peak_codes": peak,
            "before": str(stored * peak), "after": str(safe * peak)}


def apply(m, v):
    return tuple(sum(x * y for x, y in zip(row, v)) for row in m)


def advance(cycle, steps):
    v = (1,) * 4
    for t in range(steps):
        v = apply(cycle[t % len(cycle)], v)
    return v


def gains(*cycle):
    # For non-negative products the ones vector attains the infinity norm.
    return tuple(max(advance(cycle, t)) for t in (1, 4, 8))


def rate_bounds(*cycle):
    """Componentwise multipliers on a positive vector bound each cycle."""
    v = advance(cycle, 4)
    w = v
    for m in cycle:
        w = apply(m, w)
    ratios = tuple(Q(y, x) for x, y in zip(v, w))
    return min(ratios), max(ratios)


def rejected(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError(f"{fn.__name__} accepted a negative control")


def trial(source, bits):
    check(source, exact=True)
    # Independent row gains make the first normalisation exact. A finite
    # iteration count alone cannot certify the marginals of a general input.
    seed = tuple(tuple((2 * i + 1) * x for x in row) for i, row in enumerate(source))
    m = sinkhorn(seed, 20)
    check(m, exact=True)
    require(m == source, "unexpected Sinkhorn fixed point")
    if bits == 16:
        rounded = map_entries(m, lambda x: nearest(x, 7))
    else:
        codes, step = integer_block(m, bits)
        rounded = map_entries(codes, lambda x: step * x)
    rows, cols = margins(rounded)
    require(all(abs(sum(map(float, line)) - 1.0) < 0.01
                for line in rounded + transpose(rounded)), "coarse screen caught defect")
    require(min(rows) > 1 and max(cols) > 1, "missing exponential lower bound")
    rejected(check, rounded)
    observed = gains(rounded)
    require(all(min(rows)**t <= g <= max(rows)**t
                for t, g in zip((1, 4, 8), observed)), "power outside bounds")
    fixed = project(rounded)
    require(project(fixed) == fixed and gains(fixed) == (1, 1, 1), "projection failed")
    return rounded, {"min_row": str(min(rows)), "max_col": str(max(cols)),
                     "gain_1_4_8": list(map(str, observed)), "q8": guard_q8(m)}


def circulant(row, denominator):
    return map_entries(tuple(row[-i:] + row[:-i] for i in range(4)),
                       lambda x: Q(x, denominator))


def report():
    int4, four = trial(circulant((301, 254, 254, 215), 1024), 4)
    require(int4 == circulant((301, 258, 258, 215), 1024), "INT4 codes")
    require(project(int4) == circulant((299, 256, 256, 213), 1024), "INT4 repair")
    bf16, bf_report = trial(circulant((2398, 2158, 1846, 1790), 8192), 16)
    require(bf16 == circulant((2400, 2160, 1848, 1792), 8192), "bfloat16 codes")

    source = map_entries(((3100, 2936, 2873, 2973), (2960, 3000, 2961, 2961),
                          (2861, 2973, 3074, 2974), (2961, 2973, 2974, 2974)),
                         lambda x: Q(x, 11882))
    a, six = trial(source, 6)
    b, six_t = trial(transpose(source), 6)
    require(b == transpose(a), "transposed quantisation")
    require(Q(six["q8"]["before"]) > 1, "missing scale defect")
    switched = gains(a, b)
    for fixed in (a, b, int4, bf16):
        require(all(x > y for x, y in zip(switched[1:], gains(fixed)[1:])),
                "no excess growth at four or eight passes")
    lower, _ = rate_bounds(a, b)
    upper = max(rate_bounds(m)[1] for m in (a, b))
    require(lower > upper**2, "no excess asymptotic growth")
    repaired = gains(project(a), project(b))
    require(repaired == (1, 1, 1), "alternating repair")

    rejected(check, circulant((-1, 1, 1, 1), 2))
    rejected(check, ((1, 0, 0, 0),) * 4)  # Unit rows, one column with mass four.
    rejected(project, ((4, 0, 0, 0),) + ((0, 0, 0, 0),) * 3)
    # Even a binary64 equality test misses the residual after twenty rounds.
    finite = sinkhorn(((2, 1, 1, 1),) + ((1, 1, 1, 1),) * 3, 20)
    require(all(sum(map(float, row)) == 1.0 for row in finite + transpose(finite)),
            "finite normalisation no longer fools the binary64 test")
    rejected(check, finite)
    return {"int4": four, "bf16": bf_report, "int6": six, "int6_transpose": six_t,
            "alternating_1_4_8": list(map(str, switched)),
            "pair_lower": str(lower), "fixed_upper": str(upper),
            "sinkhorn_20_excess": str(max(margins(finite)[0]) - 1),
            "projected_1_4_8": list(map(int, repaired))}
