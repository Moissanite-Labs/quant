"""Exact bit exchanges, attention cuts, page budgets and coupled second moments.

Finite floats are interpreted as their stored binary rationals. Use Fraction
for inputs such as 1/10 where the distinction can change a strict comparison.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Sequence

Scalar = int | Fraction | float
Matrix = tuple[tuple[Fraction, ...], ...]


def _q(x: Scalar) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (int, Fraction, float)):
        raise TypeError("expected an integer, fraction or finite float")
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError("a finite number is required")
    return x if isinstance(x, Fraction) else Fraction(x)


def _nonnegative(x: Scalar, name: str) -> Fraction:
    value = _q(x)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _integer(x: int, name: str, minimum: int = 0) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"{name} must be an integer")
    if x < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return x


@dataclass(frozen=True)
class AsymmetricAllocationResult:
    """Losses in units of 4**(-b). Symmetry wins ties at either boundary."""

    symmetric: Fraction
    key_heavy: Fraction
    value_heavy: Fraction

    @property
    def regime(self) -> Literal["key-heavy", "symmetric", "value-heavy"]:
        if self.key_heavy < self.symmetric:
            return "key-heavy"
        if self.value_heavy < self.symmetric:
            return "value-heavy"
        return "symmetric"


def tangent_asymmetric_allocation_check(
    key_weight: Fraction | float, value_weight: Fraction | float, shift_r: int
) -> AsymmetricAllocationResult:
    """Compare (b,b) with both r-bit exchanges for A 4**(-u) + B 4**(-w).

    With t = 4**r, moving bits to keys saves (t-1)(A/t - B) in normalised
    units. The reverse exchange saves (t-1)(B/t - A).
    """
    a = _nonnegative(key_weight, "key_weight")
    b = _nonnegative(value_weight, "value_weight")
    t = 4 ** _integer(shift_r, "shift_r", 1)
    return AsymmetricAllocationResult(a + b, a / t + b * t, a * t + b / t)


@dataclass(frozen=True)
class NonlinearBoundaryResult:
    """Both finite risks and the two signed terms in their difference."""

    symmetric: Fraction
    shifted: Fraction
    key_saving: Fraction
    value_penalty: Fraction

    @property
    def shift_wins(self) -> bool:
        return self.key_saving > self.value_penalty


def nonlinear_asymmetric_boundary_check(
    key_risk_sym: Fraction,
    key_risk_shift: Fraction,
    ipr_sym: Fraction,
    ipr_shift: Fraction,
    value_scale_c: Fraction,
    base_bits: int,
    shift_r: int,
) -> NonlinearBoundaryResult:
    """Test (b+r,b-r) for independent centred value errors of equal energy.

    Each IPR is the expectation of the sum of squared attention probabilities
    after perturbing keys at that width. The value penalty can be negative.
    """
    a = _nonnegative(key_risk_sym, "key_risk_sym")
    shifted = _nonnegative(key_risk_shift, "key_risk_shift")
    p, shifted_p = _q(ipr_sym), _q(ipr_shift)
    if not (0 < p <= 1 and 0 < shifted_p <= 1):
        raise ValueError("expected IPRs must lie in (0, 1]")
    b = _integer(base_bits, "base_bits", 1)
    r = _integer(shift_r, "shift_r", 1)
    if r > b:
        raise ValueError("shift_r cannot exceed base_bits")
    scale = _nonnegative(value_scale_c, "value_scale_c") / 4**b
    value = scale * p
    shifted_value = scale * 4**r * shifted_p
    return NonlinearBoundaryResult(
        a + value, shifted + shifted_value, a - shifted, shifted_value - value
    )


@dataclass(frozen=True)
class AttentionBoxRadiusResult:
    """Strict membership cut. None denotes an unbounded radius, zero a cut tie."""

    top_indices: tuple[int, ...]
    limiting_pair: tuple[int, int] | None
    radius: Fraction | None

    @property
    def radius_sq(self) -> Fraction | None:
        return None if self.radius is None else self.radius**2

    def preserves_topk(self, radius: Scalar) -> bool:
        """A finite boundary admits a tying corner, so equality fails."""
        test = _nonnegative(radius, "radius")
        return self.radius is None or test < self.radius


def attention_topk_box_radius(
    query: Sequence[Fraction],
    keys: Sequence[Sequence[Fraction]],
    key_radii: Sequence[Sequence[Fraction]],
    top_k: int,
) -> AttentionBoxRadiusResult:
    """Find the first cross-cut tie under independent coordinate boxes.

    For scaled scores s_i = q·k_i / sqrt(d), (s_i-s_j)**2 * d is the
    squared raw dot-product gap. Ordering the scores makes the raw gap
    nonnegative, so even the unsquared radius is rational. Each row's
    support is sum(abs(q_m) * c_im). Internal reordering is harmless.
    """
    q = tuple(map(_q, query))
    k = _integer(top_k, "top_k", 1)
    if not q or k > len(keys) or len(key_radii) != len(keys):
        raise ValueError("need a nonempty query, 1 <= top_k <= key count and one box per key")
    scores: list[Fraction] = []
    widths: list[Fraction] = []
    for key, box in zip(keys, key_radii, strict=True):
        if len(key) != len(q) or len(box) != len(q):
            raise ValueError("key and box dimensions must match the query")
        scores.append(sum((x * _q(y) for x, y in zip(q, key)), Fraction(0)))
        widths.append(
            sum((abs(x) * _nonnegative(c, "key radius") for x, c in zip(q, box)), Fraction(0))
        )

    order = sorted(range(len(keys)), key=scores.__getitem__, reverse=True)
    top, rest = tuple(order[:k]), order[k:]
    radius: Fraction | None = None
    pair: tuple[int, int] | None = None
    for i in top:
        for j in rest:
            gap = scores[i] - scores[j]
            if gap == 0:
                return AttentionBoxRadiusResult(top, (i, j), Fraction(0))
            support = widths[i] + widths[j]
            if support and (radius is None or gap < radius * support):
                radius, pair = gap / support, (i, j)
    return AttentionBoxRadiusResult(top, pair, radius)


@dataclass(frozen=True)
class KVPagePlanResult:
    """Indices into the original menus and byte accounting for the chosen plan."""

    option_indices: tuple[int, ...]
    distortion: Fraction
    charged_bytes: int
    used_bytes: int
    overflow_bytes: int


@dataclass(frozen=True)
class PageRoundingComparison:
    """Three independent optima, evaluated at their true whole-page costs."""

    optimal: KVPagePlanResult
    nearest: KVPagePlanResult
    floor: KVPagePlanResult


# A state records the loss and the input indices at a particular integer cost.
_State = tuple[Fraction, tuple[int, ...]]


def _frontier(states: dict[int, _State]) -> dict[int, _State]:
    """Discard states matched or beaten in loss by a cheaper prefix."""
    keep = {}
    best = None
    for cost, state in sorted(states.items()):
        if best is None or state[0] < best:
            keep[cost] = state
            best = state[0]
    return keep


def plan_heterogeneous_kv_pages(
    capacity_bytes: int, layer_menus: Sequence[Sequence[tuple[int, Fraction]]]
) -> KVPagePlanResult:
    """Minimise total distortion with one whole-byte option per layer.

    Supply the full cost of each (key bits, value bits) option, including
    padding. Ties prefer fewer bytes, then lexicographically smaller indices.
    Infeasible budgets raise ValueError. An empty collection costs zero.
    The sparse DP stores only reachable, nondominated prefix costs.
    Use compare_page_rounding for costs given per partially occupied page.
    """
    capacity = _integer(capacity_bytes, "capacity_bytes")
    states: dict[int, _State] = {0: (Fraction(0), ())}
    for menu in layer_menus:
        options: dict[int, _State] = {}
        for index, (cost, loss) in enumerate(menu):
            cost = _integer(cost, "byte cost")
            option = _nonnegative(loss, "distortion"), (index,)
            if cost not in options or option < options[cost]:
                options[cost] = option
        if not options:
            raise ValueError("each layer needs at least one option")

        choices = _frontier(options)
        extended: dict[int, _State] = {}
        for spent, (total, prefix) in states.items():
            for cost, (loss, indices) in choices.items():
                charge = spent + cost
                if charge > capacity:
                    break  # The frontier is ordered by increasing cost.
                candidate = total + loss, prefix + indices
                if charge not in extended or candidate < extended[charge]:
                    extended[charge] = candidate
        if not extended:
            raise ValueError("no complete plan fits capacity_bytes")
        states = _frontier(extended)

    # Loss decreases strictly along the frontier.
    used = next(reversed(states))
    distortion, plan = states[used]
    return KVPagePlanResult(plan, distortion, used, used, 0)


def compare_page_rounding(
    capacity_bytes: int,
    per_page_menus: Sequence[Sequence[tuple[int, Fraction]]],
    pages_per_layer: Sequence[Fraction],
) -> PageRoundingComparison:
    """Compare ceiling, nearest (half up) and floor page counts.

    Costs here are bytes *per page*, losses are per layer, and each demand
    is an unrounded page count. Integer byte totals alone cannot recover
    the unused part of a final page. Reprice both proxies with ceilings.
    """
    if len(per_page_menus) != len(pages_per_layer):
        raise ValueError("each layer needs a page count")
    pages = tuple(_nonnegative(x, "page count") for x in pages_per_layer)
    whole = tuple(math.ceil(x) for x in pages)
    menus = [
        [(_integer(cost, "bytes per page"), loss) for cost, loss in menu] for menu in per_page_menus
    ]

    def solve(counts: tuple[int, ...]) -> KVPagePlanResult:
        charged = [
            [(cost * count, loss) for cost, loss in menu]
            for menu, count in zip(menus, counts, strict=True)
        ]
        plan = plan_heterogeneous_kv_pages(capacity_bytes, charged)
        used = sum(
            menu[i][0] * count
            for menu, i, count in zip(menus, plan.option_indices, whole, strict=True)
        )
        return KVPagePlanResult(
            plan.option_indices,
            plan.distortion,
            plan.charged_bytes,
            used,
            max(0, used - capacity_bytes),
        )

    return PageRoundingComparison(
        solve(whole),
        solve(tuple(math.floor(x + Fraction(1, 2)) for x in pages)),
        solve(tuple(math.floor(x) for x in pages)),
    )


@dataclass(frozen=True)
class CoupledMSResult:
    """Second moments in row-major order (00, 01, 10, 11).

    A row-sum bound below one suffices for stability. The Lyapunov test
    decides it even when that bound is loose. The diagonal comparison drops
    all off-diagonal entries of both inputs and is basis dependent.
    """

    m2: Matrix
    det_i_minus_m2: Fraction
    row_sum_bound: Fraction
    lyapunov: Matrix | None
    noncommuting: bool
    diagonal_ms: Fraction

    @property
    def stable(self) -> bool:
        """Test positive definiteness of the symmetric Lyapunov solution."""
        if self.lyapunov is None:
            return False
        (a, b), (c, d) = self.lyapunov
        return a > 0 and a * d > b * c

    @property
    def diagonal_misses_instability(self) -> bool:
        return self.diagonal_ms < 1 and not self.stable


def _matrix2(rows: Sequence[Sequence[Fraction]]) -> Matrix:
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("expected a 2 by 2 matrix")
    return tuple(tuple(map(_q, row)) for row in rows)


def _lyapunov(m2: Matrix) -> tuple[Fraction, Matrix | None]:
    """Eliminate [I - M2 | vec(I)] once for both the determinant and P."""
    rows = [
        [int(i == j) - x for j, x in enumerate(row)] + [Fraction(int(i in (0, 3)))]
        for i, row in enumerate(m2)
    ]
    det = Fraction(1)
    for j in range(4):
        pivot = next((i for i in range(j, 4) if rows[i][j]), None)
        if pivot is None:
            return Fraction(0), None
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], rows[j]
            det = -det
        scale = rows[j][j]
        det *= scale
        rows[j] = [x / scale for x in rows[j]]
        for i, row in enumerate(rows):
            if i != j and row[j]:
                rows[i] = [x - row[j] * y for x, y in zip(row, rows[j])]
    a, b, c, d = (row[-1] for row in rows)
    return det, ((a, b), (c, d))


def coupled_kronecker_ms_check(
    F: Sequence[Sequence[Fraction]],
    K: Sequence[Sequence[Fraction]],
    p: Fraction,
    gain_s: Fraction,
) -> CoupledMSResult:
    """Check strict mean-square stability for independent draws of F or F+sK.

    The covariance map L(P) averages A P A^T with probabilities p and 1-p.
    If stable, P = sum_n L**n(I) solves P - L(P) = I. Conversely P positive
    definite gives L(P) = P - I strictly below P, hence contraction. A
    singular I - M2 already has an eigenvalue of M2 at one.
    """
    f, k = _matrix2(F), _matrix2(K)
    prob, s = _q(p), _q(gain_s)
    if not 0 <= prob <= 1:
        raise ValueError("p must lie in [0, 1]")
    g = tuple(tuple(x + s * y for x, y in zip(a, b)) for a, b in zip(f, k))
    pairs = ((0, 0), (0, 1), (1, 0), (1, 1))
    m2 = tuple(
        tuple(prob * f[i][u] * f[j][v] + (1 - prob) * g[i][u] * g[j][v] for u, v in pairs)
        for i, j in pairs
    )
    noncommuting = any(
        sum(f[i][t] * k[t][j] - k[i][t] * f[t][j] for t in range(2)) for i, j in pairs
    )
    det, solution = _lyapunov(m2)
    return CoupledMSResult(
        m2,
        det,
        max(sum(map(abs, row), Fraction(0)) for row in m2),
        solution,
        noncommuting,
        max(m2[0][0], m2[3][3]),
    )


def self_test() -> int:
    """Run exact witnesses without relying on interpreter optimisation flags."""
    count = 0

    def check(condition: bool, name: str) -> None:
        nonlocal count
        if not condition:
            raise AssertionError(name)
        count += 1

    zero, one = Fraction(0), Fraction(1)

    # The two-sign family has key risk M 4**(-u) and IPR (1 + 4**(-u))/2.
    for m in (0, 1, 2, 3, 4, 8, 9):
        for r in (1, 2):
            tangent = tangent_asymmetric_allocation_check(m, Fraction(1, 2), r)
            check((tangent.regime == "key-heavy") == (2 * m > 4**r), "key crossover")
            check((tangent.regime == "value-heavy") == (2 * m * 4**r < 1), "value crossover")
            t, u = Fraction(1, 64), Fraction(1, 4 ** (3 + r))
            finite = nonlinear_asymmetric_boundary_check(
                m * t, m * u, (1 + t) / 2, (1 + u) / 2, one, 3, r
            )
            check(finite.shift_wins == (2 * m > 4**r), "finite exchange")
            check(
                finite.symmetric - finite.shifted == t * (tangent.symmetric - tangent.key_heavy),
                "equal interaction terms",
            )

    # These deterministic errors are correlated. After the keys merge,
    # p1 = 1/2 - f becomes 1/2. Both 31/32 and -1/32 incur the same
    # midpoint error 1/32 - 2**(-v), and their difference is one.
    def losses(f: Fraction) -> tuple[Fraction, ...]:
        return tuple((f + Fraction(1, 32) - Fraction(1, 2**v)) ** 2 for v in (4, 3, 2))

    check(losses(Fraction(0)) == tuple(Fraction(i, 1024) for i in (1, 9, 49)), "flat")
    check(losses(Fraction(1, 6)) == tuple(Fraction(i, 9216) for i in (169, 49, 25)), "merged")
    for step in range(17):
        f = Fraction(step, 64)
        value, symmetric, key = losses(f)
        check((value < symmetric) == (f < Fraction(1, 16)), "value cut")
        check((key < symmetric) == (f > Fraction(5, 32)), "key cut")

    keys = [(Fraction(x), zero, zero, zero) for x in (5, 4, 2, 0)]
    boxes = [(Fraction(w),) * 4 for w in (1, 1, 6, 12)]
    for k, cut in enumerate((Fraction(5, 26), Fraction(1, 7), Fraction(1, 18)), 1):
        result = attention_topk_box_radius((2 * one, -one, one, zero), keys, boxes, k)
        check(result.radius_sq == cut**2, "attention cut")
        check(not result.preserves_topk(cut), "tying corner")

    mixed = plan_heterogeneous_kv_pages(9, [[(3, 5 * one), (5, zero)], [(4, 3 * one), (6, one)]])
    check(mixed.option_indices == (1, 0), "mixed page choices")
    check(mixed.used_bytes == 9 and mixed.distortion == 3, "mixed page optimum")
    menus = [[(0, one), (1, zero)]] * 2
    plans = compare_page_rounding(2, menus, [Fraction(17, 16)] * 2)
    check(plans.optimal.used_bytes == 2 and plans.optimal.distortion == 1, "whole pages")
    check(plans.optimal.overflow_bytes == 0, "capacity")
    check(plans.nearest.overflow_bytes == 2, "nearest overflow")
    check(plans.floor.overflow_bytes == 2, "floor overflow")

    half = Fraction(1, 2)
    base = ((half, one), (zero, half))
    correction = ((zero, zero), (Fraction(3, 8), -half))
    for p in (half, Fraction(11, 16), Fraction(3, 4), Fraction(4, 5)):
        ms = coupled_kronecker_ms_check(base, correction, p, 1 / (1 - p))
        check(ms.noncommuting, "commutator")
        check(ms.stable == (p < Fraction(11, 16)), "coupled cut")
        check((ms.diagonal_ms < 1) == (p < Fraction(4, 5)), "diagonal cut")
        if p == Fraction(3, 4):
            check(ms.det_i_minus_m2 == Fraction(-99, 1024), "determinant")
            check(ms.diagonal_misses_instability, "diagonal false positive")
    return count


if __name__ == "__main__":
    print(f"PASS {self_test()} exact checks")
