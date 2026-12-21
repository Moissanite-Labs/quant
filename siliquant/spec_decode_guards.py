# SPDX-License-Identifier: Apache-2.0
"""Exact acceptance, speculative speedup and paged verification budgets.

Finite floats enter the rational calculations at their stored binary values.
Use Fraction for exact decimal inputs. Page counts and lengths must be integers.
"""

import typing
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter

Scalar = int | Fraction | float


def _q(x: Scalar) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (int, Fraction, float)):
        raise TypeError("expected an int, Fraction or finite float")
    if isinstance(x, float) and not isfinite(x):
        raise ValueError("expected a finite value")
    return Fraction(x)


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def tv_acceptance_bound_rational(ratio_t: Scalar) -> Fraction:
    """Sharp TV ceiling when each tilt lies in [1/t, t] before normalisation.

    For logit errors bounded by eps at positive temperature tau, t = exp(eps/tau).
    The corresponding lower bound on acceptance is 1 - TV_bound.
    """
    t = _q(ratio_t)
    if t < 1:
        raise ValueError("ratio_t must be at least one")
    return (t - 1) / (t + 1)


def tv_acceptance_bound_float(ratio_t: Scalar) -> float:
    """Round the rational TV ceiling upwards, even near one or underflow."""
    bound = tv_acceptance_bound_rational(ratio_t)
    rounded = float(bound)
    return nextafter(rounded, 1.0) if rounded < bound else rounded


@dataclass(frozen=True)
class TiltResult:
    draft: tuple[Fraction, ...]
    tv: Fraction
    bound: Fraction

    @property
    def attained(self) -> bool:
        return self.tv == self.bound

    @property
    def acceptance(self) -> Fraction:
        return 1 - self.tv


def evaluate_tilt(
    ratio_t: Scalar, probabilities: typing.Sequence[Scalar], tilts: typing.Sequence[Scalar]
) -> TiltResult:
    """Normalise p_i r_i and evaluate TV and sharpness against the input law."""
    t = _q(ratio_t)
    bound = tv_acceptance_bound_rational(t)
    p = tuple(map(_q, probabilities))
    r = tuple(map(_q, tilts))
    if len(p) != len(r):
        raise ValueError("one tilt is required per probability")
    if any(x < 0 for x in p) or sum(p) != 1:
        raise ValueError("probabilities must be nonnegative and sum exactly to one")
    lower = 1 / t
    if any(not lower <= x <= t for x in r):
        raise ValueError("tilts must lie in [1/t, t]")
    weights = [x * y for x, y in zip(p, r, strict=True)]
    total = sum(weights)
    draft = tuple(w / total for w in weights)
    tv = sum((abs(x - y) for x, y in zip(p, draft, strict=True)), Fraction(0)) / 2
    return TiltResult(draft, tv, bound)


def greedy_acceptance_exact(
    target_argmax_set: typing.Iterable[typing.Hashable],
    draft_argmax_set: typing.Iterable[typing.Hashable],
) -> Fraction:
    """Overlap of the two uniform argmax laws as temperature tends to zero."""
    target = frozenset(target_argmax_set)
    draft = frozenset(draft_argmax_set)
    if not target or not draft:
        raise ValueError("both argmax sets must be nonempty")
    return Fraction(len(target & draft), max(len(target), len(draft)))


@dataclass(frozen=True)
class GreedySafetyResult:
    margin: Fraction

    @property
    def safe(self) -> bool:
        return self.margin > 0

    @property
    def tie_possible(self) -> bool:
        return self.margin <= 0

    @property
    def flip_possible(self) -> bool:
        return self.margin < 0


def greedy_box_safety_check(gap: Scalar, eps: Scalar) -> GreedySafetyResult:
    """Worst signed top-two gap under independent errors of magnitude <= eps.

    A unique winner survives every perturbation iff the margin is positive.
    At zero the runner-up can tie but cannot strictly overtake the winner.
    """
    gap, eps = _q(gap), _q(eps)
    if gap < 0 or eps < 0:
        raise ValueError("gap and eps must be nonnegative")
    return GreedySafetyResult(gap - 2 * eps)


def _rates(alpha: Scalar, cost_c: Scalar) -> tuple[Fraction, Fraction]:
    a, c = _q(alpha), _q(cost_c)
    if not 0 <= a <= 1 or c < 0:
        raise ValueError("require 0 <= alpha <= 1 and cost_c >= 0")
    return a, c


def _tokens(a: Fraction, gamma: int) -> Fraction:
    if a == 1:
        return Fraction(gamma + 1)
    return (1 - a ** (gamma + 1)) / (1 - a)


def speculative_speedup(alpha: Scalar, cost_c: Scalar, gamma: int) -> Fraction:
    """Expected emitted tokens divided by the cost of drafting and verification.

    Assume constant conditional acceptance given survival, a fixed verification
    cost of one, and one bonus or replacement token. A strict win requires
    the expected accepted prefix length to exceed gamma * cost_c.
    """
    a, c = _rates(alpha, cost_c)
    _count(gamma, "gamma")
    return _tokens(a, gamma) / (1 + gamma * c)


def speculative_speedup_float(alpha: Scalar, cost_c: Scalar, gamma: int) -> float:
    """Round speedup down so a float cannot overstate the gain.

    Values above the finite float range saturate at its largest value.
    Use the rational result for decisions arbitrarily close to break-even.
    """
    exact = speculative_speedup(alpha, cost_c, gamma)
    try:
        rounded = float(exact)
    except OverflowError:
        return nextafter(inf, 0.0)
    return nextafter(rounded, 0.0) if rounded > exact else rounded


@dataclass(frozen=True)
class OptimalLookaheadResult:
    gamma: int
    speedup: Fraction

    @property
    def strict_win(self) -> bool:
        return self.speedup > 1


def optimal_lookahead(
    alpha: Scalar, cost_c: Scalar, max_gamma: int, *, min_gamma: int = 0
) -> OptimalLookaheadResult:
    """Shortest maximiser on the inclusive interval. Set min_gamma=1 to force drafting.

    With E_g expected emissions, the sign of S(g+1)-S(g) is the sign of
    D_g = (1+gc) a^(g+1) - c E_g. Each increment of D is nonpositive,
    -(1-a)(1+(g+1)c) a^(g+1), so the first nonpositive sign ends the search.
    """
    a, c = _rates(alpha, cost_c)
    g = _count(min_gamma, "min_gamma")
    if g > _count(max_gamma, "max_gamma"):
        raise ValueError("min_gamma exceeds max_gamma")
    if a == 1 or c == 0:
        g = max_gamma if a > c else g
        return OptimalLookaheadResult(g, speculative_speedup(a, c, g))

    power = a ** (g + 1)
    emitted = (1 - power) / (1 - a)
    while g < max_gamma and (1 + g * c) * power > c * emitted:
        emitted += power
        power *= a
        g += 1
    return OptimalLookaheadResult(g, emitted / (1 + g * c))


@dataclass(frozen=True)
class BurstPlan:
    """Recheck every policy against the real pages reserved for the full burst."""

    lookaheads: tuple[int, ...]
    expected_tokens: Fraction
    charged_pages: Fraction
    used_pages: int
    overflow: int


@dataclass(frozen=True)
class VerifyBurstPlanResult:
    optimal: BurstPlan
    uniform: BurstPlan | None
    fixed: BurstPlan | None
    nearest: BurstPlan | None
    fluid: BurstPlan | None


_Table = typing.Sequence[typing.Sequence[int]]
_Values = typing.Sequence[typing.Sequence[Fraction]]


def _allocate(budget: int, charges: _Table, values: _Values) -> tuple[int, ...]:
    """Keep one best prefix per reachable spend, with lexicographic ties.

    The mixed-radix index orders prefixes exactly as their tuples would be
    ordered. Only the winning index needs to be decoded into a tuple.
    """
    unconstrained = tuple(max(range(len(row)), key=row.__getitem__) for row in values)
    if sum(row[g] for row, g in zip(charges, unconstrained, strict=True)) <= budget:
        return unconstrained

    states = {0: (Fraction(0), 0)}
    for costs, gains in zip(charges, values, strict=True):
        following: dict[int, tuple[Fraction, int]] = {}
        for spent, (neg_work, index) in states.items():
            base = index * len(costs)
            for g, (cost, gain) in enumerate(zip(costs, gains, strict=True)):
                total = spent + cost
                if total > budget:
                    continue
                candidate = (neg_work - gain, base + g)
                if total not in following or candidate < following[total]:
                    following[total] = candidate
        if not following:
            raise ValueError("no feasible plan covers every request")
        states = following

    _, index = min(states.values())
    result = []
    for row in reversed(charges):
        index, g = divmod(index, len(row))
        result.append(g)
    return tuple(reversed(result))


def _slot_charges(pages: _Table, size: int) -> list[list[int]] | None:
    """Recover new slots from the initial free run, checking every page count."""
    slots = []
    for row in pages:
        free = next((g for g, w in enumerate(row) if w), len(row)) - 1
        if not 0 <= free < size:
            return None
        costs = [max(0, g - free) for g in range(len(row))]
        if any((n + size - 1) // size != w for n, w in zip(costs, row, strict=True)):
            return None
        slots.append(costs)
    return slots


def plan_verify_burst_lookaheads(
    capacity_pages: int,
    requests: typing.Sequence[typing.Sequence[tuple[int, Scalar]]],
    *,
    page_size: int = 3,
) -> VerifyBurstPlanResult:
    """Maximise expected emissions in one common verification window.

    Entry g of each row supplies (additional whole pages, expected tokens)
    for lookahead g, starting at zero. Reserve history and the ordinary token
    separately. Choose one entry per row, breaking ties lexicographically.
    An empty row or an infeasible batch raises ValueError.

    Uniform selects the best fitting common index. Fixed always takes three.
    Either is None if no such choice exists. For page size P, rows matching
    ceil(max(g-s, 0)/P) for some private slack 0 <= s < P also support two
    relaxed comparisons. Fluid pools slots and nearest rounds pages per
    request (ties to even). Both can overflow when charged whole pages.
    Arbitrary integer rows still support optimal, uniform and fixed plans.
    """
    cap = _count(capacity_pages, "capacity_pages")
    if _count(page_size, "page_size") == 0:
        raise ValueError("page_size must be positive")
    pages: list[list[int]] = []
    values: list[list[Fraction]] = []
    for row in requests:
        costs, gains = [], []
        for weight, tokens in row:
            costs.append(_count(weight, "pages"))
            gain = _q(tokens)
            if gain < 0:
                raise ValueError("expected tokens must be nonnegative")
            gains.append(gain)
        if not costs:
            raise ValueError("each request needs at least one option")
        pages.append(costs)
        values.append(gains)

    def measure(gs: tuple[int, ...], charges: _Table, unit: int = 1) -> BurstPlan:
        used = sum(row[g] for row, g in zip(pages, gs, strict=True))
        charged = sum(row[g] for row, g in zip(charges, gs, strict=True))
        work = sum((row[g] for row, g in zip(values, gs, strict=True)), Fraction(0))
        return BurstPlan(gs, work, Fraction(charged, unit), used, max(0, used - cap))

    optimal = measure(_allocate(cap, pages, values), pages)
    common = min(map(len, pages), default=1)
    uniform = None
    for g in range(common):
        plan = measure((g,) * len(pages), pages)
        if not plan.overflow and (
            uniform is None or plan.expected_tokens > uniform.expected_tokens
        ):
            uniform = plan
    fixed = measure((3,) * len(pages), pages) if common > 3 else None

    fluid = nearest = None
    slots = _slot_charges(pages, page_size)
    if slots is not None:
        rounded = [[round(Fraction(n, page_size)) for n in row] for row in slots]
        nearest = measure(_allocate(cap, rounded, values), rounded)
        fluid = measure(_allocate(cap * page_size, slots, values), slots, page_size)
    return VerifyBurstPlanResult(optimal, uniform, fixed, nearest, fluid)


def self_test() -> int:
    """Replay the exact witnesses, including a full-burst overflow example."""
    checks = 0

    def check(ok: bool, label: str) -> None:
        nonlocal checks
        if not ok:
            raise AssertionError(label)
        checks += 1

    Q = Fraction
    tilt = (3, Q(1, 3))
    sharp = evaluate_tilt(3, (Q(1, 4), Q(3, 4)), tilt)
    balanced = evaluate_tilt(3, (Q(1, 2),) * 2, tilt)
    check(sharp.bound == sharp.tv == Q(1, 2), "TV ceiling")
    check(sharp.draft == (Q(3, 4), Q(1, 4)), "swapped masses")
    check(balanced.tv == Q(2, 5) and not balanced.attained, "balanced tilt")
    check(balanced.acceptance == Q(3, 5), "balanced acceptance")
    check(tv_acceptance_bound_float(2) >= Q(1, 3), "outward rounding")
    check(greedy_acceptance_exact({0, 1}, {1, 2, 3}) == Q(1, 3), "tied overlap")
    check(greedy_box_safety_check(3, 1).safe, "strict safety")
    edge = greedy_box_safety_check(2, 1)
    check(not edge.safe and edge.tie_possible and not edge.flip_possible, "tie boundary")
    check(greedy_box_safety_check(1, 1).flip_possible, "reversal")

    low = optimal_lookahead(Q(3, 4), Q(1, 8), 32)
    high = optimal_lookahead(Q(7, 8), Q(3, 8), 32)
    check(low == OptimalLookaheadResult(4, Q(781, 384)), "INT3 peak")
    check(high == OptimalLookaheadResult(4, Q(15961, 10240)), "INT8 peak")
    check(low.speedup > high.speedup > 1, "cost advantage")
    check(speculative_speedup_float(Q(3, 4), Q(1, 8), 4) <= low.speedup, "speed floor")
    check(speculative_speedup(Q(1, 2), Q(3, 8), 2) == 1, "break-even")

    # The final coordinate sets the quantisation step but has zero input.
    rows = ((Q(3, 7), Q(3, 7), 0), (Q(4, 7), 0, 1))
    peak = max(abs(x) for row in rows for x in row)
    target = (Q(6, 7), Q(4, 7))
    for bits, expected in ((4, target), (2, (0, 1))):
        step = Q(peak, 2 ** (bits - 1) - 1)
        draft = tuple(sum(round(x / step) * step for x in row[:2]) for row in rows)
        check(draft == expected, f"INT{bits} logits")
        alpha = greedy_acceptance_exact({0}, {i for i, x in enumerate(draft) if x == max(draft)})
        check(alpha == int(bits == 4), f"INT{bits} acceptance")
        if bits == 4:
            check(
                optimal_lookahead(alpha, Q(1, 5), 4) == OptimalLookaheadResult(4, Q(25, 9)),
                "preserved winner",
            )
        else:
            forced = optimal_lookahead(alpha, Q(1, 10), 4, min_gamma=1)
            check(forced == OptimalLookaheadResult(1, Q(10, 11)), "forced loss")
            check(
                optimal_lookahead(alpha, Q(1, 10), 4) == OptimalLookaheadResult(0, Q(1)),
                "optional fallback",
            )

    # At temperature 1/(14 log 2), the two first-token odds are 16 and 1/16384.
    warm = 1 - abs(Q(16, 17) - Q(1, 16385))
    check(warm == Q(16402, 278545), "finite-temperature overlap")
    check(
        optimal_lookahead(warm, Q(1, 10), 4, min_gamma=1)
        == OptimalLookaheadResult(1, Q(589894, 612799)),
        "finite-temperature loss",
    )

    requests = []
    for t, free in ((2, 2), (3, 0)):
        floor = 1 - tv_acceptance_bound_rational(t)
        requests.append([((max(0, g - free) + 2) // 3, _tokens(floor, g)) for g in range(4)])
    plans = plan_verify_burst_lookaheads(1, requests)
    check(plans.optimal.lookaheads == (2, 3), "guaranteed plan")
    check(plans.optimal.expected_tokens == Q(287, 72), "guaranteed emissions")
    check(plans.optimal.used_pages == 1 and plans.optimal.overflow == 0, "integer budget")
    check(
        plans.uniform is not None
        and plans.uniform.lookaheads == (2, 2)
        and plans.optimal.expected_tokens - plans.uniform.expected_tokens == Q(1, 8),
        "uniform penalty",
    )
    check(plans.fixed is not None and plans.fixed.overflow == 1, "fixed burst")
    split = plan_verify_burst_lookaheads(1, [[(0, 1), (1, 2)]] * 3)
    check(split.optimal.overflow == 0 and split.optimal.lookaheads == (0, 0, 1), "private pages")
    check(split.fluid is not None and split.fluid.overflow == 2, "pooled overflow")
    check(split.nearest is not None and split.nearest.overflow == 2, "rounded overflow")
    return checks


if __name__ == "__main__":
    print(f"PASS {self_test()} speculative decoding checks")
