"""Exact top-k router certificates and capacity comparisons.

Integers and fractions are exact. Finite floats enter as their stored binary
rationals, so use Fraction for a decimal boundary. Lower indices win score
ties. All indices are zero based.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Sequence

Scalar = Fraction | int | float
Assignment = tuple[tuple[int, ...], ...]


def _q(value: Scalar) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction, float)):
        raise TypeError("expected a fraction, integer or finite float")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("expected a finite number")
    return Fraction(value)


def _nonnegative(value: Scalar, name: str) -> Fraction:
    q = _q(value)
    if q < 0:
        raise ValueError(f"{name} must be nonnegative")
    return q


def _probability(value: Scalar, name: str) -> Fraction:
    q = _nonnegative(value, name)
    if q > 1:
        raise ValueError(f"{name} must be at most one")
    return q


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _check_k(top_k: int, experts: int) -> None:
    if not 1 <= _count(top_k, "top_k") <= experts:
        raise ValueError("top_k must be between one and the number of experts")


def _rank(scores: Sequence[Fraction]) -> list[int]:
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)


@dataclass(frozen=True, slots=True)
class RouterBoxRadiusResult:
    """None denotes an unbounded radius. A finite cut can be open or closed."""

    top_indices: tuple[int, ...]
    radius: Fraction | None
    limiting_pair: tuple[int, int] | None
    boundary_safe: bool

    def preserves_topk(self, scale: Scalar) -> bool:
        """Does every perturbation in this closed box keep the same set?"""
        rho = _nonnegative(scale, "scale")
        return (
            self.radius is None or rho < self.radius or (rho == self.radius and self.boundary_safe)
        )


def moe_router_box_radius(
    x: Sequence[Scalar],
    router_rows: Sequence[Sequence[Scalar]],
    row_radii: Sequence[Sequence[Scalar]],
    top_k: int,
) -> RouterBoxRadiusResult:
    """Find the sharp membership cut for independent coordinate errors.

    At scale rho, coordinate (i, m) may change by rho * row_radii[i][m]
    in either direction. Two rows can attain opposite score extrema at
    once. A permanent tie cannot change the set. At simultaneous cuts
    every limiting pair must keep its original order for equality to hold.
    """
    _check_k(top_k, len(router_rows))
    values = tuple(map(_q, x))
    if not values or len(router_rows) != len(row_radii):
        raise ValueError("need a nonempty input and one box per router row")
    scores = []
    widths = []
    for row, box in zip(router_rows, row_radii, strict=True):
        if len(row) != len(values) or len(box) != len(values):
            raise ValueError("row and box dimensions must match the input")
        scores.append(sum((a * _q(b) for a, b in zip(values, row)), Fraction(0)))
        widths.append(
            sum((abs(a) * _nonnegative(c, "row radius") for a, c in zip(values, box)), Fraction(0))
        )

    order = _rank(scores)
    selected, outside = tuple(order[:top_k]), order[top_k:]
    # False sorts first so an unsafe tie takes precedence at the same cut.
    cuts = (
        ((scores[i] - scores[j]) / (widths[i] + widths[j]), i < j, (i, j))
        for i in selected
        for j in outside
        if widths[i] + widths[j]
    )
    first = min(cuts, default=None)
    if first is None:
        return RouterBoxRadiusResult(selected, None, None, True)
    radius, safe, pair = first
    return RouterBoxRadiusResult(selected, radius, pair, safe)


def moe_swap_jump_lower_bound(gate_weight_pk: Scalar, expert_diff_norm_sq: Scalar) -> Fraction:
    """Squared limiting jump at an isolated swap with shared limiting gates.

    The common experts cancel in the limit. At a finite step the distance
    can still be smaller than this limiting distance.
    """
    p = _probability(gate_weight_pk, "gate weight")
    return p * p * _nonnegative(expert_diff_norm_sq, "squared norm")


@dataclass(frozen=True, slots=True)
class RouterBitAllocationResult:
    """Loss differences, router-heavier minus expert-heavier, for two regimes."""

    split_delta: Fraction
    aligned_delta: Fraction

    @property
    def split_mass_threshold(self) -> Fraction | None:
        """Return the crossing in [0, 1], or None without a unique crossing."""
        slope = self.split_delta - self.aligned_delta
        if not slope:
            return None
        cut = -self.aligned_delta / slope
        return cut if 0 <= cut <= 1 else None

    def sse_delta(self, split_mass: Scalar) -> Fraction:
        p = _probability(split_mass, "split mass")
        return p * self.split_delta + (1 - p) * self.aligned_delta

    def router_heavy_wins(self, split_mass: Scalar) -> bool:
        """Strict comparison, including reversed slopes and constant losses."""
        return self.sse_delta(split_mass) < 0

    def safe_router_counterexample(
        self, int2_box: RouterBoxRadiusResult, split_mass: Scalar
    ) -> bool:
        """Check (4/2) against (2/4) with INT2 half-steps as unit box widths.

        Supply the INT2 certificate for the same input. Losses alone cannot
        establish router stability. A positive delta favours (2/4).
        """
        delta = self.sse_delta(split_mass)
        return int2_box.preserves_topk(1) and delta > 0


def router_vs_expert_allocation_check(
    split_sse_pair: tuple[Scalar, Scalar],
    aligned_sse_pair: tuple[Scalar, Scalar],
) -> RouterBitAllocationResult:
    """Compare two fixed-budget plans in the same order in both regimes.

    For the router-heavy versus uniform comparison, supply (8/2, 4/4)
    losses in each pair. For an already safe router use (4/2, 2/4).
    """

    def difference(pair: tuple[Scalar, Scalar]) -> Fraction:
        first, second = pair
        return _nonnegative(first, "SSE") - _nonnegative(second, "SSE")

    return RouterBitAllocationResult(difference(split_sse_pair), difference(aligned_sse_pair))


def fifo_capacity_displacement_check(
    capacity: int, prior_count: int, added_before: int, removed_before: int
) -> bool:
    """Did earlier changes displace a retained FIFO request?

    Count all prior requests to this expert, including those discarded.
    """
    cap = _count(capacity, "capacity")
    prior = _count(prior_count, "prior_count")
    adds = _count(added_before, "added_before")
    removals = _count(removed_before, "removed_before")
    if removals > prior:
        raise ValueError("cannot remove more than the original earlier requests")
    return prior < cap <= prior + adds - removals


@dataclass(frozen=True, slots=True)
class CapacityAssignmentResult:
    """Distinct expert indices per token, in arrival order, and exact regrets."""

    assignment: Assignment
    loads: tuple[int, ...]
    capacities: tuple[int, ...]
    ideal_utility: Fraction
    regret: Fraction
    fifo_assignment: Assignment
    fifo_regret: Fraction
    nearest_assignment: Assignment
    nearest_regret: Fraction

    @property
    def overflow_violations(self) -> int:
        return sum(n > c for n, c in zip(self.loads, self.capacities, strict=True))


def _greedy(
    orders: Sequence[list[int]], capacities: tuple[int, ...], k: int, retry: bool
) -> Assignment:
    left = list(capacities)
    path = []
    for order in orders:
        group = []
        candidates = order if retry else order[:k]
        for j in candidates:
            if left[j]:
                group.append(j)
                left[j] -= 1
                if len(group) == k:
                    break
        path.append(tuple(sorted(group)))
    return tuple(path)


def _optimal(
    scores: Sequence[tuple[Fraction, ...]], capacities: tuple[int, ...], k: int
) -> Assignment:
    """Maximum weight bipartite b-matching by alternating path DP.

    Start with the optimum of size zero. An optimal matching of a given
    size has no positive-gain alternating cycle. The best augmentation
    therefore has a simple path and gives an optimum of the next size.
    Stop at a strictly negative gain, accepting zero to maximise service
    among utility ties. Only the current gains and predecessors are needed.
    """
    # Use integer rewards throughout the path search.
    scale = 1
    for row in scores:
        for q in row:
            scale = math.lcm(scale, q.denominator)
    weights = [[q.numerator * (scale // q.denominator) for q in row] for row in scores]
    selected: list[set[int]] = [set() for _ in scores]
    left = list(capacities)
    while any(left):
        # Each round adds one forward edge and optionally undoes one match.
        # A simple path visits at most min(tokens, experts) of each kind.
        token_gain = {i: 0 for i, group in enumerate(selected) if len(group) < k}
        expert_gain: dict[int, int] = {}
        add: dict[int, int] = {}
        undo: dict[int, int] = {}
        for _ in range(min(len(scores), len(capacities))):
            for i, gain in token_gain.items():
                for j, reward in enumerate(weights[i]):
                    if j in selected[i] or not capacities[j]:
                        continue
                    candidate = gain + reward
                    if j not in expert_gain or candidate > expert_gain[j]:
                        expert_gain[j], add[j] = candidate, i

            changed = False
            for i, group in enumerate(selected):
                for j in group:
                    if j in expert_gain:
                        candidate = expert_gain[j] - weights[i][j]
                        if i not in token_gain or candidate > token_gain[i]:
                            token_gain[i], undo[i] = candidate, j
                            changed = True
            if not changed:
                break

        end = max((j for j in expert_gain if left[j]), key=expert_gain.__getitem__, default=None)
        if end is None or expert_gain[end] < 0:
            break
        left[end] -= 1
        j = end
        while True:
            i = add[j]
            selected[i].add(j)
            if i not in undo:
                break
            j = undo[i]
            selected[i].remove(j)
    return tuple(tuple(sorted(group)) for group in selected)


def exact_capacity_assignment_dp(
    scores: Sequence[Sequence[Scalar]], capacities: Sequence[int], top_k: int = 1
) -> CapacityAssignmentResult:
    """Minimise regret for nonnegative utilities and at most k edges per token.

    Multiply each score row by its token importance before calling. The
    uncapped top-k utility is the reference for all three policies. A drop
    earns zero. FIFO keeps the original requests and nearest available
    retries farther down the ranking. The DP may reassign earlier tokens.
    """
    caps = tuple(_count(c, "capacity") for c in capacities)
    _check_k(top_k, len(caps))
    rows = []
    for row in scores:
        if len(row) != len(caps):
            raise ValueError("need one score per expert")
        rows.append(tuple(_nonnegative(q, "utility") for q in row))
    orders = [_rank(row) for row in rows]
    ideal = sum((row[j] for row, order in zip(rows, orders) for j in order[:top_k]), Fraction(0))

    def regret(path: Assignment) -> Fraction:
        return ideal - sum(
            (row[j] for row, group in zip(rows, path, strict=True) for j in group), Fraction(0)
        )

    fifo = _greedy(orders, caps, top_k, retry=False)
    if all(len(group) == top_k for group in fifo):
        # The unconstrained optimum already fits, including all zero ties.
        best = nearest = fifo
    else:
        nearest = _greedy(orders, caps, top_k, retry=True)
        best = _optimal(rows, caps, top_k)
    loads = [0] * len(caps)
    for group in best:
        for j in group:
            loads[j] += 1
    return CapacityAssignmentResult(
        assignment=best,
        loads=tuple(loads),
        capacities=caps,
        ideal_utility=ideal,
        regret=regret(best),
        fifo_assignment=fifo,
        fifo_regret=regret(fifo),
        nearest_assignment=nearest,
        nearest_regret=regret(nearest),
    )


@dataclass(frozen=True, slots=True)
class RouterPreconditionerResult:
    """Exact diagnostics and a heuristic choice of scaling."""

    dynamic_range: Fraction | None
    row_concentrations: tuple[Fraction, ...]
    recommendation: Literal["per_row", "fwht_per_row"]

    @property
    def max_concentration(self) -> Fraction:
        return max(self.row_concentrations)


def recommend_router_preconditioner(
    router_rows: Sequence[Sequence[Scalar]],
) -> RouterPreconditionerResult:
    """Compare the spread of row peaks with the worst peak-to-mean square.

    Prefer per-row scaling on ties. A zero row has zero concentration and
    makes the range ratio undefined (None). In that case use scaling alone.
    For a non-power-of-two width a Walsh-Hadamard transform needs padding.
    This comparison does not certify a reduction in quantization error.
    """
    if not router_rows or not router_rows[0]:
        raise ValueError("need at least one nonempty router row")
    width = len(router_rows[0])
    peaks = []
    concentrations = []
    for row in router_rows:
        if len(row) != width:
            raise ValueError("router rows must have equal width")
        values = tuple(map(_q, row))
        peak = max(map(abs, values))
        energy = sum((v * v for v in values), Fraction(0))
        peaks.append(peak)
        concentrations.append(width * peak**2 / energy if energy else Fraction(0))
    floor = min(peaks)
    ratio = max(peaks) / floor if floor else None
    use_fwht = ratio is not None and max(concentrations) > ratio
    return RouterPreconditionerResult(
        ratio, tuple(concentrations), "fwht_per_row" if use_fwht else "per_row"
    )


def self_test() -> int:
    """Replay the rational witnesses and return the number of checks."""
    checks = 0

    def check(ok: bool, label: str) -> None:
        nonlocal checks
        if not ok:
            raise AssertionError(label)
        checks += 1

    rows = ((2, 0), (1, 0), (0, -1))
    boxes = ((1, 0), (0, 1), (Fraction(1, 2), Fraction(1, 2)))
    for order, safe in (((0, 1, 2), True), ((0, 2, 1), False)):
        cut = moe_router_box_radius((2, -1), [rows[i] for i in order], [boxes[i] for i in order], 2)
        check(cut.radius == Fraction(2, 5), "cross-cut radius")
        check(cut.preserves_topk(Fraction(2, 5)) == safe, "index reversal")
        check(cut.preserves_topk(Fraction(3, 8)), "inside box")
        check(not cut.preserves_topk(Fraction(1, 2)), "outside box")
    check(moe_router_box_radius((0, 0), rows, boxes, 2).radius is None, "fixed box")

    # The exchanged experts differ by (3, 4). The common gate cancels.
    limit = moe_swap_jump_lower_bound(Fraction(1, 3), 3**2 + 4**2)
    check(limit == Fraction(25, 9), "squared jump")
    previous = Fraction(0)
    for n in range(9):
        t = Fraction(1, 2**n)
        weight = (2 + t) / ((4 + 3 * t) + (2 + t))
        jump = 5 * (2 + t) / (6 + 4 * t)
        check(jump**2 == moe_swap_jump_lower_bound(weight, 25), "finite gate")
        check(previous < jump < Fraction(5, 3), "one-sided approach")
        previous = jump

    # Quantize the positive magnitudes on signed levels, midpoint toward zero.
    def rounded(value: Fraction, bits: int, peak: int = 1) -> Fraction:
        levels = 2 ** (bits - 1) - 1
        index = math.ceil(value * levels / peak - Fraction(1, 2))
        return Fraction(index * peak, levels)

    split, aligned = [], []
    for br, be in ((8, 2), (4, 4), (2, 5)):
        wins = rounded(Fraction(3, 10), br) > rounded(Fraction(1, 4), br)
        split.append(0 if wins else 2 * 4200**2)
        stored = rounded(Fraction(701 if wins else 700), be, 2100)
        aligned.append((701 - stored) ** 2)
    check(split == [0, 35280000, 35280000], "split SSE")
    check(aligned == [491401, 10201, 1], "aligned SSE")
    plan = router_vs_expert_allocation_check((split[0], split[1]), (aligned[0], aligned[1]))
    p = Fraction(401, 29801)
    check(plan.split_mass_threshold == p, "crossover")
    check(plan.sse_delta(p) == 0, "equal losses")
    check(not plan.router_heavy_wins(p), "strict crossover")
    check(plan.router_heavy_wins((1 + p) / 2), "above crossover")
    check(not plan.router_heavy_wins(p / 2), "below crossover")

    half = Fraction(1, 2)
    stable = moe_router_box_radius((1,), ((1,), (-1,)), ((half,), (half,)), 1)
    check(stable.radius == 2, "INT2 margin")
    target = Fraction(2, 7)
    errors = tuple((target - rounded(target, b)) ** 2 for b in (2, 3, 4))
    check(errors == (Fraction(4, 49), Fraction(1, 441), 0), "safe-router SSE")
    pair = (errors[0], errors[2])
    check(
        router_vs_expert_allocation_check(pair, pair).safe_router_counterexample(stable, 0),
        "expert-heavy win",
    )

    # The victim's unchanged scores (5, 1) carry importance nine.
    victim = (5, 1)
    weighted = tuple(9 * v for v in victim)
    for n in range(1, 21):
        eps = Fraction(1, 2**n)
        before = exact_capacity_assignment_dp(((1, 1 + eps), weighted), (1, 1))
        after = exact_capacity_assignment_dp(((1, 1 - eps), weighted), (1, 1))
        check(before.fifo_assignment == ((1,), (0,)), "initial service")
        check(after.fifo_assignment == ((0,), ()), "displaced request")
        check(after.assignment == ((1,), (0,)), "reassignment")
        check(
            (after.fifo_regret, after.nearest_regret, after.regret) == (45, 36, eps),
            "two-token regret",
        )
        check(after.overflow_violations == 0, "capacity")
        if n == 10:
            check(2 * eps == Fraction(1, 512) and victim[0] - victim[1] == 4, "victim margin")
            check(fifo_capacity_displacement_check(1, 0, 1, 0), "displacement")
    for k, scores, losses in (
        (1, ((10, 9, 0), (30, 0, 27), (0, 0, 90)), (30, 93, 1)),
        (2, ((8, 9, 7), (24, 27, 0), (90, 9, 81)), (90, 90, 1)),
    ):
        result = exact_capacity_assignment_dp(scores, (k,) * 3, k)
        check(
            (result.fifo_regret, result.nearest_regret, result.regret) == losses,
            "three-token regret",
        )
        check(result.loads == (k,) * 3, "three-token loads")

    spread = recommend_router_preconditioner(((8, -8), (1, 0)))
    check(spread.dynamic_range == 8 and spread.max_concentration == 2, "spread")
    check(spread.recommendation == "per_row", "row scaling")
    spike = recommend_router_preconditioner(((1, 0, 0, 0), (1, -1, 1, -1)))
    check(spike.dynamic_range == 1 and spike.max_concentration == 4, "spike")
    check(spike.recommendation == "fwht_per_row", "Hadamard and row scaling")
    return checks


if __name__ == "__main__":
    print(f"PASS {self_test()} exact router checks")
