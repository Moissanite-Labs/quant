"""Exact audit of affine pricing, sign constraints and a binary budget hinge."""

import json
from fractions import Fraction as F
from itertools import product


def project(a, wrong):
    """Return the nearest feasible vector and the equality multiplier."""
    free = set(range(len(a)))
    while free:
        t = sum(a[i] for i in free) / len(free)
        drop = {i for i in free if wrong[i] and a[i] > t}
        if not drop:
            return [x - t if i in free else F(0) for i, x in enumerate(a)], t
        free -= drop
    raise ArithmeticError("empty support")


def audit():
    checks = 0

    def check(condition):
        nonlocal checks
        checks += 1
        if not condition:
            raise ArithmeticError(f"failed check {checks}")

    flips = groups = clipped_loss = safe = constrained = 0
    # Output units, new input units and seconds, priced at 1/100 per cost unit.
    costs = [o + F(n, 5) + 50 * s for o, n, s in [(10, 0, 0), (10, 100, 0), (10, 0, 1)]]
    check(costs == [10, 30, 60])
    choices = list(product([F(0), F(1, 2), F(1)], costs))
    for batch in product(choices, repeat=4):
        groups += 1
        r = [q - c / 100 for q, c in batch]
        wrong = [q == 0 for q, _ in batch]
        mean = sum(r) / 4
        a = [x - mean for x in r]
        check(sum(a) == 0)
        clipped = [min(F(0), x) if w else x for w, x in zip(wrong, a)]
        p, t = project(a, wrong)
        check(sum(p) == 0)
        check(sum(clipped) <= 0)
        clipped_loss += sum(clipped) < 0
        quality_sum = sum(x for x, _ in batch)
        cost_sum = sum(y for _, y in batch)
        for i, ((q, c), w) in enumerate(zip(batch, wrong)):
            check(400 * a[i] == 400 * q - 100 * quality_sum + cost_sum - 4 * c)
            mu = a[i] - t - p[i]
            check(mu >= 0 and mu * p[i] == 0 and (w or mu == 0))
            if w:
                flips += a[i] > 0
                safe += clipped[i] > 0
                constrained += p[i] > 0
                check(p[i] <= 0 and clipped[i] <= 0)
        if all(wrong):
            check(all(x == 0 for x in p))
    check((groups, flips, clipped_loss, safe, constrained) == (6561, 516, 378, 0, 0))

    # One wrong attempt receives zero alongside two correct attempts.
    for budget in range(1, 8):
        for limit in range(budget + 1, 10):
            def reward(n):
                return max(F(0), min(F(1), F(limit - n, limit - budget)))

            check(reward(budget) == 1 and reward(limit) == 0)
            for x, y in product(range(limit + 1), repeat=2):
                check(-(reward(x) + reward(y)) / 3 <= 0)
                check(x > y or reward(x) >= reward(y))

    if checks != 85349:
        raise ArithmeticError("unexpected grid size")
    return dict(groups=groups, wrong_positive_coordinates=flips,
                clip_wrong_positive=safe, projected_wrong_positive=constrained,
                clip_breaks_zero_sum_groups=clipped_loss, checks=checks,
                scope="synthetic 9^4 + binary budget grid", verdict="PASS")


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
