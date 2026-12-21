# Euclidean projection for sign-constrained GRPO advantages

An affine cost can give a wrong answer a positive centred advantage. With
quality zero, costs 10 and 60 and price 1/100, the rewards are −1/10 and
−3/5. Subtracting the mean gives **(+1/4, −1/4)**. Clipping the pair to
(0, −1/4) loses centring. Centring again gives (+1/8, −1/8).

Use an independent wrong-answer mask W. A correct answer with quality 1
and cost 150 at the same price earns −1/2, so reward sign cannot determine W.

## Nearest feasible vector

Minimise ‖a − z‖² subject to ∑zᵢ = 0 and zᵢ ≤ 0 for i in W.
Start with all coordinates free. Take their mean t, fix every free wrong
coordinate above t at zero and repeat until none qualifies. Return aᵢ − t
on the remaining coordinates and zero elsewhere.

Removing values above the mean can only lower it. Every fixed coordinate
therefore stays above the new threshold. Each removal round reduces the
number of free wrong coordinates, giving at most |W| rounds. The final
residual a − z equals t times the all-ones vector plus a nonnegative
multiplier supported on binding wrong coordinates. For every feasible y,

    ‖a − y‖² ≥ ‖a − z‖² + ‖z − y‖².

The last term gives uniqueness. In an all-wrong group the only feasible
vector is zero, so the correction discards all relative feedback. For a
binary hinge paying zero on wrong attempts and nonnegative rewards on
correct attempts, ordinary centring already respects the sign constraint.

## Proofs

Lean 4.36.0 uses only Init in the proof modules. Clear any common input
denominator first. The solver represents the final mean as the sum of free
inputs divided by their count d. The certificate stores d times the point,
threshold and multipliers. The empty group uses d = 1.

| Module | Result |
| --- | --- |
| Integer | Integer arithmetic from differences of naturals without propositional extensionality |
| VecAlgebra | Finite sums, dot products and the exact squared-distance expansion |
| KktProjection | Feasibility, the variational inequality, optimality and uniqueness, including comparisons across denominators |
| WaterFilling | Mean monotonicity, persistence of binding constraints, a bounded trace and its certificate |
| Obstructions | Four exact counterexamples and the general zero-wrong reward bound |
| Audit | Axiom reports for all 95 theorems |

## Reproduction

Run from this directory with the pinned toolchain and a matching leanchecker
on the search path.

```sh
lake build
lake env leanchecker --fresh ConstrainedGrpoProjection
python3 -I -B verify_constrained_grpo_projection.py | cmp - certificate.json
python3 -I -O -B verify_constrained_grpo_projection.py | cmp - certificate.json
python3 -I -B -W error verify_constrained_grpo_projection.py | cmp - certificate.json
sha256sum -c SHA256SUMS
```

The standard-library verifier enumerates all 9⁴ ordered groups of four
from qualities {0, 1/2, 1} and costs {10, 30, 60}, marking quality zero
as wrong. It finds 516 positive wrong coordinates and 378 groups that
lose centring under clipping. All projected groups meet the KKT conditions.
A separate grid checks the binary hinge over integer budgets, limits and
lengths. All 85,349 checks pass. These synthetic results make no claim
about training outcomes.
