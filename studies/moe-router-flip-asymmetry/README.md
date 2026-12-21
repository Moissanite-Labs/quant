# MoE router flips under asymmetric quantization

Ahraz Arifuddin

A more accurate rollout model can agree less often with the training model.
In this four-expert top-1 example, the coarse grid rounds the router coordinate
7/64 to zero. A second residual limb moves it to 1/8. The score difference
8y − 1/2 changes sign, so the selected expert shifts the first coordinate by
−4 instead of +4. Both experts reset y to 7/64, repeating the split.

| Rollout / training | Six-layer route match | Mean output L1 gap | Rollout mean L1 error vs exact |
|---|---:|---:|---:|
| One limb / one limb | 100/100 | 0 | 141061/3200 |
| Two limbs / one limb | 0/100 | 70509/1600 | 43/3200 |
| Two limbs / two limbs | 100/100 | 0 | 43/3200 |

A match requires agreement at every layer. Half the 100 inputs agree at
depth one. None agree from depth two through eight, and mean divergence
strictly increases over the sweep.

## Scope

[MoEResQ, arXiv:2611.04376](https://arxiv.org/abs/2611.04376) motivated
the question. The construction, implementation and proofs are independent.
For NVFP4/FP4 MoE RL, test identical residual limbs and routing logic on both
paths and measure route agreement alongside error. These rational grids
model the mechanism without simulating hardware or measuring RL rewards.

## Proofs

Lean 4.36.0 uses only Init. The 93 theorems include the underlying arithmetic.

- `Arithmetic` proves signed arithmetic from natural differences. Exact
  rationals use integer numerators after clearing a common positive denominator
  D for the finite values in a comparison. Products use D². No rounding
  enters the universal inequalities.
- `QuantGap` proves coordinatewise cancellation, the reverse triangle
  bound, residual identities and the finite-dimensional L1 output bound.
- `RouterCliff` treats the chosen k-set as a predicate. The strict half-margin
  bound suffices for separation. A relative score change exceeding the old
  gap reverses that pair. A pair inside the same group need not change
  membership. A separate two-expert gate violates every integer Lipschitz
  bound at inputs ±1/D with D = 2K + 1.
- `ReversalCert` computes the ensemble in units of 1/64, omitting the
  invariant fourth coordinate 1. Divide summed errors by 6400. Histories
  are stored newest first.

The original JSON records a standalone Python run. Its `lean_seams` field
describes that run. The `iff_name` label does not imply necessity of the
half-margin test. The advantage and importance fields encode route mismatch
and agreement proxies only.

## Reproduce

The verifier recomputes 2,619 checks using integers and fractions and compares
the serialized bytes with the checked-in certificate. CI runs the first block.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
for flags in "-I -B" "-I -O -B" "-I -B -W error"; do
  python3 $flags verify_moe_router_flip.py --json | cmp - MOE_ROUTER_FLIP_CERT.json
done
```

```bash
cd lean
lake build
lake env lean AxiomAudit.lean
lake env leanchecker --fresh RouterFlip
```
