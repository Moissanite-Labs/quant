# How many bit allocations survive the recovery and memory constraints?

Take two integer values observed through their sum and difference. Asking for
six recoverable low bits already costs seven bits of observation per component.
Charge that extra bit to each affected block and the question becomes how to
spend the remaining memory. A cache has a related constraint. Its last
fractional request may look affordable right up to the point of allocating
the actual pages.

[Proofs](PROOFS.md) gives the count after subtracting the mandatory widths,
the sharp rounding and loss bounds, the exact admission boundary and a
counterexample to inferring forward overflow from Smith factors alone.
[Protocol](PROTOCOL.md) describes the 20 fixed evaluation seeds. These are
synthetic CPU experiments. No trained weights, traffic logs or device timings
enter the measurements.

## Layer precision

Each of 32 layers represents $w_i$ equal groups of weights, with $w_i$ four
times a uniform integer from 12 through 20. In the Hessian proxy,
$h_i$ is uniform on 0 through 4 plus a ramp from 4 at either endpoint to 0
four layers in, plus 5 independently with probability 1/16. The diagonal
sensitivity per weight is $2^{h_i}$. The integer loss in the table is
$4^8\sum_i w_i2^{h_i}4^{-b_i}$. These parameters model heterogeneous sizes
and sensitive outliers. They have no empirical calibration.

The continuous solution spends the full budget. Round to the nearest member
of $\{2,3,4,8\}$ with ties up, or to the largest member below or equal to the
solution. The dynamic programme (DP) optimises over this exact menu. Uniform
takes the largest common affordable level. Random starts at 2 and repeatedly
chooses uniformly among affordable next upgrades. Each budget pools 20 plans.
Waste and excess are separate sums of positive parts in group-bits.

| Bits per weight | Nearest over budget | Nearest waste | Nearest excess | DP waste | DP loss | Uniform loss | Random loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.25 | 9/20 | 1,131 | 618 | 153 | 1,718,763,520 | 7,217,594,368 | 6,286,468,480 |
| 2.50 | 7/20 | 2,064 | 762 | 154 | 1,016,836,096 | 7,217,594,368 | 5,144,108,692 |
| 3.00 | 3/20 | 6,104 | 572 | 112 | 478,259,200 | 1,804,398,592 | 4,112,421,592 |
| 4.00 | 3/20 | 8,504 | 404 | 52 | 132,980,224 | 451,099,648 | 1,888,171,444 |

The four feasible methods had zero violations in 80 plans each. The DP left
471 of 481,139 units unused. Rounding down left 63,695 unused and gave
5,355,102,208 loss. Nearest rounding overflowed in 22 cases, by 2,356 units
in total. Its raw loss in the certificate includes those invalid plans.
Uniform wastes a large fraction of the two lowest budgets, which helps
explain its disadvantage.

The integer optimum cost 3,346,839,040 against continuous loss in
[2,873,289,669, 2,873,291,306]. The pooled ratio lies between 1.164810 and
1.164811. This is the observed price of restricting the precision menu for
this objective. A count of feasible vectors alone cannot predict it.

## Prefill and decode handoff

Each of 1,280 independent windows has 24 arrivals and a common horizon drawn
uniformly from 8 to 256 ticks. Each prompt is uniform from 32 to an upper limit
chosen uniformly from 512, 2,048 and 4,096. Growth is 1 through 4 tokens per
tick and a page of 16 tokens costs 1, 2 or 4 base pages, uniformly chosen.
The pool holds 1,600 base pages. Reservations cover peak demand through the
horizon. A violation means the plan needs extra capacity or eviction before
completion. No actual eviction is executed.

| Plan | Overflow windows | Requests proposed | Reserved utilisation on feasible windows |
|---|---:|---:|---:|
| Fractional page cost optimum, nearest whole request | 634 | 20,558 | 996,967 / 1,033,600 |
| Unpaged optimum rounded down, then paged | 88 | 20,012 | 1,781,487 / 1,907,200 |
| Fractional page cost optimum rounded down | 0 | 19,924 | 1,904,924 / 2,048,000 |
| Maximum count then maximum page use | 0 | 19,924 | 2,039,218 / 2,048,000 |
| Random order, skip requests that do not fit | 0 | 12,769 | 2,026,054 / 2,048,000 |

Rounding down the page-aware solution already achieves maximum count. The
second optimisation changes **which** requests fit. It raises reserved
utilisation from 93.01% to 99.57%. Useful token occupancy after discounting
padding is 32,337,148 / 32,768,000 for the latter plan. Its 8,782 unused pages
amount to 8,782 / 204,897 of the summed bounds from the cheapest omitted
request. No window attains equality for this plan, six do for rounding down.
A two-request witness in the verifier attains the bound. A scheduler preserving
space for future arrivals could prefer the cheaper prefix. These windows
measure neither throughput nor fairness.

## Modular recovery

For each seed and each $f$ from 0 to 6, two signed value vectors are mixed
with fixed attention weights $(q,16-q)/16$. The integer numerators pass
through two integral shears around $\operatorname{diag}(1,2^f)$, then reduce
modulo $2^L$. The solver lifts all compatible residue pairs bit by bit without
the Smith basis. Targets run from 3 to 8. Each method spends 7,140 width
units across 840 solves, with two observed components per solve.

| Width assignment | Target met | Total missing low bits | Exact predictions of common bits |
|---|---:|---:|---:|
| Target plus local Smith order | 840 | 0 | 840 |
| Same increments shuffled across heads | 468 | 940 | 840 |
| Target plus 3 throughout | 480 | 720 | 840 |

All 140 matched within-head fits of negative log base two of the 2-adic
fibre diameter against width give slope 1 and $R^2=1$. That follows from
the congruence law in this range and checks its implementation. The input
generator is bounded, but the decoder receives no such prior. The result
says how many low bits all solutions share. It does not measure attention
accuracy or floating-point accumulation error.

## Replay

Use Python 3.14 and the standard library from this directory. Each run prints
the complete [certificate](CERT.json), including individual seed records and
the digest of the verifier. The manifest binds the report and both scripts.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
python3 -I -B verify_budget.py | cmp - CERT.json
python3 -I -O -B verify_budget.py | cmp - CERT.json
python3 -I -B -W error verify_budget.py | cmp - CERT.json
python3 -I -B test_mutations.py
```

A depth-first lattice walk checks the generating function and clipped volumes
on 630 cuts each with and without caps and direct enumeration checks 120 menu
instances. Determinantal divisors and exhaustive modular kernels check 3,000
matrices. There are 375 range checks, 450 linear readouts, 100 combined width
counts, 64 small brute-force instances for each optimiser and 19 invalid
claims or inputs. Twelve separate source mutations must each fail for the
expected reason under optimisation. The proofs are mathematical arguments
with executable finite checks.
