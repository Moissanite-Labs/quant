# 600-cell quaternionic codebook

This study packages the binary icosahedral group `2I` — the 120 vertices of the 600-cell — as an exact four-dimensional spherical quantisation codebook. Coordinates are never rounded during certification: every component is stored as integers `(a,b)` meaning `(a+b√5)/4`, and every inner product, sign test, spectrum count, moment and Voronoi tie is checked in that exact ring.

The construction is paired with the rational Walsh–Hadamard rotation `H4 = M4/2`, where `M4` is the usual sign matrix with `M4ᵀM4 = 4I`. A byte-aligned dual-shell variant has `2×120+16 = 256` nearest-neighbour states, exactly `2.000` bits per weight in four-weight blocks before the shared block scale.

## Exact geometric findings

- `120` vertices, closed under antipodes, all with exact unit norm.
- Per-vertex inner-product census `1,12,20,12,30,12,20,12,1` over `1, +φ/2, +1/2, +φ⁻¹/2, 0, -φ⁻¹/2, -1/2, -φ/2, -1`.
- Exact even zonal moments through degree ten: `1, 1/4, 1/8, 5/64, 7/128, 21/512`; hence the point set passes every mixed spherical moment through degree eleven.
- The first failure is the degree-twelve zonal moment: the codebook gives `133/4096`, while the sphere gives `132/4096`.
- A rational vector `(9,-9,9,1)` is an exact three-way Voronoi tie in the lexicographically sorted table. Binary64 evaluation splits that tie by about one ulp; the exact integer sign test instead reports the complete tie set `{36,87,112}`.

One correction is important. The squared cosine `(5+√5)/8` — whose square root is approximately `0.9510565` — is the exact squared cosine at the midpoint of a 600-cell edge. It is not the tetrahedral-hole covering value. For every one of the 600 tetrahedral cells, exact addition gives the same squared covering cosine and exact empty-cap comparison rejects every fifth vertex; the resulting value is

```text
cos² θcov = (7+3√5)/16 ≈ 0.8567627458,
cos θcov ≈ 0.9256147934,
θcov ≈ 22.2387561°.
```

This remains strictly better than the `D4` 24-cell's `45°`, but the smaller `18°` figure belongs to the edge bisector rather than to the worst-case Voronoi hole.

## Quantisation ablation

The deterministic stdlib-only harness uses no model weights. It compares the exact `2I` shell, dual-shell `2I`, `D4`, `2O`, a uniform four-dimensional `int2` hypercube and ten matched-cardinality random 120-point books over Gaussian, correlated and heavy-tailed synthetic blocks, with and without `H4`.

The results are deliberately not uniformly favourable. On the Gaussian null the scalar hypercube has lower mean-squared error than the single-shell spherical books, although `2I` beats `D4`, `2O` and the random matched nulls. The byte-aligned second shell consistently reduces `2I` mean-squared error; its largest win is on heavy-tailed blocks, where radial mismatch otherwise dominates. Hadamard rotation leaves the exact shell geometry intact and greatly improves the scalar hypercube on heavy-tailed blocks, but it is not a free win on isotropic or correlated nulls. The `2/3` radial ratio used here is a fixed exact calibration choice, not a universal optimum across input laws.

## Verification

```sh
./check.sh
```

The script performs three isolated Python modes, strict `-std=c11 -pedantic -Wall -Wextra -Werror` builds at `-O3` and under ASan/UBSan, byte comparison of the canonical Python and C JSON, a nearest-neighbour throughput benchmark, the pure-`Init` Lean build and a fresh `leanchecker` replay. The adversarial suite mutates unit norms, duplicates, antipodes, spectrum counts, Voronoi winners and Hadamard orthogonality; all 72 mutants are rejected.

The proof file deliberately uses only `Init.Data.Int.Basic`. It kernel-checks the exact quadratic-ring arithmetic, representative orbit norms and inner products, exact 120-vertex orbit sums for every even zonal moment through degree twelve, Walsh orthogonality, finite Parseval witnesses, the exact Voronoi tie, an explicit regular tetrahedral cell attaining `(7+3√5)/16`, the edge-midpoint `(5+√5)/8` identity and the strict ordering `(5+√5)/8 > (7+3√5)/16 > 1/2`. The finite Parseval witnesses are labelled as such rather than overstated as a symbolic ring proof.
