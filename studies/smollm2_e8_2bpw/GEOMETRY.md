# What the finite rank costs

[Reproduction](geometry.py) uses all 13,271,040 octets in the right H128 E15 stream and all 32 validation windows. It freezes both stored half-row steps, including FP16 rounding. Every counterfactual sees the same rotated **original** weights and steps. Only the last stage uses the actual packed ranks. This isolates geometry from scale choice. It does not estimate perplexity by adding layer errors.

## Which shells are present?

A rank uses 15 bits. In doubled E8 coordinates all eight integers have common parity and their sum is zero modulo four. The 31,361 accepted vectors comprise zero and **seven** nonzero squared radii, 8, 16, 24, 32, 40, 48 and 64. All shells through 32 are complete. The last three keep only peaks 6, 6 and 8 respectively. The shell at 56 is absent. The complete radius-eight ball has 340,321 vectors, requiring 19 bits for fixed-width ranks.

For each octet divide by its step and find three Euclidean nearest neighbors.

1. Allow the entire lattice. Round separately to the even and odd cosets. A sum violation needs an odd number of two-unit moves. The cheapest repair moves the coordinate with greatest absolute residual once.
2. Impose squared norm at most 64. Enumerate 41 sorted magnitude patterns. Pair sorted magnitudes in the same order to maximize the dot product. For odd coordinates a parity violation needs a sign reversal. The smallest possible penalty pairs the two smallest magnitudes, so this pairing also solves the constrained search.
3. Restrict to the 17 magnitude patterns in E15. This isolates the missing orbits inside the same radius.

A separate check enumerates the entire finite ball by joining two four-coordinate lists. It compares the packed set exactly and checks nearest distances on 32 deterministic probes against exhaustive candidates. Every measured octet must have nondecreasing Euclidean distortion from the unbounded oracle through the stored rank.

## A validation identity

Let $E_i$ be rotated weight error at stage $i$, with $E_{-1}=0$ and $B_i=E_i-E_{i-1}$. For the rotated validation second moment $H$ of teacher inputs, define $C_{ij}=\mathrm{tr}(B_i H B_j^T)$. Sum these matrices over projections. Then the change in teacher output squared error at stage $i$ is exactly

$$
\Delta A_i=C_{ii}+2\sum_{j<i}C_{ij}.
$$

The program checks symmetry and closure against direct decoded error on each of 210 projections in FP64, with relative tolerance $10^{-10}$ and absolute tolerance $10^{-9}$. The input Grams were accumulated in FP32. [Raw results](results/geometry.json) include each layer, each projection family, and totals. The three norm bands group **input** octets by squared length in step units, with upper bounds 32, 64 and infinity. The last increment combines feedback choices and the effect of freezing ranks while refitting scales. It compares the saved codes against fresh nearest rounding at those same final steps.

## The largest error is already inside the lattice cells

| Stage | Weight MSE | Validation MSE | Diagonal contribution | Off-diagonal contribution |
|---|---:|---:|---:|---:|
| Unbounded | 0.00408339 | 2.155070 | 2.205691 | −0.050621 |
| Complete radius 8 | 0.00409493 | 2.183338 | 2.410253 | −0.226915 |
| Nearest E15 | 0.00447715 | 2.729125 | 2.785246 | −0.056121 |
| Stored E15 | 0.00753966 | 0.172232 | 5.072360 | −4.900128 |

Weight MSE divides summed weight errors by 106,168,320. The other columns divide the corresponding summed validation errors by 155,520 output channels. The diagonal is taken **after** the change of basis.

For nearest E15, 91.2052% of weight SSE comes from unbounded Voronoi distortion, 0.2578% from restricting the radius and 8.5370% from missing orbits. Only 40,159 octets (0.303%) exceed radius eight. They contribute 85.72% of the radius increment. Removing that cap alone has little room to help at fixed steps.

The stored ranks increase weight SSE by 68.40% while lowering validation MSE by 93.69% relative to nearest E15. Validation error falls in all 30 layer totals. The last increment obeys

$$
0.172232 \simeq 2.729125 + 2.855499 - 5.412392.
$$

In the joint validation inner product, the correction $B_3$ and the nearest error $E_2$ have cosine −0.969408. Writing $B_3=\alpha E_2+U$ with $U$ orthogonal to $E_2$ gives $\alpha=-0.991598$. Thus $\|E_3\|^2=(1+\alpha)^2\|E_2\|^2+\|U\|^2$. The orthogonal part accounts for **99.888%** of the residual. This is a projection across all matrices together. It leaves room for local decisions about scales and codewords.

Down projections contribute 71.15% of the stored validation SSE. Their inputs have different magnitudes from other layers. Establishing downstream sensitivity requires intervening on the model itself, since the full Gram objective only measures a single projection on unchanged teacher states.
