# Low-bit Wilkinson cliffs, margins and tied residuals

The Walsh transform lowered the peak of every one of 320 centred outlier inputs. In FP4 it also changed the number of wrong winners from 35 to 51. The rotation acts on the weight errors as well as on the activation, so the peak alone leaves out half the experiment.

A similar distinction appears in damping. Moving a stored matrix a specified distance inside the positive cone is an exact decision. That still left 56 INT4 pairs of distinct targets at the same stationary state. In this two-dimensional family we can say exactly which ones.

* [Storage, margin and fold proofs](PROOFS.md) derive the thresholds, tie rules and counterexamples.
* [Shared fixed states](SHARED_CELLS.md) gives the follow-up proof and exhaustive finite comparison.
* [Next tests](FUTURE_BACK_UNLOCKS.md) lists what would break the proposed extensions.

## Reproduction

Run in this directory with standard-library Python 3.11 or newer. The [verifier](verify_wilkinson_caustic.py) imports no project code and rebuilds the [certificate](WILKINSON_CAUSTIC_CERT.json) from its definitions, without reading prior results.

```sh
sha256sum -c SHA256SUMS
python3 -I -B verify_wilkinson_caustic.py
sha256sum -c SHA256SUMS
python3 -I -O -B verify_wilkinson_caustic.py
sha256sum -c SHA256SUMS
python3 -I -B -W error verify_wilkinson_caustic.py
sha256sum -c SHA256SUMS
```

The run gives 91,780 checks, including 26,290 before the spectral and paired experiments. It samples 1,397 positive centres, exhausting E2M1, E4M3, E5M2 and the three small integer grids. Each of 15 source mutations must exit with its expected diagnostic in an optimised child interpreter. These include losing subnormals, changing midpoint parity, using the wrong precision, admitting a zero pivot, dropping the Walsh scale, reversing the margin and accepting a noncontractive loop. A failed prediction is recorded separately from a failed verification.

## Paired CPU experiment

Every cell gives a count out of **320**. A pivot failure includes singular stored matrices. The number in parentheses counts only indefinite ones. The tube column counts stored minima at or below the chosen positive radius. A flip means a different winning index, with ties resolved by first index. A merger means both target orbits terminate at the same fixed point.

| Format | Treatment | Pivot failures (indefinite) | Tube or below | Flips | Mergers |
|---|---|---:|---:|---:|---:|
| FP4 E2M1 | Raw | 155 (123) | 320 | 35 | 162 |
| | Matched random diagonal | 6 (5) | 207 | 35 | 17 |
| | Minimum shift | 0 (0) | 0 | 35 | 0 |
| | Walsh only | 165 (139) | 320 | 51 | 105 |
| | Walsh then minimum shift | 0 (0) | 0 | 51 | 0 |
| FP8 E4M3 | Raw | 24 (21) | 221 | 10 | 12 |
| | Matched random diagonal | 0 (0) | 124 | 10 | 0 |
| | Minimum shift | 0 (0) | 0 | 10 | 0 |
| | Walsh only | 12 (10) | 232 | 6 | 0 |
| | Walsh then minimum shift | 0 (0) | 0 | 6 | 0 |
| INT4 | Raw | 238 (67) | 320 | 72 | 243 |
| | Matched random diagonal | 16 (10) | 214 | 72 | 91 |
| | Minimum shift | 0 (0) | 0 | 72 | 56 |
| | Walsh only | 224 (67) | 320 | 79 | 212 |
| | Walsh then minimum shift | 0 (0) | 0 | 79 | 0 |

The unrotated permutation control exactly reproduced the minimum-shift arm on every trial. All observed mergers stayed at the anchor from the first step. None of the benchmark orbits ended in a longer cycle. The separate contraction examples produce two-cycles exactly.

| Head | Rescued by Walsh | Newly wrong | Seeds improved / tied / worse | Certified raw / Walsh |
|---|---:|---:|---|---|
| FP4 | 20 | 36 | 3 / 4 / 13 | 26 / 1 |
| FP8 | 8 | 4 | 5 / 14 / 1 | 283 / 224 |
| INT4 | 41 | 48 | 9 / 2 / 9 | 0 / 0 |

Certification requires every original pairwise margin to exceed the corresponding absolute-error box. There were no false safe decisions. One rotated INT4 head had a top tie. The certificate includes each seed separately. Repeated draws within a seed share the head. These counts are descriptive, with no claim about trained models or statistical superiority.

### What is paired

The [design note](PLAN.md) fixed the comparison before running seeds 12001 through 12020. Each seed supplies 16 trials with the same data for every arm. The two probes are separate. The damping step changes curvature and the loop which uses it. It has no path into the independent linear head.

* **Curvature.** Two identical blocks have eigenvalues $2,2^{-k}$ with $k$ uniform on 0 through 7. Rotate their eigenvectors by the rational unit pair $(u^2-v^2,2uv)/(u^2+v^2)$ for $u$ uniform from 2 to 12 and $v$ uniform from 1 to $u-1$. For Walsh, conjugate the repeated matrix with the order-four orthonormal transform before storage. The resulting two identical blocks have entries $((x+z+2y)/2,(x-z)/2,(x+z-2y)/2)$ in upper-triangle order for original entries $(x,y,z)$.
* **Damping.** Use the least nonnegative multiple of $1/1024$ passing the stored ejection test in each basis. The fixed radii are 1, 1/4 and 1 for FP4, FP8 and INT4, respectively. These are the largest adjacent gaps up to 4, hence bounds on the two-dimensional spectral error for entries confined to that interval in magnitude. The test itself uses the stored matrix even if a value leaves the interval. The control replaces $sI$ with $\mathrm{diag}(2st,2s(1-t))$ per block, $t$ uniform on multiples of $1/1024$ in $[0,1]$. It matches the unrotated trace **before** rounding. Shift budgets are recomputed after rotation. The permutation control swaps block axes and reverses the head channels together with the inputs.
* **Loop.** For stored block $B$ iterate $Q(h-B(h-u)/4)$ from $(1,1)$ towards each of the targets $(1,1)\pm r(1,-1)$, repeated twice. Choose $r$ uniformly from $3/4,1,5/4,3/2$. Rotate start and targets with the matrix. Targets are distinct even when encoded. Before storage each treated matrix has spectrum inside $(0,8)$, checked by two strict pivot tests, so its real iteration converges to the target. After storage traverse the finite state graph to the first repeat, including saturation. A merger here compares two forcings from a common start. Splitting one map's fixed point is tested separately.
* **Head.** Use eight rows of 64 entries each. A triangular draw sums two independent uniform integers in $[-16,16]$. Divide by 64 for weights. For activations, add signed outliers of magnitude 96 through 256 at one or two distinct channels of a triangular vector and subtract its mean. Rescale the whole activation by 64 for integer products. Redraw reference top ties. Apply nearest-even saturation to weights only, with scale $1/4$ in both bases. The state and matrix use unit scale. The head is a synthetic outlier stress test.

## Testing the condition-number prediction

Use 256 blocks per width with top eigenvalue uniform on $M\{11,\ldots,16\}/16$, $M=2^{b-1}-1$. The other eigenvalue is smaller by $\kappa$, cycling through powers of two from 1 to $2^{b+2}$. Multiplication by $2^{14}$ gives exact integer diagonal data with grid step $2^{14}$. Compute in unit-step coordinates, then compare with a random rational orthogonal conjugate of each block at the same scale. Higher reciprocal minimum eigenvalue predicts loss, with half credit for ties. The crossing is the first sampled condition number at which at least half the blocks lose strict positivity.

| Bits | Axis losses / 256 | Conjugate losses / 256 | Changed pairs | Conjugate AUROC | Half crossing, axis / conjugate | Decision |
|---|---:|---:|---:|---:|---|---|
| 2 | 204 | 169 | 35 | 14335/14703 | 2 / 4 | Pass |
| 3 | 127 | 69 | 58 | 2131/2346 | 8 / 16 | Pass |
| 4 | 108 | 50 | 60 | 743/824 | 16 / 64 | Reject |
| 8 | 69 | 19 | 50 | 8395/9006 | 256 / absent through 1024 | Reject |

All axis AUROCs equal one. Both bases must reach AUROC $9/10$ and a half crossing in $[2^{b-1},2^{b+1}]$. Every loss lies within the measured maximum absolute row-sum error bound on the spectral norm. The alignment control still rejects the universal bit-width prediction. The fold examples independently reject predicting discrete switches from a smooth determinant sign change alone.
