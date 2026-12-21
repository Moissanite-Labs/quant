# What does a cheaper draft cost the verifier?

A two-bit draft can put every proposed token on the wrong side of a margin of $2/7$. The verifier still gives the right answer. It spends $11/10$ of a target pass per emitted token doing so. In a different example the three-bit draft gets fewer tokens accepted than the eight-bit draft and wins at the same optimal lookahead of four.

The [derivations and counterexamples](ANALYSIS.md) work out where each comparison changes sign and what can be guaranteed before reserving cache pages. Across 184 synthetic windows the integer allocation emitted 22.30% more expected tokens than the best fitting uniform lookahead, with zero overflows. Charging fractional pages overflowed 97 times and rounding to the nearest page overflowed 137 times.

**N0** covers the coupling identity, exponential tilt bound and constant conditional acceptance calculation. **N1** covers the scoped hand arguments, rational witnesses, admission problem and paired synthetic tests. These labels describe the evidence here. No trained weights, serving traces or measured latencies enter the results.

## Two distinctions that affect the experiment

The sharp TV ceiling under a centred logit error of size $\varepsilon$ is $\tanh(\varepsilon/(2\tau))$. For $e^{\varepsilon/\tau}=3$ the two-point target $(1/4,3/4)$ attains $1/2$. A balanced target reaches only $2/5$.

The zero-temperature limit keeps the overlap of the uniform laws on the maximiser sets. On unique winners this is exactly the indicator of preserving the winner. The globally scaled INT2 head tied for first on 357 of the 768 axis-aligned contexts. Counting only deterministic first-index flips gives 446 errors. Accounting for all the tied maxima gives acceptance $243163/559360$.

## Held-out contexts

Each seed supplies a new 24-row synthetic output head, its two matched controls and 32 independent standard normal contexts of dimension eight. The unquantised head supplies the target logits. The only draft change is rounding the head before the dot product. [The plan](PLAN.md) fixes the draws and primary costs.

* Multiply normal coordinates by $(8,4,2,2,1,1,1,1)$ and the cyclic row gain divided by 24. Shuffle entries separately within each row for one control. For the other, draw an independent normal direction and rescale it to that row's norm. This separates a shared dominant axis from coordinate concentration and from row length.
* Raw uses one peak across the head. Row uses a separate peak per row. FWHT applies the normalised fast Walsh–Hadamard transform and PCA uses all eigenvectors of the centred head scatter. Both round per row and transform the context with the same orthogonal matrix. Centring is used only to estimate the axes. Test contexts never fit the basis. Each unrounded transform must preserve logits within $10^{-10}$.
* A peak $L$ sets symmetric signed integer spacing $L/(2^{b-1}-1)$. INT2 therefore uses three levels. FP4 E2M1 uses magnitudes $(0,1/2,1,3/2,2,3,4,6)$ times $L/6$. Round to nearest with even ties.
* For positive temperatures evaluate softmax in binary64. Round each cumulative probability to the nearest of $10^{10}$ ticks and difference successive entries. The overlap is exact for these grid laws. In exact real arithmetic gridding changes each atom by at most one tick, hence overlap by at most 24 ticks. This bound excludes floating-point evaluation error. At $0^+$ compare maximisers directly. [The observations](ablation.csv) give the greedy overlap sum and the three tick sums for every seed. Divide by 32 and, for positive temperatures, by the tick count to recover a seed mean.

### Axis-aligned heads

Each temperature cell gives **acceptance / best positive lookahead / speed**. Flips count first-index changes out of 768. The price per proposal is $1/6$ of a target call for INT2, $1/4$ for INT3 and $1/3$ for either four-bit format. Lookahead is capped at eight. The same price applies across transforms, so these comparisons isolate the effect of changing acceptance. Speed uses pooled acceptance as a constant conditional rate. Real prefixes can have different survival probabilities and transforms can cost time.

| Format | Scaling or basis | Flips | $0^+$ | 0.25 | 0.7 | 1.0 |
|---|---|---:|---|---|---|---|
| INT2 | raw | 446 | 0.4347 / 1 / 1.230 | 0.5077 / 2 / 1.324 | 0.6725 / 3 / 1.619 | 0.7485 / 4 / 1.825 |
| INT2 | row | 295 | 0.6159 / 2 / 1.496 | 0.6553 / 3 / 1.577 | 0.8062 / 5 / 2.042 | 0.8613 / 6 / 2.337 |
| INT2 | FWHT | 276 | 0.6406 / 3 / 1.543 | 0.6733 / 3 / 1.621 | 0.7848 / 4 / 1.958 | 0.8373 / 5 / 2.197 |
| INT2 | PCA | 285 | 0.6289 / 2 / 1.518 | 0.6870 / 3 / 1.655 | 0.8246 / 5 / 2.132 | 0.8730 / 6 / 2.415 |
| INT3 | raw | 269 | 0.6558 / 2 / 1.391 | 0.6828 / 2 / 1.433 | 0.8001 / 3 / 1.687 | 0.8502 / 4 / 1.855 |
| INT3 | row | 144 | 0.8125 / 4 / 1.722 | 0.8206 / 4 / 1.750 | 0.8951 / 5 / 2.058 | 0.9259 / 7 / 2.257 |
| INT3 | FWHT | 124 | 0.8385 / 4 / 1.813 | 0.8621 / 5 / 1.900 | 0.9240 / 7 / 2.242 | 0.9456 / 8 / 2.423 |
| INT3 | PCA | 163 | 0.7878 / 3 / 1.656 | 0.8184 / 4 / 1.743 | 0.9022 / 6 / 2.100 | 0.9309 / 7 / 2.295 |
| INT4 | raw | 148 | 0.8060 / 3 / 1.490 | 0.8247 / 3 / 1.533 | 0.8890 / 4 / 1.717 | 0.9157 / 5 / 1.826 |
| INT4 | row | 83 | 0.8919 / 4 / 1.727 | 0.9058 / 5 / 1.782 | 0.9476 / 7 / 2.003 | 0.9632 / 8 / 2.123 |
| INT4 | FWHT | 44 | 0.9427 / 7 / 1.970 | 0.9404 / 6 / 1.955 | 0.9673 / 8 / 2.157 | 0.9769 / 8 / 2.239 |
| INT4 | PCA | 94 | 0.8776 / 4 / 1.679 | 0.9115 / 5 / 1.807 | 0.9493 / 7 / 2.015 | 0.9646 / 8 / 2.134 |
| FP4 | raw | 136 | 0.8229 / 3 / 1.529 | 0.8676 / 4 / 1.646 | 0.9182 / 5 / 1.837 | 0.9387 / 6 / 1.946 |
| FP4 | row | 55 | 0.9284 / 6 / 1.888 | 0.9370 / 6 / 1.936 | 0.9640 / 8 / 2.129 | 0.9742 / 8 / 2.216 |
| FP4 | FWHT | 76 | 0.9010 / 5 / 1.762 | 0.9078 / 5 / 1.791 | 0.9468 / 7 / 1.998 | 0.9617 / 8 / 2.111 |
| FP4 | PCA | 69 | 0.9102 / 5 / 1.801 | 0.9340 / 6 / 1.919 | 0.9632 / 8 / 2.122 | 0.9740 / 8 / 2.214 |

### What survives the controls?

At 0.7, row scaling beat FWHT on all 24 FP4 seeds and lost on all 24 INT4 seeds in the axis-aligned case. Shuffling preserved most of that split. Isotropic directions weakened both comparisons. Entries below are **row wins / ties / losses** for acceptance by seed at 0.7.

| Head | INT2 | INT3 | INT4 | FP4 |
|---|---:|---:|---:|---:|
| Axis | 16 / 0 / 8 | 0 / 0 / 24 | 0 / 0 / 24 | 24 / 0 / 0 |
| Shuffled | 16 / 0 / 8 | 0 / 0 / 24 | 0 / 0 / 24 | 23 / 0 / 1 |
| Isotropic | 9 / 0 / 15 | 11 / 0 / 13 | 12 / 0 / 12 | 13 / 0 / 11 |

On isotropic INT4, row scaling had 47 greedy flips and FWHT had 54. The axis-aligned comparison was 83 to 44. Even on the same head family the winner can depend on temperature. For axis-aligned INT2, FWHT beats row scaling at $0^+$ and 0.25 and loses at 0.7 and 1.0. These are paired observations with 24 seed units. Contexts, temperatures and formats within a seed share inputs.

No seed fell below one at its best positive length under the planned costs. **Additional sensitivity check.** After seeing that result, I priced each proposal at half a target call. Raw INT2 at $0^+$ then lost on 18 of 24 axis-aligned seeds and its pooled speed fell to 0.956478. The isotropic case fell to 0.983330 and the shuffled case reached 1.014346. Allowing zero lookahead takes the larger of one and the reported optimum.

[The summary](summary.json) includes all 192 comparisons, the exact pooled fractions for the evaluated laws, paired counts, the half-cost check and the optimum without the cap. The latter is an additional calculation. For example at 0.7 the FP4 row optimum on axis-aligned heads moves from eight to nine, improving 2.12883 to 2.13108.

## Replay

Run from this directory with a standard-library Python 3.10 or newer, Bash and the usual checksum and text utilities. The recorded floating-point run used Python 3.14.8. Different maths libraries can change the last digits. The checks compare the recorded bytes and will report any difference.

```sh
bash replay.sh
```

[verify.py](verify.py) rebuilds the [rational certificate](certificate.json). [ablation.py](ablation.py) reconstructs both empirical files. [oracle.py](oracle.py) independently compares every plan with exhaustive search over 75,000 allocations, checks the rational examples and recomputes the empirical summaries from the CSV. It enumerates positive lengths through 96 and bounds every longer score by the infinite numerator divided by the cost at 97. It shares the recorded inputs, so it checks arithmetic and selection without independently generating the synthetic heads.

[The replay](replay.sh) checks [file hashes](SHA256SUMS), runs each program isolated, optimised and with warnings promoted to errors, then requires 14 altered copies to fail at their intended checks under optimisation. All checks are CPU only. No network or downloads are needed.
