# When does rounding a training step help?

Put the optimum a quarter of a tick from zero. At a step of $1/4$, rounding to nearest leaves a process started at one with squared error $9/16$. Stochastic rounding brings the stationary error down to $3/16$. Start at zero instead and the nearest write keeps an error of just $1/16$. I can reverse the comparison without changing the step, the grid or the objective.

What happens when the next operation uses the rounded value as a matrix multiplier or a divisor? On 24 paired synthetic draws across four condition numbers the FP4 quintic crossed its escape boundary 67 times in 96 unit-norm runs. Checking each product prevented all 67 crossings. On every orthogonal control it also made the final orthogonality error worse. In the second moment experiment, storing $2^{-12}$ as zero in a unit block amplified the adaptive step by exactly 1,562,501 at an offset of $10^{-8}$. Scaled FP8 preserved that entry and lost a smaller one.

[The analysis](ANALYSIS.md) derives the two different crossover questions, isolates the Muon quintic root and gives conditions under which a single norm cap suffices. [The plan](PLAN.md) fixes the test comparisons. **N0** denotes definitions and standard identities. **N1** denotes conditional hand proofs, counterexamples and finite synthetic measurements. No novelty, independent review or performance claim on trained systems is implied. CPU only, no trained weights (`WEIGHTS=0`).

## Replay

Run from this directory with Bash, standard shell utilities and Python 3.11 or later. The recorded floating-point run used Python 3.14.8.

```sh
bash replay.sh
```

The [replay](replay.sh) verifies [hashes](SHA256SUMS), runs each program isolated, optimised and with warnings treated as errors, and requires eleven deliberately changed calculations to fail under optimisation. Default runs compare bytes without rewriting the results.

* [oracle.py](oracle.py) obtains the [rational certificate](certificate.json) from closed forms and explicit rounded cells. [verify.py](verify.py) constructs transition probabilities, checks the polynomial intervals and applies the rounded products directly.
* [ablation.py](ablation.py) reconstructs [7,488 seed rows](ablation.csv) and [their aggregate](summary.json). The test uses binary64 arithmetic with specified rounding sites. Last digits can depend on the numerical runtime.
* `python3 -I -B oracle.py --emit` prints the certificate. `python3 -I -B ablation.py --write` replaces both experiment outputs.

## Reading the data

The seed, experiment and case precede the following fields in the CSV. Unused trailing cells are blank. Stored measurements have nine significant digits. Comparisons use the original values.

| experiment | case | fields in order |
|---|---|---|
| descent | starting magnitude / step | signed target, RTN MSE, SR MSE, SR mean error, stationary SR MSE |
| matrix | map / initial norm design / condition / format | arm, first crossing step or zero, extra halvings, first accepted Gram nonpositive determinant flag, last minimum singular value, last Frobenius defect |
| adam | spectrum / storage | positive writes lost, maximum immediate gain, exit step or zero, last quadratic loss |

The summary gives wins, ties and losses in that order, with lower errors winning. Crossings are ordered raw, once, guard. Each matrix arm lists crossings, total halvings, nonpositive determinant count and the means of minimum singular value and defect over survivors. The two interventions append rescues, new crossings and paired defect comparisons against raw on joint survivors. Empty means are null. AdamW comparisons also require both trajectories to complete.

In the certificate each descent row gives step, start, RTN squared error, stationary masses at minus one, zero and one, SR MSE and both bounds in RTN then SR order. Each crossing row gives the input pair, stored upper triangle, squared norms of input, exact and rounded outputs, then squared distance between outputs. Denominator rows give the original value, format, stored value and gain. The one irrational gain is null and its expression appears in the analysis.
