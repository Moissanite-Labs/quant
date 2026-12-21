# Vandermonde curvature compensation

For distinct slopes, the only signed weights with unit sum and zero linear drift are
$(\alpha_2,-\alpha_1)/(\alpha_2-\alpha_1)$. Their quadratic drift is

$$
Q = -\frac{\alpha_1\beta_2-\alpha_2\beta_1}{\alpha_2-\alpha_1}.
$$

For three channels, let $M$ have rows $(1,1,1)$, $\alpha$ and $\beta$.
The cofactors $v=\alpha\times\beta$ sum to $D=\det M$.
If $D\ne0$, the Cramer weights $v/D$ give $Mc=(1,0,0)^T$ exactly.

**Rank loss.** A line $n\beta=m\alpha+k$ with $k\ne0$ excludes the target.
This covers the duplicate points $(1,2),(1,2),(3,5)$. Constant slope 2 also
precludes cancellation. Singularity alone does not imply inconsistency.
For $\alpha=(1,2,3)$ and $\beta=2\alpha$, both $(2,-1,0)$ and $(3,0,-1)/2$ work.

**Cubic breakdown.** For rows $(1,1.001,2)$, $(1,1.001,3)$ and $(1,2,4)$,
the weights $(1001,-1000,0)$ give cubic coefficient $C=-999$.
The pair $(2,0,-1)$ has infinity norm 2 and $Q=-1$.
Comparing $|C\delta^3|$ with $|Q\delta^2|$ gives a tie at $|\delta|=1/999$.
The cubic is smaller at half that radius and twice as large at twice the radius.
The comparison uses the indicated leading terms only.

## Exact witnesses

The Harrison gridiron uses slopes $(11,19,29)/10^6$ and curvatures
$(5,4,12)/10^9$. The signed pair $(19,-11)/8$ leaves positive
middle-temperature error $51/8000000000$. The maximum absolute drift
on the seven temperatures from −20 to 40 in steps of 10 is $51/5000000$.
Weights $(112,13,-51)/74$ eliminate both terms at every rational temperature.

For the scalar PC-WSC post-norm model, $H_a=H+aI$ with $a=3/20$ gives
$1/(\lambda+a)<1/\lambda$ for every positive rational eigenvalue.
The damped inverse reaches $20/3$ at zero. The undamped inverse is
undefined there and unbounded along $\lambda=1/q$.

The verifier cycles three channel sets over 13 eigenvalues. Each pair
cancels linear drift and each triple cancels linear and quadratic drift.

| Channel set | Pair quadratic | Triple cubic |
| --- | ---: | ---: |
| 1 | 11/16 | 0 |
| 2 | 23/27 | −4/4617 |
| 3 | 1 | −1/96 |

The cubic magnitude is smaller at steps 1/64, 1/32, 1/16 and 1/8 in each set.
Damping and moment cancellation are separate calculations. These results
give no bound on higher terms or measured model accuracy.

## Reproduction

Lean 4.36.0 imports only `Init.Data.Int.Basic`. Each rational row uses a
shared positive denominator. Weights use a shared nonzero signed denominator.
Clearing denominators gives integer equalities without rounding.
Of 141 theorems, 52 establish arithmetic lemmas and 89 cover the laws and
witnesses. Lean reports no axioms for each. Python uses standard-library
fractions and checks 100 deterministic scrambled draws as a separate control.

Run from the repository root with the matching Lean checker installed.

```sh
flock /tmp/lean_build.lock bash -lc 'cd studies/vandermonde-curvature-compensation/lean && lake build && lake env "$HOME/.local/bin/leanchecker" --fresh VandermondeCurvatureCompensation && lake env lean VerifyAxioms.lean'
cd studies/vandermonde-curvature-compensation
python3 -I -B verify_vandermonde_curvature_transfer.py
python3 -I -O -B verify_vandermonde_curvature_transfer.py
python3 -I -B -W error verify_vandermonde_curvature_transfer.py
sha256sum -c SHA256SUMS
```

Each run regenerates `VANDERMONDE_CURVATURE_CERT.json` with 45 checks,
zero failures and canonical payload SHA-256
`cd1817518d3b6058e8e7cdbe0de79db39a5dad19185db87ca76034474a335df4`.
