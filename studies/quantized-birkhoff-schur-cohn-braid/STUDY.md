# Quantized Birkhoff mixing braided with exact Schur-Cohn stability

A looped or recurrent layer that mixes its residual stream with a
doubly-stochastic matrix inherits a clean guarantee: every eigenvalue lies
in the closed unit disc, because the rows and columns all sum to one. That
guarantee is exact arithmetic, and quantization is precisely where exactness
goes to die. Rounding each entry independently to a low-bit grid breaks the
row and column sums, the eigenvalue on the constant vector drifts off the
unit circle, and a layer that was contractive on paper can amplify its input
on every pass. This study makes that failure concrete with exact rational
witnesses, certifies stability again with exact integer Schur-Cohn tests,
and then repairs the damage by symmetrization followed by a dyadic
contraction, so that the repaired operator is again certifiably stable with
a margin and certifiably non-expansive over eight passes. Two honest
warnings ride along, because both matter in practice: a spectral radius
inside the unit disc does not by itself stop transient growth in a
non-normal operator, and binary64 checks can misclassify the boundary cases
where the exact test is decisive.

## The witnesses

Every matrix below is stored as integers over the denominator $2^{35}$
(one case uses $2^{36}$ as its source grid). The unquantized matrices are
exactly doubly stochastic, so their spectral radius is exactly $1$ by the
ones eigenvector and by Gershgorin discs contained in the unit disc.
Quantizing entrywise, with ties rounding up, breaks the invariance in two
regimes.

The coarse regime is true INT4 rounding to the grid of sixteenths. In
$2\times 2$, the doubly-stochastic matrix with rows $(17/32, 15/32)$ rounds
to $(9/16, 1/2)$ in each row, because both entries sit exactly on ties, so
the quantized spectral radius becomes $17/16$ and eight passes amplify the
constant vector by $(17/16)^8 \approx 1.62$. The $3\times 3$ circulant case
with first row $(11/32, 11/32, 10/32)$ rounds to $(6/16, 6/16, 5/16)$ with
row sum $17/16$, and the $4\times 4$ circulant case with first row
$(11/32, 11/32, 5/32, 5/32)$ rounds to row sum $9/8$, amplifying by
$(9/8)^8 \approx 2.57$ over eight passes. In each case the ones vector is an
exact eigenvector, the Gershgorin bound equals the row sum because the
matrix is nonnegative, and the exact Schur-Cohn recursion on the
characteristic polynomial independently returns unstable.

The fine regime is dyadic rounding with a single least-significant step.
Here the $2\times 2$, $3\times 3$, and $4\times 4$ families are built so
that every entry in each row is a tie at the rounding grid, and the
quantized spectral radius exceeds one by exactly $k/2^{35}$ with
$k \in \{1, 2, 4\}$ across the battery ($k=1$ from a $2^{36}$ source grid,
$k=2$ in the $2\times 2$ and $3\times 3$ cases, $k=4$ in the $4\times 4$
case). The eight-pass gain of these boundary cases is
$(1 + k/2^{35})^8$, which is below $1.06$; the material eight-pass
amplification belongs to the coarse INT4 regime above, and the fine regime
exists to place the spectral excess below the resolution at which float
checks can be trusted. The exact Schur-Cohn table decides every one of
these cases with integer signs, including the identity matrix, whose margin
is exactly zero and which five natural tamperings would happily misreport
as strictly stable.

## Repair, and the kill gate

The repair is exact symmetrization $S = (H_q + H_q^\top)/2$ followed by
contraction with $\alpha = (1 - 2^{-23})/R$, where $R$ is the exact
Gershgorin row bound of $S$. Symmetrization alone is not enough, and the
battery proves it twice over: for the coarse witnesses the symmetrized
operator still has spectral radius above one, and for the non-normal
witness below symmetrization strictly worsens the radius. After contraction
every repaired operator in the battery passes the exact Schur-Cohn test on
the dilated polynomial $p((1 - 2^{-24})w)$, which certifies
$\rho \le 1 - 2^{-24}$ with no floating-point rounding anywhere, and the
eight-pass ones-vector gain is at most $(1 - 2^{-23})^8 < 1$, hence below
the $1.001$ kill threshold with room to spare. The gate therefore passes:
repaired radius below $1 - 2^{-24}$ and eight-pass gain below $1.001$ on
every case, with the unrepaired coarse cases amplifying by factors of
$1.62$, $1.62$, and $2.57$ respectively.

The non-normal witness is the reason symmetrization (or a Lyapunov matrix
with $P - H^\top P H \succ 0$) cannot be skipped. The triangular operator
with diagonal $1 - 2^{-23}$ and superdiagonal $1/2$ is strictly
Schur-stable with margin to spare, yet its eighth power sends the second
basis vector to a vector of squared norm about $17.0$, a transient gain
above $4$ against a spectral radius below $1 - 2^{-24}$. Symmetrizing it
gives eigenvalues $(1 - 2^{-23}) \pm 1/4$, so the symmetrized operator is
unstable until the contraction is applied; only the combination of both
steps certifies non-expansion.

## Why floats cannot referee the boundary

Two float failures are isolated in both verifiers. The exact root
$1 + 2^{-53}$ rounds to exactly $1.0$ in binary64, so a float Jury sum
returns the boundary value $0$ where the exact sum is negative. And the
exact product $(1 + 2^{-35})(1 - 2^{-35}) = 1 - 2^{-70}$ rounds to $1.0$,
collapsing the float constant term and again returning $0$ where the exact
Jury sum is $-2^{-70}$. The exact integer tests return the correct strict
sign in both cases. Floats appear only inside this demonstration; every
certificate value is an integer or a rational string.

## Three implementations, one verdict

The Python oracle uses only integers and exact fractions, with the
Faddeev-LeVerrier characteristic polynomial and the Schur-Cohn recursion
evaluated on dilated polynomials; it emits a deterministic
`certificate.json` and produces byte-identical output under plain,
optimised, and warning-strict interpreter flags. The C11 verifier shares no
code with it: it carries its own signed big-integer arithmetic, recomputes
the characteristic polynomials and the dilated Schur tests over the
integers, rejects the same ninety tampered claims (sign-flipped margins,
boundary radii dressed as strict stability, false symmetry claims,
inflated denominators, off-by-one excesses), and prints byte-identical
verdict lines. The Lean package proves the algebraic core in pure Init using explicit
integer denominators so every rational lemma holds universally without
unit-denominator degeneracy: the degree-two Jury factorisation
$D^2 - c_0^2 = (D - c_0)(D + c_0)$ and positivity package, the degree-three
determinant factorisation, rational dilation shrinkage for the squared
constant term, the symmetrized quadratic form identity, the Lyapunov
completion and Euclidean non-expansiveness theorem for symmetric $2\times 2$
operators, the squared Gershgorin alternative, concrete witness inequalities
by kernel computation, and universal non-expansiveness of the repaired
$2\times 2$ coarse witness. Every theorem carries an axiom audit; the only
axioms anywhere are propext and Quot.sound, the concrete witnesses depend on
no axioms at all, and a fresh kernel recheck passes.

## Checking

Run `./check.sh` from this directory. It reruns all three Python modes and
compares them byte for byte, builds the C verifier at `-O3` and under
address and undefined-behaviour sanitizers and compares its output against
the Python output, measures the C throughput, rebuilds the Lean package,
and rechecks it with a fresh kernel.
