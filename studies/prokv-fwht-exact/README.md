# Pre-RoPE offset removal and Sylvester–Hadamard mixing

Ahraz Arifuddin

A fixed key offset rotates with position. Over four quarter turns its rotated
copies sum to zero, so subtracting their mean leaves all of their energy in
the keys. Removing the offset before rotation eliminates that contribution
from the quantiser input. A position-dependent correction restores its
contribution to the attention score.

## Exact score

Write $R_t$ for the block rotation, $c$ for the prescribed offset and $H$
for the unnormalised Sylvester matrix of order $d$. The [PRO-KV](https://arxiv.org/abs/2612.19709)
correction combines with the fast Walsh–Hadamard transform (FWHT) as follows.

$$
\langle Hq,H R_t(k-c)\rangle+d\langle R_t^\top q,c\rangle
=d\langle q,R_t k\rangle.
$$

A transformed query can score transformed residuals directly. This avoids an
inverse transform per key. The verifier reconstructs keys as well to measure
key error. The equality concerns exact arithmetic before rounding.

In `lean/ProKvFwhtExact.lean`, `M u v` represents the numerator of a planar
rotation with denominator $N=u^2+v^2$. The determinant, Gram matrix, norm,
composition and transpose identities hold over all integers. Division
requires $N>0$. For a static correction the squared vector error after
clearing denominators is $4v^2N\lVert c\rVert^2$. A quarter turn gives
$2\lVert c\rVert^2$ in normalised coordinates. A particular query can
still be orthogonal to the error.

For residuals summing to zero, `balancedGap` gives a four-position energy
difference of $4\lVert c\rVert^2$ before subtracting the post-rotation mean.
That mean can contain a residual component. With
$m=\frac14\sum_t R_t\delta_t$, `centredGap` gives the post-centred
difference $4\lVert c\rVert^2-4\lVert m\rVert^2$. Identity rotations
make both centring orders agree when the offset is the mean.

The proofs use only Init. A depth-$n$ vector has $2^n$ coordinates, so
depths 1, 2 and 3 give dimensions 2, 4 and 8. The butterfly induction
proves $H^2=dI$, inner-product scaling and Parseval at every depth.
`fused` accepts independent two-coordinate blocks. For nonzero amplitude,
`collapse` proves that a single spike at any coordinate takes the squared
peak-to-RMS ratio from $d$ to 1. A constant input reverses the change.

## Quantisation results

Each row below averages eight deterministic fixtures equally. Dimensions
8 and 16, sequence lengths 16 and 32, and precisions 3 and 4 bits form the
grid. Keys combine a prescribed offset, sparse residual spikes and three
rotation rates. The residuals need not have zero sample mean. Each vector
uses a symmetric grid scaled by its absolute maximum. Ties round towards
positive infinity. Logit errors use eight fixed queries.

| Quantiser input | Key MSE | Logit MSE |
|---|---:|---:|
| Rotated key | 0.175329 | 0.614483 |
| Centred after rotation | 0.177586 | 0.534243 |
| Centred before rotation | 0.061940 | 0.194511 |
| Centred after rotation, then FWHT | 0.165294 | 0.501140 |
| Centred before rotation, then FWHT | 0.025992 | 0.080163 |

Values are rounded to six places. In every fixture, both post/pre MSE
ratios exceed two and the combined method has the smallest error in both
columns. The aggregate ratios are 2.867079 and 2.746594. A ratio of means
weights each individual ratio by its pre-rotation MSE, giving the coarser
three-bit cases more influence.

At dimension 8 and length 16 the fast-only key ratio across both precisions
is exactly $123755207/51653120$, below four. The slow-only three-bit ratio
is about 1.105158. With zero offset, pre-rotation removal reproduces the
raw result. Reversing the correction sign or ignoring position increases
logit error in the three-query control. The comparisons describe these
fixtures only.

## Reproduction

Run `verify_prokv_fwht_exact.py` in isolated mode to regenerate
`PROKV_FWHT_CERT.json` with 1,029 checks. Run `check_witnesses.py` to
compare the certificate fractions against the cleared integers in the
proofs. Each `row` records one denominator, five MSE numerators in table
order and the numerator and denominator of the post/pre ratio.

Build the library in `lean/` with the pinned 4.36.0 toolchain. The kernel
checks the algebra and the comparisons on the supplied integers. Fixture
generation and quantisation remain in the verifier. The constructive
integer lemmas are adapted from the neighbouring
`pcwsc-spectral-firewall-vctrl` study.
