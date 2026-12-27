# When does shifting a four-bit grid help?

On 24 blocks with one large outlier, the worst reconstruction error falls from
`35984/3` to `133417621/327680` in squared units. The reduction in **norm** is
`100*(1 - sqrt(400252863/11791237120))` percent, between 81.57% and 81.58%.
The 15% threshold passes on this family. It does not pass on an observed
time series or on a synthetic proxy calibrated to weight magnitudes.

## What is compared

The primary reference is a fixed-offset, 16-level midrise grid spanning
`[-M,M]`, where `M` is the block maximum absolute value. The candidate sends
16 four-bit indices, one peak in the transformed coordinates, a four-bit
shift and a three-bit parent index. The mask is fixed before seeing the data.
For the integer inputs here, `4M` fits in 16 unsigned bits in either frame:
80 bits per baseline block, 87 for the candidate. This is a distortion study,
not a packed format or a claim of equal rate against the primary reference.

Three comparisons separate what those extra bits and the rotation buy:

- At the **same 87 bits**, the uniform grid can use all seven index bits to
  minimize error over scales `gM/128`, `64 <= g <= 191`, including `M`. The
  outlier worst-norm drop against this stronger reference is 80.97--80.98%.
- Against the usual zero-preserving signed grid `jM/7`, `-7 <= j <= 7`, the
  drop is 38.57--38.58%. Zero is not a level of the primary midrise grid.
- Against the same signed Walsh frame with uniform rounding and no shift
  or split, the drop is 19.30--19.31% on the ordered outliers. Scramble the
  coordinates and the **candidate is 21.51--21.52% worse than rotation
  alone**, even though it still beats the unrotated grid. The full gain
  cannot be attributed to ordering or to the tilt.

## Operator

1. Flip signs on indices `{0,1,2,4,8,15}` and apply the Sylvester Walsh
   matrix divided by four. Its inverse applies the transpose in reverse order.
   For a nonzero transformed block `z`, set `v=(15*z/M+15)/2`. An all-zero
   block has a canonical zero packet.
2. Choose the least `k` minimizing collisions of `v-1/2` with the translated
   bin boundaries `k/16 + Z` at distance at most `1/16`. Set `s=k/16` for
   `k<8`, otherwise `s=(k-16)/16`. Translate the digits to `v-s`.
3. On the circle of length 17, exclude any integer cut within `1/4` of any
   translated digit. Among safe cuts choose the least one minimizing the
   sum of squared lifts in `[0,17)`. Use parent `p=min(7,floor(cut/2))`.
   This last mapping is a codec choice, not a consequence of a colouring theorem.
4. The unmodified reconstruction levels, in units of `M/15`, are
   `2i-15+2s`. Keep seven adjacent pairs unchanged. Replace the selected
   pair by the sorted children `7c/8,9c/8` of its midpoint `c`; their mean
   is exactly `c`, including for negative centres. Encode the nearest level
   (first index wins a tie). Only `p`, not the cut or the input, is needed
   to decode. No parameter is selected on the reported errors.

The two grid arguments are distinct. For `mn` digits and the `n` translates
of `(L/4)Z`, a digit lies within `L/(4n)` of at most three translates.
Hence the least collision count is at most `3m`, with equality on three
copies of the 16 residues (`grid_counts` uses 48 consecutive integers).
For a block of length `n`, each digit excludes at most one of the `n+1`
cuts spaced `8L` apart at exclusion radius `2L`. A safe cut therefore exists.
The codec uses `L=4` for the first argument and `L=1/8` for the second, in
digit units.

At a fixed safe cut an outer displacement of at most `L` cannot cross the
seam. The four lifts are `y_i=y_0+i*u`. With signs `(+,-,-,+)`, the
constant and linear terms cancel and `0-1-4+9=4` leaves `4u^2`.
Summing over coordinates, taking the difference of means and multiplying by
`144n^2/L^2` gives `(144n^2/L^2)*(2/9)*sum((3u)^2)`. This is not an
identity about four independently chosen cuts.

## Two frame checks

There are 8,008 supports with six negative signs. Exactly 448 have zero
nontrivial XOR autocorrelations; none have zero nontrivial cyclic
autocorrelations. One implementation counts translated support intersections.
The verifier uses sign vectors, cyclic rotations and the direct Walsh matrix,
checking `W[k]^2 = Walsh(R_xor)[k]` for every support and frequency.

For `B=[[3,0],[4,1]]` a QR witness must be orthonormal, upper triangular
in its second factor, and reconstruct `B`. The good factors give the Gram
polynomial `x^2-26x+9`. On the recorded failing factors, converted from
their binary values rather than rounded display decimals, `QR[1,0]` is
`-11581966087445/8796093022208` rather than `4` and `(Q^T Q)[0,0]` is
`7553200201573/17592186044416` rather than `1`. Three single-defect
witnesses distinguish which checks a permissive implementation skips.

## Distribution matters

Numbers are percentage reductions in L2 norm against the fixed grid;
each entry gives the lower end of an interval of width 0.01 percentage
point. Negative means worse. Worst takes the largest error in each arm
over the **same** 24 blocks, not the best or worst per-block percentage.
Pooled takes the norm of their concatenation. For squared errors `A,U`, the
gate tests `400A <= 289U` without approximating a root.

| Family | Worst | Worst, scrambled | Pooled | Pooled, scrambled |
| --- | ---: | ---: | ---: | ---: |
| One outlier, grouped background | 81.57 | 76.16 | 82.31 | 80.99 |
| Truncated reciprocal tail | 72.36 | 76.22 | 67.60 | 68.74 |
| Matrix-RMS magnitude proxy | -26.61 | -22.93 | -19.69 | -26.40 |
| Observed annual flow differences | -17.53 | 10.06 | 3.38 | 8.75 |

Each family has seeds `11,23,37,53`, six blocks per seed, and one
hash-ranked coordinate permutation per block. Scrambling preserves signs,
magnitudes, peak and both unrotated baseline errors exactly. The RMS proxy
uses cumulative masses `418,835,1658` per 10,000 at `0.05,0.1,0.2` of
matrix RMS, rounded from `small_weights/all` in the first
[published baseline row](../../experiments/hamming-lattices-real-weights-2026-11-24/baselines.jsonl).
Magnitudes are sampled in integer ticks of `1/1024` RMS within each bin,
with the last bin capped at two RMS. Neither that tail nor the ordering is
an observed weight distribution. The observed blocks are contiguous windows
of first differences of the [1871--1970 Nile record](https://github.com/vincentarelbundock/Rdatasets/blob/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/datasets/Nile.csv);
windows may overlap. No checkpoint was opened and no inference was run.

There is also an exact boundary, not fitted to the table. Concatenate any
number of scaled coordinate-0 impulses and scaled copies of the mask sign
vector, with nonnegative scales. On the unit impulse the fixed/candidate
squared errors are `1/15,0`; on the sign vector they are `0,376/225` for
input energy 16. Both encoders are homogeneous under positive scaling.
If `p` is the fraction of input energy on impulses, normalized squared
errors are `p/15` and `(1-p)*376/3600`. The candidate cuts the norm by
at least 15% **if and only if `p >= 1880/2747`** for nonzero inputs in
this family. This is a boundary for these two shapes, not a law about
arbitrary blocks of the same crest factor.

## Replay

From this directory, using only the Python standard library:

```sh
python3 -I -B replay.py
python3 -I -O -B replay.py
python3 -I -B -W error replay.py
```

`corpus.py` regenerates the frozen integer blocks and permutations.
`study.py` emits the packet and five squared errors for every block and
scramble. `verify.py` reads that transcript on stdin and imports no study
code: it reconstructs the codes with integer distances and scores the
residual in the orthogonal frame instead of using the decoder.
`results.json` retains the exact maxima, sums and norm ratios. `mutants.py`
changes executable expressions in memory; crashes do not count as kills.
For the cross-check with [the upstream spectral guard](https://github.com/Moissanite-Labs/siliquant/pull/203),
pass `--upstream` and the guard file at revision `21a68db6` to `replay.py`.

Sources: [shifted grids and lifted energy](https://github.com/Foundation-0/incentre-lattices/pull/135),
[the mass-preserving split](https://github.com/teorth/optimizationproblems/pull/1133),
[order-16 shift conventions](https://github.com/0thernes/barker-hadamard-frontier/blob/1769864985b1bc937e16a57ec9dd3f344b525be8/examples/hadamard16.py)
and [the source QR routine](https://github.com/0thernes/quantum_geometric_tensor/blob/770994aa8ddd858e6bb16eebb25250a7b9f67c96/src/quantum_geometric/core/matrix_qr.c).
The split transfers a mass identity, not a convolution bound on quantization error.
