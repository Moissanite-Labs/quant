# Which side of the KV cache should get the extra bit?

Move from three bits on each side to four on the keys and two on the values. In the outlier experiment with signed Walsh rotation, the number of changed winners fell from 159 to 66 in 864 queries. The mean squared output error more than tripled. The transfer still cost 256 bytes per group page.

There are three questions here. Which token wins? How much does the weighted mean change? Does another page fit? The answers can move independently.

[Derivations and counterexamples](ANALYSIS.md) · [Paired design](PLAN.md) · [Exact results](certificate.json) · [All 180 measured cells](ablation.csv)

N0 marks the starting identities and assumptions. N1 marks consequences proved by hand for the operators below, with exact finite checks. The experiments use synthetic data on a CPU. No weights, hardware benchmarks or deployment estimates are involved.

## The exchange at six bits

**N0.** With clean weights $p$, score errors $h$ and value errors $e$, the first-order error is $\sum_i p_i(v_i-o)h_i+\sum_i p_i e_i$. For independent centred value errors of equal energy, the second term retains the fraction $\sum_i p_i^2$ of one token's error energy. A common value error passes through in full. A top-$k$ set loses strict separation if some outsider gains at least the relevant score gap on an insider. The smooth output can barely move at that boundary.

**N1.** For linearised squared risk $A4^{-u}+B4^{-w}$ with key width $u$ and value width $w$, $(b+r,b-r)$ beats $(b,b)$ exactly when $A>4^r B$ for $r>0$. In a finite two-token family with opposite values of squared norm $M$, opposite likelihood shifts and independent value signs, the exact risk is $M4^{-u}+(1+4^{-u})4^{-w}/2$. The boundary becomes $2M>4^r$. The interaction is constant at fixed total bits in this family. General codecs require the joint finite exchange test in the [analysis](ANALYSIS.md).

| Exact squared loss | (2,4) | (3,3) | (4,2) |
|---|---:|---:|---:|
| Finite family, $M=1$ | 529/8192 | **193/8192** | 289/8192 |
| $M=2$ | 1041/8192 | **321/8192** | **321/8192** |
| $M=4$ | 2065/8192 | 577/8192 | **385/8192** |
| Uniform midrise, equal keys, values $(31,15)/32$ | **1/1024** | 9/1024 | 49/1024 |
| Uniform midrise, keys $(-8,-7)/16$, values $(31,-1)/32$, query $16\log 2$ | 169/9216 | 49/9216 | **25/9216** |

For the last row even the four-bit keys round together. Value error partly cancels the error from equalising the masses. Over the $17^2$ ordered key pairs with numerators from $-8$ to $8$ at the same logarithmic query, the first value pair gives **202 / 87 / 0** unique wins in column order. The second gives **172 / 73 / 44**. The examples illustrate mechanisms. The grid counts carry no population interpretation.

## What changed on held-out queries?

Each cell below gives mean squared error per output coordinate at $(3,3)$ followed by counts of changed winners and changed top-four sets. Divide each count by **864** for its rate. A set change counts once regardless of how many members moved. The clean and stored scores use the same ascending-index tie rule.

| Key distribution | Row peak | Channel peak | Signed Walsh | PCA |
|---|---:|---:|---:|---:|
| Axis outliers | .019184 · 223 · 469 | .015881 · 148 · 458 | **.014777** · 159 · 322 | .020297 · 206 · 469 |
| Dense image | **.014965** · 132 · 347 | .015922 · 176 · 526 | .021063 · 200 · 375 | .020297 · 206 · 469 |
| Dense, stale axes | **.014965** · 132 · 347 | .015922 · 176 · 526 | .021063 · 200 · 375 | .018150 · 178 · 379 |
| Within-channel shuffle | .017621 · 215 · 448 | .016129 · 135 · 465 | **.014616** · 155 · 330 | .019739 · 218 · 463 |
| Isotropic null | .020472 · 172 · 417 | .018017 · 141 · 481 | **.017431** · 113 · 323 | .024912 · 171 · 423 |

For the axis case, signed Walsh beat row scaling on MSE in 20 of 24 seeds at $(3,3)$. Channel scaling changed fewer winners there but lost more top-four sets. At $(2,4)$ row scaling gave .021362 against .035732 for channel scaling and .039957 for Walsh. Spreading outliers helped at some widths and hurt at others.

The dense image keeps every clean score. At $(2,4)$ its fitted PCA frame gave the lowest mean error, .026524, versus .039806 for row scaling, yet changed 364 winners against 268. Reusing the unrotated calibration frame raised that error to .065677 and changed the stored winner relative to fitted PCA on 490 queries. At $(3,3)$ stale PCA actually improved on the fitted frame. The two nulls also retain a Walsh advantage at $(3,3)$, so that advantage alone cannot identify persistent hot channels as its cause.

At five bits, $(2,3)$ beat $(3,2)$ on all 24 axis seeds with row scaling. With signed Walsh on the dense image, $(3,2)$ won 14 of 24. The full nine-pair slice for the axis case with signed Walsh is below. Value width cannot affect a rank computed before the values are read.

| Key bits | MSE at 2 value bits | At 3 | At 4 | Top one / 864 | Top four / 864 |
|---:|---:|---:|---:|---:|---:|
| 2 | .090892 | .048774 | .039957 | 298 | 623 |
| 3 | .054929 | .014777 | .006749 | 159 | 322 |
| 4 | .051214 | .011096 | .003019 | 66 | 163 |

### What was paired?

* Seeds 120001 through 120024 each supply 128 calibration rows and three disjoint test blocks with sixteen key and value rows, twelve queries and width sixteen. Draw coordinates independently. Queries are standard normal. Keys and values use a normal divided by the root sum of squares of three fresh normals. Multiply keys by $(8,4,1,\ldots,1)/2$. Round all draws to multiples of $1/4096$.
* The dense case applies the normalised Walsh transform to queries and keys. The stale arm holds its test data fixed and fits on the original axes. The shuffle permutes tokens within each key column. The isotropic null independently permutes and signs coordinates in each key row, preserving its norm. Recompute the reference softmax separately in each null.
* Use symmetric signed uniform rounding with $2^{b-1}-1$ positive codes, a zero and ties to even. One bit pattern is unused. A zero group stays zero. Scale to each row peak except for the channel arm, which scales each key column over the current block. Value coding always uses row peaks. The signed fast Walsh–Hadamard transform (FWHT) uses one random sign diagonal per seed. PCA uses a centred key covariance and a cyclic Jacobi eigensolver. Apply the frame to uncentred keys and queries. Check the eigenvectors, orthogonality and clean scores.
* The CSV reports full softmax error against unrounded storage, isolated key and value MSE, and the squared Jacobian prediction. The three win columns count strict seed-level MSE wins over row coding, swapped widths and $(3,3)$ within the same case, changing only the named choice. The final column counts winner disagreements with fresh calibration for stale PCA. The 864 queries share 24 independent seed draws. They are descriptive observations, with no independence assumption across queries.

## When does bandwidth change?

One 16-token page per group uses $64+32(u+w)$ bytes including scales. Four FIFO jobs each take two prefill and two decode cycles. The destination has 448 free bytes. Each cut below is **strict**, in bytes per cycle. The deadline is 14 cycles. The stream column asks for mean time below three cycles per completion on identical one-token jobs.

| Bits | Bytes | Slots | Transfer at 128 | Four-job finish at 128 | Deadline cut | Stream cut |
|---|---:|---:|---:|---:|---:|---:|
| (2,4), (3,3), (4,2) | 256 | 1 | 2 | 18 | 256 | 256 |
| (3,2) | 224 | 2 | 7/4 | 47/4 | 448/5 | 224/3 |
| (2,2) | 192 | 2 | 3/2 | 23/2 | 384/5 | 64 |

The within-request time between tokens stays $q^{\rm work}/[(1-\theta)d]$ for fixed decode work on $d$ tokens. Its cut against mixed slowdown $\gamma$ remains $\theta<1-1/\gamma$. The stream cut can move because the reservation itself blocks the next prefill.

### Which plans fit?

The exact programme and exhaustive search agree on all terminal states from 456,976 plans. Each of four requests can be rejected or use one of 25 two-layer layouts. Maximise admissions then minimise the additive distortion proxy. The [certificate](certificate.json) includes all 132 nondominated triples of footprint, count and scaled loss.

| Allocation rule | Overflows / 270 capacities | Used / available on feasible plans |
|---|---:|---:|
| Whole-page integer programme | 0 | 35470/36585 |
| Nearest page charge | 252 | 270/423 |
| Floor page charge | 269 | 270/270 |
| Fluid page charge | 252 | 459/535 |
| Cheapest fractional prefix rounded down | 0 | 27720/36585 |
| Same prefix rounded to nearest | 90 | 22050/27315 |
| Same prefix rounded up | 176 | 16560/20655 |

These are deliberately awkward lengths. Page rounding changes the charge before allocation. Prefix rounding changes the admission after solving the count relaxation with correct charges. Every plan is repriced in whole pages. Floor's apparently perfect utilisation covers just **one** feasible capacity. The units are 32 bytes.

## Replay

From the repository root with Python 3.12 or later, Bash, `sha256sum`, `cmp`, `sed` and `grep`, run

```sh
cd studies/exact_operator_quant/asym_kv_quantization
bash replay.sh
```

The replay checks the manifest, compares each output byte for byte in isolated, optimised and warnings-as-errors runs, then requires eight deliberate edits to fail for the specified reasons. For a single run of either independent program use

```sh
python3 -I -B oracle.py | cmp - certificate.json
python3 -I -B ablation.py | cmp - ablation.csv
```

The oracle uses integers and rational numbers. The ablation uses binary64, stable exponential softmax and working-precision scales, with MSE printed to eight significant digits. Floating results can depend on the arithmetic library. The scale fields in the layout are a space allowance. Their rounding error, frame storage, fitting time and transport overhead are outside this experiment.
