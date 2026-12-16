# Quantising a weight the second pass will see again

A row can give **zero error on the first pass** and still be the wrong choice for a tied layer. Here the first calibration vector is $(2,1)$ and the second is $(1,3)$. The first-pass two-bit fit puts the entire first-row error in $(-5,10)/16$, invisible to the first vector. The second vector reads it out as $25/16$.

These are synthetic linear and recurrent stress tests over $\mathbb Q$. The counts describe layout contracts. No checkpoint was loaded. Perplexity, routing frequencies on real prompts and persistent cache costs still need measuring on hardware.

## Reproduce

From this directory on Linux, with Python 3.11+, a C11 compiler with ASan and UBSan, and Lean 4.36.0 including `leanchecker`, run

```sh
python3 -I -B reproduce.py
```

The runner checks the three isolated Python modes against [results.json](results.json). Their common verification record must agree byte for byte with both C builds. It covers the frozen and rollout errors, head counts, invariant rounding cells, mixer margins and a checksum over 4,096 varied inputs. The extended report, including the allocation and switched products, is Python only.

The `-O3` gate times $2^{24}$ cases at a minimum of 20 million per second. One case checks a candidate loss gap, a perturbed four-stream matrix, a residual update with its drift bound and a head index. Compilation, the initial grid search and file I/O sit outside the timer. The `-O1` build runs the parity cases under both sanitisers.

[LoopCertificates.lean](LoopCertificates.lean) imports two parts of `Init`. The runner audits every theorem with `#print axioms` and replays `leanchecker --fresh LoopCertificates`. It rejects any axiom dependency, a Lean process reaching 250 MiB RSS or another child reaching 350 MiB. All build products go into a temporary directory.

## Dual-loop PC-WSC

For a tied weight $W_q=W+E$, let $H_t$ be the empirical mean of $xx^\top$ on pass $t$. With positive gains and $a\ge0$, linearity of the trace gives

$$
\sum_t \gamma_t \operatorname{tr}(E H_t E^\top) + a\lVert E\rVert_F^2
= \operatorname{tr}(E H E^\top), \qquad H=\sum_t\gamma_t H_t+a I.
$$

With two passes this is $H_0+\gamma H_1+a I$ for $\gamma_0=1$. Each row contributes independently on a product grid. At a candidate error $e$, the change for a legal displacement $d$ is $2e^\top H d+d^\top H d$. Non-negativity for every such $d$ is necessary and sufficient for a global minimum. Lean clears denominators and proves this criterion for signed forms, then checks the finite grids. [calibration.py](calibration.py) also compares the quadratic with direct sample errors on three unequal batches.

The layout motivating the test has 22 shared layers, 44 cache slots indexed by `22 * loop + layer`, 48 query heads and eight KV heads. Separate caches and inter-loop RMS normalisation can change the second distribution. The test isolates that change with a linear map $W$ whose rows are $(5,6)/16$ and $(0,3)$. Applying it to $(2,1)$ gives $(1,3)$. Both passes have unit gain, $a=1/16$. Signed grids start at $-2$ with steps 1 and $1/2$ for two and three bits. The second row has a fixed scale of three and is exactly representable.

The fit uses frozen full-precision inputs. The rollout feeds the quantised output back through the same quantised matrix. The quadratic certifies the frozen optimum. The rollout tests how much survives the change in inputs.

| Evaluation | Bits | Joint | First pass only | Nearest (RTN) | Reduction vs first / RTN |
|---|---:|---:|---:|---:|---:|
| Frozen | 2 | 305 | 625 | 785 | 51.20% / 61.15% |
| Frozen | 3 | 65 | 225 | 145 | 71.11% / 55.17% |
| Rollout | 2 | 337 | 625 | 785 | 46.08% / 57.07% |
| Rollout | 3 | 65 | 225 | 233 | 71.11% / 72.10% |

Divide each error entry by **1,024** for MSE over two outputs on two passes, excluding the ridge. Each comparison must improve by at least 25%. At two bits the chosen first rows are $(1,0)$, $(0,1)$ and $(0,0)$ respectively. At three bits they are $(0,1/2)$, $(1/2,0)$ and $(1/2,1/2)$.

Repeating the first pass gives the same codes. Repeating an isotropic batch gives the same positive MSE, $61/1024$ and $13/1024$, hence **0%** advantage. For arbitrary identical Grams the ridge must scale with total gain to guarantee an unchanged fit. With row $(3,3)/16$ and input $(1,1/2)$, doubling the data at fixed ridge changes the two-bit choice from $(0,0)$ to $(0,1)$. Doubling the ridge restores $(0,0)$.

## Birkhoff guard for four-stream hyper-connections (mHC)

For a non-negative $4\times4$ mixer with unit row and column sums, both the induced infinity norm and the induced one norm equal one. Squaring each weighted average and summing down the columns gives $\lVert Mx\rVert_2^2\le\lVert x\rVert_2^2$. The constant vector attains equality. The bounds persist under arbitrary switching. Lean proves the signed infinity bound for the matrix, its transpose and products with varying denominators.

[mixing.py](mixing.py) starts with row-scaled doubly stochastic matrices and runs 20 Sinkhorn–Knopp rounds. These examples reach the exact fixed point. A separate input with all entries one except a two in the first cell still has a row excess of about $1.87\times10^{-35}$ after 20 rounds. Binary64 sums to one there.

Signed integer blocks use the maximum divided by 7 or 31 and round positive ties up. Bfloat16 rounds to nearest even. All three defects pass a loose 1% binary64 screen. The tolerance hides them. Each minimum row sum exceeds one, giving an exponential lower bound on the gain of the all-ones vector.

| Mixer | One pass | Four passes | Eight passes |
|---|---:|---:|---:|
| INT4 | 1.00781250 | 1.03161812 | 1.06423595 |
| Bfloat16 | 1.00097656 | 1.00391198 | 1.00783926 |
| INT6 $A$ | 1.00993099 | 1.03389546 | 1.06662790 |
| INT6 $A^\top$ | 1.00993099 | 1.03382214 | 1.06655226 |
| Alternating $A,A^\top$ | 1.00993099 | 1.03392963 | 1.06673723 |
| Projected pair | 1 | 1 | 1 |

These are induced infinity norms. The alternating pair also grows faster asymptotically. For each cycle $C$, take the positive vector $v$ after four passes. The smallest and largest ratios $(Cv)_i/v_i$ bound subsequent growth per cycle by iteration. The pair's lower bound exceeds the square of either single-step upper bound.

For row sums $r$, column sums $c$ and total $s$, the correction
$P_{ij}=M_{ij}-(r_i+c_j-2)/4+(s-4)/16$
sets both margins to one. Its change is orthogonal to every matrix with zero margins, so it uniquely minimises Frobenius distance whenever $P$ is non-negative. The guard rejects a negative result. On INT4 the first circulant row changes from $(301,258,258,215)/1024$ to $(299,256,256,213)/1024$.

For a padded 32-code `Q8_0` block, keep the codes and take the largest binary16 scale bounded by both the stored scale and the reciprocal of the largest row or column sum. On the INT6 source that line contains 487 code units. One step from $1077/524288$ to $1076/524288$ takes the peak from $524499/524288$ to $131003/131072$. Both norms are now at most one. The scale guard allows mass loss. Exact projection preserves mass.

## Store-time feedback for Gated DeltaNet (GDN)

[feedback.py](feedback.py) applies the gated delta update to a state row with
$A_t=\alpha_t(I-\beta_t k_t k_t^\top)$ and $F_t(S)=S A_t+\beta_t v_t k_t^\top$.
If $0\le\beta_t\lVert k_t\rVert^2\le2$ and $0\le\alpha_t\le\bar\alpha<1$, the rank-one factor has spectral norm at most one. From zero initial error, local rounding error bounded by $\delta$ gives naive drift at most $\delta(1-\bar\alpha^t)/(1-\bar\alpha)$. Here $\delta$ bounds the Euclidean norm of a row error. In one six-bit example the limiting drift reaches $65536/65599$ of the infinite geometric bound.

Store $q_t=Q(h_t)$, retain $r_t=h_t-q_t$ and set $h_t=F_t(q_{t-1})+\alpha_t r_{t-1}$. Subtracting the exact recurrence for $S_t$ gives

$$
h_t-S_t=(h_{t-1}-S_{t-1})A_t+
\alpha_t\beta_t(r_{t-1}k_t)k_t^\top .
$$

For pure decay the last term vanishes, so the stored error telescopes to $-r_t$ from an exact start. A write can leave a projected residual. Keeping the residual live inside a fused recurrence adds no persistent cache entry. Across separate calls it must be saved or reconstructed.

Take $D=64,128$, $\alpha=1-1/D$, $k=(1,1)$, $\beta=1/(2D)$ and $v=2(1+\alpha)z$ with $z=47/64$. Equal coordinates follow $s'=bs+(1-b)z$ with $b=\alpha^2$. Signed stores have step $2^{2-\mathrm{bits}}$ and ties go to even. Without clipping, the per-coordinate feedback bound is $\delta[1+(\alpha-b)/(1-b)]$ for half-step $\delta$.

At both four and six bits naive stores stay at zero. Feedback reaches $3/4$ and stays there. Limiting absolute drift falls from **47/64 to 1/64** in all four cases, a 47-fold reduction against a minimum of threefold. At fixed code $q$, the residual moves towards $(1+\alpha)(z-q)$ by convex interpolation. Once both endpoints lie strictly inside the cell it cannot leave. C encloses the exact residual with outward integer bounds and recovers the same entry steps as rational arithmetic, 57, 115, 115 and 231.

Two controls break the conclusion at $D=128$. With feedback gain four, a four-bit store clips at step 54 and the residual's distance above the unstable fixed point quadruples thereafter. At two bits no constant code can hold the limiting residual. The first-layer test switches between zero and one, whereas eight bits hold $47/64$ from step 285.

## Allocating 3.25 bits per weight and swapping 100 attention tensors

[policy.py](policy.py) constructs ten groups of three GDN layers and one QSA layer. Each layer routes to eight of 256 experts. Synthetic token counts rotate across layers. Each of the 10,240 experts gets three 256-weight blocks of rotated ramps, with one width byte and a binary16 step per block. Widths run from two to six bits. Every one-bit upgrade costs 768 bits and the measured reductions in squared error decrease with width. Sorting the frequency-weighted reductions therefore selects a feasible prefix for each expert and maximises the total saving at this budget.

The 911 payloads use **25,757,040 of 25,757,784 bits** for 7,925,472 synthetic weights, or 3.249906 bits per weight. This includes block headers and scales, excluding names and container metadata. The hottest tier gets five or six bits. Decoding the packed bytes gives routed weighted squared error 1,495,007,232 against 3,425,894,400 for uniform three-bit storage and 5,321,849,856 in expectation if the chosen widths are randomly permuted at identical cost.

The 100 replacements cover two tensors per GDN layer and four per QSA layer. All 811 other payloads, including expert slabs, shared experts, four rank-256 connection branches, PLE and MTP fixtures, retain their bytes and SHA-256 digests. Shapes and auxiliary roles are synthetic. The swap rejects incomplete or extra keys and incompatible precision. Hyper-connections and the first GDN layer retain `Q8_0`.

With 32 value heads and 16 key heads, `vh % 16` pairs every head correctly. Contiguous `vh // 2` agrees only at 0 and 31. Two value heads deliberately share each key. The pair `(vh % 16, vh // 16)` uniquely recovers the value head.
