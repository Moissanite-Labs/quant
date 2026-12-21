# A token can lose its expert without moving

Take two tokens and two experts with one place each. Give the first token scores $(1,1+\epsilon)$ and the second $(5,1)$. They both get what they ask for. Lower a single entry of the router by $2\epsilon$ so the first token now sees $(1,1-\epsilon)$. The second token still has a margin of four. Its expert is full.

Which margin should I have measured to protect the second token? That depends on whether I meant to preserve its choice, its output or its place in the batch.

## Top-$k$ choice and the box radius

**N0.** Let $g=W_gx$, let $S$ be the indices of the $k$ largest scores, $1\le k\le E$, and break ties by smaller index, starting at zero. Fix the input. Allow each weight to move independently by at most $\rho c_{im}$ with $c_{im}\ge0$. Put $s_i=\sum_m |x_m|c_{im}$. All data in the finite calculations are rational.

**N1.** The sharp radius for preserving the *set* is

$$
r=\min_{\substack{i\in S,\ j\notin S\\s_i+s_j>0}}
\frac{g_i-g_j}{s_i+s_j},\qquad \min\varnothing=+\infty.
$$

Every $\rho<r$ is safe. At finite $r$ the closed box is safe exactly when $i<j$ for **every** minimising pair. For $\rho>r$ some admissible perturbation changes the set. For a specified quantiser whose error fits $c$, test $\rho=1$. Failure of the certificate leaves the actual rounding decision open.

To see this, subtract the perturbed scores. The smallest possible difference is $g_i-g_j-\rho(s_i+s_j)$. Take row $i$ in direction $-c_{im}\operatorname{sign}(x_m)$ and row $j$ in the opposite direction with its own widths, both scaled by $\rho$. Each pair can therefore attain its bound. A surviving set must beat every outsider in the tie-broken order. One reversed pair suffices to destroy it, even if some third row also moves across the cut. Pairs with zero denominator never change order, including permanent ties. An initial movable tie gives radius zero. A shared constraint coupling the rows can prevent attainment.

For $x=(2,-1)$ take rows $(2,0),(1,0),(0,-1)$ and widths $(1,0),(0,1),(1/2,1/2)$. With $k=2$ the scores are $(4,2,1)$ and the sensitivities $(2,1,3/2)$. The two cuts are $6/7$ and $2/5$. Interchange the last two rows and their widths. The radius stays at $2/5$ and the closed endpoint changes from safe to unsafe. [The direct check](verify.py) also takes all eight corners for each of 1,458 choices of three scores, three sensitivities in $\{0,1,2\}$ and $k=1,2$, testing below, at and above finite cuts and a finite probe for an infinite cut.

## The output jump at a routing caustic

**N0.** Write $v_e=E_e(x)$ and $Y_S(g)=\sum_{e\in S}p_e^S(g)v_e$ for the continuous branch with its support held fixed. Allow a global gate or normalisation over the selected indices. At an isolated exchange take $S=A\cup\{i\}$ and $T=A\cup\{j\}$, with $g_i^*=g_j^*$ at the cut. Assume the surviving gates have the same limits on the two branches and the exchanged gates have common limit $p_*$, the weight at rank $k$. This holds for uniform weights and for a common continuous positive score transform followed by either normalisation. The argument includes exponential gates over the reals. The rational checks use uniform weights or the transform $1+g$ on positive scores.

**N1.** Insert the two boundary values into the exact difference. For $g^-$ on $S$ and $g^+$ on $T$,

$$
Y_T(g^+)-Y_S(g^-)
=\underbrace{Y_T(g^+)-Y_T(g^*)}_{u}
+p_*(v_j-v_i)
+\underbrace{Y_S(g^*)-Y_S(g^-)}_{w}.
$$

The common terms cancel at the cut. The norm is at least $p_*\|v_j-v_i\|_2-\|u\|_2-\|w\|_2$. As both scores tend to the same boundary point, the norm converges to **exactly** $p_*\|v_j-v_i\|_2$. A positive limiting weight and disagreement are both necessary for a nonzero jump here. The squared jump is rational for rational gates and values. A derivative confined to a branch can vanish even when the jump is large.

The distinction between the limit and a finite step matters. Set $k=2$ and take scores $(3+3t,1+t,1)$ and $(3+3t,1,1+t)$ for $t>0$. Use selected weights proportional to $1+g$ and expert values $(2,1),(3,4),(0,0)$. The distance is $5(2+t)/(6+4t)$, strictly **below** $5/3$ for every positive $t$. Its square tends to $25/9$. An unconditional finite-step lower bound of $5/3$ would be false. With arbitrary support-dependent gates even the limit can fail. For scalar values $(0,1,2)$ the exchanged weights $1/2$ and $1/4$ give the same output $1/2$ on both sides if the remaining mass goes to the common zero.

## Which bits buy a smaller error?

**N0.** One router and one linear bank of $E$ experts with $f=d_{\mathrm{ff}}$ outputs cost

$$
P(b_R,b_E)=\left\lceil Ed(b_R+f b_E)/8\right\rceil
$$

packed bytes before common metadata. A uniform plan has $b_R=b_E=b$. A transfer conserving the bit count has $b_R=b+fh,\ b_E=b-h$. With integer widths a single extra router bit can cost only $1/f$ bit per expert coefficient on average, but a uniform reduction of one full expert bit finances $f$ router bits. Some menus cannot spend that much on the router. Compare feasible byte costs directly if padding, tiled widths or different scales matter.

Use nearest signed levels $a n/m_b$ with $m_b=2^{b-1}-1$, $|n|\le m_b$, fixed range $a>0$ and midpoint ties toward zero. For in-range entries $c=a/(2m_b)$ works. The small examples fix the ranges by contract. They need no side information. The larger experiment stores a peak for each bank in all three joint plans.

**N1.** For a plan $q$, extend the exact and stored gates by zero off their respective sets. Let $\hat v_e$ include expert storage error. Define

$$
R_q=\sum_e(\hat p_e-p_e)v_e,\qquad H_q=\sum_e\hat p_e(\hat v_e-v_e).
$$

For rational gates the following strict comparison is exact over $\mathbb Q$. A router-heavy plan $a$ beats uniform $u$ in squared loss precisely when

$$
\|R_u\|^2-\|R_a\|^2 >
\|H_a\|^2-\|H_u\|^2+2(\langle R_a,H_a\rangle-\langle R_u,H_u\rangle).
$$

Expand $\|R+H\|^2$ to obtain it. Sum the same inequality with nonnegative token weights for a batch comparison. For top one with unit gate, if $a$ is certified stable and $u$ actually switches $i$ to $j$, the test reduces to $\|\hat v_i^a-v_i\|^2<\|\hat v_j^u-v_i\|^2$. A sufficient condition is disagreement larger than the sum of the two error norms. A stable set alone need not freeze a nonuniform gate.

### Smallest choice

With one scalar input $x=1$, two scalar experts, $k=1$, and both ranges one, each of $(4,2),(3,3),(2,4)$ costs twelve bits packed into two bytes. One expert would leave no choice to change.

| Scores | Expert values | Squared errors in that order |
|---|---|---|
| $(1/4,2/5)$ | $(-1,1)$ | $0,\ 4,\ 4$ |
| $(1,-1)$ | $(2/7,1)$ | $4/49,\ 1/441,\ 0$ |

In the first row INT3 rounds both scores to $1/3$ and INT4 separates them. Replicate each expert output five times. Now $(8,2)$ and $(3,3)$ each cost 36 bits, or five bytes, and their losses are zero and twenty. In the second row even INT2 has radius two. The only benefit comes from rounding $2/7$ more accurately.

### The same router can justify either decision

Use scores $(1/4,3/10)$ with router range one and expert range 2,100. Take two output coordinates and $x=1$. The three plans cost 24 bits each. Their radii are $127/20,7/20,1/20$. The stored score pairs are $(32,38)/127$, $(2,2)/7$ and $(0,0)$.

| Values for experts 0 and 1 | $(8,2)$ | $(4,4)$ | $(2,5)$ |
|---|---:|---:|---:|
| $(-2100,-2100),(2100,2100)$ | 0 | 35,280,000 | 35,280,000 |
| $(2100,700),(2100,701)$ | 491,401 | 10,201 | 1 |

The entries are squared Euclidean errors. In the second row expert 1 should return 701 in its second coordinate. The three plans return 0, 600 and 700. Spending the bits on experts almost recovers the answer through the wrong expert.

Put the two rows into separate input columns of one bank and repeat the router column. On the two unit inputs let $p$ be the probability of the first. The plans now cost six bytes each. The router-heavy plan beats uniform iff $35{,}280{,}000p>481{,}200(1-p)$, or $p>401/29801$. This is a pairwise threshold. The expert-heavy plan also beats uniform for $p<1$.

Ties are dispensable. For $x=(1,-1)$ take router rows $(.08,.07),(.06,0)$ with range one. The exact scores are $.01,.06$. INT4 gives $1/7,0$ and INT8 gives $1/127,8/127$. With first expert columns $(-1,-1),(1,1)$, zero second columns and unit expert range, $(8,2)$ and $(4,4)$ give errors zero and eight.

## Service

**N0.** With $B$ tokens use $C=\lceil\alpha Bk/E\rceil$ places per expert. Each selected edge consumes one place. FIFO visits tokens in order and discards a request if that expert is full. Let $n_{te}$ count requests for $e$ strictly before token $t$. An admitted request has $n_{te}<C$, because the first $C$ requests are served.

**N1.** For a retained request previously admitted, let $a$ count earlier additions to that expert and $b$ earlier removals. The request is displaced iff

$$
n_{te}<C\le n_{te}+a-b.
$$

This condition counts arrivals, including requests later discarded. Sum the admitted indicators for a fixed expert to get $\min(C,n_e)$ over the batch. Consequently the number discarded by FIFO is $\sum_e(n_e-C)_+$, at least $(Bk - EC)_+$. Moving one early request between two oversubscribed experts can displace a later token at the destination and admit a different token at the source, with no change in total drops. A retry policy changes the streams and needs its own accounting.

For the opening example take unit input columns, $k=C=1$, $\alpha=1$ and importance $(1,9)$. The two token rows of scores are the transpose of the router. The change is confined to the first input column. With $\epsilon=2^{-n}$, $n=1,\ldots,20$, the later token always loses its place. There is also a direct rounding example. At $n=20$, INT5 with range five rounds $1+\epsilon$ to one, leaves the other entries fixed and routes the first token to expert zero by the tie rule.

### What would it have cost to serve both?

Use nonnegative scores $g_{te}$, positive importance $w_t$ and utility $w_t g_{te}$ per served edge. An omitted edge contributes zero. The reference utility $U$ sums the weighted top $k$ scores without a cap. Regret is $U$ minus the achieved utility, evaluated **on the same post-change scores** for every policy. This objective measures routing preference. It does not estimate the output MSE.

FIFO freezes each requested set. Nearest available scans down the entire ranking until $k$ distinct places have been found or no choice remains. The offline optimisation permits any subset $J$ with $|J|\le k$. For an integer load vector $\ell$ initialise $D_0(0)=0$ and all other states to minus infinity. For every reachable state update

$$
D_{t+1}(\ell+\mathbf1_J)\gets
\max\left(D_{t+1}(\ell+\mathbf1_J), D_t(\ell)+w_t\sum_{e\in J} g_{te}\right)
$$

only when every resulting component is at most $C$. Each feasible schedule has one such last transition. Conversely each transition appends a legal set to a feasible prefix. Induction proves exactness because future feasibility depends only on the load. At termination maximise utility then the number served, and subtract the optimum utility from $U$. The verifier reconstructs the path and checks distinctness, count, loads and utility. There are at most $(C+1)^E$ states per layer and $\sum_{j=0}^k\binom Ej$ transitions per state. This is a small-batch certificate. Requiring exactly $k$ choices would remove the smaller subsets and can render the problem infeasible.

| Post-change instance | FIFO regret | Nearest regret | DP regret | DP groups by token |
|---|---:|---:|---:|---|
| Opening pair with $\epsilon=1/1024$ | 45 | 36 | $1/1024$ | 1, 0 |
| Three tokens, $k=C=1$ | 30 | 93 | 1 | 1, 0, 2 |
| Three tokens, $k=C=2$ | 90 | 90 | 1 | 12, 01, 02 |

The latter two use importance $(1,3,9)$ and the following respective score matrices, in arrival order.

$$
\begin{pmatrix}10&9&0\\10&0&9\\0&0&10\end{pmatrix}
\qquad
\begin{pmatrix}8&9&7\\8&9&0\\10&1&9\end{pmatrix}.
$$

In the first matrix nearest available gives expert zero to the first token. The second takes expert two and the third can only get expert one. Paying three units to accommodate the second token has just cost the third ninety. In the second matrix the first two tokens occupy both places at each of experts zero and one. The last token can only use expert two once. In each matrix reassignment of the first token costs one. Zero regret is impossible because the unique best sets overload expert zero, and integer scores and weights make one optimal. For the opening pair a change away from the preferred sets costs at least $\min(\epsilon,36)=\epsilon$, attained by giving up the first preference of token one.

[The separate oracle](oracle.py) encodes entire assignments as nine-bit words. It scans all feasible words for every binary three-by-three reward matrix with importance $(1,3,9)$. [The certificate](certificate.json) records total regret, total missing requests and a digest of each ordered stream of 512 optimal (utility, served) pairs. The DP regenerates those streams. There are zero cap violations.

| $k$ | $\alpha$ | $C$ | Regret summed over 512 | Missing |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 156 | 0 |
| 2 | 1 | 2 | 90 | 36 |
| 2 | 1/2 | 1 | 1,315 | 1,536 |

The middle row has room for six edges. Suppose the first two tokens both value only experts zero and one, and the last values only expert two. Keeping all five positive edges leaves one spare place at expert two, which the last token already uses. A maximum-utility solution can thus have a missing request even with enough total places. In the bottom row there are only three places for six requests. Every optimum after the count tie-break meets the pigeonhole lower bound there.

## Interpreting the paired experiment

Use the [fixed comparisons](PLAN.md). A seed draws two signed and permuted Walsh frames $A,F$ with $AA^\top=FF^\top=16I$. For either frame $L$ generate $x=L^\top\operatorname{diag}(a)z/256$ with amplitudes $(64,32,24,16,12,11,\ldots,1)$. The 32 calibration innovations are the rows of a Walsh matrix and their negatives. The raw integer scatter before dividing by $256^2$ is $32L^\top\operatorname{diag}(a^2)L$. Its eigenvalues $32\cdot16a_i^2$ are distinct. To recover a direction from scatter $G$, apply $\prod_{\mu\ne\lambda}(G-\mu I)$ to the first coordinate vector and divide by the first entry. Every other eigenspace vanishes and every true direction has a nonzero first coordinate. The program checks every eigenpair and the full Gram matrix. This is exact PCA with a known spectrum and a balanced calibration design. It removes sampling error from the comparison.

Draw fresh independent test innovations uniformly on the integers from $-4$ through $4$ and pair them across both frames. Draw each router row as $F^\top u/128$ in column notation, with independent coordinates uniform on integers from $-12$ through $12$ times a row gain from $(1,1,1,2,2,3)$ in index order. Keep the router fixed for both distributions. The refreshed axes are deliberately aligned with the coordinates in which these coefficients are bounded. This favours the refreshed basis under shift. Each expert gives the router score and a separate linear response generated at gain one. A random derangement moves the two outputs together. The other control signs and permutes each original input independently. Conditional on its length the second moment is $\|x\|^2 I/16$ by sign symmetry and exchangeability. No claim of a uniform spherical law is needed.

The raw and rotated arms each use a single peak. Row scaling uses six. FP4 E2M1 uses magnitudes $0,1/2,1,3/2,2,3,4,6$ scaled to the peak. Use nearest levels and choose the smaller magnitude at equality. The random Walsh map is $HD/4$ with $D$ a random diagonal sign matrix. For each orthogonal map $Q$, $(Qw)^\top(Qx)=w^\top x$. Round only $Qw$. Applying the adjoint to the stored row before scoring is equivalent to transforming each input. The integer implementation omits common positive factors for ranking and keeps row-dependent factors. A second calculation on the first seed transforms inputs explicitly, searches levels directly, fills queues expert by expert and recomputes the three losses with fractions.

Each selected contribution has weight $1/2$. A rejected edge contributes zero. For exact unlimited and FIFO outputs $y,y_C$ and stored counterparts $\hat y,\hat y_C$, the reported losses average the squares of $\hat y-y$, $\hat y_C-y$ and $\hat y_C-y_C$ over tokens and coordinates. The second measures the end-to-end cost including the original bottleneck. The third uses the original FIFO service as the reference. The two errors can interact, so subtracting the first loss from the second need not isolate the cost of drops.

## Why? From a rounding cell to a batch

**Why can the score error vanish while the response error survives?** The sum of the largest $k$ scores is the tropical polynomial $\max_{|S|=k}\sum_{i\in S}g_i$. Inside a cell its gradient is the indicator of the selected set. Two neighbouring affine pieces meet on $g_i=g_j$, generically a codimension-one face where the two active sets differ by an exchange. The continuous piecewise-linear function survives the crossing. Its gradient changes discretely, and the expert bank reads out that change. Coincident experts can erase it.

**Why can a stored code fail to decide which side is correct?** If two routers in one rounding cell realise opposite strict choices, a decoder given only that code and the same input must return the same prediction for both. For target outputs $y_1,y_2$, even the best constant prediction under equal prior mass incurs $\|y_1-y_2\|^2/4$ mean squared Euclidean loss. Complete the square around their midpoint. This is an information loss conditional on that collision. For instance, exchange the two scores in the smallest INT3 example. Both routers store the pair $(1/3,1/3)$ but their targets are opposite signs. The best common prediction is zero and the loss is one.

**Why can protecting every large margin still lose a large-margin token?** The place in a buffer encodes a prefix count. The token's own scores contain no record of who arrived before it. More than $C$ requests for one expert force a choice about which edges to remove or move. The batch example prices this choice.

**Why is an additional router bit so tempting, and when does it buy nothing?** It touches $O(Ed)$ coefficients against $O(Edf)$ in the bank. The marginal cost is set by counts. The benefit depends on which collisions it separates, the disagreements behind them and the places occupied downstream. In the aligned example the transfer that restores the correct choice discards accuracy in a coordinate worth hundreds of units.

BEDROCK_MARKER: YES

### Unlock horizon

A useful next measurement would hold a byte menu fixed and record, for each candidate change of precision, both the correction to its own output and the change to later admissions. On small batches the DP can price the same edge with and without a reserved place. Test whether those measured losses predict the best allocation on fresh arrival orders, then repeat after shuffling the experts. The comparison would separate the value of identifying an expert from the value of reserving a place for it. The current experiment measures FIFO outcomes and certifies small offline optima. It leaves that predictive question open.
