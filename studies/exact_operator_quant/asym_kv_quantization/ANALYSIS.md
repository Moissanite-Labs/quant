# Which bit changes the answer?

The strongest case for protecting the keys is a query whose leading scores almost coincide and whose candidate values point in different directions. Change which token wins and a hard lookup can return an entirely different vector. Now let those values approach one another. The same ordering can change, with exactly the same margin, while the output error tends to zero. What quantity should we actually pay to preserve?

**Scope.** N0 denotes the starting identities and assumptions. N1 denotes deductions within the specified operators, with hand proofs and finite witnesses. These are local scope tags. The synthetic measurements are reported separately. No claim of priority or machine-checked proof is intended.

## 1. Two observations of one score vector

Take one query $q\in\mathbb R^d$, keys $k_i$ and values $v_i\in\mathbb R^m$. Write

$$
s_i=q^\top k_i/\sqrt d,\qquad p_i=e^{s_i}/\sum_j e^{s_j},\qquad
o=\sum_i p_i v_i.
$$

Keep the query exact. At key width $u$ let $h_i=q^\top(\hat k_i-k_i)/\sqrt d$. At value width $w$ write $e_i=\hat v_i-v_i$. Unless stated otherwise the loss is squared Euclidean error per query. Dividing by $m$ gives the coordinate MSE.

**N0. Smooth observation.** Differentiating the quotient gives $J=\operatorname{diag}(p)-pp^\top$, the covariance of a one-hot draw. For $s+th$ put $\mu_t=\sum_i p_i(t)h_i$. Then

$$
p_i'=p_i(h_i-\mu_t),\quad
p_i''=p_i[(h_i-\mu_t)^2-\operatorname{Var}_{p(t)}h],\quad
o'(0)=\sum_i p_i(v_i-o)h_i.
$$

The second identity follows from $\mu_t'=\operatorname{Var}_{p(t)}h$. In particular the finite key error is the derivative plus $\int_0^1(1-t)o''(t)\,dt$ at fixed values. There is no jump in finite-temperature softmax at a tie. At fixed keys the entire value response is $\sum_i p_i e_i$.

**N1. Finite response.** Put $r_i=e^{h_i}$ and $Z=p^\top r$. Normalising the perturbed masses gives $p_i'=p_i r_i/Z$ (here prime denotes the new distribution). Subtract the clean output to obtain

$$
\Delta o_{uw}=F_u+G_w+H_{uw},\quad
F_u=\frac{\sum_i p_i(r_i-1)(v_i-o)}{Z},\quad
G_w=\sum_i p_i e_i,\quad
H_{uw}=\sum_i p_i(r_i/Z-1)e_i.
$$

Thus the isolated finite squared sensitivity ratio is $\|F_u\|^2/\|G_w\|^2$. Its Jacobian counterpart replaces $F_u$ by $L_u=\sum_i p_i(v_i-o)h_i$. Take square roots for amplitude. A zero denominator with nonzero numerator gives infinity. Both zero means the ratio is undefined. For random errors take expectations of the two squared norms before division. Neither ratio determines the joint error by itself.

For arbitrary real logits these are exact closed forms. Rational $p,r,v,e$ make the finite formula rational, and rational $p,h,v,e$ do the same for the tangent. These are different parametrisations. One cannot in general exponentiate rational logits in rational arithmetic. The oracle uses positive masses and likelihood ratios for finite differences and rational directions for derivatives. The floating replay separately forms exponential softmax and checks a centred difference.

**N1. Discrete observation.** For a strict top-$k$ set $S$, the sufficient and necessary condition to retain strict separation is

$$
 h_j-h_i < s_i-s_j\qquad (i\in S,\ j\notin S).
$$

This follows by comparing each included score with each excluded one. Equality loses strictness and may preserve the selected set under a tie rule. A strict reversal of any such pair changes the set. For scores $(1,0)$ a shift $(2,0)$ exceeds the gap in absolute difference and strengthens the winner. For $(5,4,3)$ a shift $(0,-2,0)$ changes the top two while leaving the winner alone. Internal order can be certified by adding the corresponding pair inequalities.

In query space each score is a linear form. The maximum is the support function of the convex hull of the scaled keys. Its regions of unique maximisation are the open vertex cones for distinct exposed keys. Coincident labels require a tie rule. The sum of the largest $k$ scores is the maximum over all size-$k$ subset sums. Its walls follow from the same single exchanges. These polyhedral boundaries explain the tropical rank cliff. Taking softmax temperature down to zero selects the maximiser off the walls, and uniformly splits mass among tied maximisers on them.

Suppose independent coordinate errors obey $|\delta k_{ia}|\le \rho c_{ia}$. The box support in the adverse direction for a pair is $\rho B_{ij}$, where

$$
 B_{ij}=\frac1{\sqrt d}\sum_a |q_a|(c_{ia}+c_{ja}),\qquad
 \rho_*=\min_{i\in S,j\notin S}\frac{s_i-s_j}{B_{ij}}.
$$

A positive gap over zero support means infinity. Below this radius all strict inequalities hold. At a finite minimum choose opposite coordinate signs on that pair to attain equality, and above it obtain a reversal. This proves sharpness for the box. Shared rounding constraints may remove the adverse corner. A common logit shift cancels. With constant widths $c$ the numerator reduces at the cut to $s_{(k)}-s_{(k+1)}$ and the denominator is $2c\|q\|_1/\sqrt d$.

For scores $(5,4,2,0)$, $q/\sqrt d=(1,-1/2,1/2,0)$ and constant within-row widths $(1,1,6,12)$, the first three cut radii are $5/26,1/7,1/18$. The fourth token binds the first cut before the runner-up at $1/4$. The oracle evaluates all 256 sign corners per pair.

## 2. The crossover depends on what is held fixed

**N1. Exact exchange test.** Write $D(u,w)=\mathbb E\|F_u+G_w+H_{uw}\|^2$, allowing a point mass. For $r>0$ with available widths $b\pm r$, moving $r$ bits to keys wins strictly iff

$$
 D(b,b)-D(b+r,b) > D(b+r,b-r)-D(b+r,b).
$$

The middle evaluation cancels. The left is the measured improvement at fixed value precision, the right the price paid for coarsening values **at the new keys**. For a positive price the test is equivalently a gain-to-price ratio above one. Use the signed inequality for either sign or zero. In general $D$ contains the three square terms and twice each pairwise inner product. These cross terms prevent replacing the test by an isolated norm ordering.

A more informative finite boundary holds if, conditional on the key errors and clean data, the value errors are centred, uncorrelated across tokens and each has expected squared norm $C4^{-w}$. Write $P_u=\mathbb E\sum_i (p_i')^2$ and $A_u=\mathbb E\|F_u\|^2$. Expanding conditionally kills the mixed products, so

$$
 D(u,w)=A_u+C4^{-w}P_u,\qquad
 A_b-A_{b+r}> C4^{-b}(4^r P_{b+r}-P_b)
$$

is the necessary and sufficient test, with the inequality applying to the exchange. At clean keys $P=\sum p_i^2$ is the inverse participation ratio. Cauchy gives $P\ge1/n$ and $p_i^2\le p_i$ gives $P\le1$. For finite logits and $n>1$ the upper endpoint is approached. Identical random noise on every token passes through unchanged, even at uniform attention. Correlations and bias need separate terms.

**N1. Sharp tangent threshold.** Assume independent centred logit errors of variance $\alpha_i4^{-u}$, uncorrelated with centred, mutually uncorrelated value errors of energy $\beta_i4^{-w}$. For instance independent key coordinate noise with covariance $4^{-u}\Sigma_i$ gives $\alpha_i=q^\top\Sigma_i q/d$. At fixed clean inputs the linearised squared risk is

$$
 A4^{-u}+B4^{-w},\qquad
 A=\sum_i p_i^2\alpha_i\|v_i-o\|^2,\qquad B=\sum_i p_i^2\beta_i .
$$

Expansion leaves only diagonal terms. The key/value ratio is $(A/B)4^{w-u}$. The gain from adding one key bit divided by the gain from adding one value bit is the same, since each gain takes three quarters of its own term. The new risk minus the symmetric one factors as

$$
 4^{-b}(4^r-1)(B-A/4^r).
$$

Hence **$A>4^r B$ iff the exchange wins**. Equality ties. For contiguous integer widths admitting a one-bit exchange, some key-heavy split wins iff $A>4B$. It can still beat the opposite split when $B<A\le4B$, since the two opposite risks differ by $4^{-b}(4^r-4^{-r})(B-A)$. These results assume the stated variance law. For $p=(2,3,5)/10$, $v=(1,-2,4)$ and unit coefficients the oracle averages independent signs, obtaining $A=1638/625$, $B=19/50$ and $A/B=3276/475$.

**N1. Sharp finite family.** Use two equal clean masses, values $a,-a$, $t=2^{-u}$ and independent fair signs $\sigma,\xi_1,\xi_2$. Multiply the masses by $1+\sigma t,1-\sigma t$. Perturb each value by $2^{-w}\xi_i$ along the first coordinate. This is a specified noise law indexed by bits. The new mean of the clean values is $\sigma t a$ and the new participation ratio is $(1+t^2)/2$. Thus with $M=\|a\|^2$,

$$
 D(u,w)=M4^{-u}+\tfrac12 4^{-w}+\tfrac12 4^{-(u+w)}.
$$

The last term is constant on the bit line, so the necessary and sufficient boundary is **$2M>4^r$** even at finite step. The isolated finite ratio is $2M4^{w-u}$. The tangent with respect to $t$ at zero gives the same key amplitude because the normaliser stays fixed. A tangent with respect to the actual logit vector at finite $t$ instead uses $\operatorname{atanh}(t)$ in place of $t$. The oracle checks all eight signs per width pair, including $a=(1,1)$ at equality for $r=1$.

**N1. Deterministic counterexamples.** The preceding noise need not describe a particular codec. Use the actual uniform midrise map on $[-1,1)$,

$$
 Q_b(x)=-1+2^{-b}(2\lfloor (x+1)2^{b-1}\rfloor+1).
$$

For $d=1,q=1,k_1=k_2=0$ and $v=(31,15)/32$, both rounded keys still coincide. The value errors at widths $2,3,4$ are respectively $-7/32,-3/32,-1/32$ on both tokens. Thus $(2,4)$ strictly beats $(3,3)$ which strictly beats $(4,2)$. One token already suffices for this reversal, by taking just the first value. Two is minimal for competition between tokens.

Conversely take $q=16\log 2$, keys $(-8,-7)/16$ and values $(31,-1)/32$. The clean first mass is $1/3$ after normalisation. Both keys land together at all three widths. Key error raises the output by $1/6$ and coarse value error cancels more of that increase. Squaring gives $(169,49,25)/9216$ in order $(2,4),(3,3),(4,2)$. The isolated finite key-to-value squared ratios are $256/9,256/81,256/441$. This key-heavy win comes entirely from cancellation.

In fact on any cell where both keys merge at all three widths with these values, put $f=1/2-p_1$. Since the two values differ by one, the three losses are exactly $(f-j/32)^2$ for $j=1,3,7$ respectively. Their intersections are midpoints. The value-heavy split beats symmetry iff $f<1/16$, the key-heavy split beats symmetry iff $f>5/32$, and the two extremes tie at $f=1/8$. The witness has $f=1/6$.

The query here is logarithmic, all evaluated probabilities and losses rational. Sweeping both key numerators from $-8$ to $8$ gives the two exact enumerations in the README.

## 3. An eigenbasis can cross a code boundary

An orthogonal change applied to both sides of the dot product leaves clean scores invariant. It can change the location of a row maximum, which sets the grid for every coordinate in that row. PCA diagonalises a calibration covariance. The squared error in the output depends further on the query and the value contrasts.

For a two-dimensional mismatch rotate by the matrix with rows $(1,-t),(t,1)$ divided by $\sqrt{1+t^2}$, $0\le t\le1$. Take $q=(-1,4)$, $k_1=(1,0)$, $k_2=0$. Omit the common positive attention scaling. The clean score difference is always $-1$. For a two-bit signed peak quantiser the second key coordinate of token one rounds from $t$ to $0$ through the even tie and to $1$ above it, in units of the peak. The stored difference is

$$
 \frac{-1-4t+(4-t)\mathbf1_{\{t>1/2\}}}{1+t^2}.
$$

It flips strictly on $(1/2,3/5)$ and ties at $3/5$. Either frame can be the eigenbasis of a positive covariance with distinct eigenvalues by conjugating a diagonal covariance. A smooth change in frame can therefore change the discrete code and the winner twice. This witness specifies a possible mismatch. Its frequency is an empirical question.

## 4. Where a bit can buy time

**N0. Layout and service.** Let $P$ tokens fill a page, $L_i$ include reserved growth and $g_{i\ell}$ count groups at layer $\ell$. For joint byte packing with $m_\ell$ metadata bytes per group page define

$$
 f_\ell(u,w)=m_\ell+\left\lceil P(d_{K\ell}u+d_{V\ell}w)/8\right\rceil,\qquad
 W_i=\lceil L_i/P\rceil\sum_\ell g_{i\ell} f_\ell(u_{i\ell},w_{i\ell}).
$$

Separate planes or alignment require applying the ceilings at their actual boundaries. Here $P=d_K=d_V=16$ and $m=64$ for two arrays of sixteen two-byte scales. Rotations are assumed resident. The wire copies the entire reservation. At bandwidth $B$ bytes per cycle the saving is $(W_i-W_i')/B$ and the transfer speed ratio is $W_i/W_i'$. Exchanging bits at equal dimensions with fixed metadata and total bits saves zero. With one group page, $(3,3)\to(3,2)$ gives $256/224=8/7$ and $(3,3)\to(2,2)$ gives $4/3$. The six-to-five payload ratio alone overstates the first gain.

**N1. Earliest blocking schedule.** Jobs are ready at zero and have fixed order on prefill, wire and decode. Prefill holds its machine until the destination can reserve. Space is occupied from reservation through decode, released before a simultaneous admission. Let $C$ be unpinned bytes, $S_i=\sum_{j\le i}W_j$, $x_i=p_i^{\rm work}/\theta$, $y_i=W_i/B$, $z_i=q_i^{\rm work}/(1-\theta)$ with positive service and $0<\theta<1$. Start all clocks and the prefix sum at zero. Provided $C\ge\max_i W_i$, put

$$
 h_i=\min\{0\le j<i:S_i-S_j\le C\},\qquad
 R_i=\max(R_{i-1}+x_i,D_{h_i}),
$$

$$
 X_i=\max(R_i,X_{i-1})+y_i,\qquad D_i=\max(X_i,D_{i-1})+z_i .
$$

After $j$ earlier completions the prospective occupancy is $S_i-S_j$ because completions form a prefix. Hence waiting for $D_{h_i}$ is necessary and sufficient once prefill finishes. The remaining two equations impose the job and server precedences. Induction gives the earliest feasible schedule. An oversized head cannot run even alone.

At a fixed split each event time expands into the maximum of labels $a+Y/B$ by taking unions at maxima and adding service to each label. Reservation arcs contribute no time but depend on the byte layout. A strict deadline $m$ is possible exactly when every $a<m$ and

$$
 B>B_*=\max_{\rm paths} Y/(m-a).
$$

After recoding, recompute the release indices and labels. The exact change is $B_*'-B_*$. Only when the graph stays fixed and every wire term scales by the same factor does direct rescaling follow without checking the new active paths. With four identical jobs, $C=448$, $x=z=2$ and $m=14$, going from six to five bits changes $B_*$ from $256$ to $448/5$. The single-slot case ends at $2+4(y+2)$. Two slots give $2+y+2+3\max(2,y)$ here. Equality reaches the deadline. These calculations use cycles, with no fixed network latency or codec cost.

**Which token gap?** For $d_i\ge2$ uniform tokens per decode, the adjacent gap within request $i$ is $z_i/d_i$. Against mixed FIFO with effective slowdown $\gamma$ and gap $\gamma q_i^{\rm work}/d_i$, the strict win is exactly $\theta<1-1/\gamma$. Its shift under storage compression is **zero** when decode work is fixed. If instead one specifies $q_i^{\rm work}(W)=c_i+\lambda_i W$ and holds a reference gap $g_i$ fixed, the cut is $1-(c_i+\lambda_i W)/(d_i g_i)$ and shifts by $\lambda_i(W-W')/(d_i g_i)$. For $c_i=1$, $\lambda_i=1/256$, four tokens and a reference gap of one, the cut shifts from $1/2$ at 256 bytes to $17/32$ at 224 bytes. Holding the decode work at two keeps it at $1/2$ for both. This extra read cost needs measurement. A wire speedup alone cannot supply it.

For a stream of identical one-token jobs the mean inter-completion time is a different observable. Put $s=\lfloor C/W\rfloor\ge1$. Then

$$
 H=\lim_{n\to\infty}D_n/n=\max\{x,y,z,(y+z)/s\}.
$$

The three serial chains force their service lower bounds, and $D_i\ge D_{i-s}+y+z$ for $i>s$ gives the fourth. Conversely $R_i\le iH$, $X_i\le iH+y$, $D_i\le iH+y+z$ follow by induction since $sH\ge y+z$. This proves the limit without assuming every individual gap is constant. To beat a gap $g$ require $x,z<g$ and $B>\max(W/g,W/(sg-z))$. At $g=3$ the same page change moves this cut from $256$ to $224/3$. It crosses the two-slot boundary. An actual decoder emitting many tokens per request need not show that change.

## 5. Which reservations fit together?

For fixed choices the admission variables obey $0\le a_i\le1$, $\sum W_i a_i\le C$. With binary admissions and multiple layouts take one option per job including rejection, equivalent to one binary variable per option with a group sum of one. This is simultaneous residency. A schedule may serve more jobs over time.

The stress case uses lengths $(9,21,39,57)$ and two layers with multiplicities one and two. The ordered menus are

* $((2,2),(3,2),(4,2),(3,3),(4,3))$ with $M=4$,
* $((2,2),(2,3),(2,4),(3,3),(3,4))$ with $M=1/4$.

The per-job proxy adds the two finite-family risks with those multiplicities and scales by $32768$ to make an integer. This is additive by definition. It does not propagate errors through a stack of attention layers. Rejecting costs zero and admits zero. Option zero rejects, options 1 through 25 enumerate the Cartesian product in row-major order.

**N1. Integer frontier.** Let $T_i(c,n)$ denote the least scaled loss for exactly $c$ units and $n$ accepted jobs after $i$ decisions. Initialise only $T_0(0,0)=0$, all other cells infinite. For each option $j$ use its cost $w_{ij}$, acceptance $a_{ij}$ and loss $e_{ij}$ to take

$$
 T_i(c,n)=\min_j[T_{i-1}(c-w_{ij},n-a_{ij})+e_{ij}].
$$

Removing the final option from a plan lands in the indicated cell. Reattaching that option to a minimiser is feasible and attains the candidate, proving equality. Break equal losses in a cell by lexicographic plan. Under a budget maximise count, then minimise loss, charge and plan in order. The full Pareto set minimises bytes and loss and maximises count, retaining a triple unless another is weakly better everywhere and strictly better somewhere. The certificate lists all 132 triples in 32-byte units, including rejection. Exhaustive enumeration agrees on every terminal cell and plan. At capacity 225 the selected plan $(24,22,12,12)$ reserves $(800,1472,2112,2816)$ bytes for loss $10098/32768$. At $B=128,x=z=2$ the resulting completion is $241/4$.

For the rounding comparison retain the same optimiser. Replace the page ceiling by nearest (half up), floor or the unrounded fraction before solving, then reprice its chosen plan with ceilings. The capacities run from 1 to 270 units. Floor assigns the shortest job zero charge. The frontier-seeking objective fills cheap space aggressively, which is why almost every such plan overflows. This is a constructed stress case. When all lengths are page multiples all four cost tables agree.

Separately relax admissions for the count objective alone. Taking the cheapest layout per job gives costs $18,36,54,72$. Any fractional mass assigned to a more expensive job can move to an unfilled cheaper one without increasing cost. Thus a sorted prefix plus at most one fraction maximises count. Rounding the fraction down gives the exact integer count because no integer exceeds the floor of the fractional optimum. It leaves the residual bytes unused. The menu programme spends some of these on lowering distortion. Rounding the same fraction up can violate the cap.

## 6. Why does the effect stop where it does?

**Why pay for a key bit?** Because the query projects its rounding error onto a score. Only the part that survives centring changes the distribution, and only the part coupled to value differences changes the answer.

**Why can rank disagree with output error?** Because ordering takes a sign at a hyperplane. The log partition has a covariance Hessian and finite curvature there. Making the margin arbitrarily small puts a discrete decision arbitrarily close to changing. It imposes no positive lower bound on the resulting change of the weighted mean.

**Why can the preferred bit reverse?** The key perturbation spends its effect on the centred values. Value errors can average out as $\sum p_i^2$ or move together without attenuation. Even a variance law on both operands leaves their coefficients and correlations unspecified.

**Why use a factor of four at all?** Halving a uniform cell halves its width. A uniform residual in that cell has variance $\Delta^2/12$ by integration. At the information limit, for a memoryless Gaussian source of variance $\sigma^2$ and squared error $D\le\sigma^2$, Shannon's rate-distortion function is $\tfrac12\log_2(\sigma^2/D)$. Indeed $I(X;\hat X)\ge h(X)-h(X-\hat X)$ and Gaussian entropy maximises the latter error entropy at fixed second moment. Independent Gaussian reconstruction and residual of variances $\sigma^2-D,D$ attain the information bound by summing to $X$. Hence $D=\sigma^2 4^{-R}$ in that idealisation. See [Girod, Rate Distortion Theory, slides 9–10](https://web.stanford.edu/class/ee398a/handouts/lectures/04-RateDistortionTheory.pdf#page=9). Neither argument establishes that law for correlated low-bit blocks scaled by their peak.

**Why can a single bit release a whole slot?** A page consists of a finite number of bytes. A second reservation fits precisely when $2W\le C$. The transfer must occupy the wire for at least $W/B$ under the stipulated rate, and precedence prevents consuming a result before it arrives. The ideal server attains that service bound. Below these assumptions one needs a physical layout, a service trace and a source distribution to say more.

BEDROCK_MARKER: YES

### What can be tested next?

| Depth | Input and output | Candidate and rejection criterion |
|---|---|---|
| 1 | $(q,K,c,k)\mapsto(\rho_*,i,j)$ with a strict cut and independent boxes | Return the limiting pair with its radius. Reject the box implementation if any admissible perturbation below it changes the set. Quantiser reachability of the corner is a separate Boolean question. |
| 1 | $(p,V,\{\hat K_u,\hat V_w\},q,K)\mapsto\{(u,w,D_{uw})\}$ for paired samples | Tabulate finite joint error per choice. Compare held-out orders to the tangent rule and reject universal agreement on one reversal. |
| 2 | Per-layer finite loss tables, layout functions and byte cap $\mapsto$ feasible plans with predicted loss | Compose with the menu recurrence. Test additivity by evaluating each chosen plan end to end. A changed ordering defeats the surrogate even if the plan fits. |
| 2 | Ordered byte vector, positive stage times, capacity and deadline $\mapsto$ infeasible or a strict bandwidth cut | Enumerate release arcs and path labels for each plan. Reject a predicted win if an event replay at a strictly qualifying bandwidth misses the deadline under the same assumptions. |

A rank certificate returns a margin. It supplies neither a distortion coefficient nor a service time. Each composition above names the additional input it would need.
