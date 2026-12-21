# What survives the next write?

Take a unit grid, start at one and put the optimum at $1/4$. A step of $1/4$ leaves the nearest-rounded iterate at one indefinitely. Starting at zero leaves it at zero indefinitely. The stochastic process forgets which of the two I chose. How much of the case for randomising a write depends on which error I was about to preserve?

**N0** covers the operator definitions, moment decomposition and singular value calculus. **N1** covers the scoped comparisons, rational examples and paired synthetic tests. These are hand derivations. The [certificate](certificate.json) checks finite consequences using rational arithmetic, including comparisons with irrational roots by isolation. The [experiment](ablation.py) uses floating point. Neither constitutes a formal verification of the general argument.

## Descent on an unbounded grid

Let $\eta,\lambda,\Delta>0$, $h=\eta\lambda$, $w^*=b/\lambda$, $e=w-w^*$ and $x=w-he$. Store on $\Delta\mathbb Z$. All parameters can be rational. The moment and convergence arguments also apply over the reals. Each coordinate of a diagonal quadratic follows the same calculation.

### What can be a fixed point?

For a stored $w$ the interior of its nearest cell is precisely

$$
|(1-\eta\lambda)w+\eta b-w|<\Delta/2
\iff |\lambda w-b|<\Delta/(2\eta)
\iff |e|<\Delta/(2h).
$$

At equality, ties to even retain $w$ exactly when its grid index is even. The radius is a sharp supremum over problems and an attained maximum with those ties. Set $w=0$ and $w^*=\Delta/(2h)$. For a particular target there may be no grid point in the interval. In particular a fixed point calculation alone says little about the time average of a two-cycle.

### What does the random write cost?

Write $x=j\Delta+r$ with $j=\lfloor x/\Delta\rfloor$ and $0\le r<\Delta$. Choose $(j+1)\Delta$ with probability $r/\Delta$ and $j\Delta$ otherwise, using fresh randomness conditionally on the past. Then $\xi=Q(x)-x$ has conditional mean zero and conditional second moment

$$
(1-r/\Delta)r^2+(r/\Delta)(\Delta-r)^2
=r(\Delta-r)=\Delta^2/4-(r-\Delta/2)^2.
$$

Since $e'=(1-h)e+\xi$, the cross term vanishes after conditioning. For $0<h<2$, $a=1-h$ and $M_t=\mathbb E e_t^2$,

$$
\mathbb E e_t=a^t\mathbb E e_0,\quad
M_{t+1}=a^2M_t+\mathbb E[r_t(\Delta-r_t)],\quad
M_t\le a^{2t} M_0+\frac{\Delta^2(1-a^{2t})}{4h(2-h)}.
$$

A stationary law exists. From a fixed start the bound $|e'|\le |a||e|+\Delta$ confines the chain to a finite grid interval which can be taken invariant. The Cesàro averages have a stationary limit point there. Couple two starts by using the same uniform at every write. The rounded output is monotone in its argument for a fixed uniform. Hence the expected absolute separation after one step equals the separation of the two unrounded arguments, $|a|$ times the old separation. Iteration gives uniqueness and convergence on any such interval, including convergence of second moments. Every stationary law is supported inside $|e|\le\Delta/(1-|a|)$ by iterating the same bound backwards in probability. Thus the stationary mean is $w^*$ and the variance is at most $\Delta^2/[4h(2-h)]$. At a grid optimum it is zero.

### Which two quantities cross?

The ratio of this ceiling to the largest squared RTN fixed point error is $h/(2-h)$. The bounds coincide at **one**. Below one, SR strictly beats the worst attainable RTN fixed point. Above one the weaker upper bound alone cannot establish a reversal.

For a sharper comparison translate and scale to a target $p\in[0,1)$ on the unit grid. For $0<h\le1$, zero and one form a closed set. The probabilities of moving up from zero and down from one are $hp$ and $h(1-p)$. The stationary masses are $1-p,p$ and MSE is $p(1-p)$. Its maximum is $1/4$. The small-step ceiling can be arbitrarily loose. For $1<h<2$ take $p=1/2$. Every integer is at least half a tick away, and a law supported just on the two nearest integers cannot be invariant because each can overshoot. SR therefore has MSE strictly above $1/4$, while every RTN fixed point across problems has squared error below $1/4$. This worst-case ordering concerns fixed points only.

Now hold the problem fixed. For $p=1/4$ starting at one, RTN stays at one for $h<2/3$ and goes to zero for $2/3\le h<2$, including the even tie. Zero remains fixed. Below $2/3$ SR wins by $9/16-3/16$. Above and at the switch any unbiased grid law has MSE at least $p(1-p)>1/16$, since $j^2\ge j$ on the integers. Starting at zero instead makes RTN win even at $h=1/4$.

At $h=3/2$ the unrounded arguments from $-1,0,1$ are $7/8,3/8,-1/8$. Balancing the incoming masses gives $(1,19,8)/28$, hence **SR MSE $29/112$ against RTN $1/16$**. More generally for the test range $0<p\le3/8$, $0<h\le3/2$, put $q=\max(0,h-1-hp)$. If $q=0$, zero and one suffice. Otherwise one sends mass $q$ to minus one, and the proposal from minus one is $h-1+hp<2(h-1)\le1$. Thus the left mass is $q$ times the right mass, the mean fixes the latter at $p/(1-q)$, and the MSE is $p(1+q)/(1-q)-p^2$. Reflection handles negative targets.

## Where does a polynomial escape?

For $G=XX^\top$ and $P(y)=a+by+cy^2$, take $F(X)=P(G)X$. In a singular value decomposition the signed scalar map is $f(s)=sP(s^2)$. Actual singular values follow $|f(s)|$, up to reordering. A sign reversal changes the polar factor. A radius of attraction need not imply a uniform Lipschitz contraction throughout that interval.

### Cubic

For $f_3(s)=s(3-s^2)/2$, the derivative is $3(1-s^2)/2$ and $1-f_3(s)=(s-1)^2(s+2)/2$. The positive branch $0<s<\sqrt3$ maps into $(0,1]$, then increases to one unless already there. This is the sign-preserving basin. At $\sqrt3$ the direction is annihilated. Immediately above, the sign reverses. For example $f_3(2)=-1$.

The magnitude map on $(\sqrt3,\sqrt5)$ strictly decreases the magnitude while in that interval. It must leave in finite time since a limit there or at its left endpoint would have to be fixed. The orbit then converges in magnitude to one unless it hits the zero or one of its preimages. At **$\sqrt5$** the signed value alternates, and the magnitude derivative is six. Above this point magnitudes grow strictly. Using $\sqrt3$ as the divergence criterion would count a successful orthogonalisation of $2I$ as an escape.

### Supplied Muon quintic

Here $P(y)=(6889-9550y+4063y^2)/2000$ is strictly positive by its negative discriminant. Solving $P(y)=1$ gives the two positive fixed points

$$
s_\pm=\sqrt{\frac{9550\pm\sqrt{11746472}}{8126}}.
$$

The integer under the inner radical lies strictly between $3427^2$ and $3428^2$. Rational coefficients give an irrational escape root. Substitution isolates $s_-$ in $(0.86802,0.86803)$ and **$s_+$ in $(1.26372,1.26373)$**. The slopes are respectively below $-1$ and above six by bounding $a+3by+5cy^2$ on the corresponding squared intervals. In particular $f_5(1)=701/1000$. Iteration cannot converge to one. Neither positive fixed point is attracting.

To certify boundedness it remains to rule out an overshoot from below. The derivative quadratic in $y$ changes sign once in each of $[0.3075,0.3076]$ and $[1.1027,1.1028]$. At a critical point in $[l,r]$,

$$
f_5(s)^2 \le r(a+bl+cr^2)^2 < (121/100)^2.
$$

The same upper bound holds at both endpoints of $[0,5/4]$ by evaluation. This interval maps inside itself. Between $5/4$ and $s_+$ the gain is below one, so every such orbit eventually enters the interval by the fixed point argument. Above $s_+$ the gain exceeds one forever and no higher fixed point exists. This proves the exact boundedness boundary.

### Two quintics that do fix one

Set $P_c(y)=1-(y-1)/2+c(y-1)^2$. All have $f(1)=1$ and $f'(1)=0$. Their outer root is $\sqrt{1+1/(2c)}$ for $c>0$.

* With $c=3/8$ the Hermite polynomial is $(15s-10s^3+3s^5)/8$. Its derivative is $15(1-s^2)^2/8$. Monotonicity and the sign of $P_c-1$ give convergence to one from $(0,\sqrt{7/3})$.
* With $c=2/5$ the escape root is exactly $3/2$. The derivative is $(s^2-1)(2s^2-19/10)$. For $1<s<3/2$ the images lie between one and $s$. Below one images increase the input and remain below $3/2$. Indeed for $s\le3/4$ use $P_c\le19/10$, and from $3/4$ to one use $P_c\le P_c(9/16)<3/2$. The orbit either crosses one or tends to it from below.

Both grow beyond their outer roots. Thus forcing a rational escape radius is possible by changing the polynomial.

### What grows like the degree to the power of depth?

Let $r_k$ be a magnitude after a crossing and resume exact iteration. It increases without a finite limit. For degree $d=3$ or $5$ there are positive constants $L,U$ with $Lr^d\le |f(r)|\le Ur^d$ on a sufficiently large tail, by the leading term. Choose a later $r_j$ with $L^{1/(d-1)}r_j>1$. Then

$$
L^{1/(d-1)}r_{j+k}\ge \left(L^{1/(d-1)}r_j\right)^{d^k}.
$$

Replacing $L$ with $U$ and reversing the inequality gives the upper estimate. Hence $\log r_{j+k}=\Theta(d^k)$. This describes exact continuation after a perturbation. Clipping, future rounding, resetting the normalisation or saturation may change the orbit. The experiment stops at the first crossing.

## Which product did we round?

Round the completed symmetric Gram matrix once to $H=G+E$, reuse it in both powers and leave the outer products exact. The update error is exactly

$$
D=[bE+c(GE+EG+E^2)]X .
$$

In general $GE\ne EG$. In spectral norm, if $\|X\|_2\le R$ and $\|E\|_2\le\varepsilon$, then

$$
\|D\|_2\le B(R,\varepsilon)
=R\varepsilon\big(|b|+|c|(2R^2+\varepsilon)\big).
$$

The cubic bound is sharp with a scalar error. Each ordered singular value moves by at most this much by the variational characterisation. A gap smaller than this bound leaves the crossing question open. For an output $Y$ perturbed to $Y+D$ the change of its right Gram is $Y^\top D+D^\top Y+D^\top D$. Consequently the absolute change in Frobenius defect is at most $(2\|Y\|_2+\|D\|_2)\|D\|_F$. For square matrices left and right defects coincide by singular values.

Use binary precision $p$ including the leading bit, minimum normal exponent $e_{\min}$, gradual underflow and nearest even. The local spacing at nonzero magnitude $z$ is $2^{\max(e_{\min},\lfloor\log_2 z\rfloor)-p+1}$. The pairs for FP32, BF16, FP16, E4M3 and E2M1 are $(24,-126),(8,-126),(11,-14),(4,-6),(2,0)$. Cap the last two at 448 and 6 respectively. All studied Gram inputs lie within range. Half spacings bound absolute errors entrywise. The square root of the sum of their squares bounds $\|E\|_F$ and therefore $\|E\|_2$.

* For $X=((1,0),(1,1/4096))$ written by rows, $\det G=2^{-24}$. Every listed format stores a matrix of ones, even FP32 at its even midpoint. For full rank $X$, $\lambda_{\min}(G)=\|X\|_2^2/\kappa^2$. Once the error reaches that scale the lower eigenvalue bound from the Rayleigh quotient can vanish. A lost Gram direction does not imply a lost iterate direction. In fact the supplied $P$ is positive on the whole real line, so $P(H)$ is invertible for symmetric $H$.
* For $s=1.7320508$, $s^2<3$ rounds to three in all five formats. The rounded cubic kills this column exactly. The unrounded update is positive. In a diagonal matrix with this column and a much smaller positive one the rounded result has smallest singular value zero and defect at least one.
* For the FP4 cubic take the column $(15/8,9/8)^\top$. Its squared norm is $153/32$. The stored upper triangle is $(4,2,3/2)$ and the output squared norm is $5445/1024>5$. For the FP8 quintic take $(8/9,8/9)^\top$. Every Gram entry becomes $13/16$. Squared norm goes from $128/81$ to $222815329/128000000>s_+^2$. In each case the exact first step stays below escape. The [other six examples](certificate.json) use the same test with direct rational comparisons.

### How much initial damping suffices?

Suppose the norm estimate $\widehat n$ obeys $\widehat n\ge(1-\rho)\|X\|_2$ with $0\le\rho<1$. Allow an additional additive matrix error of norm at most $\tau$ per update, for instance from the remaining products. For a nonzero input choose

$$
\alpha_{\rm safe}=\min\{1,(1-\rho)R/\widehat n\},\qquad
B(R,\varepsilon)+\tau\le R-M,
$$

where $M$ bounds $\max_{0\le s\le R}|f(s)|$. Leave a zero input alone. The initial scaled matrix has norm at most $R$. Every update stays there by the triangle inequality, so this single initial damping guarantees zero escapes **provided the error budgets hold at every step**. Any error in applying the scale itself needs its own allowance inside $R$.

| map | $R$ | $M$ | sufficient Gram budget at $\tau=0$ | bound used |
|---|---:|---:|---:|---:|
| cubic | $3/2$ | $1$ | $2/3$ | $1/2$ |
| supplied quintic | $5/4$ | $121/100$ | $1/400$ | $8902813/256000000$ |

For coarser errors, $B$ can exceed the margin. A conservative per-step replacement is to cap each input at $r=\min(R,(R-M-\tau)/[\varepsilon(|b|+|c|(2R^2+\varepsilon))])$ for a positive denominator and $\tau<R-M$. This gives $B(r,\varepsilon)+\tau\le R-M$. Alternatively, with $\tau=0$ the test checks the actual discrepancy in Frobenius norm at the proposed scale and halves the input until it fits $R-M$. With bounded errors this terminates since the discrepancy tends to zero with the input in fixed dimension. That arm requires an unrounded reference product. It measures what the bound can save and costs extra work. Binary64 residuals in the test are numerical checks, not interval certificates.

## AdamW and the smallest positive entry

Fix a nonzero numerator, the learning rate and offset $\epsilon>0$. Compare just the adaptive part of the update. Write $v$ and $\hat v$ in the units used by the denominator, including the same bias correction when applicable. The absolute step ratio is

$$
A=\frac{\sqrt v+\epsilon}{\sqrt{\hat v}+\epsilon}
\le 1+\sqrt v/\epsilon.
$$

Equality holds precisely at $\hat v=0$. The offset keeps the denominator positive. Decoupled decay can cancel an adaptive step, so this comparison need not carry over to the total displacement.

Use a nonnegative block with peak $S>0$ and $n=2^b-1$ equal intervals. Nearest even rounds the whole interval $[0,S/(2n)]$ to zero. Its maximum amplification is $1+\sqrt{S/(2n)}/\epsilon$. This is also the global maximum for that grid because $v\le\hat v+S/(2n)$ and $\sqrt{u+t}\le\sqrt u+\sqrt t$. For recurrent writes before bias correction replace $S$ by $S/(1-\beta_2^t)$ in that statement.

If $0\le\delta<1$ and $1-\delta\le\hat v/v\le1+\delta$, then

$$
\sqrt{1-\delta}\le\sqrt{\hat v}/\sqrt v\le\sqrt{1+\delta},
\qquad (1+\delta)^{-1/2}\le A\le(1-\delta)^{-1/2}.
$$

The reciprocal factors belong to the step. The offset draws its ratio towards one. For scaled E4M3 store $256v/S$ and undo the scale. In the normal range the half spacing gives $\delta=1/16$. The least positive subnormal is $2^{-9}$ in scaled units, hence $v/S\le2^{-18}$ rounds to zero. A finite exponent range still has a floor.

For log storage reserve zero and use the 255 positive levels $S2^{-j}$ for $0\le j\le254$. Choose nearest in log base two, clipping the exponent at the endpoints. Within range $\hat v/v\in[2^{-1/2},2^{1/2}]$ so $A\in[2^{-1/4},2^{1/4}]$. Below range, saturation preserves positivity while the two-sided guarantee expires. All block comparisons keep the peak exact and charge the same one scale.

With $S=1$, $\epsilon=10^{-8}$ and no bias correction the exact adaptive multipliers are

| $v$ | INT4 | INT8 | E4M3 | log |
|---|---:|---:|---:|---:|
| $2^{-8}$ | 6250001 | below 1 | 1 | 1 |
| $2^{-12}$ | 1562501 | 1562501 | 1 | 1 |
| $2^{-24}$ | $390641/16$ | $390641/16$ | $390641/16$ | 1 |

The first INT8 write is $1/255$. Its ratio is $(1/16+\epsilon)/(1/\sqrt{255}+\epsilon)$, left unevaluated in the rational file. These examples isolate one write. Repeatedly changing the state changes the gradients, the next peak and both moment histories.

## Held-out observations

The [plan](PLAN.md) fixes the targets, controls and stopping rules. Each matrix frame uses two independently drawn planar rotations. For each rotation draw an integer uniformly from $-1024$ through $1024$, divide by 1024 to get $t$ and use cosine and sine $((1-t^2)/(1+t^2),2t/(1+t^2))$. This finite distribution is not Haar uniform. These are 24 test draws paired across all arms, independent of the rational examples. No tuning or training set enters the calculations. The numbers below come from [summary.json](summary.json) and the [seed rows](ablation.csv).

### Moving the starting point

With a one-tick start the means over seeds and counts of strictly smaller SR error are

| $h$ | RTN MSE | sampled SR MSE | stationary SR MSE | SR wins / 24 |
|---:|---:|---:|---:|---:|
| 1/8 | .540100 | .195738 | .191671 | 24 |
| 1/4 | .540100 | .194430 | .191671 | 24 |
| 1/2 | .540100 | .191574 | .191671 | 24 |
| 3/4 | .135152 | .191700 | .191671 | 5 |
| 1 | .076558 | .191368 | .191671 | 0 |
| 5/4 | .076558 | .193892 | .194195 | 0 |
| 3/2 | .105855 | .245593 | .245626 | 5 |

At $1/4$ move just the initial point to zero and RTN wins all 24 comparisons. At $3/2$ a target magnitude above $1/3$ makes RTN alternate between zero and the signed unit tick. Those five cases account for all five SR wins. A measured chain mean after burn-in still has sampling error, especially when a small step slows mixing.

### How close to escape did we begin?

Each cell counts first crossings within 20 iterations out of 96 inputs, pooling four condition numbers on the same 24 frames. The entries are raw / one initial cap / repeated check. The edge trials start **inside** the repeller by design. They measure sensitivity to a small margin and give no estimate of how commonly an optimiser reaches it.

| Gram storage | cubic at 2.23606 | quintic at 1.26372 | quintic at 1 |
|---|---:|---:|---:|
| unrounded | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| FP32 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| BF16 | 40 / 0 / 0 | 20 / 0 / 0 | 0 / 0 / 0 |
| FP16 | 36 / 0 / 0 | 33 / 0 / 0 | 0 / 0 / 0 |
| FP8 | 48 / 0 / 0 | 69 / 17 / 0 | 0 / 0 / 0 |
| FP4 | 12 / 0 / 0 | 66 / 66 / 0 | 67 / 67 / 0 |

No cubic at unit norm crossed. At that norm and $\kappa=1000$, the first stored Gram lost positive definiteness in 0, 14, 7, 16 and 24 of 24 raw runs for FP32, BF16, FP16, FP8 and FP4 respectively. Mean final cubic defects in that order were .000127, .001543, .000242, .027541 and .244477. The FP4 orthogonal control had defect below $10^{-14}$. The unrounded cubic still had defect .000127 at condition 1000 after only 20 steps.

Raw unit-norm FP4 quintic crossings by increasing condition number were 0, 20, 23 and 24. With repeated checking, mean final minimum singular value at condition 1000 was .000402, smaller than its initial .001. On the orthogonal control both arms survived all seeds and checking raised mean defect from .326634 to .913634. Requiring the next product to stay bounded can repeatedly shrink the direction we hoped to recover.

### How much did the denominator change?

One block contains all 16 coordinates. The full recurrence starts at zero moments, uses $g_i=\lambda_i w_i$, $m'=0.9m+0.1g$ and $u=0.99\hat v+0.01g^2$, then stores $\hat v'=Q(u)$. The next iterate is

$$
w'=(1-10^{-4})w-0.01\frac{m'/(1-0.9^t)}{\sqrt{\hat v'/(1-0.99^t)}+10^{-8}}.
$$

Peak gain compares $u$ and $\hat v'$ on the same trajectory after dividing both by $1-0.99^t$. Final loss is $\sum_i\lambda_i w_i^2/2$. The table gives pooled positive-to-zero writes, exits out of 24 and mean completed loss. Early exits have fewer opportunities to write. Their last losses are retained separately in the rows.

| storage | ill-conditioned zeros | exits | peak gain | completed loss | isotropic loss |
|---|---:|---:|---:|---:|---:|
| full | 0 | 0 | 1 | .067978 | .284714 |
| INT4 | 576 | 24 | $1.056\cdot10^{10}$ | none | .328435 |
| INT8 | 524 | 24 | $7.415\cdot10^{11}$ | none | .317896 |
| FP8 | 96 | 0 | 147461.937 | 1988.14484 | .329129 |
| log | 0 | 0 | 1.186115 | .076272 | .364312 |

All isotropic runs completed without zeroing a positive entry. INT8 beat log on 23 of those 24 seeds. In the ill-conditioned runs every INT4 trajectory exceeded the million-unit cutoff at step two. INT8 did so 22 times at step two and twice at step three. FP8 stayed under that cutoff and lost to log on every seed. The logarithmic spacing helps with dynamic range and spends fewer levels distinguishing adjacent entries of comparable size.

## Why? From a stored value to the next operation

**BEDROCK_MARKER: YES**

Why can an unbiased write make a better estimate worse? The descent asks for a displacement smaller than the separation of the available states. Why pay variance to express it? An integer-valued variable with mean $p$ between zero and one satisfies $\mathbb E[J^2]\ge p$ because $J(J-1)\ge0$ pointwise. Randomising between neighbours achieves equality. The price $p(1-p)$ is forced by discreteness and the mean constraint. Fixing the nearer integer spends bias instead. The old error decides whether that exchange is worthwhile.

Why does a small Gram error sometimes matter for twenty products? The singular magnitude becomes the input of the same polynomial again. Why is one particular crossing decisive? At the outer fixed point the magnitude derivative exceeds one, so the next application expands a small outward displacement. Farther out the highest power dominates. Taking a logarithm turns each successive power into multiplication by its degree. The repeated multiplication accounts for the growth rate.

Why can losing a tiny positive entry matter so much here? The next operation divides by a square root. Why change coordinates before storing it? Multiplying a positive quantity by a common factor adds a constant to its logarithm. A bounded log displacement therefore bounds a ratio at any interior scale. A fixed additive displacement divided by a vanishing entry has no such bound. A finite store must choose a smallest positive code, and the offset ultimately sets the maximum reciprocal.

### Unlock horizon

A useful next experiment would record the distance to the nearest cell boundary, the signed displacement of the leading singular value and the ratio of each moment to its block peak before changing a format. Hold out complete trajectories, then test whether those three quantities predict where another bit helps. For the polynomial, compare the cost of the reference product with a bound computed from local half spacings alone. Count any gain in bounded runs alongside the loss of small singular values. For the moment block, compare splitting the peak from its neighbours with changing the grid at the same total storage including scales. The present tests leave both cost comparisons open.
