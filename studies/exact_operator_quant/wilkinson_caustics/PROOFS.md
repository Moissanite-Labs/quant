# Which rounding cell changes the decision?

All input data and all comparisons in the verifier are rational. The proofs use real order and the spectral norm where useful. Their implementation decides strict definiteness using rational elimination. We store a matrix once entrywise, with identical treatment of mirrored entries. Arithmetic after storage is exact unless an explicit state round appears.

## 1. Storage and the least diagonal shift

Let $Q$ round to the nearest point of a finite symmetric grid, a midpoint going to the even code. Extremes saturate. Give the positive codes consecutive ranks starting at one. For a positive code $a$, let $g_-,g_+$ be distances to its neighbours, with a missing upper neighbour at infinity. Define

$$
d^*(a)=\tfrac12\min(g_-,g_+),\qquad
H_d=\begin{pmatrix}a+d&a-d\\a-d&a+d\end{pmatrix},\quad 0<d\le a.
$$

**Cliff.** The eigenvalues are $2a,2d$. In the stored block the smaller one is $Q(a+d)-Q(a-d)$. By monotonicity it vanishes exactly when both entries store as $a$, equivalently $d<d^*$ or equality with even rank. It cannot become negative. The infimum spectral norm of an arbitrary symmetric perturbation destroying strict positivity is $2d$. Indeed every unit Rayleigh quotient changes by at most the norm, and subtracting $2d$ times the projector onto $(1,-1)$ attains zero. On collapse the storage error itself attains that norm. Thus the half-gap in the entries and the distance to singularity differ by a factor of two.

For binary precision $p=M+1\ge2$, write $e=\lfloor\log_2 a\rfloor$, $L$ for the minimum normal exponent and $\delta=2^{L-p+1}$. Use gradual underflow. Above the minimum normal, the binade spacing is $2^{e-p+1}$, with half that spacing immediately below the left boundary. At the floor the gaps agree. Consequently

$$
d^*=\begin{cases}
\delta/2 & 0<a\le 2^L,\\
2^{e-p-1} & a=2^e>2^L,\\
2^{e-p} & \text{otherwise}.
\end{cases}
$$

For $a>2^L$, $\kappa^*=a/d^*\in(2^p,2^{p+1}]$, reaching the upper endpoint precisely at powers of two. At the minimum normal it is $2^p$. At subnormal rank $i$ it is $2i$. Equality of the actual $\kappa=a/d$ with $\kappa^*$ still needs the parity test. On the symmetric integer grid $i\Delta_b$, $|i|\le 2^{b-1}-1$, the corresponding values are $\Delta_b/2$ and $2i$ for positive $i$. A bit count alone does not fix the centre or the scale.

| Grid | $p$ | $L$ | $d^*$ at a power above the floor | Other normal above the floor | Window for $\kappa^*$ above the floor |
|---|---:|---:|---|---|---|
| E2M1 | 2 | 0 | $2^{e-3}$ | $2^{e-2}$ | $(4,8]$ |
| E5M2 | 3 | −14 | $2^{e-4}$ | $2^{e-3}$ | $(8,16]$ |
| E4M3 | 4 | −6 | $2^{e-5}$ | $2^{e-4}$ | $(16,32]$ |
| BF16 | 8 | −126 | $2^{e-9}$ | $2^{e-8}$ | $(256,512]$ |
| FP16 | 11 | −14 | $2^{e-12}$ | $2^{e-11}$ | $(2048,4096]$ |
| FP32 | 24 | −126 | $2^{e-25}$ | $2^{e-24}$ | $(2^{24},2^{25}]$ |
| FP64 | 53 | −1022 | $2^{e-54}$ | $2^{e-53}$ | $(2^{53},2^{54}]$ |
| INT4 | — | — | $\Delta_4/2$ | $\Delta_4/2$ | $2,4,\ldots,14$ |

The symmetric cancellation family above comes from the Vector 4 calculation in binary64. For the narrow floating grids we use the finite element values in the [OCP microscaling specification, section 5.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), with maxima 6, 57344 and 448 respectively. We choose saturation throughout, including for the wider formats. Infinity, NaN, dynamic scale changes, arithmetic inside a factorisation and flush-to-zero are outside this model.

**Genuine negative pivot.** Put $g=g_-$ and $a\ge2g$ on any of these grids. Take the symmetric block with diagonal $a-3g/4,a+g/4$ and cross term $a-3g/8$. Its determinant is $ag/4-21g^2/64>0$. The three stored entries are $a-g,a,a$, hence determinant $-ag$ and second pivot $-ag/(a-g)$. This distinguishes loss of PSD from a zero pivot. Direct sums with exactly storable positive scalar blocks preserve the failing pivot in arbitrary dimension. A rank-two matrix by itself has a kernel in dimension greater than two. To preserve the first family's condition number as well, put the extra eigenvalues in $[2d,2a]$.

### Exact ejection on the stored side

Fix a nonnegative tube radius $\varepsilon$, scale and codebook, and symmetric $H$ with nonnegative diagonal. For the diagonal damping step of weight-space compression the decision is

$$
P(s)=[Q(H+sI)-\varepsilon I\succ0],\qquad s\ge0.
$$

This leaves the closed spectral tube around the PSD boundary on its positive side. The radius is specified in matrix units. For comparison, before storage a worst-case symmetric error of norm at most $\eta$ gives robust positivity iff $\lambda_{\min}(H)+s>\eta$. This follows by the same projector argument. Using $\eta=\epsilon\lambda_{\max}(H)$ requires an actual bound at the chosen shift. That continuous formula need not be minimal after rounding.

Let $v_0=0<v_1<\ldots<v_N$ be the nonnegative levels. If $P(0)$ holds, choose zero. Otherwise define

$$
t_{ik}=(v_{k - 1}+v_k)/2-H_{ii},\qquad
\tau=\min_i \min\{t_{ik}\ge0:P(t_{ik}^+)\}.
$$

An empty minimum means no finite solution. Otherwise the feasible set is $[\tau,\infty)$ if $P(\tau)$ and $(\tau,\infty)$ otherwise. On a deployment lattice of step $q>0$ the minimum is $q\lceil\tau/q\rceil$ in the closed case and $q(1+\lfloor\tau/q\rfloor)$ in the open case.

**Proof.** Only the stored diagonal can move. Each increment is PSD, so the predicate is monotone. Between consecutive events it is constant. Right limits resolve every simultaneous tie upward. At the event itself different diagonals can round in opposite directions, so we test it separately. Binary search on each sorted row of events and a final exact pivot test implement the formula even with billions of levels. Saturation matters. If the cross term already equals the largest code in a symmetric equal-diagonal block, no shift can get strict positivity.

For $H_d$ the first admissible diagonal level is simply the least $v_k>Q(a-d)+\varepsilon$. The threshold is its left midpoint minus $a+d$, clipped below at zero, with inclusion decided by parity or the initial test. For INT4, $H$ with every entry 2 and $\varepsilon=0$ needs $s>1/2$ since 2 wins the tie. With every entry 1 it needs $s\ge1/2$. There is no universal attained real minimum. A shift changes the matrix and cannot recover the original inertia from a shifted verdict.

## 2. How much can a head margin move?

Fix the input, exact logits $Wx$, unique winner $i$, and a rival $j$. Put $m_{ij}=(w_i-w_j)x$ and $\Delta_{ij}=(E_i-E_j)x$ for $E=Q(W)-W$. If the stored winner is the reference, interchange the two heads and negate $E$. For independent symmetric coordinate bounds $|E_{rk}|\le b_{rk}$ the exact worst case is

$$
\sup|\Delta_{ij}|=B_{ij}(x)=\sum_k(b_{ik}+b_{jk})|x_k|.
$$

The triangle inequality gives the upper bound. Choose opposite endpoint errors in the two rows aligned with the sign of $x_k$ to attain it. With rounding to a uniform step and no clipping this gives $\Delta_b\|x\|_1$. Actual rounding attains the bound with opposite half-steps around zero at every nonzero input coordinate. On a nonuniform grid use local half-gaps or the measured absolute errors, including any clipping. For fixed weights the realised signed dot product is exact, and a box forgets correlations. Check $m_{ij}>B_{ij}$ for **every** rival. The top-two margin suffices when compared to the maximum bound over rivals. Equality admits a tie. Upstream state error needs its own term.

For the orthonormal Walsh matrix $U$, use $y=Ux$, $W'=WU^\top$ so the exact logits are unchanged. The identical proof gives the sharp rotated box $B'_{ij}(y)$ with errors from $Q(W')-W'$. A common symmetric per-coordinate bound can grow in effect because $\|Ux\|_1$ can grow. With independent row $\ell_1$ error budgets $C_i,C_j$, the sharp alternative is $(C_i+C_j)\|x\|_\infty$, attained by spending the budgets at a largest coordinate. Its exact tightening factor for positive budgets is

$$
\frac{(C'_i+C'_j)\|Ux\|_\infty}{(C_i+C_j)\|x\|_\infty}.
$$

For a centred vector with $\|x\|_1\le C\|x\|_2$, each Walsh coefficient is at most $C\|x\|_2/\sqrt n$. For $x=n e_1-\mathbf1$ the first coefficient vanishes and the other $n-1$ equal $\sqrt n$. The peak divided by the Euclidean norm falls from $\sqrt{(n-1)/n}$ to $1/\sqrt{n-1}$. The conventional peak-to-RMS ratio multiplies both by $\sqrt n$. A balanced Walsh row is itself centred and goes from $1/\sqrt n$ to 1 in the Euclidean normalisation. Mean subtraction alone gives no guarantee. For uncentred data one must carry the removed mean contribution to preserve logits.

### Exact decisions in four coordinates

Use unit scale, $U$ in Sylvester order divided by 2, and divide the two weight rows below by 8. The first row wins exactly. The table gives signed first-minus-second margins.

| $x$ | $8w_1$ | $8w_2$ | Exact | FP4 raw → rotated | INT4 raw → rotated |
|---|---|---|---:|---|---|
| (3,−1,−1,−1) | (−22,−16,−8,14) | (−20,2,−6,18) | 9/4 | −1 → 2 | −1 → 2 |
| (1,1,1,−1) | (22,−22,−12,−6) | (14,−18,6,10) | 1/4 | −1/2 → −1 | −1 → −1 |
| (1,1,−1,−1) | (2,−12,6,−10) | (−22,8,−16,10) | 1/4 | −1/2 → 0 | −1 → 0 |

In the first row the measured absolute-error box contracts from $13/4$ to $7/4$ in both formats, a factor $7/13$. The unrotated adverse error attains the bound. The rotated bound is below $9/4$, certifying preservation. The second input is flat before and after rotation. The third is centred and flat, with the rotated decision left to tie policy. The verifier enumerates all 256 box corners per pair and basis.

## 3. The smooth fold and the discrete wall

For a tied residual $F(h)=h+\alpha f(h)$ put $G=h-F(h)$. A smooth local branch can be continued when $D_hG=I-J_F$ is invertible. Its singularity is necessary for an interior smooth fold. Sufficiency needs a simple null direction with nonzero projected parameter derivative and quadratic derivative. For instance $F_\mu(h)=(1+\mu)h$ changes determinant sign at zero while the zero branch persists. The [equilibrium study](https://github.com/Foundation-0/math0/pull/148) motivates the singular residual and local quadratic form. Its global chart, Jacobian coefficient signs, cusp count and equilibrium counts depend on a different family. No such data enter this argument.

Take $F_\mu(h)=h+\alpha(\mu-h^2)$ with $\alpha>0$. At $(0,0)$ the two derivatives of $G$ are $G_\mu=-\alpha$ and $G_{hh}=2\alpha$. There are zero, one or two roots as $\mu$ crosses zero. At the two roots $(1-F')^2=4\alpha^2\mu$. With smallest step $\delta$ the rounded origin is fixed iff $|\alpha\mu|\le\delta/2$, even on the rootless side. Both real roots for $\mu>0$ encode as zero iff $\mu\le\delta^2/4$. Their common code persists iff the origin test also passes. Thus a branch collision in storage and a stationary rounded state impose separate inequalities.

**Contractive wall.** On $[-a,a]$ consider $F_\pm(h)=\pm r\,\mathrm{clip}(h,-a,a)$ for $0\le r<1$. This is a globally contractive tied update with gate $1/2$ and residual $2(\pm r\,\mathrm{clip}(h)-h)$. Its unique real fixed point is zero. For a positive code $a$ of rank $i$, the positive map fixes both $\pm a$ after rounding, or the negative map exchanges them, precisely when

$$
(1-\rho(J_F(0)))a=(1-r)a<g_-(a)/2
$$

or equality with even $i$. This is the inward cell face. The negative case has $1-F'(0)=1+r$, far from the smooth fold as $r$ approaches one. For this family the two signs have identical spectral radius. Neither sign requires crossing a smooth singularity. Even with fixed sign and gap, moving the centre of $h\mapsto c\pm(h-c)/4$ from 0 to $\delta/2$ changes the images of $(0,\delta)$ from $(0,0)$ to $(0,\delta)$ or $(\delta,0)$. A phase-free threshold in the gap alone is impossible.

The repeated application of a tied map is the only architecture assumption here. The tests supply neither a trained residual nor the normalisation, memory and attention state of a language model. [The paired-state calculation](SHARED_CELLS.md) derives an additional exact criterion for the matrix experiment.
