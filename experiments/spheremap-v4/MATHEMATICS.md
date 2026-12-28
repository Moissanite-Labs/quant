# What a vertical collapse can preserve

Use column activations. A local quantization error is the difference between a decoded weight and the original weight in the same coordinates. A lateral effect means that a perturbation of one coordinate changes a different coordinate. This definition distinguishes the coordinate map from the network that follows it.

## A diagonal change of units

Index the linear maps by $\ell=1,\ldots,L$. Choose positive diagonal $D_\ell$, with $D_0=D_L=I$. A legal block shares one entry of $D$ across a specified set of channels. Put

$$
P_\ell=D_\ell,\quad Q_\ell=D_{\ell-1}^{-1},\quad
W'_\ell=P_\ell W_\ell Q_\ell,\quad b'_\ell=D_\ell b_\ell,\quad
x'_\ell=D_\ell x_\ell .
$$

Then $W'_\ell x'_{\ell-1}+b'_\ell=D_\ell(W_\ell x_{\ell-1}+b_\ell)$. The internal factors cancel on **each individual path**. This includes rectangular maps. In the linear case the product telescopes to the original product. A nonlinear node $f$ requires $f'=D_{\rm out} f D_{\rm in}^{-1}$ or a proof that the existing node already implements that relation.

Each coordinate projector $E_i$ commutes with $D$. Thus $E_i D E_j=0$ for $i\ne j$. Conversely, apply a linear operator to each basis vector. If no other coordinate changes, each column has only a diagonal entry. Requiring orthogonality then forces every entry to be $\pm1$. Positive entries force identity. Orthogonal changes cannot shrink all nonzero norms either.

The practical transform keeps the axes perpendicular and changes their lengths. It is an isometry between a metric and its transported metric. For $x'=Dx$, use $M'=D^{-T}MD^{-1}$ to get $x'^TM'x'=x^TMx$. In the ordinary Euclidean norm the map can have gain $\max_i d_i$.

## Exact local choice of scale

Let $A$ produce one seam and $B$ consume it. For a tied set $J$, take the peak over producer rows in $J$, the peak RMS activation from $\sqrt{H_{jj}}$, and the peak over consumer columns in $J$. Divide each family by its own global maximum, floored at $10^{-30}$. Let $a$ be the larger of the two producer measures and $b$ the consumer measure.

For $a,b>0$, minimize $\max(ad,b/d)$ over positive $d$. The two arguments have opposite monotonicity and cross at $\sqrt{b/a}$. The minimum is $\sqrt{ab}$. With $d=2^k$, the objective equals $\sqrt{ab}\,2^{|k-\frac12\log_2(b/a)|}$. Round the log target to the nearest integer, ties upward, then clip to $[-6,6]$. This is the exact discrete minimizer, with identity available.

The implementation floors the normalized peaks in the logs at $10^{-30}$ and keeps a zero-sided seam at identity. Tiny positive peaks therefore use the floored optimization. The worst normalized peak cannot increase for the optimized objective. A smaller operand can grow. Uniformly shrinking both sides is impossible because their product stays fixed. A shared scalar leaves the within-channel max/min ratio unchanged.

The chain code makes one forward pass. Later seams can change earlier peaks. There is no claim of joint optimality.

A stand-alone projection can use $W'=WD^{-1}$ and $x'=Dx$ with an explicit input wrapper. The benchmark uses unit producer peaks, so the normalized RMS cannot dominate. The covariance then affects the choice through candidate scoring and the calibration guard. The input wrapper costs one signed byte per channel.

## Covariance, Schur complements and error transport

For input second moment $H=\mathbb E[xx^T]$, the transformed matrix is $H'=DHD^T$. A physical residual $E$ becomes $E'=D_{\rm out} E D^{-1}$. Its unscaled output loss satisfies

$$
\operatorname{tr}(D_{\rm out}^{-1}E'H'E'^TD_{\rm out}^{-T})
=\operatorname{tr}(EHE^T).
$$

This is an equality for corresponding residuals. Independent quantizations before and after scaling need not correspond. If $H$ denotes a Hessian in parameter coordinates $w'=Tw$, use the pullback $T^{-T}HT^{-1}$ instead. The activation formula applies to a row of weights transformed by right multiplication by $D^{-1}$.

For $H=\left[\begin{smallmatrix}A&B\\B^T&C\end{smallmatrix}\right]$ with $C$ invertible and $D=\operatorname{diag}(U,V)$, the transformed Schur complement is

$$
UAU^T-UBV^T(VCV^T)^{-1}VB^TU^T
=U(A-BC^{-1}B^T)U^T .
$$

Invert the middle product in reverse order to cancel $V$. This preserves the quadratic form after coordinate transport. The entries are identical only when the retained block leaves the complement invariant. Add a ridge **before** transport if needed. Adding the same scalar ridge independently in both systems generally breaks the identity.

Write $\widehat W'_\ell=W'_\ell+F_\ell$ and $E_\ell=D_\ell^{-1}F_\ell D_{\ell-1}$. Then $\widehat W'_\ell=D_\ell(W_\ell+E_\ell)D_{\ell-1}^{-1}$. The entire linear network equals the product of perturbed physical layers. The gauge introduces zero extra path terms. In particular $E_{ij}=F_{ij}d_{\ell-1,j}/d_{\ell,i}$ has the same support. Its magnitude can change.

For two layers the error is $B'U+VA'+VU$ for encoded perturbations $U,V$ and fixed endpoints. In general put $\widehat W_\ell=W_\ell+E_\ell$ in physical coordinates. Subtract the two products by replacing one factor at a time. For any submultiplicative norm this gives

$$
\|\widehat W_L\cdots\widehat W_1-W_L\cdots W_1\|
\le \sum_j\left(\prod_{k>j}\|\widehat W_k\|\right)\|E_j\|
              \left(\prod_{k<j}\|W_k\|\right).
$$

For an explicit obstruction, let the residual at a seam be $(1,0)^T$ and let the next map have rows $(1,0)$ and $(M,1)$. The final error is $(1,M)^T$ for arbitrarily large $M$. Reciprocal diagonal factors cancel from this example. Even a single shared group scale can couple rounding decisions. Unconditional zero amplification after rounding is impossible.

## Legal transformer seams

| Operation | Exact condition |
|---|---|
| Residual addition or fan-out | Every summand uses the same units. Compensate every consumer, including repeated calls. |
| ReLU | Positive scales commute. GELU and SiLU generally require a wrapper. |
| SwiGLU | Scale the linear up branch by $D$ and the down columns by $D^{-1}$. Leave the nonlinear gate unchanged. |
| Q, K, RoPE | For each shared KV head set $Q'=DQ$ and $K'=D^{-T}K$. Tie each rotary coordinate pair and repeat the same $D$ across its query heads. This preserves every dot product across positions. |
| V, O | Scale V by $D$. Repeat $D^{-1}$ over the corresponding columns of O. Fixed attention probabilities commute with value-channel scaling. |
| RMSNorm or LayerNorm | Use an explicit wrapper or fold immediately after its affine output. A general diagonal does not commute with normalization. Include epsilon in any proof. |
| Router, recurrent state, cache | Keep the original units across routing and shared-state boundaries unless all reads, writes and initialization are conjugated. |

The Q/K and V/O rules follow the local SiliQuant gauge conventions. The synthetic attention case uses half-split rotary pairs. Actual layouts, including interleaving, require their own pair map.

## Comparison with existing transformations

| Method | Exact transformation before rounding | Support of one coordinate |
|---|---|---|
| [SmoothQuant](https://arxiv.org/abs/2211.10438) | Reciprocal channel scaling moves range between activations and weights. Its peak rule uses a tunable exponent. | Diagonal, same support property. |
| [QuaRot](https://arxiv.org/abs/2404.00456) | Coordinated orthogonal rotations at compatible nodes, including randomized Hadamard transforms. | A dense rotation spreads the coordinate and preserves Euclidean norm. |
| [SpinQuant](https://arxiv.org/abs/2405.16406) | Learns compatible rotations with a calibration objective. | Orthogonality preserves norms. A learned matrix can mix axes. |
| Sylvester $H_{64}/8$ | Six butterfly stages. $H^TH=I$ after normalization. | A basis impulse has magnitude $1/8$ in all 64 coordinates. |
| Vertical balancing | Tied dyadic minimax rule plus covariance transport and optional identity choice. | Diagonal at a legal seam. An optional codec rotation is a separate operation. |

The benchmark implements block Hadamard baselines. It does not reproduce the training or the end-to-end pipelines of these papers.

## Shell geometry

For a unit sphere in dimension $d$, the exact Voronoi assignment to a finite set $C$ of unit vectors maximizes $\langle x,c\rangle$. A transitive orthogonal symmetry group gives cells of equal area up to measure-zero boundaries. For $C=\{\pm e_i\}$ choose the largest absolute coordinate. The minimum winning inner product is $1/\sqrt d$, attained when all magnitudes agree.

Another equal-area example is the sign cube $\{\pm1/\sqrt d\}^d$. Its cells are orthants and the winning inner product is $\|x\|_1/\sqrt d$. The scalar product code has such sign directions when all magnitudes coincide. Neither symmetry argument proves a global energy optimum in arbitrary dimension.

The deployed polar mode pairs adjacent coordinates. On each circle of radius $t$, put $n$ points at angles $2\pi(k+\phi)/n$. The Voronoi arcs have length $2\pi t/n$. Some gap of any $n$-point set is at least $2\pi/n$, so the regular polygon minimizes the worst angle, $\pi/n$. Uniform input angle gives every sector mass $1/n$. This is the equal-load condition for the contact model.

For chordal inverse-power energy with exponent $p>0$, the function $f(\alpha)=(2t\sin(\alpha/2))^{-p}$ is strictly convex on $(0,2\pi)$. Its second derivative is $pf(\alpha)(\csc^2(\alpha/2)+p\cot^2(\alpha/2))/4$. For cyclic step $k$, the mean separation is $2\pi k/n$. Jensen's inequality minimizes each step sum at uniform gaps. Summing and halving counts all unordered pairs once.

At fixed $r,t$, the maximal squared contact mismatch is $(r-t)^2+2rt(1-\cos(\pi/n))$. The same polygon has machining sagitta $t(1-\cos(\pi/n))$. Thus tolerance $\epsilon\in(0,t]$ needs at least $\max(3,\lceil\pi/\arccos(1-\epsilon/t)\rceil)$ sectors. For a twice differentiable path with $\|f''\|\le K$, linear interpolation over a step $h$ has error at most $Kh^2/8$.

For the last bound subtract the interpolant and project along the error at the evaluation point. The scalar two-point remainder is bounded by $K u(h-u)/2$ at offset $u$, hence the claim. The curvature rule gives $h\le\sqrt{8\epsilon/K}$ for $K>0$. The frozen tables minimize an approximate average cost during construction. They do not enforce a common machining tolerance.

### Exact assignment and finite distortion budget

A panel has ideal radius $t_j=s\rho_j$. For input pair $x$ with norm $r$, compute the nearest sector by rounding $n_j\arg(x)/(2\pi)-\phi_j$ modulo $n_j$. For each shell the winning code $c_j$ is independent of positive $s$. Minimize $s\rho_j^2-2x^Tc_j$ over these winners. Expanding squared distance proves this is the exact nearest point for fixed scale. At zero scale every reconstruction is zero.

For the decoded pair $\widehat x$ the following bound includes radial overload.

$$
\|x-\widehat x\|^2\le
\min_j\{(r-t_j)^2+2rt_j(1-\cos(\pi/n_j))\}.
$$

Sum 32 terms for a tile. The product of 32 chosen circles lies on the sphere of radius $\sqrt{\sum_i t_{j_i}^2}$ in 64 dimensions. A signed normalized Hadamard is an isometry, so this bound holds in either frame. An output error under covariance $H\succeq0$ is bounded by $\lambda_{\max}(H)$ times squared weight error, summed over rows by the spectral theorem.

For a rounded code with vector error at most $\eta$ from its ideal point, a bound $B$ for that point becomes $(\sqrt B+\eta)^2$ by the triangle inequality. When a numerical search can change assignments, use the measured dot-product certificate on the actual decoded pair.

A nearest scalar bracket of gap $g$ pays at most $g^2/4$ inside the bracket. Outside the table use the squared distance to the corresponding extreme.

For a fixed tile direction $c$ and target $z$, write $A=c^Tc$, $B=c^Tz$, $C=z^Tz$. The exact identity $A\|z-sc\|^2=AC-B^2+(As-B)^2$ gives the nearest stored gain to $\max(0,B/A)$ for $A>0$. Starting at RMS, repeat assignment and gain update three times, then assign again. Each exact step is non-increasing for the Euclidean objective. The joint search can stop at a local minimum.

With a covariance, score the candidate reconstructions in physical coordinates by $e^T H e$. This selects among Euclidean fits. It does not solve a general correlated nearest-point problem. The mixed encoder enumerates the three legal width assignments per pair of tiles and minimizes the sum of their scores. Cross-tile covariance terms are absent from this objective.

### Table construction and phase

For independent standard normal coordinates the pair radius has density $r e^{-r^2/2}$. Given a shell with $n$ sectors and uniform angles, mean cosine of the angular error is $\operatorname{sinc}(1/n)=\sin(\pi/n)/(\pi/n)$. For a fixed radial band the centroid radius equals the conditional mean radius times this factor.

The offline fit uses midpoint-free samples $0,0.0005,\ldots,6.9995$ weighted by that density. It allocates $4^b$ points in proportion to $\rho e^{-\rho^2/8}$ with integer rounding and minimum three. This heuristic gives more sectors to longer circles and reduces them in the tail. Ten alternating band and centroid updates follow each allocation. Repeat 40 times. Only the frozen constants enter encoding.

For shell number $j$ set $(x,y,z)=(\pi/8)((1,3,5)j+(1/2,1/2,1/2))$. Use the sign of $g=\sin x\cos y+\sin y\cos z+\sin z\cos x$ to choose $\phi_j=1/2$ if negative and 0 otherwise. This is a periodic level-set approximation used for phase selection. It gives no minimal-surface or quantization optimality theorem. The phase control finds no measurable gain here.

## Optional error diffusion and subtractive correction

For residual split $(e,f)$ in the partition of $H$ above, completing the square gives

$$
(e,f)^TH(e,f)=e^T(A-BC^{-1}B^T)e+
(f+C^{-1}B^Te)^TC(f+C^{-1}B^Te).
$$

Residuals use target minus reconstruction in this formula. After encoding the first group, add $C^{-1}B^Te$ to the remaining target. This deliberately diffuses error along correlations. The sum of incurred Schur costs equals the original regularized loss in exact arithmetic. This step is separate from the support-preserving gauge and costs a trailing solve per group.

Alternatively encode $u$ against residual $r$ in a second stream. The new squared loss is $\|r\|^2-2r^Tu+\|u\|^2$. Retain the correction only when $\|u\|^2\le2r^Tu$ and set its gain to zero otherwise. This guarantees non-increase for each block. Two streams with widths 3 and 2 cost 5.50 bits per weight including both scales.

## Formal boundary

The Lean module imports only Init. Its 23 theorems use integers with denominators cleared. For dyadic paths choose a common unit for each kind of quantity and multiply all seam factors by a common positive denominator. The equations $d v=l w$ survive this rescaling. Products and finite sums transport exactly.

| Lean declarations | Coverage |
|---|---|
| seam, dot_preserved, path_cancel, telescope | Individual products, a finite dot product, arbitrary-length paths and equal endpoints |
| support, no_drift, rounded_seam, metric_cancel | Support, scaled local perturbation, both linear terms plus the cross term and scalar metric transport |
| schur_minor, schur_diffusion, residual_drop | Two-coordinate Schur identity and scalar residual descent |
| panel_bound, pair_certificate, tile_bound, vector_bound | Radial and chord budgets, direct integer certificates, 32 pairs and finite aggregation |
| bracket_bound, gain_identity, gain_bound, best_le, chosen_bound | Quarter gap, gain projection and candidate selection |
| butterfly, sum_scale, amplification_example | Butterfly energy, finite scaling and arbitrarily large downstream gain |

The trigonometric covering proof, continuous minimization, general matrix Schur proof and numerical implementations are outside the Lean model. The theorem statements do not verify IEEE arithmetic, the encoder source or the empirical ranking.
