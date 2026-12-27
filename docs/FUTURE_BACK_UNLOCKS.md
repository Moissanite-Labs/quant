# Future-back unlocks for microscaled attention

A query coordinate of magnitude 64 contributes exactly zero to the dot product and still determines how much of the other 63 coordinates survives rounding. That is the case to run before choosing the kernel's butterfly width.

## Match the transform to the scale block

Take $q=(64,1,\ldots,1)$ and $k=(0,1,\ldots,1)$ at $d=64$. Their dot is 63. With contiguous NVFP4 blocks of 16, the first block loses fifteen ones. The remaining three retain their signal.

| Shared basis before rounding | Dot after rounding | Absolute relative error |
|---|---:|---:|
| Identity | 48.00000 | 0.2381 |
| $I_4 \otimes H_{16}$ | 58.77976 | 0.0670 |
| $H_{64}$ | 78.13476 | 0.2402 |

Here $H_d$ denotes the normalised Walsh–Hadamard transform. Local mixing reduces error 3.6×. Full-head mixing carries the outlier into all three clean blocks even as query crest falls to 1.97. For every projector $\Pi_B$ onto a scale block, require $[g, \Pi_B] = 0$ to confine the mixing. $[H_{64}, \Pi_{16}] \neq 0$. A shared row scale can still couple blocks.

Test $g=D(I_4\otimes H_{16})$ separately from the unsigned witness above. For row vectors, a post-sign $U D$ satisfies $Q(x U D) = Q(x U) D$ for every symmetric coordinatewise quantiser with sign-invariant scales. Crest, scales and paired rounded dots are identical. A pre-sign $D U$ changes which entries interfere. Only $2d$ of $2^d$ sign patterns keep a Walsh row perfectly concentrated. Pre-signs broke concentration in 256/256 trials at each tested width.

Include spikes, Walsh rows, perturbed rows and Rothaus quadratic bent vectors. For $d=4^m$,

$$
x_i = (-1)^{\sum_j i_{2j} i_{2j+1}},\qquad x U = x.
$$

Each bit pair contributes the fixed vector $(1,1,1,-1)$ under $H_4$. Both crests (peak over RMS) equal 1, refuting $\mathrm{crest}(x)\mathrm{crest}(x U)\ge\sqrt d$ for $d>1$. Use the actual invariant for nonzero inputs,

$$
|\mathrm{supp}(x)| \cdot |\mathrm{supp}(x U)| \ge d.
$$

It follows by bounding each output by $\|x\|_1/\sqrt d$ and preserving the squared norm.

## Where does another bit buy a smaller score error?

Only Q and K were rounded in eight synthetic causal heads of width and length 64. Each cell gives mean attention KL in nats and sampled ESS out of 256 fixed-history paths. The proxy samples key indices after averaging scores across heads.

| Inputs | NVFP4 | NVFP4 H16 | NVFP4 H64 | MXFP8 |
|---|---:|---:|---:|---:|
| Student $t_3/\sqrt3$ | 0.007797 / 230.9 | 0.008653 / 218.6 | 0.008420 / 220.7 | 0.0006905 / 252.9 |
| Gaussian with one random ±12 spike | 0.046275 / 86.3 | 0.051161 / 84.2 | 0.050980 / 54.2 | 0.003061 / 228.9 |

Both rotations lowered crest and increased KL. Unrotated MXFP8 ($B=32$) cut KL by 11.3× and 15.1× respectively. These are single-seed format simulations with nearest-even rounding and rational score arithmetic. Statistical readouts use floating point. GPU casts, reciprocals and scale selection need a separate parity run.

Test NVFP4 early and MXFP8 late against uniform formats and a blockwise allocation at equal byte cost. Change one block at a time on calibration rows, measure the range $R$ of the resulting score change across keys and rank promotions by reduction in the Popoviciu bound per byte. Recheck the combined allocation because errors can cancel. Reject the routing rule if held-out final-policy KL and ESS show no gain at matched cost. Record kernel latency separately.

## Benchmark gate alongside perplexity

For $p_t(i)=p_i\exp(t\delta_i-F(t))$, $F(t)=\log\sum_i p_i e^{t\delta_i}$ and $R=\max\delta-\min\delta$ on the support, $F''(t)$ is the tilted variance. Integrating with weight $1-t$ and bounding the third central moment by $R^3$ gives

$$
0 \le \mathrm{KL}(p\Vert p_1) \le R^2/8,\qquad
|\mathrm{KL}-\mathrm{Var}_p(\delta)/2| \le R^3/6,\qquad
\mathrm{Var}_p(\delta) \le R^2/4.
$$

For rational fixtures centre the perturbation, enclose $\exp(u)$ for $0\le u<26$ between its degree-24 Taylor sum and that sum plus $u^{25}/(25!(1-u/26))$. Invert endpoints for negatives and bisect the log to rational interval width below $10^{-16}$. A constant shift must give zero KL.

At a fixed history replace one layer at a time and measure each change in **final logits** across actions, with range $R_{t\ell}$. The log normaliser change lies between the extreme logit changes, hence for $\rho=\pi'(\mathrm{path})/\pi(\mathrm{path})$,

$$
|\log \rho| \le \sum_t \sum_\ell R_{t\ell},\qquad
\mathrm{ESS}_{\rm fraction}=1/\mathbb E_\pi[\rho^2]=e^{-D_2(\pi'\Vert\pi)}.
$$

Report the sample count $(\sum_i\rho_i)^2/\sum_i\rho_i^2$ separately. Route replay leaves continuous score errors intact. Adding internal attention KLs misses downstream propagation.

## PC-WSC and distance to a decision

For symmetric $H_a = H + a I$, the spectral-norm distance to singularity is $\min_i|\lambda_i(H)+a|$. Compare perturbations to that distance before trusting inertia. For fixed scales the analogous scalar distance is to the nearest rounding midpoint. Recompute it if the scale changes. For argmax the boundary is $\Delta_{\mathrm{margin}} = z_{(1)} - z_{(2)} = 0$ and the distance in the infinity norm is half the gap. Count crossings separately from KL because a distribution can move without changing its winner.
