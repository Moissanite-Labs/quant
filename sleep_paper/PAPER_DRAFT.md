# Sleep-derived consolidation operators for neural networks

## From synaptic homeostasis and REM unlearning to Woodbury–Tikhonov spectral filtering

Ahraz Arifuddin · Foundation-0 and Moissanite-Labs · December 2026

[Research draft (PDF)](PAPER_DRAFT.pdf) · [Evidence ledger](EVIDENCE_LEDGER.md) · [Source](PAPER_DRAFT.tex)

**Abstract.** Reducing replay error can leave the matrix used to decode it singular in storage. A signed rotation can lower the peak which sets the quantisation range. Under isotropic replay noise the optimal pressure then falls with the square of the peak, whereas the storage threshold for a positive pivot can stay exactly where it was. We derive the crossover, including the case in which the constrained risk has an infimum but no minimiser. We calculate the minimum bit budget that keeps specified decisions and makes each required label attainable, and the exact cost of refusing a compensating edit on a protected subspace. In 5,760 integer reductions, omitting the carry bits changed 3,337 winner sets. In an earlier proof-generation experiment, replay improved first attempts while reducing the number of problems solved in four attempts. The first discrepancy is explained entirely by arithmetic. The second asks what a consolidation objective ought to reward.

## 1 What should survive sleep?

If two changes to a network cancel on the inputs we use to measure them, how much of either change can we afford to forget? Even a perfect record of their individual magnitudes leaves out the quantity which answers the question. For a calibration matrix $`X`$, write $`H=X^\top X`$ and $`\lVert E\rVert_H^2=\mathop{\mathrm{tr}}(EHE^\top)`$. The cost of retaining the sum contains
``` math
\lVert E_1+E_2\rVert_H^2-\lVert E_1\rVert_H^2-\lVert E_2\rVert_H^2
 =2\mathop{\mathrm{tr}}(E_1HE_2^\top).
```
One edit can occupy precisely the channels the other leaves vacant and still undo it. If their nonzero responses cancel exactly, removing either edit increases the error.

Synaptic homeostasis suggests an opportunity to reduce accumulated strength during sleep [1]. Reverse learning suggests an opportunity to weaken a particular association [2]. To translate either suggestion we have to specify which responses we want back upon waking. A layer can reproduce every calibration response, lose a routing decision on a new input and still have a smaller norm. Our use of sleep denotes an interval in which previously acquired changes can be revised against stored evidence. The biological hypotheses supply the questions. All thresholds below follow from the stated operators and error models.

### 1.1 Related work

The dreaming dynamics analysed by Stojnic [3] and the quadratic filter below share a resolvent. Haynsworth’s inertia formula [4] explains why a positive retained block alone tells us too little about the full system. Our application concerns the cost of forbidding the very continuation which produces the Schur complement [5, 6].

A correspondence between two representation spaces is already a substantive assumption. Balasubramanian et al. [7] study capability transfer through linear subspace alignment. Zheng’s *Identifiable Key* (*ikey*) estimates a map without paired observations [8]. Syrota et al. study identifiability for unpaired representations separately [9]. Ide’s work on weight edit files [10] distinguishes rotating a hidden-state change from training on differences in next-token distributions. Even an exact orthogonal correspondence leaves open whether successive layers preserve the transported span. Zhou et al. [11] study how representations evolve along reasoning trajectories. A single tangent or a single endpoint can miss an excursion out of that span.

Jang, Kim and Ahn [12] combine pair representations in a common space for co-folding. Here the relevant question about combining representations is whether the metric makes their cross term observable. The applications and evidence differ. Xu’s FERN-Looped-LM [13] keeps a frozen bank alongside a live window, whereas EvolvingInfra [14] decouples shared key–value memory from serving workers. Both make the accounting unit consequential. Reserving a page, retaining a state and recovering a decision have different costs. In post-training, Partridge et al. [15] use teachers penalised for length and distil them on policy in *Nibbling*. Section 5.3 isolates a sign problem which can arise whenever a priced reward is centred within a group.

## 2 Which change costs nothing?

Write a weight column as $`w=t+u`$, where $`t\perp u`$ and $`Hu=0`$. Replacing $`u`$ by $`\gamma u`$, $`0\le\gamma<1`$, leaves $`Xw`$ unchanged and releases $`(1-\gamma^2)\lVert u\rVert^2`$ in squared norm. Shrinking the entire column costs $`(1-\gamma)^2t^\top Ht`$ in calibration loss. After $`k`$ repetitions the unobserved contribution is $`\gamma^k u`$ provided the decomposition stays fixed. A mode with a small positive eigenvalue already lies outside this guarantee.

A hard spectral cut can increase a coordinate even as it decreases length. Projecting $`(1,1)`$ onto the line through $`(2,1)`$ produces $`(6/5,3/5)`$. One coordinate had been held down by the very component we removed. In the earlier hard-cut experiment [16] the largest absolute weight rose from $`1.4141`$ to $`2.2969`$ as the Frobenius norm fell. This observation motivates a smooth transfer function. Smoothness alone cannot bound individual coordinates by their previous values.

### 2.1 Unlearning, timing and clearance

An association can also be weakened selectively. Under $`W'=W-\eta uu^\top`$, an orthogonal memory keeps its field and the energy $`-x^\top W x/2`$ of $`u`$ rises by $`\eta\lVert u\rVert^4/2`$. To see the limitation, take three mutually orthogonal bipolar memories $`a,b,c`$ of length $`n`$, set $`W=aa^\top+bb^\top+cc^\top`$ including the diagonal, and let $`u`$ be their componentwise majority. Each memory has overlap $`n/2`$ with $`u`$ since the four sign patterns up to global reversal occur equally often. At a two-to-one vote the aligned field of $`u`$ falls to $`n(1/2-\eta)`$, while the least aligned field of a memory is $`n(1-\eta/2)`$. Thus
``` math
1/2<\eta<2
```
makes a mixture field strictly negative and keeps all memory fields strictly positive. Endpoint ties require a convention. The increase in the energy gap between mixture and memory is still $`3\eta n^2/8`$ beyond the interval [17]. This is a fixed-point calculation for this memory set. It gives no dose for a transformer.

Disjoint replay slots remove a temporal cross term because their indicator vectors have disjoint support. If $`r`$ slots each occur $`Kr`$ times, their Gram matrix is $`KrI_r`$. The same two updates can interact once their weights coexist. Under periodic clearance $`z_{k+1}=\beta(z_k+d)`$ with $`0<\beta<1`$, the residual tends to $`\beta d/(1-\beta)`$ by summing a geometric series. Pulses alone need never recover an association. Under a separate scheduling cost $`\alpha T+\beta/T`$ with positive coefficients, the excess over the optimum is $`\alpha(T-\sqrt{\beta/\alpha})^2/T`$. The preferred interval depends on the price assigned to interruption [18].

Several other proposed sleep schedules [18] can be distinguished without assigning a biological timescale to a training step. If a fraction $`\eta`$ of a cycle is available for sleep and wake drift costs $`wd(1-\eta)/(c\eta)`$ while sleep costs $`\kappa\eta`$, positive parameters give $`\eta_*=\min(1,\sqrt{wd/(c\kappa)})`$ by differentiation. If a switch must traverse a hysteresis gap $`h`$ at increments of at most $`\Delta>0`$, it takes at least $`\lceil h/\Delta\rceil`$ steps. A graph Laplacian $`L_G`$ charges $`\sum_{\{i,j\}}w_{ij}(x_i-x_j)^2`$ for local disagreement and leaves an entire constant component unobserved. Frequency, switching and locality each constrain a different part of the update.

### 2.2 Continuous pressure and the calibration metric

**Proposition 1** (Woodbury–Tikhonov filter). For $`a>0`$ and $`0\le\gamma\le1`$, the unique minimiser of $`\mathcal L(Z)=\lVert Z-W\rVert_H^2+a\lVert Z-\gamma W\rVert_F^2`$ is
``` math
Z_*=W(H+\gamma a I)(H+aI)^{-1}.
```
For $`\Delta=Z-Z_*`$ the excess is $`\lVert \Delta\rVert_{H+aI}^2`$. On a mode $`\lambda\ge0`$ the multiplier $`F=(\lambda+\gamma a)/(\lambda+a)`$ satisfies
``` math
\frac{(1-\gamma)^2a}{4}-\lambda(1-F)^2
 =\frac{(1-\gamma)^2a(\lambda-a)^2}{4(\lambda+a)^2}.
```

*Proof.* The normal equation $`Z_*(H+aI)=W(H+\gamma a I)`$ cancels the mixed term upon expansion. Strict positivity follows from $`a>0`$. Substitution of $`F`$ and collection over the common denominator give the last identity. ◻

At $`\gamma<1`$ the largest possible distortion per unit squared signal occurs at $`\lambda=a`$. At $`\gamma=1`$ all modes tie. The identity $`(H+aI)X^\top=X^\top(XX^\top+aI)`$ lets us perform the solve in replay coordinates. For a pattern Gramian $`G`$ the dreaming operator $`n(1+t)(G+aI)^{-1}G/t`$, $`a=n/t`$, has the same spectral dependence up to scale at $`\gamma=0`$ [3, 17]. The ceiling constrains a chosen pressure. Selecting it requires specifying the origin of the noise.

Freezing the layer by taking $`\gamma=1`$ leaves every unobserved component intact. Estimating $`H`$ by zero instead makes the filter $`\gamma W`$. On a true mode $`\lambda>0`$ and per unit signal, using the true curvature instead of this blind shrinkage saves $`(1-\gamma)^2\lambda^2(\lambda+2a)/(\lambda+a)^2`$ in calibration loss. This comparison assumes access to the relevant curvature. It does not establish that the estimate from a short replay is accurate.

For a Gaussian source with independent modal variances $`\lambda_i`$, squared-error reverse water filling at level $`\theta`$ assigns $`\tfrac12[\log_2(\lambda_i/\theta)]_+`$ bits to each positive mode. Differentiating the active cost $`\lambda_i4^{-b_i}`$ equalises the residuals. The filter $`\lambda/(\lambda+a)`$ instead follows by minimising $`(1-F)^2\lambda+F^2 a`$ for a scalar observation with uncorrelated additive noise. A hard allocation and a soft estimate solve different problems. No metabolic or erasure energy follows from either calculation.

## 3 When better replay loses a pivot

### 3.1 Where the error enters

Suppose $`\mathbb Eww^\top=sI`$, $`s>0`$, and $`y=Xw+e_b`$ with $`\mathbb Ee_bw^\top=0`$ and $`\mathbb Ee_be_b^\top=v_b I`$. Use the decoder $`\hat w_a=(H+aI)^{-1}X^\top y`$. In an eigenbasis of $`H`$ the error is $`((X^\top e_b)_i-aw_i)/(\lambda_i+a)`$. The two numerator terms have zero cross moment and the first has second moment $`v_b\lambda_i`$. Consequently, for $`a_*=v_b/s>0`$,
``` math
R(a)=\mathbb E\lVert X(\hat w_a-w)\rVert^2
     =\sum_{\lambda_i>0}\frac{\lambda_i(sa^2+v_b\lambda_i)}{(\lambda_i+a)^2},\tag{1}
```
``` math
R(a)-R(a_*)=\sum_{\lambda_i>0}
 \frac{s\lambda_i^2(a-a_*)^2}{(\lambda_i+a)^2(\lambda_i+a_*)}.\tag{2}
```
The second line follows by subtraction of the two risks. Any positive mode gives uniqueness. Integrating the square of a centred uniform error of width $`2A_{\max}2^{-b}`$ gives
``` math
a_*(b)=\frac{A_{\max}^2}{3\,4^b s}.
```
Removing a bit quadruples this optimum at fixed range. Putting the same noise on the weights before filtering replaces $`v_b\lambda_i`$ inside the parentheses of (1) by $`v_b\lambda_i^2`$. Each positive mode now prefers $`v_b\lambda_i/s`$ [5]. Even perfect knowledge of the noise variance would leave us with different answers.

### 3.2 The rounding cell

Use entrywise nearest storage $`Q`$ on a finite symmetric grid with saturation, ties to even rank and zero at rank zero. For a positive code $`c`$ consider
``` math
H_d=\begin{pmatrix}c+d&c-d\\c-d&c+d\end{pmatrix},\quad
 0<d\le c,\qquad d_*=\tfrac12\min(g_-,g_+),
```
where $`g_-,g_+`$ are the adjacent gaps and a missing successor is at infinity. The eigenvalues are $`2c,2d`$. The smaller stored eigenvalue $`Q(c+d)-Q(c-d)`$ vanishes for $`d<d_*`$ and at equality when the rank of $`c`$ is even. It cannot be negative. A negative pivot requires another configuration. For predecessor gap $`g=g_-`$ and $`c\ge2g`$ take diagonal $`c-3g/4,c+g/4`$ and cross entry $`c-3g/8`$. The determinant falls from $`cg/4-21g^2/64>0`$ to $`-cg`$ on the grids in Table 1 [19].

| Grid | Precision $`p`$ | Minimum exponent $`L`$ | $`c=2^e`$ | Other $`c`$ |
|:---|---:|---:|---:|---:|
| E2M1 | 2 | 0 | $`2^{e-3}`$ | $`2^{e-2}`$ |
| E5M2 | 3 | $`-14`$ | $`2^{e-4}`$ | $`2^{e-3}`$ |
| E4M3 | 4 | $`-6`$ | $`2^{e-5}`$ | $`2^{e-4}`$ |
| BF16 | 8 | $`-126`$ | $`2^{e-9}`$ | $`2^{e-8}`$ |
| FP16 | 11 | $`-14`$ | $`2^{e-12}`$ | $`2^{e-11}`$ |
| FP32 | 24 | $`-126`$ | $`2^{e-25}`$ | $`2^{e-24}`$ |
| FP64 | 53 | $`-1022`$ | $`2^{e-54}`$ | $`2^{e-53}`$ |
| INT2, INT3, INT4 | — | — | $`\Delta/2`$ | $`\Delta/2`$ |

Table 1. Half-gaps for gradual underflow and nearest storage. Here $`e=\lfloor\log_2 c\rfloor`$ and the last two columns apply above the minimum normal.

Within a normal binade the spacing is $`2^{e-p+1}`$. Just below its left endpoint the spacing halves except at the minimum normal, where gradual underflow fixes $`d_*=2^{L-p}`$ down to the first positive code. Above the floor the critical condition number $`c/d_*`$ lies in $`(2^p,2^{p+1}]`$. On the uniform part of the grid it is twice the positive rank, including integer spacing $`\Delta`$. Scale and location matter even at a fixed bit count.

**Theorem 2** (Replay and storage). Require $`Q(H_d+aI)-\epsilon I\succ0`$ for $`\epsilon\ge0`$. If the undamped block is safe, every nonnegative shift is safe. Otherwise take the first rank $`k`$ for which $`q_k>Q(c-d)+\epsilon`$. If there is none, no shift works. In the remaining case put
``` math
h=\frac{q_{k-1}+q_k}{2}-c-d,\qquad C=\mathbf{1}_{\{k\ \mathrm{even}\}}.
```
The risk optimum survives storage exactly when
``` math
A_{\max}^2>3s4^b h
 \quad\text{or}\quad
 \bigl(A_{\max}^2=3s4^b h\ \text{and}\ C=1\bigr).
```
The infimal excess is (2) evaluated at $`\max(a_*,h)`$.

*Proof.* The cross entry stays fixed. The first safe diagonal is reached at the midpoint if the upper rank is even, and immediately above it otherwise. Substituting $`a_*`$ gives the comparison. For $`a\ge a_*`$ every factor $`(a-a_*)/(\lambda_i+a)`$ increases, so the infimal admissible pressure above the optimum gives the infimal excess. ◻

At an excluded midpoint a clamp to $`h`$ still fails. For tick size $`\tau`$ the first safe tick is $`\tau\lceil h/\tau\rceil`$ if included and $`\tau(1+\lfloor h/\tau\rfloor)`$ otherwise. In E2M1 at $`c=2`$, $`d=1/8`$, $`\epsilon=0`$, the infimum $`3/8`$ is excluded. With $`s=A_{\max}=1`$ and $`b=2`$ the risk penalty approaches $`738973/7376460`$ from above [20]. This is the price of constraining an exact decoder. Inverting the rounded matrix would change the risk itself.

For several independent blocks take the largest floor and test equality on every block attaining it. More generally the diagonal of $`Q(H+aI)`$ moves monotonically in the semidefinite order. A search of diagonal midpoints therefore suffices with an actual definiteness test at each candidate, including simultaneous ties. For comparison, strict positivity against every symmetric perturbation of spectral norm at most $`\rho`$ holds exactly when the least eigenvalue exceeds $`\rho`$. The Rayleigh quotient gives sufficiency and a negative rank-one perturbation on a lowest mode gives necessity. This unrestricted Wilkinson perturbation ball and entrywise storage have different boundaries.

### 3.3 What a signed Walsh transform changes

Rotate the replay rows and the design together so that $`H`$ stays fixed. Let $`H_W`$ be the normalised Walsh–Hadamard matrix of order $`d`$ and $`D`$ a diagonal of independent uniform signs. We now use $`d`$ for dimension. The fast Walsh–Hadamard transform (FWHT) evaluates $`H_W D x`$. For unnormalised Walsh rows $`r_i`$,
``` math
A'^2=\frac1d\max_i(r_i D x)^2,\qquad
 b'_{\rm crit}-b_{\rm crit}=\log_4\frac{A'^2}{A^2},
 \quad A=\lVert x\rVert_\infty,\quad b_{\rm crit}=\log_4\frac{A^2}{3sh}.
```
Here $`A,h>0`$ and we calibrate the replay width separately to each peak. Comparing $`\max_i(r_i D x)^2`$ with $`d A^2`$ decides shrinkage or inflation for the realised signs. A single nonzero coordinate shrinks by $`\sqrt d`$ in amplitude. Equal magnitudes already attain the smallest possible peak at fixed energy. In four dimensions half the signs double the peak of $`(1,1,1,1)`$ and half leave it unchanged. Even $`(3,1,1,1)`$ can keep its peak.

There is also an exact statement in expectation, for a different statistic. Put $`S=\lVert x\rVert_2^2`$ and $`L_4=\lVert x\rVert_4^4`$. In the fourth moment of one output, a sign appearing an odd number of times kills the term. The surviving terms contribute $`(L_4+6\sum_{i<j}x_i^2x_j^2)/d^2`$. The spatial mean square is fixed at $`S/d`$. Subtracting its square gives [21]
``` math
\mathbb E_D\mathop{\mathrm{Var}}_i\bigl((H_W D x)_i^2\bigr)
 =\frac{2(S^2-L_4)}{d^2}.\tag{3}
```
This improves on the original spatial variance exactly when $`(d+2)L_4>3S^2`$. A diagonal sign change alone preserves every magnitude and can already send the variance of the signed values to zero by aligning equal magnitudes. Neither variance determines the realised peak.

For the E2M1 block above choose $`b=2`$ and $`s=1/9`$, so the critical squared peak is two. Rotating $`(2,0,0,0)`$ sends the squared peak from four to one for all sixteen signs. The optimal pressure now loses the pivot. Of the sixteen rotations of $`(1,1,1,1)`$, eight recover it. On twenty seeded four-vectors with entries uniform in $`\{1,\ldots,8\}`$ the peak fell 96 times, rose 184 times and tied 40 times over all signs [20]. If we rotate the columns of the design instead, the Gram matrix changes basis and the storage test must be repeated.

## 4 What does a bit buy?

### 4.1 Decisions at a given input

Take affine scores and append one to $`x`$ for the bias. Suppose the coefficients have independent closed error intervals of radii $`\delta_{ik}(b)`$. Write $`m_{ij}(x)`$ for the original gap from the strict winner $`i`$ to rival $`j`$. All allowed errors preserve the strict winner precisely when
``` math
m_{ij}(x)>B_{ij}(x;b),\qquad
 B_{ij}(x;b)=\sum_k |x_k|(\delta_{ik}(b)+\delta_{jk}(b))
 \quad(j\ne i).\tag{4}
```
The triangle inequality suffices. For necessity, move the two rows to opposite corners using the signs of $`x_k`$ [19]. One bad query disproves a guarantee for all queries even when the same error helps on other inputs.

If each class takes the maximum over several pieces, compare the maximum of the winning class’s lower scores to the maximum of all competing upper scores. Those endpoints are simultaneously attainable for independent rows. For an exact top tie set every pair in the set must have zero possible differential error, and the outside inequalities must remain strict. Correlation can change necessity completely. Scores $`(1,0)`$ admit a reversal with independent unit intercept errors, yet adding any common offset preserves the gap.

In a four-coordinate example [19] take $`x=(3,-1,-1,-1)`$, $`8w_1=(-22,-16,-8,14)`$ and $`8w_2=(-20,2,-6,18)`$. The margin is $`9/4`$. Storing the rows at unit scale in either E2M1 or INT4 gives margin $`-1`$. Applying the normalised Sylvester transform to the input and both rows before storage gives margin $`2`$. The measured absolute-error bound falls from $`13/4`$ to $`7/4`$, crossing the original gap. A centred Walsh row gives the reverse warning about peaks. It concentrates on a single output, despite having zero mean.

### 4.2 Decisions somewhere

A quantiser choosing the nearest level $`q_i`$ selects a slope of $`\max_i(q_i x-q_i^2/2)`$. The potential is continuous even though the selected level jumps. In a general scalar envelope $`f(x)=\max_i(a_i x+c_i)`$ the strict pieces correspond to uniquely labelled upper vertices of the points $`p_i=(a_i,c_i)`$. The edges give the switches. Two identical copies need separate treatment since deleting either copy changes nothing and deleting both can remove a region.

**Theorem 3** (Unequal boxes and the cost of a certificate). Give piece $`j`$ a compact rectangular coefficient set $`K_j`$ centred at $`p_j`$. Allow the pieces to move independently. Piece $`j`$ remains a strict winner somewhere under every perturbation if and only if
``` math
K_j\cap\left(\mathop{\mathrm{conv}}\!\bigcup_{i\ne j}K_i+\{(0,t):t\le0\}\right)=\varnothing.
 \tag{5}
```
For equal square radii $`r`$ and at least one rival this becomes $`r<\delta_j`$, where
``` math
\delta_j=\tfrac12\mathop{\mathrm{dist}}_\infty\bigl(p_j,\mathop{\mathrm{conv}}\{p_i:i\ne j\}+\{(0,t):t\le0\}\bigr).
```
For finite bit menus $`\mathcal D_i`$ and positive integer costs $`w_i`$, let $`\mathcal F`$ require (4) on a specified finite set of strict decisions and (5) on each required piece. Then a robust allocation exists exactly for $`T\ge T_{\min}^{\rm cert}`$, where
``` math
T_{\min}^{\rm cert}=
 \min_{\substack{b\in\prod_i\mathcal D_i\\ \mathcal F(b)}}\ \sum_i w_i b_i,
 \qquad \min\varnothing=+\infty.\tag{6}
```

*Proof.* An intersection expresses one admissible target as a mixture of moved rivals with possible downward slack. Average multiple contributions from the same box within it. The resulting simultaneous perturbation dominates the target at every input. Conversely, strict separation gives a normal with nonnegative last component because the rival set contains a downward ray. A horizontal strict separator can be tilted up slightly by compactness of the boxes. Rescale to $`(x,1)`$. This one $`x`$ works for every allowed perturbation. For equal squares the two sides can each move half the minimum displacement, and the triangle inequality rules out an earlier contact [21].

For a constructive calculation let $`r_i(b_i)`$ be unequal square radii. On either half-line, the existence test for piece $`j`$ reduces to intersecting the strict linear inequalities
``` math
(a_j-a_i)x+c_j-c_i>(1+|x|)(r_i+r_j),\qquad i\ne j.
```
Keep a vector $`z`$ of pairwise sums, initially zero. Let $`D_k(z)`$ be the least cost after $`k`$ groups, with $`D_0(0)=0`$ and all other initial costs infinite. For the vector $`v_k(b)`$ contributing $`r_k(b)`$ to every incident pair and zero elsewhere, update
``` math
D_k(z)=\min_{b\in\mathcal D_k}
 \bigl[D_{k-1}(z-v_k(b))+w_k b\bigr].
```
Equal states have exactly the same feasible continuations. Induction proves optimality and retaining a minimising predecessor reconstructs the allocation. Filter final states by the two tests and take the least cost. Rectangles can retain separate slope and bias sums. The minimum witness fits every larger budget and no cheaper witness can pass. The state count can be exponential. ◻

Consider $`-x,1/8,x`$ at the two queries $`\pm3/8`$, with weights $`(4,3,2)`$, scales $`(3/2,1,1)`$ multiplying $`2^{-b_i}`$ and menu $`\{1,2,3,4,6\}`$. The two queries cost 36 at $`(4,4,4)`$. Keeping the middle piece attainable as well costs 40 at $`(4,4,6)`$. Replacing every radius by the largest costs 54 at $`(6,6,6)`$. In twenty instances the additional exposure constraint raised the price three times, while the common envelope raised it fourteen times. Direct enumeration of all 2,500 assignments agreed with the dynamic programme, including rejection below each threshold [20].

A switch can move without removing either label. For $`0,x`$, adding $`1/8`$ to the constant changes the decision at $`1/16`$. And $`x_+-(x-1)_+`$ loses slope at one, so no single convex upper envelope describes it. Claims about arbitrary nonlinear networks would require the missing activation regions and the dependence between their errors.

The radius is also a testable ranking rule. On twenty sets of twelve squared-error scores, independent rounding of slopes and biases removed 70 strict labels in E4M3 and 168 in INT4. Given the actual count of losses on each seed, selecting the smallest radii located 43 and 141 respectively, against 13 and 120 for the smallest coefficient magnitudes [21]. This test supplied the count to both rules. Pruning the rounded envelope to its strict vertices after merging duplicates introduces no further error, but it cannot recover a deleted label.

### 4.3 Recovery bits, carries and memory pages

A bit reserved for alignment may never reduce a reconstruction error. Suppose we observe $`Mx\bmod 2^L`$ for an unrestricted integer input and a full-column-rank integral map with Smith form $`PMQ=\binom{\operatorname{diag}(s_i)}{0}`$. With $`f_i=v_2(s_i)`$, put $`r_i=(L-f_i)_+`$. Here $`L\ge1`$. Since $`P,Q`$ are unimodular and odd factors invert modulo powers of two, the exact lattice of invisible differences is
``` math
Q\operatorname{diag}(2^{r_i})\mathbb Z^n.
```
It determines $`\min_i r_i`$ common low bits. A column $`2^{r_i}Qe_i`$ attaining this minimum has an odd component before scaling and witnesses sharpness. For an integral readout $`C`$ the recovered precision up to $`L`$ is $`\min\{L,\min_i(r_i+v_2(CQe_i))\}`$, with vector valuation the least component valuation and $`v_2(0)=\infty`$. Thus a positive common target $`t`$ needs $`L\ge t+\max_i f_i`$. These are inverse guarantees [22]. Forward accumulation has a different obstruction.

For $`k`$ unsigned $`b`$-bit terms aligned by shifts $`d_i=e_i-\min_j e_j`$ put $`f=\max_i d_i`$. All maximal codes can occur together. The least lossless accumulator therefore has width
``` math
B_{\rm acc}=\operatorname{bitlength}\left((2^b-1)\sum_i2^{d_i}\right)
 =b+f+g,\qquad 0\le g\le\lceil\log_2 k\rceil.
```
Bound $`\sum_i 2^{d_i}`$ between $`2^f`$ and $`k2^f`$ to obtain the interval. Nonnegativity protects every partial sum. The largest Smith order of the diagonal alignment map is $`f`$ as well, since its entries are powers of two. Two inputs observed through their sum and difference have Smith factors $`1,2`$. Recovering six low bits of both inputs requires seven observed bits even before we consider forward overflow. With two-bit terms and no shifts the scores $`(4,4,3)`$ become $`(0,0,3)`$ modulo four. The tie survives between the first two scores but both lose the decision.

| Width     | Any wrap | Changed winner set | Changed top tie |
|:----------|---------:|-------------------:|----------------:|
| $`b+f`$   |    5,003 |              3,337 |             153 |
| $`b+f+g`$ |        0 |                  0 |               0 |

Table 2. Unsigned accumulation against exact coded scores. A change counts any difference in the complete set of winners. Of 5,760 inputs, 371 had tied maxima.

Table 2 uses twenty seeds, three scores, $`b\in\{2,3,4\}`$ and shifts $`(0,0,0)`$, $`(0,1,1)`$, $`(0,1,2)`$ or $`(0,2,2,2)`$, with 24 draws of independent uniform codes per cell [20]. The guarantee starts after encoding. It gives no protection against a changed winner during encoding.

Subtracting mandatory widths $`\ell_i`$ from a capped allocation leaves capacity $`T-w\cdot\ell`$ and caps $`U_i-\ell_i`$. For the resulting nonnegative integer simplex write $`C_U(T)`$ for its count, $`W=\sum w_i`$ and $`d_S=\sum_{i\in S}w_i(U_i+1)`$. Inclusion and exclusion of translated orthants gives the capped volume
``` math
V_U(t)=\frac{\sum_{S}(-1)^{|S|}(t-d_S)_+^n}{n!\prod_i w_i},
 \qquad V_U(T+1)\le C_U(T)\le V_U(T+W).
```
Indeed each admissible lower corner owns a unit cell. Flooring covers the first simplex up to a null boundary and each cell fits the second. A strict integer cut uses $`T-1`$. The identical translations applied to the uncapped count give the exact capped count. If a continuous solution saturates an integer budget, rounding down wastes at most $`W-1`$ units on contiguous menus. With maximal gaps $`g_i`$ the same argument bounds waste by $`\sum_i w_i g_i-1`$. For positive costs $`c_i4^{-b_i}`$, rounding each continuous optimum down within its menu also gives a discrete to continuous optimum ratio below $`4^{\max_i g_i}`$ [22].

For the simpler task of minimising separable distortion, retain the least loss at each exact spend and add $`c_i4^{-b_i}`$ as each legal level is appended. In a separate 32-layer simulation with menus $`\{2,3,4,8\}`$ and budgets of $`2.25,2.5,3,4`$ bits per weight, nearest rounding exceeded capacity in 22 of 80 plans. Integer allocation never exceeded capacity and left 471 of 481,139 units unused [22]. Discarding a state solely for having larger distortion would be unsafe in (6) because that state might still have the only acceptable rival margins.

For a key–value cache take prompt length $`p_i`$, nonnegative growth $`d_i`$ per tick, horizon $`H_0`$, page length $`P_0`$ and cost $`s_i`$ per page. Without release or sharing the terminal reservation $`w_i=s_i\lceil(p_i+H_0 d_i)/P_0\rceil`$ dominates every preceding tick. Admission is the binary case. With equal value per request the cheapest prefix maximises count by exchange. If another request remains, fractional admission gains the unused capacity divided by the next price, strictly less than one request. In 1,280 synthetic windows nearest rounding overflowed 634 times. Whole-page admission never overflowed [22]. Eviction and shared prefixes would change the feasible set.

## 5 The cost of keeping an input unchanged

Let $`P`$ project orthogonally onto a protected span and $`N=I-P`$. Suppose each base layer preserves that span. An edit $`E`$ preserves invariance precisely when $`NEP=0`$. To agree pointwise on the span after every word of edited layers we need $`EP=0`$ at each layer. Necessity follows from words of length one. Sufficiency follows by induction because every common intermediate vector stays in the span. Doubling a vector on an invariant line illustrates the distinction.

For a proposed square edit $`X`$ the nearest pointwise repair in Frobenius norm is $`XN`$. Requiring its output to avoid the protected span as well gives $`NXN`$. With protected dimension $`u`$ and complement dimension $`n`$, the first choice retains $`un`$ more coefficients, recovers exactly $`\lVert PXN\rVert_F^2`$ in squared proposal norm and gains $`\dim(\operatorname{im}(XN)\cap\operatorname{im}P)`$ in rank by rank–nullity. Both methods have the same rank ceiling $`\min(r,n)`$ under a proposal rank cap $`r`$ [6].

In a ten-write test on 64-dimensional sign keys with 16 protected axes, both pointwise projections had zero drift after every prefix. The right projection preserved more of the target in all twenty seeds. Its mean final fidelity was $`.829713`$ against $`.623281`$ for two-sided masking, measured as one minus the mean squared error per component. Yet later writes changed earlier responses more, with mean squared changes $`.057408`$ against $`.043126`$ [6]. Which directions are available to correct the next error depends on which ones we spent protecting the last.

**Theorem 4** (Protected continuation). Use input coordinates adapted to $`P`$ and a metric $`M=\left(\begin{matrix} A&B\\B^\top&D\end{matrix}\right)\succeq0`$ with $`A\succ0`$. For a row written as a column $`(x,y)`$ define $`U=A^{-1}B`$ and $`S_D=D-B^\top U`$. Then
``` math
q_M(x,y)=y^\top S_D y+\lVert x+Uy\rVert_A^2,\tag{7}
```
``` math
\mathop{\mathrm{In}}(M)=\mathop{\mathrm{In}}(A)+\mathop{\mathrm{In}}(S_D),
```
``` math
q_M(0,y)-\min_x q_M(x,y)=\lVert Uy\rVert_A^2=y^\top B^\top A^{-1}B y.\tag{8}
```
Here $`\lVert z\rVert_A^2=z^\top Az`$ for columns. Right projection and the optimal continuation agree for a given $`y`$ iff $`By=0`$, and for every $`y`$ iff $`B=0`$, equivalently $`U=0`$.

*Proof.* Expanding the square restores $`2x^\top By`$ and cancels the term subtracted from $`D`$. The change $`(x,y)\mapsto(x+Uy,y)`$ is an invertible shear, so congruence preserves the positive, negative and zero indices [4]. The free minimum occurs at $`x=-Uy`$. Right projection sets $`x=0`$. Strict positivity of $`A`$ gives both equivalences. ◻

With the mask in place the protected input has zero drift. Equation (8) prices the improvement we declined. If we take the lift instead, the same quantity measures the protected component we introduced. For $`A=1`$, $`B=(1,-1)`$ and $`D=9I`$, the complement directions $`(1,1)`$ and $`(1,-1)`$ cost zero and four respectively. Neither the norm of an edit nor the presence of a cross block distinguishes them.

For a singular pivot, nonnegativity of $`q_M(tz,y)`$ for both signs of $`t`$ forces $`z^\top B=0`$ whenever $`Az=0`$. The range inverse then gives the same split, with lifts unique modulo the kernel. A discrete codebook contributes the squared distance from the lift to the allowed set in the pivot metric. For unit diagonal and cross entry $`3/4`$, fixing $`y=1`$ leaves a quotient of $`7/16`$. Choosing $`x=0,-1,1`$ gives costs $`1,1/2,7/2`$ respectively. Even the sign of the continuation matters.

For two output and input metrics $`L=F^\top F`$ and $`G=TT^\top`$, whiten each edit as $`Y_i=FE_iT`$. The mixed term is $`2\langle Y_1,Y_2\rangle_F`$, bounded in magnitude by $`2\lVert Y_1\rVert_F\lVert Y_2\rVert_F`$. Equality can occur with either sign. Under additional geometry there is a sharper signed statement [6]. Suppose the whitened edits are square, $`Y_1=H_1\succeq0`$, $`Y_2=J_1`$ symmetric with at most $`b`$ positive eigenvalues and $`c\ge1`$. Then
``` math
2\mathop{\mathrm{tr}}H_1+2c\mathop{\mathrm{tr}}J_1-\lVert H_1+J_1\rVert_F^2
 \le \operatorname{rank}H_1+c^2 b.
```
Indeed let $`V`$ be the positive spectral space of $`J_1`$ and $`Z`$ the projection of $`\operatorname{im} H_1`$ onto $`V^\perp`$. The matrix $`M=cP_V+P_Z`$ dominates the identity on $`\operatorname{im} H_1`$ in quadratic form and satisfies $`\mathop{\mathrm{tr}}(J_1M)\ge c\mathop{\mathrm{tr}}J_1`$. Expand $`\lVert H_1+J_1-M\rVert_F^2\ge0`$ and bound $`\lVert M\rVert_F^2`$ by the right side. Disjoint projectors $`H_1=P_Z`$, $`J_1=cP_V`$ with $`\dim V=b`$ attain equality.

### 5.1 When does block damping improve conditioning?

Write $`m,L`$ for the extreme eigenvalues of an undamped $`H`$ and $`\ell,u`$ for those of $`H+\Lambda\succ0`$. For $`t>0`$ the block penalty improves the spectral condition number over $`tI`$ exactly when
``` math
u(m+t)<\ell(L+t).\tag{9}
```
Cross multiplication gives the boundary and equality gives a tie. One trace-matched choice for an $`n`$-dimensional positive definite $`H`$ uses its pivot $`A_0`$ and Schur complement $`S_0`$,
``` math
g(z)=\frac{(L-z)^2}{z+t},\qquad
 G=\operatorname{diag}(g(A_0),g(S_0)),\qquad
 \Lambda=\frac{nt}{\mathop{\mathrm{tr}}G}G
```
when $`G\ne0`$, and $`tI`$ otherwise [5]. Weak modes receive more pressure. The lift must be recomputed with the damped pivot. The two undamped block eigenbases need not diagonalise $`H`$.

The size of the omitted block also enters directly if we consolidate each half separately. With $`H=H_{\rm blk}+H_{\rm off}`$, let $`R=(H_{\rm blk}+tI)^{-1}`$ and $`S=(H+tI)^{-1}`$. Multiplying through gives $`R-S=RH_{\rm off}S`$. The inverses commute iff the underlying matrices commute, hence iff $`[H_{\rm blk},H_{\rm off}]=0`$. Even when they commute the omitted term can persist. In a two-block alternating solve of (7), the complement error after a full sweep is multiplied by $`D^{-1}B^\top A^{-1}B`$ when $`M\succ0`$. Its spectral radius is below one because $`S_D\succ0`$. The same coupling that prices a forbidden lift determines how much work remains after each sweep.

| Pressure          | Weight mean | Weight max | Replay mean | Replay max |
|:------------------|------------:|-----------:|------------:|-----------:|
| Zero              |     .002203 |    .031041 |     .135509 |    .676051 |
| Fixed             |     .003565 |    .021344 |     .045588 |    .434451 |
| Replay rule       |     .003373 |    .022499 |     .044130 |    .435888 |
| Block             |     .003647 |    .018026 |     .046087 |    .428740 |
| Rotated block     |     .003712 |    .024205 |     .047155 |    .433949 |
| Permuted spectrum |     .003791 |    .022104 |     .046707 |    .435020 |
| Shuffled diagonal |     .003546 |    .018923 |     .045819 |    .434328 |

Table 3. Mean and maximum calibration loss over 120 paired synthetic cases per method, reproduced from the consolidation comparison [5]. Weights and replay store different objects.

The comparison uses twenty seeds, dimensions 32 and 64, and two, three or four bits. Two rank-two edits occupy opposite halves of an eight-row weight matrix. Mean curvature is one, the fixed PC-WSC pressure is $`t=0.15`$, the grid saturates at range $`[-3,3]`$ and the replay rule uses $`3\,4^{-b}`$. Each arm spends $`8db`$ bits at dimension $`d`$. Loss is $`\lVert E\rVert_H^2/(8d)`$. The weight arm rounds with sequential inverse-Cholesky compensation. The replay arm encodes $`XW^\top`$ with $`X`$ known and reconstructs full precision weights. The solves use floating arithmetic.

Fixed pressure wins both two-bit replay cells. At dimension 32 block pressure adds $`.00001448`$ to the quotient and $`.00467318`$ to the residual in the original metric. At four bits the quotient still rises by $`.00002063`$ but the residual falls by $`.00073313`$. The residual reverses the ordering. Mean condition numbers were 285 for fixed and 556 for block pressure. All 40 undamped covariances lost strict positivity on binary16 storage. Both penalties prevented that loss. In an exploratory cyclic reassignment at dimension 64, four-bit replay did slightly better with the three-bit pressure ($`.034133`$ against $`.034212`$). The expectation in (1) leaves room for that result.

### 5.2 Can a probe tell which edit will interfere?

For ternary words $`u,v,w`$ define
``` math
R(u,v,w)=\frac14\sum_i[(u_i-v_i)(v_i-w_i)(w_i-u_i)]^2.
```
Each summand after division is one when all three symbols differ and zero otherwise. A trifferent book has $`R>0`$ for every triple. The maximal sizes for lengths one through eight are $`3,4,6,9,10,13,16,20`$ [23]. We check every triple of the supplied length-eight book [21]. The upper bounds come from the literature.

An informed probe chooses a separating coordinate after learning the candidate triple. Given the observed symbol it knows the edit and can look up whether $`By=0`$. For the binary question alone it suffices that the two classes have disjoint probe images. With $`B=(1,-1)`$ the candidates $`0,\pm(1,1)`$ have two separating coordinates and identical lifts. Changing $`B`$ to $`(1,1)`$ changes the classes without changing $`R`$.

| Probe rule                 | Identify member | Failures | Separate classes |
|:---------------------------|----------------:|---------:|-----------------:|
| Informed coordinate        |          11,700 |        0 |           11,700 |
| Random coordinate order    |          39,459 |        0 |           23,889 |
| Random ternary linear form |          19,338 |        7 |           16,145 |

Table 4. Probe counts on the 11,700 triples containing both motion classes. A failed search pays the cap of eight. The informed row assumes a stored witness.

For each of twenty seeds we drew a scalar pivot uniformly from one to five and eight independent uniform ternary couplings, with $`D=9I`$. The Schur complement dominates $`I`$. Across all 22,800 triples, 11,100 had just one motion class. All remaining triples were separated by class within eight probes. Finding the first injective coordinate by scanning in book order took 39,805 inspections [20]. This exceeds the random dense probe count. An inner product also does more work than a coordinate read. The saving in Table 4 depends on what we know before the first read.

There is a further loss of information in replacing the probes with a Gram matrix. In digits $`0,1,2`$ the triples $`(000,012,021)`$ and $`(000,012,102)`$ have identical pairwise distances and Gram matrices, even after translating the alphabet to $`-1,0,1`$. Only the first triple has an injective coordinate. The best fixed coordinate of the length-eight book separates 294 of its 1,140 triples [21].

Testing a book for separation also leaves out its reconstruction cost. On 2,560 uniform queries the trifferent book had total squared error 9,467 against 9,364 for a greedy Hamming book. On 2,560 sparse queries with zero probability $`3/4`$ per coordinate the ordering reversed to 7,096 against 7,284 [21].

### 5.3 Where protection ends

For the protected line spanned by $`(1,-1)`$ take $`E=N`$. Applying the positive part before the edit produces $`E(1,0)^\top=(1/2,1/2)^\top`$, with squared leakage $`1/2`$. The two components after sigmoid-weighted linear activation (SiLU) sum to $`\tanh(1/2)>0`$. Mean subtraction in layer normalisation (LayerNorm) already moves $`(1,0)`$ off its own line. Protecting a hidden span requires closure under every intervening operation.

The same issue arises when we try to protect an answer by changing its reward. For a group of size $`m`$ let $`a_i=r_i-\bar r`$ and accept rewards at or above $`\tau`$. With $`n_0,n_\alpha,k`$ observations at $`0,\alpha,1`$, the middle reward receives positive weight exactly when $`\alpha n_0>(1-\alpha)k`$. At $`\tau=1`$ we would reinforce a rejected answer. The nearest sign-compatible advantage is
``` math
A_{{\rm safe},i}=
 \begin{cases}
 \max(0,a_i), & r_i\ge\tau,\\
 \min(0,a_i), & r_i<\tau .
 \end{cases}
```
Each coordinate solves its own least-squares problem. Holding other rewards fixed, the centred slope is $`(m-1)/m`$ and crossing the threshold can only jump upwards. The repair is monotone and leaves full credit unchanged on $`[0,1]`$. It can lose centring. In the earlier enumeration the repair removed 78,533 positive weights on rejected answers across 20,343 groups, of which 16,818 lost centring [6].

Let $`g_i`$ be log-probability gradients, $`h_i=g_iN`$, $`K_{ji}=\langle h_j,h_i\rangle_F`$ and $`z=A_{\rm safe}`$. The step $`\eta\sum_i z_i h_i`$ annihilates $`P`$, but the directional derivative for answer $`j`$ is $`\eta(Kz)_j`$. Every monitored rejected answer has nonpositive slope iff the corresponding rows satisfy $`(Kz)_j\le0`$. For affine logits concavity of log probability extends the guarantee along the positive ray, since the second derivative is minus the softmax-weighted variance of logit slopes.

At a uniform three-way softmax take rewards $`(0,3/4,1)`$ and scalar scores $`(-2,1/2,3/2)`$. The repaired vector $`(-7/12,0,5/12)`$ gives step $`43/24`$ at unit rate. The middle answer has zero coefficient and positive slope $`43/48`$. Projecting the step onto the intersection of the required half-spaces can leave only zero. Nor is partial credit necessarily expendable. In the two-sample route experiment of [6], a route taken with probability $`1/10`$ and successful only one time in a hundred conditional on entry retained $`337/3010`$ of its mean route gradient after clipping partial reward $`3/4`$.

## 6 What can be carried across a change of representation?

A source inequality can survive every numerical check and still answer the wrong question about a network. Consider a nonnegative doubly stochastic matrix $`A`$ of order $`n\ge3`$, the uniform matrix $`J`$, and $`T=J-t(A-J)\ge0`$ with $`0\le t\le1/2`$. Let $`\mathcal P(A)`$ contain the two-by-two permanents indexed by unordered pairs and let $`V`$ be the population variance of the pooled row and column sums of $`\mathcal P(A)`$. The companion argument [21] gives the spectral norm bound
``` math
\lVert \mathcal P(A)\rVert_2-\lVert \mathcal P(T)\rVert_2
 \ge \frac{(1-t^2)\lVert A-J\rVert_F^2}{n(n-1)}+\frac{2247}{6400}V.
```
The coefficient’s optimality is open. The row sums are $`1-\langle A_i,A_j\rangle`$ for distinct rows. Reflection multiplies their deviations from $`1-1/n`$ by $`t^2`$. A diagonal sign change has no such action on an activation’s squared coordinates. Equation (3) required a separate fourth-moment calculation.

### 6.1 Recurrence and genuine forgetting

For a smooth update $`F_\mu(h)=h+\alpha(\mu-h^2)`$, $`\alpha>0`$, the two fixed points at $`\mu>0`$ satisfy $`(1-F'_\mu)^2=4\alpha^2\mu`$. With smallest code spacing $`\delta`$ the rounded origin persists whenever $`|\alpha\mu|\le\delta/2`$, including on the side with no real root. Conversely the contractions $`h\mapsto\pm r h`$ on $`[-c,c]`$, $`0\le r<1`$, can fix or exchange the endpoint codes after rounding. The exact condition is $`(1-r)c<g_-(c)/2`$, with equality admitted for even rank [19]. Neither a small Jacobian nor a positive stored pivot certifies that the state has forgotten its start.

In 56 of 320 shifted INT4 trials, two targets shared a stationary state despite a least stored eigenvalue above one. The subsequent classification in [19] uses a symmetric integer block $`B\succ I`$, unit codes from $`-7`$ to $`7`$, anchor $`c=(1,1)`$, $`v=r(1,-1)`$ and $`r\in\{3/4,1,5/4,3/2\}`$. The maps
``` math
T_\pm(h)=Q\bigl(h-B(h-c\mp v)/4\bigr)
```
share a fixed state precisely when $`r=3/4`$ and $`\lVert B(1,-1)^\top\rVert_\infty=2`$. Then $`c`$ itself works. For the transformed active pair $`c=(2,0)`$, $`v=(0,2r)`$ no common state exists. Direct enumeration covers 226 blocks, four radii, both bases and 225 possible states, including saturation. The observation preceded the classification. It says nothing about convergence from arbitrary starts.

A finite controller forgets all initial states under a word exactly when the image of the full state set is a singleton. For swaps along a connected graph and one letter mapping $`u`$ to $`w\ne u`$ and fixing all other states, the shortest length is [21]
``` math
n-1+\sum_x d(x,u)-d(w,u).
```
There must be $`n-1`$ collisions. A swap decreases the total occupied distance to $`u`$ by at most one and a merge cannot decrease it. The last collision leaves $`w`$. For attainment keep $`w`$ occupied between collisions, move each remaining occupation to $`u`$ along a shortest path, restoring intermediate occupations by filling the vacancies in order, then merge. Each path costs exactly its length. Capped age with a unit advance resets in $`n-1`$ steps. A cycle with the single merge from $`n-1`$ to zero in the Černý family requires $`(n-1)^2`$ steps. Appending an invariant bit defeats both resets of the full state. Even the scalar average $`x\mapsto x/2`$ distinguishes different initial values after every finite number of steps in exact arithmetic. An eviction horizon consequently needs its own state description.

## 7 What did the network experiments measure?

The following measurements come from the earlier network studies. The twenty-seed comparisons in this paper use synthetic data and exact arithmetic [20]. We did not refit the pressure, the masks or the decoding policy on the network evaluations.

### 7.1 A pressure chosen for one error can amplify another

On the dense pilot, hard attenuation reduced three-bit output KL divergence from $`3.5907`$ to $`1.6794`$ and perplexity from $`467.26`$ to $`76.45`$. At four bits the tested hard cut instead raised divergence from $`.4745`$ to $`1.8204`$ [16]. The smooth filter reduced the four-bit divergence from $`.47453`$ to $`.45929`$ and the three-bit divergence from $`3.59069`$ to $`2.33749`$ [24]. The selected relative pressures were $`.01`$ and $`.05`$, respectively, with different residual gains. A fivefold change on this grid cannot establish a fourfold optimum under isotropic replay noise. Nor did smooth filtering reach the best hard-cut three-bit result.

When the downstream weight quantiser already used curvature compensation, adding the smooth step increased divergence from $`.19454`$ to $`.20114`$ at four bits and from $`1.15698`$ to $`1.66406`$ at three bits [25]. In a separate synthetic comparison a signed Walsh transform lowered every measured peak across 320 paired inputs, yet four-bit floating storage changed 51 decisions after rotation against 35 before it. The paired counts were 20 rescues and 36 losses [19]. This is why the per-rival test in (4) uses the directions in which a perturbation can close the gap.

In a looped mixture of experts, restricting the edit to the loop controllers gave divergence $`.00131`$, compared with $`.01225`$ for the broader control-plane intervention [26]. In another sparse network folding the rotation back at reduced precision coincided with $`3.83\%`$ router changes despite a reported relative Frobenius residual of $`3\times10^{-8}`$ [27]. On a third, three-bit filtering improved perplexity from $`58.87`$ to $`51.44`$ while divergence rose from $`.236694`$ to $`.494990`$ [28]. In each case we would have missed a failure by recording only the most favourable metric.

### 7.2 How many problems can still be solved?

In an earlier four-bit proof experiment [29], adding the Walsh transform to the reconstruction procedure reduced divergence from $`.014879`$ to $`.007094`$ while the number of problems solved within four attempts fell from eleven to seven out of eighty. A subsequent paired study [30] held the starting checkpoint and the eighty evaluation theorems fixed. Calibration alone updated 64 feed-forward down projections using centred covariance and left 128 routing and attention adapters untouched. Two supervised arms used the same 189 training chunks and 96 steps, one with the mean separated from the other Walsh components and the other with a matched rank and training budget.

| Intervention                | First attempt | Within four | Accepted attempts |
|:----------------------------|--------------:|------------:|------------------:|
| Starting weights            |            19 |          37 |                73 |
| Calibration only            |            18 |          41 |                75 |
| Supervised replay with FWHT |            26 |          33 |                81 |
| Matched supervised control  |            27 |          33 |                81 |

Table 5. Earlier paired proof evaluation [30]. The first two columns count distinct problems solved out of 80. The last counts accepted attempts out of 320.

Both supervised arms returned more accepted attempts on fewer distinct problems. Every problem either arm solved was in the calibration-only set. The eight discordant pairs all favoured calibration in each comparison (two-sided exact McNemar $`p=.0078125`$). Against the starting weights the six gains and two losses gave $`p=.2891`$. Calibration missed the required 80 accepted attempts and two likelihood ceilings. The trained arms missed the required 41 problems. No candidate satisfied the joint criterion. Since the matched control also solved 33, the comparison gives no reason to attribute the loss of breadth to the transform alone.

Two later evaluations varied which computations retained full precision. Escalating $`9.74\%`$ of decisions raised first-attempt solves from 3 to 17 against a reference of 26 [31]. In a separate comparison, keeping 208 token-mixing projections in higher precision while compressing 192 feed-forward matrices and selectively escalating recovered 27 against 29 reference solves [32]. Different reference counts preclude pooling these as a single treatment effect.

## 8 Discussion

In the replay calculation we can say exactly how much prediction error we have to accept to buy a positive pivot. In the edit calculation we can say exactly how much cancellation we lose by insisting a particular input stay unchanged. Both prices depend on which part of the system remains free to move. The accumulator is simpler. Once the codes are fixed, we can buy back every lost carry without seeing another example.

A more difficult question is what to store about the inputs we will never see again. Saving only the Hessian discards which rival was close to winning. Saving only the winner discards how far its competitors could move. And saving every successful attempt without its problem identity would have hidden the reversal in Table 5. A replay record that includes the nearest rival, the protected span and the identity of the problem would let us test all three failures on the same update. Whether that information is worth more than the additional replay examples it displaces remains open.

#### Reproduction.

The companion package [20] contains the hand derivations, test plan, standard-library verifier and per-seed certificate. Seeds 22001 through 22020 index paired instances. The verifier compares rank inversion with actual nearest storage, interval separation with primal hull contact and the Schur price with direct evaluation. The sign controls repeat fixed vectors. Their repetitions do not create independent observations. Three isolated executions agreed byte for byte, 19 counterexamples rejected stronger claims and 14 source mutations failed at the intended checks. These checks establish finite identities on the recorded inputs. The general statements depend on the arguments above.

## References

[1] Giulio Tononi and Chiara Cirelli. Sleep and the price of plasticity: From synaptic and cellular homeostasis to memory consolidation and integration. *Neuron*, 81(1):12–34, 2014.

[2] Francis Crick and Graeme Mitchison. The function of dream sleep. *Nature*, 304(5922):111–114, 1983.

[3] Mihailo Stojnic. Capacity of dreaming Hopfield dynamics – an RDT view. [arXiv 2612.07754](https://arxiv.org/abs/2612.07754), 2026.

[4] Emilie V. Haynsworth. Determination of the inertia of a partitioned Hermitian matrix. *Linear Algebra and its Applications*, 1:73–81, 1968.

[5] Moissanite-Labs. Spectral damping of coupled edits. [Study and supporting files](https://github.com/Moissanite-Labs/transverse-interp/pull/26), 2026.

[6] Moissanite-Labs. Protected representations and advantage clipping. [Study and supporting files](https://github.com/Moissanite-Labs/transverse-interp/pull/27), 2026.

[7] Rishab Balasubramanian, Pin-Jie Lin, Rituraj Sharma, Anjie Fang, Fardin Abdi, Viktor Rozgic, Zheng Du, Mohit Bansal, and Tu Vu. The master key hypothesis: Unlocking cross-model capability transfer via linear subspace alignment. [arXiv 2604.06377v3](https://arxiv.org/abs/2604.06377v3), 2026.

[8] Yujia Zheng. Identifiable key: Aligning language models with no paired data. [Project repository](https://github.com/kunwuz/ikey), 2026.

[9] Stas Syrota, Albert Lopez I Serrano, Johanne Franck, and Søren Hauberg. Identifiable alignment of unpaired representations. [arXiv 2611.11460](https://arxiv.org/abs/2611.11460), 2026.

[10] Kohsuke Ide. You can move weight edits from a tiny LLM to models up to $`64\times`$ bigger. [Article](https://kohsukeide.github.io/blog/posts/weight-edit-files/).

[11] Yufa Zhou, Yixiao Wang, Xunjian Yin, Shuyan Zhou, and Anru R. Zhang. The geometry of reasoning: Flowing logics in representation space. [arXiv 2510.09782v2](https://arxiv.org/abs/2510.09782v2), 2026.

[12] Hyosoon Jang, Taewon Kim, and Sungsoo Ahn. Co-folding with a soup of representations. [arXiv 2609.15552v2](https://arxiv.org/abs/2609.15552v2), 2026.

[13] Jiajun Xu. FERN: Eliminating implicit clocks in looped language models. [Project repository](https://github.com/kongtou20070406/FERN-Looped-LM), 2026.

[14] Hao Kang, Weili Xu, Ziyang Li, Zheng Du, Hanchen Li, Tian Xia, Song Bian, Tushar Krishna, Huizi Mao, Ion Stoica, and Song Han. Evolving infra: Agent-adaptive LLM serving at scale. [Project repository](https://github.com/mit-han-lab/EvolvingInfra), 2026.

[15] H. Partridge, C. O’Neill, P. Stefanopoulos, Y. Yang, and A. Taha. Nibbling. Technical report on open-source post-training. [Article](https://labs.baseten.co/articles/nibbling-open-source-post-training), 2026.

[16] Moissanite-Labs. Hard-cut consolidation pilot. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/164), 2026.

[17] Foundation-0. Sleep consolidation operators. [Study and supporting files](https://github.com/Foundation-0/bi0/pull/4), 2026.

[18] Foundation-0. Comparative sleep operators. [Study and supporting files](https://github.com/Foundation-0/bi0/pull/5), 2026.

[19] Foundation-0. Low-bit storage, rounding cells and the Wilkinson boundary. [Study and supporting files](https://github.com/Foundation-0/f0/pull/96), 2026.

[20] Foundation-0. When does lowering replay error cost a positive pivot? [Study and supporting files](https://github.com/Foundation-0/f0/pull/99), 2026.

[21] Foundation-0. Upper envelopes, ternary separation and finite resets. [Study and supporting files](https://github.com/Foundation-0/f0/pull/98), 2026.

[22] Foundation-0. Integer recovery and memory budgets. [Study and supporting files](https://github.com/Foundation-0/f0/pull/97), 2026.

[23] Sascha Kurz. Trifferent codes with small lengths. [arXiv 2310.13563](https://arxiv.org/abs/2310.13563), 2023.

[24] Moissanite-Labs. Smooth spectral consolidation. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/165), 2026.

[25] Moissanite-Labs. Cached solves and joint quantisation controls. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/168), 2026.

[26] Moissanite-Labs. Looped routing and control-plane edits. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/169), 2026.

[27] Moissanite-Labs. Sparse routing and rotation controls. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/170), 2026.

[28] Moissanite-Labs. Sparse experts and signed rotations. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/172), 2026.

[29] Moissanite-Labs. Four-bit reconstruction and formal proof evaluation. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/171), 2026.

[30] Moissanite-Labs. Paired calibration and supervised replay on held-out proofs. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/181), 2026.

[31] Moissanite-Labs. Margin-based precision escalation during decoding. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/184), 2026.

[32] Moissanite-Labs. Selective compression of token-local projections. [Study and supporting files](https://github.com/Moissanite-Labs/siliquant/pull/188), 2026.
