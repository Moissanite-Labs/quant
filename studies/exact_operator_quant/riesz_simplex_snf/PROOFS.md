# Which bits can a budget buy?

A bit allocated to an inverse problem may only repay a denominator. Suppose a head has
to recover six low bits of an integer pair from $(x+y,x-y)$. Both components of
$(32,32)$ disappear modulo 64 after this map. Seven observed bits suffice, and the
extra bit has an actual storage cost. Deducting that cost on every head leaves a
weighted lattice problem. The same counting problem occurs when a cache has to
reserve whole pages before a decode begins.

The starting points are the weighted monomial count in
[the rational abc study](https://github.com/Foundation-0/math0/pull/151) and the
denominator of a binary jet in [its sequel](https://github.com/Foundation-0/math0/pull/154).
The volume argument and Smith normal form are classical. We derive the allocation,
readout and reservation statements below. The empirical inputs to the last two
applications are synthetic.

## 1. A closed cut and its box

Take $n\ge1$, positive integer weights $w_i$, $W=\sum_i w_i$, integer capacity $T$
and nonnegative integer levels. Write $C_U(T)$ for the number with $w\cdot a\le T$
and $a_i\le U_i$. Allow missing caps. A strict integer cut at $T$ uses $C_U(T-1)$.
For a real bound use its floor for a closed cut and its ceiling minus one for an open cut.

Let $F$ index the finite nonnegative integer caps. Put
$d_S=\sum_{i\in S}w_i(U_i+1)$, $D=n!\prod_i w_i$ and $r_+=\max(0,r)$. Then

$$
V_U(r)=\frac{1}{D}\sum_{S\subseteq F}(-1)^{|S|}(r-d_S)_+^n,\qquad
V_U(T+1)\le C_U(T)\le V_U(T+W).
$$

**Proof.** Attach the disjoint unit cells $a+[0,1)^n$ to admissible lower corners.
The resulting volume is the count. Intersect the orthant with $x_i<U_i+1$ for
finite caps. Within this box every $w\cdot x<T+1$ has an admissible floor by
integrality. Conversely every point of a selected cell has cost strictly below
$T+W$. Scaling $x_i$ by $w_i$ gives Jacobian factor $1/\prod w_i$ in the volume
integral. Integrating the unit simplex by successive slices gives $1/n!$.
Translating intersections of excluded half spaces gives the displayed
inclusion-exclusion volume. The two containments come **before** taking alternating
sums. Substituting bounds term by term with unchanged signs would be unsound.

For the strict uncapped count at $T\ge0$ this gives $T^n/D$ below and
$(T+W-1)^n/D$ above, hence also the original $(T+W)^n/D$ upper bound.
The exact closed count follows by translating the excluded integer orthants,

$$
C_U(T)=\sum_{S\subseteq F}(-1)^{|S|}C_\infty(T-d_S),\qquad
C_\infty(t)=[z^t]\frac{1}{1-z}\prod_i\frac{1}{1-z^{w_i}} .
$$

Negative indices contribute zero. The first factor counts the unique unused
slack. For the menu $\{2,3,4,8\}$, fix the subset taking 8, subtract its cost
and the cost of 2 on all remaining coordinates, and give those coordinates cap 2.
Sum both bounds and exact counts over the disjoint choices. An empty residual
dimension contributes one iff its budget is nonnegative. A single cap of 8
would invent the levels 5, 6 and 7.

## 2. Three different gaps

**Rounding cost.** On a contiguous integer box let $w\cdot x=T$ with $x$ real.
Floors retain feasibility and ceilings may exceed capacity. Exactly,

$$
T-w\cdot\lfloor x\rfloor=\sum_i w_i\{x_i\},\qquad
w\cdot\lceil x\rceil-T=\sum_{i:x_i\notin\mathbb Z} w_i(1-\{x_i\}).
$$

Each is an integer in $[0,W-1]$. With positive room on every axis and $W>1$,
$x_i=1-1/W$ attains the floor loss at $T=W-1$ and $x_i=1/W$ attains the
ceiling excess at $T=1$. Each is the continuous optimum for
$\sum_i w_i4^{-x_i}$ by weighted convexity. The result shifts with any integral
baseline. If $W=1$ both gaps vanish at saturation. More generally a fluid plan
costing at most $T-(W-1)$ always survives ceiling, by integrality of the result
and the strict $W$ error. No smaller universal integer reserve works.
A plan with pre-existing slack need only bound the **additional** rounding loss.
For nearest rounding the absolute error is at most $W/2$ and the saturated
integer excess at most $\lfloor W/2\rfloor$. Half steps with ties up attain
the latter for even $W$. With weights $(2,2)$ and $x=(1/2,1/2)$, a budget
of 2 becomes a spend of 4.

For nonuniform menus let $g_i$ be each largest adjacent gap on a nontrivial
coordinate, removing fixed coordinates. Replace $W$ in the rounding proof by
$G=\sum_i w_i g_i$. In particular $x=6$ at unit weight rounds upwards to 8
on the stated menu and exceeds capacity by 2. The unit-grid claim fails here.

**Integer packing.** For a maximal allocation with at least one remaining legal
increment, write $m$ for the cheapest such increment in weighted units. The
unused budget satisfies $0\le R\le m-1$, since $R\ge m$ allows another increment.
This applies to a strictly decreasing separable loss minimiser. The largest
integer spend on a contiguous box is therefore within $\max_i w_i-1$ of the
saturated fluid spend. If all caps bind, the two maximum spends coincide even
when capacity remains. A single weight $w$ and budget $w-1$ attain the bound.
The sum-of-weights estimate concerns rounding a specific vector.

**Distortion.** For $F(x)=\sum_i c_i4^{-x_i}$ with $c_i>0$, let $F_c$ and $F_d$
be the continuous and menu minima under the same feasible cap, relaxing each
menu to its interval. For $g=\max_i g_i$,

$$
1\le F_d/F_c<4^g .
$$

Round the continuous minimiser to lower neighbours. Every term increases by a
factor strictly below $4^g$. A single weight $w$ with adjacent levels $a,a+g$
and $T=w(a+g)-1$ gives ratio $4^{g-1/w}$, proving sharpness as a supremum.
Thus the unit grid has sharp supremum 4 and the sparse menu 256. Scaling $c_i$
precludes a universal additive loss bound. Other objectives need their own proof.

For the study $c_i=w_i2^{h_i}$. Equal marginal gain per unit gives
$x_i=\operatorname{clip}_{[2,8]}(h_i/2+z)$ with $w\cdot x=T$.
Indeed on free coordinates $2^{h_i-2x_i}=2^{-2z}$, at the lower end the left
side is at most this value, at the upper end at least. The convex tangent
inequality therefore bounds every feasible change in loss below by
$-(\log 4)2^{-2z}w\cdot\Delta x\ge0$. These continuous arguments use real
convexity. The computed offsets are rational by interpolation between
breakpoints. To enclose a scaled term $w_i2^{p/q}$ the checker finds the largest
integer $m$ with $m^q\le w_i^q2^p$ and checks the next power, so the reported
interval needs no real-valued arithmetic. The discrete recurrence retains
the least prefix loss at each spend. Appending each legal level exhausts all
prefixes by induction since future costs only depend on remaining capacity.

## 3. One prefill and decode pool

At a handoff, request $i$ carries $p_i$ tokens and grows by $d_i$ tokens per
tick through a known horizon $H$. Take an integer page length $P$, a positive
integer page cost $s_i$ and no release or sharing inside the window. For
positive terminal lengths the exact feasible set is the integer points of

$$
0\le a_i\le1,\qquad \sum_i s_i\left\lceil\frac{p_i+Hd_i}{P}\right\rceil a_i\le T .
$$

Growth is nonnegative so the final tick is necessary and sufficient. Multiplicities
with fixed identical copies per class simply change the caps. For already resident
prompts, subtract their fixed bytes once and count additional pages by the
difference of page counts. Independent token growth on unpaged resident streams
instead gives $\sum_i c_i d_i a_i\le T-\sum_i c_i p_i$ for integer ticks $a_i$
and per-token costs $c_i$. Paged variable ticks require the ceiling at each tick.

For binary admission at equal reward, sort page weights in increasing order. The
largest affordable prefix of length $j$ is optimal since no $j+1$ requests can
cost less than the cheapest $j+1$. A fractional plan can exchange mass from a
dearer to a cheaper request until it has this prefix and at most one fraction.
The fluid count therefore exceeds the integer one by exactly $R/w_{j+1}<1$,
using **prefix** slack $R$, or zero when all fit. For two weights $w$ and
capacity $2w-1$ the slack is $w-1$ and nearest rounding overflows for $w\ge2$.
The guarded solver first maximises count, then spend, by recording reachable
spends for each cardinality. Adding a request either preserves the old state
or shifts the previous cardinality's spends by its cost. This proves the
recurrence and permits reconstruction. Any maximum-count plan has residual
at most the cheapest omitted cost minus one when a request is omitted.
Separately, page padding measured in token units is bounded by
$(P-1)\sum_{\rm admitted}s_i$, attained when every length is 1 modulo $P$.
Missing growth estimates, reuse, migration, contention and latency require
additional assumptions. The volume sandwich alone makes no scheduling decision.

## 4. Which low bits does an observation determine?

Take a full-column-rank integer $m\times n$ matrix $M$, $L\ge1$, an unknown
unrestricted integer vector $x$ and a consistent observation $Mx\bmod 2^L$.
In Smith coordinates $P M Q=[D;0]$ with integral unimodular $P,Q$,
$D=\operatorname{diag}(s_1,\ldots,s_n)$ and $s_i\mid s_{i+1}$.
Write $f_i=v_2(s_i)$, $f=f_n$ and $r_i=\max(0,L-f_i)$. Only the dyadic part
of the largest factor is $2^f$. For a square map, $s_n$ is the least positive
denominator clearing the whole rational inverse. Multiplication on both sides
by unimodular matrices reduces that test to clearing $D^{-1}$.

Two integer inputs give the same observation iff their difference belongs to

$$
\mathcal K_L=Q\operatorname{diag}(2^{r_i})\mathbb Z^n .
$$

Indeed unimodular changes preserve congruences in both directions and the
odd part of each $s_i$ is a unit. Equivalently the transformed data must
vanish in the trailing rows and be divisible by $2^{\min(L,f_i)}$ in each
diagonal row. Divide that row by its power of two when $f_i<L$, invert the
odd part and obtain the corresponding Smith input coordinate modulo $2^{r_i}$.
There are $2^{\sum_i\min(L,f_i)}$ solutions modulo $2^L$ per consistent observation.

Thus the **whole input** is determined to exactly $r=\max(0,L-f)$ common low
bits. A sharp difference is $2^r Q e_n$. Its Smith column is primitive, so
some coordinate is odd before scaling. The two possible inputs give identical
observations and differ modulo $2^{r+1}$. No post-processing can guarantee that
extra bit for both. This is a right Smith basis column. Euclidean singular
vectors need not be integral. For the butterfly in the opening, take $(1,-1)$
as the primitive direction, equivalent to $(1,1)$ modulo 2.

**Linear readout.** For an integral output map $C$, let $v_2(0)=+\infty$ and
take the minimum order of a vector over its coordinates. With output precision
reported up to $L$, the exact guarantee for $Cx$ is

$$
\min\left(L,\min_i\{r_i+v_2(CQe_i)\}\right).
$$

Every difference is an integer combination of the displayed kernel generators,
and a generator of smallest order witnesses the converse whenever below $L$.
For a target $t>0$, write $\gamma_i=v_2(CQe_i)$. The least observation width
under this reporting convention is
$\max(\{t\}\cup\{t+f_i-\gamma_i:\gamma_i<t\})$. Indeed a column with
$\gamma_i\ge t$ imposes no further constraint and each remaining column
requires $r_i\ge t-\gamma_i>0$. This yields the same translation as in
section 6 for blocks with prescribed linear outputs.

In particular $C=M$ gives all $L$ bits. For $M=\operatorname{diag}(1,8)$
the first input alone also retains $L$. If a Smith column is zero, its input
coordinate is free and the whole-input guarantee is zero. A bounded prior can
remove aliases and changes the problem.

Equivalently the full integer fibre has diameter $2^{-r}$ in the maximum
2-adic norm. Any consistent reconstruction achieves worst-case error at most
that diameter, and the ultrametric triangle inequality on a sharp pair forces
at least that much error for any decoder. At $r=L$ the distinct integer lifts
already coincide in the residue ring. A congruence error floor implies no
Euclidean error floor on an individual example.

## 5. What the accumulator must hold

For dyadic terms align to the unit $2^{\min e_i}$ and set
$d_i=e_i-\min e_j$. No information may be rounded away in this conversion.
The diagonal alignment operator has largest Smith order
$f=\max d_i$, the exponent spread. Unimodular mixing preserves this order.
For independent unsigned $b$-bit mantissas, $b\ge1$, the smallest width
holding every sum and every partial sum is exactly

$$
A=(2^b-1)\sum_i2^{d_i},\qquad
B=\operatorname{bitlength}(A)=b+f+g,\qquad
0\le g\le\lceil\log_2 k\rceil .
$$

All maxima can occur together, so the condition is precisely $2^B>A$.
One largest term needs $b+f$ bits and $A<k2^{b+f}$. The exact guard
$g=\operatorname{bitlength}(A)-b-f$ accounts for multiplicity.
One term attains the lower bound. With equal scales and sufficiently large
$b$, the sum needs all $\lceil\log_2 k\rceil$ extra bits. For distinct input
bounds $0\le q_i\le a_i$ replace $A$ by $\sum_i a_i2^{d_i}$.
For signed symmetric magnitudes with both extremes attainable, add a sign bit
to the bit length of the largest absolute sum.

This is a statement about the **alignment diagonal** and a specified reduction.
The row $[1,2^f]$ itself has only the factor 1 and loses an entire degree of
freedom. Even the invertible shear with rows $(1,2^f),(0,1)$ has Smith
orders zero while its first component grows without bound as $f$ grows.
For arbitrary integer rows and unsigned boxes one must budget from row
ranges and intermediate operations. A modular forward sum is exact modulo
$2^L$ at every step. An inverse recovery requirement and a no-wrap range
requirement on the same register impose the maximum of their separate
minimum widths, provided the same scaling convention is used.

A floating pipeline with exponent-dependent rounding fails linearity. For a
binary significand of precision $p$ and ties to even, rounding $2^p+1$ gives
$2^p$. Adding $-2^p$ then gives zero, while cancelling the large terms first
gives one. Assume sufficient exponent range. There is no single integral
matrix for these two reduction orders. The modular law does not cover them.

## 6. Combining the budgets

Suppose independent blocks have full-column-rank maps $M_i$, positive targets
$t_i$, integer width prices $w_i$ and ceilings $B_i$. A universal whole-input
target requires and suffices that $L_i\ge\ell_i=t_i+v_2(s_{\max}(M_i))$.
If a forward range constraint also applies, take the larger minimum as above.
Subtract $\ell_i$ from each width. The exact number of target-achieving plans is

$$
C_{B-\ell}\left(T-\sum_i w_i\ell_i\right),
$$

zero if any ceiling is too low or the residual budget is negative. This is a
bijection, so both clipped bounds of section 1 apply unchanged. In particular
a spare bit on a different block cannot resolve a local collision. Equal
aggregate width is a useful control for that reason. Shared observations
across blocks would instead require the Smith form of the joint operator.
