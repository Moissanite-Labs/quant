# When can separation improve all three times?

All requests arrive together. Each of three nonpreemptive servers uses the same fixed order. Renumber jobs by position. The positive rational times $p_i,q_i$ are full-pool service times. For work measured in operations divide by $R_{\rm tot}$ first. Let

$$
w_i=s_i\left\lceil (L_i+H d_i)/P\right\rceil,\qquad
x_i=p_i/\theta,\quad y_i=w_i/B,\quad z_i=q_i/(1-\theta).
$$

Here $P$ is tokens per page, $s_i$ a positive integer multiplicity, $H d_i$ reserved growth, $B>0$ pages per cycle and $0<\theta<1$. Transfer charges the **whole reservation**. Copying only live tokens would separate the wire and storage weights. We assume the growth bound holds, atomic reservations, a dedicated source workspace for prefill and no other shared resource.

## 1. The unblocked product

Write $\oplus=\max$, $\otimes=+$ with additive zero $-\infty$ (shown as a dot). On the vector of prefill, transfer and decode completion times the next job acts by

$$
M_i=\begin{pmatrix}
x_i&\cdot&\cdot\\
x_i+y_i&y_i&\cdot\\
x_i+y_i+z_i&y_i+z_i&z_i
\end{pmatrix}.
$$

Indeed prefill adds $x_i$, transfer waits for both that finish and the old wire finish, and decode waits for the new transfer and old decode. Thus $C$ is component three of $M_n\otimes\cdots\otimes M_1\otimes(0,0,0)^\top$. An optimal path starts on prefill because all work is positive. It enters the wire at $a$ and decode at $b$, possibly within the same job. Every such choice is available. Therefore

$$
 C=\max_{1\le a\le b\le n}
 \left(\frac{\sum_{j\le a}p_j}{\theta}
 +\frac{\sum_{a\le j\le b}w_j}{B}
 +\frac{\sum_{j\ge b}q_j}{1-\theta}\right).
$$

Finite storage adds paths to this expression, as derived below.

## 2. Three different capacity questions

Let $U$ pages stay pinned for the whole batch and $K=T-U$ be usable. A job whose prefill has finished holds that machine until its destination pages are reserved. The reservation covers queueing, transfer and decode on a half-open interval $[R_i,D_i)$. Free pages at a tie before admitting another job. Put $W_i=\sum_{j\le i}w_j$, $W_0=0$. Assume $K\ge\max_i w_i$ and set $R_0=X_0=D_0=0$. Define

$$
h_i=\min\{j\in[0,i-1]\cap\mathbb Z:W_i-W_j\le K\}.
$$

The exact earliest schedule obeys

$$
F_i=R_{i-1}+x_i,\quad R_i=F_i\oplus D_{h_i},\quad
X_i=(R_i\oplus X_{i-1})+y_i,\quad
D_i=(X_i\oplus D_{i-1})+z_i .
$$

**Proof.** If $j$ earlier decodes have finished, FIFO makes the prospective occupancy exactly $W_i-W_j$. All earlier jobs have already reserved when prefill $i$ finishes. By positivity the completed decodes form a prefix, so precisely the first $h_i$ must finish before admission is possible. Those decodes never depend on job $i$. Induction proves earliest service and safety. The time recurrence is max-plus linear once the release indices are fixed. For example use a state containing $R_{i-1},X_{i-1},D_0,\ldots,D_{i-1}$, copy the old decodes and append the new rows by max and translation. The page comparison itself is an integer test.

**Progress.** A particular head waits exactly when its cost exceeds the *currently* free pages $T-T_{\rm active}$, including pins in active usage. A smaller pending job that fits at that instant is held up by FIFO. If the occupants drain, this can be temporary. With positive finite service and no bypass, every job completes iff $K\ge\max_i w_i$. Necessity follows even in an otherwise empty destination. For sufficiency all edges in the recurrence point forward. Consequently the minimum additional shared reservation above pins for eventual completion is $T_{\rm buf}^*=\max_i w_i$. Reject or reroute oversized heads before FIFO if that reservation is unavailable. A guard that stops them outside the queue cannot promise to serve them.

For example a four-page head followed by a one-page job at $K=3$ leaves the entire suffix stuck under strict FIFO. A three-page head at $K=3$ with one page awaiting a finite decode release can eventually run. There is no circular wait in this model. An infinite adversarial bypass stream, under-reserved future growth or a decoder that must acquire more memory changes the liveness argument.

**No capacity wait.** Run with unlimited space and denote times by a superscript $0$. Then

$$
 K_{\rm free}=\max_i\sum_{j:\ R_j^0\le R_i^0<D_j^0} w_j .
$$

Occupancy rises only at admissions. With that much space the whole reference trace is reproduced by induction. Any trace with zero capacity waits has those same event times and thus requires at least that much space.

**A deadline with waits allowed.** For a fixed order, bandwidth and split put all potential zero-time arcs $D_j\to R_i$ for $1\le j<i$ into the event graph. Label each by $b_{ji}=W_i-W_{j-1}$, the cost of the inclusive interval. Label ordinary arcs by $+\infty$. At capacity $K$ the extra arc is required iff $K<b_{ji}$, since this is equivalent to $j\le h_i$. Earlier decodes are dominated by $D_{h_i}$.

For each source-to-finish path $r$ let $\ell_r$ be its total service time and $\beta_r$ its minimum arc label. Then

$$
 C(K)=\max_{r:\,\beta_r>K}\ell_r,\qquad
 K_{\le m}=\max\left(\max_i w_i,\ \max_{r:\,\ell_r>m}\beta_r\right)
$$

with empty inner maximum zero. A path survives exactly when every one of its blocking arcs survives. Every late path must disappear, and removing them all suffices. An ordinary late path makes the target impossible. For a strict deadline change the late predicate to $\ell_r\ge m$. Add $U$ to convert usable capacity to total capacity. This gives a finite set of capacity breakpoints even though service times vary continuously.

For stages $(1,1,2),(1,1,1),(1,1,1)$ and unit page costs, the three usable thresholds are 1 for progress, 2 to keep makespan 6 and 3 to preserve every admission time. At capacity 2 the third prefill waits from 3 to 4. Its transfer still ends at 5 when the second decode finishes.

The admission decision is a binary weighted simplex test $w\cdot a\le K$. Two requests of 17 tokens each, one group, page size 16, need four pages. At capacity three, both the fluid cost $34/16$ and the sum of individually nearest page counts permit the pair. Neither accounts for the two separate final pages.

## 3. Crossover for any specified comparator

A rate and a penalty alone do not specify a token schedule. The experiment uses a serial FIFO comparator with effective mixed-batch slowdown $\gamma\ge1$ applied to both types of work throughout the batch. In its own FIFO order, let $E_i=\gamma\sum_{j\le i}(p_j+q_j)$. Its makespan is $E_n$. Assume $d_i\ge2$ uniform decode tokens per job for these proxies. Its first token and adjacent token gap are

$$
 f_i^{\rm col}=E_{i-1}+\gamma(p_i+q_i/d_i),\qquad
 g_i^{\rm col}=\gamma q_i/d_i .
$$

For PD the gap is $g_i=z_i/d_i$ and the first token occurs at $f_i=\max(X_i,D_{i-1})+g_i$. Match request identities when comparing different orders. If a serial system has no overlap penalty, use $\gamma=1$. Other fixed comparator traces can supply different deadlines. The proxies exclude token interleaving, scheduling jitter and first tokens emitted by prefill.

**A single cut for all outputs.** Expand the pertinent max-plus expression into path triples $(A,C,Y)$ of prefill work, decode work and transferred pages. With finite capacity use the surviving graph. For the first token use paths ending at the decode start and append $q_i/d_i$ of decode work. A gap alone has triple $(0,q_i/d_i,0)$. For a deadline $m$ define

$$
 S_r(\theta)=m-A_r/\theta-C_r/(1-\theta).
$$

Strict improvement of this output is equivalent to all $S_r>0$ and

$$
 B>\max_r Y_r/S_r(\theta).
$$

Indeed the strict bound must hold on each path. Nonpositive slack kills feasibility even on a path with zero wire demand. Equivalently for fixed $B$ set $v=m-Y_r/B$. Require $v>0$ and intersect $(0,1)$ with the open interval between the two roots

$$
 \frac{v+A_r-C_r\ \pm\ \sqrt{(v+A_r-C_r)^2-4vA_r}}{2v}
$$

for every path. A nonpositive discriminant gives no interval. This follows by multiplying by $\theta(1-\theta)>0$. The tests themselves require only rational arithmetic at rational queries.

Intersect these regions for makespan and all required first tokens and gaps. For a nearest-rank percentile $k=\lceil 99n/100\rceil$, take the union over all subsets of $k$ requests of the intersection for those requests with the comparator's percentile as deadline. At least $k$ observations must fall strictly below it. Use separate subsets for each metric, then intersect with makespan. Positive common scaling gives the simpler gap cut $\theta<1-1/\gamma$ for this comparator. Within a six-request batch p99 equals the maximum. Over a choice of orders take the union of the **joint** regions. A makespan optimiser need not choose a jointly winning order.

**Rational witnesses.** Take one job with $p=q=w=1$, $d=2$, $\gamma=3$ and enough space. The comparator gives $(6,9/2,3/2)$ for makespan, first token and gap. At $\theta=1/2$ PD gives $(4+1/B,3+1/B,1)$. It wins jointly iff $B>2/3$. At $B=1/2$ makespan ties, at $B=1/4$ it rises to 8. Even with $B=10$ and $\theta=1/8$, prefill alone takes 8. At $\theta=7/8$ the gap alone reaches 4.

There is a stronger obstruction. If $\gamma=1$, prefill uses only a fraction $\theta$ of full capacity until all prefill work has run. Thus the decode pool wastes positive time before the first transfer completes. Integrating total useful compute over the schedule gives $C>\sum_i(p_i+q_i)$ even with an arbitrarily fast link. Interference or other losses in colocation are material assumptions.

## 4. Which split?

Write $P_0=\sum p_i$ and $Q_0=\sum q_i$. The sum of mean service times, ignoring the common factor $1/n$ and a constant transfer term, is $P_0/\theta+Q_0/(1-\theta)$. Its derivative vanishes uniquely at $\theta_s=\sqrt{P_0}/(\sqrt{P_0}+\sqrt{Q_0})$ by strict convexity. The maximum of the two aggregate compute loads is minimised where its decreasing and increasing terms meet, at $\theta_b=P_0/(P_0+Q_0)$. The two splits coincide iff $P_0=Q_0$, by equating their odds. With a third load $N=\sum w_i/B$, the minimax value becomes $V=\max(P_0+Q_0,N)$ and the entire optimal interval is $[P_0/V,1-Q_0/V]$. Thus $\theta_s$ minimises the three-load surrogate iff it lies in this interval.

For the actual finite makespan, every path to the finish contains positive amounts of both works. The maximum of these finitely many strictly convex functions is strictly convex and diverges at both ends. At a candidate split let $I$ index the paths attaining the maximum. A split is optimal **iff**

$$
 \min_{r\in I}\{C_r\theta^2-A_r(1-\theta)^2\}
 \le 0\le
 \max_{r\in I}\{C_r\theta^2-A_r(1-\theta)^2\}.
$$

The extrema give the one-sided derivatives after multiplication by the same positive factor. This tests either proposed split. One job $(p,q,w,B)=(1,4,1,1)$ takes 10 at $1/3$ and 11 at $1/5$. Two identical jobs with $p=1,q=4,w=1,B=1$ and unlimited space have makespan $\max(x+y+2z,2x+y+z)$ since $y\le x$. At $1/5$ the two paths meet, with both derivatives negative there. At $1/3$ only the first path binds and its derivative is positive. The unique minimum is at $1/(1+\sqrt{8})$ because the first path is stationary and active there, with $z>x$.

**Exact continuous algorithm.** Put $u=\theta/(1-\theta)$. Each path becomes $A/u+Cu+A+C+Y/B$. Clear the common bandwidth denominator in these coefficients. For two paths, check whether a path dominates at its own stationary point $\sqrt{A/C}$. Otherwise between their stationary points the left path increases and the right decreases, with the difference changing sign exactly once. Solve the linear or quadratic crossing there. For a quadratic after multiplying by $u$, choose the root with positive derivative.

A level is feasible precisely when the closed sublevel intervals intersect. On a line, pairwise intersection suffices because the largest left endpoint cannot exceed the smallest right one. Thus the optimum is the largest pair minimum, allowing a repeated path. Start with one path and add a violating path at the current optimum. Uniqueness forces a strictly larger optimum, so only pairs with the new path need checking. The finite procedure ends with a support of size one or two. The verifier checks every inequality again in the original split variable and tests the active slopes. It compares distinct quadratic levels by signed squaring and independently by integer square-root enclosures. A unique irrational minimiser gives an unattained infimum if splits are restricted to rationals. Integer worker allocations give a separate finite exact problem.

## 5. What survives of Johnson ordering?

Use unlimited storage here. Write $D(\pi)=\max_i(\sum_{j\le i}x_j+y_i+\sum_{j\ge i}z_j)$ for the diagonal part of the cut formula. The exact reduction criterion is that **every** off-diagonal cut is at most $D(\pi)$. If $\max y\le\min x$, move the left index of an off-diagonal cut right, gaining $x_{a+1}-y_a\ge0$. If $\max y\le\min z$, move the right index left, gaining $z_{b-1}-y_b\ge0$. Either condition suffices for every order, in particular the proposed simultaneous bound.

On fictitious machines $u_i=x_i+y_i$ and $v_i=z_i+y_i$ the two-stage objective is $D(\pi)+\sum y_i$. For a pair $i,j$ the only affected local cuts have maximum $u_i+v_j+\max(v_i,u_j)$ plus common terms. Subtracting this from the pair total gives $\min(v_i,u_j)$. Thus $ij$ is weakly preferable for the local maximum iff $\min(u_i,v_j)\le\min(u_j,v_i)$. Earlier or later cuts can mask a strict local improvement. Sorting $u_i\le v_i$ by increasing $u_i$ then the remaining jobs by decreasing $v_i$ satisfies this inequality within each group and across the groups. Removing inversions gives Johnson optimality.

Consequently under the reduction, with $J$ this augmented order, any proposed order $\sigma$ is globally optimal iff **all** its diagonal terms are at most $D(J)$. This includes Johnson on the outer machines alone and shortest KV first. For two jobs the local inequality is already an iff for weak dominance. Equal wire times preserve the outer Johnson comparison under the reduction. Variable wire times can reverse it.

| Stage triples in input order | Input order | Reverse | Consequence |
|---|---:|---:|---|
| $(3,3,4),(4,1,5)$ | 15 | 14 | Both outer minima dominate transfer. Outer Johnson loses. |
| $(2,6,3),(3,6,5)$ | 19 | 18 | Both wire times dominate both outer machines. Both Johnson rules lose. |
| $(3,2,2),(4,1,4)$ with $K=2$ | 12 | 13 | Augmented Johnson reverses the pair and loses under blocking. |

All are realised by $\theta=1/2$, $p=x/2$, $q=z/2$, $B=1$, $w=y$. Even the one-sided sufficient bound is unnecessary. For identical jobs $(1,2,1)$ the two orders tie despite its failure. Shortest KV wins in the first row and loses in the third. These are comparisons inside a permutation shop. They do not settle scheduling with separate stage orders or dynamic reassignment.
