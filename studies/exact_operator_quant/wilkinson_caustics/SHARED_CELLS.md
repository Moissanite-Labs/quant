# When two attracting targets share a stored state

In 56 of the 320 shifted INT4 trials both target orbits stayed at the same anchor, even though every stored block had smallest eigenvalue greater than one. Rotating the two copies of the block and then selecting the shift gave zero mergers. We derived the following classification **after** seeing this pattern.

Let $B=\begin{pmatrix}a&b\\b&d\end{pmatrix}$ be any symmetric stored unit-step INT4 block with $B-I\succ0$. Let $Q$ saturate to $[-7,7]$ and use nearest even. For $r\in\{3/4,1,5/4,3/2\}$ consider

$$
T_\pm(h)=Q(h-B(h-c\mp v)/4).
$$

In the original coordinates $c=(1,1)$ and $v=r(1,-1)$. Two identical copies under the orthonormal order-four Walsh matrix give an active pair $c=(2,0)$ and $v=(0,2r)$, and a zero pair which stays zero. In each basis $B$ denotes the block **after** storage there.

**Claim.** In the original coordinates a common fixed state exists exactly when

$$
r=3/4,\qquad \max(|a-b|,|d-b|)=2.
$$

In that case the anchor itself works. In the transformed coordinates there is no common fixed state. This decides terminal merger from the common start $c$. It makes no convergence claim for other starting states.

**Proof.** At a hypothetical common state $z$ put $w=z-c$ and $k=Bv$. In any interior coordinate, each of $-(Bw)_i\pm k_i$ must lie in $[-2,2]$ because the update divides by four. Hence $|(Bw)_i|+|k_i|\le2$. At a saturated upper endpoint only the lower inequality survives and $w_i>0$. The lower endpoint gives the reverse with $w_i<0$. In all cases

$$
w^\top Bw\le\sum_i |w_i|(2-|k_i|)\le 2\sqrt2\|w\|_2.
$$

For nonzero $w$ the left side strictly exceeds $\|w\|_2^2$. Thus $\|w\|_2<2\sqrt2$ and neither endpoint is reachable as a common state. In the transformed pair $|k_2|=2rd\ge3$ since $d$ is an integer greater than one. This is impossible.

For the original pair, if $|k_i|=2$, then $(Bw)_i=0$ and both ties demand an even $z_i$. So $w_i$ is odd. The same energy bound now yields

$$
1+w_j^2\le\|w\|_2^2<w^\top Bw\le2|w_j|\le1+w_j^2
$$

for the other index $j$, a contradiction. Therefore $\|Bv\|_\infty<2$ is necessary. It also suffices, since both updates stay at $c$. Finally $\|B(1,-1)^\top\|_2>\sqrt2$, so the maximum absolute component is an integer at least two. The only way its product with the allowed $r$ is strictly below two is the stated pair of conditions. For instance $B=2I$ and $r=3/4$ realise it.

**Exhaustion.** Positive leading pivot and $(a-1)(d-1)>b^2$ leave 226 matrices. For each, the verifier tries both coordinate systems and four radii, directly rounding at each of 225 candidate states including saturation. The classification agrees on all 1,808 combinations, with 16 admitting a common state, across 406,800 state tests. This finite check is independent of the benchmark orbit traversal. The argument uses the particular gate, integer spacing, dimension and target directions. A change of basis also changes the stored block, and a basis-specific minimum shift need not spend the same trace.
