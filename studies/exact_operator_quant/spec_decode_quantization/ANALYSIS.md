# How much of a draft can the target keep?

If a draft puts too much probability on one token, the verifier can return the excess to the tokens that received too little. In the greedy limit the same error can move the entire distribution. The memory reservation has to be made before the verifier knows which of those two situations it is in.

## One token and its replacement · N0

Let $p$ be the target law and $q$ the draft law on a finite vocabulary at a fixed prefix. Propose $i$ from $q$ and accept with probability $\min(1,p_i/q_i)$ on its support. The mass kept at $i$ is $\min(p_i,q_i)$. Therefore

$$
\alpha=\sum_i\min(p_i,q_i)=1-\tfrac12\sum_i|p_i-q_i|=1-\mathrm{TV}(p,q).
$$

The mass still owed is $(p_i-q_i)_+$. It sums to $1-\alpha$, so on a rejection draw from this residual divided by its sum. Skip that step if $\alpha=1$. This also handles a token with $q_i=0$. The returned law is exactly $p$. Every coupling places at most $\min(p_i,q_i)$ on diagonal entry $i$, and rejection and replacement have disjoint supports. The construction attains the maximum probability of agreement. This argument uses only rational arithmetic for rational laws.

## Where the factor of two goes · N0

Write $q_i=p_i r_i/u$, where $u=\sum_i p_i r_i$ and $0<m\le r_i\le M$. A constant multiplier leaves the law fixed. Otherwise the positive part of $r-u$ lies below the chord from $m$ to $M$. Taking its expectation gives

$$
\mathrm{TV}=\frac{\mathbb E_p (r-u)_+}{u}
\le \frac{(M-u)(u-m)}{u(M-m)}
=\frac{\sqrt M-\sqrt m}{\sqrt M+\sqrt m}
-\frac{(u-\sqrt{mM})^2}{u(M-m)}.
$$

For a nontrivial equality the supported multipliers have to be endpoints and their mean has to be $\sqrt{mM}$. Put target mass $\sqrt m/(\sqrt M+\sqrt m)$ on $M$ and the rest on $m$. This is already possible on two tokens.

For logits $z$ and $z+\delta$ at temperature $\tau>0$, take $r_i=\exp(\delta_i/\tau)$. A common shift cancels. Writing $d=\max_i\delta_i-\min_i\delta_i$ and $|\delta_i|\le\varepsilon$ gives

$$
\mathrm{TV}\le\tanh\!\left(\frac d{4\tau}\right)
\le \tanh\!\left(\frac{\varepsilon}{2\tau}\right)
=\frac{t-1}{t+1},\qquad t=e^{\varepsilon/\tau}.
$$

The endpoint **ratio** is $t^2$. Its square root enters the sharp constant. Choose $z=(0,\varepsilon)$ and $\delta=(\varepsilon,-\varepsilon)$. The laws swap their masses $1/(1+t)$ and $t/(1+t)$. This is an exact exponential identity and a rational family whenever $t$ is rational. For $t=3$, $p=(1/4,3/4)$ and $r=(3,1/3)$ attain TV $1/2$. Balanced $p$ gives $q=(9/10,1/10)$ and TV $2/5$. In general the balanced example gives $(t^2-1)/(2(t^2+1))$. The proposed ceiling $\tanh(\varepsilon/\tau)$ is valid and loose for positive finite $\varepsilon/\tau$.

## Which side of a tie? · N1

Subtract the maximum before exponentiating. At fixed logits, as $\tau\downarrow0$ each maximiser contributes one and every other term tends to zero. With maximiser sets $A$ and $D$ for target and draft,

$$
\alpha_{0^+}=\frac{|A\cap D|}{\max(|A|,|D|)}.
$$

It equals one exactly when the sets coincide. With two unique winners, changing the winner takes acceptance from one to zero. At a draft tie between the target winner and one rival it is $1/2$. A deterministic first-index decoder instead compares the two selected indices, including at a tie.

Let $h$ be the unique target winner. With separate logit error radii $e_i$, the smallest possible stored gap to $j$ is $z_h-z_j-e_h-e_j$. The strict winner survives the whole closed box iff all these numbers are positive. For a common radius this is $\Delta=z_{(1)}-z_{(2)}>2\varepsilon$. At equality a tie is possible, below it a strict flip is possible. A particular perturbation can preserve the winner even below the threshold. For a fixed context $x$ and independent head entry errors bounded by $b_{ik}$, replace $e_h+e_j$ by

$$
\sum_k |x_k|(b_{hk}+b_{jk}).
$$

This weighted $\ell_1$ expression is attained by opposing signs along $x$ in the two rows. Rounding a specific head need not realise those signs.

What has measure zero? In continuous logit space the separating tie hyperplanes do. The open regions where the winners disagree have positive volume. A quantiser can even map a positive volume to a tie. In two coordinates with target gap $\Delta>0$ and signed draft gap $s$, write $\sigma(v)=1/(1+e^{-v})$. Then

$$
\alpha_\tau=1-|\sigma(\Delta/\tau)-\sigma(s/\tau)|.
$$

The one-sided greedy values across $s=0$ are zero and one. Along $s=\lambda\tau$ the limit is $\sigma(\lambda)$. The transition therefore occurs on a gap scale of order $\tau$. Softmax is smooth at positive temperature, overlap is continuous with possible kinks, and the TV bound stays valid. For fixed positive error its acceptance guarantee tends to zero. There is no uniform convergence across the tie.

## When to stop proposing · N0 and N1

Normalise a target pass to one unit, charge $c\ge0$ per draft token and assume that verifying a block costs one pass whatever its length. Emit the accepted prefix and one replacement or bonus. Ignore end-of-sequence truncation. If the conditional probability of accepting the next proposal given survival so far is $a$ at every depth, survival to depth $j$ has probability $a^j$. Summing tail probabilities gives **emitted** tokens $E_g$ and speed $S_g$ for lookahead $g=\gamma$,

$$
E_g=\sum_{j=0}^g a^j,\qquad
S_g=\frac{E_g}{1+gc}
=\frac{1-a^{g+1}}{(1-a)(1+gc)}\quad(a\ne1).
$$

$E_g-1$ counts accepted proposals. $E_g=g+1$ at $a=1$. For $g>0$, $S_g>1$ iff $\sum_{j=1}^g a^j>gc$. Some positive length wins iff $a>c$ since every term is at most $a$ and length one attains the threshold.

Cross multiplication gives the sign of the next gain,

$$
D_g=(1+gc)a^{g+1}-cE_g,\qquad
D_{g+1}-D_g=-(1-a)(1+(g+1)c)a^{g+1}.
$$

Stop at the first nonpositive $D_g$ or the cap, starting at zero for optional and one for forced speculation. This picks the shortest maximiser, with exact comparisons over $\mathbb Q$. For $0<a<1$ and $c>0$ the difference test eventually turns negative. At $a=0$ take the shortest length. At $a=1$ the gain has sign $1-c$. With no cap there is no finite maximiser for $a=1,c<1$ or $0<a<1,c=0$.

* Price an INT3 draft at $c=1/8$ with $a=3/4$ and INT8 at $c=3/8$ with $a=7/8$. Both have $D_3>0>D_4$. The cheaper draft wins $781/384$ to $15961/10240$. These pairs are assumptions about cost and acceptance.
* For an actual rounding reversal take $x=(1,1,0)$ and rows $(3/7,3/7,0)$ and $(4/7,0,1)$. The last coordinate sets the shared peak without entering the logits. Symmetric nearest INT4 has step $1/7$ and preserves $(6/7,4/7)$. INT2 has step one and produces $(0,1)$. Along the linear interpolation from full to two-bit logits the gap is $(2-9u)/7$, so the boundary is $u=2/9$. With cap four and costs $1/5$ and $1/10$, the greedy optima among positive lengths are $25/9$ at four and $10/11$ at one. Every positive two-bit length loses.
* At $\tau=1/(14\log 2)$, target and two-bit draft put $16/17$ and $1/16385$ on the first token. Thus $a=16402/278545<1/10$. Even the best positive speed is $589894/612799$. Allowing zero gives exactly one in both losing cases.

These calculations use conditional survival. For example, a block that is perfect or completely wrong with equal probability has first-step acceptance $1/2$ and $E_2=2$. Redrawing that state at each step gives $E_2=7/4$. The same first-step mean can imply different optimal lengths.

## Page admission · N1

Fix a verification window with the same duration for all candidate allocations. Reserve the ordinary token and pinned history separately. Let request $i$ have $s_i$ spare slots on its last private page of size $P$. Speculating $g$ tokens reserves the full burst, even if the very first proposal is rejected. Additional pages are

$$
w_i(g)=\left\lceil\frac{\max(0,g-s_i)}P\right\rceil.
$$

If the last page is full, a single token already needs another page. No two requests share a partial page. The following recurrence also works for arbitrary nonnegative integer charges with $w_i(0)=0$. For budget $k$ initialise $F_0(k)=0$ and set

$$
F_i(k)=\max_{0\le g\le G,\ w_i(g)\le k}
\{F_{i-1}(k-w_i(g))+E_i(g)\}.
$$

Remove the last choice from an optimum. Its prefix must maximise value in the remaining budget, since a better prefix could replace it. Conversely every displayed choice appends a fitting burst to a feasible prefix. Induction proves optimality and zero overflow. Keep a predecessor per state to recover the plan in $O(BKG)$ arithmetic operations and $O(BK)$ storage for positive $K,G$. The small replay stores tuples directly and breaks ties lexicographically. For rational rates a common denominator makes the values integral too. The eighths in the sweep need only $8^4=4096$ ticks per token.

The window objective is the expected number of tokens across requests per common pass. Expectations add without independence across requests. If wall time varies with the plan, maximising this sum alone need not maximise tokens per second.

### A guarantee before any proposals arrive

Suppose each request has a centred bound $t_i=e^{\varepsilon_i/\tau}$ at **every reachable prefix**. Even if the logits depend on all earlier acceptances, conditional survival at each depth is at least $l_i=2/(1+t_i)$. Induction bounds the chance of reaching depth $j$ from below by $l_i^j$. Feed $E_i(g)=\sum_{j=0}^g l_i^j$ to the same recurrence. For each fixed plan this lower bound is attained simultaneously by repeating the two-point swap for each request at every prefix. The resulting plan maximises worst-case emitted tokens over this class of laws. This sharpness uses freely chosen bounded perturbations. A shared quantised head can restrict which histories realise them.

Take $t=(2,3)$, $s=(2,0)$, $P=3$, $K=1$, $G=3$. The first request has the better floor yet can already draft two tokens for free. Spending the page on its third proposal buys $8/27$, whereas the second request gains $1/2+1/4+1/8$. The plan $(2,3)$ guarantees $19/9+15/8=287/72$. With the best fitting uniform plan $(2,2)$ the guarantee is smaller by $1/8$. The oracle minimises over varying two-point laws at each depth before comparing plans.

### Admission sweep

Seeds 51000 through 51023 draw five rates uniformly from $\{0,1/8,\ldots,1\}$ and five slacks uniformly from $\{0,1,2\}$. Use $P=3$, $G=4$, and every capacity from zero through the charge of five full lookaheads. Fluid uses the unrounded slot charge divided by three. Nearest rounds each such fraction to the nearest integer. Both optimise under their own charges. Test the chosen plan against actual whole pages. Fixed always proposes three. Uniform chooses the best fitting common length including zero.

| Plan | Overflow windows / 184 | Excess pages | Fitting windows | Strict DP wins on fits | Total work on fits | Extra work from DP on those fits |
|---|---:|---:|---:|---:|---:|---:|
| Integer pages | 0 | 0 | 184 | 0 | 1973771/1024 | 0 |
| Uniform | 0 | 0 | 184 | 159 | 100867/64 | 359899/1024 |
| Fixed three | 120 | 360 | 64 | 64 | 86453/128 | 275131/4096 |
| Fluid | 97 | 136 | 87 | 0 | 3645787/4096 | 0 |
| Nearest | 137 | 415 | 47 | 0 | 2247263/4096 | 0 |

The integer policy gains 22.30% over feasible uniform across all capacities. Both relaxed policies tie it whenever they fit, as they must. Their feasible sets contain every physically feasible plan, so a relaxed optimum that fits is itself optimal. The overflow counts measure how often that proviso fails. No recovery time or dropped work was assigned to a failed plan. In `certificate.json` each batch lists its plans in increasing budget order. A string contains one digit per request. Columns follow `methods`.

## Why? From the observation to bedrock

BEDROCK_MARKER: YES

**Why can a faster draft lose?** The verifier pays for all proposals up front. A proposal at depth $j$ contributes only on the event that the whole prefix survives. Reducing the price of a proposal can still increase the cost of an emitted token.

**Why can verification lose so much agreement while preserving the target exactly?** A coupling cannot keep mass that one of its marginals does not contain. The event $\{i:p_i>q_i\}$ alone witnesses the entire TV difference. Any joint draw must disagree at least that often. The residual sampler spends precisely that probability to repair the law.

**Why does temperature change the comparison?** A logit difference enters odds divided by temperature. The log partition $\tau\log\sum_i e^{z_i/\tau}$ lies between $\max z$ and $\max z+\tau\log n$. Its gradient is softmax. In the limit the potential becomes a piecewise linear maximum with a constant gradient inside each winner region. A tiny move across a face can replace one gradient by another. The tie calculation specifies what survives on the face itself.

**Why does an exact acceptance guarantee still leave an allocation problem?** A probability prices an expected token. A page must exist for a possible token. Two one-slot deficits on separate requests need two pages even if both slots would fit in one shared page. The remaining integer budget is the information a prefix of the allocation must pass to its suffix.

## Unlock horizon

The next measurement would be the survival curve at each depth conditional on the draft margin and the free slots already owned by the request. Replace $a_i^j$ by that measured survival probability and the additive recurrence still applies. A second measurement would time verification by batch shape. If duration depends only on maximum lookahead, enumerate that maximum, constrain at least one request to attain it and divide each optimum by its measured duration. A timing dependence on the whole vector would require more state. These are testable extensions. The synthetic heads supply neither a serving trace nor a latency measurement.
