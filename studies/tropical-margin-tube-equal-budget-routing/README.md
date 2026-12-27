# The tropical margin tube and equal-budget format routing

**Ahraz Arifuddin**

The distance from a logit vector to a change in its winning index is determined by two coordinates. Quantisation perturbs all of them. How much of the resulting uncertainty can we remove by changing the basis in which we quantise, and how much further can we go by letting each row choose its own format?

**Δ_margin > 2ε ⇒ 0 flips.** Across the two synthetic CPU studies there were **0 / 231,701** violations in the certified region, comprising 0 / 133,036 and 0 / 98,665. These are repeated comparisons across arms and controls, including the pilot in the first study and individual mask permutations in the second. No real LLM checkpoint was evaluated. Neither study makes a claim about checkpoint performance.

## The exact boundary

Let $i$ maximise $z$ uniquely, $\Delta_{\rm margin}=z_i-\max_{j\ne i}z_j$ and $\varepsilon=\|\hat z-z\|_\infty$. Along the entire segment $z(s)=z+s(\hat z-z)$, for every $j\ne i$ and $0\le s\le1$,

$$z_i(s)-z_j(s)\ge\Delta_{\rm margin}-2s\varepsilon.$$

Moving the winner down and the runner-up up by half their separation attains a tie. The distance in the infinity norm to the boundary of the tropical argmax cone is therefore exactly half the margin. The strict inequality matters. Enumerating three integer logits in 0 through 4 and perturbations in $\{-1,0,1\}^3$ gave 702, 51 and 0 flips below, at and above the threshold, taking the first maximum in a tie.

The tube comprises comparisons with $\Delta_{\rm margin}\le2\varepsilon$. An exit certifies a previously uncertified winner, an entry loses that certificate. A token can remain in the tube and retain its winner. In the first study only 1,893 of 129,791 comparisons with $1/2 < \Delta_{\rm margin}/(2\varepsilon)\le1$ flipped.

For finite logits, $V>1$, $T>0$ and $m=\max_i z_i$, the Archimedean log-sum-exp collar is

$$0 < T\ln\sum_i e^{(z_i-m)/T}=\operatorname{LSE}_T(z)-m\le T\ln V.$$

One summand is unity and all the others are positive and at most unity. The upper bound is attained when all logits coincide. With a unique dominant term an ultrametric norm gives the maximum norm exactly, hence zero collar. Tied terms can cancel. For the heavy-tailed reference logits the mean real collars at temperatures 0.1, 0.5, 1 and 2 were 0.027113, 0.763537, 2.456826 and 6.385466. The smallest was $1.71\times10^{-28}$.

## What leaves the tube?

With 64 inputs and 64 logits, I used 256 tokens per seed, reserving seed 600 for the pilot and 601–624 for evaluation. The correlated Student t inputs have five degrees of freedom and population Gram condition numbers from $10^3$ to $10^6$. The centred block-16 Walsh–Hadamard transform (FWHT) restores a BF16 mean. PC-WSC applies inverse-Cholesky error feedback with a 0.15 diagonal shift on a Gram matrix whose mean diagonal is one.

Of 6,144 tokens in native order, 5,763 were in the INT4 round-to-nearest (RTN) tube. KL is the mean forward divergence from the reference distribution at unit temperature, in nats.

| INT4 | Mean ε | Exits | Entries | Flips | KL |
|---|---:|---:|---:|---:|---:|
| RTN | 0.501524 | 0 | 0 | 1,455 | 0.016164 |
| FWHT | 0.248445 | 1,232 | 1 | 784 | 0.004532 |
| PC-WSC | 0.285295 | 895 | 14 | 913 | 0.004765 |
| FWHT + PC-WSC | 0.118923 | 2,765 | 1 | 426 | 0.000972 |

The exit count was super-additive. Combining the two operations certified 638 more tokens than the sum of their separate exit counts (47.98% against 21.38% + 15.53%). KL fell by a factor of 16.6 relative to RTN. The absolute KL reductions were sub-additive.

**Block-16 FWHT alone hurt FP4.** Mean ε rose from 0.319410 to 0.371874, flips from 1,103 to 1,128, and 352 entries outweighed 109 exits. Feedback alone gave 647 flips and the combination 581. For 2-bit weights the corresponding RTN, FWHT, feedback and combined counts were 4,416, 3,194, 3,508 and 1,871.

I required lower mean ε on at least 20 of 24 seeds and more exits than entries under each of two joint channel permutations preserving the reference logits. Feedback with and without FWHT passed against RTN in all three formats. FWHT alone passed against RTN for INT4 and 2-bit, and against centred Haar only for INT4. With feedback it beat Haar with feedback for INT4 and 2-bit. Neither shifted variant robustly beat its unshifted counterpart. Permuting the Gram channels alone left feedback with 0/24 wins against RTN in each format.

Global kurtosis tells us very little about where the energy falls within a block. Mean block peak/L2 fell from 0.763209 to 0.471188 for the heavy-tailed inputs and rose from 0.527907 to 0.538305 for the Gaussian control. In a further synthetic control of width 3,840 with an intermittent spike, kurtosis reached 358.19 and peak/L2 still rose from 0.528976 to 0.537313. Block-16 crest (peak/RMS) is four times this ratio.

## Does the row benefit from choosing its format?

At **4.00 bpw** each row of 3,840 weights occupies 1,920 bytes. The verifier packs and decodes every candidate before scoring. Base-15 packing accommodates the format, two regular scales, an exceptional block and its scale. The four-bit mean replaces the zero Walsh DC coefficient. This changes the mean and scale precision used above.

For each seed from 67001 through 67024, 256 tokens calibrate 32 rows and 256 fresh tokens measure the error. In the mixed regime half the rows have an amplified coordinate in every block and half concentrate a quarter of their energy in one coordinate per row. The Gaussian control uses independent normal inputs and weights.

The hybrid chooses between FWHT + PC-WSC INT4 and PC-WSC FP4 by minimising each row’s maximum absolute calibration error. This minimises the maximum over all calibration tokens and rows. We score the **mean** over fresh tokens of the maximum over rows. Even on the same tokens the two objectives can disagree.

The Fisher–Hessian mixed-format comparator uses unrotated PC-WSC candidates, a sampled-label diagonal Fisher estimate and exponent α = 0.5. The comparison therefore changes both the candidates and the selection rule. Each cell gives mixed / Gaussian results. Exits are relative to the 5,473 / 3,988 tokens in the RTN INT4 tube.

| 4.00 bpw | Mean ε | Exits | Flips | KL | Hybrid ε wins out of 24 |
|---|---:|---:|---:|---:|---:|
| RTN INT4 | 0.524652 / 0.233774 | 0 / 0 | 1,219 / 677 | 0.016779 / 0.004604 | 24 / 0 |
| RTN FP4 | 0.496175 / 0.259830 | 193 / 143 | 1,240 / 757 | 0.015515 / 0.005673 | 24 / 24 |
| FWHT + PC-WSC INT4 | 0.279470 / 0.240400 | 1,229 / 230 | 731 / 712 | 0.005089 / 0.004854 | 0 / 0 |
| PC-WSC FP4 | 0.501419 / 0.262110 | 167 / 150 | 1,195 / 793 | 0.015853 / 0.005800 | 24 / 24 |
| Fisher–Hessian | 0.501488 / 0.238818 | 168 / 161 | 1,159 / 681 | 0.015578 / 0.004752 | 24 / 1 |
| Hybrid | 0.282160 / 0.248295 | 1,210 / 191 | 746 / 744 | 0.005168 / 0.005151 | — |
| Shuffled mask | 0.290111 / 0.248609 | 1,154.65 / 195.95 | 743.90 / 735.55 | 0.005334 / 0.005172 | 14 / 14 |
| Inverted mask | 0.500677 / 0.255863 | 167 / 162 | 1,189 / 783 | 0.015779 / 0.005512 | 24 / 23 |

On mixed rows uniform FWHT + PC-WSC INT4 beat Fisher–Hessian routing on mean ε **24/24**, with **7.3× as many exits** and **3.06× lower KL**. On Gaussian data it won 8/24 and RTN INT4 had the lowest mean ε. The hybrid beat uniform FWHT + PC-WSC INT4 **0/24 in both regimes**. It tied on 11 mixed seeds and added 15 flips overall. Ties earn no win.

Neither regime met the 20/24 criterion against each of the first five arms and the shuffled control (20 permutations per seed preserving the format split). Inverting the mask increased mean ε relative to only RTN FP4 and transformed INT4 among the four uniform mixed-data arms, and only the two INT4 arms on Gaussian data. The Gaussian router chose INT4 on 507/768 rows, falsifying the prediction of complete collapse to INT4.

Heavy-row crest fell from 3.054 to 1.884 and sparse-row crest rose from 2.118 to 2.148. Yet calibration selected transformed INT4 on 382/384 heavy and 368/384 sparse rows. Resistance to crest reduction failed to predict an FP4 advantage.

Assigning INT4 to heavy rows and FP4 to sparse rows gave mean ε 0.294605. Reversing the assignment gave 0.500854, 170 exits, 1,103 flips and KL 0.014486. Crest alone gave 0.291663. Even allowing the router to see the scored tokens retrospectively gave 0.281764 / 0.241120, worse in both cases than uniform transformed INT4. These additional controls are excluded from the 43,710 + 54,955 certified comparisons in the routing study.

## Reproduction

Run from this directory with Python 3.14 and NumPy 2.5.5 available in the isolated environment.

```sh
python -I -B verify_tropical_margin_tube.py
python -I -B verify_equal_budget_hybrid_routing.py
```

The scripts regenerate [the margin certificate](TROPICAL_MARGIN_CERT.json) and [the routing certificate](EQUAL_BUDGET_ROUTING_CERT.json). Each records the source digest and the digest of its opening study design. Successful verification includes the negative routing result. The exact inequalities follow from the arguments above. The simulations use float64.
