# When does FP4 beat INT4?

Take a channel with one entry equal to 12 and fifteen equal to 1. E2M1 represents the entire channel exactly. A Walsh–Hadamard transform turns it into one 27 and fifteen 11s, and INT4 now incurs less than a twelfth of the FP4 error. Run the same transform on the integers from 7 down to −8 and the preference reverses in the other direction.

Both formats use the channel peak as scale. INT4 has levels $k/7$ for $-7\le k\le7$. E2M1 has magnitudes $0,1,2,3,4,6,8,12$ divided by 12, reflected about zero. Ties go towards zero.

## Moving the bulk while holding the peak fixed

For a uniform input on $[-1,1]$, INT4 has mean squared error $1/588$ and FP4 has $7/1728$. The ratio is $343/144$. Each gap of width $g$ contributes $g^3/12$ to the unnormalised integral, so the wide gaps at the ends of the FP4 codebook matter disproportionately.

Now put a fixed fraction of the mass at the two endpoints and distribute the rest uniformly on $[-r,r]$. The spikes keep the scale fixed and incur zero error. For spike mass $0<\alpha<1$, the crest factor is $1/\sqrt{\alpha+(1-\alpha)r^2/3}$. The crossover in radius therefore corresponds to a different crest factor for each spike mass.

On $9/14<r<11/14$, the outer active levels are $5/7$ and $2/3$. The cubic terms in the two clipped integrals cancel. The FP4 minus INT4 **bulk** MSE is

$$
\frac{28224r^2-38976r+13313}{592704r}.
$$

The larger root lies in this interval. Its discriminant sits strictly between $4017^2$ and $4018^2$. Lean rules out a rational square root by descent on the denominator.

$$
\frac{761}{1000}< r_* = \frac{38976+\sqrt{16144128}}{56448}<\frac{762}{1000}.
$$

FP4 wins at $2/3$. INT4 wins at $4/5$, where the INT4 cell has already changed. Both comparisons use the clipped integrals directly.

## Two directions of inversion

The entries are sums of squared errors. Each transformed channel gets its own peak. The unnormalised Sylvester transform satisfies $\|H_{16}w\|^2=16\|w\|^2$ for every integer 16-tuple.

| Input | INT4 before | FP4 before | INT4 after | FP4 after |
|---|---:|---:|---:|---:|
| One 12, fifteen 1s | 375/49 | 0 | 240/49 | 60 |
| 7 through −8 | 88/49 | 32/9 | 1408/49 | 128/9 |

The ordering across each pair of columns is what matters. To compare error magnitudes across the transform, divide the two after columns by 16.

## Which error should a selector minimise?

For empirical context see Liu et al., [Fisher-Hessian Based Mixed-Format Quantization (arXiv:2612.20546)](https://arxiv.org/abs/2612.20546). The following example isolates the channel selection decision in FH-MFQ.

Take one 1, fourteen copies of $5/6$ and a final $1/10$. INT4 wins on squared distance, $431/44100$ against $467/1200$. But the last entry is closer to $1/12$ than to $1/7$. Give that coordinate weight a million and every other coordinate weight one in the diagonal Hessian $H$. The quadratic loss $e^THe$ falls from $1620007/882$ to $1669/6$ by choosing FP4, a factor greater than 6.5.

PC-WSC damping adds $3I/20$ to $H$. Since the added term favours INT4, the INT4 minus FP4 margin shrinks from $687332/441$ to $219938209/141120$. It stays positive. This is a statement about this channel.

## Reproduce

Run from this directory with Python 3 and Lean 4.36.0. The Lean library imports only Init. It evaluates the cubic antiderivative at cell boundaries in units of 1/168 and checks integer identities after clearing denominators.

```sh
for flags in '-B' '-O -B' '-B -W error'; do
  python3 -I $flags verify_int4_fp4_crossover.py || exit 1
  sha256sum INT4_FP4_CROSSOVER_CERT.json
done
cd lean
lake build
lake env leanchecker --fresh Int4Fp4Crossover
```

All three runs produce `de2aab06bdc0735d87e7b7714275cc23cb816b4847532deba290f6cdbe471a40`.

The JSON preserves the original payload byte for byte. Read `crossover_radius_r_star_surd` for the root. The scalar `3/4` is a legacy placeholder. Disregard the triangular MSE fields because the original integration routine extends cells that exclude zero to zero. The histogram diagnostics also use format-specific centres. Neither diagnostic enters the results above.
