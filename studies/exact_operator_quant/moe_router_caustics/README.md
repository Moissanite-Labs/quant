# Which token pays for rounding the router?

In a sparse mixture of experts (MoE) I can leave a token's scores at $(5,1)$, change a single weight by an arbitrarily small amount and have the token lose its place. The weight acts on an earlier token. It takes the last place at the first expert.

In the [two-token calculation](ANALYSIS.md) the lost request costs 45 units of weighted preference. Sending the second token to its next choice costs 36. Giving the first token its second choice instead costs $1/1024$. The distinction matters for quantisation because even a perfect certificate of the second token's top choice says nothing about that place.

**N0** covers the operators, accounting and standard identities. **N1** covers the conditional bounds, exact examples and paired synthetic observations. These are local scope labels. The arguments are by hand with finite rational checks. They carry no claim of novelty, independent review or performance on trained systems. No trained weights are used or distributed (`WEIGHTS=0`).

## Replay

From this directory with Python 3.11 or later, Bash and standard shell utilities, run

```sh
bash replay.sh
```

[The plan](PLAN.md) fixes the comparisons. [The oracle](oracle.py) reconstructs [the certificate](certificate.json) from closed forms and whole-batch enumeration. [The verifier](verify.py) computes the same bytes using score boxes, actual rounding and a dynamic program over loads. [The experiment](ablation.py) checks [every seed](ablation.csv) and [the compact summary](summary.json) byte for byte. [Replay](replay.sh) checks the [hashes](SHA256SUMS), runs each program in three isolated modes and requires twelve deliberate faults to fail at the intended checks under optimisation.

## What changes at equal cost?

All three plans below spend 144 packed bytes plus two common scale fields on six router rows and twelve expert rows of length sixteen. The first number is bits per router coefficient. The second is bits per expert coefficient. The target is unlimited service with unrounded scores and experts.

| Bits | Changed sets / 2,304 | Drops / 4,608 | Unlimited MSE | FIFO MSE | FIFO wins, ties, losses against 4/4 |
|---|---:|---:|---:|---:|---|
| 8/2 | 24 | 919 | 0.566338 | 0.783631 | 0, 0, 24 |
| 4/4 | 405 | 924 | 0.043148 | 0.328236 | 0, 24, 0 |
| 2/5 | 1,700 | 1,499 | 0.381764 | 0.657332 | 0, 0, 24 |

Eight router bits preserved almost every choice and gave the largest mean error on these inputs. The exact examples show how to reverse that result. Keep the router fixed and give the two experts opposite values. At 8/2 the output is exact, while 4/4 incurs squared error 35,280,000. Bring their values within one unit of each other and 2/5 incurs error one against 491,401 for 8/2. The [crossover calculation](ANALYSIS.md) gives the input mixture at which 8/2 overtakes 4/4.

## What if only the router changes?

The top-$k$ experiment keeps the experts exact. Each of 24 seeds supplies 32 calibration points per frame and 96 fresh tokens in eight ordered batches. Choose two of six experts and allow each four places per batch. Each accepted output gets weight one half. A swap means a changed **set** before admission. Drops count individual requests after FIFO. The counts below give exact rates with 2,304 tokens and 4,608 requests per row. The displaced column counts previously admitted requests lost on tokens whose set stayed fixed. The unrounded router already loses 924 requests.

| Grid | Storage | Swaps | Drops | Displaced | Unlimited MSE | FIFO MSE |
|---|---|---:|---:|---:|---:|---:|
| Exact | Original | 0 | 924 | 0 | 0 | 0.298580 |
| INT2 | Raw | 1,700 | 1,499 | 163 | 0.383638 | 0.657990 |
| INT2 | Per row | 1,062 | 968 | 134 | 0.130964 | 0.410949 |
| INT2 | FWHT | 1,729 | 1,414 | 125 | 0.383853 | 0.675289 |
| INT2 | PCA | 1,740 | 1,390 | 121 | 0.419875 | 0.699824 |
| INT3 | Raw | 795 | 898 | 110 | 0.065856 | 0.342885 |
| INT3 | Per row | 440 | 918 | 89 | 0.032122 | 0.320508 |
| INT3 | FWHT | 738 | 891 | 112 | 0.059763 | 0.346646 |
| INT3 | PCA | 759 | 893 | 103 | 0.059301 | 0.343123 |
| INT4 | Raw | 405 | 924 | 85 | 0.025576 | 0.318185 |
| INT4 | Per row | 184 | 925 | 50 | 0.011377 | 0.304303 |
| INT4 | FWHT | 392 | 914 | 83 | 0.025932 | 0.330877 |
| INT4 | PCA | 335 | 912 | 69 | 0.021932 | 0.315761 |
| FP4 E2M1 | Raw | 311 | 933 | 80 | 0.023327 | 0.322262 |
| FP4 E2M1 | Per row | 206 | 926 | 61 | 0.012683 | 0.306039 |
| FP4 E2M1 | FWHT | 280 | 926 | 66 | 0.017007 | 0.310406 |
| FP4 E2M1 | PCA | 251 | 928 | 51 | 0.017213 | 0.313036 |

The randomised fast Walsh–Hadamard transform (FWHT) cut the INT3 swap rate from 34.51% to 32.03% and the drop rate from 19.49% to 19.34%. Its FIFO error rose. Even at equal drop counts the tokens can differ. Raw INT4 and exact routing both lost 924 requests, yet 85 previously served requests disappeared on tokens that kept their choices. The per-row arm uses six peaks against one for the others. This table compares routing effects and excludes transform and scale storage costs.

## Controls and distribution shift

| INT3 FWHT inputs and experts | Swaps | Drops | Unlimited MSE | FIFO MSE |
|---|---:|---:|---:|---:|
| Original | 738 | 891 | 0.059763 | 0.346646 |
| Randomly reassigned experts | 738 | 891 | 0.205774 | 0.312906 |
| Isotropic inputs | 782 | 790 | 0.061865 | 0.241169 |

The first expert coordinate originally equals its router score. Randomly reassigning entire experts preserves every routing decision while breaking this relationship. Each control uses its own unrounded target. The isotropic control signs and permutes coordinates independently per input while preserving its length.

On the same shifted tokens, stale INT3 principal axes changed 823 sets and lost 901 requests. Refitting PCA changed 679 and lost 857. FIFO MSE fell from 0.300993 to 0.272694, improving on 17 of 24 seeds. The refreshed frame is also the frame in which the synthetic router coefficients were drawn. Even with that advantage the INT2 comparison split twelve to twelve.

The summary reports counts, then three per-coordinate losses rounded to six decimals and paired FIFO wins, ties and losses. The third loss uses the unrounded **capped** target. Comparisons use raw storage within format, fresh PCA for the stale arm and 4/4 for joint storage. The CSV retains exact fractions, including the number of replaced edges separately from the number of changed sets. Within-seed comparisons share inputs. The 2,016 rows represent 24 paired seeds.
