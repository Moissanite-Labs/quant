# Error feedback across the whole row, in the Q4_0 layout

## Question

Pull request [#153](https://github.com/Moissanite-Labs/quant/pull/153) writes stock GGUF files with weighted scales and inverse-Cholesky error feedback. Its feedback stops at the edge of the format's block. For Q4_0, which holds 180 of the 210 projections of SmolLM2-135M there, that is 32 columns.

The format asks for one scale per 32 weights. It does not ask the feedback to stop there. What does feedback across the whole row buy, at the same bytes and for the same decoder? And should the ridge grow as the bits fall?

## Status

`exploratory`, 2026-12-21. **Not preregistered.** The first four arms were run as a pilot and the others were chosen after seeing them. One model, two texts, simulated rounding: no GGUF file was written and llama.cpp was not run.

## Result in short

1. **Full-row feedback is ahead of 32-column feedback at every bit width tried**, at ridge 0.15 and 4,096 calibration tokens:

   | Bits | KL Alice, 32 columns | full row | change | KL Pride, 32 columns | full row | change |
   |---|---:|---:|---:|---:|---:|---:|
   | 4 | 0.10255 | 0.08955 | -12.7% | 0.10211 | 0.09166 | -10.2% |
   | 3 | 0.47986 | 0.36830 | -23.2% | 0.51459 | 0.35831 | -30.4% |
   | 2 | 3.13082 | 1.88295 | -39.9% | 2.85201 | 1.69056 | -40.7% |

   Every paired 95% interval of these changes is below zero. At 4 bits the change was -8.2% to -15.0% over the three ridges tried with 4,096 tokens. At 2 bits the model is still not usable: perplexity 90.975 against 12.625 on Alice.
2. **256 columns get much of it.** At 4 bits and ridge 0.05, KL is 0.09380 and 0.09588, against 0.10442 and 0.10489 for 32 columns and 0.09036 and 0.08911 for the full row. On Alice the interval for the step from 256 to the full row reaches zero.
3. **The fitted scales matter more than the span.** Full-row feedback on scales set from the signed peak scores 0.17072 and 0.17970, about twice the KL of the same feedback on weighted scales, and worse than weighted scales with no feedback (0.11313 and 0.11256).
4. **The ridge does not follow 4^-b here.** Of the values tried, 0.15 is the best at 3 and at 2 bits on both texts. At 4 bits, 0.015 to 0.15 are close and the two texts disagree on the order. I had expected a larger ridge to win at 2 bits. At 0.5 and 1.5 it loses.
5. **Fewer calibration tokens shrink the gain on one text.** With 512 tokens in place of 4,096 the 4-bit change is -5.1% on Alice and -14.7% on Pride.
6. **Two ideas failed.** Fitting each scale with the conditional variances in place of diag(H) raises KL by 43.7% and 34.3%. Calibrating each layer on the output of the layers already rounded is a tie on Alice and 5.9% worse on Pride.

`results.out` has all 31 arms and every interval.

## What was run

**The model.** `HuggingFaceTB/SmolLM2-135M`, FP32 on CPU, in a short forward pass written for this record. All 210 projections are rounded. The embedding, the tied head and the norms are not.

**The rounding.** One signed scale per 32 weights and codes from -2^(b-1) to 2^(b-1)-1, which is the Q4_0 layout at 4 bits. The scale is searched over 17 ranges of each sign with a weighted least-squares refit. It is kept in FP32, where a file stores FP16. Feedback goes left to right with the factor of the ridge-shifted Gram matrix. With the full row, the scale of a group is fitted when the feedback reaches it.

**The texts.** Calibration on the opening of *Frankenstein*, in windows of 512 tokens. Scoring on the first 16 windows of 512 tokens of *Alice's Adventures in Wonderland* and of *Pride and Prejudice*, on the second half of each window: 4,080 positions a text. No text is in both sets. The Project Gutenberg header and licence are cut off.

**The score.** Mean KL in nats from the FP32 model, and perplexity. The intervals are a paired bootstrap over the 16 windows of a text. They say nothing about other texts or models.

**Agreement with #153.** Rounding to nearest gives KL 0.23847 on Alice here. #153 reports 0.2413 for its mixed Q4_K and Q4_0 file, on the same book with its own cut of the text.

## Limits

- **The 32-column arm is not #153's encoder.** It has the same scales and the same feedback span. It does not have #153's choice among three candidates for each block, or its refinement pass. The comparison here isolates the span and does not score #153.
- SmolLM2-135M is small, and nothing here was run on a wide model. Full-row feedback needs a K x K Gram matrix for each input, where #153 keeps only the diagonal blocks. For wide projections 256 columns may be the better trade.
- One calibration text and one order of columns.
- The pilot ran before the script had its final form. Every row in `results.jsonl` comes from `run.py` as committed, and the KL of every window is identical to the first run of the same arm. The `variant` label, which the hub's checker asks for, was added to `run.py` and to the rows afterwards.

## Next

Put the span into #153's encoder as an option, for Q4_0 and Q4_K, and score real files in llama.cpp against stock imatrix at equal bytes. Write the plan first. [notes/open-pr-suggestions-2026-12-21.md](../../notes/open-pr-suggestions-2026-12-21.md) ranks this beside the other proposals.

## Reproduce

Python 3.11 or later, with `torch` (2.16.0+cpu here), `safetensors` (0.8.0) and `tokenizers` below 1.0. An arm takes one to two minutes on one core.

```bash
W=/path/to/work; mkdir -p "$W" rows
for f in config.json tokenizer.json model.safetensors; do
  curl -sSL -o "$W/$f" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/$f"
done
for i in 84 11 1342; do curl -sSL -o "$W/$i.txt" "https://www.gutenberg.org/cache/epub/$i/pg$i.txt"; done
export OMP_NUM_THREADS=1
python3 run.py --dir "$W" fp 0 4 512 0 h      # writes the reference states the other arms read
xargs -P4 -I{} sh -c 'set -- {}; python3 run.py --dir "$0" "$@" > "rows/$(echo "$*" | tr " " _).json"' "$W" < arms.txt
```

`results.jsonl` holds one row for each line of `arms.txt`, in that order. `run.py` checks the SHA-256 of every input and stops on a different file. Project Gutenberg revises its texts, so a later download may not match.

```bash
python3 -I -B summary.py | diff - results.out
python3 -I -B open_pr_checks.py ../tangential-kronecker-l27-clipping-2026-12-20/results_summary.json | diff - open_pr_checks.out
```

The second reads the results of pull request #207, from its record in this repository.

## Files

| File | What it holds |
|---|---|
| `run.py` | One arm: rounding, forward pass and score |
| `arms.txt` | The 31 arms |
| `results.jsonl` | One row an arm, with the KL of each window |
| `summary.py`, `results.out` | The tables and the paired intervals |
| `open_pr_checks.py`, `open_pr_checks.out` | Checks on open pull requests that the note quotes |

## Disclosure

Written and run by an AI agent session at the owner's request, on 2026-12-21. No second reader has checked it.
