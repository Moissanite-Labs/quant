# Circuit-aware SwiGLU L27 clipping: gate/value isolation, the bit-convexity barrier, and the unconstrained 2-bit clip rescue

## Question

In the last four layers of a 28-layer SwiGLU model, does quantizing the gate and the value matrix separately damage prose and arithmetic differently? At equal bits, which allocation is best, and does the inverted (INV) or the surgical (SURG) alternating pattern win? And can the last layer's down-projection be clipped block by block with a gain-weighted Gram rule, on a grid that is allowed to go below 0.65?

## Status

`complete`, 2026-12-20. Two models, base and instruct. This record was **not preregistered**: the data was produced in an external offline CPU campaign before this record was written, and is committed here with its SHA-256 receipts. The plan of what was run is stated below so the record can be reproduced and checked.

## Result in short

1. **Gate and value are not interchangeable, and both models agree in prose.** Quantizing only the gates of layers 24-27 to 2 bits costs a mean KL of 0.1721 (base) and 0.1388 (instruct); quantizing only the values costs 0.2291 and 0.2048. Value-only 2-bit is the more damaging of the two on prose on both models. The arithmetic side of the dissociation replicates only partially (on base, value-only 2-bit preserves arithmetic better, 140 vs 137 correct; on instruct the accuracies tie).
2. **At equal bits, 3/3 beats every mixed allocation, on both models.** The best equal-bit condition is gate 3 / value 3 (KL 0.0453 base, 0.0475 instruct); the worst is gate 4 / value 2 (0.2340 and 0.2099). The inverted pattern INV beats the surgical pattern SURG on both models (0.1918 vs 0.2181 base; 0.1586 vs 0.1895 instruct) — no flip between base and instruct.
3. **The 0.65 clip floor was a grid wall, and freeing it separates four loss metrics that were byte-identical at the wall.** On the legacy 2-bit grid (0.65..1.00), FROB_MSE, RAW_E_GRAM and GAIN_EGAMMA_GRAM each pinned 70 of 70 blocks at 0.65 on both models, giving identical matrices. On the unconstrained grid (0.35..1.00) the mean alphas separate (base: ACT 0.5321, RAW 0.5736, GAIN 0.5821, FROB 0.5986; instruct: ACT 0.5214, RAW 0.5757, GAIN 0.5793, FROB 0.5986) and every pairwise block difference is nonzero. Against RTN_MAX the best KL falls from 0.6176 to 0.1269 (base, FROB_MSE) and from 0.6362 to 0.1254 (instruct, RAW_E_GRAM).
4. **Below-FP32 perplexity at positive KL is logit-norm damping, not a free win.** The 3-bit ACT_EGAMMA_CAL clip beats the unchanged model's perplexity (28.9793 vs 29.9347 base; 30.5398 vs 31.2965 instruct) while its KL against the unchanged model is positive (0.0500 and 0.0469): the logit norm shrinks 5.45% and 6.39% and the entropy rises 7.25% and 8.47%. In the extended 2-bit grid the shrinkage goes too far and the perplexity rises back above FP32.
5. **The bit-convexity barrier is consistent with the published quadratic model.** Dropping one bit in the isolated conditions grows prose KL 5.53x to 8.50x, above the 2^-2b per-bit factor of 4x, on all four slices of both models. Under the equal-rate quadratic model of Proposition 1 in the [published paper](https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25), the per-bit error variance scales as 2^-2b: at equal sensitivities the uniform (3,3) allocation is the unique equal-budget minimum, the (2,4) and (4,2) splits are worse by the exact 17/8 = 2.125 convexity factor, and an asymmetric (4,2) split beats (3,3) only when the sensitivity ratio w_v / w_g exceeds 4. The measured equal-bit results agree: G3_V3 has the lowest KL of the 6-bit allocations and G4_V2 the highest on both models.

## What was run

**The models.** Qwen2.5-1.5B (base, `B`) and Qwen2.5-1.5B-Instruct (instruct, `I`), FP32 on CPU, offline, from the local Hugging Face cache. All in-suite cache and down-shortcut verifications are exactly 0.0.

**The conditions.** Isolated layers 24-27, gate-only vs value-only at 2 and 3 bits; the eight equal-bit E2 conditions on layers 24-27 (G3_V3, G4_V2, G2_V4, SURG, INV, G4_V4, G5_V3, G3_V5); and the last layer's down-projection clipped in 70 blocks of 128 columns with five selection metrics (RTN_MAX, FROB_MSE, RAW_E_GRAM, GAIN_EGAMMA_GRAM, ACT_EGAMMA_CAL) on the legacy grid 0.65..1.00 at 2 and 3 bits and on the unconstrained grid 0.35..1.00 at 2 bits.

**The score.** Prose: mean KL (nats) and NLL against the unchanged model on 12 authored test passages (766 positions). Arithmetic: a 142-prompt panel (71 digit, 71 word) scored by last-token accuracy and margin. The calibration passages are never in the test set.

## Files

| File | What it holds |
|---|---|
| `run.py` | The self-contained probe: inlines the test and calibration passages, the arithmetic panel and every helper. No imports beyond torch and transformers. |
| `results_complete.json` | The merged results for both models, with the 3x R4 parity receipts in `r4_parity`. |
| `verify_results.py` | Fast standard-library verifier (under one second): file integrity, 3x R4 receipts, zero verification differences, the 2^-2b barrier, and a bare-assert hygiene scan. |

## Provenance and receipts

The data was produced by an external offline sweep: three runs per model under `-I -B`, `-I -O -B` and `-I -B -W error`, byte-identical each time. The per-model run SHA-256 receipts are recorded in `results_complete.json` under `r4_parity` (B `9d20e3acdd80...`, I `7ff0720a025a...`); the archived merged file hashed to `9bc77e74fc76...`. The committed `results_complete.json` relabels the suite and script name fields for public hygiene; every measurement and every SHA-256 receipt is unchanged, and the committed file hashes to `48ab95c0f1b6...`.

## Reproduce

Fast verification (standard library only, under one second):

```bash
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_results.py
```

The verifier's output is byte-identical across the three isolated modes (`-I -B`, `-I -O -B`, `-I -B -W error`).

Full sweep (needs torch, transformers, and both models in the local Hugging Face cache; about 37 minutes per model on CPU):

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -I -B run.py --model B --out results_B.json
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -I -B run.py --model I --out results_I.json
```

## Reference

Proposition 1 (bit-allocation convexity barrier) as published: https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25. Companion repositories: [Moissanite-Labs/quant](https://github.com/Moissanite-Labs/quant) and [Moissanite-Labs/interp](https://github.com/Moissanite-Labs/interp).

## Limits

Every 2-bit condition stays above the unchanged model's perplexity on both models (best 2-bit: 31.8304 base, 33.3134 instruct, vs 29.9347 and 31.2965); only 3-bit loss-based clipping dips below it. One block stays pinned at the 0.35 floor (instruct, ACT_EGAMMA_CAL), so the floor is not proven fully unconstrained there. On base the extended-grid ACT_EGAMMA_CAL has higher prose KL than the legacy-grid ACT — ACT trades prose KL for arithmetic, and the KL-optimal extended metric is FROB_MSE (base) and RAW_E_GRAM (instruct).
