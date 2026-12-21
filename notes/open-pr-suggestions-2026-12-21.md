# Suggestions for the quantisation methods, from the open pull requests

Written on 2026-12-21 from the pull requests open that day, their reviews and the records on `main`. "Measured" means the record [full-row-feedback-smollm2-135m-2026-12-21](../experiments/full-row-feedback-smollm2-135m-2026-12-21/README.md): one small model, not preregistered. "Checked" means `open_pr_checks.out` in that folder. Everything else is a proposal that nobody has run.

Some of the pull requests read here merged while this was written, #207 among them. What is said of them applies to the records as merged.

## Ranked

### 1. Feedback across the row, on weighted scales (#153). Measured

- #153 fits weighted scales and stops the feedback at the block: 32 columns for Q4_0, 256 for Q4_K.
- The PC-WSC encoders read on `main` (Gemma-4-26B, Goedel-Prover, Nanbeige4.3 and its v2 export) carry feedback across the row, on scales set from the peak or the range of a group.
- #149 does both, for its own E8 formats: feedback across the row, with each sub-scale chosen by the loss under the Cholesky factor. No encoder found here does both for a stock GGUF format, or among the PC-WSC encoders on `main`. On SmolLM2-135M, in the Q4_0 layout, both together cut KL against 32-column feedback by 10 to 13 percent at 4 bits, 23 to 30 at 3 and 40 to 41 at 2. Bytes and decoder do not change.
- The other half may be worth more on `main`: full-row feedback on peak scales had about twice the KL of the same feedback on weighted scales. Three of those four encoders set a symmetric scale from the peak, as that control did. Gemma's uses the range with a zero point, which is less crude, so expect less there.
- **Next:** an option in #153's encoder, scored as real files against stock imatrix at equal bytes. `calibrate.gram_tiles` there already streams the cross-block terms.

### 2. Compare E8 and Q4_K with calibration on both sides (#149, #153). Not run

- In #149 the `Q4_K` arm is fitted without calibration data (`zl_quantize_q4k_ls` takes the weights only). The best E8 arm uses it.
- Perplexity there goes from 55.86 (`Q4_K`) to 50.92 for E8 turned with no data, and to 40.41 once feedback is added. Most of the lead arrives with the calibration.
- #149's feedback crosses blocks and #153's does not. So the comparison needs suggestion 1 in #153 first, or it will credit the lattice with the span.
- **Next:** SQ4_E8Y with feedback against #153's calibrated `Q4_K`, same model, text and bytes. The speed result does not depend on this.

### 3. A_16 with feedback. Not run

A_16 is the arm to recommend at 4.5 bits with no data (hamming-lattices-real-weights-2026-11-24). No record found pairs it with error feedback. #149 shows a block version for E8. A block of 16 columns is the matching step.

### 4. Eight bits for token mixing (#188). Not run

- #188 compares token mixing at about 5.6 bits with BF16 and nothing between. Keeping it in BF16 takes the standalone prover from 19/80 to 23/80.
- Token mixing holds 29.7 percent of those weights (checked). At 8.25 bits, MXFP8 with its scales, the 400 linears would take 6.36 bits a weight against 8.66.
- **Next:** that one arm on the same 80 theorems, reported without the BF16 fallback path, as the review asks.

### 5. Keys at 3 bits and values at 2, centred before RoPE (#142, #191). Not run

- The 3-bit key and 2-bit value arm of #142 takes the static key bias out. It does not centre the rest. #191 finds that centring before the rotation wins on all eight of its made-up fixtures.
- Use the Sylvester transform as the first arm: 11.819 perplexity against 12.251 for Had.16.3 in #142, where the target missed was 11.40.

## Do not pursue on this evidence

- **A ridge that grows as 4^-b.** #165 offers it as a hypothesis from two points and #149 locks 0.015 at 2 bits and 0.0001 at 4. Under weighted scales, 0.15 was the best value tried at 3 and 2 bits, and 4 bits was flat from 0.015 to 0.15. Measured. #165 filters weights and #149 rotates first, so this does not refute either on its own ground.
- **Calibrating on the output of rounded layers**, and **fitting scales with the conditional variances.** The first tied or lost, the second lost by 34 to 44 percent. Measured.
- **Choosing a format for each row** (#189): 0 of 24 against uniform transformed INT4 in both of its regimes. That is #189's own result.

## `TANG_KRON` (#207, #208)

- **The row weights cancel when each row has its own scale.** They multiply a row's whole loss, so they cannot change which scale is best for that row. They act in #207 because one clip is shared by all rows of a block. In made-up blocks they changed the choice in 141 of 200 with a shared clip and 0 of 200 with one for each row (checked).
- GGUF block formats store scales for each row. So the playbook of #208 should not expect #207's gain from the row weights there. They could still rank tensors for the split of bits.
- **The gain is small beside its controls.** On the base model it is 0.0069 nats over `ACT_DIAG`. The three shuffled controls have a standard deviation of 0.0151 (checked). Report a paired interval over positions, and shuffle the covariance under the same row weights, as the review of #207 asks.
- #208 gives the 5.58 and 5.71 percent as gains over `KRON_SIGMA`. In #207 they are gains over `ACT_DIAG`.

## To fix before building on them

| Pull request | What | Found by |
|---|---|---|
| #205 | The rule for the split is reversed: gate 4 / value 2 beats 3 / 3 when w_v/w_g is under 1/4, not over 4 | Its review. Checked |
| #208 | 4.0 bits for 95.2 billion weights is 44.33 GiB, not 41.2 to 41.5. Matching 41.19 GiB takes 3.72 bits | Its review. Checked |
| #209 | `mixer\.experts\.` matches none of the converted tensor names, and the expert widths are not multiples of 256 | A comment there. Not checked here |
| #189 | The Walsh DC term is rounded to a level that is not zero, which moves the block means and the FWHT arms | An automated review. Not checked here |
| #149 | The feedback encoders read out of bounds when the columns are not a multiple of 32 | Its review. Not checked here |

#208's own form of the 4:1 rule, a bit moves when `S_1 > 4 S_2`, is right. The error of #205 does not carry into it.

## Disclosure

Written by an AI agent session at the owner's request. No second reader has checked it.
