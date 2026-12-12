# Core Braid on SmolLM2-135M

**Joint weights and KV — WIN at matched bytes.** One PC-WSC-W pass with recalibrated key means and one RMS-balanced GT-Thorp sweep scored **16.831006 PPL and 0.21778679 forward KL**. Mixed RTN with stock KIVI scored 21.421388 and 0.46142460. That is a 21.43% PPL reduction and a 52.80% KL reduction, with η = 1.0121. All 28 centered PC variants beat the matched control on both metrics. The lowest PPL, 16.703492, came from zero passes and recalibrated Hadamard. The lowest KL came from the one-pass configuration above.

**Cross-head mixing — WIN with one-pass weights, OBSTRUCTION with FP32 weights.** At one pass, Balanced 1 beat both centered Hadamard and centered KIVI with either choice of means. With FP32 weights, Thorp 1 reduced KL to 0.10741056 but raised PPL to 14.922518 against Hadamard’s 14.851514. No FP32-weight Thorp variant cleared both metrics. These comparisons hold weights and calibration source fixed.

**Symmetric whitening — OBSTRUCTION on speed.** Two Z10 steps achieved a worst relative Frobenius error of 1.35 × 10⁻¹². LAPACK eigendecomposition was faster at every gate width. Keep the reverse Cholesky factor for sequential weight feedback.

## What the rates include

The primary comparison keeps [the PC-WSC-W export](gguf.md) byte for byte. All three files reproduced the [recorded SHA-256 hashes](../benchmarks/pcwsc-w-smollm2-135m.json). The 30 down projections use Q4_K and the other 180 use Q4_0. Both formats cost **4.50 bpw** with scales. A tied Q8_0 embedding, 61 FP32 vectors and file overhead bring each file to **91,726,208 bytes or 5.455225 bpw** over 134,515,008 distinct parameters. FP32 denotes computation and logical storage after widening the BF16 source.

A **separate sub-four-bit control** costs **66,475,782 bytes or 3.953509 bpw**. It retains one-pass PC-WSC-W Q/K/V and down tensors. Attention output, gate, up and the tied embedding are fitted from the original weights on signed three-bit grids. For each group of 32, the C11 encoder tries signed-peak rounding and 18 least-squares scale proposals, rounds each scale to binary16 and keeps the lowest squared error. One little-endian scale and 12 bytes of biased codes cost 3.50 bpw. All projections together cost 3.90625 bpw. The fixed SmolLM2 format in [compact.py](../siliquant/braid/compact.py) includes 64,366,848 tensor bytes, a 16-byte header and the full config, tokenizer and tokenizer config. It has its own reader and stays outside the matched GGUF gate.

**Compact quality — OBSTRUCTION.** With FP32 KV the compact model already scored 33.738585 PPL and 0.91036917 KL. Its best compressed pair, Thorp 1, scored 44.633905 and 1.18206016. Compact with stock KIVI was the only destructive result (η = 1.2706). The largest ratio in the matched experiment was 1.1544.

### Sealed KV records

Each plane of a head stores a 64 × 64 block. The first post-RoPE key and the first value stay in their original bases as Q8 anchors. For the other 63 rows, stock KIVI uses per-channel key ranges and per-token value ranges. The rotated methods use per-token ranges in both planes. All centered methods subtract the rotated calibration mean before key encoding and add it after decoding. RoPE is linear, so this is the rotated pre-RoPE residual. All signs and permutations follow the method byte.

| Field per head and block, per plane | Bytes |
| --- | ---: |
| Two FP32 steps, one each for anchor and range endpoints | 8 |
| Q8 anchor codes | 64 |
| Up to 64 ordered low/high pairs, 15 bits per pair including zero offsets | 120 |
| 63 × 64 two-bit codes | 1,008 |
| Reserved for shared metadata and zero padding | 12 |
| Total | **1,212** |

An ordered pair on 255 levels has 32,640 possibilities. The payload uses 15 little-endian bit planes of triangular indices. A per-token table leaves its last index zero. Each prompt and layer has 45 records per plane. The K reserve of 540 bytes holds a method byte, 384 bytes of FP16 means if centered, and another 6 bytes for three FP16 key RMS values if balanced. The decoder checks padding and uses only the packed bytes and known RoPE phases. V has no extra calibration. Overall, **109,080 bytes for 960 × 192 × 2 elements = 2.3671875 bpe**, including all padding. This is a sealed-prefix rate. Shorter prefixes need room for the header, at least 11 complete blocks for centering in this layout. The active 64 rows add 98,304 FP32 bytes per layer and prompt, giving **4.21923828125 bpe** over 1,024 positions.

## Protocol

* The [offline harness](../harness/bench_braid_joint.py) checks the pinned model and normalized Gutenberg excerpts against the GGUF experiment. Weight fitting and all bias/RMS measurements use the first 512 tokens starting at “You will rejoice” in *Frankenstein*. RTN has no activation calibration. PC0 and PC1 use ridge 0.15 and zero or one refinement pass.
* Evaluation starts at “Alice was beginning”. The first 2,050 BPE tokens form two disjoint 1,025-token sequences. Each resets RoPE at zero and scores all 1,024 next tokens without BOS. Different texts, scoring windows and reference precision preclude comparing these absolute scores to earlier studies.
* The CPU replay streams FP32 layers. It expands no KV heads. Three query heads share each of three KV heads, with 64 coordinates per head. A query can read decoded records only for preceding blocks. Its own block uses FP32 with a triangular mask. This batched teacher-forced replay measures the wire rate and reconstruction quality. It materializes decoded prefixes and makes no generation-throughput claim.
* Every native Q4 decode matched the independent Python decoder byte for byte. The three exports also matched the stock b13171 CPU decoder on all 106,168,320 projection entries each. For the FP32 input path, the first 512 Alice IDs matched llama.cpp. Against its F16 export the largest of 49,152 last-position logit differences was 2.77 × 10⁻⁵ and both chose token 253.
* PPL uses mean negative log likelihood. Forward KL averages the full-vocabulary sum of $p(\log p-\log q)$ in binary64, using FP32 weights and cache for $p$. Top-1 is agreement with that reference. L2 is the mean of 30 relative Frobenius errors on attention outputs before the output projection, including accumulated upstream errors.
* For a weight and cache policy, $\eta=\mathrm{KL}(W,C)/(\mathrm{KL}(W,F)+\mathrm{KL}(F,C))$. The all-FP32 ratio is undefined. With model-specific calibration the FP32 denominator uses the same rule, which gives the FP32 mean. Ratios ≤1.05 count as additive or better, values above 1.25 as destructive. These are point estimates on one held-out excerpt.

## Full factorial

All methods except stock KIVI and FP32 center the keys. “Own” uses the corresponding quantized model’s calibration mean. GT-FWHT adds the cross-head reflection to Hadamard. The other GT rows use one or two Thorp sweeps with or without key RMS balancing. Every compressed KV row uses 2.3671875 sealed bpe, every FP32 cache uses 32 bpe. FP32 weights use 32 bpw, RTN and both PC variants use 5.455225 bpw, and Compact uses 3.953509 bpw.

| Weights | Cache | Bias | PPL | KL (nats) | Top-1 % | L2 | η |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | FP32 | — | 13.059006 | 0.00000000 | 100.000 | 0.000000 | — |
| FP32 | Stock KIVI | — | 16.195687 | 0.18455535 | 75.977 | 0.444117 | 1.0000 |
| FP32 | Centered KIVI | FP32 | 15.592861 | 0.13891926 | 78.320 | 0.396345 | 1.0000 |
| FP32 | Hadamard | FP32 | 14.851514 | 0.12126246 | 80.518 | 0.366686 | 1.0000 |
| FP32 | GT-FWHT | FP32 | 15.051175 | 0.11695522 | 80.908 | 0.374116 | 1.0000 |
| FP32 | Thorp 1 | FP32 | 14.922518 | 0.10741056 | 82.422 | 0.360027 | 1.0000 |
| FP32 | Thorp 2 | FP32 | 15.134809 | 0.14108683 | 80.029 | 0.377513 | 1.0000 |
| FP32 | Balanced 1 | FP32 | 15.249788 | 0.11874730 | 80.664 | 0.375252 | 1.0000 |
| FP32 | Balanced 2 | FP32 | 15.225532 | 0.14169688 | 79.639 | 0.395409 | 1.0000 |
| RTN | FP32 | — | 17.087383 | 0.25808822 | 69.824 | 0.440153 | 1.0000 |
| RTN | Stock KIVI | — | 21.421388 | 0.46142460 | 60.400 | 0.639794 | 1.0424 |
| RTN | Centered KIVI | FP32 | 19.881912 | 0.39085879 | 62.842 | 0.598511 | 0.9845 |
| RTN | Hadamard | FP32 | 20.193244 | 0.40422511 | 62.109 | 0.594668 | 1.0656 |
| RTN | GT-FWHT | FP32 | 19.436077 | 0.37864971 | 61.719 | 0.576344 | 1.0096 |
| RTN | Thorp 1 | FP32 | 19.882309 | 0.39544592 | 62.793 | 0.577550 | 1.0819 |
| RTN | Thorp 2 | FP32 | 19.954893 | 0.40838629 | 63.037 | 0.592166 | 1.0231 |
| RTN | Balanced 1 | FP32 | 19.638148 | 0.38747535 | 62.744 | 0.592086 | 1.0282 |
| RTN | Balanced 2 | FP32 | 19.982139 | 0.41328991 | 62.402 | 0.604962 | 1.0338 |
| PC0 | FP32 | — | 14.579872 | 0.10106357 | 80.957 | 0.286999 | 1.0000 |
| PC0 | Stock KIVI | — | 18.846209 | 0.31739496 | 70.117 | 0.542021 | 1.1113 |
| PC0 | Centered KIVI | FP32 | 17.359244 | 0.26236725 | 70.605 | 0.509121 | 1.0933 |
| PC0 | Hadamard | FP32 | 16.869656 | 0.24207380 | 72.900 | 0.483037 | 1.0888 |
| PC0 | GT-FWHT | FP32 | 17.009561 | 0.22730685 | 72.705 | 0.471272 | 1.0426 |
| PC0 | Thorp 1 | FP32 | 16.864145 | 0.21959165 | 73.047 | 0.466089 | 1.0533 |
| PC0 | Thorp 2 | FP32 | 17.386518 | 0.26374278 | 72.803 | 0.482310 | 1.0892 |
| PC0 | Balanced 1 | FP32 | 16.941143 | 0.22581039 | 73.291 | 0.475399 | 1.0273 |
| PC0 | Balanced 2 | FP32 | 17.502209 | 0.26955182 | 73.096 | 0.496053 | 1.1104 |
| PC0 | Centered KIVI | Own | 17.515203 | 0.26613565 | 70.508 | 0.512233 | 1.1090 |
| PC0 | Hadamard | Own | 16.703492 | 0.24115796 | 72.559 | 0.482300 | 1.0847 |
| PC0 | GT-FWHT | Own | 17.062065 | 0.22167087 | 73.096 | 0.467376 | 1.0168 |
| PC0 | Thorp 1 | Own | 17.138293 | 0.22627194 | 73.389 | 0.467287 | 1.0854 |
| PC0 | Thorp 2 | Own | 17.098000 | 0.25494132 | 72.363 | 0.482008 | 1.0528 |
| PC0 | Balanced 1 | Own | 17.004863 | 0.23465679 | 72.510 | 0.473843 | 1.0675 |
| PC0 | Balanced 2 | Own | 17.406144 | 0.26637155 | 71.729 | 0.496754 | 1.0973 |
| PC1 | FP32 | — | 14.643405 | 0.09642804 | 81.689 | 0.276051 | 1.0000 |
| PC1 | Stock KIVI | — | 18.730260 | 0.30807376 | 69.092 | 0.540577 | 1.0964 |
| PC1 | Centered KIVI | FP32 | 17.917851 | 0.26195754 | 72.803 | 0.504845 | 1.1131 |
| PC1 | Hadamard | FP32 | 17.142011 | 0.23995158 | 72.412 | 0.477219 | 1.1023 |
| PC1 | GT-FWHT | FP32 | 17.396519 | 0.23247014 | 72.705 | 0.463171 | 1.0894 |
| PC1 | Thorp 1 | FP32 | 17.127278 | 0.22074622 | 73.682 | 0.461094 | 1.0829 |
| PC1 | Thorp 2 | FP32 | 17.120838 | 0.24683627 | 72.900 | 0.474240 | 1.0392 |
| PC1 | Balanced 1 | FP32 | 17.038822 | 0.22250550 | 73.926 | 0.471134 | 1.0341 |
| PC1 | Balanced 2 | FP32 | 17.572435 | 0.26130296 | 71.777 | 0.492489 | 1.0973 |
| PC1 | Centered KIVI | Own | 18.180308 | 0.27169495 | 70.801 | 0.511763 | 1.1544 |
| PC1 | Hadamard | Own | 16.944248 | 0.24066520 | 72.070 | 0.478705 | 1.1055 |
| PC1 | GT-FWHT | Own | 17.208005 | 0.22909651 | 72.461 | 0.466678 | 1.0736 |
| PC1 | Thorp 1 | Own | 17.054929 | 0.22139998 | 72.998 | 0.461272 | 1.0862 |
| PC1 | Thorp 2 | Own | 17.153382 | 0.24299965 | 73.340 | 0.473262 | 1.0231 |
| PC1 | Balanced 1 | Own | 16.831006 | 0.21778679 | 73.291 | 0.465195 | 1.0121 |
| PC1 | Balanced 2 | Own | 17.343940 | 0.25043305 | 72.656 | 0.490771 | 1.0517 |
| Compact | FP32 | — | 33.738585 | 0.91036917 | 44.629 | 0.501668 | 1.0000 |
| Compact | Stock KIVI | — | 56.126899 | 1.39120075 | 35.840 | 0.757695 | 1.2706 |
| Compact | Centered KIVI | FP32 | 51.032796 | 1.29602221 | 37.256 | 0.724463 | 1.2351 |
| Compact | Hadamard | FP32 | 48.762906 | 1.27008916 | 37.158 | 0.716262 | 1.2311 |
| Compact | GT-FWHT | FP32 | 45.878934 | 1.21292534 | 37.402 | 0.705332 | 1.1807 |
| Compact | Thorp 1 | FP32 | 44.633905 | 1.18206016 | 38.867 | 0.699409 | 1.1614 |
| Compact | Thorp 2 | FP32 | 46.316831 | 1.21637612 | 38.281 | 0.705860 | 1.1568 |
| Compact | Balanced 1 | FP32 | 46.313485 | 1.21299837 | 38.477 | 0.697195 | 1.1787 |
| Compact | Balanced 2 | FP32 | 49.549627 | 1.27074530 | 37.695 | 0.737477 | 1.2079 |

## Key calibration and cross-head mixing

The measured drift is $\|\bar k_{W}-\bar k_F\|_2/\|\bar k_F\|_2$ per head, before rounding the transmitted means. Changing the mean leaves the model, calibration tokens, value codec and any RMS scalars fixed. The latter are measured around each weight model’s own pre-RoPE calibration mean.

Mean drift was 3.5446% with zero passes and 2.7433% with one pass. The respective maxima were 8.4623% and 5.4328%. For PC1 Balanced 1, recalibration reduced PPL by 0.207815 and KL by 0.00471871. The direction depends on the codec. PC1 centered KIVI worsened by 0.262457 PPL and 0.00973742 KL. With PC0, Thorp 1 cleared both controls with FP32 means but lost the PPL comparison with recalibrated means.

<details>
<summary>All 90 heads in order 0 / 1 / 2, with zero-based layer numbers</summary>

| Layer | FP32 RMS | PC0 drift (%) | PC1 drift (%) |
| --- | --- | --- | --- |
| 0 | 0.7905 / 0.8665 / 0.7618 | 0.7975 / 0.5818 / 0.6438 | 0.6280 / 0.4825 / 0.5841 |
| 1 | 0.9382 / 0.8000 / 0.9147 | 1.4331 / 1.2851 / 2.5321 | 0.9958 / 0.9543 / 1.4879 |
| 2 | 0.6055 / 1.1262 / 1.1682 | 1.5964 / 3.5492 / 2.9886 | 1.2789 / 3.0868 / 2.4156 |
| 3 | 1.0943 / 1.0798 / 0.7237 | 2.8852 / 3.7279 / 1.9911 | 2.4551 / 3.1570 / 1.7967 |
| 4 | 0.8379 / 1.0975 / 0.9041 | 2.7607 / 3.4644 / 2.9834 | 2.3344 / 3.1003 / 2.4980 |
| 5 | 0.8219 / 0.8832 / 1.1987 | 3.1248 / 3.8465 / 3.7771 | 2.4235 / 3.1344 / 3.2812 |
| 6 | 0.9633 / 0.7469 / 0.8025 | 4.3366 / 3.1348 / 2.3720 | 3.6727 / 2.2974 / 2.0338 |
| 7 | 0.9258 / 0.7515 / 1.4929 | 3.8620 / 2.6816 / 4.1788 | 3.0581 / 2.3667 / 4.0200 |
| 8 | 1.2920 / 1.1015 / 0.7725 | 4.5630 / 3.8185 / 4.0430 | 3.5892 / 2.9523 / 3.8391 |
| 9 | 0.8629 / 0.8996 / 0.9775 | 2.6763 / 2.2278 / 2.9194 | 1.7921 / 1.6427 / 2.0209 |
| 10 | 0.9368 / 0.8889 / 0.8874 | 2.0842 / 2.0149 / 2.5468 | 1.6642 / 1.4675 / 1.7931 |
| 11 | 0.7872 / 0.8818 / 0.8338 | 1.1144 / 2.5461 / 1.5473 | 0.7813 / 1.7922 / 1.1587 |
| 12 | 0.8716 / 0.8842 / 0.9225 | 4.4979 / 4.2212 / 4.1012 | 3.4790 / 3.0366 / 2.9330 |
| 13 | 0.8913 / 0.9644 / 1.1104 | 4.3875 / 4.2636 / 5.3420 | 2.9959 / 3.0945 / 3.5851 |
| 14 | 0.8585 / 1.2249 / 0.9329 | 5.3249 / 6.4195 / 4.3975 | 3.9955 / 4.4409 / 2.9122 |
| 15 | 0.8358 / 0.9578 / 1.1184 | 4.6989 / 3.1901 / 5.2954 | 2.9911 / 2.3150 / 3.8176 |
| 16 | 0.8042 / 1.0306 / 0.9553 | 2.5388 / 4.7354 / 4.4922 | 1.6990 / 2.5646 / 2.4265 |
| 17 | 0.8681 / 1.4346 / 0.8174 | 4.3176 / 8.4623 / 3.9343 | 3.4565 / 5.1511 / 3.0663 |
| 18 | 0.8887 / 0.9820 / 1.8824 | 3.5659 / 3.7391 / 7.2155 | 2.6892 / 3.2668 / 4.4601 |
| 19 | 0.7332 / 0.7667 / 0.8240 | 4.6170 / 2.9981 / 3.8514 | 3.4414 / 2.3095 / 3.0277 |
| 20 | 0.8161 / 1.0050 / 1.0558 | 4.6054 / 5.8182 / 4.5730 | 3.5897 / 5.4328 / 4.1247 |
| 21 | 0.9907 / 0.8427 / 1.1214 | 4.0134 / 4.2773 / 5.1845 | 3.5840 / 3.8160 / 4.3825 |
| 22 | 0.9163 / 0.9232 / 1.0798 | 3.0971 / 3.9597 / 3.5268 | 2.6194 / 3.1921 / 3.1676 |
| 23 | 1.0731 / 0.8940 / 1.0292 | 3.4217 / 3.3585 / 4.2097 | 2.9567 / 2.8382 / 3.7446 |
| 24 | 0.9458 / 0.9046 / 0.8972 | 4.7627 / 3.1044 / 4.8882 | 3.4754 / 2.4160 / 4.0489 |
| 25 | 1.1101 / 0.9532 / 0.9621 | 3.6377 / 2.7126 / 2.8927 | 2.9226 / 2.2017 / 2.2350 |
| 26 | 0.9745 / 0.9571 / 0.8981 | 3.7277 / 3.3271 / 2.9115 | 2.7550 / 2.9256 / 2.2676 |
| 27 | 1.0061 / 0.9785 / 0.9860 | 2.4262 / 3.2401 / 2.8745 | 2.1636 / 2.2961 / 2.4507 |
| 28 | 0.7949 / 0.9477 / 0.8547 | 2.7690 / 3.3308 / 4.4040 | 2.3936 / 2.5641 / 3.3219 |
| 29 | 0.8888 / 0.8197 / 0.8268 | 3.9215 / 3.1780 / 3.6198 | 2.8516 / 2.1265 / 2.8432 |

</details>

The head reflection subtracts two thirds of the three-head sum from every head. Its exact rational square is the identity. The width-192 transform uses the physical head × channel indexing directly. There is no length-256 padding or Fourier twiddle. The signed FWHT uses the fixed seed-71 sign mask. Each Thorp sweep consists of six coordinate matchings with deterministic signs and exchanges shared across the heads. The inverse traverses the switches in reverse. The factor of 1/8 per sweep combines six normalizations. Only the C transform uses zero workspace beyond scalar temporaries. The codecs and the Python replay allocate buffers.

The coordinate sweep and in-place pair layers are informed by the September 2026 preprints *Signed tensor densities and diagram budgets for coordinate sweeps* and *Finite tensor savings and exact Fourier circuits*. Their results do not predict quantization quality for one or two sweeps.

Median of nine forward calls on 4,096 FP32 tokens. GB/s counts one read and one write of 192 floats. The last two columns give maximum absolute Gram residuals on the transformed basis, accumulated in double precision.

| Transform | ns/token | GB/s | Max entry magnitude | FP64 | FP32 |
| --- | --- | --- | --- | --- | --- |
| Hadamard | 474.0 | 3.240 | 0.12500 | 0 | 0 |
| GT-FWHT | 509.2 | 3.017 | 0.08333 | 2.78e-15 | 3.97e-08 |
| Thorp 1 | 498.9 | 3.079 | 0.08333 | 2.78e-15 | 3.97e-08 |
| Thorp 2 | 914.3 | 1.680 | 0.29167 | 1.55e-15 | 5.39e-08 |

If the three heads were uncorrelated, the reflection would replace variance $v_i$ by $(v_i+4v_j+4v_k)/9$. Correlations add cross terms. This redistribution affects which ranges set the quantizer step. Inverse mixing can carry that noise into a quiet head. Dividing each key head by its calibration RMS before mixing and restoring it after inversion controls the imbalance. The second sweep can increase the largest basis entry through constructive addition, even though both sweeps preserve Euclidean length.

Layer 18 had the largest centered key RMS ratio (2.118). For head 0, raw Thorp 1 raised decoded key RMS error from 0.4123 with Hadamard to 0.5942. Balancing brought it back to 0.4136 while increasing error on head 2. The last two columns average decoded key RMS error divided by calibration RMS, selecting the quietest and loudest head independently in each layer. Restoring the relative error balance alone did not guarantee lower held-out KL.

| FP32 weights | Layer 18 decoded key RMS error by head | Quietest relative | Loudest relative |
| --- | --- | --- | --- |
| Hadamard | 0.4123 / 0.4792 / 0.8692 | 0.4690 | 0.4657 |
| GT-FWHT | 0.6041 / 0.6094 / 0.6526 | 0.5396 | 0.4238 |
| Thorp 1 | 0.5942 / 0.6002 / 0.6475 | 0.5336 | 0.4201 |
| Thorp 2 | 0.5917 / 0.5999 / 0.6447 | 0.5338 | 0.4209 |
| Balanced 1 | 0.4136 / 0.4623 / 0.8805 | 0.4657 | 0.4642 |
| Balanced 2 | 0.4135 / 0.4607 / 0.8826 | 0.4667 | 0.4662 |

## Whitening and feedback

For each of 30 layers the experiment captures the four distinct projection inputs. Q/K/V share one and gate/up share another. The other two feed attention output and down. Each principal tile of $H=X^T X/512$ receives $a\,\mathrm{tr}(H)/K$ on its diagonal, using the full projection width $K$ and both $a=0.05$ and $0.15$. The sweep uses every complete nonoverlapping tile at each reported width. Width 32 is restricted to native Q4_0 inputs. Remainders are omitted. Measured condition numbers span 1.06 to 26,729.29. A PSD Gram with this shift obeys $\kappa\leq1+K/a\leq30{,}721$. The 73,089 stress case is synthetic and appears only in tests.

The Jacobi AGM supplies interlaced Zolotarev poles and residues, with five shifted inverses per Z10 step. Starting at $Y=H_a/\lambda_{\max}$ and $Z=I$, compute $D=h(ZY)$ and update $Z\leftarrow DZ$, $Y\leftarrow YD$. Rescale by the inverse square root and square root of the spectral bound respectively. The inverse-only path omits the last Y product. A standalone Cholesky implementation needs only C11 and libm. The timed build uses the same LP64 OpenBLAS and LAPACKE for shifted Cholesky, dense products and divide-and-conquer eigendecomposition.

The tables give median milliseconds per tile on a shared Core i9-11900H, with one BLAS thread. Each timed call includes C allocation, computation and symmetrization. Z includes map synthesis. Iterative methods receive exact spectral bounds, with bound acquisition off the clock. Newton–Schulz (NS) and Polar Express (PE) also get off-clock schedules using the first prefix predicted to reach the tolerance on the actual spectrum. The C output is checked against the reconstructed symmetric inverse root from dsyevd. These are kernel timings. Computing the bounds by eigendecomposition first would add cost.

### Symmetric inverse root

Z6, Z8 and Z10 each run two steps at every tolerance. All methods passed all three tolerances on all 9,480 tiles. The first table uses 10⁻³ for NS and PE. Ratios divide control time by Z10 time. The joint speed threshold requires at least 1.15× against eigh and 2× against NS at **each** of 128, 192 and 256.

| Width | Tiles | κ min–max | Z6 | Z8 | Z10 | eigh | NS | PE | eigh/Z10 | NS/Z10 | PE/Z10 | Worst Z10 error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 3240 | 2.16–6440.37 | 0.05819 | 0.07000 | 0.08521 | 0.08639 | 0.02547 | 0.01494 | 1.0138 | 0.2989 | 0.1754 | 2e-13 |
| 64 | 3060 | 1.06–26458.81 | 0.29741 | 0.35943 | 0.43758 | 0.32770 | 0.19770 | 0.09883 | 0.7489 | 0.4518 | 0.2259 | 9.69e-13 |
| 128 | 1440 | 1.11–26598.04 | 1.46786 | 1.79353 | 2.15229 | 1.24266 | 2.09162 | 0.93553 | 0.5774 | 0.9718 | 0.4347 | 1.1e-12 |
| 192 | 1020 | 1.15–26677.55 | 4.07834 | 5.00084 | 5.96042 | 2.87525 | 7.93151 | 3.73814 | 0.4824 | 1.3307 | 0.6272 | 9.02e-13 |
| 256 | 720 | 1.19–26729.29 | 9.03576 | 11.07020 | 13.09092 | 5.75017 | 20.62379 | 9.37419 | 0.4392 | 1.5754 | 0.7161 | 1.35e-12 |

| Width | NS 1e−2 | PE 1e−2 | NS 1e−6 | PE 1e−6 | Worst Z6 error | Worst Z8 error |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 0.02359 | 0.01421 | 0.02922 | 0.01731 | 2.06e-13 | 2e-13 |
| 64 | 0.17876 | 0.09296 | 0.23097 | 0.12499 | 3.42e-12 | 9.69e-13 |
| 128 | 1.90617 | 0.85954 | 2.38479 | 1.16580 | 3.59e-12 | 1.1e-12 |
| 192 | 7.30651 | 2.95387 | 9.07670 | 4.13762 | 3.51e-12 | 9.02e-13 |
| 256 | 19.02977 | 7.45501 | 23.11795 | 10.74638 | 3.63e-12 | 1.35e-12 |

### Sequential feedback and rotation

The exported model keeps the upper triangular $R^{-1}$ from reverse Cholesky with $H_a=RR^T$. Its causal row updates depend on the triangular structure. A symmetric inverse square root would change the algorithm. On native blocks Z10 took 5.54× and 2.32× as long as the single triangular factorization and inversion. **OBSTRUCTION** for replacing that step.

A distinct symmetric-root experiment quantizes $W H_a^{1/2}Q$ on the native RTN grid and restores it with $Q^T H_a^{-1/2}$, using a normalized Sylvester matrix $Q$. Here $\|E H_a^{1/2}\|_F^2=\mathrm{tr}(E H_a E^T)$. This diagnostic uses the first 32 output rows of Q, attention output, gate and down. Loss divides summed error energy by summed original energy. The two-root columns time both roots only. These rotations are calibration experiments and add no matrices to the deployed weight or cache formats.

| Native width | Tiles | sq_factor_n | Z10 | Both roots via Z10 | Both via eigh | RTN loss | Rotated via Z10 | Rotated via eigh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 3240 | 0.01538 | 0.08521 | 0.09303 | 0.09052 | 0.003997805 | 0.007042377 | 0.007042377 |
| 256 | 360 | 5.64421 | 13.08695 | 13.99853 | 6.58288 | 0.005535616 | 0.005439695 | 0.005439695 |

Z10 and eigh give indistinguishable rotation loss at the precision shown. At width 32, Q and gate improve, but attention output contributes 78.2% of the sampled energy and its loss rises from 0.002521 to 0.007573. Down improves slightly at width 256. Neither root timing nor quality supports a Z10 advantage over eigh here.

## Reproduce on CPU

Use Linux, a C11 compiler, Python 3.11 or newer, NumPy and either LP64 OpenBLAS with LAPACKE development headers or a SciPy wheel containing the prefixed LP64 OpenBLAS library. This run used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and GCC 16.2.1. The isolated tests need no checkpoint. With NumPy installed they include the array and replay tests as well as the standard-library and C fixtures.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
make test-3mode sanitize-gguf
work=$(mktemp -d)
export TMPDIR="$work"
mkdir "$work/smollm2-135m"
rev=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
for f in config.json tokenizer.json tokenizer_config.json model.safetensors
do
  curl -fLsS "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$rev/$f" -o "$work/smollm2-135m/$f"
done
for n in 84 11
do
  curl -fLsS "https://www.gutenberg.org/cache/epub/$n/pg$n.txt" -o "$work/pg$n.txt"
done
python3 -I -B harness/bench_braid_joint.py "$work"
```

The default writes `joint.json` with every cell, per-layer L2, per-head diagnostics and transform checks, plus `white.json` with block-level results and summary timings. Use `--stage joint` for the 50 primary cells, `--stage compact` for a separate `compact.json` with nine additional cells and repeated FP32 controls, or `--stage white` for whitening alone. Use `--reuse` to require the pinned GGUF hashes without re-encoding. Keep this scratch directory private. Remove it after collecting the measurements because it contains weights and calibration data.

The reported run used separate stages. Whitening was batched by input family. The compact replay stored its reference layers and logits in temporary files and reproduced the nine FP32 controls. Peak Linux process RSS was **885,580 KiB**. The harness checks Linux maximum RSS against 1.3 GiB. Timing on a shared CPU varies with load.
