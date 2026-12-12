# Direct Q4_K export

SiliQuant writes little-endian [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). Calibration changes the choice of quantized weights. Inference uses the ordinary [GGML decoder](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) with no calibration data or custom operator.

## Convert a Hugging Face directory

Run from the checkout with Python 3.11 or newer. Put `config.json`, `tokenizer.json`, `tokenizer_config.json` and the original `model*.safetensors` shards together in `model/`. The optional shared library needs a C11 compiler and libm. For a standard-library-only conversion, skip the build and add `--python`. The pure Python forward pass and encoder are slow on large models.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
make gguf
python3 -I -B siliquant/gguf/convert.py --hf-dir model/ reference.gguf --kind F16
python3 -I -B siliquant/gguf/convert.py --hf-dir model/ rtn.gguf
python3 -I -B siliquant/gguf/convert.py --hf-dir model/ text.gguf \
  --calibration-text prose.txt --calibration-tokens 512 --ridge 0.15
python3 -I -B siliquant/gguf/convert.py --hf-dir model/ random.gguf \
  --random-vocab --calibration-tokens 512 --seed 42
```

The HF path handles dense Llama, SmolLM2, Mistral, Qwen2, Qwen2.5 and Qwen3 checkpoints with SiLU, RMSNorm and full-head rotary attention. It validates matrix shapes, maps names in layer order and omits a tied output. For Llama and Mistral it interleaves the two halves of each query and key head, including biases, as rows are read. Qwen keeps split halves. Qwen3 also needs its per-head Q/K norms. Default and linear RoPE and Llama 3 frequency scaling are supported. For sliding-window models stay within the model's window, since a runtime can ignore the window metadata.

The exporter reads BPE merges in either HF representation, preserves token IDs and special-token settings, and includes available chat templates. Use plain UTF-8 with `--calibration-text` for GPT-2, SmolLM, Llama 3 and Qwen byte-level BPE. This mode adds no special tokens. For SentencePiece BPE, literal added tokens or preformatted chat, use `--calibration-ids ids.json` with a flat JSON array of IDs from the model's tokenizer. For Qwen models specifying NFC, normalize inference prompts to NFC too. A single calibration sequence uses at most 512 tokens by default, capped by the model context. Random calibration draws uniformly from the configured vocabulary with replacement.

The CPU forward pass reads unpermuted weights in tiles of at most 64 rows. It retains the residual stream and one layer's projection inputs, sharing the same activations for Q/K/V and for gate/up. Attention uses one causal score row at a time. For each eligible matrix, the encoder consumes the principal blocks of $H=X^T X/N$ as it writes that matrix, then drops its factors. `calibrate.gram_tiles` also streams the full upper block triangle, including cross-block terms and partial edges, for diagnostics. Only the principal 256-column blocks affect Q4_K. The shift uses the mean diagonal over the whole projection. An embedding lookup uses RTN when aligned.

## Convert with explicit metadata

The original interface also accepts precomputed calibration and packed projections.

```sh
python3 -I -B siliquant/gguf/convert.py model.safetensors model.gguf \
  --metadata template.gguf --names names.json --hessian calibration.safetensors
python3 -I -B siliquant/gguf/convert.py packed-model/ exported.gguf \
  --metadata template.gguf --names names.json --kind Q8_0 --chunk-rows 16
```

Use a matching GGUF as the metadata template or provide JSON. For example, `{"tokenizer.ggml.token_type":{"type":"INT32","value":[1,2,3]}}` assigns a specific element type. The template contributes only metadata. Split-file keys and stale file and quantization types are discarded. The optional names file maps keys such as `{"model.layers.0.self_attn.v_proj.weight":"blk.0.attn_v.weight"}`. In this explicit mode supply the model's final row order, including any Q/K permutation, before conversion. A partial layer export is useful for inspection but cannot run as a complete model.

The input can be a single safetensors file or a directory of `model*.safetensors` shards. FP32, FP16 and BF16 are read in row tiles. A packed pair `p.weight_e8y` (U8, shape M × K/256 × 144) and `p.col_inv_scale` (K values) becomes `p.weight` before renaming. The decoder checks even nibble sums, reconstructs each coset, applies the normalized eight-point Sylvester transform and multiplies by the inverse column scales. Requantizing a decoded projection adds rounding error. Check release hashes separately since parity alone cannot detect all corruption.

Choose `Q4_K` (default), `Q4_0`, `Q8_0`, `F16` or `F32`. Vectors stay F32. Matrices whose last dimension cannot hold whole quantization blocks use F16. The writer checks all payload lengths and replaces the destination only after a successful write. For an architecture supported by [Ollama's GGUF importer](https://docs.ollama.com/import), put `FROM ./model.gguf` in a Modelfile and run `ollama create my-model`.

### Python API

```python
from siliquant.gguf import Q4K, read_gguf
from siliquant.gguf.convert import convert

convert("model/", "model.gguf", hf=True, calibration_text="prose.txt", ridge=0.15)

rows = [[(i % 17 - 8) / 8 for i in range(256)]]
h = [[float(i == j) + 0.5 for j in range(256)] for i in range(256)]
convert({"proj": rows}, "layer.gguf", hessian={"proj": h}, native=False)
file = read_gguf("layer.gguf")
values = Q4K(256, native=False).unpack(file.read("proj"))
```

`write_gguf(path, tensors, metadata)` accepts `Tensor(name, shape, kind, data)` with a bytes payload or an iterable of chunks. Shapes use row-major Python order. Metadata can use ordinary scalars and homogeneous flat lists or an explicit type such as `Value("UINT16", [2, 3])`. The independent reader returns typed metadata, tensor descriptors with absolute offsets, and `chunks(name)` for bounded reads. It limits the header and directory to 128 MiB and metadata arrays to four million elements in total.

## Calibration and layout

Pass one calibration map keyed by source tensor name, as a dictionary, JSON or safetensors file. Missing entries use RTN. An `imatrix` entry contains K nonnegative column importances. A `hessian` entry contains a K × K matrix or a stack of K/256 principal 256 × 256 blocks. Only these blocks enter the fit. The trace shift is shared across the entire layer, including when reading a stack. The default is $H_a=H+0.15\,\mathrm{tr}(H) I/K$. Set `--ridge` to change 0.15. Every regularized block must be positive definite.

* RTN uses affine min/max ranges in groups of 32, rounds the two superblock factors to FP16, and rounds onto the resulting six-bit and four-bit grids. This is a simple baseline. llama.cpp's own encoder uses different fitting heuristics.
* PC-WSC searches up to 25 pairs of six-bit scale and minimum fields per group, within two integer steps of each RTN field. The objective uses the regularized diagonal and includes clipping. This local search has no global optimality guarantee.
* For a full block, reverse Cholesky gives $H_a=RR^T$ with upper triangular $R$. The kernel forms $U=R^{-1}$, so $U^T U=H_a^{-1}$. After snapping the current value $x_i$ to its stored reconstruction $q_i$, it updates every remaining coordinate $x_j \gets x_j-(x_i-q_i)U_{ij}/U_{ii}$. The diagonal-only case has zero feedback. Factors are reused across rows. Cross-block covariances are omitted.

The encoder emits two little-endian FP16 factors, twelve bytes containing eight scale/minimum pairs and 128 code bytes. Each 64-weight chunk stores the first 32 codes in the low nibbles and the next 32 in the high nibbles. At 144 bytes for 256 weights, every block costs 4.50 bits per weight. Q4_0 and Q8_0 use 18 and 34 bytes per 32 weights. Tensor payloads start on 32-byte boundaries by default.

## SmolLM2-135M in llama.cpp

On [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), text-calibrated PC-WSC reduced PPL by **5.03%** and mean KL by **71.04%** versus RTN at identical bytes. Random tokens recovered much of the improvement. **Stock imatrix won with the same tensor types.** These are point estimates for one checkpoint, one calibration sequence and one held-out excerpt.

SmolLM2's hidden width is 576. Only the 30 down projections, each 576 × 1536, have whole 256-column blocks. The matched files put 19.73% of the parameters in Q4_K, keep 181 matrices in F16 and keep 61 vectors in F32. The imatrix metadata adds 192 bytes. The default stock Q4_K_S preset is much smaller. It uses 27 Q4_K, three Q5_K, 176 Q5_0, four Q5_1 and one Q8_0 matrix. Its 180 width fallbacks make this a different size and quality tradeoff.

| Export | Bytes | File bpw | PPL | KL (nats) | Top-1 % | Eval tok/s | Convert s | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F16 | 270,885,216 | 16.110334 | 12.1101 | 0.000000 | 100.000 | 381.266 | 5.174407 | 48,492 |
| RTN | 232,731,008 | 13.841192 | 13.096271 | 0.068208 | 84.902 | 438.997 | 4.365626 | 48,388 |
| PC-WSC text, 0.15 | 232,731,008 | 13.841192 | 12.43699 | 0.019751 | 91.005 | 429.785 | 28.716109 | 63,432 |
| PC-WSC random, 0.15 | 232,731,008 | 13.841192 | 12.476811 | 0.027188 | 89.730 | 429.130 | 26.522437 | 60,532 |
| Stock matched | 232,731,008 | 13.841192 | 12.844632 | 0.055401 | 85.049 | 377.665 | 1.213043 | 78,392 |
| Stock matched + imatrix | 232,731,200 | 13.841204 | 12.34536 | 0.018522 | 91.912 | 427.010 | 3.692789 | 526,572 |
| Stock Q4_K_S | 102,038,912 | 6.068552 | 13.399497 | 0.087728 | 82.132 | 428.915 | 1.567281 | 218,468 |
| Stock Q4_K_S + imatrix | 102,039,104 | 6.068563 | 12.725016 | 0.043779 | 86.985 | 427.056 | 5.053840 | 526,572 |
| PC-WSC text, 0 | 232,731,008 | 13.841192 | 12.472377 | 0.028711 | 89.657 | 421.991 | 27.263795 | 63,132 |
| PC-WSC text, 0.05 | 232,731,008 | 13.841192 | 12.417335 | 0.021311 | 90.539 | 430.846 | 31.121791 | 62,360 |

**Protocol.** We calibrated on the first 512 tokens of the opening letter in [Frankenstein](https://www.gutenberg.org/ebooks/84), or 512 uniform IDs with seed 42. Evaluation used 8,192 tokens from chapter one onward in [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11). Stock [llama-perplexity b13171](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/perplexity/perplexity.cpp) scored the last 255 next-token predictions in each of 16 independent 512-token contexts, for 4,080 scored positions. KL and top-1 agreement use its saved F16 reference. This tool encodes reference log probabilities in 16 bits and omits low-probability terms in KL. We report its printed precision. F16 self-agreement and KL are by definition.

**Parity.** The stock CPU library loaded the F16 export with zero warnings and errors. All 8,192 token IDs matched Transformers. After the first 512 tokens, the maximum absolute difference over 49,152 next-token logits was 0.000022172927856445312. Both models chose token 253. We used the original BF16 checkpoint widened to FP32 for Transformers, with eager attention. The GGUF used FP16 matrices, FP32 vectors and FP32 KV caches with flash attention disabled. The Transformers pass loaded and released one layer at a time and peaked at 981,220 KiB.

**Timing.** The host was a shared Core i9-11900H. Throughput divides 8,192 by elapsed seconds for the entire two-thread perplexity process, including model loading, scoring and reference I/O. It measures batched evaluation. Effective bpw counts the entire file over 134,515,008 distinct parameters. Conversion time and peak RSS are for a second packing pass in a fresh process. All ten GGUF SHA-256 hashes matched. Stock conversions start from the exported F16 file. Imatrix rows include collection time and the larger of the two process peaks. See [machine-readable measurements](../benchmarks/smollm2-135m.json) for hashes, evaluation RSS, conditioning and individual heads.

**Why the gap to imatrix?** Across all 210 linear projections, the largest relative L2 error between our input column energies and stock imatrix was 0.0000044341. One plausible explanation is range selection. [Stock imatrix](https://github.com/ggml-org/llama.cpp/blob/b13171/ggml/src/ggml-quants.c) fits weighted group ranges and refits the superblock scales. PC-WSC keeps the two RTN superblock factors fixed and searches a small neighborhood of each group's fields. Feedback can redistribute error inside a block but cannot change those factors. This experiment does not isolate the effect of each fitting decision.

**Ridge.** At 512 tokens, all six first-layer down-projection Gram blocks had rank 256. The worst spectral condition numbers were 73,089, 1,617 and 550 at ridge 0, 0.05 and 0.15 respectively. Repeating with 128 tokens gave rank 128 in every block. Zero ridge failed the positive-definiteness check, while both positive shifts factored successfully. In full-model evaluation, 0.05 gave the best PC-WSC PPL and 0.15 the best KL.

**Keys before RoPE.** During the same 512-token Transformers pass we captured each key projection before rotation. For each of 90 heads we averaged the cosine of 511 adjacent pairs of 64-dimensional keys. The minimum, median, 90th percentile and maximum were 0.444478, 0.867231, 0.905697 and 0.954987. **81/90 heads (90%)** reached 0.72. This measures correlation only. A KV-cache codec still needs its own rate and distortion test.

### Reproduce the CPU comparison

Use a Linux x86-64 environment with a C11 compiler and Python 3.12. The benchmark uses Torch, Transformers, safetensors, NumPy and the dependencies of the upstream gguf reader. The versions used for the model pass are in the JSON. The following commands use a fresh directory outside the checkout. Run both passes from the repository root.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
make gguf
work=$(mktemp -d)
mkdir "$work/smollm2-135m" "$work/llama.cpp" "$work/upstream"
rev=93efa2f097d58c2a74874c7e644dbc9b0cee75a2
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors
do
  curl -fLsS "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$rev/$f" -o "$work/smollm2-135m/$f"
done
curl -fLsS https://www.gutenberg.org/cache/epub/84/pg84.txt -o "$work/calib.raw"
curl -fLsS https://www.gutenberg.org/cache/epub/11/pg11.txt -o "$work/eval.raw"
curl -fLsS https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13171 \
  | tar xz -C "$work/upstream" --strip-components=1
curl -fLsS https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-x64.tar.gz \
  -o "$work/cpu.tar.gz"
echo "9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b  $work/cpu.tar.gz" | sha256sum -c -
tar xzf "$work/cpu.tar.gz" -C "$work/llama.cpp" --strip-components=1
python3 -I -B harness/bench_smollm.py "$work"
python3 -I -B harness/bench_smollm.py "$work" --verify-conversions
```

Compare the input hashes in `$work/verified.json` with the published JSON before comparing scores. The driver builds a small [logit probe](../harness/smollm_logits.c) linked against stock libllama, runs the [Transformers reference](../harness/smollm_reference.py), checks every exported tensor type and runs [conditioning and imatrix checks](../harness/smollm_ridge.py). Set `SMOLLM_WORK` to the work directory and add its `llama.cpp` subdirectory to `LD_LIBRARY_PATH` to repeat the full-model parity test in the unit suite. Delete the temporary directory once finished.

## Synthetic checks and benchmark

```sh
make test-3mode sanitize-gguf
python3 -I -B harness/bench_gguf.py --rows 1024 --width 1024 --repeats 3
```

The benchmark needs NumPy. Installing `gguf` enables an optional independent writer and decoder comparison. Setting `GGML_BASE` to the CPU libggml-base shared library and `LLAMA_COMPLETION` to the CPU llama-completion executable enables the direct codec checks and inference with a synthetic one-layer Llama. These passed with gguf 0.19.0 and llama.cpp b13171. The five-type, 672-byte fixture has SHA-256 `14fcbed128ee9ac38020ebb503e33876fda97e817d317ecbfb8ca16f8df65d71` before and after rewriting, including with the upstream writer.

The [full measurements](gguf_cpu.jsonl) cover 1024 × 1024, 4096 × 1024 and 4096 × 4096. Each row includes a SHA-256 of the packed payload. With seed 20261212, the Gaussian case uses normal weights and independent 2048-sample Gram matrices per block. The spiked case uses Student-t weights with four degrees of freedom and an eightfold multiplier on 1/128 of entries in expectation. Each 512-sample Gaussian activation matrix receives four channel gains of six and a random rank-one amplification. A linear shift and rescaling of its sample spectrum to [1, 10000] fixes the condition number before regularization. These are synthetic stress tests. They do not measure model perplexity.

Every competitor writes exactly 144 bytes per 256 values. The three comparison encoders try 17 ranges per group of 32, from 75% to 125% of its absolute peak, minimizing unweighted squared error on representable scales.

* SQ4_E8Y uses identity column scales and an H8 rotation. For each candidate scale it searches both bounded E8 cosets, correcting odd parity with the least costly admissible step. Each superblock carries one FP32 range, eight byte subscales and 32 coset bits. Identity scales need no side data.
* The PRQ reference uses the symmetric piecewise-rational grid $5t/(9-4|t|)$ at $t=\pm(2k+1)/15$ for $k=0,\ldots,7$. Integer numerator/denominator pairs give exact midpoint comparisons. PRQ and E2M1 each use a binary16 scale per 32 weights for equal cost.
* E2M1 widening models five PTX operations on four nibbles with constants in registers. AND isolates magnitudes, [PRMT](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prmt) looks up E4M3 bytes, SHL and a second PRMT spread signs, and LOP3 merges them. CPU tests check all 65,536 input words and all 16 scalar patterns including negative zero at 0 ULP. Quantizing to FP4 causes the loss. Widening is exact. The timings measure CPU emulation, with no GPU instruction count or speed claim.

For $D=W-\widehat W$, weighted loss is $\mathrm{tr}(D H_a D^T)/\mathrm{tr}(W H_a W^T)$ using every entry of the generated block-diagonal metric. Frobenius and worst row are unsquared relative norms, $\|D\|_F/\|W\|_F$ and $\max_i\|D_i\|_2/\|W_i\|_2$. Lower is better. The table uses 1024 × 1024. Pack and decode are single-threaded C11 Mparams/s including ctypes and allocation, with medians of three and nine calls after warm-up. MB/s counts packed payload bytes only. The host was a shared Core i9-11900H with GCC 16.2, Python 3.12 and NumPy 2.5.5. Timing varies with load.

| Layer | Codec | Weighted | Frobenius | Worst row | Pack | Decode |
|---|---|---:|---:|---:|---:|---:|
| gaussian | RTN Q4_K | 0.006143577 | 0.078385820 | 0.085366226 | 205.03 | 1912.99 |
| gaussian | PC-WSC Q4_K | 0.004860221 | 0.071480589 | 0.078338298 | 7.92 | 1633.57 |
| gaussian | SQ4_E8Y | 0.006330892 | 0.079600532 | 0.088237252 | 2.28 | 466.31 |
| gaussian | PRQ | 0.005992490 | 0.077420078 | 0.081892381 | 4.19 | 611.56 |
| gaussian | E2M1 | 0.008339462 | 0.091311749 | 0.096614178 | 4.44 | 379.98 |
| spiked | RTN Q4_K | 0.010894201 | 0.103460853 | 0.151285413 | 216.96 | 2230.57 |
| spiked | PC-WSC Q4_K | 0.003869047 | 0.103932809 | 0.143295583 | 7.93 | 2134.87 |
| spiked | SQ4_E8Y | 0.006306859 | 0.079289440 | 0.089649700 | 2.39 | 546.55 |
| spiked | PRQ | 0.011676597 | 0.105587167 | 0.162023335 | 4.71 | 581.17 |
| spiked | E2M1 | 0.010700374 | 0.102894907 | 0.121198060 | 4.59 | 381.18 |

PC-WSC reduced weighted loss by 20.89% on Gaussian and 64.49% on spiked weights versus RTN. Calibration cost another 66.8 and 61.1 ms respectively, excluded from pack rates. Both Q4_K paths share one decoder. On the spiked layer, PC-WSC delivered 153.14% of the weighted reduction achieved by SQ4_E8Y, yet slightly increased Frobenius error versus RTN. SQ4_E8Y won both unweighted metrics on this layer. There is no positive SQ4_E8Y reduction to divide by on Gaussian weights. PRQ beat RTN on all three Gaussian metrics and lost on all three spiked metrics. E2M1 beat RTN on the spiked layer and lost on the Gaussian layer.

At 4096 × 1024 and 4096 × 4096, PC-WSC reduced spiked weighted loss by 63.40% and 65.06% respectively, while SQ4_E8Y retained the lowest spiked Frobenius and worst-row errors. E2M1's weighted advantage over RTN disappeared at both larger sizes. Two runs reproduced the packed hashes and all three distortion metrics for all 30 cases. The largest run used 372,876 KiB peak RSS.
