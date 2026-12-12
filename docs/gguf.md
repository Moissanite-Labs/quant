# Direct Q4_K and Q4_0 export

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

The CPU forward pass reads unpermuted weights in tiles of at most 64 rows. It retains the residual stream and one layer's projection inputs, sharing the same activations for Q/K/V and for gate/up. Attention uses one causal score row at a time. For each eligible matrix, the encoder consumes the principal blocks of $H=X^T X/N$ as it writes that matrix, then drops its factors. `calibrate.gram_tiles` also streams the full upper block triangle, including cross-block terms and partial edges, for diagnostics. Q4_K uses 256-column blocks and Q4_0 uses 32-column blocks. The shift uses the mean diagonal over the whole projection. Embedding lookups use RTN.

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

Choose `Q4_K` (default), `Q4_0`, `Q8_0`, `F16` or `F32`. Vectors stay F32. HF Q4_K export uses Q4_0 for projection widths divisible by 32 but indivisible by 256. At those widths it uses Q8_0 for the token embedding, which can double as the language model head. Use `--embedding-type` to override the embedding and `--q4k-only` to retain the earlier F16 fallback. Explicit non-HF conversion keeps its original single-type policy. Matrices too narrow or misaligned for the selected block size fall back to F16. The writer checks all payload lengths and replaces the destination only after a successful write. For an architecture supported by [Ollama's GGUF importer](https://docs.ollama.com/import), put `FROM ./model.gguf` in a Modelfile and run `ollama create my-model`.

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

Pass one calibration map keyed by source tensor name, as a dictionary, JSON or safetensors file. Missing entries use round-to-nearest (RTN). An `imatrix` entry contains K nonnegative column importances. A `hessian` entry contains a K × K matrix or a stack of K/B principal B × B blocks. The block width B is 256 for `Q4K` and 32 for `Q40`. Both use $H_a=H+a\,\mathrm{tr}(H)I/K$ with K equal to the projection width and $a=0.15$ by default. Change it with `--ridge`. Feedback requires positive definite regularized blocks. Covariances across blocks are omitted.

1. **Fit the grid.** With calibration, the default `--mode weighted` uses the diagonal of $H_a$ directly. Q4_K starts with min/max and tests 16 further ranges per 32 weights. For each trial assignment it solves weighted least squares for the step and nonpositive intercept, then rescores after rounding and clipping. It searches up to 25 nearby pairs of six-bit fields per group, refits the two shared FP16 factors with fixed codes, and checks the stored grid again. Q4_0 tries 17 ranges per sign, solving for one signed FP16 scale against codes in $[-8,7]$. With no calibration, Q4_K uses min/max and Q4_0 uses the signed peak divided by −8.
2. **Propagate errors.** Reverse Cholesky gives $H_a=RR^T$ for upper triangular $R$. With $U=R^{-1}$, $U^T U=H_a^{-1}$. After snapping the current value $x_i$ to its FP32 reconstruction $q_i$, update every remaining coordinate $x_j \gets x_j-(x_i-q_i)U_{ij}/U_{ii}$. Reuse the factors across rows. Compare weighted nearest rounding, feedback on the weighted grid, and feedback on the unweighted RTN grid in the full block metric.
3. **Refine.** Each pass refits the FP16 factors in the coupled metric for fixed assignments. For Q4_K the two design columns are the products of the scale fields and codes, and the negated minimum fields. Search the neighborhood of each field pair with diagonal weights and rerun feedback. A reverse code sweep also tests the conditional optimum of each coordinate given its neighbors. Accept a proposal only if the stored block strictly lowers $e^T H_a e$ in binary64, with $e$ the original weights minus their GGML reconstructions. This protects both starting candidates and each accepted iterate. It does not establish a global discrete minimum or guarantee lower held-out perplexity.

`--passes` takes 0, 1 (default) or 2. Zero keeps the initial comparison. `--mode diagonal` stops after grid fitting, as does an imatrix without a Hessian. `--mode cholesky` uses unweighted RTN scales and feedback alone. For earlier Q4_K files use `--q4k-only --mode legacy`. That method holds the shared factors fixed and already weights its local six-bit field search. The same options are available as `mode` and `passes` on the Python codecs. In C, `sq_pack_q4` accepts both block sizes. The original `sq_pack` entry point retains its previous behavior.

Q4_K stores two little-endian FP16 factors, twelve bytes for eight scale/minimum pairs and 128 code bytes. Each 64-weight chunk stores the first 32 codes in the low nibbles and the next 32 in the high nibbles. Q4_0 stores one little-endian FP16 scale followed by 16 pairs of biased nibbles, low half first. The two formats use 144 bytes per 256 weights and 18 bytes per 32 weights respectively, both 4.50 bpw. Q8_0 uses 34 bytes per 32 weights. Tensor payloads start on 32-byte boundaries by default.

## SmolLM2-135M in llama.cpp

**PC-WSC-W beat stock imatrix on the matched 210-projection mix.** At 91,726,208 bytes, text calibration reduced PPL from 13.557780 to 13.209830 and KL from 0.117733 to 0.093099 nats. Stock imatrix used 192 more bytes for metadata. Stock Q4_K_S + imatrix had the lowest full-model PPL and lower KL than the mixed export at 10,312,896 additional bytes. On the 30-projection comparison the two metrics split with the default refinement pass. Disabling that pass improved both metrics against stock.

We count a win only when PPL and KL both fall, file size is equal or smaller, and all tensor types match. The [measurements](../benchmarks/pcwsc-w-smollm2-135m.json) include complete type maps, file hashes, embedding hashes and timing. These are point estimates on one checkpoint and one held-out text. The calibration and evaluation corpora are disjoint.

### A. Down projections only

The 30 down projections have shape 576 × 1536 and use Q4_K. The other 181 matrices stay F16 and all 61 vectors stay F32. All calibrated SiliQuant arms use the same 0.15 ridge and text input unless labeled random.

| Export | Bytes | File bpw | PPL | KL (nats) | Top-1 % | Eval tok/s | Convert s | Pack KiB | Eval KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F16 | 270,885,216 | 16.110334 | 12.1101 | 0.000000 | 100.000 | 389.705 | 5.429458 | 48,112 | 479,532 |
| RTN | 232,731,008 | 13.841192 | 13.096271 | 0.068208 | 84.902 | 311.161 | 6.466874 | 48,408 | 427,176 |
| Weighted grid only | 232,731,008 | 13.841192 | 12.362204 | 0.016714 | 91.324 | 375.665 | 45.680709 | 59,104 | 427,764 |
| RTN grid + Cholesky | 232,731,008 | 13.841192 | 12.921063 | 0.064901 | 84.485 | 266.823 | 27.346294 | 61,448 | 427,220 |
| Legacy PC-WSC | 232,731,008 | 13.841192 | 12.43699 | 0.019751 | 91.005 | 244.243 | 26.158200 | 61,656 | 427,516 |
| PC-WSC-W, zero passes | 232,731,008 | 13.841192 | 12.337035 | 0.016965 | 92.108 | 401.414 | 62.899537 | 69,628 | 426,860 |
| PC-WSC-W, text | 232,731,008 | 13.841192 | 12.388857 | 0.017148 | 91.789 | 334.058 | 61.322242 | 70,000 | 427,888 |
| PC-WSC-W, random | 232,731,008 | 13.841192 | 12.408269 | 0.023117 | 90.221 | 351.707 | 50.457023 | 68,268 | 427,048 |
| Stock matched | 232,731,008 | 13.841192 | 12.844632 | 0.055401 | 85.049 | 423.993 | 1.159968 | 79,940 | 431,152 |
| Stock matched + imatrix | 232,731,200 | 13.841204 | 12.34536 | 0.018522 | 91.912 | 413.190 | 3.897011 | 529,268 | 431,280 |

**One pass lowered KL but raised PPL.** Relative to matched stock imatrix, the default text export raised PPL by 0.043497 and lowered KL by 0.001374 nats. Random calibration raised PPL by 0.062909 and KL by 0.004595 nats. With `--passes 0`, the text export beat stock by 0.008325 PPL and 0.001557 nats KL. It retained the initial comparison of weighted rounding and Cholesky candidates. We kept one pass as the default to avoid selecting settings on the held-out excerpt.

**What helped?** The diagonal-only fit accounted for most of the improvement over RTN. Adding feedback before refinement lowered PPL by 0.025169 and raised KL by 0.000251 nats. After one pass, PPL and KL exceeded the diagonal-only scores by 0.026653 and 0.000434 nats respectively. Cholesky alone on the min/max grid lowered PPL by 0.175208 and KL by 0.003307 nats versus RTN. The legacy arm reproduced the earlier GGUF hash and used diagonal weights only for its local six-bit field search.

**Calibration versus held-out loss.** On the 103,680 real down-projection blocks, normalized regularized quadratic loss was 0.00140964 for the weighted grid, 0.00442593 for Cholesky alone, 0.00118809 before refinement and 0.00112152 after it. The denominator is the sum of original block energies in the same metric. Refinement strictly improved 102,805 blocks. Zero blocks regressed against either starting arm or the previous pass. The objective measures reconstruction on 512 calibration tokens within each block. It omits cross-block covariance, later-layer effects and the change of text, so a lower value can coexist with worse held-out PPL or KL.

### B. All 210 projections

In the matched mix each layer uses Q4_K for down and Q4_0 for query, key, value, attention output, gate and up. The text and random one-pass exports each changed all 210 projection payloads relative to RTN. Every file in this table has 61 F32 vectors and the same byte-identical Q8_0 tied embedding.

| Export | Bytes | File bpw | PPL | KL (nats) | Top-1 % | Eval tok/s | Convert s | Pack KiB | Eval KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed RTN | 91,726,208 | 5.455225 | 15.370147 | 0.241378 | 70.270 | 452.162 | 1.879778 | 48,444 | 333,732 |
| Mixed weighted grid only | 91,726,208 | 5.455225 | 13.586978 | 0.109118 | 81.176 | 498.860 | 56.767202 | 58,444 | 333,696 |
| Mixed PC-WSC-W, zero passes | 91,726,208 | 5.455225 | 13.189927 | 0.097478 | 82.181 | 507.775 | 64.513126 | 68,796 | 333,900 |
| Mixed PC-WSC-W, text | 91,726,208 | 5.455225 | 13.20983 | 0.093099 | 81.691 | 500.978 | 92.037719 | 71,872 | 333,124 |
| Mixed PC-WSC-W, random | 91,726,208 | 5.455225 | 13.589617 | 0.123032 | 80.245 | 542.961 | 103.763144 | 70,176 | 334,124 |
| Stock mixed | 91,726,208 | 5.455225 | 15.205416 | 0.234832 | 71.005 | 565.276 | 1.390476 | 219,908 | 336,460 |
| Stock mixed + imatrix | 91,726,400 | 5.455237 | 13.55778 | 0.117733 | 80.098 | 588.690 | 5.094921 | 529,268 | 336,472 |
| Stock Q4_0 | 91,726,208 | 5.455225 | 15.058117 | 0.236648 | 72.549 | 576.649 | 0.487254 | 219,680 | 336,592 |
| Stock Q4_0 + imatrix | 91,892,288 | 5.465102 | 13.720861 | 0.134411 | 79.191 | 566.891 | 3.817262 | 529,268 | 335,180 |
| Stock Q4_K_S | 102,038,912 | 6.068552 | 13.399497 | 0.087728 | 82.132 | 460.389 | 1.372961 | 219,948 | 302,892 |
| Stock Q4_K_S + imatrix | 102,039,104 | 6.068563 | 12.725016 | 0.043779 | 86.985 | 457.976 | 5.130926 | 529,268 | 302,856 |
| Q4_K_S hybrid, 27 matrices | 102,039,104 | 6.068563 | 12.768986 | 0.042067 | 87.451 | 363.730 | 68.784292 | 529,268 | 299,544 |

**Win on the matched mix.** The text arm lowered PPL by 0.347950 and KL by 0.024634 nats against stock mixed + imatrix. Compared with the diagonal-only fit, feedback and refinement lowered PPL by 0.377148 and KL by 0.016019 nats. Zero passes also beat matched stock by 0.367853 PPL and 0.020255 nats KL. Random calibration trailed stock by 0.031837 PPL and 0.005299 nats KL.

**Type matching.** The strict comparison uses stock tensor overrides for all seven roles, including value projections. Stock Q4_0 ordinarily puts all 210 projections in Q4_0. With imatrix it promotes down in layers 0–2 to Q4_1.

**Higher-bit preset.** Stock Q4_K_S + imatrix beat the mixed text export by 0.484814 PPL and 0.049320 nats KL. Q4_K_S uses Q5_K for down in layers 0–2 and Q4_K for the other 27 down projections. Value in layers 0–3 uses Q5_1. The other 176 projections use Q5_0. To isolate just the Q4_K encoder on that exact layout, the hybrid copies the stock imatrix file and replaces only its 27 Q4_K payloads. At identical bytes, PPL rose by 0.043970 and KL fell by 0.001712 nats. Its time includes both source conversions and copying. This control measures 27 substitutions, separate from the all-210 mixed model.

### Protocol and verification

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) used the first 512 tokens of the opening letter in [Frankenstein](https://www.gutenberg.org/ebooks/84) or 512 uniform vocabulary IDs with seed 42. Evaluation used 8,192 tokens from chapter one onward in [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11). Stock [llama-perplexity b13171](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/perplexity/perplexity.cpp) scored the last 255 next-token predictions in each of 16 independent 512-token contexts, for 4,080 scored positions. KL and top-1 agreement use its saved F16 reference. This tool encodes reference log probabilities in 16 bits and omits low-probability terms in KL. We report its printed precision. F16 self-agreement and KL are by definition.

The stock CPU library loaded the F16 export without warnings or errors. All 8,192 token IDs matched Transformers. After the first 512 tokens the maximum absolute difference over 49,152 logits was 2.2172927856445312e-05 and both chose token 253. Transformers widened the original BF16 checkpoint to FP32 one layer at a time and peaked at 978,504 KiB. GGUF used F16 matrices, FP32 vectors and FP32 KV caches with flash attention off.

**Timing.** File bpw counts every byte over 134,515,008 distinct parameters. Eval tok/s divides 8,192 by elapsed wall time for the two-thread perplexity process, including loading, scoring and reference I/O. Pack and eval KiB are separate process peaks measured with Linux `wait4`. Stock conversions start from the exported F16 file. Imatrix rows include collection time and the larger process peak. The Core i9-11900H was shared with other CPU work, including tests during some conversions and evaluations. Timing varies with load and does not establish an inference speed advantage.

**C11 pack / decode in Mparams/s.** Q4_K measured 0.887256 / 2083.877699 and Q4_0 measured 2.270808 / 1710.140389. The [microbenchmark](../benchmarks/pcwsc-w-cpu.json) uses 1024 × 1024 Gaussian weights, a diagonal plus rank-one Gram per block and one refinement pass. Single-threaded medians cover three pack calls and nine decode calls after warm-up, including allocation and ctypes but excluding factorization. For each codec Python and C agreed on all 2,304 packed bytes and 4,096 decoded values sampled. All 1,048,576 C11 decoded FP32 values matched the stock b13171 decoder bit for bit.

### Reproduce the CPU comparison

Use a Linux x86-64 environment with a C11 compiler and Python 3.12. The benchmark uses Torch, Transformers, safetensors, NumPy and the dependencies of the upstream gguf reader. The versions used for the model pass are in the JSON. Run these commands from the repository root with a fresh working directory outside the checkout. Keep all temporary files there until verification finishes.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
make gguf
work=$(mktemp -d)
export TMPDIR="$work"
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
python3 -I -B harness/bench_pcwsc.py "$work"
GGML_BASE="$work/llama.cpp/libggml-base.so" python3 -I -B harness/bench_weighted.py
```

The [driver](../harness/bench_pcwsc.py) checks the input hashes against the earlier experiment, builds the [logit probe](../harness/smollm_logits.c), runs the [Transformers reference](../harness/smollm_reference.py), and verifies layouts, embedding payloads and the FP16, RTN and legacy output hashes. [Independent block scoring](../harness/smollm_loss.py) uses GGML reconstructions. Results go to `$work/weighted.json`. In the layout maps a scalar covers every layer and an object gives each run’s starting layer and type. To reproduce the [earlier comparison](../benchmarks/smollm2-135m.json), use `harness/bench_smollm.py` in a separate fresh directory, then rerun it with `--verify-conversions`.

Set `SMOLLM_WORK` to the work directory and add its `llama.cpp` subdirectory to `LD_LIBRARY_PATH` for the real checkpoint unit test. Remove the temporary directory after verification.

## Synthetic checks and benchmark

```sh
make test-3mode sanitize-gguf
python3 -I -B harness/bench_gguf.py --rows 1024 --width 1024 --repeats 3
```

The five-codec comparison retains the legacy PC-WSC encoder for reproducibility. It needs NumPy. Installing `gguf` enables an optional independent writer and decoder comparison. Setting `GGML_BASE` to the CPU libggml-base shared library and `LLAMA_COMPLETION` to the CPU llama-completion executable enables the direct codec checks and inference with a synthetic one-layer Llama. These passed with gguf 0.19.0 and llama.cpp b13171. The five-type, 672-byte fixture has SHA-256 `14fcbed128ee9ac38020ebb503e33876fda97e817d317ecbfb8ca16f8df65d71` before and after rewriting, including with the upstream writer.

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
