# Direct Q4_K export

SiliQuant writes little-endian [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). Calibration changes the choice of quantized weights. Inference uses the ordinary [GGML decoder](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) with no calibration data or custom operator.

## Convert weights

Run from the checkout with Python 3.11 or newer. The optional shared library needs a C11 compiler and libm. For a standard-library-only conversion, skip the build and add `--python`.

```sh
make gguf
python3 -I -B siliquant/gguf/convert.py model.safetensors model.gguf \
  --metadata template.gguf --names names.json --hessian calibration.safetensors
python3 -I -B siliquant/gguf/convert.py packed-model/ exported.gguf \
  --metadata template.gguf --names names.json --kind Q8_0 --chunk-rows 16
```

A runnable model needs a complete set of tensors in the target architecture's order, plus its architecture and tokenizer metadata. Use a matching GGUF as the metadata template or provide JSON. For example, `{"tokenizer.ggml.token_type":{"type":"INT32","value":[1,2,3]}}` assigns a specific element type. The template contributes only metadata. Split-file keys and stale file and quantization types are discarded. The optional names file maps keys such as `{"model.layers.0.self_attn.v_proj.weight":"blk.0.attn_v.weight"}`. The exporter preserves tensor contents and row order. Perform model-specific operations such as Q/K permutations before conversion. A partial layer export is useful for inspection but cannot run as a complete model.

The input can be a single safetensors file or a directory of `model*.safetensors` shards. FP32, FP16 and BF16 are read in row tiles. A packed pair `p.weight_e8y` (U8, shape M × K/256 × 144) and `p.col_inv_scale` (K values) becomes `p.weight` before renaming. The decoder checks even nibble sums, reconstructs each coset, applies the normalized eight-point Sylvester transform and multiplies by the inverse column scales. Requantizing a decoded projection adds rounding error. Check release hashes separately since parity alone cannot detect all corruption.

Choose `Q4_K` (default), `Q4_0`, `Q8_0`, `F16` or `F32`. Vectors stay F32. Matrices whose last dimension cannot hold whole quantization blocks use F16. The writer checks all payload lengths and replaces the destination only after a successful write. For an architecture supported by [Ollama's GGUF importer](https://docs.ollama.com/import), put `FROM ./model.gguf` in a Modelfile and run `ollama create my-model`.

### Python API

```python
from siliquant.gguf import Q4K, read_gguf
from siliquant.gguf.convert import convert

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

## Checks and benchmark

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
