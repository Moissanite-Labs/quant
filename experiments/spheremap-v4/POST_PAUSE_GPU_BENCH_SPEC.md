# Post-pause export and packed GEMV

`device.py` benchmarks a single SM4A projection against its dense FP32 reconstruction on one accelerator. The GPU paths are untested. The CPU suite compiles the shared packed-index and multiply code as C++17. It cannot check device compilation, warp operations, memory traffic or timing.

## CPU preparation

Run from the deliverable directory. Use a fresh output directory per run. All generated fixtures go beside the deliverable. The sample matrices have 512 rows and 1,024 columns. The exporter refuses to overwrite an existing file.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
out="$(mktemp -d "$PWD/../sm4-run.XXXXXX")"
export TMPDIR="$out"
for b in 2 3 4; do
  python3 export_sm4.py --synthetic 512 1024 --bits "$b" --out "$out/L$b.sm4"
done
for b in 3 4; do
  python3 export_sm4.py --synthetic 512 1024 --bits "$b" --mixed --out "$out/M$b.sm4"
done
printf '%s\n' "$out"
```

For an existing local matrix, set `SM4_NPY` to its filename. Alternatively set `SM4_SHARD` to the file containing a reviewed key, and `SM4_KEY` to that key. The [safetensors format](https://github.com/safetensors/safetensors) reader selects a row prefix of one trusted F32, F16 or BF16 tensor. It accepts no packed source weights. Use `--expert 0` for the first slice of an expert-major rank-three tensor.

```bash
python3 export_sm4.py --npy "${SM4_NPY:?set SM4_NPY}" --bits 4 --mixed --out "$out/projection.sm4"
python3 export_sm4.py --shard "${SM4_SHARD:?set SM4_SHARD}" --key "${SM4_KEY:?set SM4_KEY}" \
  --rows 256 --bits 4 --out "$out/tile.sm4"
```

The CLI caps each tile at $2^{24}$ elements. Its default row prefix is 256. For a full large projection iterate over row tiles with identical seed, width and signs. Concatenate the metadata along rows and then the data along rows. Recompute the header and checksum. The partial tile command measures just its prefix.

## RTX 3080 after the pause

Run on the target machine with a compatible NVIDIA driver, CUDA 12 toolkit and CuPy RawKernel. The following optional environment uses CPython 3.12. Set `out` by running CPU preparation in the same shell. Only this post-pause step re-enables device visibility.

```bash
python3.12 -m venv "$out/cuda-env"
py="$out/cuda-env/bin/python"
"$py" -m pip install --no-cache-dir numpy cupy-cuda12x
export CUPY_CACHE_DIR="$out/cupy" CUDA_CACHE_PATH="$out/cuda-cache"
export SM4_POST_PAUSE=1 CUDA_VISIBLE_DEVICES=0
for f in "$out"/*.sm4; do
  "$py" device.py "$f" --backend cuda --iterations 96 | tee "$f.cuda.json"
done
unset SM4_POST_PAUSE
export CUDA_VISIBLE_DEVICES=""
```

## M1 Max after the pause

Use a native arm64 shell with Python 3.12 and Metal developer tools. Run CPU preparation on the Mac or copy its fixtures and set `out` to their containing directory. This uses MLX custom Metal kernels.

```bash
python3.12 -m venv "$out/metal-env"
py="$out/metal-env/bin/python"
"$py" -m pip install --no-cache-dir numpy mlx
export CUDA_VISIBLE_DEVICES="" SM4_POST_PAUSE=1
for f in "$out"/*.sm4; do
  "$py" device.py "$f" --backend metal --iterations 96 | tee "$f.metal.json"
done
unset SM4_POST_PAUSE
```

Both commands use a 32-lane group per output row. The signed input transform is recomputed in each packed call. Each lane consumes a pair of weights per group and reads the original or rotated input according to the mode. The GPU sums lanes by warp shuffle or Metal SIMD sum. Target devices must support 32-lane execution. The reference materializes a dense comparator separately.

The driver rejects relative L2 error of $5\times10^{-5}$ or larger against a NumPy FP64 dot. It warms both arms eight times, then alternates arm order over seven rounds. Each round measures 96 synchronized calls. The JSON reports per-call microseconds and the median. It includes launch, allocation and synchronization overhead. File parsing, uploads, JIT compilation and initial table construction precede timing.

A speed claim requires comparable devices, warm state, clock and thermal records and larger shape sweeps. A single random vector only checks arithmetic. Use independent activation traces, full calibration splits, long contexts and routing statistics before deployment. The driver measures projection latency only. It has no end-to-end token, quality or energy result.

## SM4A wire contract

All integers are little-endian. The 24-byte header is `<4sBBHIIII` with magic `SM4A`, base width, mixed flag, group 64, rows, columns, unsigned seed and CRC32. CRC covers the first 20 bytes followed by both planes. It detects accidental corruption. Use an external trusted digest to bind the source revision, tensor name, layout, expert index, slice and format version.

1. The first plane has one uint16 per row-major 64-column group. For fixed width use $f=9$. For mixed use $f=8$. Bits $[0,f)$ store mantissa $m$, bits $[f,f+5)$ store exponent $e$, then two mode bits. Reject exponent 31. A mixed word uses bit 15 as a promotion flag.

2. Scale is $(m+[e>0]2^f)2^{\max(e,1)-15-f}$. Store nearest, ties upward, with saturation. This is a custom positive format. A v3 FP16 scale reader cannot interpret it.

3. Mode 0 uses raw scalar levels, 1 signed H64 scalar, 2 raw polar, 3 signed H64 polar. Only scalar modes exist at width 5. Draw one MT19937 word per input column from the tensor seed. Odd means +1 and even means -1. All rows share the same signs.

4. The byte plane contains $8b$ bytes per fixed group. Low bits come first. Two successive polar digits give the point index `lo | (hi << width)`. Index order follows increasing shell then increasing angle. Fixed LUT-4 uses even indices in the low nibble, like v3. LUT-3 uses 24 bytes per group.

5. Mixed rows require width divisible by 128. Adjacent metadata flags 00, 10, 01 select $(b,b)$, $(b+1,b-1)$, $(b-1,b+1)$. Reject 11. Each pair takes exactly $16b$ code bytes. The second group starts after eight times the first actual width. No alignment padding occurs.

For $N$ weights the two planes cost $(b+0.25)N$ bits. The header adds $192/N$ bits per weight. Tables are shared decoder constants. Gauge wrappers require an additional scale sidecar or a verified fold. `export_sm4.py` writes the ordinary ungauged format. To deploy a guarded wrapper, bind the signed exponent array to the tensor digest and multiply the input by the corresponding powers of two before both input paths.

## Integration checks by model

The table defines inspection points for post-pause work. No complete loader for these checkpoints is certified. Do not feed SM4A to a v3 runtime, an existing SiliQuant wire reader or a Weft adapter reader. Keep the original implementation available as a rollback path.

| Target | Projection trial and boundary |
|---|---|
| Dory | Inspect mixer projection inventory and repeated layer calls. Use the same scales for every use. Preserve loop conditioning, recurrent state, vocabulary and any protected down projections. |
| Qwen4-MoE | Confirm expert axis, gate/up packing and KV groups from the actual config. Keep the router in original precision. Measure per-expert load and routing agreement. |
| Gemma-4 | Inspect language-model down projections separately from embeddings, per-layer inputs and non-text towers. Check shared KV and normalization order. |
| Nemotron-3.5 | Inspect the actual hybrid or decision block type. Isolate ordinary linear projections from state updates and decision logic. |
| Inkling-2-Mini | Separate expert and controller layouts. Existing NVFP4 or MXFP8 codes require an independently validated decoder or original floating weights. |
| Glimmer-1.5 | Require a reviewed local tensor inventory, axis order, sharing and recurrence checks before selecting a projection. |
| Mistral-5-Nano | Confirm the actual GQA and rotary conventions, any windowed cache and tied embeddings before a Q/K/V/O trial. |

A model comparison needs identical token IDs, window boundaries, cache resets and precision exceptions in all arms. Keep calibration separate from evaluation. Record paired per-window negative log likelihood, forward KL, top-1 agreement, per-layer error, prefill and decode times, memory peaks and total artifact bytes. Reject unsupported layouts and preserve unconverted tensors byte for byte.
