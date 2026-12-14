# Joint weight and KV quantisation on SmolLM2-135M

[Full ablations and timings](RESULTS.md) · [Short replay](results.json) · [Longer prompt](confirm.json)

**Keep PC-WSC-W and centred KIVI for the primary workload.** No rotated or
peeled arm survives the equal-rate comparison on the two short prompts.
The choice of bias is a trade-off. The packed-model mean gives the lowest PPL
and highest agreement. The teacher mean gives the lowest KL. Neither
strictly dominates the other.

| Weights | KV | Bias | PPL | KL (nats) | Top-1 % |
|---|---|---|---:|---:|---:|
| FP32 | FP32 | — | 20.15 | 0 | 100 |
| RTN | FP32 | — | 7,245.66 | 5.8854 | 4.86 |
| PC | FP32 | — | 72.56 | 1.2840 | 45.24 |
| PC | KIVI | packed model | **95.35** | 1.5705 | **42.56** |
| PC | KIVI | teacher | 95.80 | **1.5638** | 41.67 |
| PC | KIVI | shuffled | 108.63 | 1.6663 | 40.18 |
| PC | KIVI | zero | 109.54 | 1.6805 | 38.39 |

The large weight-only penalty survives quantisation-aware calibration.
On the same PC weights and recalibrated bias, pre-rotation peeling cuts D4
PPL from 164.50 to 121.54 and KL from 2.0580 to 1.7980. It beats random
indices. Post-rotation peeling reaches 149.86 and 1.9703 but loses 1.79
percentage points of agreement against the unpeeled row. With scalar GT
the direction reverses. Pre-rotation peeling increases PPL by 4.72 and
KL by 0.0475, while post-rotation peeling reduces both. The six-cube
pre-rotation arm has the best PPL among the tested spherical arms at
114.54. Its Top-1 is lower than its random-index control. These results
rule out a blanket claim that rotation makes all peeling redundant.

The longer prompt changes the ranking. Hadamard with pre-rotation peeling
reaches 80.80 PPL, 1.6844 KL and 37.50% agreement against recalibrated
KIVI's 96.93, 1.8609 and 37.50%. This is a sensitivity check on one
additional prompt. It does not establish a context-length threshold.

## Experiment

This is a CPU replay of all 30 layers and all 49,152 logits. It uses the pinned
[SmolLM2-135M snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
and [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
The driver checks local SHA-256 digests before loading any tensors. The FP32
teacher expands the source BF16 values exactly. It uses split-half RoPE with
base 100,000, nine query heads and three physical KV heads.

For each split, join the first 256 rows with two line feeds and tokenise
without special tokens. Take two 504-token calibration contexts from validation.
On test, use two consecutive groups of 505 tokens, scoring the 504 next-token
predictions in each. Only the earlier complete 24-token tiles are compressed.
An active tile attends causally to itself in FP32. The first tile must reproduce
the corresponding weight-only hidden states exactly. KIVI's channel scales
are local to one tile. They never expose a future key to an earlier query.

The second replay starts at test token 1,010. It takes 2,905 tokens and scores
the final 504 predictions after 2,400 tokens of context. It checks a subset of
the methods on disjoint text. Both replays compute log-softmax and
KL(teacher ‖ trial) in binary64. PPL is the exponential of mean negative log
likelihood. Top-1 is agreement with the teacher. Small differences on these
prompts need replication before generalising to the corpus.

## What varies

The factorial uses matched compressed rates in every cell. FP32, weight-only
and KV-only runs are separate distortion references.

- **A** changes the weight encoder from RTN to a PC-WSC-W adaptation and
  changes the pre-RoPE key mean from the teacher's to the packed model's.
  For each model, compute the per-layer, per-head, per-coordinate mean on
  validation with FP32 KV. Round once to binary16. At position t subtract
  R(t)b from the rotated key, then add R(t)b back on decode. The linear
  identity R(t)(k − b) + R(t)b = R(t)k holds before coding error.
  Separate PC rows retain the teacher mean, shuffle channels independently
  within each head, or use zero. Each pays for the entire header.
- **B** changes signed Hadamard on each head to a shared six-stage
  GT-Thorp-192 sweep with a three-head reflection. Test scalar quantisation
  and three spherical tables after the same sweep. The transforms follow
  [the earlier joint study](https://github.com/Moissanite-Labs/siliquant/pull/154).
  Centred KIVI quantises keys by channel and values by token.
- **C** isolates the two largest absolute coordinates in each 192-vector,
  breaking ties by first index. This fixed upper-tail trim acts on the centred
  key or raw value before rotation, or on the rotated channels. Zero both
  entries before coding the bulk and overwrite them at the corresponding
  decode stage. This is an adaptation of robust outlier isolation. It makes
  no distributional guarantee about the bulk. Each random control chooses
  two distinct indices using SplitMix64 indexed by token, with the same
  value precision, placement and reduction in bulk precision.

The two peeling positions define separate 2 × 2 × 2 comparisons against
no peeling. The unpeeled GT scalar control separates rotation from direction
quantisation. A peeled candidate must improve PPL and KL without losing
Top-1 at equal rate, against its own unpeeled and random-index controls.
It must also survive the other compressed baselines. The interaction table
reports differences of KL changes. RTN largely loses language modelling
ability at this rate, so contrasts against RTN are descriptive.

## Weight stream

The fixed layout contains a four-byte magic, one tied 49,152 × 576 embedding,
the final norm, then two norms and seven projections per layer. There are
134,479,872 matrix entries and 35,136 FP32 norm parameters. Each matrix
uses a signed orthonormal Hadamard per 64 input coordinates, one FP16 scale
per group and levels ±1, ±3, ±6. Each byte encodes three radix-six digits.
The decoder rejects codes above 215. All matrix widths divide into complete
groups and triples. Scales precede digits in each projection and in each
1,024-row embedding chunk. The embedding uses the same RTN encoder in both
arms and doubles as the language model head.

RTN alternates nearest assignments with two least-squares scale updates.
For a projection, form H = XᵀX/N in the rotated input basis on the teacher
calibration pass. Add 0.15 tr(H)/d to the diagonal. PC compares RTN,
diagonally weighted scale fits and both grids with inverse-Cholesky error
feedback across the full input width. It keeps the lowest regularised
quadratic error per output row, evaluated in binary64 after scale rounding.
This local criterion does not guarantee a lower end-to-end loss.

The complete file occupies 4 + 4 × 35,136 + 2 × 134,479,872/64 +
134,479,872/3 = **49,169,668 bytes** for 134,515,008 unique parameters,
or **12,292,417/4,203,594 bpw**. Rotations, grids and tensor shapes are fixed
by the format. Calibration activations and Hessians are discarded.

## KV wire

Each layer and prompt owns one method byte, 192 little-endian FP16 biases,
then all K records followed by all V records. Every record is 64 bytes.
The method tag is five times the method index plus the peeling index in
[codec.py](codec.py). There are no masks, scale sidecars or padding bytes.
The fixed direction tables are generated by [geometry.py](geometry.py).

| Bulk | Unpeeled bits per record | How the two side slots are paid for |
|---|---|---|
| Hadamard, scalar GT or KIVI | 192 × 2 codes + 8 × 16 metadata | Hadamard and GT use five groups instead of eight |
| D4 | 32 + 48 × (5 direction + 5 radius) | Reduce each radius by one bit |
| Cube16 | 32 + 48 × (4 direction + 6 radius) | Reduce each radius by one bit |
| Six-cube | 32 + 32 × (10 direction + 5 radius) | Use 3 bits for the first 16 radii, 4 for the rest |

Scalar metadata is an E5M2 minimum and step per group. The eight groups
have length 24. The five have lengths 40, 40, 40, 36 and 36. Two-bit codes
come first, low bits first. Spherical records start with the FP32 peak
nonnegative projection, then interleaved direction and radius fields,
low bits first. The nearest unit direction maximises the dot product.
Quantise the projected radius uniformly against the peak. Peeled records
end in two pairs of an 8-bit index and a little-endian FP16 value.

D4 uses the 24 signed two-coordinate roots, Cube16 all signed four-corners.
The six-dimensional table takes 64 tilted corners at t = 217/1250, two
bridges on each of 384 directed edges and 192 distinct endpoints from the
[six-cube construction](https://github.com/Foundation-0/incentre-lattices/blob/ca191f9620a67fb610d4ae729a2796c8d54bdf86/studies/nonsimplex_sphere_cover/REPORT.md).
This tests nearest projection onto those 1,024 rays. The cover diameter
bound alone says nothing about language model distortion.

For L sealed tokens the exact rate is 8(385 + 128L)/(384L). At L = 480
this gives **12,365/4,608 bpe**. Including 24 active FP32 positions at
the end of a short prompt gives **98,689/24,192 bpe**. At L = 2,880 the
sealed rate is **73,805/27,648 bpe** and including the active tile gives
**36,899/12,672 bpe**. Even reserving all 24 FP32 slots from the start of
each tile stays below three bpe throughout the longer scored suffix.
These are storage rates. Replay expands one layer at a time for FP32 GEMMs.

## Stateful inference

[Joint](engine.py) keeps the two primary KIVI bias options and excludes
the dominated methods from the inference path. From this directory, with
the local inputs already specified as Python paths, the following creates
a temporary compressed checkpoint and scores the first test prefix.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import model
import weights
from engine import Joint

cal, test = model.inputs(snapshot, wiki)
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "packed"
    weights.build(model.Checkpoint(snapshot), cal, model.forward, path, pc=True)
    network = weights.Packed(path)
    session = Joint(network, model.calibrate(network, cal))
    first = session.logits(test[0, :480])
    following = session.logits(test[0, 480:481])
```

Pass the teacher's calibration mean instead to favour KL on the primary
sample. Start with a multiple of 24 tokens or feed one token at a time.
Call `reset()` between sequences. Each incremental query reads sealed keys
through the fused score kernel and materialises the value plane one layer
at a time. Sealing appends a complete tile and preserves a single header.
Weights are streamed and expanded per layer, so kernel timings alone do
not describe single-token latency.

## Verification and reproduction

Run from this directory on Linux with a C11 compiler and Python 3.12.
The weight-free check requires NumPy 2.x. Live replay additionally needs
PyArrow and Tokenizers. Supply local snapshot and parquet directories.
The driver has no download path and uses private temporary weight files.

```sh
make check WEIGHTS=0 PYTHON=python3
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
  python3 -I -B replay.py "$SMOLLM2_DIR" --wiki "$WIKITEXT_DIR" \
  --output results.json --confirm confirm.json
python3 -I -B report.py
```

The rational checks cover the exact Gram matrix and determinant, nearest
directions by signed squared dot products, binary32 table rounding and
RoPE linearity. The C encoder compares binary32 dots. Near exact cell
boundaries floating-point ties can differ from rational ties. Independent
Python readers compare decoded FP32 bit patterns, fields and nine grouped
scores, including sign bits. Malformed streams, scale boundaries, future
tiles and the full byte ledger have separate tests. CI rechecks the
saved arithmetic and tables without loading weights.

Kernel measurements use the first prompt's layer 14 keys and final query.
Report the median of seven calls divided by the number of key records.
Pack and decode time the native planar kernels, excluding array preparation,
bias construction and KIVI's Python layout transpose. Fused scoring includes
the native KIVI transpose where applicable, inverse rotation, bias restoration
and nine binary64 accumulations rounded to FP32. The throughput unit is a
192-coordinate vector. These microbenchmarks exclude softmax, V mixing,
the other layers and generation. Replay uses decoded KV with batched GEMMs.

On an Intel Core i9-11900H with GCC 16.2.1, Python 3.12 and NumPy 2.5.5,
the primary PC/KIVI recalibrated row measured 1,470.3 ns to pack, 273.6 ns
to decode (3.65 Mvec/s) and 860.4 ns for fused scoring per key record.
Peak Linux RSS was 529,244 KiB for the primary replay and 562,628 KiB for
the longer prompt. The maximum absolute fused score discrepancy was zero
across the sampled live queries. In a separate 480-token prefill and
one-token extension check, all 30 sealed streams matched batch replay.
Top-1 matched on both steps. The maximum absolute final logit difference
on the extension was 3.34 × 10⁻⁵. Single-query accumulation and batched
matrix products have different rounding orders.
