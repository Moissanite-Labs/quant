# SphereMap v4

SphereMap v4 packs transformer weight matrices for low-bit inference. The CPU reference lets kernel and model engineers compare reconstruction error, inspect the packed bytes and test changes of scale between layers.

At **4.25 bits per weight**, fixed LUT-4 reduced mean held-out projection error by **22.3%** compared with the local Dory v3 recipe. Mixed 4 reduced it by **27.3%**. Both won all 480 synthetic comparisons against v3. Production checkpoints, device speed and language-model quality remain untested.

| Representation | Payload bits per weight | Held-out squared error as a share of signal |
|---|---:|---:|
| Dory v3 LUT-4 | 4.25 | 0.8066% |
| v4 LUT-4 | 4.25 | 0.6266% |
| v4 mixed 4 | 4.25 | 0.5861% |
| v4 LUT-3 | 3.25 | 2.3580% |
| v4 mixed 3 | 3.25 | 2.2002% |
| v4 LUT-2 | 2.25 | 8.6299% |

LUT-3 improved on the same-rate extension of the v3 recipe. It lost to 4-bit v3. The [benchmark report](BENCHMARK.md) covers baselines, calibration statistics, paired uncertainty, nonlinear attention and routed experts.

## Choose a format

The encoder splits each row into groups of 64 weights. It compares scalar levels with pairs of coordinates represented by a radius and a direction. Each codebook can use original or rotated coordinates. A 16-bit word stores the choice and scale. The metadata and code planes need no padding.

Use fixed LUT-4 for the first kernel trial. Mixed 4 can trade one bit per weight between adjacent groups when both groups together incur less error. Mixed 3 makes the same choice with a lower budget. Mixed rows must be divisible by 128. The [device and export specification](POST_PAUSE_GPU_BENCH_SPEC.md) defines the header and two planes.

```python
import numpy as np
from sphere import quantize, dequantize
from export_sm4 import encode, decode

w = np.random.default_rng(41).normal(scale=.02, size=(32, 256))
p = quantize(w, bits=4, mixed=True)
blob = encode(p)
restored = dequantize(decode(blob))
print(p.bpw, len(blob), np.linalg.norm(restored - w) / np.linalg.norm(w))
```

The default encoder needs no activations. `collapse.guarded` accepts a calibration matrix with one sample per row. It returns signed exponents and a packed matrix. Multiply each input channel by its power of two before the dot product. Store the exponents separately if the preceding operation cannot absorb them.

```python
from collapse import guarded

x = np.random.default_rng(42).normal(size=(256, 256))
exponents, packed = guarded(w, x)
scale = np.exp2(exponents.astype(float))
output = (x * scale) @ dequantize(packed).T
```

Diagonal changes of units preserve channel support and cancel exactly on compatible paths before rounding. A dense layer can amplify any surviving error. A nontrivial positive diagonal contraction cannot also be orthogonal. The [derivation and formal scope](MATHEMATICS.md) explain the limits and the conditions for safe folding.

## Reproduce on CPU

Run in this directory with Python 3.12, NumPy 2.x, a C++17 compiler, Lean 4.37.1 and the local leanchecker executable. The recorded run used NumPy 2.5.5 and GCC 16.2.1. No PyTorch or model files are needed.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
# Create a local venv with NumPy if the active Python lacks it.
if ! python3 -c "import numpy" 2>/dev/null; then
  python3 -m venv .venv
  .venv/bin/pip install numpy
  export PATH="$PWD/.venv/bin:$PATH"
fi
sha256sum -c SHA256SUMS
bash verify.sh
```

The verification script builds C++ with `-O3 -std=c++17 -Wall -Wextra -Werror`. It checks bytes against NumPy, compiles the common device arithmetic for CPU, tests exact rational seams and distortion bounds, reproduces the tables and audits saved results. It copies the Lean project into a temporary directory for `lake build --wfail` and a fresh replay.

The [verification log](results/verification.txt) records nine passing CPU test groups and matching code and metadata bytes for 307,200 weights. The [Lean source](lean/SphereMap.lean) has 23 integer theorems with only Init. These cover exact identities and conditional bounds. Floating-point encoder correctness is tested separately.

For a fresh benchmark, write results outside this directory to keep the manifest intact.

```bash
out="$(mktemp -d "$PWD/../sm4-results.XXXXXX")"
python3 -W error benchmark.py --reps 12 --out "$out"
python3 -W error blocks.py --out "$out/blocks.json"
python3 -W error phase_control.py > "$out/phase.json"
```

## Implementation map

| File | Purpose |
|---|---|
| `sphere.py` | NumPy codec, fixed or mixed width, covariance scoring, pack and unpack |
| `spheremap.hpp` | Header-only C++17 default encoder, decoder, bit packing and dyadic seam balancing |
| `collapse.py` | Coupled transforms, guard, covariance transport, Schur feedback and separate residual stream |
| `geometry.py` | Rebuild radial tables and evaluate covering and curvature bounds |
| `export_sm4.py` | Bounded local floating-weight input, CRC-checked SM4A export and readback |
| `device.py` | Post-pause CuPy and MLX projection benchmark with an explicit enable switch |
| `results/` | Per-case measurements, summaries and verification logs |

The precision of the gain and the mode bits change the wire format. Existing v3 kernels need a new decoder. The C++ and Python encoders use different floating reduction orders, so a point at a decision boundary can select different tied codes. Neither the packed rate nor the numerical results establish a throughput advantage.
