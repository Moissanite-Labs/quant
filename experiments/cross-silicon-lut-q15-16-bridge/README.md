# Cross-Silicon SphereMap-LUT4/LUT2-g64 and ANE Q15.16 Bridge

This folder packages an exact-rational overflow verifier for Apple Silicon Neural Engine (ANE) `Q15.16` matrix accumulation, a non-uniform lookup-table (LUT) quantization benchmark (`4-bit` and `2-bit`, group size `64`), a CPU-compiled NVIDIA `sm_86` register-LUT PTX check, and deterministic test vectors ready to run on M1 Max ANE hardware.

## Files

| File | Purpose |
|---|---|
| `CROSS_SILICON_LUT_SPEC.md` | Exact `Q15.16` no-overflow formulas, worst-case quantization error bounds, synthetic and cached `Dory-2.0-4B` SQNR tables, `sm_86` PTX counts, and cross-silicon design analysis. |
| `verify_cross_silicon_lut.py` | Pure Python standard-library verifier covering exact `Q15.16` RNA simulation (`128` trials, `6` counterexamples, `8` fault traps), codebook SQNR comparison, zero-repack layout parity, and optional CPU `nvcc`/`ptxas` compilation. |
| `generate_ane_test_vectors.py` | Pure Python generator and verifier for `ane_q15_16_and_lut_vectors.json`, including `CE1` through `CE5` safety cases and five `64 x 128` packed LUT tiles (including an `H_64` Walsh-Hadamard pre-rotated outlier pair). |
| `ane_q15_16_and_lut_vectors.json` | Canonical JSON test vectors containing exact binary16 LUT bit patterns, packed CoreML `constexpr_lut_to_dense` / `sm_86` weight bytes, FP32 reference outputs, and exact `Q15.16` RNA outputs. |
| `SHA256SUMS` | SHA-256 digests for every tracked file in this folder. |

## Reproduction

Both scripts use only the Python standard library and run on CPU without GPU access or network downloads. On machines without `nvcc` or a local `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` Hugging Face cache, `verify_cross_silicon_lut.py` automatically skips those optional sections and still runs all exact-rational, synthetic, and layout checks.

```bash
CUDA_VISIBLE_DEVICES="" python3 -I -B verify_cross_silicon_lut.py
CUDA_VISIBLE_DEVICES="" python3 -I -B generate_ane_test_vectors.py --check ane_q15_16_and_lut_vectors.json
sha256sum -c SHA256SUMS
```

## Scope Limit

All verifier runs, cached `Dory-2.0-4B` weight audits, and `sm_86` PTX checks executed on Linux CPU. Live execution and throughput timing of `ane_q15_16_and_lut_vectors.json` on M1 Max ANE (`constexpr_lut_to_dense`) are not yet measured and await an Apple Silicon host run.
