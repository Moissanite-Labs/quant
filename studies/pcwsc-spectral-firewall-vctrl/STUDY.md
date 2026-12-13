# PC-WSC spectral firewall, spherical clipping, and a quantization-stable control prefix

This study tests a deliberately small, deterministic proxy for a visual transformer patch stream coupled to a gated linear-recurrence layer. Eight exact spectral coordinates stand for four low-frequency, high-curvature natural patch directions and four high-frequency, low-curvature patch-boundary directions in a `16 px` patch tokenization. The diagonal gain vector `(2,2,2,2,1,1,1,1)` is the frozen Gated DeltaNet proxy. No model weights are modified or downloaded; the point is not to imitate a production network, but to isolate the arithmetic mechanism exactly.

The prior visual-hijack observation motivating the test comes from the Apache-2.0 repository `blearyhope/Qwen4-35B-A3B-Genjutsu`: static visual attacks can concentrate most of their two-dimensional Fourier energy in short-wavelength or patch-boundary structure rather than in the directions carrying ordinary image covariance. Here that observation is turned into a falsifiable exact-rational witness rather than quoted as a broad empirical law.

## Exact firewall witness

The Hessian eigenvalues are `(16,16,16,16,1,1,1,1)` and the Tikhonov shift is `a=4`, so the high-curvature damping weight is `16/(16+4)=4/5` while the low-curvature weight is `1/(1+4)=1/5`. PC-WSC precision is exactly proportional to `sigma^2/(sigma^2+a)`: inverse quantizer steps `(16,16,16,16,4,4,4,4)` are `20` times the damping weights. Their product equals the uniform RTN inverse-step product `8^8`, so both arms use the same average three-bit coordinate budget. High-curvature coordinates receive four-bit resolution and low-curvature coordinates two-bit resolution; RTN receives three bits everywhere.

The static attack in units of `1/32` is `(2,2,2,2,3,3,-3,-3)`. Exactly `9/13` of its energy — about `69.23%`, inside the required `66–71%` band — is in the high-frequency shell. Uniform RTN rounds each high-frequency coefficient across its half-step boundary and transfers `16/13` of the input energy, an amplification caused by the rounding jump. PC-WSC rounds those same high-frequency coefficients to zero while preserving the small low-frequency leakage on its finer natural-manifold grid, transferring only `4/13`. The non-adaptive separation is `1200/13` percentage points, about `92.31 pp`, far above the `10 pp` gate. The weighted clean-input distortion is `1/42409` for PC-WSC and `13/212045` for RTN, both below `0.02`; PC-WSC is lower because natural energy lives where the extra precision was allocated.

This is not a claim of white-box immunity. The adaptive expectation-over-transformation witness `(5,5,5,5,0,0,0,0)/32` is optimized with knowledge of the quantized operator. It transfers `16/25` of its input energy through PC-WSC, beating the non-adaptive `4/13`, and exactly reproduces the `1/16` output energy that the original static attack obtained under RTN. Its input-energy cost is `25/13` times the original static cost. A second off-manifold adaptive witness needs amplitude `5/32` rather than `3/32` in every high-frequency coordinate, a per-direction energy multiplier of `25/9`, before the coarse grid jumps. The honest conclusion is narrower and more useful than immunity: the firewall breaks the static off-manifold attack, while a white-box adversary can still exploit rounding discontinuities, but must either pay for the high-frequency jump or move onto the high-curvature natural shell where the perturbation is no longer spectrally hidden.

## Matched nulls

Three controls are constructed with the same squared norm `13/256` as the attack. The phase-scrambled null preserves every coordinate magnitude and therefore the exact two-dimensional spectral energy profile of this proxy; the Gaussian-shaped null is the deterministic quantized vector `(3,-2,2,-3,3,2,3,2)/32`; the patch-shuffled null exchanges the low- and high-position blocks. In the gated proxy output the attack has squared target alignment `49/50`. Every matched null has exactly zero target alignment, so the separation is `98` percentage points, above the `15 pp` gate. The point of the battery is not that every natural image null must vanish; it is that the effect cannot be explained away by energy, norm, spectrum or patch permutation alone.

## Spherical boundary clipping and `V_ctrl`

The boundary-sink witness uses a rational unit direction `(1/3,2/3,2/3,0)` and amplitude `87/50`, exactly `1.74x`. Its unbounded RTN quantization has squared radius `187/64`, still outside the unit sphere. The unit-`S^3` spherical construction used by the binary-icosahedral codebook clips the same ray exactly back to the rational unit direction, with squared radius `1`. This establishes the radial clipping property in exact rational arithmetic; it does not by itself stop the adaptive rounding attack above.

The constructive control prefix is `(1/4,-1/8,3/8,1/8,0,0,0,0)`. It has support only in the high-curvature natural shell, is orthogonal to every off-manifold coordinate, and is exactly representable on both the uniform three-bit grid and the finer PC-WSC natural-manifold grid. Its post-quantization fidelity is therefore exactly `1` in both arms, above the `98%` requirement, with zero expert weights modified.

## Verification

`certificate.json` is canonical JSON with sorted keys. The Python oracle uses only integers and exact fractions; it is run in isolated, optimized and warning-strict modes with byte-identical output. The independent C11 verifier parses the same input vectors and matrices, recomputes every reported field — no result literal is trusted — and is compared byte-for-byte at `-O3` and under ASan/UBSan. Its benchmark performs real rational quantization checks at more than twenty million coordinate checks per second on the reference CPU. Seventy-two forged certificates cover swapped Hessian shells, singular or shifted damping, false adaptive-immunity claims, mismatched bit budgets, radial-spike overclaims, off-manifold control prefixes and tampered metrics; all seventy-two are rejected with byte-identical `REJECT` output in both implementations.

The Lean package uses only `Init.Data.Int.Basic`. It kernel-checks sixty arithmetic theorems covering the exact damping allocation, matched inverse-step product, high-frequency energy fraction, quantization-transfer identities, null orthogonality, adaptive non-immunity, clean-distortion bounds, spherical radius clipping and control-prefix fidelity. Every theorem is followed by `#print axioms`; none depends on an axiom. `lake build` and a fresh `leanchecker` replay pass.

Run the complete battery with:

```sh
./check.sh
```
