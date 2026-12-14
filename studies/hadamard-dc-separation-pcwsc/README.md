# Hadamard DC Separation, Chiral Had.16.3^T Lift, and Orthogonal PC-WSC+DRQ Coupling

When a neural network layer outputs activations with a nonzero mean $\mu$, applying a full Fast Walsh-Hadamard Transform (FWHT) of width $K$ concentrates the entire mean into coordinate $0$ with amplitude $\sqrt{K}\,|\mu|$ and power $K\mu^2$. Under symmetric 4-bit integer (INT4) quantisation, that single constant-mode spike stretches the shared quantisation scale across all $K$ channels, crushing the resolution available to the remaining $K-1$ zero-mean components. This effect hits non-zero-mean activations such as GELU and ReLU regardless of whether $\mu$ is positive (as in ReLU and right-biased GELU) or negative (as in BERT layers whose pre-activations sit predominantly in GELU's negative lobe). Gated activations such as SwiGLU stay close to zero mean, so uncentred full FWHT works well there while failing sharply on GELU and ReLU.

A second structural boundary appears inside dyadic block-Hadamard transforms. Whenever a $16\times 16$ block-diagonal Hessian or covariance matrix has equal halves $\operatorname{diag}(A, A)$, conjugation by Sylvester $H_{16}$ produces an exact $0$ off-diagonal $8\times 8$ block, preventing cross-half energy mixing. Checking non-dyadic Hall Class-III `Had.16.3` uncovers a chiral orientation asymmetry: `Had.16.3` in row orientation still leaves the $8\times 8$ off-diagonal block identically zero whenever $A = D$, whereas its transpose `Had.16.3^T` (column orientation) lifts $28.3\%$ of total Frobenius energy off-diagonal while preserving row $0 = \mathbf{1}_{16}$ and exact zero-sum AC rows.

This study proves the exact algebraic identities in constructive Pure-`Init` Lean `4.36.0`, cross-checks them to byte-identical parity between an exact-rational Python oracle and clean-room C11 (under `-O3` and ASan/UBSan), tests all invariants against 26 semantic mutations, evaluates 16 out-of-distribution synthetic seeds with Holm-Bonferroni correction, and replays two cached open-weight models (`intfloat/multilingual-e5-small` for GELU and `HuggingFaceTB/SmolLM2-360M` for SwiGLU) on CPU under a 400 MiB memory ceiling.

## Summary of Verified Results

| Verification Layer | Scope | Key Finding | Status |
| :--- | :--- | :--- | :--- |
| Lean `4.36.0` (`HadamardDCSeparationCert.lean`) | 95 public theorems (`VerifyAxioms.lean`, `axioms.log`) | Zero `sorryAx`, zero `Classical.choice`, zero `ofReduceBool`/`trustCompiler`; only `[]` or `[propext, Quot.sound]` | `leanchecker --fresh` RC 0 |
| Exact-$\mathbb{Q}$ Python vs C11 Parity | `exact_oracle.py` (3x `-I`) vs `hadamard_dc_pcwsc.c` (`-O3`, ASan/UBSan) | Byte-identical SHA-256 `b2b52d08b2941ed9d0e2fe60056f84f52fb0c8c92dbcad3b6ee823b677b60fe4`, zero bytes stderr | 5-way match |
| Semantic Mutation Suite | `test_mutations.py` (26 non-tautological mutants) | Covers orientation swaps, bit flips, centering/bias-fold signs, scale overhead, ridge scaling, DRQ step terms | 26 / 26 killed (`100%`) |
| Synthetic W4A4 + `A=D` Benchmark | 16 seeds, `K=256`, GELU / ReLU / SwiGLU, `PC-WSC+DRQ` (`a=0.15`) | Centred `FWHT` + `PC-WSC+DRQ` beats best single arm and random signed-permutation null across all regimes (`p_holm = 1.83e-4`) | 12 / 12 primary tests pass |
| Offline Real-Model Replay (CPU) | `intfloat/multilingual-e5-small` (12 GELU layers, `K=1536`) vs `HuggingFaceTB/SmolLM2-360M` (32 SwiGLU layers, `K=2560`) | Centred full `FWHT` gains `+9.69 dB` (`12/12` layers, `p = 2.44e-4`, `12.15x` lower KL) on GELU with zero significant regression on SwiGLU (`-0.03 dB` 512-block, `-0.13 dB` padded, `p >= 0.50`) | Peak RSS `316.23 MiB` (`< 400 MiB`) |

## Core Operators and Exact Findings

1. **Mean-centring before Hadamard rotation ($H_K(x - \mu\mathbf{1})$ with exact bias fold):** Subtracting the per-token or per-block mean $\mu = \frac{1}{K}\sum_j x_j$ sets the transformed coordinate $0$ to exact zero while leaving every AC coordinate ($i \ge 1$) identical to its uncentred value and preserving the orthogonal energy $\|H_K(x - \mu\mathbf{1})\|_2^2 = \|x - \mu\mathbf{1}\|_2^2$. In a linear layer $w^\top x + b$, the affine output is recovered identically by folding $\mu \sum_j w_j$ into the bias. In uniform symmetric quantisation with AC peak $M_{\mathrm{AC}} = c\sigma$, centred $H_K$ strictly lowers quantisation MSE whenever $(\mu/\sigma)^2 > c^2 / K$ (at $c = 3$, this threshold is $9/256$ for $K=256$ and $3/512$ for $K=1536$).
2. **Grouped $H_{64}$ and FP16 scale overhead (`arXiv:2611.37100`):** Replacing full-$K$ rotation with block-size $g = 64$ (motivated by grouped 64-channel Hadamard rotations for 4-bit Vision Transformers in `arXiv:2611.37100`, Apache-2.0) reduces worst-case DC amplitude by the exact factor $\sqrt{K/64}$ and DC power by exact ratio $K/64$ (`4x` at $K=256$, `12x` at $K=768$, `24x` at $K=1536$, `48x` at $K=3072$). Pairing $g = 64$ with per-64 FP16 scales cuts scale storage from $16/32 = 0.50$ bits per weight (bpw) to $16/64 = 0.25$ bpw, saving exactly $1/4$ bpw (16 bits per 64 weights, a 50% scale reduction). Grouped $H_{64}$ without centring remains a partial remedy: it still leaves $\sqrt{64}\,|\mu| = 8|\mu|$ residual DC per group on strong non-zero-mean regimes and gives up outlier spreading on heavy-tailed zero-mean SwiGLU (`15.83 dB` vs `19.23 dB` for full padded `FWHT` on `SmolLM2-360M`).
3. **Chiral orientation asymmetry of `Had.16.3` on $A = D$:** Because `Had.16.3` splits into rows $\begin{pmatrix} H_8 & H_8 \\ N_8 & -N_8 \end{pmatrix}$ with $N_8 \neq H_8$, row-oriented conjugation $G\operatorname{diag}(A, D)G^\top$ produces off-diagonal block $H_8(A - D)N_8^\top$, which vanishes identically whenever $A = D$. Column-oriented conjugation $G^\top\operatorname{diag}(A, D)G$ produces off-diagonal block $H_8^\top A H_8 - N_8^\top D N_8$, which stays strictly nonzero at $A = D$ (exact $\ell_1 = 864$ on the witness diagonal, $1008$ on the symmetric block witness, and $28.34\%$ mean Frobenius off-diagonal share across 16 random symmetric $A=D$ seeds). Cyclic shift by 1 on $H_{16}$ and aligned cross-half swap $(0, 8)$ both remain trapped at exact $0$ lift on $A = D$; an odd cross-half transposition $(0, 9)$ breaks the dead zone (`2.10%` mean lift). Every orthogonal matrix yields exact $0$ off-diagonal lift on scalar matrices $\lambda I_{16}$.
4. **Orthogonal `PC-WSC+DRQ` ($H_a = H + a I$) coupling:** Any scaled orthogonal matrix commutes with the ridge term ($Q^\top (H + a I) Q = Q^\top H Q + a I$), preserves $\operatorname{tr}(H_a)$ and the exact quadratic quantization error $e^\top H_a e$, and preserves the exact single-coordinate DRQ objective increment $2\delta (H_a e)_j + \delta^2 (H_a)_{jj}$. Mean-centring the calibration matrix removes the rank-1 DC component $N(e^\top \bar{x})^2$ from the raw Gram quadratic form and $N\|\bar{x}\|_2^2$ from its trace. Combining `PC-WSC+DRQ` with centred `FWHT` raises joint W4A4 output SNR to `18.06 dB` on GELU (`+0.90 dB` over the best single arm, `+6.61 dB` over the matched random signed-permutation null, `+9.20 dB` over uncentred `FWHT` + `PC-WSC+DRQ`), `18.63 dB` on ReLU (`+0.84 dB` over best single arm, `+11.19 dB` over uncentred joint), and `20.37 dB` on SwiGLU (`+3.78 dB` over best single arm, `+9.49 dB` over null).

See [STUDY.md](STUDY.md) for full derivations, per-regime tables, per-layer real-model measurements, and explicit scope boundaries.

## Reproduction

```bash
cd studies/hadamard-dc-separation-pcwsc

# 1. Compile and check C11 (-O3 and ASan/UBSan) plus 3x -I isolated Python parity
make test-cpu test-asan test-3mode clean

# 2. Run the master verifier (exact parity, 26 mutations, 16-seed Holm stats, real-model JSON, Lean manifest, receipts)
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_study_cpu.py --run-c11 --check-receipts

# 3. Verify SHA-256 checksums directly
sha256sum -c SHA256SUMS

# 4. Optional: re-check Pure-Init Lean 4.36.0 proofs and kernel axioms (requires elan / lean 4.36.0 + leanchecker)
LEAN_NUM_THREADS=1 lake build
LEAN_PATH=.lake/build/lib/lean leanchecker --fresh HadamardDCSeparationCert
LEAN_PATH=.lake/build/lib/lean leanchecker --fresh VerifyAxioms
rm -rf .lake
```

## Files

- `HadamardDCSeparationCert.lean`: 95 Pure-`Init` Lean `4.36.0` theorems covering DC annihilation, bias folding, grouped-`H64` scaling, FP16 scale savings, `Had.16.3^T` chiral orientation lift on `A = D`, and `PC-WSC+DRQ` orthogonal invariance.
- `VerifyAxioms.lean` and `axioms.log`: complete `#print axioms` audit across all 95 public theorems.
- `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`: pinned Pure-`Init` Lean `4.36.0` build configuration.
- `hadamard_dc_pcwsc.c`: clean-room C11 exact-integer parity mirror (`--exact-parity`) and deterministic 16-seed synthetic benchmark (`--bench-synthetic`).
- `exact_oracle.py`: independent pure-stdlib exact-$\mathbb{Q}$ (`fractions.Fraction` and `int`) oracle and rational threshold calculator.
- `test_mutations.py`: 26 non-tautological semantic mutation tests.
- `run_real_model_replay.py`: offline CPU streaming replay (`< 400 MiB` RSS) for cached `multilingual-e5-small` and `SmolLM2-360M` weights.
- `verify_study_cpu.py`: unified pure-stdlib CPU verification runner.
- `synthetic_results.json`, `real_model_replay_results.json`, `verification_receipt.json`, `SHA256SUMS`: reproducible outputs and integrity manifests.
- `STUDY.md`: full technical note, tables, and scope limits.

## References

- Localizing and Fixing the Instability of Hadamard Rotations on 4-bit Vision Transformers, `arXiv:2611.37100` (Apache-2.0).
