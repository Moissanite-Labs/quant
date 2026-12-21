# Hadamard DC Separation, Chiral Had.16.3^T Lift, and Orthogonal PC-WSC+DRQ Coupling: Technical Study

## 1. Problem Geometry and Exact Algebraic Operators

### 1.1 DC Accumulation and Exact Mean-Centring

Let $H_K \in \{-1, +1\}^{K \times K}$ be a Hadamard matrix whose top row is constant ($H_{K,0,j} = 1$) and whose remaining rows have zero sum ($\sum_{j=0}^{K-1} H_{K,i,j} = 0$ for $i \ge 1$), normalised by $Q_K = K^{-1/2} H_K$ so that $Q_K^\top Q_K = Q_K Q_K^\top = I_K$. For any activation vector $x \in \mathbb{R}^K$ with mean $\mu = \frac{1}{K}\sum_{j=0}^{K-1} x_j$ and zero-mean residual $z = x - \mu\mathbf{1}$, three identities hold exactly (proved in `HadamardDCSeparationCert.lean` over scaled integers and checked in exact $\mathbb{Q}$ by `exact_oracle.py`):

1. **DC spike amplitude and power:** $(Q_K x)_0 = \sqrt{K}\,\mu$ and $(Q_K x)_0^2 = K\mu^2$, while $\|x\|_2^2 = K\mu^2 + \|z\|_2^2$.
2. **Exact DC annihilation and AC invariance:** $(Q_K z)_0 = 0$ identically, $(Q_K z)_i = (Q_K x)_i$ for every $i \ge 1$, and $\|Q_K z\|_2^2 = \|z\|_2^2$.
3. **Exact affine bias folding:** For any weight row $w \in \mathbb{R}^K$ and scalar bias $b$,
   $$w^\top x + b = (Q_K w)^\top (Q_K z) + \bigl(b + \mu \sum_{j=0}^{K-1} w_j\bigr).$$
   For channel-mean centring ($\bar{x} \in \mathbb{R}^K$ calibrated offline), the bias shift $W\bar{x}$ folds statically into $b$. For per-token centring ($\mu_t \in \mathbb{R}$), the single scalar dot product $\mu_t (W\mathbf{1})$ adds one scalar multiply-add per output channel using a precomputed vector $s_W = W\mathbf{1}$ at negligible overhead.

### 1.2 Closed-Form Uniform INT4 Quantisation Crossover and Grouped $H_{64}$

Under symmetric $b$-bit uniform quantisation with maximum integer level $L = 2^{b-1} - 1$ ($L = 7$ for INT4), a transformed vector $y$ with peak magnitude $M = \|y\|_\infty$ incurs uniform step size $\Delta = M / L$ and mean squared error proportional to $M^2 / (12 L^2)$. Write the rotated AC peak as $M_{\mathrm{AC}} = \max_{i \ge 1} |(Q_K z)_i| = c\sigma$, where $\sigma$ is the residual standard deviation and $c$ is the AC crest factor.

- **Uncentred full $Q_K$** has dynamic range $M_{\mathrm{unc}} = \max(\sqrt{K}\,|\mu|,\, c\sigma)$.
- **Centred full $Q_K$** has dynamic range $M_{\mathrm{cent}} = c\sigma$.
- **Strict dominance condition:** Centred $Q_K$ strictly reduces symmetric quantisation step size and uniform MSE whenever $\sqrt{K}\,|\mu| > c\sigma$, equivalently
  $$\left(\frac{\mu}{\sigma}\right)^2 > \frac{c^2}{K}.$$
  In exact rational arithmetic at $c = 3$, the crossover $(\mu/\sigma)^2$ sits at $9/256 \approx 0.0352$ ($|\mu|/\sigma > 0.1875$) for $K=256$, $3/256$ for $K=768$, $3/512$ ($|\mu|/\sigma > 0.0765$) for $K=1536$, and $3/1024$ ($|\mu|/\sigma > 0.0541$) for $K=3072$. At $|\mu|/\sigma = 1/2$ and $c = 3$, DC power exceeds AC peak power by $64/9$ at $K=256$ and $128/3$ at $K=1536$.
- **Grouped $H_g$ ($g \mid K$, specifically $g = 64$ as in `arXiv:2611.37100`):** Partitioning $K$ into $K/g$ independent blocks cuts worst-case DC amplitude by $\sqrt{K/g}$ and DC power by $K/g$ (`4x` for $K=256$, `12x` for $K=768$, `24x` for $K=1536$, `48x` for $K=3072$). Pairing $g = 64$ with per-64 FP16 weight scales reduces scale storage from $16/32 = 1/2$ bpw to $16/64 = 1/4$ bpw, saving exactly $1/4$ bpw (16 bits per 64 weights).

### 1.3 Chiral Orientation Asymmetry of `Had.16.3` on Dyadic $A = D$

Write Sylvester $H_{16}$ in $8 \times 8$ blocks as $\begin{pmatrix} H_8 & H_8 \\ H_8 & -H_8 \end{pmatrix}$. Conjugating any block-diagonal matrix $M = \operatorname{diag}(A, D)$ gives
$$H_{16}\operatorname{diag}(A, D)H_{16}^\top = \begin{pmatrix} H_8(A+D)H_8^\top & H_8(A-D)H_8^\top \\ H_8(A-D)H_8^\top & H_8(A+D)H_8^\top \end{pmatrix}.$$
When $A = D$, both $8\times 8$ off-diagonal blocks vanish identically. The same collapse persists under cyclic column shift by 1 (`shift1`, because $\operatorname{diag}(A, A)$ is 8-periodic) and under an aligned cross-half swap $(0, 8)$ (which maps $a_0 \leftrightarrow d_0 = a_0$).

Hall Class-III non-dyadic `Had.16.3` is non-symmetric and has block form $G = \begin{pmatrix} H_8 & H_8 \\ N_8 & -N_8 \end{pmatrix}$ with $N_8 \neq H_8$ and $N_8 N_8^\top = 8 I_8$. This creates a sharp orientation split:

- **Row orientation ($G M G^\top$):** The upper-right $8\times 8$ block is $H_8(A - D)N_8^\top$, which still equals exact $0$ whenever $A = D$. Applying `Had.16.3` in row orientation fails to exit the $A = D$ dead zone.
- **Column / transpose orientation ($G^\top M G$):** Because $G^\top = \begin{pmatrix} H_8^\top & N_8^\top \\ H_8^\top & -N_8^\top \end{pmatrix}$, the upper-right $8\times 8$ block becomes $H_8^\top A H_8 - N_8^\top D N_8$. At $A = D$, this reduces to $H_8^\top A H_8 - N_8^\top A N_8$, which is strictly nonzero for non-scalar $A$ (exact $\ell_1 = 864$, Frobenius squared $= 25056$ on `diag(1,2,3,5,7,11,13,17)` repeated; $\ell_1 = 192$ on 4-periodic `[1,2,3,5]*4`; $\ell_1 = 1008$ on the dense symmetric $A=D$ witness). Both $G$ and $G^\top$ keep row $0 = \mathbf{1}_{16}$ and zero-sum AC rows, so `Had.16.3^T` preserves exact zero-DC centring simultaneously.
- **Odd cross-half permutation (`odd_swap09`):** Swapping index $0$ with index $9$ in $H_{16}$ misaligns the two halves and lifts the $A = D$ diagonal witness to $\ell_1 = 64$ (Frobenius squared $= 128$).
- **Sharp boundary:** On any scalar matrix $\lambda I_{16}$, every orthogonal matrix satisfies $Q(\lambda I_{16})Q^\top = \lambda I_{16}$, giving exact $0$ off-diagonal lift.

### 1.4 Orthogonal `PC-WSC+DRQ` ($H_a = H + a I$) Coupling

Let $H = \sum_{t=1}^N x_t x_t^\top$ be the uncentred activation Gram matrix and $H_a = H + a I_K$ its ridge-regularised Hessian proxy (with $a = 0.15\,\overline{\operatorname{diag}(H)}$ in `PC-WSC+DRQ`). For any orthogonal $Q$:

1. **Exact ridge commutation:** $Q^\top (H + a I) Q = Q^\top H Q + a I$.
2. **Exact trace and quadratic-form isometry:** $\operatorname{tr}(Q^\top H_a Q) = \operatorname{tr}(H_a)$ and $(Qe)^\top (Q H_a Q^\top) (Qe) = e^\top H_a e$.
3. **Exact centered-Gram rank-1 DC removal:** With $Z = X - \mathbf{1}\bar{x}^\top$ and $H_c = Z^\top Z$, every weight error vector $e$ satisfies
   $$e^\top H_c e = e^\top H e - N(e^\top \bar{x})^2, \qquad \operatorname{tr}(H_c) = \operatorname{tr}(H) - N\|\bar{x}\|_2^2.$$
4. **Exact DRQ rank-1 objective delta:** Perturbing coordinate $j$ of the quantisation error by $\delta$ shifts the quadratic error by exactly
   $$(e + \delta e_j)^\top H_a (e + \delta e_j) - e^\top H_a e = 2\delta (H_a e)_j + \delta^2 (H_a)_{jj},$$
   so any greedy DRQ step with $2\delta(H_a e)_j + \delta^2 (H_a)_{jj} < 0$ is strictly monotone in both raw and orthogonally rotated bases.

## 2. Formal Verification and Parity Evidence

- **Lean `4.36.0` (`HadamardDCSeparationCert.lean`, `VerifyAxioms.lean`):** 95 public theorems verified under `lake build` and independent kernel replay `leanchecker --fresh` (exit code 0). All 95 theorem dependencies in `axioms.log` sit inside the constructive Pure-`Init` allowlist (14 axiom-free `[]`, 81 using only `propext` and `Quot.sound`; zero `Classical.choice`, zero `sorryAx`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`).
- **5-way exact parity:** `exact_oracle.py` (`-I -B`, `-I -O -B`, `-I -B -W error`) and `hadamard_dc_pcwsc.c` (`gcc -std=c11 -O3 -Wall -Wextra -Werror` and `-fsanitize=address,undefined`) produce zero bytes of stderr and byte-identical JSON with SHA-256 `b2b52d08b2941ed9d0e2fe60056f84f52fb0c8c92dbcad3b6ee823b677b60fe4`.
- **Semantic mutation suite (`test_mutations.py`):** 26 non-tautological mutations covering matrix bit flips, `Had.16.3` row vs transpose orientation, cyclic shift vs odd swap, aligned swap `(0, 8)`, omitted centring, Bessel $K-1$ divisor, flipped or dropped bias-fold terms, wrong Pythagorean sign, AC contamination, scale-overhead denominators, crossover $1/K$ omission, dropped/mis-scaled ridge terms, broken orthogonality, flipped rank-1 sign, and omitted DRQ linear/quadratic terms. All `26 / 26` (`100%`) are caught identically across all three `-I` modes (SHA-256 `67fdf45dba821b271bfa3e7eb07bcbd9a01b74d70a9de026eb1298e68fb4ab4a`).

## 3. Synthetic 16-Seed Benchmark (`K = 256`, `M = 64`, `N_cal = N_eval = 512`)

All synthetic numbers come from deterministic SplitMix64 runs of `hadamard_dc_pcwsc.c --bench-synthetic` (byte-identical SHA-256 `13ddefe0ac09f73ab16d438b6eac21a465e334eee7460e0d8579131bba7b3fc4` across `-O3` and ASan/UBSan). Paired p-values use exact $2^{16} = 65536$ sign-flip permutation enumeration with Holm-Bonferroni adjustment across the 12 primary tests.

### 3.1 Activation INT4 SNR (Mean $\pm$ Std in dB over 16 Seeds)

| Arm | `gelu_aniso` ($\mu/\sigma = 0.630$) | `relu_aniso` ($\mu/\sigma = 0.816$) | `swiglu_zero_mean` ($\mu/\sigma = 0.134$) |
| :--- | :---: | :---: | :---: |
| `unrot` | `12.839 +/- 0.215` | `14.127 +/- 0.336` | `13.682 +/- 0.450` |
| `rand_signed_perm_null` | `12.839 +/- 0.215` | `14.127 +/- 0.336` | `13.682 +/- 0.450` |
| `fwht_uncent` ($K=256$) | `9.044 +/- 0.097` | `7.602 +/- 0.103` | `19.668 +/- 0.469` |
| `grouped_h64` ($g=64$, uncentred) | `13.413 +/- 0.100` | `12.343 +/- 0.088` | `19.609 +/- 0.266` |
| `had163t_uncent` ($g=16$, uncentred) | `15.610 +/- 0.126` | `15.262 +/- 0.127` | `16.908 +/- 0.213` |
| `had163t_cent` ($g=16$, centred) | `18.426 +/- 0.131` | `19.320 +/- 0.155` | `16.942 +/- 0.166` |
| `fwht_cent` ($K=256$, centred) | `19.709 +/- 0.086` | `20.422 +/- 0.065` | `21.791 +/- 0.338` |

### 3.2 Joint W4A4 Output SNR (dB) and Softmax KL (Mean over 16 Seeds)

| Arm | GELU SNR (dB) / KL | ReLU SNR (dB) / KL | SwiGLU SNR (dB) / KL |
| :--- | :---: | :---: | :---: |
| `baseline_rtn` | `10.488` / `0.03590` | `10.971` / `0.03663` | `10.802` / `0.08804` |
| `single_fwht_uncent` | `8.579` / `0.05533` | `7.210` / `0.08732` | `15.647` / `0.02811` |
| `single_grouped_h64` | `12.167` / `0.02434` | `11.304` / `0.03376` | `15.608` / `0.02730` |
| `single_pcwsc_drq` | `11.444` / `0.02854` | `12.296` / `0.02722` | `10.855` / `0.08828` |
| `single_had163t_cent` | `16.558` / `0.00884` | `17.280` / `0.00862` | `14.461` / `0.03638` |
| `single_fwht_cent` (best single) | `17.164` / `0.00770` | `17.781` / `0.00766` | `16.592` / `0.02308` |
| `null_pcwsc_rand_signed_perm` | `11.454` / `0.02846` | `12.300` / `0.02711` | `10.873` / `0.08763` |
| `joint_pcwsc_uncent_fwht` | `8.863` / `0.05176` | `7.434` / `0.08289` | `18.781` / `0.01553` |
| `joint_pcwsc_grouped_h64` | `12.896` / `0.02050` | `11.918` / `0.02958` | `18.741` / `0.01438` |
| `joint_pcwsc_cent_had163t` | `17.300` / `0.00745` | `17.986` / `0.00730` | `16.452` / `0.02369` |
| `joint_pcwsc_cent_fwht` | `18.062` / `0.00624` | `18.626` / `0.00628` | `20.367` / `0.01088` |

Every primary contrast clears Holm-Bonferroni correction at `p_holm = 1.83e-4` (`p_exact = 2^-16 = 1.53e-5`, 16/16 seeds):
- Centred `FWHT` vs uncentred `FWHT`: `+10.665 dB` (GELU), `+12.820 dB` (ReLU), `+2.124 dB` (SwiGLU).
- Grouped `H_64` vs uncentred `FWHT`: `+4.369 dB` (GELU), `+4.741 dB` (ReLU), `-0.058 dB` on SwiGLU (statistically indistinguishable, two-sided `p = 0.429`).
- Joint `PC-WSC+DRQ` + centred `FWHT` vs best single arm (`single_fwht_cent`): `+0.898 dB` (GELU), `+0.844 dB` (ReLU), `+3.775 dB` (SwiGLU).
- Joint `PC-WSC+DRQ` + centred `FWHT` vs `null_pcwsc_rand_signed_perm`: `+6.608 dB` (GELU), `+6.326 dB` (ReLU), `+9.494 dB` (SwiGLU).
- Joint `PC-WSC+DRQ` + uncentred `FWHT` still fails on GELU (`8.863 dB`) and ReLU (`7.434 dB`), showing that Hessian-aware weight quantisation alone cannot repair DC-clipped activations.

### 3.3 Dyadic $A = D$ Spectral Lift (16 Random Symmetric $8 \times 8$ Seeds)

| Transform | Mean Off-Diagonal Energy Share | Min | Max |
| :--- | :---: | :---: | :---: |
| `sylvester_h16` | `0.000000` | `0.000000` | `0.000000` |
| `had163_row` | `0.000000` | `0.000000` | `0.000000` |
| `h16_odd_swap09` | `0.020954` | `0.008079` | `0.051335` |
| `had163_transpose` | `0.283351` | `0.219226` | `0.349596` |

## 4. Offline Real-Model Micro-Replay (CPU, Peak RSS `316.23 MiB` < `400 MiB`)

Using bounded seek/read streaming from locally cached safetensors weights (`run_real_model_replay.py`, zero network calls, zero GPU), we evaluated 8 fixed prose passages across all 12 layers of `intfloat/multilingual-e5-small` (BERT, GELU, `K = 1536`, 282 tokens) and all 32 layers of `HuggingFaceTB/SmolLM2-360M` (Llama, SwiGLU, `K = 2560`, 214 tokens).

### 4.1 Real-Model Layer-Averaged INT4 Metrics

| Arm | `multilingual-e5-small` (GELU, 12L, `K=1536`) Act SNR / Out SNR / Out KL | `SmolLM2-360M` (SwiGLU, 32L, `K=2560`) Act SNR / Out SNR / Out KL |
| :--- | :---: | :---: |
| `unrot` | `7.929` / `14.589` / `0.010907` | `8.259` / `9.166` / `0.552788` |
| `rand_signed_perm_null` | `7.929` / `14.589` / `0.010907` | `8.259` / `9.166` / `0.552788` |
| `fwht_pad_uncent` (`2048`/`4096`) | `9.902` / `16.412` / `0.008226` | `19.234` / `20.453` / `0.032473` |
| `fwht_512_uncent` | `11.795` / `18.259` / `0.004916` | `17.296` / `18.606` / `0.055983` |
| `grouped_h64_uncent` | `15.353` / `21.010` / `0.001560` | `15.832` / `17.044` / `0.088151` |
| `grouped_h64_cent` | `16.729` / `22.266` / `0.001118` | `15.908` / `17.123` / `0.094531` |
| `had163t_cent` ($g=16$) | `14.831` / `20.788` / `0.001834` | `13.177` / `14.329` / `0.159970` |
| `fwht_512_cent` | `18.152` / `24.611` / `0.000880` | `17.266` / `18.569` / `0.055977` |
| `fwht_pad_cent` (`2048`/`4096`) | `19.593` / `26.060` / `0.000677` | `19.102` / `20.304` / `0.032501` |

### 4.2 Structural Takeaways from Real Weights

1. **Negative-lobe GELU creates the exact same DC spike:** Across the 12 layers of `multilingual-e5-small`, only `13.91%` of post-GELU activations are positive; the remaining channels sit in GELU's negative dip, giving a negative global mean (`-0.0453`), token-wise $|\mu_t|/\sigma_t = 0.3449$, and `12.56%` of total activation energy concentrated in the DC mode (peaking at `37.4%` in Layer 10, where uncentred `fwht_pad_uncent` drops to `3.36 dB`). Centred `fwht_pad_cent` improves every layer (`12/12` layers, exact `p = 2^-12 = 2.44e-4`), gaining `+9.692 dB` on average (`+16.57 dB` in Layer 10) and cutting downstream softmax KL by `12.15x` (`0.008226` to `0.000677`).
2. **Internal control inside Layer 11 of `multilingual-e5-small`:** Layer 11 has near-zero DC energy (`0.4%`, $|\mu_t|/\sigma_t = 0.053$). On that single layer, uncentred `grouped_h64_uncent` drops `-1.85 dB` below `fwht_pad_uncent` (`16.10 dB` vs `17.95 dB`) because smaller 64-channel blocks spread outliers less evenly, whereas `fwht_pad_cent` still improves to `18.32 dB` (`+0.37 dB`).
3. **Real SwiGLU contrast (`SmolLM2-360M`):** Post-SwiGLU activations are symmetric (`50.05%` positive, global mean `-0.00031`, DC power share `0.04%`, `314x` smaller than `e5-small`). Centred `fwht_pad_cent` matches uncentred `fwht_pad_uncent` (`27/32` layers improve slightly, mean diff `-0.132 dB`, two-sided permutation `p = 0.499`; `fwht_512_cent` diff `-0.029 dB`, `p = 0.990`). Two layers (Layer 3 at `31.67` vs `28.81 dB` and Layer 13 at `25.46` vs `24.04 dB`) contain near-1-sparse massive-activation tokens where unrotated INT4 already exceeds `30–42 dB`; subtracting the tiny token mean adds a small floor to the zero entries, keeping SNR well above the `19 dB` model mean.

## 5. Scope Boundaries and Limitations

- **Residual DC in uncentred `grouped_h64`:** Grouping into 64-channel blocks cuts DC amplitude by $\sqrt{K/64}$ while retaining an $8|\mu|$ DC spike inside each block. In `relu_aniso` ($\mu/\sigma = 0.816$), `joint_pcwsc_grouped_h64` beats `joint_pcwsc_uncent_fwht` by `+4.48 dB` (`11.92` vs `7.43 dB`) yet still trails `null_pcwsc_rand_signed_perm` (`12.30 dB`) by `-0.38 dB`. On zero-mean heavy-tailed real SwiGLU (`SmolLM2-360M`), uncentred `grouped_h64` gives up `-3.40 dB` relative to full padded `FWHT` (`15.83` vs `19.23 dB`). Mean-centring removes DC completely while leaving the block size free to be chosen for outlier spreading and hardware scale granularity.
- **Small-block `g = 16` (`Had.16.3^T`) trades outlier spreading for $A=D$ spectral lift:** On heavy-tailed SwiGLU, `had163t_cent` gains `+4.92 dB` over unrotated on `SmolLM2-360M` (`13.18` vs `8.26 dB`) and `+3.26 dB` on synthetic SwiGLU (`16.94` vs `13.68 dB`), but trails full `FWHT` because a 16-channel block reduces crest factors by at most $\sqrt{16}=4$.
- **Real-model scope:** The offline micro-replay covers activation-only INT4 quantisation and layerwise `fc2` / `down_proj` output error on two cached sub-0.5B models (282 and 214 tokens across 8 prose prompts) without end-to-end perplexity or multi-billion-parameter GPU weight quantisation.
