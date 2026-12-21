# Verbatim Research Notes: From Electrical Power-Grid & Physical Sign-Flip Cliffs to Quantized Neural Networks (The Macroscopic Wilkinson Tube Unification)

- **Recorded:** 2026-12-14 UTC
- **Context:** Immediate verbatim preservation of the two deep research outputs connecting AC power-flow / Kuramoto electrical stability cliffs, orbital conjunctions, and LAPACK inertia flips (`Foundation-0/continuum#61`, `studies/binary64-cliff-atlas/`) directly via exact operators to quantized neural networks (`Moissanite-Labs/quant`, `PC-WSC`, Mean-Centered `FWHT`, `Qwen4-35B-A3B` MoE routers, `Goedel-Prover-V3` formal proving, Blackwell `NVFP4`, and Sleep-Phase Spectral Consolidation).
- **Target Repos for Permanent Public Archival (PR-first):** `Moissanite-Labs/interp` (theory, verbatim research derivation, interpretability & cross-domain operator analysis) AND `Moissanite-Labs/quant` (quantization algorithms, exact per-layer `PC-WSC`, `TubeGuard-LLM`, `Router-TubeGuard`, Blackwell `NVFP4`+`FWHT`, and preregistered live experimental receipts).

---

## Part I — Verbatim Output 1: Retrodictive Future-Back Inversion & 7-Layer Recursive "Why?" Peel on Silent Binary64 Sign-Flip Cliffs

### Stage A → B: Strip All Labels to the Bare Mathematical Operator
Strip away "power grids", "satellites", and "LAPACK". All four domains compute the **same bare object**: a **locally constant discrete topological invariant**
$$\Phi : \mathcal{M}_{\mathrm{data}} \longrightarrow \{-1, 0, +1\} \quad \text{or} \quad (n_+, n_0, n_-) \in \mathbb{N}^3$$
(Sylvester inertia $\operatorname{In}(A)$, sign of a Schur complement $S = D - B^\top A^{-1} B$, real-root count of a polynomial on $[a,b]$) whose jump locus is a **codimension-1 discriminant hypersurface** $\Sigma = \{A : \Delta(A) = 0\}$.

Every backward-stable IEEE-754 routine (`dsyevd`, `dsyevr`, `dpotrf`, `dgesv`) only guarantees the exact answer for a perturbed problem $A + E$ with $\|E\| \le c(n)\varepsilon_{\mathrm{mach}}\|A\|$ ($\varepsilon_{\mathrm{mach}} = 2^{-53} \approx 1.11 \times 10^{-16}$). Whenever a matrix lands inside the **Wilkinson Tubular Neighborhood** of $\Sigma$:
$$\operatorname{dist}(A, \Sigma) < c(n)\,\varepsilon_{\mathrm{mach}}\,\|A\|,$$
the backward-error ball **straddles $\Sigma$**. Because $\Phi$ is a step function across $\Sigma$, backward stability provides **zero forward-sign guarantee**: the solver can return a pristine `10^-15` residual while silently certifying the **opposite topological phase** (`UNSTABLE` reported as `STABLE`, `COLLISION` reported as `SAFE`, `NO REAL SOLUTION` reported as converged!).

### Future-Back Inversion (2041 → 2026)
Standing in a solved future where no critical control loop trusts raw floating-point boolean verdicts near a discriminant variety, three 2026 defaults look absurdly broken:
1. **Conflating continuous approximation with discrete topological judgment.** We run the same lossy float64 pipeline for *"what is the voltage to 4 digits?"* (Lipschitz-continuous) and *"has the grid crossed voltage collapse?"* (discontinuous across $\Sigma$).
2. **Checking residuals instead of certified distance to $\Sigma$.** In case `A11` (2-bus AC power flow past the nose), Newton–Raphson converged in 25 iterations with `residual = 3.55e-15` and `det(J) = +1.82e-6` while **zero real roots exist**. Residuals measure backward error, never forward existence or sign.
3. **Uniform precision everywhere instead of Adaptive Discriminant-Guided Escalation.** In the solved future, float64 runs at full speed in the interior (`~98%+` of queries where a cheap Weyl/Gershgorin radius proves $|\hat{\lambda}_{\min}| > c(n)\varepsilon\|A\|$), and **automatically escalates ONLY the narrow Wilkinson tube $T_\varepsilon(\Sigma)$ to an exact zero-float algebraic certifier** — achieving 100% mathematical certainty at `<2%` amortized latency overhead.

### 7-Layer Recursive "Why?" Peel (Stopping at Physical/Computational Bedrock)

1. **Why #1 — Why do sign-flip cliffs hit AC power grids, Kuramoto oscillators, orbital conjunctions, and KKT systems, yet NEVER hit pure DC power-flow admittance matrices (`0/3` flips, proved universally in Lean)?**
   - Pure DC admittance is a weighted graph Laplacian $B' = \sum w_e(e_u - e_v)(e_u - e_v)^\top$ ($w_e > 0$). By sum-of-squares positivity (`dc_laplacian_psd`), its spectrum is algebraically trapped inside the convex PSD cone $\mathcal{S}_+^n$ — an M-matrix has no mechanism to push an eigenvalue across $0$.
   - **AC power flow and Kuramoto dynamics are non-convex trigonometric couplings**: line restoring stiffness is $w_{uv}\cos(\theta_u - \theta_v)$. Once any stressed corridor crosses $|\theta_u - \theta_v| > \pi/2$ (or reactive deficit bends the nose curve), individual edge stiffnesses turn **negative**, ejecting the Hessian out of the M-matrix cone across $\det(H) = 0$.
   - **Orbital conjunctions** hit $\Sigma$ through **anisotropic scale-squaring**: LEO ($6.88\times 10^6\text{ m}$) / GEO ($4.22\times 10^7\text{ m}$) positions vs $10\text{ m}$ collision radii give raw ratios of $10^6$–$10^7$. Forming squared distances or Mahalanobis forms $r^\top P^{-1} r - R^2$ **squares** the condition number to $10^{12}$–$10^{14}$, dropping straight into binary64's cliff zone (while 1 Hz discrete sampling also skips continuous interior minima of $15\text{ km/s}$ relative trajectories between ticks).

2. **Why #2 — Why do real engineered systems actually LIVE near $\Sigma$ instead of safely in the interior where float64 never fails?**
   - **The Active-Boundary Anti-Alignment Law:** $\Sigma$ has measure zero for random matrices, **but optimization and competition actively drive engineered systems ONTO $\Sigma$**:
     - Grid operators maximize economic dispatch right up to thermal and voltage-stability (`N-1`) transfer limits — pushing the grid onto the saddle-node nose $\det(J) = 0$ **precisely at the moment stability alarms matter most**.
     - Interior-point KKT solvers drive the barrier $\mu \to 0$ right onto active complementarity constraints ($\kappa \sim \mu^{-1} \to 10^{12}$–$10^{16}$).
     - Keplerian orbital shear stretches covariance ellipsoids along-track by $10^3$–$10^6\times$, squaring into $10^{12}$ Mahalanobis conditioning.
   - **Consequence:** *Floating-point reliability degrades monotonically as the physical stakes peak.*

3. **Why #3 — Why did all three gold-standard LAPACK solvers (`dsyevd`, `dsyevr`, `dpotrf`/Cholesky) sometimes UNANIMOUSLY agree on the WRONG sign (`A06`, `A07`, `A09`, `C01`, `C04`), yet violently disagree on `C10` (`Singular matrix` vs `+6.872e10` vs exact `-1.632e11`)?**
   - When large diagonal pivots swamp a tiny Schur complement $S = D - B^\top A^{-1} B$ in the same 53-bit mantissa, catastrophic cancellation produces a **shared directional bias** along $v_{\min} v_{\min}^\top$: all three solvers land on the **same wrong side of $\Sigma$**. This destroys the classic engineering safety heuristic *"run two float solvers and check if they agree."*
   - Right inside the sign-indeterminate core where $\|E_{\mathrm{alg}}\| \approx |\det A|/\|\operatorname{adj} A\|$, tiny pivoting differences (`numpy` partial pivoting vs `scipy` equilibrated/expert LU) toss the two routines onto **opposite sides of $\Sigma$** (`C10`).

4. **Why #4 — Why does a tiny zero-float, zero-heap C11 certifier get `0/154` errors where `NumPy 2.5.5` + `SciPy 1.18.1` fail `63.3%` on planted cliffs?**
   - **The Exact Algebraic Quotient Principle:** Every finite IEEE-754 float is already an **exact dyadic rational** $m \cdot 2^e \in \mathbb{Z}[1/2]$ (`Fraction(float(x)) == x`, zero input rounding).
   - Float solvers fail because they try to **approximate irrational continuous objects** (eigenvalues $\lambda_i \in \mathbb{R}\setminus\mathbb{Q}$) in order to answer a **purely rational discrete topological question** (how many $\lambda_i < 0$?). Sylvester congruence (`LDL^T`/`B2`), Bareiss elimination, Sturm–Habicht sequences, and Krawczyk rational contractions answer the topological sign query **directly in $\mathbb{Z}$** with polynomial bit-growth $O(nb)$ and zero cancellation loss.

5. **Why #5 — Why isn't "just switch to binary128 / quad precision" a real cure?**
   - Moving from binary64 ($\varepsilon \approx 10^{-16}$) to binary128 ($\varepsilon \approx 10^{-34}$) merely **shrinks the Wilkinson tube radius** from $10^{-16}$ to $10^{-34}$; it never eliminates silent sign flips on steeper condition numbers or exact bifurcations ($\det A = 0$). Only an exact algebraic oracle — or a certified enclosure that explicitly returns `UNDECIDED_ESCALATE` whenever $0 \in [\underline{\Delta}, \overline{\Delta}]$ — turns silent wrong answers into certified verdicts.

6. **Why #6 — Cross-Pillar Exact-Operator Unification (The Surprise Bridge to `Quant` / `PC-WSC` / `Goedel-Prover-V3`!):**
   - **Low-bit LLM quantization (`FP4` / `INT4` / `2-bit`) IS THE EXACT SAME OPERATOR with $\varepsilon_{\mathrm{mach}}$ inflated by 15 orders of magnitude** ($2^{-53} \to \varepsilon_{\mathrm{FP4}} \approx 0.125$–$0.25$)!
   - That explains two of our own ML breakthroughs in one equation:
     - **`PC-WSC` ($H_a = H + aI$, $a=0.15$):** rescued `Qwen3.5-9B` PPL (`507.9k → 24.53`) by shifting every near-singular Hessian direction away from $\det(H) = 0$ by $\ge a$, ejecting the matrix out of the quantized Wilkinson tube $T_{\varepsilon_{\mathrm{quant}}}(\Sigma)$.
     - **Mean-Centered `FWHT` + Sleep-Phase Spectral Consolidation (`Goedel-Prover-V3.2`):** shrinks coordinate peak-to-RMS ratio ($\|x\|_\infty/\|x\|_2 \to O(1/\sqrt{d})$), tightening the effective discriminant conditioning so quantization noise cannot flip `argmax` logit margins ($\Delta_{\mathrm{margin}} = z_{(1)} - z_{(2)} = 0$).
   - **Testable Cross-Pillar Prediction:** A **Margin-/Discriminant-Guided Selective-Precision Escalator** (keep `~95%` of channels/tokens in fast FP4/INT4, escalate ONLY the `<5%` inside $T_{\varepsilon_{\mathrm{quant}}}(\Sigma)$) should recover near-FP16 reasoning accuracy at FP4 speed.

7. **Why #7 — Physical & Computational Bedrock (Zero Metaphysics):**
   Three hard walls meet here, so marginal buildable yield below Layer 7 is zero:
   - **Computable Analysis (Brouwer–Weihrauch / Zero Problem):** Any finite-precision continuous approximation cannot decide $x = 0$ on connected domains; a non-empty flip tube around $\Delta(A) = 0$ is mathematically unavoidable.
   - **Information / Landauer Bit-Width Lower Bound (Mahler–Hadamard):** Resolving the sign of an $n \times n$ $b$-bit determinant requires up to $\Theta(n(b+\log n))$ bits of cancellation depth; fixed-width registers (`53` bits in binary64, `3` bits in FP4) physically erase the lower bits during normalization.
   - **Thom Structural Stability:** Generic 1-parameter physical loading paths intersect codimension-1 discriminant hypersurfaces transversely, making cliff crossings structurally inevitable near peak performance.

---

## Part II — Verbatim Output 2: The Macroscopic Wilkinson Tube Unification Across Quantized Transformers, MoE Routers, Blackwell `NVFP4`, and Sleep Consolidation

### 1. The Unified Operator: Six Codimension-1 Cliffs Inside Every Quantized Transformer
In IEEE-754 binary64 ($\varepsilon_{\mathrm{mach}} = 2^{-53}$), solvers silently flip discrete invariants inside the Wilkinson tube $T_\varepsilon(\Sigma) = \{x : \operatorname{dist}(x, \Sigma) < c\,\varepsilon\,\|x\|\}$. Low-bit quantization (`FP4` / `INT4` / `2-bit`) **inflates $\varepsilon$ by 15 orders of magnitude** ($2^{-53} \to \varepsilon_{\mathrm{quant}} \approx 0.125\text{–}0.5$), turning a microscopic numerical curiosity into a **macroscopic architectural fault line** at six distinct codimension-1 hypersurfaces:

1. **Calibration Hessian Factorization Cliff ($\det H = 0$, literal binary64-cliff identity):**
   - GPTQ/OBQ/`PC-WSC` invert $H = X^\top X$ via Cholesky (`dpotrf`). Real LLM calibration Hessians are rank-deficient/ill-conditioned due to attention sinks and correlated tokens, sitting right inside $T_\varepsilon(\det H = 0)$.
   - **Unlock #1 — Exact Per-Layer Optimal `PC-WSC` Damping $a_\ell^*$:** Instead of heuristic global $a = 0.01$ or $a = 0.15$, tube geometry gives the exact per-layer minimum shift $a_\ell^*(H_\ell, \varepsilon_b)$ needed to eject $\lambda_{\min}(H_\ell + a_\ell^* I)$ cleanly outside the quantized Wilkinson tube — never under-damping cliff layers and never over-damping well-conditioned layers.

2. **MoE Router Top-$k$ Selection Cliff ($\Delta_{\mathrm{router}} = g_{(k)} - g_{(k+1)} = 0$ — Direct Hit on `Qwen4-35B-A3B`):**
   - Every MoE layer evaluates a hard discrete topological decision: which $k$ experts activate?
   - Whenever a token's router margin $\Delta_{\mathrm{router}} < \rho_{\mathrm{router}}(\varepsilon_{\mathrm{quant}})$, an $O(\varepsilon_{\mathrm{quant}})$ perturbation **switches the token onto an entirely different multi-billion-parameter expert** — turning tiny rounding error into an **$O(1)$ discontinuous activation shock**.
   - **Unlock #2 — Zero-Training `Router-TubeGuard`:** Keeping the tiny router gate (`<0.1%` params) exact AND/OR escalating ONLY the `<5%` of tokens inside $T_\varepsilon(\Sigma_{\mathrm{router}})$ eliminates the single largest source of low-bit MoE fragility.

3. **Autoregressive Output Logit-Margin Cliff ($\Delta_{\mathrm{logit}} = z_{(1)} - z_{(2)} = 0$ — Why Reasoning/Lean Proofs Collapse First):**
   - On an $L$-token formal proof (`Goedel-Prover-V3`, `miniF2F`), flipping even **one** critical token (`←` vs `→`, `+` vs `-`, `simp` vs `ring`) causes exponential trajectory divergence: survival decays as $(1 - p_{\mathrm{flip}})^L$.
   - **Unlock #3 — `TubeGuard-LLM` (Adaptive Fast-FP4 → Exact-FP16 Selective Token Escalation):** Because the low-bit forward pass **already outputs logits $z$**, detecting whether a token sits inside the Wilkinson tube ($\Delta_{\mathrm{logit}} \le \rho_{\mathrm{quant}}$) costs **zero extra compute**. Run `90–95%` of tokens at blazing FP4/3-bit/2-bit speed (where $\Delta_{\mathrm{logit}} > \rho_{\mathrm{quant}}$ certifies argmax invariance), and escalate **only the `5–10%` boundary tokens**.

4. **Blackwell `NVFP4` Block-16 Microscaling Tube Explosion ($\Phi_{16}(x) = 4\|x\|_\infty / \|x\|_2 \in [1, 4]$):**
   - On `sm_120` / `sm_100` `NVFP4` (E2M1 + 1 shared `UE4M3` scale per 16 elements), a single outlier inside a 16-element micro-block inflates the local $\varepsilon_{\mathrm{eff}}$ for all 15 neighbors by up to **$4\times$ linearly ($16\times$ quadratically in Hessian/attention curvature)**.
   - **Unlock #4 — Exact `FWHT` Tube-Contraction Law:** Mean-Centered `FWHT` spreads block energy uniformly across all 16 elements, directly contracting $\Phi_{16}(Hx)$ and shrinking the local Wilkinson tube radius — giving a sharp, hardware-verifiable prediction for Blackwell `sm_120` `ncu`/SASS profiling.

5. **Attention Softmax Sharpness & `SwiGLU` Gate-Sign Cliffs ($q^\top(k_1 - k_2) = 0$ & $w^\top x = 0$):**
   - High-temperature sharp retrieval heads (needle-in-a-haystack, lemma lookup) amplify tiny pre-softmax rank flips into `99%` attention-mass swaps, while `SwiGLU` gates flip sign across $w^\top x = 0$.

6. **Sleep-Phase Spectral Consolidation as Geometric Tube-Widening:**
   - Catastrophic forgetting in continual learning happens when gradient updates $\Delta W$ push old-task activations across old decision boundaries $\Sigma_{\mathrm{old}}$.
   - **S-NREM/REM + unihemispheric split-weight spectral smoothing** suppresses singular spikes $\sigma_1/\sigma_k$, widening $\operatorname{dist}(z_{\mathrm{old}}, \Sigma_{\mathrm{old}}) / \|\delta z\|$ so new tasks don't push old reasoning trajectories into the flip tube.

### 2. Where the Naive Analogy Breaks (Adversarial Self-Audit)
To preserve exact operator discipline rather than vocabulary smuggling, we explicitly test **two places where quantization diverges from binary64**:
- **Incoherent Cancellation vs Coherent Outliers:** Unlike worst-case binary64 cancellation, unbiased rounding across $d = 4096$ incoherent coordinates cancels by Johnson–Lindenstrauss down to $O(\sqrt{d}\,\varepsilon)$ — **except** when coherent outliers destroy concentration (which is precisely *why* Mean-Centered `FWHT` is the exact operator that restores concentration).
- **Upstream Drift Blindspot:** If an early-layer MoE router or attention head already flipped on layer 4, the hidden state arriving at layer 32 can look "confident" (large $z_{(1)} - z_{(2)}$) on the *wrong* token. That directly motivates testing **upstream Router/Layer TubeGuards** vs **output-head-only `TubeGuard`** head-to-head.

---

## Part III — Deepening Analysis, Cross-Vector Convergence Matrix & Preregistered Experimentation Plan

### 1. The Electrical-Grid ↔ Neural-Network Exact Operator Map (No Smuggling)
| Physical / Electrical Grid Object | Neural Network / Quantization Object | Shared Bare Operator | Where Equivalence Is Exact | Where It Diverges (Must Test!) |
| :--- | :--- | :--- | :--- | :--- |
| DC Admittance Laplacian $B' = \sum w_e(e_u-e_v)(e_u-e_v)^\top$ ($w_e>0$) | Strictly well-damped Hessian $H_a = H + aI$ with $a > \rho_{\mathrm{tube}}$ | Convex PSD cone interior $\lambda_{\min} > \rho$ | Exact spectral invariance; zero sign flips | $a$ too large introduces bias in MSE/PPL |
| AC Power-Flow Jacobian $J$ / Kuramoto Hessian $H_{uv} = -B_{uv}\cos(\theta_u-\theta_v)$ | Calibration Hessian $H = X^\top X$ in GPTQ / OBQ / `PC-WSC` | Indefinite / near-singular symmetric Schur complement $S = D - B^\top A^{-1} B$ | Exact Cholesky (`dpotrf`) & `dsyevd` sign/inertia cliff | Calibration noise vs deterministic grid loading |
| Past-nose phantom NR convergence (`res=3.55e-15`, `0` real roots) | Confident hallucination after upstream MoE/attention flip | Small local residual despite wrong topological sheet | Residual / confidence ≠ correctness | Multi-layer composition vs single nonlinear solve |
| Anisotropic orbital covariance Mahalanobis quadratic $r^\top P^{-1} r$ | `NVFP4` block-16 outlier micro-block ($\Phi_{16} \in [1,4]$) | Scale ratio squaring local $\varepsilon_{\mathrm{eff}}$ | Quadratic conditioning blowup $\kappa^2$ | Block-wise dynamic exponent vs global binary64 exponent |
| Discrete 1 Hz trajectory sampling skipping interior minimum | Autoregressive greedy decoding skipping near-tie token branches | Discontinuous discrete choice across $\Delta = 0$ | Single cliff miss causes catastrophic failure | Stochastic temperature sampling vs deterministic argmax |
| Adaptive Fast-Float → Exact C11 Escalation (`ExactGuard`) | Adaptive Fast-FP4 → Exact-FP16 Escalation (`TubeGuard-LLM` / `Router-TubeGuard`) | Certified margin $|\Delta| > \rho \implies$ fast path; $|\Delta| \le \rho \implies$ exact path | Exact sufficiency theorem $\Delta > \rho \implies$ zero flips | Upstream drift before output head requires mid-network guards |

### 2. Falsifiable Hypotheses & Preregistered Kill Gates
1. **H1 (Exact Per-Layer `PC-WSC` Damping $a_\ell^*$):** Per-layer Wilkinson-tube damping $a_\ell^*(H_\ell, \varepsilon_b)$ outperforms both under-damped ($a=0, 0.01$) and fixed over-damped ($a=0.15$) baselines on `ahrazzle/Goedel-Prover-V3-PCWSC-DRQ-LoRA-SchmittTrigger-v3.2-mlabs` reconstruction MSE / held-out perplexity while maintaining `100%` positive Cholesky pivots (`0` factorization failures). **Kill gate:** Must beat fixed $a=0.01$ and $a=0.15$ on matched bit-width or report `PARTIAL`/`FALSIFIED`.
2. **H2 (`TubeGuard-LLM` Output Logit-Margin Escalation):** On held-out Lean/math tokens of `ahrazzle/Goedel-Prover-V3-PCWSC-DRQ-LoRA-SchmittTrigger-v3.2-mlabs` under low-bit quantization (`4-bit`/`3-bit`/`2-bit`/`NVFP4` block-16), logit margin $\Delta_{\mathrm{logit}} = z_{(1)} - z_{(2)}$ predicts argmax flips with AUROC `>= 0.85`, and escalating `<= 10%` of smallest-margin tokens recovers **`>= +25 pp` more flipped tokens** than matched random-10% escalation (and matches/beats entropy-10% at equal compute). **Kill gate:** Fails if AUROC `< 0.75` or recovery gain over random `< +25 pp`.
3. **H3 (MoE Router Top-$k$ Cliff & `Router-TubeGuard` on `Qwen4-35B-A3B`):** Under low-bit quantization, tokens inside $\Delta_{\mathrm{router}} < \rho_{\mathrm{router}}$ suffer measurable `O(1)` hidden-state L2 jump shocks (`>= 3×` median L2 error of router-invariant tokens); keeping the router exact + escalating `<5%` boundary tokens reduces hidden-state MSE & output-logit divergence significantly vs matched random-5% escalation. **Kill gate:** Fails if router-flip shock ratio `< 1.5×` or `Router-TubeGuard` fails to beat random-5%.
4. **H4 (Blackwell `sm_120` `NVFP4` Block-16 Tube Contraction & `FWHT` Tax):** Mean-Centered `FWHT` measurably contracts empirical $\Phi_{16}(x)$ across `Goedel-Prover-V3.2` & `Qwen4-35B-A3B` activations and weights, reducing block-16 `NVFP4` argmax flips; on scarce `sm_120` hardware (`ncu`/SASS), measure exact fused `FWHT + NVFP4` throughput/energy tax vs flip-rate reduction.
5. **H5 (Upstream Drift vs Output-Only Head-to-Head):** Explicitly measure the **false-confidence blindspot** (fraction of output-argmax flips whose quantized output margin $\tilde{\Delta}_{\mathrm{logit}}$ looks *large* because an upstream MoE/attention cliff already shifted the hidden state), testing whether mid-network Router/Layer guards close that blindspot.
6. **H6 (Sleep-Phase Spectral Consolidation Margin Widening):** Compare pre- and post-sleep (`Goedel-Prover-V3.2` → `V3.3`) logit-margin distributions on retained vs newly learned Lean theorems to test directly whether sleep consolidation widens $\Delta_{\mathrm{logit}} / \|\delta z\|$ (geometrically ejecting retained proofs out of the flip tube).

---

## Part IV — Exact-Operator Formalisation, Rational Witnesses (`W1`–`W6`), and Structural Obstructions

The notes above state the unifying geometric picture. To keep the bridge between binary64 numerical cliffs and low-bit quantisation on exact-operator footing rather than analogy, every mechanism needs two things: a closed-form certificate verified in exact arithmetic ($\mathbb{Q}$, zero floating-point rounding), and an explicit map of where the equivalence breaks. All six rational witnesses and inequalities below are machine-verified in `studies/wilkinson-tubeguard-unification/verify_wilkinson_tubeguard.py`.

### 1. Exact Discriminant Geometry Across the Four Quantisation Loci

| Locus | Discriminant Hypersurface $\Sigma$ | Exact Distance to $\Sigma$ | Sharp Certificate / Ejection Law | Structural Status |
| :--- | :--- | :--- | :--- | :--- |
| **Calibration Hessian (`PC-WSC` / Cholesky)** | $\Sigma_{\mathrm{PSD}} = \bigcup_k \{\det H_{1:k,1:k} = 0\}$ | $\operatorname{dist}_2(H, \Sigma_{\mathrm{PSD}}) = \lambda_{\min}(H)$ | $a > a_c := \max(0, \varepsilon_H \lambda_1 - \lambda_{\min})$; every Schur pivot obeys $s_k(a) \ge s_k(0) + a$ | **Exact** (curved determinantal boundary) |
| **MoE Top-$k$ Router Gate** | $\Sigma_{\mathrm{route}} = \{g : g_{(k)} = g_{(k+1)}\}$ (sub-arrangement of braid $\mathcal{A}_{E-1}$) | $\operatorname{dist}_\infty = \Delta_{\mathrm{router}}/2$, $\operatorname{dist}_2 = \Delta_{\mathrm{router}}/\sqrt{2}$ | $\Delta_{\mathrm{router}} > \max_{i\in S_k,\, j\notin S_k}(\delta g_j - \delta g_i)$ (tightest); $\Delta_{\mathrm{router}} > 2\|\delta g\|_\infty$ (sharp symmetric) | **Exact** (flat hyperplane arrangement) |
| **Autoregressive Output Logit Head** | $\Sigma_{\mathrm{argmax}} = \{z : z_{(1)} = z_{(2)}\}$ | $\operatorname{dist}_\infty = \Delta_{\mathrm{logit}}/2$, $\operatorname{dist}_2 = \Delta_{\mathrm{logit}}/\sqrt{2}$ | Order-statistic 1-Lipschitz bound (not spectral Weyl): $\Delta_{\mathrm{logit}} > \rho_{\mathrm{quant}}$ (exact head-only iff $\delta h = 0$) | **Exact** locally; **incomplete** when $\delta h \neq 0$ |
| **Blackwell `NVFP4` Block-16 Microscaling** | E2M1 dead-zone $|x_i| < \|x\|_\infty / 24$ | Tube inflation $\Phi_{16}(x) = 4\|x\|_\infty / \|x\|_2 \in [1, 4]$ | Relative MSE $\le \Phi_{16}(x)^2 / 36$ ($16\times$ spike vs flat); `MC-FWHT` lowers scale iff $4|\bar{x}| > \|H_{16} x_c\|_\infty$ | **Exact** (orthogonal uncertainty; no universal flattener) |

### 2. Closed-Form Theorems and Exact Rational Witnesses ($\mathbb{Q}$)

1. **Schur Monotonicity and Calibration Cliff Ejection (`W1`, `W2`, `W3`):**
   Adding $aI$ ($a > 0$) to a symmetric positive semidefinite Hessian $H$ raises every intermediate Schur complement pivot by at least $a$: $s_k(H + aI) \ge s_k(H) + a$. On the rank-1 singular witness `W1` ($H = \begin{pmatrix}1 & 1\\ 1 & 1\end{pmatrix}$), an adversary $\Delta H = \operatorname{diag}(0, -1/100)$ flips the second pivot negative ($s_2 = -1/100 < 0$), whereas $a = 1/100$ ejects $H + aI$ cleanly to $s_2 = 1/101 > 0$.
   - *Scalar bias-variance optimum and over-damping witness (`W2`):* Minimising the isotropic proxy $J(a) = (a^2 + \varepsilon_b^2)/(\lambda + a)^2$ at $\lambda = 1$ gives $a^* = \varepsilon_b^2 / \lambda$. At $\varepsilon_b^2 = 1/100$, $J(a^*) = 1/101$ whereas heuristic $a = 3/20$ yields $J(3/20) = 13/529$ (suboptimality ratio $1313/529 \approx 2.482\times$). At higher precision ($\varepsilon_b^2 = 10^{-4}$), $J(a^*) = 1/10001$ vs $J(3/20) = 226/13225$ (suboptimality ratio $2260226/13225 \approx 170.91\times$, diverging as $O(2^{2b})$).
   - *Under-damping sign-flip witness (`W3`):* For $H = \operatorname{diag}(1, 0)$ ($\bar{\lambda} = 1/2$, heuristic $a = 0.15\bar{\lambda} = 3/40$) and relative Hessian perturbation $\varepsilon_H = 1/10$, $\Delta H = \operatorname{diag}(0, -1/10)$ breaks positive definiteness ($H + aI + \Delta H = \operatorname{diag}(43/40, -1/40)$), whereas the exact tube floor $a_c = \max(0, \varepsilon_H \lambda_1 - \lambda_{\min}) = 1/10$ with margin $a = 11/100$ certifies $\lambda_{\min} \ge 1/100 > 0$.
   - *Minimax spectral dual on signal band $[\lambda_{\mathrm{sig}}, \lambda_1]$:* Balancing worst-case bias at $\lambda_1$ against variance amplification at $\lambda_{\mathrm{sig}}$ gives the closed-form quadratic root
     $$a_{\mathrm{mm}}^* = \frac{-(1-\varepsilon_b^2)(\lambda_1+\lambda_{\mathrm{sig}}) + \sqrt{(1-\varepsilon_b^2)^2(\lambda_1+\lambda_{\mathrm{sig}})^2 + 16\varepsilon_b^2 \lambda_1 \lambda_{\mathrm{sig}}}}{4}.$$

2. **MoE Braid Chambers and Softmax Jump Modulation:**
   Top-$k$ expert routing partitions $\mathbb{R}^E$ by the hyperplanes $\{g_i = g_j\}$ into chambers of the type-$A$ braid arrangement $\mathcal{A}_{E-1}$. Across a boundary where expert $e_{\mathrm{in}}$ replaces $e_{\mathrm{out}}$ at tie value $b$, the output jumps discontinuously by
   $$\|\tilde{y} - y\|_2 = p_{(k)}\,\|f_{e_{\mathrm{in}}}(h) - f_{e_{\mathrm{out}}}(h)\|_2,$$
   contrasting with the smooth in-chamber perturbation bound $\frac{k}{2} F \|\delta g\|_\infty + \bar{L}\|\delta h\|_2$. Softmax does **not** erase this discontinuity; post-top-$k$ renormalisation (`norm_topk_prob=True`) amplifies the jump relative to pre-top-$k$ softmax by $Z_{\mathrm{all}} / (C + e^b) \ge 1$, while peaked gating ($p_{(k)} \ll 1$) shrinks the jump into an $O(p_{(k)})$ ripple and flat gating ($p_{(k)} \approx 1/k$) realises a full $\Theta(1)$ shock.

3. **Autoregressive Survival Crossover:**
   Under an absorbing first-flip model over an $L$-token proof trajectory, exact reference survival $P_{\mathrm{survive}}(L) = \prod_{t=1}^L (1 - p_{\mathrm{flip}, t}) \in [e^{-pL/(1-p)}, e^{-pL}]$ has a sharp finite-size crossover at $p_c \asymp 1/L$ (not a thermodynamic phase transition): preserving $99\%$ exact trajectory fidelity at $L = 512$ requires $p_{\mathrm{flip}} \le 1.96 \times 10^{-5}$.

4. **`NVFP4` Block-16 Microscaling, Hadamard Uncertainty, and Mean-Centered `FWHT` (`W4`, `W5`):**
   - *Dead-zone annihilation (`W4`):* In FP4 E2M1 ($\{\pm 0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$ with block scale $s = \|x\|_\infty/6$), any coordinate with $|x_i| < \|x\|_\infty / 24$ rounds to $0$. On $x = e_1 + \frac{1}{100}\sum_{i=2}^{16} e_i$, all 15 tail coordinates are zeroed ($\mathrm{MSE} = 15/10^4$, relative MSE $15/10015$).
   - *Hadamard uncertainty (no universal flattener):* The normalised Sylvester matrix $H_{16}$ ($H_{16}^\top H_{16} = I_{16}$) is an involution mapping spikes to flats and flats to spikes: $\Phi_{16}(e_1) = 4 \leftrightarrow \Phi_{16}(H_{16} e_1) = 1$, and $\Phi_{16}(\mathbf{1}) = 1 \leftrightarrow \Phi_{16}(H_{16}\mathbf{1}) = 4$. The 4-bit bent function $f(u) = (-1)^{u_0 u_1 \oplus u_2 u_3}$ attains the exact flat-flat minimum $\Phi_{16}(x) = \Phi_{16}(H_{16} x) = 1$ (so $\Phi_{16}(x)\,\Phi_{16}(H_{16} x) \ge 1$ is sharp in both directions). Because every fixed $U \in O(16)$ satisfies $\Phi_{16}(U(U^\top e_1)) = 4$, no fixed orthogonal transform bounds $\Phi_{16}(Ux) < 4$ uniformly across $\mathbb{R}^{16}$.
   - *Exact `MC-FWHT` criterion (`W5`):* Writing $x = \bar{x}\mathbf{1}_{16} + x_c$ with $\mathbf{1}_{16}^\top x_c = 0$, un-centered `FWHT` concentrates the entire block mean into Walsh coordinate 0 as $4\bar{x}$. Mean-centered `FWHT` strictly shrinks the block E2M1 scale **if and only if** $4|\bar{x}| > \|H_{16} x_c\|_\infty$. On witness `W5` ($x = \mathbf{1}_{16} + \frac{1}{8}(e_1 - e_2)$), un-centered `FWHT` suffers DC peak $d = 4$ and wipes out all AC signal ($\mathrm{MSE} = 1/32$, $\Phi_{16} \approx 3.995$), whereas mean-centered `FWHT` sets $s_c = 1/96$ and reconstructs the entire AC signal with **exact zero error** ($\mathrm{MSE} = 0$, $\Phi_{16} = \sqrt{2}$; under real E4M3FN scale rounding, $384\times$ lower MSE). Conversely, on zero-mean AC blocks ($4|\bar{x}| \le \|H_{16} x_c\|_\infty$), centering cannot shrink the scale at all.

5. **Where the Naive Analogy Breaks — Two Provable Obstructions (`W6`):**
   - *Worst-case $\sqrt{d}$ vacuity vs coherent rounding:* Entrywise worst-case margins scale as $\|h\|_1 / \|h\|_2 \in [1, \sqrt{d}]$ ($45.25\times$ at $d = 2048$), escalating $98.9\%$ of tokens under typical exponential logit gaps unless calibrated empirically by RMS noise. Yet deterministic round-to-nearest can also align coherently with activations ($O(d\varepsilon)$ drift), so incoherent cancellation is an empirical noise-model check, not an unconditional theorem.
   - *Upstream-drift false-safe impossibility (`W6`):* Any guard inspecting only output-head observables $(\tilde{z}, \widetilde{W}_{\mathrm{head}}, \|\tilde{h}\|)$ is provably blind to early-layer drift that sends $\tilde{h}$ cleanly into the opposite high-margin chamber. On `W6` ($W_{\mathrm{head}} = (1, -1)^\top$, $\Delta W = 0$, $h = 1 \to \tilde{h} = -1$), argmax flips $1 \to 2$ while the output margin is $\tilde{\Delta}_{\mathrm{logit}} = 2$ and local head error is $\rho_{\mathrm{head}} = 0$ — mathematically indistinguishable from a clean input $h = -1$.

### 3. Fourteen-Row Exact-vs-Broken Operator Ledger

| # | Mechanism | Status | Sharp Condition / Obstruction |
| :--- | :--- | :--- | :--- |
| 1 | Cholesky / `PC-WSC` Schur monotonicity | **Exact** | $s_k(H + aI) \ge s_k(H) + a$; prevents $a=0$ breakdown |
| 2 | Exact worst-case isotropic $a_\ell^*$ vs real anisotropic hMSE | **Diverges** | Minimises Frobenius error; over-damps real anisotropic Hessians (confirmed live in Study 1A) |
| 3 | MoE top-$k$ braid chamber boundary | **Exact** | $\operatorname{dist}_\infty(g, \Sigma_{\mathrm{route}}) = \Delta_{\mathrm{router}} / 2$ |
| 4 | Softmax removal of MoE discontinuity | **False** | Exact crossing jump $p_{(k)}\|f_{e_{\mathrm{in}}}-f_{e_{\mathrm{out}}}\|_2 > 0$; amplified by `norm_topk_prob=True` |
| 5 | Every MoE router flip is an $O(1)$ shock | **Conditional** | Scales with $p_{(k)}$; peaked gating produces $O(p_{(k)})$ ripples, flat gating produces $\Theta(1)$ shocks |
| 6 | Logit-margin argmax invariance (head-only) | **Exact** | Order-statistic 1-Lipschitz; $\Delta_{\mathrm{logit}} > 2\|\delta z\|_\infty \implies$ invariant iff $\delta h = 0$ |
| 7 | Output-head `TubeGuard` certifying full-model fidelity | **Impossible** | Witness `W6`: early drift flips chambers with large $\tilde{\Delta}_{\mathrm{logit}}$ and $\rho_{\mathrm{head}}=0$ |
| 8 | Tier-1 FP16 `lm_head` fixing all caught flips | **Partial** | Fixes only head-local flips (~32–41% live); upstream hidden drift requires Tier-2 escalation |
| 9 | Autoregressive survival $(1 - p_{\mathrm{flip}})^L$ | **Exact (lower bound)** | Finite-size crossover at $p_c \asymp 1/L$; strict lower bound on proof success |
| 10 | `NVFP4` block-16 peak inflation $\Phi_{16} \in [1, 4]$ | **Exact** | Worst-case $16\times$ relative MSE penalty; dead-zone $|x_i| < \|x\|_\infty / 24$ |
| 11 | Fixed `FWHT-16` as universal flattener | **False** | Involution swaps spikes and flats; $\sup_{x\ne 0}\Phi_{16}(Ux) = 4$ for every fixed $U \in O(16)$ |
| 12 | Un-centered `FWHT-16` helping high-DC blocks | **False** | Re-spikes DC into Walsh index 0 ($4|\bar{x}|$), worsening MSE and flips (confirmed live in Study 1A) |
| 13 | `MC-FWHT` strictly lowering block scale | **Exact iff** | Holds iff $4|\bar{x}| > \|H_{16} x_c\|_\infty$; DC side-channel needs accurate storage or bias folding |
| 14 | Worst-case $\ell_1$ margin radius for token escalation | **Vacuous** | $\|h\|_1/\|h\|_2$ hits $\sqrt{d}$; operational `TubeGuard` requires empirical RMS calibration |

---

## Part V — Live Off-Host GPU Empirical Audit and Honest Verdicts

To test every claim above without post-hoc threshold gaming, we pre-registered five hypotheses (`H1`–`H5`) with matched nulls, Holm-Bonferroni family-wise error control ($\alpha = 0.05$), and strict **inference-observable** token selection (every `TubeGuard` and `Router-TubeGuard` policy scores tokens strictly from the quantised forward pass, never peeking at BF16 reference logits). Both runs executed on dedicated NVIDIA A100-SXM4-80GB and H200-141GB GPUs with 10 Hz NVML board-power integration on held-out Lean 4 proof tokens (`8,192` tokens across 16 chunks of length 512).

### 1. Study 1A — `ahrazzle/Goedel-Prover-V3-PCWSC-DRQ-LoRA-SchmittTrigger-v3.2-mlabs` (2.125 bpw) and `PrincetonPLI/Goedel-Prover-V3` (8B, 64 Layers)

Hardware: NVIDIA A100-SXM4-80GB (`353.2 s` wall time; NVML `155.056 W` avg / `379.916 W` peak; `15.1995 Wh` run; `0.017349 J/tok` / `57.6393 tok/J` across `3,153,920` tokens processed; board-level NVML excludes host CPU, DRAM, NIC, storage, and datacenter PUE).

#### Test A1 — Calibration Hessian Cliff and Per-Layer Damping (`H1`)
Across all 64 `in_proj_qkv` calibration Hessians (32×512 = 16,384 held-out Lean 4 tokens), raw condition numbers spanned median $\kappa = 3.53 \times 10^5$ up to $\kappa_{\max} = 8.12 \times 10^{20}$ on Layer 0.
- **Exact Cholesky cliff confirmed:** At $a = 0$, Layer 0 directly failed **both** FP64 and FP32 Cholesky (`1/64` hard breakdown requiring fallback jitter).
- **Honest falsification on global mean hMSE (`H1: FALSIFIED on mean hMSE; SUPPORTED on cliff mechanism`):** Auditing 16 stratified layers under 3-bit LDL quantisation gave:

| Damping Policy | Direct Cholesky Failures (`a=0` cliff) | Mean Hessian-Weighted MSE (16 layers) | Layer 0 Cliff hMSE ($\kappa = 8.12\times 10^{20}$) | Layer 4 Frob MSE vs hMSE |
| :--- | :---: | :---: | :---: | :---: |
| `a = 0.00` | **1 / 16** (Layer 0 crash) | `2.7965e-06` | `1.4900e-06` *(with fallback jitter)* | `5.867e-5` / `1.581e-7` |
| **`a = 0.01` (winner)** | 0 / 16 | **`2.7723e-06`** | **`1.4900e-06`** | `3.884e-5` / **`1.517e-7`** |
| `a = 0.15` (fixed) | 0 / 16 | `3.0545e-06` | `1.9007e-06` | `2.490e-5` / `2.125e-7` |
| `a_ell*` (isotropic tube) | 0 / 16 | `3.1509e-06` (`+3.16%` higher/worse vs `0.15`, Holm $p = 0.080$) | `1.6699e-06` (`-12.1%` lower/better vs `0.15`) | **`2.280e-5`** / `2.692e-7` |
| `a_ell*` 5-seed permuted null | 0 / 16 | `3.2350e-06` (`a*` vs perm `+2.60%`, Holm $p = 0.199$) | `1.9884e-06` | — |

The mechanism behind the failure is completely transparent in the Layer 4 column: the closed-form isotropic formula $a_\ell^*$ (median `0.274`, range `0.082–0.484`) cuts raw Frobenius weight MSE by **41%** (`2.280e-5` vs `3.884e-5`), yet over-damps the anisotropic Hessian-weighted objective on well-conditioned layers. On the single true cliff layer (Layer 0), $a_0^* = 0.0824$ cleanly avoided breakdown and beat $a = 0.15$ by `12.1%`, but globally a light floor `a = 0.01` won 16/16 layers on hMSE. Anisotropy-aware spectral damping (not scalar worst-case $a^*$) is the right operator for real transformer Hessians.

#### Test A2 — `TubeGuard` Logit-Margin Escalation and Tier-1 vs Tier-2 Split (`H2`, `H5`)
On `8,192` held-out Lean 4 proof tokens (BF16 reference PPL = `2.8374`):

| Model / Quantisation Arm | Quant PPL | Flip Rate | Margin AUROC (95% DeLong CI) | Entropy AUROC | `TG-10%` Flip Recall | `TG-10% − Rand-10%` (Holm $p$) | `TG-10% − Ent-10%` | Tier-1 Head-Only Fix of Caught (`10%`) | `H5` False-Safe Flips (`margin >= med`) | 64-Tok Survival (`Base → TG-10%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Live `Goedel-Prover-V3.2` (2.125 bpw)** | **2.8223** | 7.61% (623) | **0.9214** `[0.9137, 0.9292]` | 0.8597 | **58.11%** | **`+48.03 pp`** ($1.21\times 10^{-65}$) | **`+21.03 pp`** ($4.13\times 10^{-14}$) | 31.8% (60.0% @ 1%) | 3 / 623 (0.48%) | `0.63% → 12.59%` (**19.9×**) |
| `NVFP4` Naive (E2M1 blk-16) | 2.8711 | 5.65% (463) | **0.9414** `[0.9345, 0.9483]` | 0.8562 | **68.47%** | **`+58.31 pp`** ($3.40\times 10^{-63}$) | **`+33.05 pp`** ($1.60\times 10^{-24}$) | 38.8% | 2 / 463 (0.43%) | `2.42% → 31.64%` (**13.1×**) |
| `NVFP4` Un-centered `FWHT-16` | 2.9019 | 5.97% (489) | **0.9434** `[0.9368, 0.9500]` | 0.8698 | **66.87%** | **`+56.65 pp`** ($5.08\times 10^{-69}$ raw) | **`+28.43 pp`** ($3.40\times 10^{-19}$) | 31.8% | 0 / 489 (0.00%) | `1.95% → 27.85%` (**14.3×**) |
| `NVFP4` Mean-Centered `FWHT-16` | 2.8987 | 5.66% (464) | **0.9459** `[0.9393, 0.9525]` | 0.8694 | **70.69%** | **`+59.83 pp`** ($4.35\times 10^{-74}$) | **`+30.82 pp`** ($2.22\times 10^{-21}$) | 31.4% | 1 / 464 (0.22%) | `2.40% → 34.25%` (**14.3×**) |

- **`H2` Verdict: `SUPPORTED` with large margin.** Every arm clears the `+25 pp` kill gate by `1.9×–2.4×` at 10% budget (and live `Goedel-Prover-V3.2` already clears `+26.20 pp` at just 5% budget, $p = 1.75\times 10^{-32}$). Margin beats entropy by `+21.0 pp` to `+33.1 pp` at equal compute (`0` extra forward passes to score). At 20% budget, live `Goedel-Prover-V3.2` recovers `84.27%` of flips (`98.80%` argmax match).
- **Tier-1 vs Tier-2 Split:** Recomputing only the FP16 `lm_head` on caught tokens repairs `31.8%` of flips at 10% budget (`60.0%` at 1% budget) on live `Goedel-Prover-V3.2`. The remaining `~68%` reflect upstream hidden-state drift that requires Tier-2 full-precision escalation.
- **`H5` Dense-8B Footprint:** Flip rate drops monotonically across quantised logit-margin deciles (`45.66%` in Decile 0 `[0, 0.375]`, `24.25%` in Decile 1 `[0.375, 1.0]`, down to `0/2,460 = 0.00%` for `margin > 5.625`). Still, `3/623` flips (`0.48%`, Wilson 95% CI `[0.16%, 1.41%]`) occur above the median margin — confirming the upstream-drift blindspot is nonzero even in a dense 8B model.

#### Test A3 — `NVFP4` Block-16 $\Phi_{16}$ and Mean-Centered `FWHT` (`H4`)
- **Weight-level compression (`SUPPORTED`):** Across all 64 layers (`3,637,248` blocks total across deciles; `~363.7k` per decile), raw $\Phi_{16} = 2.1531$ drops to `2.1031` (un-centered `FWHT`) and **`2.0764`** (mean-centered `FWHT`); dead-zone flushing drops `7.22% → 6.74% → 6.26%`. Mean weight MSE drops from `1.799e-6` (naive) to **`1.687e-6`** (`-6.23%`) under `MC-FWHT`, whereas **un-centered `FWHT` worsens MSE to `1.829e-6` (`+1.67%`)** — directly confirming the Walsh-DC re-spike obstruction (`dc_walsh_dominance_frac = 6.31%`). In the top `|μ_b|` decile (Decile 9, `363,766` blocks), `MC-FWHT` cuts MSE by **`23.2%`** vs un-centered (`1.890e-6` vs `2.462e-6`) and **`20.6%`** vs naive (`2.379e-6`).
- **End-to-end weight-only PPL (`FALSIFIED` against naive `NVFP4`, `SUPPORTED` against un-centered `FWHT` -> Overall `H4: PARTIAL`):** Un-centered `FWHT` degrades both PPL (`2.8711 → 2.9019`) and flips (`5.65% → 5.97%`); `MC-FWHT` recovers the flip penalty back to `5.66%` and lifts `TubeGuard` AUROC to `0.9459`, yet weight-only PPL remains slightly above naive (`2.8987` vs `2.8711`) because E4M3FN scale quantisation on un-rotated dense activations adds residual variance when activations are not co-rotated and raw weight blocks already sit near $\Phi_{16} \approx 2.15$.

### 2. Study 1B — `Qwen/Qwen4-35B-A3B` MoE Router Top-$k$ Wilkinson Cliff Audit (`H3`, `H5`)

Hardware: NVIDIA H200-141GB (`617.4 s` wall time; peak VRAM `70.57 GiB` via `experts_implementation="eager"`; NVML `127.873 W` avg / `207.273 W` peak; `21.9285 Wh` run; `0.507187 J/tok` / `1.9717 tok/J` across `155,648` tokens; board-level NVML excludes host CPU, DRAM, NIC, storage, and datacenter PUE). Architecture audited: 40 MoE layers (`30` GDN + `10` QSA), `256` experts per layer (`10,240` experts total), `top_k = 8`, `norm_topk_prob = True`, `41.94 MB` total FP16 router gates (`0.06%` of 70 GB BF16 weights), evaluated across `8,192` held-out Lean 4 tokens (`327,680` MoE routing events; BF16 reference PPL = `2.8809`).

| Quantisation Arm (`Qwen/Qwen4-35B-A3B`) | Router Flip Rate (`GDN` / `QSA`) | Mean Jaccard | Router Margin AUROC (`95% CI`) vs Entropy | Norm-Stratified L2 Jump (Pooled / `3+` Swaps / 9 Strata) | Quant PPL (Ref `2.8809`) | Output Match (`TG-10%` vs `Ent-10%`) | `H5` False-Safe (`margin >= med`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nvfp4_naive` (all quant) | 70.19% (`69.7` / `71.6`) | 0.7888 | `0.6810` `[0.679, 0.683]` vs `0.4981` | **`1.76×`** / **`3.01×`** (9/9 `>1`, Holm $p=0.0025$) | 2.9224 | 93.18% (`66.0%` vs `41.7%`) | 0.00% |
| `nvfp4_naive` (`router_fp16`) | **54.88%** (`-15.3 pp`) | 0.8436 | `0.6636` vs `0.4611` | **`2.02×`** / **`3.73×`** (9/9 `>1`, $p=5.0\times 10^{-4}$) | 2.9198 | 94.19% (`66.2%` vs `41.4%`) | 0.42% |
| **`nvfp4_mcfwht` (all quant)** | 68.49% (`68.1` / `69.6`) | 0.7948 | `0.6807` `[0.679, 0.683]` vs `0.4946` | **`1.82×`** / **`3.14×`** (9/9 `>1`, Holm $p=0.0025$) | **2.8842** | 93.80% (`65.0%` vs `43.3%`) | 0.00% |
| **`nvfp4_mcfwht` (`router_fp16`)** | **54.54%** (`-14.0 pp`) | **0.8442** | `0.6651` vs `0.4597` | **`2.07×`** / **`3.90×`** (9/9 `>1`, $p=5.0\times 10^{-4}$) | **2.8858** | **94.23%** (`70.0%` vs `42.1%`) | 0.00% |
| `int4_g64` (all quant) | 76.96% (`76.7` / `77.8`) | 0.7541 | `0.6769` `[0.675, 0.679]` vs `0.5016` | **`1.70×`** / **`2.62×`** (9/9 `>1`, Holm $p=0.0025$) | 2.9436 | 92.72% (`60.4%` vs `40.6%`) | 0.17% |
| `int4_g64` (`router_fp16`) | **58.28%** (`-18.7 pp`) | 0.8299 | `0.6584` vs `0.4601` | **`1.96×`** / **`3.39×`** (9/9 `>1`, $p=5.0\times 10^{-4}$) | **2.9016** | 93.66% (`66.9%` vs `43.6%`) | 0.19% |
| `int3_g64` (all quant) | 95.20% (`95.1` / `95.5`) | 0.5813 | `0.6697` `[0.665, 0.674]` vs `0.5171` | **`1.42×`** / **`1.67×`** (9/9 `>1`, Holm $p=0.0025$) | 3.2010 | 87.76% (`42.8%` vs `35.7%`) | **1.30%** |
| `int3_g64` (`router_fp16`) | **76.86%** (`-18.3 pp`) | 0.7318 | `0.6270` vs `0.4476` | **`1.70×`** / **`2.23×`** (9/9 `>1`, $p=5.0\times 10^{-4}$) | **3.1440** | 89.04% (`46.4%` vs `35.0%`) | **1.34%** |

Four empirical lessons stand out from the 35B MoE audit:

1. **Graded L2 jump shocks are real and survive strict stratification (`H3` jump gate: `SUPPORTED`).** Across all 8 arms and **every single one of the `9/9` layer-bucket × input-norm terciles** (`2,000`-permutation stratified Holm $p = 0.0025$), router-flipped tokens incur higher relative MLP L2 error than router-invariant tokens (`1.70×–2.07×` pooled across all 4-bit and FP16-router arms, clearing the `>= 1.5×` gate). Error scales monotonically with the number of swapped experts: on `nvfp4_mcfwht_router_fp16`, median relative L2 rises `0.1760` (`0` swaps) → `0.3326` (`1` swap) → `0.4567` (`2` swaps) → `0.6865` (`3+` swaps, **`3.90×`**).
2. **Keeping all 40 routers in FP16 (`41.94 MB`) dominates sparse 5% local router escalation (`H3` local 5% `Router-TubeGuard`: `PARTIAL / STRUCTURALLY CAPPED`).** Storing all 40 gates in FP16 (`0.06%` of weights) immediately cuts routing flips by `14.0–18.7 pp` across all four schemes and cuts INT4/INT3 PPL by `0.042–0.057`. Yet **`54.5%–76.9%` of top-8 routing events still flip even with 100% exact FP16 routers** — proving that **75.7%–80.7% of MoE router churn originates in upstream hidden-state drift $\delta h$**, not local gate quantisation. That directly explains why router-margin AUROC plateaus at `0.66–0.68` (beating near-chance router entropy `0.45–0.52` by `+16–20 pp`, yet below our `0.80` gate) and why live causal 5% local gate recomputation yields only marginal flip drops (`nvfp4_naive`: `70.19% → 69.32%` vs 3-seed `Rand-5%` `69.57%` and `Ent-5%` `69.50%`, offline McNemar Holm $p = 5.13\times 10^{-45}$; `int3_g64`: `95.20% → 94.47%` vs `Rand-5%` `94.52%`, Holm $p = 0.0186$). In high-churn 256-expert top-8 MoEs, the right engineering primitive is **always keeping the `0.06%` router weights in FP16**, paired with output-head `TubeGuard` (which again achieves AUROC `0.902–0.945` and `TG-10% = 60.4%–70.0%` across every 35B MoE arm).
3. **`NVFP4` Mean-Centered `FWHT` erases `92%` of the BF16→NVFP4 PPL loss on 35B MoE (`H4` cross-architecture win!).** Whereas dense 8B `Goedel-Prover-V3` showed a modest weight-only PPL trade-off under `MC-FWHT`, on the `10,240` sparse MoE experts of `Qwen/Qwen4-35B-A3B`, `nvfp4_mcfwht_all` drops PPL from `2.9224` (`nvfp4_naive_all`) straight down to **`2.8842`** — within `+0.0033` of exact BF16 (`2.8809`), cutting `92.0%` of the quantisation PPL gap while also reducing router flips (`70.19% → 68.49%`) and output flips (`6.82% → 6.20%`).
4. **Peakedness modulation and `H5` false-safe scaling.** At 4-bit precision, despite `55%–70%` top-8 routing churn, peaked gating keeps output-head `H5` false-safe rates low (`0.00%–0.42%`) and PPL within `+0.003–0.04` of BF16 — directly confirming the peakedness modulation bound in Part IV. Once precision drops to 3-bit (`int3_g64`), routing churn saturates (`76.9%–95.2%`, Jaccard `0.58–0.73`) and **`H5` false-safe flips triple to `1.30%–1.34%`** (`95% CI [0.76%, 2.32%]`), `2.8×` above dense 8B `Goedel-Prover-V3.2` (`0.48%`).

---

## Part VI — Inference-Time `TubeGuard` and Blackwell `sm_120` Kernel Specification

1. **Zero-Overhead Output `TubeGuard`:** Because every low-bit decode step already materialises output logits $\tilde{z}$, a fused warp-level top-2 reduction computes $\tilde{\Delta}_{\mathrm{logit}} = \tilde{z}_{(1)} - \tilde{z}_{(2)}$ in `< 8 µs` (`0` extra HBM passes). Calibrating $\hat{\rho}_b$ as the empirical quantile matching a `5–10%` escalation budget avoids worst-case $\sqrt{d}$ vacuity while recovering `58–71%` of argmax flips.
2. **MoE Router Guard (`41.94 MB` Static Budget):** On `Qwen/Qwen4-35B-A3B`, all 40 FP16 router gates occupy `41.94 MB` (`0.06%` of the 70 GB BF16 weights). Keeping router weights in FP16 eliminates weight-side gate perturbation entirely; for residual upstream-drift flips inside $\tilde{\Delta}_{\mathrm{router}} < \hat{\rho}_{\mathrm{router}}$, `Router-TubeGuard` targets only the `< 5%` boundary routing events.
3. **Blackwell `sm_120` Fused Register-Only `MC-FWHT` + `NVFP4` Kernel:** `studies/wilkinson-tubeguard-unification/brev_sm120_bench/nvfp4_mcfwht_sm120.cu` implements a 16-lane sub-warp register-only pipeline (4 `__shfl_xor_sync` butterflies for $\bar{x}$, signed centering `float c = val - mean`, 4-stage Sylvester `FWHT-16`, sub-warp `amax` + E4M3 scale, and native `cvt.rn.satfinite.e2m1x2.f32` PTX packing with zero shared-memory traffic), paired with an exact pure-Python CPU golden reference (`golden_cpu_ref.py`) and `cuobjdump`/`ncu` benchmark runner (`run_brev_sm120_bench.sh`).
