# Exact Affine-Channel Bias Factorisation Under Multi-Frequency RoPE

Low-bit quantisation of key projections with large additive biases fails for an elementary algebraic reason before any training-distribution nuance enters the picture: folding an outlier bias vector $b_k$ into the same symmetric channel scale as the weight row $W_k$ inflates the quantisation step by the bias-to-weight dynamic-range ratio $\kappa$, drives the squared step ceiling up by $\kappa^2$, and collapses every weight entry to zero once $\kappa \ge 2 q_{\max}$. Because Rotary Position Embedding (RoPE) is strictly linear on every 2D frequency plane, the affine key map splits without approximation into
$$
R_t(W_k h_t + b_k) = R_t(W_k h_t) + R_t(b_k),
$$
so pinning $b_k$ outside the low-bit weight grid eliminates both scale-sharing collapse and rotated bias drift at an exact storage cost of $b_{\text{bits}} / d_{\text{in}}$ bits per weight — independent of the output dimension $d_{\text{out}}$ (for example, $1/224 \approx 0.00446\text{ bpw}$ at $d_{\text{in}} = 3584$, $b_{\text{bits}} = 16$, and $1/320 = 0.003125\text{ bpw}$ at $d_{\text{in}} = 5120$).

This study packages a standalone, three-language exact verification artefact — pure-`Init` Lean 4.36.0 (`AffineBiasCert.lean`), exact-integer Python (`verify_affine_bias.py`), and strict C11 (`affine_bias_cert.c`) — that certifies the underlying algebra, sharp error bounds, boundary counterexamples, folded-versus-pinned quantisation sweep, storage-overhead law, and an isolated IEEE-754 `binary64` cancellation control, all agreeing byte-for-byte on [certificate.json](certificate.json).

## Exact Algebraic Structure and Boundary Corrections

Working over exact integers with scaled Pythagorean rotations $(c, s)$ satisfying $c^2 + s^2 = D^2$ (including the exact Cayley parameterisation $(u^2 - v^2, 2uv, u^2 + v^2)$) avoids every transcendental approximation and exposes four structural facts that informal analyses routinely blur:

1. **Block-diagonal affine factorisation and relative-position logit split.** Across an arbitrary list of $m$ frequency planes with common scale $D^2$, `blockRot` distributes over vector addition and subtraction, preserves squared norm up to the exact factor $D^2$, and turns the rotated attention inner product into two equivalent relative-angle forms:
   $$
   \langle R(\theta_q) q,\, R(\theta_k)(W h + b) \rangle
   = \langle R(\theta_q) q,\, R(\theta_k) W h \rangle + \langle R(\theta_q) q,\, R(\theta_k) b \rangle
   = \langle q,\, R(\theta_k - \theta_q)(W h + b) \rangle.
   $$
   At identical positions ($\theta_q = \theta_k$), the rotation cancels exactly to $D^2 \langle q, W h + b \rangle$.

2. **Sharp Cauchy-Schwarz bound and its rotated extremiser.** Any unpinned bias perturbation $\Delta b = b - \hat{b}$ shifts the attention logit by $\Delta \ell_b = \langle R(\theta_q) q,\, R(\theta_k) \Delta b \rangle$, bounded universally by
   $$
   \Delta \ell_b^2 \le D^4 \|q\|^2 \|\Delta b\|^2.
   $$
   Crucially, aligning $\Delta b$ with the unrotated query $t \cdot q$ does **not** achieve equality when $\theta_q \neq \theta_k$. Equality holds specifically on the rotated extremiser $\Delta b^\star = t \cdot R(\theta_q - \theta_k) q$, which maps under $R(\theta_k)$ to a scalar multiple of $R(\theta_q) q$ and evaluates to the closed form $t D^4 \|q\|^2$.

3. **Guarded bias-drift floor versus destructive interference.** The total rotated key quantisation error splits as $e_{\text{tot}} = e_w + e_b$ with $e_w = R_t((W - \hat{W}) h)$ and $e_b = R_t(b - \hat{b})$, giving
   $$
   \|e_{\text{tot}}\|^2 = \|e_w\|^2 + 2 \langle e_w, e_b \rangle + \|e_b\|^2.
   $$
   An unguarded claim that unpinned bias error strictly inflates total error ($\|e_w + e_b\|^2 \ge \|e_w\|^2$) is false: when $\langle e_w, e_b \rangle < 0$, destructive interference can cancel part of the weight error (and for $e_b = -e_w$, cancels it identically to zero). The Lean formalisation therefore proves both sides cleanly: a sharp monotonicity theorem under the explicit alignment guard $\langle e_w, e_b \rangle \ge 0$ (and equivalently $2 \langle e_w, e_b \rangle + \|e_b\|^2 \ge 0$), alongside an explicit constructive counterexample where $e_b \neq 0$ reduces the norm. Pinning $\hat{b} = b$ removes the $e_b$ channel altogether so $e_{\text{tot}} = e_w$ identically.

4. **Dynamic-range step inflation and `binary64` $2^{53}$ cancellation.** When a channel combines $|W_{\max}| = M$ and $|b_{\max}| = \kappa M$ ($\kappa \ge 1$) on a shared symmetric grid $\{-q_{\max}, \dots, q_{\max}\}$, the quantisation step scales by $\kappa$ and the worst-case squared quantisation error ceiling scales by $\kappa^2$. Whenever $\kappa \ge 2 q_{\max}$ (equivalently $2 |w| q_{\max} \le \kappa M$ with ties-to-even), every weight satisfies $|w| \cdot q_{\max} / (\kappa M) \le 1/2$ and rounds to zero. Independently, at the `binary64` ULP-2 boundary $2^{53} = 9007199254740992$, ties-to-even arithmetic collapses $(2^{53} + 1) - 2^{53} = 0$ and rounds $(2^{53} + 3) - 2^{53} = 4$, whereas exact integer arithmetic preserves $(+1, +2, +3)$ verbatim; both behaviours are proved over `Nat` in Lean via a structural ties-to-even grid operator and matched against hardware IEEE-754 `double` in Python and C.

## Three-Language Verification Summary

| Layer | File | Core Result | Measured Metric |
| :--- | :--- | :--- | :--- |
| Lean 4.36.0 (`prelude` + minimal `Init`) | `lean/AffineBiasCert.lean` | **81/81** universally quantified public theorems over `Int`/`Nat`/`List`, `0` Mathlib, `0` `sorry`/`axiom`/`admit`/`native_decide`, `0` warnings | `lake build` cold peak RSS `~227 MiB` (`< 250 MiB`); `leanchecker --fresh` `RC=0` (`~122 MiB`); `#print axioms` = `[]` for `81/81` |
| Exact Python (`int` / `Fraction`) | `python/verify_affine_bias.py` | `0` bare `assert`s; read-only default (`--write` emits `certificate.json`); isolated `binary64` $2^{53}$ probe | `3x -I` (`-I -B`, `-I -O -B`, `-I -B -W error`) byte-identical stdout; **88/88** mutants rejected across 9 fault classes (`0` false accepts) |
| Strict C11 (`-std=c11 -Wall -Wextra -Werror -pedantic`) | `src/affine_bias_cert.c` | Overflow-checked 128-bit integer engine; passes `-O3` and `-O1 -g -fsanitize=address,undefined`; un-hoistable `timespec_get` benchmark | **Byte-identical** `certificate.json` (`23,159` bytes, SHA-256 `b90398464dde1e0eae60136d6b8c0513d8345b3b8de4579d0621e272ac4890ff`); `-O3` throughput `~190 Mops/s` (`~5.2 ns/iter`, deterministic sink `9819031748243539668`) |

### Selected Folded vs. Factored-Pinned Sweep Results (`m = 4`, `D = 65`, `W_max = 100`, 16 Nonzero Weights)

All rotated error norms and logit errors below are exact integers scaled by $q_{\max}$ (so zero floating-point rounding enters the comparison):

| Ratio $r = \|b\|_\infty / \|W\|_\infty$ | $q_{\max}$ | $\kappa_{\text{eff}}$ | Pinned Nonzero $W$ | Folded Nonzero $W$ | Pinned Scaled Logit Error | Folded Scaled Logit Error |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `1` / `3` / `4` / `7` | `1` | `12` / `16` / `16` / `16` | `12` / `16` / `16` / `16` | `76,998,036` / `207,614,792` / `209,477,844` / `186,933,348` | identical (`r = 0`) |
| `4` | `1` | `4` | `12 / 16` | `0 / 16` (collapse) | `76,998,036` | `213,166,336` |
| `4` | `3` | `4` | `16 / 16` | `9 / 16` | `207,614,792` | `70,648,208` *(interference)* |
| `64` | `1` | `64` | `12 / 16` | `0 / 16` (collapse) | `76,998,036` | `340,106,836` |
| `64` | `3` | `64` | `16 / 16` | `0 / 16` (collapse) | `207,614,792` | `1,171,046,908` |
| `64` | `4` | `64` | `16 / 16` | `0 / 16` (collapse) | `209,477,844` | `457,937,744` |
| `64` | `7` | `64` | `16 / 16` | `0 / 16` (collapse) | `186,933,348` | `1,729,432,652` |
| `128` | `7` | `128` | `16 / 16` | `0 / 16` (collapse) | `186,933,348` | `2,025,939,852` |

Notice the `r = 4, qmax = 3` row: folded quantisation suffers a nearly `9.4x` larger rotated key-vector squared error (`259,736,133,800` vs. `27,664,319,800`), yet accidental sign cancellation along the single query direction produces a smaller scalar logit error (`70,648,208` vs. `207,614,792`). That concrete row illustrates why the guarded-floor theorem and the worst-case Cauchy-Schwarz bound are both necessary, and why single-query cancellation does not contradict channel-level degradation.

## Scope and Novelty Accounting

- **What is proved globally (exact, axiom-free Lean):** All 81 theorems in [AffineBiasCert.lean](lean/AffineBiasCert.lean) hold universally over arbitrary integer vectors, matrices, Pythagorean/Cayley rotations, list lengths $m$, dynamic-range multipliers, and bit-width parameters.
- **What is verified on an explicit exact fixture (Python + C11 byte parity):** The multi-frequency Pythagorean fixture ($m = 4$, $D = 65$, 16 nonzero weights, 32 sweep cells across $r \in \{0,1,4,8,16,32,64,128\}$ and $q_{\max} \in \{1,3,4,7\}$, 4 transformer dimension profiles, and the `binary64` $2^{53}$ probe) is verified with exact integer arithmetic in both Python and C11 and cross-checked against 88 injected faults.
- **What this artefact does not claim:** Linear distribution of rotations over affine maps and uniform-quantiser step scaling are classical algebra; the contribution here is packaging the exact, axiom-free multi-frequency RoPE error decomposition, rotated Cauchy-Schwarz extremiser, guarded interference law, collapse threshold, and `binary64` cancellation boundary into a compact, zero-Mathlib, cross-language verified certificate. Full neural-network perplexity evaluations on real checkpoints remain outside this standalone mathematical verification folder.

## Reproduction

Run the entire Lean, Python, and C11 verification pipeline from this directory:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 ./check.sh
```

To regenerate [certificate.json](certificate.json) explicitly from the Python oracle:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B python/verify_affine_bias.py --write
```
