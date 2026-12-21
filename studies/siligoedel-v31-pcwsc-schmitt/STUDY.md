# SiliGoedel-V3.1: Calibrated Schmitt Proof-Loop Stabilisation and PC-WSC+DRQ Verification Study

Compounding onto an already verified `8 GiB` theorem prover requires separating runtime failure modes from weight-space quantisation error, and grading every candidate against the actual Lean 4 kernel rather than surrogate perplexity alone. This study evaluates two compounding upgrades directly on top of [`ahrazzle/SiliGoedel-V3`](https://huggingface.co/ahrazzle/SiliGoedel-V3) (`rev ef8dafdd2f8dc7b6ce12b1b98b99c26da94f708c`, `7.9215 GiB` `.slqw v4` archive + `97.07 MiB` rank-16 BF16 `lora_k1_recovery.safetensors`), graded offline via `lean 4.36.0` + `leanchecker --fresh` under strict Pure-`Init` rules (`[]` axioms, `0` accepted violations):

1. **Track 1 (Shipped as [`ahrazzle/SiliGoedel-V3.1`](https://huggingface.co/ahrazzle/SiliGoedel-V3.1)):** A zero-requantisation upgrade that keeps the `SiliGoedel-V3` `.slqw v4` archive and `K=1` BF16 recovery adapter byte-identical while attaching a calibrated, exact-integer **Schmitt Proof-Loop Stabilizer** to the generation runtime. It passed every release gate and cut compiler-rejected tactic loops by **`28.57%`** (`21 -> 15` across `320` attempts) with **`0/30` false-positive disruptions** on passing proofs and **`0` loss** on `Pass@1` (`8/80`) or `Pass@4` (`20/80`).
2. **Track 2 (Partial Cloud Build — Logged, Not Shipped Yet):** Full 64-layer `PostTrain-KN` + `H64`-basis `PC-WSC+DRQ` (`a = 0.15`, `130` accepted DRQ rounds, `265,764` sign flips) paired with 2-epoch multi-corpus `K=1` LoRA distillation. It achieved a **`5.04x` zero-shot KLD reduction** over `SiliGoedel-V3` (`0.387614 -> 0.076899`) and beat the `50.96 GiB` BF16 teacher on both Numina (`1.007797` vs `1.035945`) and Pure-`Init` (`0.918880` vs `0.934498`) held-out NLL, before hitting CUDA OOM on batch `2/2` of sample `1/4` during `Arm_T2_LoRA` `test_eval_80` decode. Because live `leanchecker --fresh` proving receipts were not sealed for Track 2, Track 2 was held back cleanly rather than published on perplexity alone.

---

## Track 1: Head-to-Head `SiliGoedel-V3 -> SiliGoedel-V3.1` (`leanchecker --fresh`)

Both arms ran on the same `NVIDIA A100-SXM4-80GB` host with identical `.slqw v4` (`a993366057614ce8...`) and `lora_k1_recovery.safetensors` (`e70887e499b18054...`) weights and coupled per-sequence CPU RNG streams (`80` held-out Pure-`Init` theorems across `5` locked modules, `k = 4`, `320` candidates/arm; `k = 0` greedy `T = 0.0`; `k = 1..3` sampled `T = 0.6, top_p = 0.95`; `max_new_tokens = 384`). Every candidate (`640` total, `249` unique pairs after cross-arm deduplication) and canonical `p1..p6` prompt was verified offline via `lean 4.36.0` + `leanchecker --fresh` (`axiom_mode = pure_init`, `allow_shaped_partial = false`).

| Metric (`test_eval_80`, `k = 4`, `leanchecker --fresh`) | `SiliGoedel-V3` Baseline | `SiliGoedel-V3.1` (Schmitt) | Delta |
| :--- | :---: | :---: | :---: |
| **Pure-`Init` `Pass@1` (`k = 0`)** | `8 / 80` (`10.00%`) | `8 / 80` (`10.00%`) | `0` |
| **Pure-`Init` `Pass@4` (`k = 4`)** | `20 / 80` (`25.00%`) | `20 / 80` (`25.00%`) | `0` (`Pass@4 > Pass@1`) |
| **Verified Attempts (`[]` axioms)** | `30 / 320` (`9.38%`) | `30 / 320` (`9.38%`) | `0` (`0/30` FP) |
| **Compiler-Rejected Tactic Loops** | `21 / 320` (`6.56%`) | **`15 / 320` (`4.69%`)** | **`-6` (`-28.57%`)** |
| **Truncated Compiler-Rejected Attempts** | `189 / 320` (`59.06%`) | `185 / 320` (`57.81%`) | `-4` (`-1.25 pp`) |
| **Total Generated Tokens (`320` attempts)** | `91,080` (`284.62` mean) | `90,583` (`283.07` mean) | `-497` tokens |
| **Canonical `p1..p6` Pure-`Init` Pass** | `3 / 6` (`p2`, `p3`, `p4`) | `3 / 6` (`p2`, `p3`, `p4`) | Bit-identical |
| **Accepted Axiom Violations** | `0` | `0` | `0` |
| **Decode Wall / Throughput (A100)** | `805.62 s` (`113.06 tok/s`) | `802.90 s` (`112.82 tok/s`) | `-2.72 s` |

### Why Exact-Integer Hysteresis Avoids False Positives

Global repetition penalties suppress legitimate repeated Lean syntax (`rw`, `simp`, recurring hypothesis names) and damage passing proofs. The calibrated `SchmittProofLoopStabilizer` (`min_period = 3`, `max_period = 64`, `min_match = 12`, `require_full_period = true`, `theta_low = 4`, `theta_high = 8`, `v_max = 32`, `step_up = 2`, `step_down = 1`, `penalty = 10.0`, `max_banned = 4`, EOS permanently protected) intervenes only when an exact periodic suffix persists long enough to cross $\theta_{\mathrm{high}} = 8$, and stays latched until pressure decays below $\theta_{\mathrm{low}} = 4$.

Across all `320` trajectories, `8` candidates triggered a latch (`17` latches, `82` token-step interventions), and `0` of the `30` passing proofs were disrupted (`receipts/STAGE1_VERDICT.json` → `schmitt_loop_stabilizer`). Details beyond those sealed totals - the claim that seven were genuine compiler-rejected tactic loops, that `6/7` broke cleanly, and the individual token drops (e.g. `nat_ac_wz` `384 -> 170/173`, `zEvalPoly_addPoly` `384 -> 322`) - are not recorded in any sealed receipt in this PR and are unverified narrative, not measured claims.

### Honest Scope Limit of Track 1

Stopping a tactic loop eliminates wasted tokens and syntactic spin, but on these `80` held-out theorems it did not rescue any failing proof into a compiling one (`Pass@1` and `Pass@4` remained unchanged at `8/80` and `20/80`). Turning broken loops into new proofs requires stronger underlying weight fidelity (Track 2) rather than decode-time loop breaking alone.

### Uncontrolled Board-Only A100 NVML Telemetry (`10 Hz`)

Recorded verbatim in `receipts/a100_head_to_head_telemetry.json` and `receipts/STAGE1_VERDICT.json`:

* **`SiliGoedel-V3` Baseline (`91,080` gen tok, `805.62 s`):** `328.59 W` avg, `2.9064 J/tok`, `0.3441 tok/J`, `73.5324 Wh/run`, `71.0 °C` peak / `61.4 °C` mean (`8,039` samples @ `9.98 Hz`, `0` errs, `mask=0x4`, `UNCONTROLLED_CLOUD_BOARD_ONLY_NOT_CLAIMED`).
* **`SiliGoedel-V3.1` Schmitt (`90,583` gen tok, `802.90 s`):** `319.38 W` avg, `2.8308 J/tok`, `0.3533 tok/J`, `71.2290 Wh/run`, `64.0 °C` peak / `52.8 °C` mean (`8,014` samples @ `9.98 Hz`, `0` errs, `mask=0x4`, `UNCONTROLLED_CLOUD_BOARD_ONLY_NOT_CLAIMED`).

> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

---

## Track 2: `PC-WSC+DRQ` + Multi-Corpus `K=1` LoRA (Partial Cloud Run — Root Cause & Fix)

To test whether weight-space preconditioning ahead of `D4`/`E8` packing could push `SiliGoedel` past `V3` on both KLD and live Lean proving, `run_job_b_track2_pcwsc_drq_build.py` executed sequential layer-streamed `PostTrain-KN` + `H64`-basis `PC-WSC+DRQ` (`a = 0.15`, `64` multi-corpus calibration chunks) followed by 2-epoch multi-corpus `K=1` rank-16 BF16 LoRA (`96` Numina + `32` Pure-`Init` chunks) on `NVIDIA A100-SXM4-80GB`.

| Stage (`2.5299 bpw`, `7.9215 GiB` `.slqw v4`) | Numina Eval NLL | Numina Top-64 KLD | Pure-`Init` Test NLL | Pure-`Init` Top-64 KLD |
| :--- | :---: | :---: | :---: | :---: |
| **BF16 Teacher (Streamed, `50.96 GiB`)** | `1.035945` (`PPL 2.8178`) | `0.000000` | `0.934498` (`PPL 2.5459`) | `0.000000` |
| **`SiliGoedel-V3` Zero-Shot (Published)** | `1.352277` (`+0.3165` vs `1.035798`) | `0.387614` | `1.217413` | — |
| **`SiliGoedel-V3` + `K=1` LoRA (Published)** | `1.059470` (`+0.0237` vs `1.035798`) | `0.154938` | `1.043213` | — |
| **Track 2 `PC-WSC+DRQ` Zero-Shot (`130` DRQ rounds, `265,764` flips)** | **`1.065899` (`+0.0300`)** | **`0.076899` (`5.04x` lower vs V3)** | **`0.949718` (`+0.0152`)** | **`0.070310`** |
| **Track 2 + 2-Epoch Multi-Corpus `K=1` LoRA (`605.7 s`)** | **`1.007797` (`-0.0281` vs BF16)** | **`0.064928`** | **`0.918880` (`-0.0156` vs BF16)** | **`0.058114`** |

The `+0.3165` and `+0.0237` deltas are measured against the `16,384`-token parity teacher NLL `1.035798` in `receipts/STAGE1_VERDICT.json` (`bf16_teacher_eval`); the other deltas use the streamed BF16 teacher `1.035945` in the first row (`receipts/track2_pcwsc_cloud_log_summary.json`).

### Why Track 2 Was Not Shipped in V3.1 (OOM Root Cause & Patched Script)

During `Arm_T2_LoRA` `test_eval_80` decode, batch `1/2` of sample `1/4` completed cleanly (`bs = 40`, `12,259` tokens in `85.0 s`, `144.2 tok/s`), and batch `2/2` (the `40` longest prompts) raised `torch.OutOfMemoryError` (`73.40 GiB` allocated by PyTorch, `2.24 GiB` requested on `79.25 GiB` A100). The root cause was straightforward: `keep_d4_packed = False` kept `47.74 GiB` of dequantized BF16 matrices resident on GPU for LoRA training speed, and neither AdamW/teacher top-64 buffers nor the `eval_bs = 40` decode batch size were reduced before long-prompt prefill.

We chose not to exceed our cloud budget cap to re-run Track 2 in this wave, and refused to ship weights without sealed `leanchecker --fresh` `test_eval_80` receipts. The updated `run_job_b_track2_pcwsc_drq_build.py` in this directory now frees AdamW and teacher top-64 buffers immediately after LoRA training and caps `decode_eval_bs` to `<= 16` whenever `keep_d4_packed = False`, ready for a clean single-pass `SiliGoedel-V3.2` build and Lean evaluation.

---

## Reproducing Offline Verification (`0` GPU, Pure Stdlib)

```bash
cd studies/siligoedel-v31-pcwsc-schmitt
bash check.sh
```

`check.sh` verifies `SHA256SUMS`, runs `verify_study_cpu.py` across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error` with exact output parity, and syntax-checks all scripts in this study directory.
