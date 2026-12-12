# Locked comparison

The machine-readable [registration](registration.json) pins each payload, the two evaluation precisions, input manifest, validation scores, byte ledger and scoring source hashes. The commit containing this registration must precede the test receipts. The evaluator verifies the committed files before creating its single-use results directory. Only the historical control values were known in advance.

| Role | Stream | Linear bpw | Rationale |
|---|---|---:|---|
| Reference | e15zero_r128G | 1.921875 | Pre-existing grouped H128 payload |
| Low rate | p-half | 2.046875 | Two steps per row with the new lattice |
| Group scale | p64 | 2.25 | One FP16 step per 64 weights |
| Primary | p-tuned-64 | 2.25 | Lowest validation PPL at or below 2.30 bpw |
| Finer scale | p32 | 2.50 | More step parameters at a fixed dictionary |
| Upper rate | p-small-32 | 2.50 | Lowest validation PPL overall |

The early group-32 distillation attempt reached 125.2834 validation PPL, worse than 90.8477 without tuning. It had calibration KL spikes above 5 nats. The smaller-step version reached 76.0578. The earlier attempt remains a validation-only negative. The primary model stays fixed even if another test result is better.

At each byte count compare a scalar nearest-rounding control with a scalar LDLQ control. Mixed trit and two-bit rows fill the E15 budget. At the other three budgets use pure symmetric INT2 with exactly the same group boundaries. Include unrotated INT2 WS and padded Q2_K as historical format controls. Every stream receives one FP32-activation evaluation. Each ladder stream also receives one A8 evaluation. The full-precision reference uses the original weights expanded into FP32.

PPL, strict paired window wins and full undamped teacher-input MSE are reported on validation and test. Paired comparisons cover E15 G, Q2_K, FP32 and respective equal-size controls. A8 comparisons use A8 E15 G and the FP32-activation Q2_K and FP32 controls. Bootstrap the paired mean log-loss difference over 32 window indices and exponentiate for a descriptive 95% interval on the PPL ratio. The validation set was used for selection. The test is small and contains text from the same corpus. No independence across individual tokens is presumed.

The accuracy target is below 55 held-out PPL, with improvement over E15 as a separate measurement. The throughput goal is to beat E15, INT2 WS and Q2_K in median 8-thread full greedy tokens per second on the same host in the same run. Report the entire interleaved timing experiment including uncertainty and slower models. No accuracy score is substituted for a measured runtime.
