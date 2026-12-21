# What would change the decision?

A useful damping rule would spend less trace while keeping the decisions that matter to the layer. This experiment suggests five tests, all still open outside the cases in the [certificate](WILKINSON_CAUSTIC_CERT.json).

| Question | Experiment | Rejection criterion |
|---|---|---|
| Can the same shift separate targets as well as pivots? | For each fixed codebook sweep diagonal events past the first strictly positive margin. Record shared states at every event against equal-trace splits. | Reject a monotone search for separation on the first re-entry into a shared cell. Positive definiteness alone already fails on the 56 shifted INT4 pairs. |
| How far does the cell formula extend? | Replace uniform integer steps with a sorted per-channel codebook. Use left and right half-gaps separately, then repeat with a scale recomputed from the shifted block. | Any disagreement with direct enumeration kills the fixed-grid formula in that regime. A scale change can move cross terms, so recheck monotonicity before binary search. |
| When does rotation pay? | Hold the weight rows fixed across new inputs. Measure the two error budgets, the actual peak ratio and all rival margins. Compare an adaptive basis choice with either fixed basis and channel permutations. | Reject any false safe decision. Reject a claimed accuracy gain if paired wrong winners do not decrease on untouched heads. |
| Can keeping the factor save a decision at lower cost? | Compare rounding a Gram block with storing its factor and applying it twice. Match bytes including scales. Include a separately measured accumulation error. | Reject the proposed advantage if factor storage fails at least as often under the same budget or if a claimed safe pivot fails in the actual solver. |
| Do repeated layers preserve the local picture? | Introduce a coupled third coordinate, then a normalised residual with memory. Freeze the full state, measure both the residual Jacobian and the distances to the next rounding faces, and enumerate reachable cycles where possible. | An unpredicted merger or cycle rejects the extension. A singular derivative alone is already insufficient. |

The shifted and rotated INT4 result depends on the common start, the target spacing and the gate. A fair next comparison would match trace across the two bases as well. No trained-layer claim follows from the synthetic rates.
