# CPU study protocol

The evaluation set is the consecutive integers 81001 through 81020. Separate seeded
streams generate layer parameters, allocation controls, request traces and solves.
No calibration, resampling or seed selection. Small algebraic tests use disjoint inputs.
All metrics are exact integers or ratios. The verifier records per-seed results.

* For 32 layers use size weights in units of four groups, with an integer log2 sensitivity
  per weight drawn from a depth profile with larger endpoints, jitter and occasional
  outliers. Compare nearest allowed rounding of the continuous optimum, its lower
  neighbour, a multiple-choice dynamic programme, uniform precision and random
  feasible upgrades. Allow 2, 3, 4 and 8 bits. Use hard inclusive limits of 9/4, 5/2,
  3 and 4 bits per weight. Report total proxy distortion relative to uniform, unused
  and excess group-bits separately and counts of infeasible plans. Never credit an
  infeasible plan with a feasible win. The discrete optimum must weakly dominate
  every feasible competitor on its own instance.
* For 64 independent admission windows per seed, generate 24 requests, each with a
  prompt and a constant decode rate to a known common horizon. Compare the fractional
  cardinality optimum rounded to nearest against rounding down and selecting whole
  requests with maximum cardinality then maximum reserved bytes. Include unpaged
  fluid planning and random first-fit controls. Count overflow windows before any
  eviction. Measure reserved capacity, useful token bytes, admitted requests,
  and tightness against the cheapest omitted request. Check exact feasibility
  and the fragmentation inequality on every guarded plan.
* For seven coupled integer maps per seed with losses 0 through 6, test targets 3
  through 8 low bits with matched, shuffled and uniform widths at equal total cost.
  Compare certified digits to the actual ambiguity of the modular solve. Measure
  the negative log2 of the 2-adic diameter against width within a head, requiring
  slope in [9/10,11/10] and R squared at least 19/20. Also test a fixed dyadic
  attention-weighted value sum before the modular observation. No softmax or
  Euclidean accuracy claim. Reject a mismatch in any exact guarantee.
