# Which token pays for a change in the router?

Start with two experts and a single decision. Measure the radius to a change of support under independent entrywise errors, including ties. Separate the jump between limiting outputs from changes in the gates along the two branches. Compare actual rounded predictions at equal packed cost, allowing the two errors to cancel. Give examples in both directions.

Keep arrivals in order. Price a missing edge at zero utility and an accepted edge at its score times the token's importance. Compare FIFO on the requested set, scanning further down each ranking for free slots, and a batch optimum. Include both a shortage and a batch in which all requests could be served. Check the dynamic program against enumeration including subsets smaller than the requested count.

## Paired synthetic experiment

Use seeds 140001 through 140024 with six experts, dimension 16 and two output coordinates. Request the best two experts per token. Split 96 new tokens into eight ordered batches of twelve. Use capacity factor one, no retries and weight 1/2 per accepted edge even if its partner is missing. Break score ties by smaller expert index.

Use two independent signed Walsh frames for the original and shifted inputs. Construct a fixed router from bounded coefficients in the second frame, with unequal row gains. This gives the refreshed basis a structural advantage. Calibrate on 32 balanced points per frame with a prescribed simple spectrum. Recover the axes from the calibration scatter. Test on independent integer innovations paired across frames. Compare fresh and stale calibration on the same shifted tokens. Never tune scales, bases, grids or seed inclusion against the measured losses.

Use one global peak for raw storage, one peak per row in the row arm and one global peak after either rotation. Apply the same orthogonal map to inputs at full precision. Use symmetric INT2, INT3, INT4 and FP4 E2M1. Reuse the random sign mask of the fast Walsh transform across formats. Keep all experts exact. Couple the first output coordinate to the router row and draw the second independently. Break the coupling by randomly reassigning whole experts without fixed points, then recompute each target. In a separate input control, independently sign and permute the ambient coordinates of each original test vector, preserving its norm and making the law isotropic. Keep the original calibration in both controls.

Count tokens with a changed set, replaced edges, rejected requests and previously admitted requests lost on unchanged sets. Compare mean squared error per scalar for unlimited outputs, capped outputs against the original unlimited target and capped outputs against the original capped target. Retain the unrounded baseline. Report paired wins, ties and losses across seeds. Do not select a metric after observing a winner.

Separately round both the raw router and the expert bank at widths (8,2), (4,4) and (2,5) on the same examples. Store one peak for each bank. Count all code bits and hold the two scales fixed in number and representation. Charge no padding between codes. Exclude transform storage from the router-only comparison and make no byte equivalence claim for its row arm.
