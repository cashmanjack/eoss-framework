# Results: which node cost is which (2026-12-03, triton, GPU 1, RTX 6000 Ada). Predictions model/predictions_cost2.md. Runner ttu/bench/Cost_2 (run.py fit, refit.py)
One warp, same ray on every lane, nothing hit, no fault.

| state of the nodes | chain, cycles per node | stars, cycles per extra sibling | intercept, chain |
|---|---|---|---|
| warm: second session in the same kernel (L1) | 40.5 (1 and 12 slots) | 40 to 45 for siblings 2 to 4; 68 to 157 after that (slope 87) | 669 |
| cold L1: one session per launch (L2) | 301.3 | 313 (steps 288 to 359) | 940 to 947 |
| 256 MB read before the launch (DRAM) | 636 | 643 | 1,144 to 1,153 |

## What each earlier number measured
- **302 (F530)** and F67's 343: L1 COLD. L1 does not survive a kernel boundary, so every node is one dependent L2 fetch. It is NOT the cost with nodes held in node state: the F530 write up did not say this, and the task asked for node state. Correction.
- **45 (F25, 43 measured then)**: L1 warm, second trace in the same kernel. Reproduced: 40.5.
- **127 (F531 scene fit)**: not a measurement. The fit's standard error on it is 133, node count and leaf slot count move together (correlation 0.99), and only 11 of 57 scenes have more than one node. Fixing the node cost at 302 fits the same data equally well (largest residual 11 percent either way). Do not use it. The same applies to that fit's 126 per leaf slot.
- Not the explanation (my guess, refuted): sibling fetches overlapping. Cold siblings cost 313 each.
- Intercepts: a fixed cost per query absorbs whatever is fetched once (instance node, root): 669 warm (F25: 740 on hit scenes), about 940 cold (F67: 934; F163).

## Which to use
- Latency, node already in L1 (repeat visits in one kernel): about 40 per node.
- Latency, node in L2 (first touch in a kernel): about 300 per node.
- Latency, node in DRAM: about 640.
- Throughput at saturation: 0.56 cycles per ray per SM per node (F530; identical lanes). Not a latency.
- Fixed cost: 670 to 740 warm, about 940 L1 cold.

## Open
Warm stars cost about 40 per sibling up to four siblings, then more. One reading, NOT tested: the pending list overflows (F524) and the unit has to climb back and look at the root again.

## Predictions
R1, R2, R3 held. R4 MISSED (siblings do not overlap). R5 MISSED (warm siblings beyond four exceed 60).
