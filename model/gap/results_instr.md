# Which OptiX instructions cost the time in the heaviest Porto warp (2026-12-05, tethys, RTX 4090 GPU 1; F638)
Workload: Porto, 1,000,000 points, the heaviest warp of the 65,536 query list (32 queries), launched alone. Predictions: predictions.md, addendum 4. Code ttu/bench/Gap_1/{ablate.py,source_report.py}; counts heavy_source.json. Reports and raw files private. No fault, no hang (the first run of variant A stopped the runner on the expected "results differ" exit code; session status was clean).

Time: ours 0.0917 ms, OptiX 0.2220 ms, gap 0.130 ms. Medians of 5 processes, warm. Warp instructions (Nsight Compute): ours 16,686, OptiX 74,222.

## Our OptiX program with pieces removed
| build | what runs | ms [min, max] | warp instructions |
|---|---|---|---|
| A | ray generation, no trace | 0.0172 [0.0162, 0.0184] | 333 |
| B | trace, intersection program returns at once | 0.1393 [0.1393, 0.1403] | 58,020 |
| C | plus distance test, no neighbor store | 0.2135 [0.2130, 0.2176] | 69,654 |
| D | full program (all neighbors equal to ours) | 0.2220 [0.2212, 0.2225] | 74,222 |

## The table
| instruction group | warp instructions per warp | ms added | share of the 0.130 ms gap |
|---|---|---|---|
| launch and ray generation (A) | 333 | 0.017 | 13% |
| OptiX traversal loop and intersection program dispatch (B minus A) | 57,687 | 0.122 | 94% |
| intersection program distance test, with its loads (C minus B) | 11,634 | 0.074 | 57% |
| neighbor store and payload count (D minus C) | 4,568 | 0.0085 | 7% |
| total | 74,222 | 0.222 | 171% |

"Share" is the group's OptiX time over the gap: how much of the gap would close if that group cost nothing and nothing else changed. The shares add to 171% because the total is OptiX's whole time and ours also takes 0.092 ms. Ours was not split the same way.

## Per instruction counters
Nsight Compute shows per instruction data for only 17,410 of OptiX's 74,222 warp instructions (23%). The other 56,812 are in code it does not show; that number is close to B (58,020), so the hidden part is OptiX's traversal loop and dispatch and the visible part is what comes from our programs. So the largest group could not be split further.
| visible instructions | ours (15,178 of 16,686) | OptiX visible part (17,410) |
|---|---|---|
| arithmetic, moves, predicates | 11,432 | 11,719 |
| control, synchronisation | 2,448 | 3,045 |
| global memory | 1,297 | 2,170 |
| constant memory | 1 | 476 |
Stall samples (few: 117 ours, 281 OptiX; 162 of OptiX's are at addresses with no instruction shown): long scoreboard (waiting on memory or the traversal unit) 86 of 117 ours, 122 of 281 OptiX; fixed wait 17 and 82. A sample lands on the waiting instruction, not the one that caused the wait, so no time share per opcode group is claimed.

## Reading
- Most of the cost is OptiX's own path around the callbacks: with an empty intersection program the warp already takes 1.5 times our whole time.
- The distance test costs 0.074 ms for 11,634 instructions. Our inline loop does the same test within its 0.092 ms total. Why it is this expensive inside the callback was not measured.

## Limits
One warp, one input, one GPU. Removing a piece also changes how the rest overlaps, so the differences are not strictly additive costs. The distance test and its loads were not separated.

## Predictions
Held: I1, I2 (A is 8% of D), I3 (B is 63% of D). MISSED: I4 (distance test closes 57%), I5 (23% coverage). I6 not scored (I5 failed).
