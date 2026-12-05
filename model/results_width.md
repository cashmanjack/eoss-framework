# Radius search with 1, 2, 4 and 8 candidates per lane (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

Predictions: predictions_width.md. Code: ttu/bench/Width_1; build_rtnn.py --quad --width 2|8; rtnn_host --oct; check_seq L4q (width) and L5w. Raw (private): raw/width.
Inputs as F551: **uniform** 262,144 points = queries, r 0.021 (10.9 neighbors, max 29). **Porto** 1M points, first 65,536 as queries (15.3 neighbors, max 340). Every neighbor stored. Traversal group unchanged.
Widths 1 and 4 are byte identical to the builds before this change. check_seq passed all 24 builds and rejected three tampered ones; stage 0 passed; hit, miss and over cap inputs gave the same counts and sessions at every width
(these builds record no cycles). No fault, no hang.

**All widths exact:** 0 wrong against a CPU kd tree (float32 inputs, 1e-5 margin on the radius) and against OptiX, both inputs, both query orders.

## Our kernel's launch, ms (median of 3 processes, each the median of 6 repeats after the first; min to max)
| input | order | width 1 | width 2 | width 4 | width 8 | harness OptiX |
|---|---|---|---|---|---|---|
| uniform | file | 0.3064 (0.3037 to 0.3068) | 0.3056 (0.3044 to 0.3066) | 0.3339 (0.3337 to 0.3359) | 0.3977 (0.3960 to 0.3988) | 0.350 |
| uniform | RTNN's order | 0.2530 (0.2524 to 0.2554) | 0.2527 (0.2494 to 0.2533) | 0.2532 (0.2526 to 0.2544) | 0.2592 (0.2589 to 0.2613) | 0.236 |
| Porto | file | 0.1485 (0.1484 to 0.1503) | 0.1324 (0.1320 to 0.1329) | **0.1195** (0.1192 to 0.1204) | 0.1375 (0.1373 to 0.1381) | 0.386 |
| Porto | RTNN's order | 0.1485 (0.1482 to 0.1494) | 0.1282 (0.1281 to 0.1285) | **0.1145** (0.1136 to 0.1146) | 0.1149 (0.1138 to 0.1160) | 0.394 |

## Reading
- Neither new width beats the better of 1 and 4. Width 2 costs nothing on uniform and gains 11 to 14 percent on Porto, about half to two thirds of what width 4 gains (20 to 23 percent). It is the safe choice if one build must serve both.
- Width 8 never wins. It also declares 160 registers instead of 128, which lowers the warps an SM can hold; how much of its cost is that is not separated.
- On uniform in RTNN's order every width of ours is slower than the harness OptiX launch.

## Predictions
W1 HELD. W2: width 2 HELD; width 8 15 to 60 percent slower: file order HELD (30 percent), RTNN's order MISSED (2 percent). W3 HELD. W4 MISSED (width 8 was 15 percent slower in file order and equal in RTNN's order).
