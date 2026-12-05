# Key TTU findings repeated on the RTX 4090: results (2026-12-04, tethys, GPU 1; F614). Predictions and pass rules predictions.md, committed first

Driver 580.178.04. Before any run: probe_placement 0 mismatches (128 SMs); live OptiX traversal group, its ISETP and all code from fnaddr-0x10000 to fnaddr-0xdca0 byte identical to the Setup_4 dump. Every build passed check_seq; stage 0 before stage 1; no fault, hang or wrong result. Triton: RTX 6000 Ada.

## (a) Traversal order (F520): replicates
| check | triton | 4090 |
|---|---|---|
| sequence = depth first, entry distance, slot tie | 864 / 864 | 864 / 864 |
| = float64 box test set; = OptiX call order | 864; 864 | 864; 864 |
| trees identical over 100 traversals | 27 / 27 | 27 / 27 |
| other rules: slot, reverse tie, unclamped, exit, centre, best first | 366, 781, 835, 661, 693, 667 | the same six numbers |
Ray flags none only (triton also ran three flags).

## (b) Pending list (F534): replicates
| | triton | 4090 |
|---|---|---|
| climb bit | iff more than 3 pending (108 trees) | iff more than 3 pending (11 trees: f1k2 to f1k6, f2k2 to f2k4, f3k2, f4k2, l2k3) |
| warm cycles, root with K = 1 to 8 children | 721, 766, 806, 847, 1004, 1094, 1191, 1288 | 721, 766, 806, 847, 1004, 1094, 1191, 1288 |

## (c) Per node costs (F532, F538): replicates (cycles per node)
| case | triton | 4090 |
|---|---|---|
| identical, one warp, L1 | 40.5 | 40.5 |
| identical, L2 | 301 | 320 |
| identical, DRAM | 636 | 671 |
| random on the same chain, L1 / L2 / DRAM | 40.5 / 301 / 639 | 40.5 / 319 / 661 |
| saturated, 32 warps, identical (per ray per SM) | 0.56 | 0.59 (1 slot), 0.57 (12) |
| saturated, 32 warps, random, same chain | 0.56 | 0.60, 0.58 |
| soup, random, one ray, L2: per node / leaf slot | 332 / 340 | 323 / 338 |
| soup, L1 | 79 / 78 | 79 / 77 |
| soup, DRAM | 702 / 754 | 663 / 741 |
| soup, 32 warps, per node entered | 5.5 | 5.53 |
Triangle costs were not repeated. DRAM is measured in SM cycles on different memory and clocks.

## (d) Sustained pair rates (F540): replicates (units of one SM)
| rays | sibling, triton | sibling, 4090 | two TPCs, triton | two TPCs, 4090 |
|---|---|---|---|---|
| identical miss | 1.02 | 1.01 | 2.00 | 1.99 |
| soup s = 0 | 1.30 | 1.29 | 2.01 | 2.00 |
| s = 0.02 | 1.31 | 1.31 | 2.00 | 2.00 |
| s = 0.1 | 1.11 | 1.18 (1.10 to 1.18) | 2.01 | 1.99 |
| s = 0.4 | 1.07 | 1.08 | 2.00 | 2.00 |
| s = 1 | 1.06 | 1.05 | 2.00 | 2.00 |
NOTE (2026-12-05, F641, model/sibhit/results.md): the identical miss row and the soup s = 0 (hit) row differ in scene. Their difference is the query length, not hit against miss: on one scene both give 1.30. This applies to F540 and F614.
Cause arms not repeated. The driver differs from triton's only in the block that reaches SM 1 (64, not 71) and the block count (65): sus4090.py.

## Predictions
All held. DRAM came in at 661 to 689 on chains, inside the predicted 550 to 800.

## Limits
One 4090, reduced sizes. Same architecture (SM89) and the same traversal group bytes, so this shows the behaviour is not particular to triton's board, not that it holds for another architecture.
