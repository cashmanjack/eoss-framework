# FatLeaf_1: cluster leaves and the record read in the rehosted radius search (RTX 6000 Ada GPU 1, 2026-12-09)

Predictions: model/predictions_fatleaf.md (written first). Code: ttu/bench/FatLeaf_1/. Every configuration returns the exact CPU neighbor list on every query (0 wrong). Stage 0 gate for every new build, one warp hit and miss first. No fault, no hang.
Time: warm median of 10 launches, median of 3 processes. K = 1 builds are byte identical to the existing rehost kernel. Counters come from a separate build of the same loop.

## 1. The RT unit does not read the records (F729)

Custom primitive trees of 4,096 points (4,096 leaves, and 512 clusters of 8). Records overwritten with three patterns, nodes untouched: all 22 traced answer words of every session of every lane equal the intact tree (up to 344,038 words, 0 differing), also on the first traversal of a freshly built tree. Up to 1,024 queries, hit and miss. No fault.
The F719 / F575 kernel already computes the point address from the record pointer and never reads the record. So "record read yes" below is a variant that adds it.

## 2. Cluster leaves (F730) and the record read (F731)

### Uniform 262,144 points, 262,144 random queries, r 0.021 (tree fits the 96 MB L2)

| K | candidates per iteration | record read | GAS MB | sessions/q | cluster hits/q | candidates/q | neighbors/q | ms | speedup over K=1 (1 per iteration) | speedup over K=1 (same loop) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | no | 9.8 | 18.54 | 21.04 | 21.0 | 9.93 | 0.2898 | 1.00 | 1.00 |
| 1 | 1 | yes | 9.8 | 18.54 | 21.04 | 21.0 | 9.93 | 0.3380 | 0.86 | 0.86 |
| 1 | 4 | no | 9.8 | 18.54 | 21.04 | 21.0 | 9.93 | 0.3207 | 0.90 | 1.00 |
| 4 | 1 | no | 2.5 | 19.20 | 20.36 | 81.4 | 9.93 | 0.3467 | 0.84 | 0.84 |
| 4 | 4 | no | 2.5 | 19.20 | 20.36 | 81.4 | 9.93 | 0.3150 | 0.92 | 1.02 |
| 4 | 4 | yes | 2.5 | 19.20 | 20.36 | 81.4 | 9.93 | 0.3530 | 0.82 | 0.91 |
| 8 | 1 | no | 1.2 | 17.20 | 18.28 | 146.3 | 9.93 | 0.4335 | 0.67 | 0.67 |
| 8 | 4 | no | 1.2 | 17.20 | 18.28 | 146.3 | 9.93 | 0.3735 | 0.78 | 0.86 |
| 16 | 1 | no | 0.6 | 14.58 | 16.02 | 256.3 | 9.93 | 0.6144 | 0.47 | 0.47 |
| 16 | 4 | no | 0.6 | 14.58 | 16.02 | 256.3 | 9.93 | 0.5055 | 0.57 | 0.63 |
| 32 | 1 | no | 0.3 | 12.14 | 13.76 | 440.4 | 9.93 | 0.9469 | 0.31 | 0.31 |
| 32 | 4 | no | 0.3 | 12.14 | 13.76 | 440.4 | 9.93 | 0.7458 | 0.39 | 0.43 |
| 64 | 1 | no | 0.2 | 10.46 | 11.56 | 739.5 | 9.93 | 1.5133 | 0.19 | 0.19 |
| 64 | 4 | no | 0.2 | 10.46 | 11.56 | 739.5 | 9.93 | 1.1738 | 0.25 | 0.27 |

Same input unsorted, K = 1, separate processes: existing rehost kernel 0.2987 ms, OptiX launch 0.3405 ms, software walk of the same tree 0.3794 ms.

### Uniform 16,000,000 points, 262,144 random queries, r 0.00533 (tree spills L2)

| K | candidates per iteration | record read | GAS MB | sessions/q | cluster hits/q | candidates/q | neighbors/q | ms | speedup over K=1 (1 per iteration) | speedup over K=1 (same loop) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | no | 598.6 | 18.98 | 21.50 | 21.5 | 10.11 | 1.0625 | 1.00 | 1.00 |
| 1 | 1 | yes | 598.6 | 18.98 | 21.50 | 21.5 | 10.11 | 1.6104 | 0.66 | 0.66 |
| 1 | 4 | no | 598.6 | 18.98 | 21.50 | 21.5 | 10.11 | 1.0724 | 0.99 | 1.00 |
| 4 | 1 | no | 149.7 | 20.08 | 21.24 | 85.0 | 10.11 | 1.6154 | 0.66 | 0.66 |
| 4 | 4 | no | 149.7 | 20.08 | 21.24 | 85.0 | 10.11 | 0.9800 | 1.08 | 1.09 |
| 4 | 4 | yes | 149.7 | 20.08 | 21.24 | 85.0 | 10.11 | 1.3154 | 0.81 | 0.82 |
| 8 | 1 | no | 74.8 | 18.20 | 19.21 | 153.7 | 10.11 | 2.2608 | 0.47 | 0.47 |
| 8 | 4 | no | 74.8 | 18.20 | 19.21 | 153.7 | 10.11 | 1.2626 | 0.84 | 0.85 |
| 16 | 1 | no | 37.4 | 15.64 | 16.99 | 271.8 | 10.11 | 3.4708 | 0.31 | 0.31 |
| 16 | 4 | no | 37.4 | 15.64 | 16.99 | 271.8 | 10.11 | 1.8418 | 0.58 | 0.58 |
| 32 | 1 | no | 18.7 | 13.38 | 14.63 | 468.1 | 10.11 | 5.2671 | 0.20 | 0.20 |
| 32 | 4 | no | 18.7 | 13.38 | 14.63 | 468.1 | 10.11 | 2.7345 | 0.39 | 0.39 |
| 64 | 1 | no | 9.4 | 11.63 | 12.60 | 806.6 | 10.11 | 8.2920 | 0.13 | 0.13 |
| 64 | 4 | no | 9.4 | 11.63 | 12.60 | 806.6 | 10.11 | 4.3356 | 0.25 | 0.25 |

Same input unsorted, K = 1, separate processes: existing rehost kernel 1.0656 ms, OptiX launch 1.8743 ms, software walk of the same tree 1.4198 ms.

### Porto 1M points, 65,536 queries, r 4.3e-6 of the data range

| K | candidates per iteration | record read | GAS MB | sessions/q | cluster hits/q | candidates/q | neighbors/q | ms | speedup over K=1 (1 per iteration) | speedup over K=1 (same loop) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | no | 37.4 | 11.95 | 20.00 | 20.0 | 15.27 | 0.1449 | 1.00 | 1.00 |
| 1 | 1 | yes | 37.4 | 11.95 | 20.00 | 20.0 | 15.27 | 0.1877 | 0.77 | 0.77 |
| 1 | 4 | no | 37.4 | 11.95 | 20.00 | 20.0 | 15.27 | 0.1140 | 1.27 | 1.00 |
| 4 | 1 | no | 9.4 | 9.78 | 10.33 | 41.3 | 15.27 | 0.1372 | 1.06 | 1.06 |
| 4 | 4 | no | 9.4 | 9.78 | 10.33 | 41.3 | 15.27 | 0.1038 | 1.40 | 1.10 |
| 4 | 4 | yes | 9.4 | 9.78 | 10.33 | 41.3 | 15.27 | 0.1188 | 1.22 | 0.96 |
| 8 | 1 | no | 4.7 | 8.26 | 8.44 | 67.5 | 15.27 | 0.1402 | 1.03 | 1.03 |
| 8 | 4 | no | 4.7 | 8.26 | 8.44 | 67.5 | 15.27 | 0.1018 | 1.42 | 1.12 |
| 8 | 4 | yes | 4.7 | 8.26 | 8.44 | 67.5 | 15.27 | 0.1139 | 1.27 | 1.00 |
| 16 | 1 | no | 2.3 | 7.18 | 7.48 | 119.7 | 15.27 | 0.1517 | 0.95 | 0.95 |
| 16 | 4 | no | 2.3 | 7.18 | 7.48 | 119.7 | 15.27 | 0.1070 | 1.35 | 1.07 |
| 32 | 1 | no | 1.2 | 6.60 | 6.74 | 215.6 | 15.27 | 0.1798 | 0.81 | 0.81 |
| 32 | 4 | no | 1.2 | 6.60 | 6.74 | 215.6 | 15.27 | 0.1266 | 1.14 | 0.90 |
| 64 | 1 | no | 0.6 | 6.05 | 6.09 | 389.5 | 15.27 | 0.2474 | 0.59 | 0.59 |
| 64 | 4 | no | 0.6 | 6.05 | 6.09 | 389.5 | 15.27 | 0.1706 | 0.85 | 0.67 |

Same input unsorted, K = 1, separate processes: existing rehost kernel 0.1502 ms, OptiX launch 0.3859 ms, software walk of the same tree 0.2067 ms.

## Notes

- Best per workload: uniform 262,144: K = 1 (0.290 ms; 1.17x over OptiX, 1.31x over the software walk). Uniform 16M: K = 4, four per iteration (0.980 ms, 1.08x; 1.91x and 1.45x). Porto: K = 8, four per iteration (0.102 ms; 1.42x over K = 1 one per iteration, 1.12x over K = 1 four per iteration; 3.8x over OptiX, 2.0x over the software walk).
- OptiX and the software walk exist only for K = 1. The OptiX program is our harness one (with its per candidate counter).
- Cluster hits fall far more slowly than K. Uniform 262,144: 21.0, 20.4, 18.3 at K = 1, 4, 8 and 11.6 at K = 64 (sessions 18.5 to 10.5) while candidates go from 21 to 740. Porto falls further (20.0, 10.3, 8.4 hits at K = 1, 4, 8), which goes with its small gain. Reading: boxes grown by r overlap, so a query still meets many of them.
- Record read variant: its point table is in Morton cluster order, not record order, so it differs in layout as well as in the added load. At Porto K = 8 the loop reads the same record once per iteration, twice per cluster.
- The point table (16 bytes per point, 256 MB at 16M) does not shrink with K; only the tree does.
- Task 3 (energy) not run: no workload reaches 1.5x.

## Predictions

Held: H1 to H3, A1, A2, A4, A5, A6, A7 (first part, read against the same loop as the file states), A8, A10.
Missed: A3 (uniform candidates at K = 8 are 146 to 154, predicted 60 to 110; sessions fall by only 1.04 to 1.45x at K = 8, predicted 2 to 4x); A7 second part (Porto K = 64 is 1.5 to 1.7x slower, predicted at least 2x); A9 (record read at K = 1 costs 17% at 262,144, 30% on Porto, 52% at 16M, above the 10 to 40% range; at the best K above 1 it costs 12 to 34%, predicted under 10%).

Raw: written to /dev/shm/fatleaf_raw; deleted after the push at the author's request (2026-12-09).
