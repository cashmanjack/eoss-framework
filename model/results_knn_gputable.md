# Exact kNN end to end, our point table on the GPU (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

Predictions: predictions_knn_gputable.md. Code: ttu/rehost/rtnn_e2e.h, ttu/bench/Knn_3. Raw (private): local scratch raw/knnx. K 16, ray +x. **Uniform**: 262,144 points, queries = points, start radius 0.0125.
**Porto**: 1,000,000 points, first 65,536 as queries, start radius 4.29e-6.

Change, our host path only: a plain CUDA kernel builds the point table; after each launch a plain CUDA kernel applies the stop rule, keeps finished lists on the GPU and leaves one status word per active query,
which is all that is downloaded per round; the final lists (128 bytes per query) are downloaded once. The search kernel, traversal group and both OptiX programs are unchanged.
Checks: stage 0 for the new binary (12 and 10 cases); GPU table equal to a CPU built table byte for byte in the untimed runs; hit and miss inputs equal between the compact and base builds; first block of 128 queries; 0 wrong.

## Whole search (ms, median of 10 warm searches, session 1)
| | program, uniform | register heap, uniform | ours, uniform | program, Porto | register heap, Porto | ours, Porto |
|---|---|---|---|---|---|---|
| point table | none | none | 0.04 | none | none | 0.68 |
| extra OptiX launch | none | none | 0.17 | none | none | 0.53 |
| search launches | 13.85 | 3.87 | 1.34 | 12.90 | 9.57 | 4.24 |
| downloads | 3.67 | 3.60 | 1.97 | 1.24 | 1.23 | 0.63 |
| other host work (setup, upload, stop rule) | 4.77 | 4.55 | 4.66 | 6.68 | 6.67 | 7.03 |
| **total without tree builds** | **22.46** | **12.04** | **8.19** | **20.83** | **17.45** | **13.11** |
| tree builds | 2.42 | 2.41 | 2.31 | 18.60 | 19.32 | 19.86 |
| **total** | **24.85** | **14.45** | **10.48** | **39.42** | **36.77** | **32.97** |
| wrong against CPU exact | 0 | 0 | 0 | 0 | 0 | 0 |

Rows are medians per phase, so they need not add exactly to the totals. Session 2 totals (program, register heap, ours): uniform 23.93, 14.77, 10.40; Porto 39.50, 36.79, 33.11. Ranges of the 10 totals do not overlap
between ours and the register heap program in either session. Our downloads include the GPU time of the stop rule and gather kernel.
Against F565 for ours: uniform 26.56 to 10.48, Porto 90.72 to 32.97 (point table 58.83 to 0.68).

## What the win does and does not show
- **The host paths are not equal.** The OptiX programs still download the whole heap and run the stop rule on the host every round. Estimate, not measured: with our download plus host stop rule times in place of
  theirs, the register heap program would be near 10.8 ms on uniform (ours 10.5) and 35.2 on Porto (ours 33.0). The uniform win would then be close to nothing.
- On Porto tree builds are 60 % of our total and are the same work in all three.
- Our search launches are 2.9 (uniform) and 2.3 (Porto) times shorter than the register heap program's.
- **Not explained:** our setup and upload on Porto rose from 1.44 ms (F565) to 6.70. The two OptiX programs have 5.43 there, about 0.5 ms a round on both inputs. Not measured why. A guess only: the 59 ms CPU table
  used to hide work left over after each tree build.

## Predictions scored
G1 HELD. G2 HELD. T1: uniform 0.04, predicted 0.1 to 1.0, MISSED (lower); Porto HELD. T2 HELD. T3: uniform HELD; Porto 7.03, predicted 1.5 to 4, MISSED. T4 HELD. T5 HELD in session 1; in session 2 Porto is 33.11,
0.11 above the range. T6 HELD (largest difference 3.5 %).

## Four candidates per lane per inner iteration (task 4; predictions_knn4.md)
build_rtnn.py --knn4: each iteration loads up to 4 point table entries (each load and each insert guarded by its own validity predicate), computes the 4 distances, then runs the 4 inserts in table order. Same
traversal group. New check_seq rules (loads, predicates, point registers). The kernel template grew (nanosleep padding 160 to 520) so that four inserts fit; base and 4 wide below share that host binary.
Checks: check_seq and stage 0 for both builds (22 cases each); every output word (offered count, sessions, 16 ids, 16 distances) equal to the base on a one warp hit input (594 offered), a far input (1.00 sessions
per query; it is still offered 2,424 points, so not a pure miss) and 4,096 hit queries (72,770 offered); first block of 128 queries; 0 wrong of 262,144 and 65,536. Session cycles were not compared (this build
records none).

Medians of 10 warm searches, ms; two passes, base then 4 wide:

| | uniform base | uniform 4 wide | Porto base | Porto 4 wide |
|---|---|---|---|---|
| search launches, pass 1 / 2 | 1.341 / 1.350 | 1.382 / 1.387 | 4.241 / 4.259 | 4.136 / 4.142 |
| total, pass 1 / 2 | 10.61 / 10.46 | 10.52 / 10.50 | 34.63 / 33.16 | 34.52 / 33.21 |

Search launches: uniform 3 % slower, Porto 2.5 to 3 % faster. Totals do not change beyond run to run noise (Porto pass 1 had slow tree builds, 21.5 ms in both). Not adopted as the default. Why it gains so
little is a reading of the code, not measured: the inserts stay serial and all four are issued even when their candidates are absent.
H1 HELD. H2 HELD (1.03). H3 HELD (0.97). H4 HELD.
