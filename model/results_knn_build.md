# Tree build time of the three exact kNN versions on Porto (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

Predictions: predictions_knn_build.md. Code: ttu/bench/Knn_4 (run.py, gap.py). Porto 1M points, 65,536 queries, 11 rounds (11 trees of 1M boxes), K 16, ray +x. Raw (private): raw/knnx (bb_*).
Versions as F571 (fixedgu, fixedreggu, ours), with timers added in the build phase. Stage 0, hit and miss variants and first block passed on the new binary. All lists 0 wrong against CPU exact. No fault, no hang.

**Build input is identical.** Temporary size, output size and a hash of the box buffer are equal in every round across all 18 processes. Build options are the same in the sources. Nothing to make identical, so the F571 totals were not rerun.

## 11 trees, ms, median of 30 warm searches (three processes of 11 per version and mode, interleaved, one session)
| mode | version | box kernel | memory calls before the build | optixAccelBuild + sync | free temp | tree build (min to max) |
|---|---|---|---|---|---|---|
| whole search | program | 0.36 | 2.72 | 14.95 | 0.93 | 18.96 (18.60 to 19.92) |
| whole search | register heap program | 0.37 | 5.00 | 15.21 | 0.95 | 21.73 (20.91 to 22.32) |
| whole search | ours | 0.43 | 7.44 | 15.03 | 0.98 | 24.39 (23.13 to 25.73) |
| trees alone | program | 0.54 | 13.20 | 15.06 | 0.98 | 29.84 (29.17 to 31.17) |
| trees alone | register heap program | 0.55 | 13.71 | 15.52 | 0.98 | 30.61 (29.15 to 31.33) |
| trees alone | ours | 0.54 | 13.79 | 15.39 | 0.99 | 30.77 (28.90 to 32.39) |

Whole search totals in this session (with the added timers), program / register heap / ours: 33.21 / 32.84 / 31.54.

## Idle wait after each tree (program only, trees alone, 11 trees, median of 30)
| wait per tree ms | size query | temp alloc | output alloc | memory calls | tree build |
|---|---|---|---|---|---|
| 0 | 0.05 | 11.05 | 2.39 | 13.78 | 31.01 |
| 1 | 0.05 | 2.70 | 0.78 | 3.52 | 20.17 |
| 2 | 0.05 | 0.86 | 0.66 | 1.57 | 18.05 |
| 4 | 0.04 | 0.86 | 0.66 | 1.56 | 17.82 |
| 8 | 0.04 | 0.88 | 0.66 | 1.59 | 18.59 |

## Reading
- The extra build time is a wait inside cudaMalloc (mostly the temporary buffer) for about 1 ms of work left over from the tree before. Anything that runs between two trees hides it. What that work is: not known (the free of the previous temporary buffer is a guess, not tested).
- In the search, the less a version does between two trees, the more of the wait it pays. Search launches are about 13, 10 and 4 ms (F571) and memory calls 2.7, 5.0, 7.4. So ours pays most because it is fastest between trees, not because it builds a different tree. This is also where part of the F571 saving went.
- Estimate, not measured: allocating the tree buffers once, before the timed region, would remove the wait from all three. Not done (a host change to all three).

## Predictions
B1, B2 (within 0.93), B3, B4, B5, G1, G2 HELD.
