# TrueKNN direction, run for real
633. **2026-12-05, tethys GPU 1 (RTX 4090, OptiX only, predictions first): run for real, TrueKNN's final lists depend on the ray direction, for 182 to 7,114 queries per million per direction against +x, and not at the rates F630 worked out.** TrueKNN port plus an observer dump, four builds differing only in the ray direction. 1,000,000 uniform 3D points and 1,000,000 Porto points (2D, z 0), queries = points, K 5 and 50, start radius 0.001834 (uniform) and 0.000009 (Porto), radius doubling.

Queries of 1,000,000 whose final list (sorted distances) differs from the +x run:
| cell | rounds | +y | +z (the port's own) | random | any of the three | F630, fixed radius |
|---|---|---|---|---|---|---|
| uniform K 5 | 5 | 7,046 | 7,114 | 5,661 | 11,336 | 236 |
| uniform K 50 | 6 | 253 | 251 | 182 | 359 | 485 |
| Porto K 5 | 20 | 333 | 268 | 255 | 345 | 292 |
| Porto K 50 | 20 | 3,084 | 1,919 | 1,836 | 3,094 | 991 |
- +x run twice: identical in every cell. All lists full.
- Porto only: 4 to 6 more queries per direction differ in which indices are listed at equal distances.
- Active query counts per round also differ between directions (from round 1 on Porto, round 2 on uniform).
- Likely reason for the gap to F630 (not tested): F630 applied the rule once at one radius; the program stops each query at its own round and keeps what earlier rounds offered.
- Not measured: how many lists are exact in each direction, so no direction is shown better.
Predictions: T1, T2, T6 held. T3 MISSED (uniform K 5 above 5,000). T4 MISSED (uniform K 5 is 48 times F630). T5 half (Porto more at K 50, less at K 5).
Files: ttu/bench/Dir_2/{build.sh,run_direction.py}, direction_summary.json. Builds /dev/shm/tkdir (tethys, third party code, not kept in git).
