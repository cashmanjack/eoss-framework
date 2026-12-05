# Zero length rays: does the offered set depend on direction? (2026-12-04, tethys, RTX 4090 GPU 1). Predictions in predictions.md
OptiX only (ttu/bench/Dir_1), custom boxes of half width r around 1,000,000 points, every point queried, directions +x, +y, +z, one random per query; +x repeated (identical). Intersection program call = box offered, as in F620.
uni1m uniform in a cube; porto1m is flat (all z equal). r = the 99th percentile radius for K. CPU control of the in box count, 500 queries per cell: 0 mismatches (first version of the control was wrong on Porto, its prefilter ignored float rounding).

Queries (of 1,000,000) whose set differs in at least one of +y, +z, random against +x:
| cell | offered | inside the primitive's own box | within r | TrueKNN style 5 list | 50 list | 5 list "done" changes | 50 list "done" |
|---|---|---|---|---|---|---|---|
| uniform r(5) | 287,605 | 0 | 0 | 236 | (a) | 12 | 13 |
| uniform r(50) | 858,308 | 0 | 0 | 0 | 485 | 0 | 3 |
| Porto r(5) | 546,358 | 0 | 0 | 292 | 4,367 (a) | 82 | 270 |
| Porto r(50) | 941,404 | 0 | 0 | 82 | 991 | 20 | 66 |
(a) fewer than 50 candidates for many queries, so the list is most of the offered set.
- Offered beyond the primitive's own box (the builder's rounded boxes plus the test's slack): 11 and 10 percent of own box hits on uniform, 3 and 2 percent on Porto. On Porto K 50, +z offers 17 percent fewer of these than +x.
- Mappings with a distance recheck (Arkade, kNN program, RTNN precise mode): the within r set never changed, so their answers cannot depend on direction here.
- RTNN partitioned radius mode: its explicit box test accepts only points inside the box, which never changed (read from source plus the in box column, not run).
- TrueKNN (no radius recheck): WOULD get different answers, by applying its rule to the recorded sets: its k list differs between directions for 236 to 991 queries per million (cells with k = K), and whether a query counts as finished differs for 3 to 82. This happens when fewer than k points are within r, so the list is filled from box membership. The program itself was not run with other directions.
Predictions: D1 held, D2 MISSED (29 to 94 percent of queries differ), D3 held, D4 held.
