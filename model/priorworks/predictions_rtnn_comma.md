# RTNN rerun on comma separated copies of the three space separated files (2026-12-03, written before any run)

v2 (model/diag/FORM_v2.md, nothing changed or fitted) applied to the 3D replay counts of model/diag/results_diag_misses.md gives these search compute times before they are measured, so they are a blind check of v2 on 9 cells.

| dataset | K | v2 search ms | hubs ms (measured 2026-11-18) |
|---|---|---|---|
| Gowalla | 5 | 81.9 | 104.7 |
| Gowalla | 50 | 265.2 | 112.0 |
| Gowalla | 128 | 415.3 | 135.1 |
| Glove 3D | 5 | 32.4 | 121.6 |
| Glove 3D | 50 | 331.3 | 151.2 |
| Glove 3D | 128 | 698.5 | 206.0 |
| Manuscript | 5 | 1.1 | 164.6 |
| Manuscript | 50 | 4.8 | 214.7 |
| Manuscript | 128 | 11.5 | 265.6 |

Predictions (RTNN time = sort + geometry + search compute, as the table):
- P1 the load check passes: RTNN's dumped points equal the source points, all of them, as float32.
- P2 exact (coincident points excluded) at least 98 percent of sampled queries on all 9 cells.
- P3 measured search compute over v2 between 0.5 and 5 in all 9 cells (v2 under predicted by up to 5 times on other cells as K grows).
- P4 Manuscript and Glove 3D get at least 3 times faster than the invalid numbers at every K; Gowalla at least 1.5 times faster.
- P5 RTNN beats hubs on Manuscript at all three K; hubs stays within 2 times of the best on at most 2 of the 3 Manuscript cells, so the count falls from 18 of 24 to between 15 and 18.
- Control: four unaffected cells (3DRoad K 5, uniform 1M K 50, bunny K 128, dragon K 50) are rerun, because the driver changed since 2026-11-18. Rule: if all four medians are within 10 percent of the table, the new cells are put into the table as comparable; otherwise the drift is reported beside them.
