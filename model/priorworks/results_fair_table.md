# RT against CLOVER, one table, one timing scope (2026-11-18, scope matched in Phase 12 (predictions_phase12.md part A, commit 9fcc6c3); triton GPU 1, OptiX and plain CUDA only, no TTU code)

**Corrected 2026-12-03 (F516).** The RTNN columns (time, host time, exactness) for Gowalla, Glove 3D and Manuscript were rerun on comma separated copies of the three files. The earlier values were of (x, 0, 0) data (F604); they are kept at the end of this file. All other columns are the 2026-11-18 measurements. The rerun is on driver 580.196.11 (the rest on the 580.178 / 580.196.07 era driver): four unaffected cells rerun beside it are 1 to 3 percent below the table (3DRoad K 5 35.1 against 35.9, uniform 1M K 50 44.7 against 46.3, bunny K 128 61.6 against 62.0, dragon K 50 74.9 against 75.7), so the new cells are used as comparable.

Predictions: predictions_phase11.md part B (commit 4e9f485), written before any run. Raw (private): notes/q40. Scripts: fair_prep.py (radii, in this directory), fair_table.py (this table); orchestrator and RTNN checker are in notes (private).
Methods: CLOVER hubs and warpwise (github.com/ampslab/clover-knn 03cfaa2, own timer); RTNN knn mode (K is a compile time macro, one build per K; radius = smallest radius at which 99 percent of 3,000 sampled queries have K other points inside, so about 1 percent of lists are short by construction); TrueKNN = the TrueKNN sample program of the Arkade/OWL tree, total time of its rounds as it prints it (one run per cell).
Datasets as F207 and F237 (the Arkade sets as the repo preprocessing gives them; RTNN reads the whole Arkade file, which carries 10,000 appended query rows, 0.8 percent more points). Every point is a query for hubs, RTNN and TrueKNN. Warpwise: 10,000 random queries scaled linearly to all points (checked on bunny in F227: within 6 percent).
One timing scope for every method (device scope): data already on the device, index or BVH build plus search, no host set up, no result copy. Time in ms. Host time is a separate column group.
Device scope: hubs and warpwise = CLOVER's own span (device synchronized, includes hubs' index build; read from the source: the span starts after its point and query copies and the result stays on the device; a rerun of all 24 hubs cells with the same build plus a host timer agrees with the F245 numbers, median ratio 1.00, range 0.95 to 1.11; warpwise 0.97 to 1.00); warpwise = 10,000 random queries scaled linearly to all points (checked on bunny in F227: within 6 percent). RTNN knn mode = query sort + create and upload geometry + search compute (its own timers, median of 3, as F245). TrueKNN = BVH build + every round's launch + every round's refit, each device synchronized, from the original sample with timers added (a copy; the only change is the timers and one output line; rounds and radii are the same as the unmodified sample's; 1 run per cell, so run to run spread, 1 to 9 percent against F245's total, is not known beyond that).
Host columns: hubs and warpwise = host wall time of CLOVER's whole call (allocation, host to device copies, search, result copy back to the host; median of reps, the first rep includes CUDA context start up; warpwise for its 10,000 queries, not scaled); RTNN = its printed total search time minus the three device timers (almost all of it the result copy to the host, K x N x 4 bytes); TrueKNN = the loop total the sample prints minus the device scope, which is the host scan of the managed frame buffer after every round (measured separately: it equals the host part to within 1 percent) plus parameter updates. "TrueKNN printed total" is the old scope (build + whole round loop) of the same run.
Datasets as F207 and F237 (the Arkade sets as the repo preprocessing gives them; RTNN reads the whole Arkade file, which carries 10,000 appended query rows, 0.8 percent more points). Every point is a query for hubs, RTNN and TrueKNN. RTNN radius = smallest radius at which 99 percent of 3,000 sampled queries have K other points inside, so about 1 percent of lists are short by construction. RTNN knn mode excludes coincident points (exact only under that convention). hubs cannot answer a query subset (F237). TrueKNN exactness is not reported in this public file.
Exactness: share of 5,000 sampled queries whose list is exactly the K nearest by distance (kd tree, float32 points as double, tolerance 1e-6 relative, equal distance ties are not errors). hubs: query point counts as one of the K. RTNN: column "coincident points excluded" scores that convention (truth = K nearest points at distance above 0), "coincident points count" scores the K nearest other points by index; they agree where there are no duplicates (share of sampled queries with a duplicate: 3DRoad 16 to 18 percent, Porto 25, Gowalla 4.8, Glove 3D 1.5, Manuscript 1.0, others 0; the three Arkade values corrected 2026-12-03). Warpwise: CLOVER's own check of 300 sampled queries.

| dataset | N | K | hubs | warpwise (scaled) | RTNN knn | TrueKNN (device) | fastest | hubs host | warpwise host (10,000 q) | RTNN host | TrueKNN host | TrueKNN printed total (old scope) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3DRoad | 434874 | 5 | 34.1 | 9140 | 35.9 | 54.4 | hubs | 43.8 | 354.6 | 3.5 | 33.4 | 87.8 |
| 3DRoad | 434874 | 50 | 31.3 | 10244 | 44.5 | 218.9 | hubs | 116.1 | 371.5 | 33.9 | 202.9 | 421.9 |
| 3DRoad | 434874 | 128 | 34.5 | 15457 | 71.9 | 2477.1 | hubs | 242.9 | 511.4 | 85.6 | 508.5 | 2985.6 |
| Porto 1M | 1000000 | 5 | 93.0 | 47941 | 85.5 | 878.4 | RTNN | 111.8 | 626.0 | 8.0 | 142.2 | 1020.6 |
| Porto 1M | 1000000 | 50 | 95.9 | 54400 | 827.2 | 3199.2 | hubs | 293.0 | 677.8 | 77.6 | 946.3 | 4145.5 |
| Porto 1M | 1000000 | 128 | 116.5 | 81467 | 3957.0 | 10137.2 | hubs | 580.2 | 968.4 | 199.0 | 2110.9 | 12248.1 |
| uniform 1M | 1000000 | 5 | 89.6 | 49546 | 37.5 | 34.6 | TrueKNN | 109.0 | 622.9 | 7.9 | 29.3 | 63.9 |
| uniform 1M | 1000000 | 50 | 105.8 | 55220 | 46.3 | 1448.4 | RTNN | 291.6 | 683.5 | 77.2 | 264.1 | 1712.5 |
| uniform 1M | 1000000 | 128 | 129.8 | 83154 | 79.0 | 6108.5 | RTNN | 606.5 | 966.9 | 198.3 | 662.0 | 6770.6 |
| bunny | 362272 | 5 | 29.6 | 6422 | 34.8 | 75.8 | hubs | 38.4 | 322.2 | 3.2 | 45.3 | 121.2 |
| bunny | 362272 | 50 | 30.8 | 7393 | 39.3 | 514.3 | hubs | 100.1 | 347.4 | 29.0 | 337.2 | 851.5 |
| bunny | 362272 | 128 | 33.1 | 11308 | 62.0 | 2709.4 | hubs | 208.6 | 451.7 | 71.7 | 814.3 | 3523.7 |
| dragon | 3609600 | 5 | 319.6 | 660171 | 53.4 | 305.7 | RTNN | 390.5 | 1967.0 | 28.3 | 396.9 | 702.6 |
| dragon | 3609600 | 50 | 399.4 | 750762 | 75.7 | 6483.8 | RTNN | 1038.9 | 2207.6 | 276.8 | 5015.4 | 11499.2 |
| dragon | 3609600 | 128 | 496.0 | 1126316 | 181.8 | 44667.7 | RTNN | 2065.4 | 3245.6 | 719.7 | 11095.3 | 55763.0 |
| Gowalla | 1280969 | 5 | 104.7 | 81620 | 151.5 | 253.8 | hubs | 134.5 | 778.9 | 10.3 | 61.8 | 315.6 |
| Gowalla | 1280969 | 50 | 112.0 | 92221 | 324.7 | 3695.8 | hubs | 360.7 | 865.8 | 99.5 | 367.5 | 4063.3 |
| Gowalla | 1280969 | 128 | 135.1 | 136863 | 843.4 | 13577.3 | hubs | 743.5 | 1228.9 | 252.4 | 913.6 | 14490.9 |
| Glove 3D | 1193514 | 5 | 121.6 | 71279 | 92.3 | 72.8 | TrueKNN | 145.2 | 730.5 | 9.5 | 36.1 | 108.9 |
| Glove 3D | 1193514 | 50 | 151.2 | 80049 | 715.5 | 892.7 | hubs | 383.5 | 818.7 | 93.2 | 325.8 | 1218.5 |
| Glove 3D | 1193514 | 128 | 206.0 | 120636 | 2210.9 | 8062.9 | hubs | 765.6 | 1146.8 | 234.5 | 822.0 | 8884.9 |
| Manuscript | 2155617 | 5 | 164.6 | 236923 | 47.3 | 74.9 | RTNN | 207.9 | 1247.7 | 17.0 | 62.1 | 137.0 |
| Manuscript | 2155617 | 50 | 214.7 | 267209 | 55.1 | 1730.8 | RTNN | 600.9 | 1387.0 | 166.4 | 564.0 | 2294.8 |
| Manuscript | 2155617 | 128 | 265.6 | 405864 | 77.3 | 20315.2 | RTNN | 1277.9 | 2026.0 | 426.1 | 1422.4 | 21737.6 |

Exactness (as F245; the Gowalla, Glove 3D and Manuscript RTNN columns are from 2026-12-03):

| dataset | K | hubs exact | warpwise wrong in 300 | RTNN exact (coincident points excluded) | RTNN exact (coincident points count) | RTNN short lists |
|---|---|---|---|---|---|---|
| 3DRoad | 5 | 100.00 % | 0 | 98.94 % | 83.18 % | 1.06 % |
| 3DRoad | 50 | 100.00 % | 0 | 99.20 % | 81.80 % | 0.80 % |
| 3DRoad | 128 | 100.00 % | 0 | 99.22 % | 81.32 % | 0.78 % |
| Porto 1M | 5 | 100.00 % | 0 | 98.72 % | 74.26 % | 1.28 % |
| Porto 1M | 50 | 100.00 % | 0 | 98.64 % | 73.50 % | 1.36 % |
| Porto 1M | 128 | 100.00 % | 0 | 99.02 % | 74.44 % | 0.98 % |
| uniform 1M | 5 | 100.00 % | 0 | 98.76 % | 98.76 % | 1.24 % |
| uniform 1M | 50 | 100.00 % | 0 | 99.34 % | 99.34 % | 0.66 % |
| uniform 1M | 128 | 100.00 % | 0 | 99.20 % | 99.20 % | 0.80 % |
| bunny | 5 | 100.00 % | 0 | 98.82 % | 98.82 % | 1.18 % |
| bunny | 50 | 100.00 % | 0 | 99.32 % | 99.32 % | 0.68 % |
| bunny | 128 | 100.00 % | 0 | 99.08 % | 99.08 % | 0.92 % |
| dragon | 5 | 100.00 % | 0 | 98.70 % | 98.70 % | 1.30 % |
| dragon | 50 | 100.00 % | 0 | 98.84 % | 98.84 % | 1.16 % |
| dragon | 128 | 100.00 % | 0 | 98.74 % | 98.74 % | 1.26 % |
| Gowalla | 5 | 100.00 % | 0 | 98.82 % | 93.84 % | 1.18 % |
| Gowalla | 50 | 100.00 % | 0 | 98.88 % | 94.00 % | 1.12 % |
| Gowalla | 128 | 100.00 % | 0 | 98.82 % | 93.84 % | 1.18 % |
| Glove 3D | 5 | 100.00 % | 0 | 98.98 % | 97.32 % | 1.02 % |
| Glove 3D | 50 | 100.00 % | 0 | 99.02 % | 96.92 % | 0.98 % |
| Glove 3D | 128 | 100.00 % | 0 | 98.90 % | 97.52 % | 1.10 % |
| Manuscript | 5 | 100.00 % | 0 | 99.04 % | 98.30 % | 0.96 % |
| Manuscript | 50 | 100.00 % | 0 | 98.88 % | 97.90 % | 1.12 % |
| Manuscript | 128 | 100.00 % | 0 | 98.82 % | 97.70 % | 1.18 % |

Fastest label changed by the scope (old TrueKNN total -> device scope): 2 of 24 cells: uniform 1M K 5: RTNN to TrueKNN; Glove 3D K 5: RTNN to TrueKNN (corrected 2026-12-03)

## Predictions scored
Rescored 2026-12-03 with the corrected cells.
B1 hubs fastest or within 2 times of the fastest of the three (hubs, RTNN, TrueKNN) on at least 18 of 24 cells: **MISSED (16 of 24; 16 also with the old TrueKNN total).** Misses: uniform 1M K 5 and 50, dragon at all K, Manuscript at all K.
B2 RTNN beats hubs only on dragon at K 5 and 50 and on at most two other cells at K 5 and 50, and hubs beats RTNN on every dataset at K 128 including dragon: MISSED. RTNN is faster than hubs on 11 cells: dragon, uniform 1M and Manuscript at all K, Porto K 5, Glove 3D K 5.
B3 RTNN exact on every cell, hubs 100 percent, warpwise 0 wrong: PARTLY. hubs and warpwise held. RTNN is exact only when coincident points are excluded: 98.6 to 99.3 percent of sampled queries, the rest being the 0.7 to 1.4 percent short lists of the 99 percent radius, on all eight sets; counting coincident points as neighbours it is 74 to 98 percent on the sets with duplicates.
B4 TrueKNN does not finish within 300 s on at least 4 cells: MISSED, every cell finished (slowest dragon K 128, 61 s).
B5 RTNN fails at K 128 on some dataset: MISSED, it ran everywhere.

## Reading (scope matched; rewritten 2026-12-03)
- hubs, a pruned linear scan on the GPU, is the fastest or within 2 times of the fastest in **16 of 24** cells, 100 percent exact, and costs almost nothing more at K 128 (1.0 to 1.7 times K 5). Misses: uniform 1M K 5 and 50 (2.6, 2.3 times), dragon at all K (6.0, 5.3, 2.7), Manuscript at all K (3.5, 3.9, 3.4).
- Fastest label over the 24 cells: hubs 13, RTNN 9, TrueKNN 2 (uniform 1M K 5, Glove 3D K 5).
- RTNN beats hubs on 11 cells. On dragon, uniform 1M and Manuscript it is 1.6 to 6 times faster at all K. Where it loses: Porto K 50 and 128 (8.6 and 34 times), Gowalla (1.5, 2.9, 6.2), Glove 3D K 50 and 128 (4.7, 10.7). Manuscript's RTNN time is mostly its fixed query sort (about 40 of 47 to 77 ms).
- TrueKNN (device scope) is faster than hubs on four K 5 cells (uniform 1M 0.39 of hubs, Manuscript 0.46, Glove 3D 0.60, dragon 0.96) and 5.9 to 100 times slower at K 50 and 128.
- Host time: RTNN's host part (3 to 720 ms) is larger than its device time on eight cells. Adding each method's host part would flip 6 cells to RTNN (3DRoad and bunny at all K); that comparison favors RTNN by construction and is used for no conclusion.
- Warpwise is far slower than the best method everywhere (device scope).
- Caveats: one GPU; one run for TrueKNN; RTNN radius chosen to give 99 percent of queries K points; hubs answers all points only; the nine corrected cells were measured two weeks after the rest, on a newer driver.

## The 2026-12-03 rerun (predictions_rtnn_comma.md, committed first)
Same builds, flags, radii and timers as the original run; 3 timing runs and 1 observer run per cell. Conversion: spaces replaced by commas, text otherwise identical (round trip equals the source). Load check: in every cell, all points and all queries RTNN built equal the source file parsed independently, as float32. Exactness: 5,000 sampled queries against a kd tree built from the source file.
- P1 load check passes: HELD (13 of 13 cells, including the controls).
- P2 exact at least 98 percent: HELD (98.8 to 99.0).
- P3 measured search over the v2 value between 0.5 and 5: HELD (1.05 to 3.11).
- P4 Manuscript and Glove 3D at least 3 times faster than the invalid numbers, Gowalla 1.5: MISSED on one cell (Manuscript K 5, 2.6 times); the rest held.
- P5 RTNN beats hubs on Manuscript at all K and the count falls to 15 to 18: HELD (16).

Invalid values replaced (RTNN knn ms; data was (x, 0, 0)):

| dataset | N | K | hubs | warpwise (scaled) | RTNN knn | TrueKNN (device) | fastest | hubs host | warpwise host (10,000 q) | RTNN host | TrueKNN host | TrueKNN printed total (old scope) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gowalla | 1280969 | 5 | 104.7 | 81620 | 261.8 | 253.8 | hubs | 134.5 | 778.9 | 11.8 | 61.8 | 315.6 |
| Gowalla | 1280969 | 50 | 112.0 | 92221 | 856.0 | 3695.8 | hubs | 360.7 | 865.8 | 111.6 | 367.5 | 4063.3 |
| Gowalla | 1280969 | 128 | 135.1 | 136863 | 2606.6 | 13577.3 | hubs | 743.5 | 1228.9 | 280.1 | 913.6 | 14490.9 |
| Glove 3D | 1193514 | 5 | 121.6 | 71279 | 1809.0 | 72.8 | TrueKNN | 145.2 | 730.5 | 11.0 | 36.1 | 108.9 |
| Glove 3D | 1193514 | 50 | 151.2 | 80049 | 4685.8 | 892.7 | hubs | 383.5 | 818.7 | 104.4 | 325.8 | 1218.5 |
| Glove 3D | 1193514 | 128 | 206.0 | 120636 | 7670.7 | 8062.9 | hubs | 765.6 | 1146.8 | 259.7 | 822.0 | 8884.9 |
| Manuscript | 2155617 | 5 | 164.6 | 236923 | 121.2 | 74.9 | TrueKNN | 207.9 | 1247.7 | 19.7 | 62.1 | 137.0 |
| Manuscript | 2155617 | 50 | 214.7 | 267209 | 354.4 | 1730.8 | hubs | 600.9 | 1387.0 | 190.4 | 564.0 | 2294.8 |
| Manuscript | 2155617 | 128 | 265.6 | 405864 | 1019.7 | 20315.2 | hubs | 1277.9 | 2026.0 | 457.4 | 1422.4 | 21737.6 |
