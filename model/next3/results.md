# RTNN settings, BarnesHut startup, leaf slot cost: results (2026-12-04, tethys, RTX 4090 GPU 1). Predictions in predictions.md

## 1. RTNN settings
Clean build (upstream plus compatibility edits). Device ms = total search time minus result copy, median of 3; in brackets the share of about 5,000 sampled queries that are exact (knn: the K nearest at distance above 0 within the radius; radius mode: right count, all inside the radius, a weaker check). -m 0 -d 0 held. Columns -p/-s; a0 = exact partitioning. Last two columns: fastest, and fastest among those within 0.2 points of the best exactness.

| mode | data | K | p1 s2 (default) | p0 s0 (fair table) | p1 s0 | p0 s2 | p1 s2 a0 | fastest | fastest exact |
|---|---|---|---|---|---|---|---|---|---|
| knn | uni1m | 5 | 303.4 (99.4%) | 57.1 (100.0%) | 302.0 (99.2%) | 57.5 (100.0%) | 303.2 (100.0%) | p0s0 | p0s0 |
| knn | uni1m | 50 | 2449.9 (100.0%) | 66.3 (100.0%) | 2447.3 (100.0%) | 67.4 (100.0%) | 2437.7 (100.0%) | p0s0 | p0s0 |
| knn | uni1m | 128 | 5920.0 (100.0%) | 100.7 (100.0%) | 5917.4 (100.0%) | 105.9 (100.0%) | 5924.9 (100.0%) | p0s0 | p0s0 |
| knn | porto1m | 5 | 94.4 (100.0%) | 110.3 (100.0%) | 103.0 (100.0%) | 103.4 (100.0%) | 94.2 (100.0%) | p1s2a0 | p1s2a0 |
| knn | porto1m | 50 | failed | 829.6 (100.0%) | failed | 723.9 (100.0%) | failed | p0s2 | p0s2 |
| knn | porto1m | 128 | 861.2 (100.0%) | 3595.1 (100.0%) | 1085.4 (100.0%) | 3196.2 (100.0%) | 1364.5 (100.0%) | p1s2 | p1s2 |
| knn | gowalla | 5 | 153.6 (100.0%) | 162.5 (100.0%) | 160.8 (100.0%) | 156.0 (100.0%) | 153.1 (100.0%) | p1s2a0 | p1s2a0 |
| knn | gowalla | 50 | 273.3 (100.0%) | 328.6 (100.0%) | 301.6 (100.0%) | 324.6 (100.0%) | 327.8 (100.0%) | p1s2 | p1s2 |
| knn | gowalla | 128 | 512.1 (99.9%) | 657.0 (100.0%) | 552.2 (100.0%) | 647.4 (100.0%) | 620.3 (100.0%) | p1s2 | p1s2 |
| radius | uni1m | 5 | 283.4 (100.0%) | 56.6 (100.0%) | 282.5 (100.0%) | 57.2 (100.0%) | 283.3 (100.0%) | p0s0 | p0s0 |
| radius | uni1m | 50 | 2432.4 (100.0%) | 59.1 (100.0%) | 2429.6 (100.0%) | 60.0 (100.0%) | 2435.2 (100.0%) | p0s0 | p0s0 |
| radius | uni1m | 128 | 5877.4 (100.0%) | 63.6 (100.0%) | 5883.1 (100.0%) | 64.2 (100.0%) | 5883.9 (100.0%) | p0s0 | p0s0 |
| radius | porto1m | 5 | 59.0 (100.0%) | 68.5 (100.0%) | 59.0 (100.0%) | 68.5 (100.0%) | 58.8 (100.0%) | p1s2a0 | p1s2a0 |
| radius | porto1m | 50 | failed | 81.4 (100.0%) | failed | 80.9 (100.0%) | failed | p0s2 | p0s2 |
| radius | porto1m | 128 | 74.5 (100.0%) | 92.9 (100.0%) | 74.8 (100.0%) | 89.8 (100.0%) | 74.5 (100.0%) | p1s2 | p1s2 |
| radius | gowalla | 5 | 65.2 (100.0%) | 68.8 (100.0%) | 64.0 (100.0%) | 69.1 (100.0%) | 65.2 (100.0%) | p1s0 | p1s0 |
| radius | gowalla | 50 | 89.5 (100.0%) | 91.2 (100.0%) | 96.6 (100.0%) | 91.0 (100.0%) | 90.0 (100.0%) | p1s2 | p1s2 |
| radius | gowalla | 128 | 105.7 (100.0%) | 110.7 (100.0%) | 107.1 (100.0%) | 108.6 (100.0%) | 106.5 (100.0%) | p1s2 | p1s2 |

- The CLOVER fair table ran RTNN knn mode with -p 0 -s 0 -m 0 -d 0 in every cell.
- p0 s0 over the fastest measured exact setting, knn: uniform 1.00 (all K); Porto 1.17, 1.16, 4.2; Gowalla 1.06, 1.20, 1.19 to 1.28 (K 5, 50, 128).
- Scaling the table's RTNN times (another GPU) by these ratios would change no cell's winner against hubs. Ratios across GPUs are an assumption, not measured.
- Partitioning on uniform data is 5 to 59 times slower in knn mode and 5 to 92 times in radius mode: the time is in the "sort and/or partition queries" timer (2,426 of 2,513 ms at K 50 knn).
- Porto K 50 runs out of device memory with every partitioned setting, both modes, also with a forced batch count of 1 to 4 and with -cr 2 to 8. The partitioning grid has over 2 billion cells. With a hand set coarse grid it runs and is exact on the sample: -ac 0 -cr 1: knn 718 ms, radius 42 ms; -cr 0.5: knn 758, radius 39 ms (against p0 s2 724 and 81).

Predictions: S1 held, S2 held, S3 MISSED (Porto K 50 and 128 knn: GAS sort 11 to 13 percent better), S4 held, S5 MISSED (largest deficit 0.8 points, uniform K 5), S6 MISSED (4 of 9).

## 2. RT-BarnesHut: before the first output line (about 2.1 s, same at 100,000 and 1,000,000 bodies)
A copy with timestamp prints; its first line and exit times match the stock program within 20 ms.
| part | seconds |
|---|---|
| process creation to the first initializer | 0.005 |
| zero filling four global arrays of NUM_POINTS = 100,000,000 elements | 1.61 (0.65, 0.65, 0.15, 0.15) |
| CUDA initialisation | 0.23 to 0.24 |
| CUDA context | 0.09 |
| OptiX init and device context | 0.13 to 0.15 |
| OWL module | under 0.001 (no compile here) |
No input reading, tree build or OptiX compile happens before the first line. NUM_POINTS is a compile time constant (GeomTypes.h line 27), independent of the input. A build with it equal to the input size was NOT run.
Predictions: B1 MISSED (context creation is about 0.47 s, 23 percent; I had not considered the globals), B2 held, B3 held.

## 3. Leaf slot cost (rehosted search, uniform 1M, all 128 SMs; fraction of leaf slot boxes in reach 0 to 1)
Nodes visited are the same at every fraction (18.3, 48.6, 83.1). Every case exact against OptiX on the same tree.
| K | order | cycles per leaf slot entered per SM | intercept (cycles per query) | worst point off the line |
|---|---|---|---|---|
| 5 | random / Morton | 11.7 / 10.2 | 272 / 167 | 2 / 4 percent |
| 50 | random / Morton | 11.6 / 11.9 | 545 / 173 | 5 / 20 percent |
| 128 | random / Morton | 11.8 / 12.0 | 871 / 231 | 5 / 27 percent |
- The slope includes leaving the unit, testing the slot's primitives (1.2 to 1.5 per slot on average) and resuming. It is not a bare box cost and cannot be split from the return.
- It is 2.4 to 2.7 times F619's random order node cost at K 50 and 128.
- The intercept holds the nodes plus fixed per query work, so it is not a node cost.
- v3 charges 5.5 per leaf slot and a separate per candidate term; this slope is the sum of what a slot causes here, in a kernel that is not RTNN. v3 unchanged.
Predictions: L1 MISSED on the two Morton cases (the zero leaf point), L2 held, L3 held.

## Limits
One GPU. Part 1: three runs per setting, other flags (gather, sort modes, crRatio) not searched. Part 3: uniform data only.
