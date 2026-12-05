# RTNN settings, BarnesHut startup, leaf slot cost: predictions (2026-12-04, tethys, RTX 4090 GPU 1; written before any run)

## 1. RTNN settings
Clean build (upstream plus compatibility edits only). Settings -p/-s: default (1, 2), (0, 0), (1, 0), (0, 2), and (1, 2) with exact partitioning (-a 0); -m 0 -d 0 held. Uniform 1M, Porto 1M, Gowalla (the fair table's files and radii), K 5, 50, 128, knn mode (the fair table) and radius mode. Time = total search time minus result copy. Exactness on about 5,000 sampled queries against a kd tree.
- S1: (0, 0) is fastest on all three uniform cells, knn mode. (70 percent)
- S2: a partitioned setting is fastest on Porto K 128 and Gowalla K 128. (50 percent)
- S3: GAS sort (-s 2) never beats -s 0 by more than 10 percent with partitioning off. (60 percent)
- S4: Porto K 50 radius mode runs out of memory only with partitioning on. (90 percent)
- S5: knn mode with default (approximate) partitioning is less exact than (0, 0) by over 1 point in some cell. (60 percent)
- S6: the fair table's (0, 0) is within 10 percent of the fastest exact setting in at least 6 of 9 knn cells. (60 percent)

## 2. RT-BarnesHut: the 2.1 s before the first line (our copy with timers)
- B1: OWL context creation (CUDA and OptiX initialisation) is over half. (70 percent)
- B2: module creation is under 50 ms. (80 percent)
- B3: loading the program before its first initializer is under 0.2 s. (75 percent)
No input reading or tree building happens before the first line (source order).

## 3. Leaf slot cost (rehosted search, uniform 1M, all SMs; a fraction f = 0, 1/4, 1/2, 3/4, 1 of leaf slot boxes left in reach, the rest moved away)
- L1: time is linear in leaf slots entered: every point within 10 percent of the fitted line. (65 percent)
- L2: slope 7 to 14 cycles per leaf slot entered per SM at K 50 and 128. (65 percent)
- L3: the slope is at least 1.5 times the node cost of F619 (4.8 and 4.3 cycles, random order). (70 percent)
The slope includes returning the slot's one candidate and resuming; the two cannot be separated.
