# Predictions: Fat Leaf cluster packing and the record table (FatLeaf_1; triton RTX 6000 Ada GPU 1; written BEFORE any run of this study, 2026-12-09)

Kernel: the rehosted RT unit radius search (loop of sessions with an inline distance test). Code ttu/bench/FatLeaf_1/.

**A fact known before any run.** The F719 / F575 baseline kernel (--recpts, fix 3) already never reads the 8 byte records: it computes the point table address from the answer's record pointer (table + 2 x (pointer - record base)). The "second pointer chase" is already gone in the baseline. So the comparison with and without the record read is made by ADDING a read: a variant that loads the record's word 0 (cluster id) and indexes a point table kept in Morton cluster order.

## Task 1: does the unit read the record contents?
Small custom primitive GAS, records overwritten with a sentinel, BVH nodes untouched, per session answer words traced.
- H1 (95): every traced answer word of every lane is identical with records intact and records poisoned (pointer, run count, order, number of sessions).
- H2 (97): no fault and no hang; the neighbor lists (ids come from the point table) stay exact.
- H3 (99): the rest of the GAS is byte identical before and after the poisoning.

## Task 2: cluster leaves
N data points sorted by 3D Morton code, K consecutive points per cluster, one box (bounds of the K points grown by r) per cluster. Kernel loops over count x K points per answer. Time = warm median of 10 launches. Speedup is against K = 1 of the same kernel.
- A1 (95): every configuration returns the exact CPU neighbor sets on every query.
- A2: K = 1 of this builder is byte for byte the existing rehost build, and its time is within 5 percent of F719 (uniform 262,144: 0.30 ms; 16M: 1.06 ms) and F717 Porto (0.149 ms) (75). Morton sorting the input moves K = 1 time by under 10 percent (70: record order already is a spatial order).
- A3 candidates per query rise steeply with K on all three workloads: uniform about 22 at K = 1, 60 to 110 at K = 8, 250 or more at K = 64 (80). Sessions per query fall by less than the candidates rise (K = 8: 2 to 4 times fewer sessions) (70).
- A4 GAS size falls about 1/K (80): 16M points about 600 MB at K = 1, under 100 MB from K = 8.
- A5 uniform 262,144 (all in L2): no K gives more than 1.2 times speedup over K = 1 (80). K = 16 and larger are slower than K = 1 (75).
- A6 uniform 16M (tree spills L2): best K is 4 or 8; speedup 1.0 to 1.4 (65). Speedup above 1.5: 15 percent. K = 64 is slower than K = 1 (70).
- A7 Porto 1M: no K gives more than 1.15 times speedup (75); K = 64 is at least 2 times slower (60).
- A8 four candidates per iteration (quad) beats one candidate per iteration (sched) at every K >= 8 on all three (80).
- A9 reading the record (record table variant) at K = 1 costs 10 to 40 percent more time than computing the address, more on 16M than on 262,144 (65). At the best K above 1 it costs under 10 percent (60).
- A10 no workload reaches 1.5 times speedup, so Task 3 (energy) is not run (75).
