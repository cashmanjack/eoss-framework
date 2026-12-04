# Predictions: sustained sibling rates and the cause of the loss on divergent rays (2026-12-04, triton, GPU 1, written before these runs)
Known going in: F505/F513 (miss rays, sessions of about 100k cycles) and F535 (hit rays, sessions of a few thousand cycles) used the same measure: sum over SMs of solo span over paired span, ONE session per warp.
So F535 was a short burst. Now: persistent loop kernel, R rays per lane (64; 4 for par:256:s), 72 blocks with only the chosen SMs running, rate = rays over launch time, every ray against OptiX.
Driver ttu/bench/Sus_1/run.py.
E1 Identical hit rays (soup, s = 0), sustained: sibling pair 0.95 to 1.2 SMs, so the 1.37 was a burst effect. (65 percent)
E2 par:256:s identical miss rays, sustained: 0.95 to 1.2, as F505. (80 percent)
E3 Divergent (s = 0.4, 1), sustained: sibling pair below 0.9. (50 percent)
E4 Pair on two TPCs: 1.8 to 2.05 at every level. (80 percent)
Cause test, structure = two identical soup copies, s = 0.1 and 1: the block on the sibling traces (same) the same rays, (rays) other random rays in the same copy, (copy) the same rays moved into the other copy.
E5 Different data (copy) is within 10 percent of same copy: shared or duplicated data is not the cause. (55 percent)
E6 One SM with 10 warps reaches at least 90 percent of its 20 warp rate, and 10 + 10 warps on siblings stay below one SM at 20 warps: the loss comes with two SMs, not with the number of queries. (40 percent)
E7 The unit's L1 sectors per ray in a sibling pair are within 10 percent of solo, and its hit rate within 0.05. (50 percent)
Node state has no counter; the unit's L1 sectors per ray stand in for its misses. An explanation is committed only if a test separates the candidates.
