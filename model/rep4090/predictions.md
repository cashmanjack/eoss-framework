# Key TTU findings repeated on the RTX 4090 (tethys, GPU 1): predictions and pass rules (2026-12-04, committed before any TTU run of this series)

First: revalidate the driver (580.178.04) by a memdump byte check of the live OptiX traversal group against the Setup_4 dump, and probe_placement. Any difference stops the series.
Tools: triton's drivers (Trav_sem, Pend_1, Cost_2, Cost_3, Sus_1) unchanged, run through small wrappers of ours only to change sizes, block to SM map and output directories. Every build passes check_seq; stage 0 first; stop at any fault, hang or wrong result.
Reduced sizes: (a) all 27 trees, ray flags none only, 100 traversals; (b) root stars e1 to e8 timed, resume words on f1k2 to f1k6, f2k2 to f2k4, f3k2, f4k2, l2k3; (c) chains of 4, 8, 16 one slot nodes (identical and random rays, cold, warm, after flush; 32 warps), the 96 random ray soup and its 32 warp rate; (d) sustained rates only (no cause arms), 3 repetitions.

Pass rules ("replicates"): yes or no results must match exactly; latencies and rates within 10 percent of triton's; DRAM latencies within 25 percent (other memory and clock); sibling and TPC ratios within 0.10.

Predictions: all four replicate.
- (a) 864 of 864 ray and tree pairs follow depth first, entry distance, slot tie; identical over 100 traversals.
- (b) climb bit exactly when more than three nodes would be pending; warm cost jump at the fifth child.
- (c) L1 40, L2 about 300, saturation 0.56 (identical) and about 5.5 (random) all within 10 percent; DRAM 550 to 800.
- (d) pairs on two TPCs 2.00; sibling pairs 1.02 to 1.30 with the same order over scenes.
