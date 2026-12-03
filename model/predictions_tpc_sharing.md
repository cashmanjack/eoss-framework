# TPC sharing study (triton, GPU 1, driver 580.196.11): predictions and decision rules

Each section is committed before its test is run.

## T1. Default placement (plain CUDA, no TTU)
Launches of g = 1..16 blocks, 32 and 1,024 threads per block, 10 launches each, all blocks resident together.
Prediction: no launch puts two blocks on one TPC (TPC = SM id / 2); block b lands on SM 2b.
Rule: "the scheduler fills TPC siblings first" if every launch with g >= 2 has two blocks on one TPC. "It spreads over TPCs first" if no launch with g <= 16 has two blocks on one TPC. Anything else is reported as mixed, with the table.

## T2. Shared engine or shared memory path (own encoder group; par:256:s, about 17 KB of BVH, identical rays, miss ray)
Sibling pair (SM 0 and 1; also 2 and 3) against other TPC pair (0 and 2; 2 and 4), 1 and 20 warps per SM, 3 repetitions of 5 timed launches. Per SM: first warp start to last warp end (clock64).
Aggregate rate = sum over the two SMs of (alone span / paired span).
Predictions: 20 warps: sibling pairs 1.0 to 1.2, other TPC pairs 1.9 to 2.05. 1 warp: sibling pairs 1.2 to 1.9 (one warp does not saturate the unit), other TPC pairs 1.9 to 2.05.
Rule (20 warps, global timer overlap at least 0.8): sibling aggregate at most 1.3 and other TPC at least 1.8 means a resource private to the TPC limits (not L2 or DRAM, since the BVH stays in node state). It cannot tell the traversal unit from the TPC's own L1s, which feed the unit. Anything else is reported as not decided.
The second half (triangles on one SM, custom primitives on the sibling) is NOT run: a custom primitive query ends at its first candidate and needs a resume loop, and no own encoder looping kernel can be pinned to a chosen SM.
Every variant build: hit ray (tri1) and miss ray (par:1024:s) result registers and cycles against the plain own encoder build, before any measurement. Any difference stops the study.
