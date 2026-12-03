# Predictions: which node cost is which (2026-12-03, triton, GPU 1, written before these runs)
Known going in (not predictions): F530's chains were one session per launch, so L1 was cold (it does not survive a kernel boundary, 2026-11-09) and the 302 is not a "node state" cost. F25 timed a second trace in the same kernel.
Driver ttu/bench/Cost_2/run.py. Chains of M = 4, 8, 16 nodes (1 and 12 used slots) and stars (root with K = 1..12 child nodes, all entered, each holding one missed leaf). One warp, same ray on every lane, no hit. States: cold L1 (single session per launch, as F530), warm (second session in the same kernel), flushed (256 MB read before the launch).
R1 Warm chain: 35 to 60 cycles per node, 1 or 12 slots (F25's 43). (70 percent)
R2 Warm chain extrapolated to zero nodes: 650 to 850 (F25's 740). (65 percent)
R3 Flushed chain: 550 to 800 per node (DRAM per dependent fetch). (60 percent)
R4 Cold star: each extra SIBLING node costs well below the chain's 302, between 20 and 200 (fetches overlap). (65 percent) This is the candidate explanation of the 127 of the F531 scene fit.
R5 Warm star: at most 60 per sibling node. (75 percent)
