# TPC sharing study (triton, GPU 1, driver 580.196.11): predictions and decision rules

Each section is committed before its test is run.

## T1. Default placement (plain CUDA, no TTU)
Launches of g = 1..16 blocks, 32 and 1,024 threads per block, 10 launches each, all blocks resident together.
Prediction: no launch puts two blocks on one TPC (TPC = SM id / 2); block b lands on SM 2b.
Rule: "the scheduler fills TPC siblings first" if every launch with g >= 2 has two blocks on one TPC. "It spreads over TPCs first" if no launch with g <= 16 has two blocks on one TPC. Anything else is reported as mixed, with the table.
