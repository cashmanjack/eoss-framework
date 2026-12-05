# Why the step 1 rehost beats our own OptiX program on clustered data: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any GPU run of this task)

Reproduction of the F551 / F554 split ("rehosting" = our OptiX program time / step 1 time; triton RTX 6000 Ada: Porto 2.0 to 2.4, Gowalla 2.0 to 2.4, uniform 0.73 to 0.93; Adapt_1 file order: Porto 0.342 / 0.154, Gowalla 0.727 / 0.315, uniform 0.367 / 0.323).
Inputs, file query order: Porto 1,000,000 points, 65,536 queries; Gowalla 1,290,969 points, 65,536 queries; uniform 262,144 points = queries. All neighbors stored on both sides. Step 1 build (fix 3, rescheduled, one candidate per iteration); OptiX program = rtnn_dev.cu with NOCOUNT and PAYCOUNT. Warm launches.
Both programs use the same GAS in the same process, so the tree is the same by construction.

- G1: OptiX / ours: Porto 1.7 to 2.8, Gowalla 1.7 to 2.8, uniform 0.8 to 1.35. (75 percent each)
- G2: OptiX candidates (intersection calls) per query are at least 5 times higher on Porto and Gowalla than on uniform. (65 percent)
- G3: replayed nodes per query on Porto and Gowalla are under 3 times uniform's, so nodes do not explain the clustered advantage. (60 percent)
- G4: OptiX executes at least 2 times our warp instructions per launch on Porto and Gowalla. (80 percent)
- G5: OptiX's active threads per warp instruction are lower than ours on Porto and Gowalla. (45 percent)
- G6: L2 sectors, OptiX / ours: at least 1.2 on Porto and Gowalla. (55 percent)
- G7: DRAM reads are small for both (under 20 percent of L2 bytes) on all three. (50 percent)
- G8, control: the point file reordered into the tree's record order (OptiX then loads points as contiguously as our record indexed table) speeds OptiX by less than 15 percent on Porto and Gowalla, so data layout is not the main cause. (65 percent)
- Cause I expect: per candidate overhead of OptiX's intersection program path (instructions around each callback) against our short inline loop, which matters in proportion to candidates per query; uniform has too few candidates for it to pay.

## Addendum (2026-12-05, after timing, counts, node walk and Nsight Compute; before any run below)
Seen so far: ratio reproduced; candidates per query about equal on all three; OptiX executes 3.4 to 3.8 times our warp instructions on all three, uniform included; L2 sectors only 1.0 to 1.2 times. Hypothesis: the 65,536 query clustered launches are as long as their slowest warp (a long chain of sessions and candidates), so the ratio is the two programs' latency along that chain; the uniform launch (4 times the queries, no heavy tail) is bound by total work or memory throughput instead.
The heaviest warp = the 32 consecutive queries whose largest per query candidate count (CPU walk) is the largest.
- T1: the heaviest warp launched alone takes at least 70 percent of the full launch time on Porto and Gowalla, for both programs. (60 percent)
- T2: its OptiX / ours ratio is within 25 percent of the full launch ratio on Porto and Gowalla. (60 percent)
- T3: on uniform, the heaviest warp alone takes under 40 percent of the full launch. (80 percent)
- T4: the same query list repeated twice: Porto and Gowalla launch times grow under 1.4 times for both programs; uniform grows at least 1.7 times. (55 percent)
