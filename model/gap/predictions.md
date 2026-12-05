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

## Addendum 2 (2026-12-05, after the tail tests; before any run below)
Seen: T1 missed on Porto (58 and 65 percent), held on Gowalla (80, 87); T2, T3 held; T4 held except ours on Porto (1.6). A single warp favors us on uniform too (1.75).
Refined hypothesis: the rehost lowers the latency of one warp's chain by about 2 times on every input; the launch ratio equals that only while the launch is latency bound, and falls toward the throughput ratio (about 1) with more queries.
- U1: uniform with 8,192 and 32,768 queries (the first points): OptiX / ours at least 1.35 at 8,192 and above the 262,144 value (1.06) at 32,768. (75 percent)
- U2: the Porto query list repeated 8 times (524,288 queries): ratio under 1.5. (55 percent)
- U3: the Gowalla list repeated 4 times (262,144 queries): ratio under the 1x value 2.01 by at least 0.2. (60 percent)
- U4: for the heaviest warp alone, OptiX executes at least 2.5 times our warp instructions, on all three inputs. (70 percent)

## Addendum 3 (2026-12-05, after the size sweep and the heavy warp counters; before any run below)
Seen: U1, U3, U4 held; U2 missed (Porto levels off at 1.67 at 4 and 8 times the queries, it does not fall toward 1).
- W1: in the large launches (uniform 262,144; Porto list 8 times) no unit's throughput counter (SM, L1TEX, L2, DRAM) is above 80 percent of peak for our Porto launch. (60 percent)
- W2: on uniform 262,144 some memory side counter (L1TEX or L2) is above 60 percent of peak for both programs, higher than on Porto. (40 percent)
(G8, the record order control, from the first predictions, is run now.)

## Addendum 4 (2026-12-05, before any run below): which OptiX instructions cost the time in the heaviest Porto warp
Heaviest Porto warp (32 queries, F636), launched alone. Two methods: (a) our OptiX program with pieces removed: A ray generation without a trace; B trace with an intersection program that returns at once; C intersection program with the distance test but no neighbor store; D the full program; (b) Nsight Compute per instruction counts and stall samples, if it shows them for an OptiX launch.
- I1: ours and OptiX D within 10 percent of F636 (0.092 and 0.222 ms). (85 percent)
- I2: A is under 15 percent of D. (80 percent)
- I3: B (empty intersection program) is at least 55 percent of D. (65 percent)
- I4: distance test (C minus B) and store (D minus C) each close under 30 percent of the gap to ours. (65 percent)
- I5: Nsight Compute shows per instruction counts covering at least 90 percent of the OptiX launch's executed instructions. (50 percent)
- I6: if I5 holds, memory instructions hold the largest share of OptiX's stall samples. (65 percent)
