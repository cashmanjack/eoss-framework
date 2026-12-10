# LocOpt_1 results (triton, RTX 6000 Ada GPU 1, 2026-12-10; predictions model/predictions_locopt_1.md, committed before each task)
Code ttu/bench/LocOpt_1. Raw files in /dev/shm/locopt (not in git, cleared by a reboot). Every number below is for a run with 0 wrong rays against OptiX.

## Task 1(a): climb start at a depth 2 node (F743). Not exact. Task 1 stopped, no grid.
One warp, 32 rays, wrong rays of the OptiX hits:

| start set | soup 2,000 (15 hits) | soup 100,000 (20 hits) |
|---|---|---|
| root, with or without the bit | 0 | 0 |
| random depth 2 node, bit set | 13 | 20 |
| origin holding depth 2 node, bit set | 0 | 2 |
| random depth 2 node, bit clear | 15 | 20 |
| origin holding depth 2 node, bit clear | 11 | 6 |

In all 35 wrong rays with the bit set, the true hit lies in the box of a sibling ordered before the start path in its parent's distance order.

## Task 2: TPC pinned, slab ordered schedule (F744 to F746). No gain.
Random hit rays, 16 bit origin Morton. Medians of 10 launches, 3 processes (pinned K=128: one). e2e = key, sort, (gather), trace, (scatter). ms.
"gathered" copies sorted rays and scatters the results back; "indirect" reads the sorted index in the kernel (seqc = hits in sorted order).
The scheduled arms are one 108 round (16 warps) or 430 round (4 warps) kernel; the schedule is applied in the gather; no queue and no stealing. flat = same kernel, sorted order, no pinning.

| arm | warps | 8M soup trace | 8M e2e | 32M soup trace | 32M e2e |
|---|---|---|---|---|---|
| OptiX, natural order | | | 9.68 | | 16.77 |
| OptiX, sort + gather | | 1.70 | 5.41 | 2.69 | 6.48 |
| indirect, hits[ray] | 4 | 4.15 | 4.74 | 5.72 | 6.33 |
| indirect, sorted hits | 4 | 1.98 | **2.56** | 3.17 | **3.75** |
| indirect, sorted hits | 16 | 2.31 | 2.88 | 3.33 | 3.91 |
| gathered | 4 | **1.57** | 5.61 | **2.56** | 6.68 |
| gathered | 16 | 1.85 | 5.91 | 2.69 | 6.81 |
| flat | 16 | 1.99 | 6.11 | 4.51 | 8.71 |
| pinned K=1 | 16 | 2.96 | 7.10 | 6.94 | 11.15 |
| pinned K=8 | 16 | 1.87 | 5.99 | 5.72 | 9.93 |
| pinned K=32 | 16 | 1.90 | 6.02 | 5.06 | 9.27 |
| pinned K=128 | 16 | 1.94 | 6.05 | not run | |
| flat | 4 | 3.70 | 7.82 | 4.8 to 5.5 | 9.0 to 9.7 |
| pinned K=1 | 4 | 4.27 | 8.43 | 6.39 | 10.61 |
| pinned K=8 | 4 | 3.48 | 7.61 | 5.96 | 10.16 |
| pinned K=32 | 4 | 3.49 | 7.55 | 4.84 | 9.05 |

K above 64 (32M) and K=128 at 4 warps do not fit the fixed round count and were refused on the host. Raw rays 7,574,432 (8M, GAS 382 MB) and 7,728,000 (32M, GAS 1,521 MB).

ncu, one launch each (trace kernel only; L2 requests and DRAM read):

| arm, 16 warps | 8M L1 hit | 8M L2 hit | 8M DRAM GB | 32M L1 hit | 32M L2 hit | 32M DRAM GB | 32M SM active max/mean |
|---|---|---|---|---|---|---|---|
| gathered | 69.8% | 87.9% | 0.74 | 63.7% | 76.8% | 2.01 | 1.01 |
| flat | 56.4% | 92.2% | 0.76 | 53.5% | 71.8% | 3.33 | 1.09 |
| pinned K=1 | 64.0% | 72.6% | 2.13 | 56.0% | 49.0% | 5.58 | 1.03 |
| pinned K=8 | 63.8% | 88.8% | 0.86 | 56.0% | 59.5% | 4.46 | 1.05 |
| pinned K=32 | 61.3% | 90.7% | 0.79 | 55.2% | 66.3% | 3.79 | 1.08 |

At 4 warps pinning raises L1 hits more (8M 55.6 to 69.2 percent, 32M 54.4 to 63.4) and loses L2 the same way (8M DRAM 0.74 to 1.79 GB, 32M 2.02 to 3.95 at K=1); imbalance is 1.10 to 1.29.

Reading: giving each TPC its own region makes 71 regions live in L2 at once, where the unpinned orders keep one narrow window of the sorted rays live. Slabs narrow it, but not to the width of one window within the K tried. The multi round kernel is itself slower than the one round gathered kernel on 32M (flat 4.51 against 2.69): imbalance explains at most 9 percent of that; the rest is probably blocks drifting apart over 108 rounds (inferred from the DRAM volume, not measured).

Not done: the persistent queue form (per TPC atomic counter, %smid in the kernel) was not written; pinning was static. A queue would fix imbalance (at most 29 percent here), not the L2 width.

Predictions: T1 missed (pinned K=1 is 1.5 times slower than flat, not within 0.95 to 1.10). T2 missed on its framing: slabs gain 1.58 times (8M) and 1.37 times (32M) over one slab, far above 10 and 25 percent, and still do not beat flat on 32M. T3 held. T4 held on 8M (7 percent), missed on 32M (68 percent).

## Task 3(a): depth first repack of the GAS (F747). Exact, no gain.
repack.h rewrites OptiX's tree in place before anything traverses it: [child group][own leaf blocks][subtrees]. Only +0x10, +0x18, +0x1c change. A leaf block shared by two nodes is copied for each
(8M: 2,706,453 blocks written, 2,405,987 distinct; 32M: 10,779,384 and 9,526,507). One warp (soup 2,000 and 100,000) and every full launch: OptiX equal to the stored reference of the original tree, our kernels equal to OptiX.

Trace ms, medians of 3 processes, original then repacked:

| arm | 8M original | 8M repacked | 32M original | 32M repacked |
|---|---|---|---|---|
| OptiX, sort + gather | 1.726 | 1.728 | 2.697 | 2.817 |
| gathered, 4 warps | 1.588 | 1.590 | 2.560 | 2.683 |
| indirect sorted hits, 4 warps | 1.987 | 1.988 | 3.167 | 3.200 |
| flat, 16 warps | 1.99 | 2.01 | 4.49 | 4.68 |
| pinned K=32, 16 warps | 1.95 | 1.97 | 5.07 | 5.26 |

ncu (gathered, 4 warps): DRAM read 0.74 to 0.78 GB (8M) and 2.01 to 2.14 GB (32M), L2 hit 90.8 to 90.3 and 80.9 to 79.8 percent. TLB counters were not found in ncu's metric list and were not read.
Reading: the extra DRAM traffic is about what the 10 to 13 percent duplicated leaf blocks would add; adjacency bought nothing measurable. This repack is not a test of an inline layout without duplicates.

## Task 3(b): sibling SM prefetcher. Not built.
Control only: the scheduled kernel on 71 blocks (the even SMs, one per TPC, 216 rounds) against 142 blocks (108 rounds), trace ms: 8M 2.48 against 1.99, 32M 4.32 against 4.49 (repacked 2.51 against 2.01, 4.54 against 4.68).
Why not built: its two preconditions failed. The chunk pinned order it would follow does not beat the unpinned order (task 2), and the repacked layout it would stream does not beat OptiX's (3a). The pinned runs miss L2 for want of capacity, where a prefetcher adds traffic. This is a decision from the gates, not a measurement of a prefetcher.

Predictions for task 3: R1 held. R2 held in size, missed in sign on 32M (4 to 5 percent slower, not faster). R3 held. R4 missed on 8M (0.80 of the 142 block speed, not 0.90 to 1.0).

## Task 4 (part): heavy clustered Porto, existing kernels (F749). Warp cooperative splitting and the FP16 pre filter were NOT built.
Workload (b): Porto 1M points, 65,536 queries, radius 4 times F730's: 135.6 neighbors per query on average, at most 2,235; no query capped (cap 4,096). Every query exact against the CPU.
K=1 plain = the rehosted kernel (one candidate per iteration). Kernel ms, medians of 3 processes x 10 launches:

| kernel | (b) ms | sessions per query | (a) ms (F730, F740, 2026-12-09 session) |
|---|---|---|---|
| K=1 plain | 0.680 | 68.5 | 0.145 |
| K=8, four per iteration, plain | 0.360 | 23.5 | 0.100 |
| K=8 persistent, 4 warps x 142 | 0.462 | 23.5 | |
| K=8 persistent, 8 x 142 | 0.354 | 23.5 | |
| K=8 persistent, 14 x 142 | **0.332** | 23.5 | 0.081 |
| K=1 four per iteration, persistent 14 x 142 | 0.460 | 68.5 | 0.092 |

Best is 2.05 times the K=1 rehosted kernel on (b). OptiX and the software walk were not run on (b), so no speedup over them is given. (a) was not re run.
Profile (2,048 warps, plain, profiled build): max over median warp time 2.28 (K=8) and 2.24 (K=1, four); correlation of warp time with the largest session count of its lanes 0.94 and 0.97, with the largest neighbor count 0.90 and 0.91. The two counts move together, so this does not say how much of a straggler's time is testing and how much is its serial sessions.

Not built: (i) splitting one query's candidates over the 32 lanes and (ii) the FP16 pre filter. Both need new SASS (shuffles, ballot, half precision), new checker rules and stage 0 injection cases. What bears on them: a lane's sessions run one after another and splitting does not shorten that; F742 already found that pooling candidate tests over 32 lanes (through shared memory, on (a)) is exact but slower. Neither was tested on (b), where there are 9 times more neighbors.

Predictions: H1 held (barely informative, see above). H2 missed: persistent warps gain 1.08 times on (b), less than the 1.24 on (a). H3 held (2.28).
