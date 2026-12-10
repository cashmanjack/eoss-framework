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
