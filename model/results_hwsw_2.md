# RT unit against software walk on point search, best against best (2026-12-28, triton GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_hwsw_2.md (committed first). Code: ttu/bench/HwSw_2 (hw_host.cu = Warp_1's host plus the software walk, plain and persistent, and sustained loops; run.py; table.py). Raw (private, cleared by a reboot): /dev/shm/hwsw2/raw. Radius search, K = 1 point per leaf OptiX tree, the software walk reads the same tree and point table as the unit kernel. Every launch of every config was checked against the CPU neighbor lists, all queries: 0 wrong. Stage 0 gate for the 4 unit builds per cap (cap 64 uniform, 512 Porto), one warp hit and miss for every build and both software kernels before any larger launch. No fault, no hang.
Unit configs: one candidate per iteration (s) or four (q), plain or persistent warps (d, chunks of 32 queries from an atomic counter) at 13 shapes (warps per block x blocks). Software configs: v0 (stack in local memory) and v1 (first 8 entries in shared memory), plain at block 64 and 128, persistent at the same 13 shapes (chunks of 32 queries). The shape grid first held 6 shapes; after the first u262 sweep showed the persistent software walk starved of resident warps, 7 larger shapes were added for both sides and the sweep redone (equal grid). Time: median of 3 processes of the median of 10 warm launches. Energy: sustained 6 s windows, NVML power integral, output cleared (cudaMemset) before every launch on both sides, the clear alone measured and subtracted.

| workload | unit plain best | unit best | software plain best | software best | software / unit, best against best | plain against plain |
|---|---|---|---|---|---|---|
| uniform 262,144 points, 262,144 queries | 0.2928 (s) | **0.2145** (s persistent 8 x 426) | 0.3469 (v1, block 128) | 0.3469 (the plain one) | **1.62** | 1.18 |
| uniform 1M points, 262,144 queries | 0.3092 (s) | **0.2307** (s persistent 8 x 852) | 0.3932 (v1) | 0.3917 (v1 persistent 16 x 426) | **1.70** | 1.27 |
| Porto 1M points, 65,536 queries | 0.1139 (q) | **0.0925** (q persistent 14 x 142) | 0.2110 (v1, block 128) | 0.2110 (the plain one) | **2.28** | 1.85 |
ms. Four candidates per iteration (q) are slower than one (s) on uniform (0.3235 against 0.2928; 0.3390 against 0.3092) and faster on Porto (0.1139 against 0.1446). Persistent warps help the unit: uniform 262k 27 percent (0.2928 to 0.2145), 1M 25 percent, Porto 19 percent (q) and 14 percent (s). Persistent warps did not help the software walk anywhere: v1 persistent was equal to plain at 1M (0.3917 against 0.3932) and slower at 262k (best 0.3473 against 0.3469 plain; most shapes 0.47 to 1.5) and on Porto; the walk wants all the resident warps it can get (up to 48 per SM) to hide latency and its persistent form with up to 16 warps per block at 142 to 852 blocks does not reach the plain launch's occupancy at the small shapes.

## Energy (whole kernel launches, per query, gross; net of the output clear alone)
| workload | unit best | software best | clear alone per query | software / unit kernel only |
|---|---|---|---|---|
| uniform 262k | 0.331 uJ, 276 W | 0.473 uJ, 274 W | 0.073 | 1.55 |
| uniform 1M | 0.389 uJ, 274 W | 0.540 uJ, 272 W | 0.076 | 1.48 |
| Porto | 1.037 uJ, 258 W | 1.238 uJ, 238 W | 0.665 | 1.54 |

## What replaces F719
F719's ratios (1.14 to 1.16 untuned walk against plain unit, uniform) were plain against plain with the software walk tuned and the unit not. Tuned equally the unit leads by **1.62 and 1.70 on uniform and 2.28 on Porto** in time, and by 1.5 in energy (kernel only). Plain against plain here is 1.18, 1.27, 1.85 (the unit host differs from F719's: this host's cap 64 build and the Warp_1 kernels). The advantage comes from persistent warps, which the walk could not use.

## Predictions scored
H1 held. H2: u262 0.2145 is just below the range 0.22 to 0.28 (MISSED low); 1M and Porto held. H3: persistent gain on uniform under 8 percent MISSED (25 to 27 percent); Porto 10 to 25 held (19); four per iteration gaining 8 to 20 percent on all three MISSED (slower on uniform). H4 MISSED (no gain for the software walk, persistent equal or worse). H5: uniform 1.2 to 1.5 MISSED (1.62, 1.70), Porto 1.8 to 2.3 held (2.28). H6: uniform 1.0 to 1.3 MISSED (1.55, 1.48), Porto 1.1 to 1.7 held (1.54).
## Limits
One GPU. Software walk tuned over 2 stack variants, 2 block sizes and 13 persistent shapes (not exhaustive: no query sorting, no wider leaf loads, chunk size fixed at 32 queries on both sides). The software persistent form is limited to 512 threads per block. Energy per query is one process per side, one window.
