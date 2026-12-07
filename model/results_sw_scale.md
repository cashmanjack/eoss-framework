# Results: software walk against the RT unit across tree sizes (2026-12-06, triton, RTX 6000 Ada GPU 1 (142 SMs, 96 MB L2), driver 580.196.11, CUDA 12.8; predictions model/predictions_sw_scale.md, committed first)
Workload: radius search on uniform random points in the unit cube, N = 100,000 to 16,000,000, 262,144 independent uniform random queries per launch (8 warps x 1,024 blocks), r = 0.021 (262,144 / N)^(1/3) (about 10 neighbors and 21 candidates per query at every N). One OptiX built tree per process, used by our rehosted RT unit kernel, the software walk and OptiX. Code: ttu/bench/SwScale_1/run.py, ttu/rehost/rtnn_host.cu (sw_walk variants, sw_coop). Exactness: the software walk and our kernel equal OptiX on every one of the 262,144 queries in every timed process (30 processes), smallest launches (one warp, hit radius and an almost empty radius) first at every N, stage 0 gate first, no fault, no hang.
Tree size (OptiX GAS): 3.74 MB (100k), 9.81 MB (262k), 37.4 MB (1M), 150 MB (4M), 599 MB (16M): about 37 bytes per point (plus 16 bytes per point of point table). The tree passes the 96 MB L2 between 1M and 4M.
## Time, warm median of 10 launches, 3 processes per row (the three process medians agree within 0.03 on every ratio)
| N points (RTX 6000 Ada) | ours (RT unit) ms | OptiX ref ms | software v0 ms | v0 / ours | software v5 ms | v5 / ours |
|---|---|---|---|---|---|---|
| 100,000 | 0.2894 | 0.3338 | 0.3634 | 1.26 | 0.3333 | 1.15 |
| 262,144 | 0.2986 | 0.3420 | 0.3769 | 1.26 | 0.3415 | 1.14 |
| 1,000,000 | 0.3118 | 0.3748 | 0.4090 | 1.31 | 0.3635 | 1.16 |
| 4,000,000 | 0.6244 | 1.2159 | 0.7530 | 1.21 | 0.7092 | 1.14 |
| 16,000,000 | 1.0640 | 1.8733 | 1.4213 | 1.34 | 1.3727 | 1.29 |
v0 = the F717 software kernel (stack in local memory), v5 = best tuned (first 8 stack entries in shared memory). The OptiX figure is our instrumented reference (candidate counter), not OptiX's own speed. Software candidates per query equal OptiX's within 1 percent at every N; software node visits per query 15.1, 15.9, 17.1, 17.8, 18.9.
## Energy per query, sustained 6 s windows, NVML power samples integrated, 2 processes per row, gross, uJ per query (software v5; ours includes the 71 MB output clear it needs, 0.031 uJ per query measured alone at 262,144 and subtracted for "ours kernel")
| N | ours + clear | ours kernel | software + clear | software no clear | software / ours kernel | W (ours, software) | clock MHz (ours, software) |
|---|---|---|---|---|---|---|---|
| 100,000 | 0.388 | 0.357 | 0.439 | 0.397 | 1.11 | 273, 275 | 2505, 2190 |
| 262,144 | 0.401 | 0.370 | 0.453 | 0.414 | 1.12 | 266, 275 | 2505, 2175 |
| 1,000,000 | 0.461 | 0.430 | 0.488 | 0.429 | 1.00 | 269, 272 | 2460, 2180 |
| 4,000,000 | 0.787 | 0.756 | 0.786 | 0.739 | 0.98 | 270, 271 | 2580, 2350 |
| 16,000,000 | 1.169 | 1.138 | 1.425 | 1.375 | 1.21 | 258, 267 | 2670, 2595 |
## Software tuning (software only launches, 11 warm launches, 2 processes, all exact; ms at 262,144 / 4M points)
| variant | 262,144 | 4M | note |
|---|---|---|---|
| v0 base, block 128 | 0.374 | 0.752 | block 64 equal |
| v1 first 24 stack entries in shared memory | 0.422 | 0.811 | slower: 12 KB per block crowds L1 and occupancy |
| v5 first 8 entries in shared memory | 0.341 | 0.711 | best: 9 and 5 percent faster |
| v2 prefetch the 4 sectors of a node into L1 when it is pushed | 0.605 | 0.862 | much slower |
| v8 byte SIMD box test (thresholds per node, __vcmpleu4 / __vcmpgeu4) | 0.379 | 0.853 | no gain at 262k, slower at 4M |
| v13 v5 plus v8 | 0.343 | 0.803 | |
| v100 16 lanes per query (lane per child slot, ballots, group stack) | 0.610 | 0.760 | 1.6 times slower at 262k, equal at 4M |
## Reading
The unit's advantage over an exact software walk of the same tree is small and nearly flat across tree size: 1.21 to 1.34 times (untuned), 1.14 to 1.16 times (tuned) from 100k to 4M points, 1.29 to 1.34 at 16M. It grows only at 16M, 600 MB, 6 times L2. Energy: the unit saves 11 to 12 percent up to 262k, nothing at 1M and 4M (software no clear 0.43 and 0.74 against 0.43 and 0.76), 21 percent at 16M. At 4M the unit's own time doubles from 1M (L2 crossing) and the software walk follows it, so the advantage does not grow there. No crossover where software wins in time; in energy software ties at 1M to 4M.
## Limits
One GPU, one input kind (uniform, random queries, no sort), radius search with about 10 neighbors. Tuning: 8 variants, not an exhaustive search (no query sorting, no wider leaf loads). The unit's kernel alone energy is derived by subtraction. Triangle soups, closest hit and coherence (tasks 2, 3) are NOT done: OptiX's triangle leaf format is not decoded, so a software walk of the same tree is not possible. Raw: /dev/shm/swscale_raw (tgz kept in /var/tmp/cashman3_raw).
## Scoring of predictions
T1 held (exact everywhere, 16M included). T2 missed: ours rises 3.7 times from 100k to 16M (predicted 1.5 to 3). T3 half: ratios 1.26, 1.26, 1.31, 1.21, 1.34 (predicted 1.25 to 1.5), rise over the sweep held, monotonic missed (4M dips). T4 held (tuned also: 1.14 at the lowest). T5 half: energy ratio below the time ratio at every N held, above 1 at every N missed (0.98 at 4M). T6 missed: 24 shared entries slower (not up to 10 percent faster), prefetch slower by 15 to 60 percent (predicted 5 to 20 percent faster); held: best tuned stays 1.14 times slower than the unit. T7 held (1.34 at 16M against 1.31 at 1M). The tree is 37 bytes per point, not 100 to 150 as I assumed, so L2 is crossed at 2.5M points, not 1M.
