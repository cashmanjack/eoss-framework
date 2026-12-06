# Results: short query ceiling of one TPC's RT unit (2026-12-06, triton, GPU 1, RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_shortq_ceiling.md (committed first). Kernel: checksum only loop kernel (TPCFast_1/sum.py build, check_seq ALL PASS, stage 0 gate 38 + 10 lane cases), 255 rounds of 640 rays per block (K 32), 142 blocks, blocks on the chosen SMs (--sm-set, the filter confirms where each ran). Every ray of every running block equal to OptiX in every run, no fault, no hang. Raw: notes/shortceil (private). Runner ttu/bench/ShortCeil_1/run.py. Workload: identical rays; scenes par:N:s (miss on N triangles) and tri1 (hit on one triangle).

## 1. Warps per SM (rays/us per SM, 4 triangle miss, median of 3 runs of 5 launches; short launches, 1.45 ms, SM clock 2,505 MHz)
| warps | 1 | 2 | 4 | 6 | 8 | 13 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| one SM | 25.5 | 46.1 | 69.1 | 92.0 | 103.4 | 110.3 | 112.1 | 112.3 |
| sibling pair (2 SMs) | 49.2 | 91.9 | 138.3 | 183.2 | 205.3 | 220.4 | 224.4 | 224.7 |
The one triangle hit gives the same (26.8 ... 112.4; pair 224.7). 21 warps do not launch ("too many resources requested for launch"): 96 registers x 21 warps does not fit with the kernel's allocation, so 20 is the most warps per SM this kernel can have. More warps would need a kernel with fewer registers (not built). From 16 warps up the rate is flat.

## 2. Triangles and TPCs (20 warps, rays/us; per SM and per TPC)
Every case gives the same per SM rate, 112.1 to 112.4 (short launches): miss on 1 triangle, miss on 2, miss on 4, hit on 1 (identical to 0.2 percent). Both SMs of a TPC: 224.2 to 224.8 per TPC for every case. One SM per TPC: 112.1 to 112.4 per SM. Scaling of total rate with the number of TPCs (miss 4 triangles, both SMs): 1 TPC 224.6, 2: 448.8, 4: 897.6, 8: 1,795.8, 16: 3,589.0, 32: 7,180.4, 64: 14,325.4, 71 (all 142 SMs): 15,886.1 rays/us. The same for 1, 2 triangles and the hit (miss 1 triangle, 71 TPCs: 15,915.1). Per TPC 224.6 at 1 TPC and 223.7 at 71 TPCs (0.996): no stop in scaling.

## 3. Active lanes per warp (20 warps, rays/us, 4 triangle miss; the other lanes leave before any TTU code)
| active lanes | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| one SM | 23.8 | 47.6 | 87.5 | 107.4 | 110.8 | 112.4 |
| sibling pair | 47.8 | 95.0 | 174.4 | 215.0 | 221.5 | 224.7 |
Rate is proportional to the rays in flight up to 4 lanes (latency bound: one session per warp every 2,100 to 2,300 cycles), then saturates by 8 to 16 lanes: the limit is per ray (a cost per ray), not per warp session.

## 4. Sustained clock and power (the 1.45 ms launches above are too short to read clock or power: the samples show the 2,505 MHz base clock)
Same kernel, the same launch repeated for 3 s (NVML energy counter, nvidia-smi samples every 20 ms during): SM clock 2,685 MHz (2,670 at all 142 SMs), per SM 119.9 (2 SMs), 120.1 (32), 119.3 (142) rays/us, which is 22.4 cycles per ray per SM at every size (112.3 at 2,505 MHz is 22.3). Board power: 102 W (2 SMs), 105 W (4), 138 W (32), 275 W (142). Total 16,934 rays/us on all 142 SMs. Gross board energy per ray (not net of idle): 424 nJ (2 SMs), 16.3 nJ (142 SMs).

## What this says
- The one SM short query rate is 22.3 to 22.4 cycles per ray, the same for 1, 2 and 4 triangle misses and a 1 triangle hit, from 16 warps up, and the sibling doubles it exactly. So it is a limit on the SM side of the interface (per SM, per ray), not the unit's: the unit serves a TPC's two SMs at 2 x 112.3 = 224.7 rays/us (2,505 MHz) or 2 x 119.9 = 239.8 (2,685 MHz) without a sign of its own ceiling. **The unit's own rate per TPC is not found; the lower bound is 240 rays/us per TPC at the sustained clock** (F584 and F646 gave 220 to 227). With two SMs per TPC the software cannot offer more to one unit, so this bound is what this kernel can show.
- Nothing else stops scaling: per TPC rate at 71 TPCs is 0.996 of one TPC, also under sustained power (275 W, clock 2,670 against 2,685).
- Prediction scoring: Q1, Q3, Q5, Q6, Q7, Q8, Q9, Q10 held. Q2 void (21 warps cannot launch). Q4 missed in its main branch (1 and 2 triangle pair rate equal to the 4 triangle one to 0.2 percent, not 3 to 25 percent higher); its alternative branch (about 225, independent of triangles) held.
