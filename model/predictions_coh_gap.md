# Predictions: why the light triangle kernel stays 1.85 to 1.9 times behind OptiX on coherent rays (2026-12-07, triton, RTX 6000 Ada GPU 1; written before any profile or run of this task)
Context (F721): light kernel chld (142 blocks x 16 warps, 14 rounds, 1,017,856 rays) takes 0.201, 0.226, 0.256 ms on cam rays (soup 100k, 1M, 8M), OptiX 0.106, 0.122, 0.138 ms. Goal: within 10 percent on coherent rays, every ray exact.
What is known: OptiX launches one thread per ray (1D, ray i = launch index i, 32 byte ray at i x 32, 32 byte result at i x 32), about 13 warps per SM, 113 registers (F75). Ours: persistent, static ray to lane mapping, one 384 byte lane record, ray at word 8 of the record, 16 byte result per ray. Same rays every round: 0.160 ms per million against OptiX 0.106 to 0.138.
Plan: (1) ncu on OptiX's launch (--no-ttu) and on ours: grid, block, registers, active warps, per SM busy cycles (min, max, avg), L1/L2 sectors, instructions. (2) read OptiX's raygen SASS (memdump). (3) ablations on our side one at a time: ray record layout (compact 32 byte stride rays like OptiX), lane to ray mapping, launch shape, work distribution.
- C1. Per SM load imbalance is NOT the cause: max over avg of sm__cycles_active is under 1.15 for our kernel on cam rays. (70 percent)
- C2. The ray record layout (one 384 byte lane stride, each lane's ray in its own line: 32 lines per warp load against OptiX's 8) is the main remaining cost: a compact 32 byte ray layout (OptiX's) closes at least half of the remaining gap (ours 0.201 to under 0.15 ms at soup 100k cam). (55 percent)
- C3. Ray order inside the warp and the block mapping are not the cause (same 8 x 4 tiles, blocked order was 3 percent). (80 percent)
- C4. OptiX's launch is not persistent and a persistent loop with a different warp count does not close the gap; a non persistent shape (one session per lane, 1M threads, 28 or more warps) is no faster than the persistent light kernel. (60 percent)
- C5. OptiX's l1tex and L2 sector counts per ray are within 30 percent of ours after C2; the rest is the unit's own work per session (what OptiX keeps between sessions, like node and root words in registers or L1), which I test by comparing L2 sectors per ray for the BVH side. (45 percent)
- C6. Goal reached (every coherent cell within 1.10 of OptiX, exact): 25 percent. Exactness (0 wrong in every launch): 90 percent.
Rule: if C2 fails (compact layout under 15 percent gain), the cause is on the unit side and I stop to report before changing the session code.

## Addendum (2026-12-07, written after finding the cause of C2, before the next runs)
Found (ncu, F722 draft): the light kernel's ray words were 16 separate 32 bit loads (plus 4 reloads) per ray, 384 bytes apart per lane: 21 load requests and 641 L1 sectors per warp and round against OptiX's 14 requests and 262 sectors. New build option --ray32 (compact 32 byte rays like OptiX, 64 bit loads): chldR. 100k cam: 0.114 against OptiX 0.105 ms (was 0.202), exact on all 1,017,856 rays. After the full matrix: random rays 1.00, 1.05, 1.06 of OptiX; coherent 1.10 (100k), 1.19 (1M), 1.24 (8M).
Next, for the remaining coherent gap on 1M and 8M (cam, G142):
- D1. Fixed launch cost: the ratio falls toward 1 when the same kernel launches twice the rays (R 28 instead of 14, OptiX launching the same 2,035,712 rays): 8M cam ratio below 1.15. (50 percent)
- D2. Warps per SM (W 8, 12 against 16, rounds adjusted) change the ratio by under 5 percent. (65 percent)
- D3. Blocked ray order (P, OptiX's launch order) changes it by under 5 percent. (75 percent)
- D4. Goal (all six cells within 1.10) reached after these: 25 percent.
