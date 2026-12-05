# TPC sibling pairs with the light kernel, saturated costs, one SM ceiling (2026-12-05, tethys, RTX 4090 GPU 1; F644 to F647)
Predictions: predictions.md. Runners ttu/bench/TPCFast_1 (run.py, sum.py). Raw (not in git): notes/tethys/tpcfast. Persistent loop kernel (OptiX group copy, check_seq), 20 warps per SM, one block per SM.
Stage gate before stage 1. Every ray of every running block equals OptiX. Medians of 3. No fault or hang.
Old kernel: 56 B stored per ray (F641's). Fast kernel: one 16 B record per ray, fewer loads (--coal --hoist --lean-ld), here with the SM filter.

## F644. Sibling pairs (units of one SM running the same kernel); pair rate in rays/us per TPC
| rays (workload) | old: one SM rays/us | old: sibling | fast: one SM rays/us | fast: sibling | old pair rays/us | fast pair rays/us | two TPCs (old, fast) |
|---|---|---|---|---|---|---|---|
| miss, 4 triangles | 42.3 | 1.30 | 110.9 | 2.00 | 55 | 222 | 2.00, 2.00 |
| miss, 16 triangles | 42.3 | 1.30 | 110.5 | 1.42 | 55 | 157 | 2.00, 2.01 |
| miss, 64 triangles | 42.1 | 1.13 | 47.9 | 1.01 | 48 | 48 | 2.01, 2.00 |
| miss, 256 triangles | 13.3 | 1.01 | 13.5 | 1.00 | 13 | 14 | 2.08, 2.00 |
| identical hit, soup 200,000 triangles | 42.2 | 1.29 | 110.0 | 1.67 | 54 | 184 | 2.00, 2.00 |
| identical hit, 64 layer scene | 42.1 | 1.30 | 56.2 | 1.00 | 55 | 56 | 2.00, 1.99 |
| soup 200,000, s = 0.1 | 38.1 | 1.11 | 91.3 | 1.42 | 42 | 130 | 2.00, 2.02 |
| soup 200,000, s = 1 (random) | 24.7 | 1.06 | 42.9 | 1.08 | 26 | 46 | 2.00, 1.99 |

Fast kernel columns: a new record per ray. Reusing the lane's record (identical ray rows only) gives the same ratios (2.00, 1.42, 1.01, 1.00, 1.67, 1.01).
- Siblings do NOT always stay below 2.0. On 4 triangle misses they reach 2.00. Below 2.0 by: 0.58 (16 triangles, s = 0.1), 0.33 (soup hit), 0.92 (random), 0.99 to 1.00 (64 and 256 triangles, layered hit).
- Where the ratio is near 1, one SM alone already runs at what the pair delivers (48, 14, 56, 46 rays/us): one traversal unit's rate per TPC. Where it is between, one SM is held near 111 by the kernel side and the pair meets the unit.
- The old 1.30 on short queries was a property of the old kernel, not of the traversal unit (its pair stopped at about 55 rays/us where the fast pair reaches 222). What the old pair shared was not separated.

## F645. Saturated costs, one SM, 20 warps, fast kernel
SM clock: nvidia-smi samples while busy, median 2,730 MHz, range 2,520 to 2,730 (not measured inside the kernel). Cycles below use 2,730; at 2,520 they are 8 % lower.
- Triangles (identical miss rays on N parallel triangles): cycles per ray 56.6, 114.6, 201.9, 360.2, 748.1 at N = 64, 128, 256, 512, 1024. Slope 0.71 per triangle (0.65 at 2,520). F194 (4090): 0.67; F531 (triton, one node scenes): 0.56.
- Random miss rays on the F538 soup (100,000 triangles; 21.1 nodes, 1.5 leaf slots per ray): 47.8 rays/us with 81,920 distinct rays = 57 cycles per ray, 2.7 per node entered (2.5 at 2,520); 640 distinct rays reused: 42.2 rays/us, 3.1 per node. F538 (4090, one query per lane, span of a burst): 5.53. The sustained price is about half. The nodes per ray include the leaf and triangle work, as in F538.
- Not rerun: identical ray node price 0.56 (chains give at most 16 nodes, under this kernel's floor); leaf slot 10 to 12 of F625 (needs candidates returned to the kernel).

## F646. One SM with nothing stored per ray
--sumonly: per ray only OR and AND of the hit, primitive and t words; one record per lane after 255 rounds, checked: every round the same words and equal to OptiX.
| workload | with SM filter, 8 / 13 / 20 warps (rays/us) | sibling, two TPCs (20 warps) | no filter, one block, 8 / 13 / 20 warps |
|---|---|---|---|
| miss, 4 triangles | 104 / 111 / 114 | 2.00, 2.00 | 125 / 120 / 124 |
| miss, 16 triangles | 100 / 109 / 120 | 1.33, 1.89 | 121 / 121 / 125 |
| identical hit, soup 200,000 | 106 / 110 / 113 | 1.65, 2.00 | 117 / 120 / 125 |
- Removing every per ray store does not raise one SM (F643: 123 with a 16 B store). Stores are no longer the limit.
- One SM: about 125 rays/us on short queries with any of our kernels. One TPC's unit: at least 227 rays/us (4 triangle miss, pair 2.00 x 113.6), so the unit's own short query ceiling is still not found. What holds one SM near 125 was not separated.

## F647. Which findings used a store heavy loop or single query kernel
Persistent loop or persistent kernel storing 13 or 14 words per ray: 73, 75, 76, 78 (its baseline), 92 to 94 (F101 redid them lean), 264, 540, 614 (part d), 641, 643 (base row).
Throughput or saturation numbers from one query per lane kernels that store many words per ray (rate over the span of a burst): 23, 24, 27, 31, 32, 50, 52, 62, 63, 66, 74, 90, 105, 194, 197, 199, 407, 410, 412, 505, 513, 530 to 532, 535, 538, 619 (part A). Their short query rates and sibling ratios (e.g. 27, 32, 105, 412) should be read as kernel dependent until rerun; long query ones (50, the 256 triangle cases) agree with the rerun.
Rehosted search kernel with its own loads and stores: 542, 619 (part B), 625.
Kernel not checked here: 86, 89, 229, 243, 254.
The cost table's saturated rows: triangle 0.67 (F194) is supported (0.65 to 0.71); 5.5 per node for random rays (F538) is not (2.5 to 2.7 sustained); 0.56 identical node and 10 to 12 per leaf slot were not rerun.

## Predictions
Held: T1, T2, T5, T6, T8, C1, U2 on hit only (miss 4 against 16 differ 5.7 %: missed by a hair), U4, U6, U7, U8.
Missed: T3 (2.00 on 4 triangles), T4 (fast ratios are higher than the old ones, not lower), T7 (random rays: one SM 1.7 times faster), C2 (2.7, not 4.5 to 6.5), U1 (113, with the filter), U3 (miss 16: 13 and 20 warps differ 9 %), U5 (2.00).

## Limits
One GPU, one run day. Identical rays except the two soup rows. The fast kernel's one SM number with the filter (about 111) is lower than without it (about 123), so ratios of 2.00 mean "not shared at this rate", not that the unit is private to an SM. Checksum check: OR and AND equality proves every round gave the same three words.
