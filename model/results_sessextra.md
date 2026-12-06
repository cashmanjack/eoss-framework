# Extra sessions per ray (F651, F652) and leaf slot cost on all SMs (F653) (2026-12-05, tethys, RTX 4090 GPU 1)
Predictions: predictions_sessextra.md (committed first, e5c0fd7). No fault, no hang. check_seq and stage gate for every build; hit and miss variant check for every build pair.
Runners ttu/bench/SessExtra_1 (run.py, analyze.py, margins.py, slotmap.py, walk2.cpp) and ttu/bench/LeafSlot_2. Raw notes/tethys/sessx, notes/tethys/leafslot3.

## Task 1: F651, F652. Workload: uniform 1M points (OptiX box tree, 93,064 nodes, point +- K 5 radius 0.0134 class), the 40,960 distinct point queries of F649, +z, one tree, leaf fraction 1
What can be compared with OptiX: OptiX's sessions are not visible, but its intersection program call log is (per ray, in order). Our side: the F649 loop kernel's session count per ray, and setup3's host driven
resume path (same sessions, one per round; it logs for each answer the first record of the candidate run). The first 4,096 rays of the earlier F649 files already showed OptiX calling the program 26.3 times per ray.
- Host driven resume path and the loop kernel (F649 nocommit build): sessions per ray equal on 40,960 of 40,960 rays (mean 22.720). The F649 difference counts (sessions minus CPU leaf slots: -1: 152, 0: 35,013, 1: 5,303, 2: 470, 3: 21, 4: 1) reproduce exactly.
- Our candidate answers, each expanded to its run of records, equal OptiX's intersection call log in the same order on 40,960 of 40,960 rays (mean 26.31 calls per ray; CPU walk 26.13 primitives per ray).
- Sessions minus answers that carry a candidate: 1 on 40,797 rays (the closing session with no candidate), 0 on 163 rays (the last answer had nothing pending). Never 2 or more. So there are no empty sessions between candidates, no restart sessions after a pending list overflow, no repeated candidate (no record appears twice in any ray, ours or OptiX's).
- The extra sessions are leaf slots the hardware enters that my CPU walk does not: answers minus CPU leaf slots 0 on 35,155 rays, +1 on 5,312, +2 on 471, +3 on 21, +4 on 1 (mean 21.72 against 21.57). The same rays have OptiX calls above the CPU primitive count (35,155 equal).
- Cause found: in 6,256 of 889,799 answered slots (5,748 rays) the query point lies OUTSIDE the slot's decoded box, by 0.0001 to 0.96 of the slot's grid unit (median 0.18; 4.8e-5 absolute median, 4.0e-4 largest). Axis and side of the overshoot: z above the box 4,505, z below 585, y below 591, x below 511, y above 36, x above 28 (the ray goes along +z). Per ray the number of such slots equals the extra answers on 35,155 + 5,256 + 463 + 21 + 1 rays; 64 rays (0.16 percent) have an extra answer that lies inside its box (not explained; node boxes may be the same effect one level up).
  The unit tests a box slightly larger than the stored one, up to one grid step, in ways that depend on axis and side. A uniform inflation of the CPU test does not reproduce it: by a fixed 1e-5 or by 0.01 to 2 grid units, equal slot counts on at most 35,475 rays (0 inflation 35,155).
- Pending list overflow (F534: climb above three waiting entries) is not the cause: a stack walk of my own (CPU, leaf slots and nodes waiting; order of visit not the unit's) has more than three entries waiting in every ray, and the mean extra is flat in the number of such moments (0.04 at 2 to 0.15 at 4 to 10).
- OptiX's own session count per ray stays unobserved. Its candidate sequence is identical to ours, including the extra slots, so the extra slots are the unit's behavior, not ours; whether OptiX also needs one session per answer is the assumption the rehost already rests on (F447, F500).
- For BITTU: sessions of a ray = answers with a candidate + 1 closing session; answers = leaf slots the unit enters, which is 0.7 percent above an exact CPU box test here (+z point queries). A session count predicted from a CPU walk is therefore 0.15 per ray low on this tree; the per slot cost of F649 changes from 6.88 to 6.83 cycles with answers instead of CPU slots.
- Limit: one tree, one ray direction (+z), one radius; the 14 percent is not a constant of the hardware. A tree on which the grid unit is larger or a different direction (F559: direction matters for what a zero length ray is offered) can give another share.

## Task 2: F653. Workload: uniform 1M points, same tree as Task 1, K 5 boxes, +z point queries, all 128 SMs of GPU 1 (one block of 20 warps per SM, 64 records per lane, 5,242,880 queries drawn from the points with replacement), F649's kernel
Kernel: --nocommit loop, 16 byte record per ray, no distance test, no per candidate store. Builds for 2, 16 and 128 blocks (smallest first), each with check_seq, stage 0 (hit, miss, box f 0 and 1) and a hit and miss variant check against its base build (equal hit, primitive, t, rounds; time 1.000 to 1.006).
Leaf slot fraction in reach 0 / 0.5 / 1, the tree and node count unchanged (18.30 nodes). Median of 3 runs of 40 launches; SM clock sampled by nvidia-smi while busy: median 2,520 MHz (range 2,520 to 2,730; the cycle numbers move up to 8 percent with the clock).
Cycles per ray per SM = ms x clock x 128 / rays. Sessions per ray equal CPU leaf slots + 1 + extra (0 to 6) on every ray, same count per ray in every run.

| order | fraction | leaf slots / ray | sessions / ray | ms (min to max) | rays/us, whole GPU | cycles per ray per SM |
|---|---|---|---|---|---|---|
| random | 0 | 0 | 1.00 | 2.458 (2.419 to 2.520) | 2,133 | 151.2 |
| random | 0.5 | 10.78 | 11.83 | 2.982 (2.974 to 3.241) | 1,758 | 183.5 |
| random | 1 | 21.57 | 22.72 | 4.771 (4.760 to 5.126) | 1,099 | 293.5 |
| Morton | 0 | 0 | 1.00 | 0.673 (0.662 to 0.674) | 7,793 | 41.4 |
| Morton | 0.5 | 10.78 | 11.83 | 2.384 (2.383 to 2.388) | 2,199 | 146.7 |
| Morton | 1 | 21.57 | 22.72 | 4.121 (4.116 to 4.440) | 1,272 | 253.6 |

- Slope f 0 to 1: random 6.6, Morton 9.8 cycles per CPU leaf slot per SM (6.55 and 9.77 per session). But random order is not a line: 0 to 0.5 is 3.0 and 0.5 to 1 is 10.2 cycles per slot (the 0.5 point is 17.5 percent under the line); Morton is a line (9.8 and 9.9; 0.5 point 0.5 percent under).
- With the whole GPU running, a random order ray with nothing in reach costs 151 cycles per SM against 59 on one SM (F649), 2.6 times: random order node reads are limited by something shared between SMs (L2 or the tree's DRAM and L2 traffic; not measured). Morton order at f 0: 41 (below the one SM 59, whose queries were random).
- The upper segment, 10.2 (random) and 9.9 (Morton), is F625's 10.2 to 12.0 with a kernel that has no distance test and no per candidate store. So the F625 cost was mostly not the test and the stores: on all SMs a leaf slot costs about 10 cycles per SM also with the light kernel, against 6.9 on one SM alone. Why one SM alone is cheaper (the sibling SM of a TPC idle, or less memory contention) is not separated.
- One number from one kernel for the cost table: leaf slot entered, light kernel, uniform 1M, K 5, all SMs: 10 cycles per SM (10.2 random, 9.9 Morton, upper segment); one SM: 6.9.
- Limits: one tree, one radius, +z queries drawn with replacement (each point about 5 times, tree 37 MB inside the 72 MB L2); clock sampled, not read in the kernel; K 50 and 128 (F625 had them) not run.

## Stops
- Task 2 first go run: the per ray check stopped at the first Morton launch (2 blocks): my count files for Morton order were the first 2 x 640 x 64 rows of the 128 block sort, not the sort of that subset. A mistake in my check, the launch itself was fine. Count files now per block count, whole run redone (the random launches before it gave the same per ray sessions in the rerun).
- Task 1: the first pending stack proxy check was kept as run (it showed nothing); no other stop. No fault or hang anywhere.

## Predictions
Task 1: S1 held (40,960 of 40,960). S2 held, stronger than predicted (40,960 of 40,960 in order). S3 missed (no empty sessions; the extra sessions are candidate answers). S4 missed (not related to pending entries). S5 held (same candidates as OptiX).
Task 2: A1 held for the end points of random order (6.6), but the line is not straight. A2 missed (Morton 9.8 above random 6.6). A3 missed (random 151, Morton 41). A4 held for Morton, missed for random (-17.5 percent).
