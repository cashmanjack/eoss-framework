# Cost per box entered on RTNN's trees with point queries: results (2026-12-04, tethys, RTX 4090 GPU 1)
Predictions model/boxcost/predictions.md. Drivers ttu/bench/Boxcost_1 (run.py part A, whole.py part B). Raw in /dev/shm/boxcost only. v3 is not changed. No fault, no hang.

Trees: our OptiX build over point +- r reproduces RTNN's own trees on all six (same node count; node, leaf slot and primitive counts per query equal v3's to 4 digits).

## A. Nodes alone (leaf boxes moved out of reach; one session per query; one SM, 32 warps; 8,192 queries; 16 warps agrees within about 10 percent except uniform K 5 Morton order, 13)
| tree | nodes per query | cycles per node, random order | Morton order |
|---|---|---|---|
| uniform K 5 | 18 | 6.6 | 5.5 |
| uniform K 50 | 49 | 4.8 | 3.2 |
| uniform K 128 | 83 | 4.3 | 2.4 |
| Porto K 5 | 47 | 4.2 | 2.7 |
| Porto K 50 | 483 | 2.8 | 1.4 |
| Porto K 128 | 1,682 | 2.7 | 1.3 |
Checks: OptiX made no intersection call on the edited trees; no lane returned an answer or pending work; node visits unchanged by the edit (CPU walk).

## B. Whole search (rehosted kernel, all 128 SMs, uniform 1M, 262,144 queries; exact against OptiX)
| tree | cycles per box entered per SM, random order | Morton order | sessions per query | leaf slots per query |
|---|---|---|---|---|
| K 5 | 13.2 | 9.8 | 22.7 | 21.6 |
| K 50 | 11.6 | 9.9 | 151 | 149 |
| K 128 | 11.5 | 10.2 | 343 | 340 |
All candidate work is included, so this is only an upper bound on what a box costs. One session per leaf slot entered, nearly exactly. Porto not run (up to 2,314 sessions per query, checked loop bounded at 1,000).

## Does 5.5 fit?
- As a cost per NODE: only on the smallest tree (uniform K 5). Elsewhere nodes cost 1.3 to 4.8 cycles, up to 4 times less.
- As a cost per LEAF SLOT, which is 54 to 91 percent of the boxes v3 charges: NOT TESTED. Entering a leaf slot cannot be separated from returning its candidates. B does not contradict it (9.8 or more per box with everything included).
- So v3's term 5.5 (n + l) is not a measured traversal cost. It is mostly a charge per leaf slot (answer), which the measurement of F538 did not isolate either.
- Size of what was tested: A's node cost applied to RTNN's measured times (RTX 6000 Ada cells) is 23 to 28 percent of uniform K 5, 5 to 7 percent of uniform K 50, 0.2 to 2 percent elsewhere. v3's 5.5 (n + l) is 8 to 51 percent.

## Predictions
- P1 (1 to 4 cycles per node, random order): MISSED on uniform (6.6, 4.8, 4.3) and on Porto K 5 (4.23); held on Porto K 50 and 128 (2.8, 2.7).
- P2 held: random over Morton on Porto 1.6, 2.0, 2.1.
- P3 (spread under 2 times): MISSED, 2.5.
- P4: held on uniform (9.8 to 13.2); Porto not run.
- P5 (nodes under 5 percent of RTNN in every cell): MISSED on uniform K 5 and K 50 random order.

## Limits
One SM for A (other SMs' L2 and memory traffic absent); one GPU; times of RTNN are from another Ada GPU; B is not RTNN's program; queries are samples; the warp's slowest query sets part of each chunk (median warp lasts 0.55 to 0.8 of its chunk), so A's cycles per node may be high by up to that tail.
