# Results: per node and per triangle costs with random rays (2026-12-04, triton, GPU 1). Predictions model/predictions_cost3.md. Driver ttu/bench/Cost_3/run.py (fit)
No fault. All rays miss. Raw notes/cost3 (private).

## Same nodes, every lane a different ray (hand built chains; one node triangle scenes)
| | one warp, node in L2 | one warp, in L1 | one warp, after DRAM flush | 32 warps, cycles per ray per SM |
|---|---|---|---|---|
| per node, 1 or 12 slots | 301 | 40.5 | 639 | 0.56 |
| per triangle (12 leaf slots, 12 to 59 triangles) | 48 | 13.4 | 84 | 0.56 |
Node numbers equal the identical ray ones (301 / 40.5 / 636, 0.56). The cost does not depend on the rays when the path is the same.
The triangle value of about 50 (F531) is the cold one; with the data in L1 a triangle costs 13 (new). The cold and DRAM triangle fits are not straight lines (a step down between 36 and 44 triangles), so read them as about 50 and 80.

## Independent random rays on a real tree (100,000 tiny triangles, 96 rays, one ray per launch; 3 to 62 nodes and 0 to 5 leaf slots per ray, counted from the tree)
| state | fixed | per node entered | per leaf slot entered | R2 |
|---|---|---|---|---|
| L1 cold | 796 | 332 (se 2) | 340 (se 15) | 0.999 |
| second session (warm) | 389 | 79 (se 1) | 78 (se 11) | 0.986 |
| after 256 MB flush | 1,248 | 702 (se 4) | 754 (se 36) | 0.998 |
So latency of a random ray is a count of boxes entered: about 330 cycles per node or leaf slot from L2, 700 from DRAM. Warm is 79, twice the chain's 40; not examined (these rays walk wide, scattered nodes; some may not stay in L1).
32 warps of different rays: 111 cycles per ray per SM at 20.4 nodes and 1.4 leaf slots per ray, 5.5 cycles per node entered, ten times the identical lane price of 0.56. With divergent rays the saturated rate is not set by 0.56 per node.

## Predictions
V1 to V6 held.

## Limits
Rays that hit nothing; tiny triangles, so leaf slots are few and per triangle cost is not measured on the soup. Node counts come from float64 box tests (the unit's test is slightly looser). Fixed terms differ between setups (cold: soup 796, chain 950); take the one from the matching setup. One scene size (fits in L2).
