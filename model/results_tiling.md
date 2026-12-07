# Results: box rejection, leaf window (hardware) and sphere tiling kill test (CPU), 2026-12-07, tethys
Predictions: model/predictions_bvh_window_tiling.md. Code: ttu/bench/BVH_7/run2.py, ttu/harness/setup3 (--poke-window), ttu/bench/Tile_1.
## Hardware (GPU 1, one warp, stage 0 gate 13 cases passed, 13 stage 1 launches, no fault, no hang)
| Test | Prediction | Result |
|---|---|---|
| E4: vertex 1 x field 0.75 to 1.5, rays outside the stored slot box (x above 0.75) | those 4 of 16 outside rays miss (75 percent) | 16 of 32 hit: exactly the rays inside the stored box; all 4 outside rays missed (all 32 lanes matched the CPU prediction in hit, t, u, v) |
| W1: +0x14 first reference 0 to 1 | slot 0's window empty: triangle 0 invisible, overlap rays fall to triangle 1 (t 3) | exactly that, 20 of 32 hit, all lanes matched |
| W2: slot 0 end triangle 1 to 2 | slot 1's window empty: triangle 2 rays miss | exactly that, 16 of 32 hit, all lanes matched |
Miss tiles all ones in every case. Hit tile: the first lane's ray gives t 2 (E4, W2) or 3 (W1) as predicted.
Meaning: the unit tests the stored slot box before the triangle. This is consistent with F682's z edit (triangle moved along the ray direction, so the ray still crosses the stored box; not checked separately). And the leaf window (cursor start in +0x14 and each slot's end triangle) decides which block references a slot tests, as the cursor model said.
## Sphere tiling kill test (CPU only)
Real OptiX custom primitive GAS (compacted) of cubes +-r, exact CPU walk of the decoded tree (cwalk), 65,536 queries (first points).
| | uniform 262,144, r 0.021 | Porto 1M, r 4.29e-6 |
|---|---|---|
| true neighbors per query (self included) | 10.94 | 15.27 |
| exact cube hits | 19.84 | 19.36 |
| (a) OptiX cubes: candidates | 21.89 | 19.49 |
| (a) nodes visited | 15.96 | 10.83 |
| (a) bytes (per point) | 5.26 MB (20.1) | 19.8 MB (19.8) |
| (a) depth of the deepest leaf slot | 8 | 11 |
| (b) 6 boxes: candidates | 15.45 | 17.28 |
| (b) 9 boxes: candidates | 14.58 | 15.27 |
| (b) 12 boxes: candidates | 14.15 | 15.27 |
| (b) best covering volume vs the cube (6, 9, 12 boxes) | 0.755, 0.707, 0.684 (grid rounded 0.764, 0.718, 0.695) | same |
| (b) point nodes entered per query | 19.84 | 19.36 |
| (b) upper tree nodes visited (12 wide, k-d order; Morton order 35.0 and 663) | 32.8 | 21.7 |
| (b) bytes (per point): 128 node + 128 leaf block + 12 wide upper tree | 70.2 MB (267.6) | 267.6 MB (267.6) |
| (b) depth, nodes on a path | 7 | 7 |
No true neighbor was missed in any tiling (grid rounding outward, cuts snapped to the grid). Tilings: k-d guillotine partitions with tight boxes of ball and cell, Powell on cuts, 10,000 random shapes per k. Porto is 2D (z = 0): the disc's cross section is covered to 1.14, 1.11, 1.08 of the disc area, and with 9 or 12 boxes the candidates equal the true neighbors.
Verdict: candidates fall by 29 to 35 percent (uniform) and 11 to 22 percent (Porto), but node fetches per query rise 3 to 5 times (uniform 52.6 against 16.0; Porto 41.1 against 10.8) and the tree is 13 times larger. A GPU test does not look worth it.
