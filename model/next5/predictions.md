# Graph flags, ray direction, many instances: predictions (2026-12-04, tethys, RTX 4090 GPU 1; written before any run of parts 2 and 3)
## 1. Flags
By source reading no studied program uses "any graph"; nothing to switch (not a prediction).
## 2. Zero length rays, +x, +y, +z, random per query (1M points uniform and Porto, queries = the points, half width = fair_prep r99 for K 5 and 50)
- D1: offered sets differ between some pair of directions for some queries on both datasets. (90 percent)
- D2: under 1 percent of queries differ in every cell. (55 percent)
- D3: the sets "strictly inside the primitive's own box" and "within r" are identical in all directions, every query. (90 percent)
- D4: TrueKNN style k lists (no recheck) differ for under one tenth as many queries as the offered sets. (70 percent)
## 3. Choosing among N instances (one level; N 1 to 1,000; each instance one triangle; ray inside H instance boxes, H = 1, 2, 4, 8)
- N1: with H = 1, the cost grows about with log N: N = 1,000 is under 2.5 times N = 1 at one warp. (65 percent)
- N2: each extra instance box the ray enters costs a roughly constant amount (within 30 percent from H = 2 to 8), more than 500 cycles at one warp. (55 percent)
- N3: saturated, each extra entered instance costs 3 to 12 cycles per ray per SM. (55 percent)
