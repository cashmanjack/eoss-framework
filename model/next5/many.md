# Choosing among N instances (2026-12-04, tethys, RTX 4090 GPU 1). Predictions in predictions.md
OptiX only (ttu/bench/Inst_2), one level, single level flag, N translated instances of one triangle. H of them stacked along the ray (t = 1 to H), the rest elsewhere in a flat grid. 3 processes, medians; every lane's hit count and distance right in all 104 cases; spread at most 2.2 percent.
A first run stacked the boxes 2 apart, past the ray's tmax for H = 8 (only 5 in reach); it was caught from the numbers, the spacing fixed and everything rerun (both raw files kept in /dev/shm/many).

One warp = cycles per trace of a 32 lane warp. Saturated = cycles per ray per SM.
| | N = H | N = 16 | N = 64 | N = 256 | N = 1000 |
|---|---|---|---|---|---|
| one warp, miss, H 1 | 2002 | 2002 | 2044 | 2084 | 2084 |
| one warp, miss, H 2 | 2226 | 2260 | 2264 | 2311 | 2315 |
| one warp, miss, H 4 | 2619 | 2676 | 2670 | 2736 | 2707 |
| one warp, miss, H 8 | 3457 | 3509 | 3544 | 3667 | 3628 |
| saturated, miss, H 1 | 8.5 | 8.5 | 8.5 | 8.5 | 8.5 |
| saturated, miss, H 2 | 14.9 | 14.9 | 14.9 | 15.0 | 15.0 |
| saturated, miss, H 4 | 27.9 | 28.0 | 28.1 | 28.3 | 28.3 |
| saturated, miss, H 8 | 53.9 | 54.3 | 54.3 | 54.6 | 54.6 |
| one warp, hit, H 1 | 2157 | 2158 | 2201 | 2243 | 2243 |
| one warp, hit, H 8 | 2190 | 2278 | 2279 | 2365 | 2365 |
| saturated, hit, H 1 | 14.8 | 14.8 | 15.5 | 15.8 | 15.8 |
| saturated, hit, H 8 | 15.1 | 13.7 | 13.8 | 14.0 | 14.2 |

- N hardly matters: from 1 to 1,000 instances adds 80 to 90 cycles at one warp (in steps near 64 and 256) and nothing to saturated misses.
- Each instance box the ray enters and finds nothing in: about 200 to 220 cycles at one warp and 6.4 to 6.6 cycles per ray per SM saturated, the same from H 2 to 8.
- Hits: the extra boxes are nearly free here (the nearest holds the hit, the rest start beyond it). That is the favourable order; a hit in the farthest box was not measured.
Predictions: N1 held (N = 1,000 is 1.04 times N = 1), N2 half: constant yes, "more than 500 cycles" MISSED (about 210), N3 held.
## Limits
Translated instances of one one-triangle structure (always cached), boxes that do not partly overlap, identical rays across lanes up to a small jitter, no instance culling by mask.
