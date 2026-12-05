# Hit in the farthest of H entered instance boxes (2026-12-05, tethys, RTX 4090 GPU 1). Predictions in predictions.md
OptiX only (ttu/bench/Inst_3), one level, N translated instances of one triangle, H of them stacked along the ray. Stacked instances that must miss are moved by (-0.4, -0.4): the ray crosses their box and passes outside their triangle. 3 processes, medians, 156 cases, every lane's hit count and distance right, spread at most 1.2 percent.
One warp = cycles per trace of a 32 lane warp. Saturated = cycles per ray per SM (2^21 rays). Rows below are N = H (N up to 1,000 adds at most about 140 cycles at one warp and 1.0 saturated).
| | H 1 | H 2 | H 4 | H 8 |
|---|---|---|---|---|
| one warp, hit in nearest | 2157 | 2190 | 2190 | 2190 |
| one warp, hit in farthest | 2158 | 2356 | 2802 | 3616 |
| one warp, all miss | 2002 | 2225 | 2618 | 3457 |
| saturated, hit in nearest | 14.8 | 15.1 | 15.1 | 15.1 |
| saturated, hit in farthest | 14.8 | 16.8 | 28.7 | 54.6 |
| saturated, all miss | 8.5 | 14.9 | 27.8 | 53.8 |
- One warp: farthest hit is the all miss cost of H boxes plus about 130 to 180 cycles; each extra box about 210 cycles.
- Saturated: farthest hit is within 2 cycles of all miss from H 2 on (not hit cost plus miss boxes). At H 8 it is 3.6 times the nearest hit.
- The all miss rows repeat F631 (2002, 2226, 2619, 3457) on this changed geometry.
Predictions: F1 held, F2 half (H 4 and 8 held; H 2 MISSED, 16.8 against 21.5), F3 held, F4 held.
## Limits
One triangle per instance (always cached), boxes entered in order along the ray with equal footprint size, identical rays across lanes up to a small jitter.
