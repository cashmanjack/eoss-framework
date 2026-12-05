# Farthest instance hit, and mask 0 again (2026-12-05, tethys, RTX 4090 GPU 1; written before any run of these parts)

## 1. Hit in the farthest of H entered instance boxes (ttu/bench/Inst_3, OptiX only; N 1 to 1,000, H 2, 4, 8)
The F631 scenes cannot be used unchanged: there every stacked triangle is under the ray. Here the stacked instances that must miss are moved by (-0.4, -0.4) in xy,
so the ray crosses their box and passes outside their triangle. Three orders on this geometry: hit in the nearest, hit in the farthest, all miss.
- F1: farthest hit costs about hit(H=1) + (H-1) times the miss box cost: one warp about 2,150 + (H-1) x 210 cycles, within 15 percent. (70 percent)
- F2: saturated, farthest hit costs about 15 + (H-1) x 6.5 cycles per ray per SM, within 20 percent. (60 percent)
- F3: nearest hit stays within 15 percent of its H = 1 cost for H up to 8. (70 percent)
- F4: every lane reports the hit at t = H (farthest) or t = 1 (nearest). (97 percent)

## 3. Mask 0 on our own sequences (ttu/bench/Mask0, the builds of F533, now on the 4090, hit and miss rays)
Known already: F190 and F195 (this machine), F533 (triton). This is a repeat with miss rays added; not a blind prediction.
- Z1: with an instance level, instance mask 0, ray mask byte 0, or both: the miss result, opaque and non opaque. (95 percent)
- Z2: single structure, ray mask byte 0: nothing rejected; opaque geometry comes back as candidates, every triangle on the axis, in the same order as non opaque. (90 percent)
- Z3: single structure, ray mask byte nonzero: one session commits the closest hit on opaque geometry. (95 percent)
- Z4: miss rays return no candidate under any mask. (95 percent)
- Z5: no fault, no hang. (95 percent)
OptiX documents (Programming Guide 8.1, instance build inputs): an instance is culled if rayMask & instance mask is 0. It documents nothing found by us for a bare structure; OptiX itself skips traversal for ray mask 0 (F192).
