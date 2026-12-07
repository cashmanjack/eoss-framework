# Results: 4 state opacity micromaps on our own checked kernel (2026-12-06, triton, RTX 6000 Ada GPU 1, driver 580.196.11; predictions model/predictions_omm4.md, committed first)
Scene and checks as F700 (model/results_omm_run2.md): soup:100,000 random triangles, random rays, closest hit, geometry DISABLE_ANYHIT (no any hit program), light `new` build of TPCFast_1, OptiX group copy unchanged, setup word recomputed for pipeline word 0x11400 (the same words as the 2 state runs), micromap per triangle = primitive id mod 4, L = 2, 4, 6. New: setup3 `--omm4` (host code only): 4 state array, micro triangles fully in the hole TRANSPARENT, fully outside OPAQUE, straddling ones UNKNOWN (even index: unknown opaque hint, odd: unknown transparent hint). Unknown fraction of micro triangles per pattern (host print): L 2 0.44 to 0.69, L 4 0.09 to 0.20, L 6 0.02 to 0.05. OptiX with no any hit resolves an unknown state by its hint.
Safety path: check_seq ALL PASS on both builds; stage gate before stage 1: plain 8 cases, 4 state 24 cases (57 s and 228 s) passed; smallest launches first (one block: corner, hole centre, miss; then random rays at 1 SM, then 35 SMs). No fault, no hang, nothing stopped.
## One block, 81,920 identical rays per case (every ray equal to OptiX)
Corner ray: hit at D and L 2, 4, 6. Hole centre ray: hit at D and L 2, miss at L 4 and L 6 (exactly F700's 2 state result). Ray that misses: miss. Sessions per ray 1.00 in all 12 cases.
## Random rays, soup:100,000, 20 warps per block, 128 rounds, 3 repetitions: EVERY ray equal to OptiX (hit, primitive, t): 0 differences in 81,920 rays at 1 SM and 2,867,200 rays at 35 SMs, at every level
| rows | D | L 2 | L 4 | L 6 |
|---|---|---|---|---|
| hit fraction (1 SM) | 0.831 | 0.791 | 0.723 | 0.698 |
| sessions per ray (35 SMs) | 1.000 | 1.601 | 1.200 | 1.054 |
| rays with more than one session (35 SMs) | 0 | 57.4 % | 19.3 % | 5.2 % |
| most sessions of one ray | 1 | 6 | 5 | 4 |
| rays per us, 1 SM, median of 3 | 50.1 | 42.5 | 41.7 | 38.9 |
| ratio to D, 1 SM | 1 | 0.85 | 0.83 | 0.78 |
| rays per us, 35 SMs, median of 3 | 1741 | 1526 | 1328 | 1394 |
| ratio to D, 35 SMs | 1 | 0.88 | 0.76 | 0.80 |
F700 (2 state, same scene): ratio to D 0.96, 0.81, 0.78 at 1 SM and 0.85, 0.81, 0.74 at 35 SMs. 4 state against 2 state: within 12 percent everywhere (1 SM 0.88, 1.02, 0.99 of the 2 state rate; 35 SMs 1.00, 0.91, 1.05). Repetition spread at 35 SMs: L 4 1325 to 1405, L 6 1394 to 1397, L 2 1520 to 1528.
## What the unknown states do
The unit leaves the session at an unknown micro triangle and the kernel's loop resumes it: the share of rays with a second session (57, 19, 5 percent) follows the unknown fraction of micro triangles (0.44 to 0.69, 0.09 to 0.20, 0.02 to 0.05) and the extra sessions appear only with the 4 state array (2 state: exactly 1 session in every case, F700). The final answer is still OptiX's on every ray (so the loop kernel's handling of the unknown candidate gives the hint's answer here; not examined further: which words the extra sessions return was not read).
## Limits
One scene family (soup:100,000, disc holes), geometry with no any hit program (DISABLE_ANYHIT): a real any hit decision for unknown states (a program that accepts or ignores by its own rule) is NOT tested; the hint rule was the only decision. No micromap array with the unknown hints of both kinds in other proportions. Raw: /dev/shm/omm4/raw (1.6 GB, tmpfs, not kept), summary notes/omm4.
## Scoring of predictions
O1 held. O2 held (same word 0x11400 works). O3 held: every ray equal at every level (predicted 45). O4 missed: sessions per ray 1.601, 1.200, 1.054, not 1.000 (the prediction's second branch, extra sessions only for rays touching unknown micro triangles, is what happened; its size guess "5 to 25 percent at L 4 and 6" fits L 4 (19 percent) and not L 6 (5 percent at the edge)). O5 mostly held: within 10 percent of the 2 state rate except 1 SM L 2 (0.88) and 35 SMs L 4 (0.91). O6: the one block cases equal F700; the guess that L 2's hole centre differs (40 percent) missed.
