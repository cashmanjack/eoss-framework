# Which part of a hit changes what a sibling pair delivers: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any run of this task)
Starting point (F540, F614): sustained sibling pair rate in units of one SM: identical miss 1.02 (1.01 on the 4090), identical hit soup 1.30 (1.29). Those two differ in scene as well as in hit or miss; here the miss is the MORE limited one.
New scene: 64 layered triangles. Three identical ray sets: miss (enters every box, hits nothing), last (enters every box, hits only the farthest layer), first (hits the nearest layer, which prunes the rest).
Hit path variants: opaque closest hit; opaque with terminate on first hit; non opaque (the hit comes back to the kernel, which commits it by shortening tmax and resumes). "Returned and never committed" is not run: the existing loop kernel always commits.
Units: pair rate over the one SM rate, 20 warps per SM, 64 rays per lane.
- S1: anchors replicate: par miss sibling 0.96 to 1.07, soup hit sibling 1.24 to 1.34. (90 percent)
- S2: on the new scene, miss and last differ by less than 0.05 (the commit itself does not matter). (60 percent)
- S3: miss on the new scene is at most 1.15. (55 percent)
- S4: first (opaque) is at least 0.10 above miss (short traversals leave more time outside the unit). (55 percent)
- S5: terminate on first hit against closest hit, same rays: within 0.05, for first and for last. (65 percent)
- S6: non opaque with a returned hit (last, first) is at least 0.15 above its opaque twin; non opaque miss is within 0.05 of opaque miss. (55 percent)
- S7: two TPCs give at least 1.95 in every variant. (90 percent)
- S8: every ray equals OptiX. (85 percent)

## Added after the first 90 runs (2026-12-05; written before the sweep below)
Seen: miss, last and first on the new scene all give 1.29 to 1.30 at about 42 rays per microsecond; par:256 (miss, 256 triangles) 1.01 at 13.3. Question: is it the length of the query? Miss rays on par:N:s, N = 4, 16, 64 (256 repeated).
- L1: the sibling ratio does not rise with N and ends at 1.01 at N = 256. (70 percent)
- L2: at N = 4 it is at least 1.2; at N = 64 at most 1.15. (50 percent)
