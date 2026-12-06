# Predictions: opacity micromaps on RTX 6000 Ada, traversal time and session behavior (2026-12-06, triton, GPU 1; written before any run of this task)

Part 1 (OptiX launches only, ttu/bench/Omm_1 unchanged: interleaved design of F228, all variants in one process, round robin, 30 rounds, N 100,000 and 1,000,000 triangles, 8,388,608 random rays, disc shaped alpha hole by primitive id mod 4). Variants: A any hit alpha test (no micromap), D same triangles opaque (no any hit, the "without micromaps" reference), B(L) 4 state micromaps with an any hit program for the unknown states, C(L) 2 state micromaps (unknown = opaque), no any hit, L = 2, 4, 6, 8. Reference numbers: F228 and F240 (RTX 4090).
- O1: any hit invocations of B(L) over A: 0.55, 0.14, 0.04, 0.01 at L 2, 4, 6, 8, each within a factor 1.3 (70). Results of B equal A on every ray (hit, primitive, t) (85).
- O2: time of B(L) over A: 1.02 to 1.15 at every L (the hardware lookup costs what the saved any hit calls save), none below 0.95 (55). Time of D over A: 0.55 to 0.8 (50).
- O3: C(L) wrong against A on 34, 12, 3, 0.8 percent of rays (L 2, 4, 6, 8), each within a factor 1.5 (65). Time of C(L) over D: 1.0 to 1.4 (50).
- O4: GAS size with micromaps 1.1 to 1.4 times the plain one (45).
Part 2 (session behavior, our own checked loop kernel, light `new` build of TPCFast_1, OptiX group copy unchanged: NO new TTU sequence type). Needs one harness change: setup3 gets an option `--omm L` (host code only) that builds the C(L) micromap array and attaches it to the soup GAS (geometry flag DISABLE_ANYHIT as --gopaque, pipeline flag allowOpacityMicromaps for the OptiX reference). soup:100000, random rays (make_rays), one SM first, then 35 SMs; every ray compared with OptiX's own answer on the same GAS; stage gate for every new build; one warp hit and miss rays (a ray through a corner of a one triangle soup: opaque; a ray through the hole centre: transparent; a ray that misses) before anything bigger.
- S1: the unchanged group runs on a micromap GAS without fault or hang, every ray equal to OptiX's (hit, primitive, t) at L 2, 4, 6. (70)
- S2: sessions per ray on C(L) within 0.95 to 1.15 of D (same triangles, opaque): the unit resolves micro triangle states inside the session, no extra returns for the 2 state case. (55)
- S3: sessions per ray fall with L only through the hit fraction (fewer hits, fewer resumes), never rise above D's by more than 15 percent. (50)
- S4: rate per SM of C(L) 0.8 to 1.1 of D at 20 warps (the micromap lookups cost up to 20 percent). (45)
- S5: result words: the stored words of a hit are the same kinds as without micromaps (hit flag, primitive, t, u, v, leaf address words); no new word is set. In the one warp raw record (all 22 result registers, plain build) the words of an opaque hit differ from the plain GAS only in address and leaf block words. (40)
- S6: protocol: nothing changes (same group, same N count, same close rule) for the 2 state case. A 4 state GAS with unknown states needs a candidate (any hit) decision in the kernel: NOT run here (needs a new kernel behavior, ask first). (60 that nothing changes)

## Decision rules fixed now
- "Equal to OptiX" = hit, primitive and t bit equal on every ray, 0 differences; any difference stops the run and is reported with the first ray.
- Time ratios use the median over processes of the per process median of the 30 interleaved rounds; process to process placement noise 3 to 14 percent (F228) is the resolution; a ratio within 10 percent of 1 is "no change".
- If the unchanged group faults, hangs or returns a result word kind not seen before on the micromap GAS: stop at once, report, no larger launch.
