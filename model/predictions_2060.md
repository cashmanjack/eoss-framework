# Core set predictions for the RTX 2060 Mobile (Cashman-laptop, TU106, SM75), written 2026-12-14 BEFORE any TTU or OptiX benchmark on it

Pre-registration for Phase D. Run on this GPU before writing: gpucfg detection; plain CUDA placement probes; plain CUDA chase and Cache_1/Cache_2 (predictions committed first, model/predictions_2060_cache.md); OptiX one triangle launches (GAS, IAS, 17 flag/mask/tmax variants) only to read OptiX's own code (memdump, decode only); OptiX GAS builds copied out (BVH_6 bvhbuild, no launch). No timing of any ray tracing has been taken here, and no TTU code of ours has run on this GPU.

## Inputs
| | RTX 6000 Ada (triton) | RTX 5090 (pc14) | RTX 2060 Mobile (this laptop) |
|---|---|---|---|
| Architecture | Ada AD102, SM89 | Blackwell GB202, SM120 | Turing TU106, SM75 (first RT core generation) |
| SMs / TPCs | 142 / 71 | 170 / 85 | 30 / 15 (2 SMs per TPC ASSUMED from the public layout; whether the RT unit is per SM or per TPC on Turing is open) |
| L1 (measured, chase) | about 96 KB effective, 41 cycles | about 96 KB, 46 | 64 KB hard edge, 40 to 41 cycles |
| L2 | 96 MB, hit about 290 | 96 MB, 349 | 3 MB, hit 234 (flat to 2.5 MB) |
| DRAM (chase) | about 650 | 862 | 480 to 554 (moves with the SM clock) |
| Driver | 580 | 580 | 595.112.07 (not validated for TTU; no Ada data on 595) |
Clock: SM clock not locked (no sudo), 80 W laptop part; every timed run logs NVML SM clock, power and temperature and records clock64 against globaltimer per launch (F593: short launch NVML clocks are not trusted).

## What Phase B found that changes the setup (decode only)
- The single GAS pipeline's traversal group on SM75 is NOT the SM89 one: plain TTUOPEN (no DUAL), fuse 11 (6 stores incl. 0x110 and a 0x100/0x110 vs 0x200 predicate pair, GO, 4 loads 0x300, 0x310, 0x380, 0x390). The IAS pipeline's group is the SM89/SM120 IAS shape (DUAL, fuse 15, 8 stores, 6 loads ending at 0x3D0).
- OptiX GAS nodes here hold at most 10 children (slots 10 and 11 always empty), so trees are deeper than on SM89 for the same scene.
- Driver 595 vs 580 is a confound for both: these may be newer OptiX code, not Turing.
Consequence: Latency and Throughput items below are predicted for whichever group Phase C ports; numbers that depend on group shape are marked (G).

## The assumption behind every number
Null hypothesis H0: inside the SM and unit, Ada's cycle costs; the memory part rescaled by this chip's own chase latencies (the F409 method that closed the 5090 misses: L2 ratio 234 / 290 = 0.81, DRAM ratio 550 / 650 = 0.85). Alternative H1: the first generation unit is slower per node and per triangle (NVIDIA describes Ampere's triangle rate as 2x Turing and Ada's as 2x Ampere); under H1 unit dominated items are 1.5 to 4 times the H0 value. I give my probability that each H0 range holds; for unit dominated items it is low, because I expect H1.

## Predictions (cycles unless said)
1. Latency_1 (one triangle, one warp, warm, second trace in the same kernel) (G): H0 782, range 700 to 900, p = 0.3. H1 central 1,300 (range 1,000 to 2,500). Across launches, L2 warm: H0 1,470 (782 + 848 x 0.81), range 1,300 to 1,700, p = 0.3. Cold after a 32 MB flush: H0 2,330 (782 + 1,818 x 0.85), range 2,000 to 2,700, p = 0.3. Hit, t, u, v, primitive bit exact against OptiX and the CPU reference: p = 0.9 (given the group copied byte for byte).
2. Latency_2 (depth sweep, warm, one warp): per added level in the in kernel second trace: H0 43 cycles (range 30 to 60), p = 0.3; H1 60 to 150. Scene to depth map differs from Ada (10 wide nodes): grid 2,500 at depth 3 to 4 (not 3), 12,000 at 3 to 5.
3. Latency_6 (cold minus warm, one triangle): H0 860 (1,818 x 0.85 minus 848 x 0.81 = 1,545 - 687), range 700 to 1,100, p = 0.5 (memory dominated, so H0 more likely here).
4. Throughput_1 (one SM, one triangle, coherent, light 16 byte or checksum kernel, steady state from completion gaps, F410): rays per cycle at 1 / 2 / 4 / 8 / 16 / 20 warps: H0 0.0195 / 0.031 / 0.0445 / 0.058 / 0.080 / 0.090, plateau 0.14 to 0.148; p = 0.25. H1 plateau 0.04 to 0.10. Saturation reached by 8 warps or fewer per SM (F727: 4 warps per SM on Ada): p = 0.6.
5. Throughput_8 / F727 (siblings 2k, 2k+1, long coherent queries, light kernel): if Turing is per TPC as Ada: pair 1.00 to 1.05 times one SM; if per SM (NVIDIA's public "one RT core per SM"): 1.9 to 2.0. I predict per TPC as on Ada (1.00 to 1.05), p = 0.55. Two SMs in different TPCs: 1.95 to 2.0, p = 0.85. Random ray and identical hit cases follow the same kind as the long miss case, p = 0.6.
6. Throughput_6 (whole GPU, long coherent queries, one block per TPC, 32 warps): 15 TPCs give 14.6 to 15.0 times one SM, p = 0.7 (on a laptop the clock may drop under full load; the per launch clock record decides). All 30 SMs: 15.0 to 15.6 times if per TPC, about 29 to 30 if per SM.
7. Memory_2 (node cache capacity by second session saving, since ncu needs sudo here; Memory_2's counter method needs RmProfilingAdminOnly 0): the saving is flat up to about 40 KB and half gone at about 64 KB (the L1 edge), range 45 to 90 KB, p = 0.55. If ncu becomes available, refetch fraction 0 below 40 KB and above 0.5 by 100 KB.
8. Memory_5 (sibling L1 warm sharing): if per TPC: trace on the sibling right after its partner costs the partner's second trace (within 10 percent), p = 0.5; other TPC equals the alone warm value.
9. Node state (F150, F159, F161, F162, F174, F411): saved fraction 0.55 to 0.70 for small BVHs, falling between 64 and 260 KB; TTUCCTL (own or sibling SM) removes the whole saving (0.00 to 0.05), p = 0.7 own, 0.55 sibling; a gpu scope fence on the own SM removes about half, on both SMs all of it, p = 0.55. 1 MB of ordinary loads on the own SM removes about half beyond the wait, p = 0.55.
10. F728 (no prefetch): after a traversal from a flushed L2 (32 MB flush), exactly the entered nodes and the leaf blocks of entered leaf boxes are in L2, 0 extra, 0 missing, p = 0.7. Per level DRAM cost about one DRAM access (480 to 560 cycles), p = 0.6.
11. F428 (OptiX only, spheres vs custom AABB): I expect (unverified, from memory) that Turing has no sphere test in the RT core, so OptiX's built in sphere runs as a program on the SM; then on SM75 the built in sphere costs about as much as a custom primitive per sphere, ratio 0.7 to 1.5, p = 0.5 (F428 on the 5090: 7.7 times below a custom primitive for one warp).
12. F430 (OptiX only, stacked triangles N = 1 to 4,096): linear in N (R2 above 0.99), p = 0.8. Saturation slope per triangle per ray per SM: 2 to 6 cycles (Ada 1.34, 5090 0.94), p = 0.5. One warp slope 70 to 200 cycles per triangle (Ada 69, 5090 82), p = 0.5.

## What a miss would mean
- Items 1, 2, 4 inside the H0 ranges: Turing's unit has Ada's per cycle costs in these scenes; the whitepaper triangle rate gaps would then be about the intersection test only.
- Item 5 at 2.0: Turing has one unit per SM, so the per TPC sharing is new in Ampere or Ada; the TPC parts of the model are generation dependent.
- Item 7 edge far from 64 KB: the node cache is not the L1 on Turing.
- Group dependent items off: compare with the other group (single GAS fuse 11 vs IAS fuse 15) before blaming the unit.
- Spread between repeats beyond 5 percent: thermal or power state; check the per launch clock record first.

## Safety for the runs that follow
Stage 1 only after check_seq ALL PASS and stage 0 for that build hash (stagegate), group copied byte for byte from OptiX's own SM75 code, 1 warp and 1 launch first, timeout -k 2 30, stop at the first fault or hang. Light (16 byte or checksum only) loop kernels only, never the 56 byte store heavy kernels (F643, F647). 32 MB L2 flush. Scenes capped to fit 6 GB.
