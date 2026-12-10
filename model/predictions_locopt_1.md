# Predictions: LocOpt_1 (2026-12-10, triton, RTX 6000 Ada GPU 1). Written before any run of the task they cover.

## Task 1(a): start at a depth 2 inner node with the climb bit (bit 31 of the 0x180 high word)
Setup: one warp (32 rays, hit and miss), own encoder triangle kernel (build_patch --emit, standard layout), opaque, closest hit, resume until no pending entry, soup:2000 and soup:100000, against OptiX in the same process. Start sets: root (control), root with the bit (control), one depth 2 node per ray with the bit (random node; node whose box holds the ray origin), the same without the bit.

Background (F524, F527, F664, F665): the climb goes to the stored parent and takes the children AFTER the stored slot in the parent's own distance order (entry distance, ties by slot). Children before the start node in that order are treated as done.

Predictions (confidence):
- P1 (0.85): it is NOT exact. With random depth 2 start nodes and the bit set, some rays differ from OptiX on both scenes.
- P2 (0.75): every wrong ray's true hit lies under a sibling (at the start node's level or above) that is before the start node's path in that parent's distance order; none lies under the start node or a later sibling.
- P3 (0.65): origin containing start nodes also give at least one wrong ray out of 32 or of a larger set (overlapping soup boxes tie at entry distance tmin, and the lower slot is skipped).
- P4 (0.9): root and root with the bit are exact; without the bit, only rays whose hit lies under the start node are right.
- Kill rule: any wrong ray with the bit set stops Task 1 (no grid, no Task 1(b)).

## Task 2: TPC pinned, slab ordered scheduling (written after the stage 0 gate, before any stage 1 run of these kernels)
Rays: 7,574,432 (soup 8,000,000, GAS 382 MB) and 7,728,000 (soup 32,000,000, GAS 1.52 GB) random hit rays, 16 bit origin Morton, exact against OptiX.
Arms: indirect (one ray per lane, indc and seqc, 4 and 16 warps), gathered Morton in hardware block order (basec), and a 108 or 430 round kernel whose ray order is a static schedule applied in the gather:
flat (blocks spread over the sorted array), pinned with K = 1, 8, 32 slabs (one contiguous chunk per TPC per slab, its two SMs alternating warps). Load is balanced only statically (no queue, no stealing).
Known for comparison (F695, 8,000,000): end to end 2.58 ms (indirect sorted hits, 4 warps), trace of gathered sorted rays 1.74 ms.

Predictions (confidence):
- T1 (0.6): pinned K=1 trace is within 0.95 to 1.10 times the speed of flat on both scenes: sibling sharing of L1 is a small effect for rays sorted by origin only.
- T2 (0.65): slabs add less than 10 percent on 8,000,000 and less than 25 percent on 32,000,000 (L2 hit rate up, DRAM bytes down on 32,000,000).
- T3 (0.7): no scheduled arm beats the best existing arm (indirect or gathered Morton) end to end by more than 5 percent on 8,000,000.
- T4 (0.55): the multi round kernel in flat order is 0 to 20 percent slower in trace than the one ray per lane gathered kernel (every lane waits for its warp each round, no refill of blocks).

## Task 3: depth first repacked GAS, and the sibling prefetcher (before any run on a rewritten tree)
Repack (repack.h): in place, depth first, [child group][own leaf blocks][subtrees]; shared leaf blocks copied once per node; only +0x10, +0x18, +0x1c change.
Predictions:
- R1 (0.8): OptiX on the rewritten tree equals the stored reference of the original tree on every ray, and our kernels equal it too (0 wrong).
- R2 (0.65): trace time changes by less than 8 percent in either direction for every arm on 8,000,000; on 32,000,000 the repacked tree is 0 to 10 percent faster for gathered sorted rays.
- R3 (0.7): DRAM bytes read change by less than 10 percent (a ray touches the same 128 byte lines; only their neighbours change).
- R4 (0.6): the one round kernel on 71 even SMs alone is not available; the 216 round kernel on 71 even SMs is within 0.90 to 1.0 times the speed of 108 rounds on all 142 (the RT unit is per TPC).

## Task 4 (part): heavy clustered Porto and where its stragglers come from (before any run of it)
Workload (b): Porto 1M, the same 65,536 queries, radius 4 times F730's (CPU sample of 400 queries: candidates in the box mean 165, p99 945, max 2,229). Existing Warp_1 kernels only (exact against the CPU); no new SASS.
Predictions:
- H1 (0.6): warp duration still correlates more with the largest session count of its lanes than with the largest neighbor count.
- H2 (0.55): persistent warps gain more on (b) than the 1.24 times they gained on (a).
- H3 (0.65): max over median warp duration on (b) is above 2.
