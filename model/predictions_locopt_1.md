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
