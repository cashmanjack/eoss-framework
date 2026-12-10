# F728: does the RT unit prefetch? (2026-12-09, triton, RTX 6000 Ada GPU 1)

Predictions: model/predictions_prefetch.md. Tools: ttu/bench/Prefetch_1 (run.py, summary.py), setup3 --probe. Own encoder TTU builds, stage 0 gate before stage 1, smallest launch first, no fault, no hang.

## Method
One warp, 32 lanes with the same ray, L2 flushed (256 MB read) before every launch, 20 launches. After each launch one plain thread times one L1 bypassing load of every 32 byte sector of the BVH in random order (the first load of a pass excluded). L2 hits read 516 to 632 cycles, DRAM 830 and up (probe cycles, overhead included); threshold 720, set from the first controls. Controls: with no traversal (stage 0 build) no sector reads as L2; a second probe pass reads every sector as L2.
This sees whatever is in L2 when the kernel has ended. It does not see L1 separately (L1 does not survive the kernel boundary; a fill from DRAM into L1 passes through L2).

## (b) Triangle BVH grid:2500 (157 nodes, 164,608 bytes, 5,144 sectors), one traversal per launch
| ray | what it does | sectors in L2 afterwards | CPU walk says needed | extra | cycles |
|---|---|---|---|---|---|
| R0 | misses every child of the root | 4 (the root) | 4 | 0 | 1,906 |
| R1 | hits one triangle | 16 (3 nodes, 1 leaf block) | 16 | 0 | 4,064 |
| R2 | enters leaf boxes, misses the triangles | 20 (3 nodes, 2 leaf blocks) | 20 | 0 | 3,974 |
| R3 | enters a node with leaf slots, none of its leaf boxes | 12 (3 nodes) | 12 | 0 | 3,283 |
Every needed sector was resident in all counted launches and no other sector in any. So: siblings of the nodes on the path stay in DRAM, the root's other children are not fetched, and the leaf block at +0x10 of a node (R3) is not fetched unless one of its leaf boxes is hit. Nodes and leaf blocks are fetched whole (all four sectors).

## (a) Chain of D nodes (custom primitive GAS boxov:4096 with hand written nodes), child 128 B or 4,096 B after its parent
| child | ray | D = 4 | D = 8 | D = 12 | cycles per level |
|---|---|---|---|---|---|
| 128 B | miss | 3,760 | 6,340 | 8,936 | 647 |
| 128 B | hit | 3,774 | 6,304 | 9,060 | 661 |
| 4,096 B | miss | 3,766 | 6,314 | 8,974 | 651 |
| 4,096 B | hit | 3,804 | 6,334 | 9,054 | 656 |
SM cycles, one warp, cold L2, median of 40 launches. The 128 bytes after and before each node stayed in DRAM in all 48 runs (including the stage 0 runs); only the chain's own sectors became resident. Each level costs one DRAM access (pointer chase DRAM 616 to 654, F26), with either spacing.

## Conclusion
No next line prefetch, no sibling or child prefetch and no speculative leaf fetch was seen: the unit's L2 footprint is exactly the nodes it enters and the leaf blocks of the leaf boxes the ray enters.
Limits: one warp and one ray (a prefetcher that only acts under load or on coherent warps would not show); triangle tree three levels deep, chain 4 to 12; one GPU.
Predictions 1 to 7: all held.
