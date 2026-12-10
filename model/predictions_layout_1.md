# Predictions: Layout_1, how OptiX lays out a GAS in memory (triton, before any build or analysis, 2026-12-09)

Trees (compacted, RTX 6000 Ada, OptiX 8.1): triangle soups of 1,000,000 and 8,000,000 triangles; custom point boxes of 262,144 and 1,000,000 points, Porto (seeded random subsample for 262,144)
and uniform. Each with the default build and PREFER_FAST_BUILD: 12 trees. All analysis on the CPU from dumps taken in the building process.

1. Child groups sit after their parent: the stride parent to child group (+0x1c x 128) is positive for at least 99 percent of nodes with children, in every tree (80).
2. The default build lays internal nodes out level by level (BFS like): rank correlation between node address and BFS rank above 0.9, and above the correlation with DFS preorder rank (75).
   It is not exact BFS: fewer than 90 percent of address adjacent child groups are consecutive in BFS order (65).
3. The fast build is also level by level, not depth first (65).
4. Leaf data sits in a separate pool after all internal nodes (95). Fewer than 1 percent of nodes with leaf slots have their first leaf block within 4 KB, for the 1,000,000 and larger triangle trees (85).
5. Child slot order is not sorted along any single axis or by Morton code (consecutive slots ascend 40 to 65 percent of the time) (70), but consecutive slots are spatially closer than a random
   permutation: mean distance between centers of consecutive internal children is 0.6 to 0.9 of the random value (65).
6. Moving nodes into DFS subtree order changes the number of 128 byte lines per ray by exactly 0 (certain, a node is one line). For the 8,000,000 triangle soup it cuts distinct 4 KB regions per ray
   by 15 to 40 percent for random and camera rays (60), and distinct 2 MB regions by less than 30 percent (55). For the 262,144 point trees the 4 KB gain is under 35 percent (55).
