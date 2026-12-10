# Predictions: does the RT unit prefetch? (F728), written 2026-12-09 before any run

GPU: RTX 6000 Ada GPU 1 (triton). One warp, 32 lanes with one identical ray, L2 flushed (256 MB read) before every launch.
Instrument A (residency map): after each launch a plain thread times one L1 bypassing load of every 32 byte sector of the BVH, random order. L2 latency = the launch brought that sector into L2.
Controls: stage 0 build (no traversal) must read all DRAM; a second probe pass must read all L2.
(a) Layout: custom primitive GAS with a hand written chain of D = 4, 8, 12 nodes, child either the next 128 bytes or 4,096 bytes further; miss ray and hit ray.
(b) Triangle GAS grid:2500: rays that (R0) miss every child of the root, (R1) hit one triangle, (R2) enter one leaf box and miss its triangle, (R3) enter a node with leaf slots but none of its leaf boxes.

1. No next line prefetch: the 128 bytes after a fetched node (strided layout, unused) stay in DRAM. 75 percent.
2. Contiguous and strided chains cost the same per level within 10 percent (550 to 750 cycles per level, a DRAM load). 75 percent.
3. No sibling prefetch: after R1, nodes the ray does not enter (children of the root other than the one on its path) stay in DRAM. 85 percent.
4. After R0 only the root node of the tree is in L2. 85 percent.
5. No speculative leaf fetch: after R3 the node's leaf block at +0x10 stays in DRAM. 70 percent.
6. After R1 and R2 the resident leaf blocks are exactly those of the entered leaf slots. 65 percent (the unit may read a block's neighbour or only part of a block).
7. Every node the ray enters is resident whole (all 4 sectors). 75 percent.
