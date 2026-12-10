# Results: how OptiX lays a GAS out in memory (triton, RTX 6000 Ada, OptiX 8.1, driver 580.196.11, 2026-12-09)

Predictions: model/predictions_layout_1.md (written first). Code: ttu/bench/Layout_1 (dump.cu builds and dumps in one process; analyze.py is CPU only). No TTU code ran, no ray was launched. Dumps stay in /dev/shm/layout1 (private, cleared by a reboot).
Trees, all compacted: triangle soups of 1,000,000 and 8,000,000 triangles; custom point boxes of 262,144 and 1,000,000 points, uniform and Porto (262,144 = seeded random subset). Default build and PREFER_FAST_BUILD. 12 trees.
Node reading as in model/results_bvh_spec.md (128 byte nodes). Every tree walked as a tree with exactly the header's node count.

## 1. Where things are

| tree | build | size MB | nodes | levels | layout of the buffer | median stride parent to child group | median stride node to its leaf data |
|---|---|---|---|---|---|---|---|
| soup 1M | default | 49.0 | 72,580 | 8 | nodes, then leaf blocks | +3.4 MB | +23.8 MB |
| soup 1M | fast | 48.2 | 34,053 | 7 | nodes, then leaf blocks | +1.8 MB | +24.1 MB |
| soup 8M | default | 387.4 | 588,918 | 9 | nodes, then leaf blocks | +24.8 MB | +186.6 MB |
| soup 8M | fast | 385.7 | 274,169 | 9 | nodes, then leaf blocks | +9.2 MB | +184.3 MB |
| uniform 262,144 | default | 5.3 | 24,714 | 8 | records, then nodes | +1.3 MB | -2.6 MB |
| uniform 262,144 | fast | 4.5 | 18,468 | 7 | records, then nodes | +1.0 MB | -2.2 MB |
| Porto 262,144 | default | 6.1 | 31,294 | 10 | records, then nodes | +1.2 MB | -3.2 MB |
| Porto 262,144 | fast | 5.1 | 23,417 | 11 | records, then nodes | +0.8 MB | -2.6 MB |
| uniform 1M | default | 20.2 | 95,035 | 8 | records, then nodes | +4.9 MB | -10.9 MB |
| uniform 1M | fast | 16.9 | 69,309 | 8 | records, then nodes | +3.8 MB | -8.6 MB |
| Porto 1M | default | 19.8 | 92,316 | 11 | records, then nodes | +4.1 MB | -10.1 MB |
| Porto 1M | fast | 16.8 | 69,092 | 12 | records, then nodes | +2.6 MB | -8.5 MB |

- Child groups are after their parent in every tree (under 0.1 percent negative).
- Leaf data is never next to its node: in all 12 trees the share of nodes with leaf data within 4 KB is 0.0000. Triangle trees keep leaf blocks in one pool after all nodes. Custom primitive trees keep the 8 byte records at the start of the buffer and the nodes after them.
- Custom trees: node word +0x10 is not a byte offset. It is a per build constant plus the index of the node's first primitive (as F708); the record stride above uses record = header +0xa0 + 8 x index.

## 2. Order of the internal nodes

Neither BFS nor DFS. It is level by level at the top and mixed inside and between the deeper levels.
- The top levels are full and compact (soup 8M default: 12, 144, 1,728 nodes at levels 1 to 3, in contiguous ranges). Deeper levels overlap: level 4 of soup 8M default spans node indices 1,861 to 82,530, level 5 starts at 8,365.
- Rank correlation of node address with BFS rank: 0.63 to 0.93; with DFS preorder rank: -0.34 to +0.28.
- Child groups that are neighbors in memory are almost never neighbors in BFS or DFS order (under 0.7 percent in every tree).
- Inside one level the order follows neither the parents' BFS order nor their Morton code (correlations mostly within 0.4 of zero), and memory neighbors are only slightly closer in space than random pairs (0.63 to 1.00 of the random distance).
- Fast build and default build look alike in this.

## 3. Order inside a node, and of the leaf data
- Child slot order is the memory order of the internal children (format). It is not sorted along x, y, z or Morton code (each ascends 46 to 59 percent of the time), but consecutive slots are closer than a random permutation: path length 0.58 to 0.74 of random.
- Leaf data: the next sibling's leaf data is next in the pool 80 to 90 percent of the time, but the pool order does not follow the nodes' memory order (rank correlation -0.34 to +0.29).

## 4. What a DFS subtree layout would recover (a model, not a measurement)

Method: traced on the CPU over the dumped trees (triangles: 2,048 camera rays of a 64 x 32 pixel patch and 2,048 random rays, closest hit, blocks decoded; custom: 4,096 zero length queries at data points, coherent = Morton sorted, and the same set shuffled). Each node and leaf block address is moved to a relayout that keeps child groups contiguous in slot order (the format requires it). A "warp" is 32 consecutive rays.

The number of 128 byte lines per ray cannot change: a node is one line and a leaf block is one line. So there is no L2 line capacity gain at all. What changes is how many larger regions are touched.

Reduction of distinct regions per ray, DFS layout against the real one (percent):

| tree (default build) | rays | 4 KB per ray | 64 KB per ray | 2 MB per ray | 4 KB per warp | 64 KB per warp |
|---|---|---|---|---|---|---|
| soup 1M | camera | 6 | 11 | -23 | 11 | 31 |
| soup 1M | random | 10 | 23 | 12 | 7 | 16 |
| soup 8M | camera | 11 | 15 | 12 | 17 | 38 |
| soup 8M | random | 11 | 26 | 25 | 9 | 25 |
| uniform 262,144 | coherent | 17 | 36 | 15 | 43 | 65 |
| uniform 1M | coherent | 16 | 34 | 33 | 44 | 71 |
| Porto 262,144 | coherent | 19 | 16 | 6 | 41 | 64 |
| Porto 1M | coherent | 22 | 33 | 26 | 36 | 71 |
| Porto 1M | random | 22 | 33 | 26 | 15 | 25 |

(Negative = the DFS layout touches more.) For triangles, DFS rewrites the leaf pool in node order; putting leaf blocks inline after each child group gave about the same numbers. A plain BFS rewrite recovers much of the 4 KB per warp gain on its own.

Reading for Milind's question:
- OptiX's layout is closer to a random node order than to a DFS one at the 4 KB and 64 KB scales for coherent work (uniform 262,144 coherent queries, distinct 4 KB per warp: real 67, random 71, DFS 38).
- A traversal is a pointer chase that fetches one 128 byte line at a time, and F728 found no prefetch. So a better layout can only buy cheaper DRAM and TLB accesses on misses, not fewer accesses. The custom trees here (4.5 to 20 MB) and the soup 1M tree fit the 96 MB L2, so for them even that is nearly nothing after warm up. Only soup 8M (387 MB) spills, and there the per ray 4 KB reduction is about 11 percent.
- I expect a small time effect (a few percent at most) on these inputs. It is not measured: the test would be to rewrite a dumped tree in DFS order (patch +0x10, +0x18, +0x1c) in place and time both with OptiX.

## Predictions

Held: 1 (child after parent), 2 in direction (BFS correlation above DFS in all trees; adjacency under 90 percent), 3, the 4 KB part of 4 (under 1 percent), 5 mostly (not axis sorted; ratio 0.58 to 0.74 against a predicted 0.6 to 0.9), 6 for the line count, the 2 MB part and the 262,144 part.
Missed: 2's magnitude (BFS correlation 0.70 to 0.93 in the default trees, predicted above 0.9); 4's pool position for custom trees (records come before the nodes, not after); 6's 4 KB cut for soup 8M (11 percent, predicted 15 to 40).

Limits: one GPU and driver, one build of each tree (node placement differs between builds, BVH format notes), ray sets of 2,048 to 4,096, region sizes stand in for DRAM rows and TLB pages whose real address mapping is not known.
