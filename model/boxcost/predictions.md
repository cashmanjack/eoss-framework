# Cost per box entered on RTNN style trees with point queries: predictions (2026-12-04, tethys, RTX 4090 GPU 1; written before any run)

Question: v3 (frozen) charges 5.5 cycles per node AND per leaf slot entered, measured with random rays (F538). Does 5.5 fit real point queries? v3 is not changed.

Trees: our own OptiX build over boxes point +- r (Porto 1M, uniform 1M; r = r99 at K 5, 50, 128), accepted only if node, leaf slot and primitive counts of v3's 20,000
sampled queries equal those from RTNN's own tree (model/v3/counts_24.json) within 1 percent.

A. Node cost alone. Leaf slot boxes moved to the far grid corner of their node (stage 0: OptiX must make no intersection call), so one traversal session per query visits
exactly the nodes of the original tree and returns nothing. One SM, 32 warps (as F538), 8,192 queries in 8 chunks, cycles per node = chunk makespan / sum of nodes.
Two query orders: the random sample, and the same queries in Morton order.
B. Whole search. The rehosted kernel (F547, own encoder, inline distance test), all SMs, same trees' radius: cycles per box entered (nodes + leaf slots) per SM. This
includes all candidate work, so it is an upper bound on what a box costs there. Only radii whose neighbour counts the kernel's store can hold; others skipped and said so.

Predictions:
- P1: A, random order: 1.0 to 4 cycles per node on all six trees, so 5.5 is too high for nodes (identical rays 0.56, random rays on a soup 5.5).
- P2: A, Morton order is cheaper than random order by at least 1.3 times on Porto.
- P3: A: the cost per node varies by less than 2 times across the six trees (random order).
- P4: B at K 5: more than 5.5 cycles per box entered on uniform (candidates are close to boxes in number), less than 5.5 on Porto (hundreds of leaf slots, each cheap).
- P5: A scaled by nodes is under 5 percent of RTNN's measured time in every one of the six cells, so v3's "node term" is not a node cost.
Not covered: the cost of entering a leaf slot cannot be separated from returning its candidates.
