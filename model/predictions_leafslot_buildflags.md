# Predictions: leaf slot cost with a light loop kernel, and BVH build flags (2026-12-05, tethys, RTX 4090 GPU 1; written before any code or GPU run of these two tasks)

## Task 3: leaf slot cost, sustained, one SM
Kernel: the persistent loop kernel (one 16 byte record per ray) on custom primitive (box) trees, with a new --nocommit variant: a returned candidate is neither tested nor committed; the next
session resumes from the pending entries. Scene: uniform 1M points, boxes point +- r (K 5 radius), point queries. Fraction f of leaf slot boxes in reach 0, 0.5, 1 (nodes unchanged).
One block on one SM, 20 warps. Cost per leaf slot = slope of cycles per ray against CPU walk leaf slots per ray.
- L1: sessions per ray equal the CPU walk's leaf slots, or leaf slots + 1, for every ray. (80 percent)
- L2: the slope is 10 to 30 cycles per leaf slot per SM (F625's 10.2 to 12.0 was measured on all SMs with a heavier kernel; one SM issues at most about 125 short sessions per microsecond, F646,
  about 20 cycles each, but resumed sessions skip the per ray work). (60 percent)
- L3: the f = 0.5 point is within 15 percent of the line through f = 0 and f = 1. (70 percent)
- L4: the --nocommit build and the base build give the same hit, primitive and t words and cycles within 5 percent on tri1 (hit) and par:1024 (miss). (85 percent)

## Task 4: OptiX build flags and our radius search
Flags: none (F551's), prefer fast trace, prefer fast build, each with and without compaction. Inputs of F551: uniform 262,144 points and queries; Porto 1M points, 65,536 queries, file order.
Also uniform 1M points (262,144 queries) since the request says 1M.
- B1: compaction changes no node count, depth or children per node, and time per ray by under 3 percent. (80 percent)
- B2: fast trace and none give the same node count within 5 percent. (55 percent)
- B3: fast build gives a different tree and our search (rehosted, F551's pick) is 1.05 to 1.6 times slower per ray than on fast trace, on both sets. (55 percent)
- B4: mean children per node is 6 to 11 (12 slots) on every tree. (60 percent)
- B5: maximum depth is 7 to 14 on the 1M trees. (60 percent)
- B6: all lists stay exact against OptiX on every tree. (90 percent)
