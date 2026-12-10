# MortonOpt_1 task 1 predictions: indirect indexing (tethys, RTX 4090, 2026-12-09, written before any build or run)

Workload: 8,000,000 triangle soup, 7,574,432 random rays, closest hit, light triangle kernel. Baseline (F689 session): Morton end to end 5.06 ms = sort 0.62 + gather 1.29 + trace 2.14 + scatter 1.01.

Design: the sort writes ray_idx[] (4 bytes per ray); each lane loads its index, then its 32 byte ray from the original ray array, and writes its 16 byte hit at hits[idx] (arm "ind") or at hits[lane] with idx as the fourth word (arm "seq"). Key and sort as before (15 bit origin Morton).

- P1 (90): both arms match OptiX on every ray.
- P2 (60): ind end to end 2.9 to 3.9 ms (1.3 to 1.7 times faster than 5.06). The random ray loads move into the trace and are mostly hidden by other warps: trace 2.3 to 3.2 ms.
- P3 (60): seq is faster than ind, by 0.1 to 0.8 ms.
- P4 (60): natural order through an identity index costs within 5 percent of 10.26 ms.
- P5 (75): neither arm gets below the Morton trace alone plus the sort (2.76 ms).
