# Leaf slot cost with a light loop kernel; BVH build flags (2026-12-05, tethys, RTX 4090 GPU 1)
Predictions: predictions_leafslot_buildflags.md (committed first). No fault, no hang. check_seq and stage gate for every build.

## F649. Leaf slot cost, one SM
ttu/bench/LeafSlot_1. Uniform 1M points, box tree (point +- the K 5 radius), point queries +z, 40,960 distinct queries, one block, 20 warps, one 16 byte record per ray.
Candidates are not tested and not committed (build_patch --nocommit). Fraction of leaf slot boxes in reach 0 / 0.5 / 1; nodes 18.31 per ray in all three.

| fraction | leaf slots per ray | sessions per ray | ms (median of 3) | rays/us | cycles per ray per SM |
|---|---|---|---|---|---|
| 0 | 0 | 1.00 | 0.890 | 46.0 | 59.3 |
| 0.5 | 10.77 | 11.82 | 1.940 | 21.1 | 129.3 |
| 1 | 21.57 | 22.72 | 3.117 | 13.1 | 207.8 |

- Slope 6.9 cycles per leaf slot entered per SM (6.4 at 2,520 MHz). The 0.5 point is 3.1 % under the line. SM clock sampled by nvidia-smi, median 2,730 MHz, 2,520 to 2,730.
- F625 (10.2 to 12.0) was a different measurement: all SMs, rehosted kernel with a distance test and stores. This one has neither the test nor a per candidate store.
- The slope includes returning, the loop's register moves and reloads, and resuming; also lanes waiting for the warp's longest ray. Unit against SM limit not separated. Sibling SM not measured.
- Sessions per ray minus CPU leaf slots, count of rays by difference 0, 1, 2, ...: [152, 35013, 5303, 470, 21, 1]. The planned check (difference 0 or 1) FAILED; replaced after seeing it by: 0 to 6, 1 session when nothing is in reach, same count per ray in every run. The mean (22.72) equals the rehosted kernel's on this tree (F619). Why some rays take extra sessions: not studied.
- No per ray result comparison with OptiX exists for this kernel (its OptiX reference reports no hit by design). Completeness of the visit rests on the session counts.
- Variant check against the base loop (same files, tri1 hit and par:1024 miss): hit, primitive, t and rounds equal; time 0.96 of base.
- My first --nocommit removed the "keep the answer" moves, which left zeros in the record; the variant check stopped it. Fixed to remove only the two tmax updates, new build, gate rerun.

## F650. Build flags and our radius search
ttu/bench/BuildFlags_1. "Our search" = the rehosted kernel, F551's pick (uniform one candidate per iteration, Porto four); "our OptiX" = our harness program, not RTNN. Radius: F551's (uniform 262,144 r 0.021, Porto pick radius); uniform 1M r 0.0134. Warm launches, median of 3 processes. Every query's list equals OptiX on the same tree (uniform also against the CPU). Per query counts from a CPU walk of 20,000 queries.
Compaction changed no node, depth, child or per query count on any tree, so each row covers both; times and size in brackets are compacted.

| input | build flags | nodes | depth max (mean leaf) | children per node | prims per leaf slot | size MB (compacted) | per query: nodes / leaf slots / prims | our search ns/ray | sessions | our OptiX ns/ray |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform 262,144 pts = queries | none | 24,635 | 7 (5.23) | 10.17 | 1.16 | 9.8 (5.3) | 15.88 / 18.20 / 21.85 | 1.203 (compacted 1.211) | 19.34 | 1.551 (1.562) |
| uniform 262,144 pts = queries | fast trace | 24,635 | 7 (5.23) | 10.17 | 1.16 | 9.8 (5.3) | 15.88 / 18.20 / 21.85 | 1.202 (compacted 1.211) | 19.34 | 1.564 (1.545) |
| uniform 262,144 pts = queries | fast build | 18,545 | 7 (5.14) | 11.13 | 1.40 | 6.6 (4.5) | 14.51 / 16.25 / 24.44 | 1.170 (compacted 1.171) | 17.39 | 1.598 (1.596) |
| Porto 1M pts, 65,536 q | none | 92,316 | 11 (8.24) | 9.36 | 1.30 | 37.4 (19.8) | 10.83 / 11.34 / 20.09 | 1.869 (compacted 1.862) | 11.95 | 5.797 (5.802) |
| Porto 1M pts, 65,536 q | fast trace | 92,316 | 11 (8.24) | 9.36 | 1.30 | 37.4 (19.8) | 10.83 / 11.34 / 20.09 | 1.818 (compacted 1.861) | 11.95 | 5.789 (5.812) |
| Porto 1M pts, 65,536 q | fast build | 69,092 | 12 (8.11) | 10.29 | 1.56 | 25.1 (16.8) | 10.32 / 9.31 / 21.17 | 1.741 (compacted 1.754) | 9.86 | 5.802 (5.810) |
| uniform 1M pts, 262,144 q | none | 94,865 | 8 (5.91) | 10.07 | 1.16 | 37.4 (20.1) | 17.04 / 18.13 / 21.80 | 1.351 (compacted 1.299) | 19.29 | 1.756 (1.761) |
| uniform 1M pts, 262,144 q | fast trace | 94,865 | 8 (5.91) | 10.07 | 1.16 | 37.4 (20.1) | 17.04 / 18.13 / 21.80 | 1.351 (compacted 1.336) | 19.29 | 1.762 (1.759) |
| uniform 1M pts, 262,144 q | fast build | 69,064 | 8 (5.82) | 11.10 | 1.43 | 25.1 (16.8) | 15.47 / 16.03 / 24.76 | 1.290 (compacted 1.301) | 17.15 | 1.794 (1.793) |

- None and prefer fast trace built the same tree (same counts).
- Prefer fast build: 25 to 27 % fewer nodes, about 1 more child per node, more primitives per leaf slot; a third smaller than the default before compaction and about 15 % smaller after. Our search is 3 to 7 % FASTER (fewer sessions); our OptiX program is 0 to 3 % slower (more intersection calls would be the guess: prims per query +5 to +14 %; not measured as calls).
- Compaction: 46 to 47 % smaller for none and fast trace, 32 to 33 % for fast build; time within 4 %.
- One GPU, one order of queries (file order), one radius per input.

## Predictions
Held: L3, L4 (after the fix), B1 (one pair 4 %, ranges overlap), B2, B5, B6.
Missed: L1 (extra sessions up to 5), L2 (6.9, predicted 10 to 30), B3 (fast build is faster for our search, not slower), B4 (11.1 on fast build, just over 11).
