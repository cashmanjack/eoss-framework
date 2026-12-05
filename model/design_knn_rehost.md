# Design only: rehosting the growing radius kNN (any hit heap, F130, F138) so BITTU can break it down (2026-12-04, nothing built, nothing measured)

## The program (our patched copy: fresh heaps each round)
Per round: boxes of half width r around every point, a new tree, one ray per active query. Intersection: d2 = dx2 + dy2 + dz2, accept if d2 <= the current worst (start FLT_MAX; there is NO radius test). Any hit: if d2 < worst, put (id, d2) in a 16 entry sorted array, update worst, ignore the hit. Host: a query with 16 entries is done; others go to the next round with 2r. Up to 15 rounds.
The ray is never shortened or ended, so the heap has no effect on traversal.
(The original, unpatched program does not reset heaps between rounds and reuses them by launch index. Do not use it as a reference.)

## Mapping onto our loop
- **Rounds stay on the host**, as now. Per round: OptiX builds the tree, one OptiX launch captures the root and instance addresses and gives the reference answer, the host builds the record indexed point table, then one launch of an unchanged kernel over the active queries. The table build is outside the timed region and would need to move to the GPU in a real use.
- **Intersection program** = our inline run test without the radius compare: load the point, d2, compare with the lane's worst.
- **Any hit** = a heap insert in the same inner loop.
- **Heap in registers** (recommended): 32 registers, R128 to R159, sorted, worst = entry 15. Insert without branches, top down: with P[i] = d[i] > new, entry i becomes entry i-1 if P[i-1], else new if P[i], else unchanged (one compare and two selects per entry, about 65 instructions). Ties keep the earlier entry first, as the original does. Written to the out record after the loop (count + 32 words, within the 96 slot rule).
  Cost: declared registers 128 to about 168, so about 12 warps per SM instead of 16. K above about 24 does not fit; K 50 or 128 would need shared or global memory (a different design).
- Not recommended: the original's global heap (a dependent chain of about 15 round trips, F138); a shared memory heap (4 KB per warp, new store and load rules) unless K grows.
- Count for the host = number of entries with an id.
- Distance arithmetic must be pinned: the reference copy and the kernel both use the same fmaf order.

## The main risk, and the first gate
With no radius test, the answer depends on WHICH points are offered, not only on which are near. Our radius search filtered extra candidates by distance, so it never tested this. Gate before any heap work: on small launches, per query, the set of records our loop tests equals the set of primitives OptiX calls the intersection program on (the harness already logs up to 256 per query). If it does not, the design needs a per primitive box test or stops here.
Exactness then: the 16 distances bit for bit per query and round, ids equal except among equal distances; same active set in every round.

## How BITTU and companions break it down
BITTU sees sessions, not the inline code. So the breakdown is a set:
1. BITTU: sessions per query, lanes per session, candidates per run (inner iterations), one warp session time, per round.
2. Twin builds with identical sessions (possible because the heap cannot change traversal): no inner loop; distance only; distance and insert. Launch time differences.
3. Clock build: per lane cycles in sessions, in the inner loop, in the rest.
4. Kernel counters: candidates tested and insertions per lane.
References: the original any hit and the register heap any hit (F138), same distance arithmetic, both without probes.
A launch time share from a twin is not additive with cycle shares (F545); report both, labelled.

## check_seq changes for a knn build
- K1: no store inside the inner loop; the neighbor store rule (one [R116] @P6) becomes "none".
- K2: R128 to R159 are written only by their initialization before the loop and by instructions inside the inner loop under the stated predicates; they are read after the loop by stores through R4.
- K3: R128 to R159 appear in no traversal unit instruction and no per session reload or copy.
- K4: P0 (guards the traversal group) is written only by the set up compare; the inner loop writes only its listed predicates.
- K5: declared registers at least top + 3 (existing rule), section register count patched.
- Unchanged: load rules, loop bounds, group rules, stage gate (twins still differ only in the group and the round count).
- Stage 0: injected runs longer than 16, repeated points (ties), and several rounds; heap compared with a CPU insert.
check_seq cannot see data hazards in the insert chain; only exactness catches them.

## Open choices for Jack
- K fixed at 16 (registers) or a memory heap for larger K.
- Triton numbers for the OptiX program do not exist yet (F130 and F138 are from the 4070 Ti); measure both references first.

## Gate 1 result (2026-12-04, results_next4.md)
Passed only with our ray along +x, the program's direction (rtnn_host --dir-x; the reference module built with -DDIRX): every query of every round, uniform and Porto, same points as OptiX and as the unchanged program. With our usual +z ray the points differ (the borderline leaf slots depend on the direction) and one query of 262,144 got a point OptiX did not call (unexplained). So: the kNN build fires +x, and the gate is rerun on every new input. Next (not started): the heap in registers.

## Built and measured (2026-12-04, results_knn23.md)
Heap in registers built as designed (95 instruction insert, 168 registers). Gate 2 passes against the program in every round. The program itself is inexact (its stop rule counts offered points); a host side stop rule (16th distance within r) makes the rehost exact. Not done: building the point table on the GPU; timing the corrected rule.
