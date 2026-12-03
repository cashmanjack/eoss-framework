# Results: parent pointer test, zero length rays, committed hits (2026-12-03, triton, GPU 1)
Predictions committed before each stage (model/predictions_trav_t3.md, _t1.json, _trav_commit.md). No fault, no hang. Raw files private (notes/trav_t3, notes/trav_commit).

## 1. Fresh start at an inner node, bit 31 of the start word (T0). Drivers ttu/bench/Trav_t3/t3.py
Trees depth4 (start nodes 1, 2, 3, 4, 7) and wide4 (nodes 1, 2, 5); rays that hit every box.
- Bit off: the start node's subtree only, 32 of 32 rays on every case.
- Bit on: the subtree, then up the parent chain, 32 of 32 on every case run with the bit on (depth4 1, 2, 3, 4, 7; wide4 1, 2, 5).
So the one bit makes a query climb out of its start node. T0a, T0b held.

## 2. One node's stored slot changed to a later one (T1)
| edit | predicted from the control run's words | matched | candidates |
|---|---|---|---|
| wide4, root child 0: slot 0 -> 2 | two middle subtrees skipped | 32 / 32 | 16 of 32 |
| wide4, root child 0: slot 0 -> 3 | three subtrees skipped | 32 / 32 | 8 of 32 |
| depth4, node 1: slot 0 -> 1 | the root's other half skipped | 32 / 32 | 8 of 16 |
| depth4, node 3: slot 0 -> 1 (negative control: no climb ever starts there) | unchanged | 32 / 32 | 16 of 16 |
No candidate twice, 20 identical traversals each. The unit reads the node's stored slot when it climbs. T1a, T1b held.
Not tested: the parent offset field itself (only the slot was edited), earlier slots, DAGs.

## 3. Zero length rays
Four trees of nested boxes in shuffled slot order; tmin = tmax = 0, tmax = 1e-16, tmin = tmax = 2, and long rays from inside; 100 repeats.
- Depth first in slot order on every ray: CONFIRMED for these rays (all boxes containing the point tie at the clamped entry).
- Candidates equal the exact slab test on 127 of 128 (tree, ray) pairs. The exception (z_nest, a tmin = tmax = 2 ray): the unit also returned a box that the point misses by 0.013 world units (face at 1.5625). The unit's box test is looser than exact there, in the safe direction. Only one such case; the margin rule is not measured.
Z1 missed on one ray of 128; Z2, Z3 held.

## 4. Committed hits, unedited OptiX triangle structures. Drivers ttu/bench/Trav_commit/run.py, check.py
clus:16, layers:1:8, layers:1:64; 32 rays; one flag per launch. Candidate sequences match the F520 order on the leaf boxes (with the commit and cull rules) on 32 of 32 rays in every candidate case.
| case | observed |
|---|---|
| opaque, no flag | one session, closest hit, candidate (sign) bit clear |
| non opaque, commit nothing | one triangle per session, all of them, F520 order (traversal order, not distance order) |
| non opaque, commit nearer | boxes and triangles at or beyond tmax are never returned, including work already pending in the resume words; last = closest |
| non opaque, fixed tmax after the first answer | same rule with that tmax |
| TERMINATE, opaque | one session, the FIRST hit in traversal order (clus +z rays: the far slanted triangle, not the closest) |
| TERMINATE, non opaque | no change: ending is software's job |
| DISABLE_ANYHIT, non opaque | one session, closest, sign clear |
| ENFORCE_ANYHIT, opaque | candidates, as non opaque |
| CULL_BACK / CULL_FRONT | the facing triangles of OptiX's rule are removed; order unchanged |
| CULL_OPAQUE / CULL_NON_OPAQUE | removes that kind of geometry; no effect on the other |
| mask 0, non opaque | as no flag |
| mask 0, OPAQUE | returns CANDIDATES (sign set), not a committed hit. Not predicted, not explained |
In session shrinking (C5): the one opaque closest session costs 1,609 cycles for 8 layers and 1,944 for 64 (first candidate session without commit: 1,553 and 1,859), so the unit does not visit the other layers.
Predictions: C1 to C5 and F1 to F6 held; F7 (mask 0 as no flag) held for non opaque, missed for opaque.
Not run: terminate plus disable closest hit. Cull flags with geometry or instance flags other than these. Order of triangles inside one leaf is not predicted. Triangle to leaf assignment is by box containment.
