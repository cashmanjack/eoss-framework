# Predictions: slot gaps, and a child box outside its parent (2026-12-03, triton, written before any run of these trees)
Trees and rays: ttu/bench/Trav_sem/trees_mal.py; sequences per tree and ray: model/predictions_trav_mal.json. Driver ttu/bench/Trav_sem/mal.py. Approved by Jack 2026-12-03. No DAG, no cycle: every node and record used once.
Safety: OptiX only traverses the unedited dummy (late patch); one lane, one ray first, then 32 lanes; resume cap 40; stop at the first fault, hang, unfinished lane or record pointer outside our table. Gaps first, then outside.
Control: two well formed F520 trees (depth2, depth4) through the same late patch.
1. No fault and no hang in any run. (gaps 95 percent, outside 95 percent)
2. Control trees give the F520 sequences, i.e. patching after the OptiX launch leaves no stale node in the unit's way. (85 percent)
3. Gap trees: empty slots are skipped; all 6 trees match the rule on all 32 rays (internal children and records counted over used slots, ties by actual slot). (80 percent)
4. Gap trees: the resume words rebuild every remaining sequence under the F521 reading, with the cursor and the node's own slot nibble holding actual slot numbers, gaps counted. (60 percent)
5. Outside trees: the unit tests each child on its own box only (no clipping by the parent): all 6 trees match on all 32 rays. A child is reported only if the ray reaches its parent, and it is then reported at the parent's turn even when a sibling of the parent is nearer. (75 percent; clipping would differ on 1 to 16 rays of five trees)
6. Outside trees: resume still works (all lanes finish, no candidate twice). (80 percent; the way to be wrong is a restart that assumes children lie inside the parent.)
