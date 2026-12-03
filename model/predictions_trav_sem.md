# Predictions: traversal order on hand built trees (2026-12-03, triton; written before any GPU run of this test)

Method: custom primitive GAS built by OptiX in our process, root and record table overwritten with our own well formed trees (ttu/bench/Trav_sem/trees.py). Our kernel is the checked encoder built group (build_patch --emit), one warp, 32 different rays per launch, one session per launch, next query built from the returned pending entries only, tmax never changed (no candidate is reported). The sequence of returned candidates is the visit order. 27 trees, 32 rays, predicted sequences per tree and ray in model/predictions_trav_sem.json.

Already known (so not a blind prediction): builder made trees showed children visited by box entry distance (F53, F70); a rehosted loop gave OptiX's candidate order (F447, F500).

1. Order among siblings: by entry distance of the child's box along the ray, with the entry clamped to tmin; equal entries in slot order. Not slot order, not exit distance, not box centre. Least sure: the tie rule (ties by reverse slot is the main alternative; children containing the origin are all ties under clamping, unclamped order is the other alternative).
2. Depth first: yes. The nearest internal child is finished before the next sibling, even when the sibling holds nearer leaves. Leaf and internal siblings compete by the same entry rule. Least sure: depth 3 and 4 trees, where more levels have pending siblings than two returned entries can name. I predict the unit still finishes depth first with every candidate exactly once.
3. Origin and direction change the order only through the entry distances. The flag words none, terminate on first hit, disable any hit and enforce any hit give identical sequences (nothing is ever committed).
4. Determinism: all 100 traversals of every ray return identical answer words.
5. Nodes with 1 to 11 children and chains of single child nodes behave the same, with no candidate lost or repeated.
6. OptiX's own traversal of the same edited trees calls the intersection program in the same order as our loop on every ray.
7. Every candidate set equals the float64 slab test set.
A miss of 1 or 2 is reported as measured; the models of trees.py (slot, reverse slot ties, unclamped, exit, centre, global best first) are scored on every ray.

Stop rules: stage 0 on every tree first (OptiX traverses the tree, set must equal the slab test, GAS read back byte checked); then stage 1 on the one child tree with 1 traversal, then 100; then the other trees smallest first; stop at the first fault, hang, unfinished lane or GAS mismatch. No malformed tree.
