# Predictions: traversal reconstruction from session words (Task 1), slot order priority (Task 2), outside mappings (Task 3), non DUAL proposal (Task 4) (2026-12-06, tethys, RTX 4090 GPU 1; written before any code or run of these tasks)

## Task 1: reconstruct each query's visited nodes and returned leaf slots from session words
Words = the 13 words per session that setup3's host driven resume path logs (--cands, one warp, 32 queries per launch; these are the TTULD result registers BITTU records): hit flag, record count, record address, then four pending entry pairs. Plus the tree bytes (OptiX's GAS, dumped by a stage 0 run) to name nodes and slots. NOT the box tests of the query point: the reconstruction must not use the point, except the comparison walk does.
Reconstruction: (a) leaf slots returned = the candidate record address of every session, mapped to its slot (DFS record order, F652's slotmap); (b) nodes visited = nodes named in the pending words plus the ancestors of every returned slot, in order of first need. Unobservable by construction: dead end nodes (entered, nothing inside holds the point), counted separately.
CPU walk: depth first, children in slot order (zero length ray, F528), exact box test on the decoded slot boxes, pending list of 3 with parent climbs (F534, F524).
- W1: leaf slot sequence from words == CPU walk with exact boxes: uniform 1M +z about 85 percent of rays (F652: 14 percent of rays enter extra slots); Porto 1M +x lower, 60 to 80 percent (flat z boxes, many equal points, more slots near box faces). (60 percent for the uniform range, 40 percent for Porto)
- W2: every ray that differs differs by extra slots the CPU walk does not enter (words show a slot whose box the point is outside of, F652), not by a different order of slots both walks enter. Order among common slots identical: 99 percent of rays. (70 percent)
- W3: with the extra slots removed from the words, the remaining sequence equals the CPU walk on at least 99 percent of rays. (65 percent)
- W4: the pending state (entries named in the words) at each session equals my CPU walk's pending list, in at least 90 percent of sessions on rays that match W1. I expect a mismatch where the list has overflowed, because my rule for what is dropped when more than three wait (oldest, or the nearest to the root) is a guess. (45 percent)
- W5: ancestors plus named nodes cover every node of the CPU walk except dead ends; dead end nodes are 15 to 35 percent of all node reads of the CPU walk (uniform). (50 percent)
Stop rule: any fault, hang or session count above the 80 round limit stops the run.


## Task 2 (slot order as a priority): predictions only, NOT run (see results_walkrec.md for why)
- O1: reordering each node's children densest first changes sessions per query by under 5 percent, because the unit still enters every slot that holds the query (radius search needs all of them); only kNN with early stop can gain. (60 percent)
- O2: kNN K 16 (Porto 1M / 65,536, uniform 262,144): candidates before the K-th neighbor is final fall by 10 to 40 percent with nearest first order; time falls by less (under 15 percent). (45 percent)
- O3: exactness against the CPU holds on every query (order does not change the set). (90 percent)

## Task 4: non DUAL session, proposal only (nothing run)
Sequence: the existing dualgo group (OPEN, FUSE 28, 10 TTUST, TTUGO, 10 TTUST, TTUGO, 6 TTULD, close bit 74 last) with the DUAL bit (72) cleared on the TTUOPEN: a byte edit of a checked build, no new shape.
- N1: no traversal, an empty answer after about 320 plus 20 per slot cycles (about 900), word 0xE0000011 as in F440 and F443, hit and miss rays both. (70 percent)
- N2: a hit on the hit ray. (5 percent). N3: a fault. (10 percent). N4: a hang. (5 percent). N5: other wrong result. (10 percent)

# Follow-up (2026-12-06, tethys; Jack's decisions): node entry format (F658), non DUAL run, capture
## A. Node entry format. Written before any new run.
Step 1 (OptiX built trees of growing size, same scene recipe as the uniform capture: N uniform points, box radius scaled to keep about the same slots per query, one warp, 64 queries, +z): measures how the share of node entries that the exact CPU walk enters, and the F524 decode, change with the tree size N = 100, 1,000, 10,000, 100,000, 1,000,000.
- E1: small trees (N up to 1,000, 2 to 3 levels): at least 90 percent of node entries are nodes the CPU walk enters, and the F524 decode (list plus climb) rebuilds the remaining order in at least 90 percent of sessions. (45 percent)
- E2: the share falls as N grows (an addressing or encoding detail that depends on tree size or node position, not the semantics). (55 percent)
- E3: if E1 fails at every N, the entries are not pending nodes in the F524 sense even on small trees, and the hand built trees of F520 (Trav_sem, same hardware path) must be rerun to find out why they decoded there. (then step 2)
Step 2 (only if step 1 does not settle it): rerun 6 of the Trav_sem hand built trees (n04, depth2, depth3, wide3, sibs8, nested) with --cands, single rays with known path, and decode with resume_model.
Claims to state plainly afterwards: F524 (words read as a short list plus a climb through the stored parent slot) and F534 (climb exactly when more than three nodes wait): hold / hold only on hand built trees / do not hold on OptiX built trees. I expect F534's climb statement to need rewording. (55 percent)
## B. Non DUAL dualgo run: predictions N1 to N5 above stand.
## C. Capture: leaf sequence exact share on the rest of uniform stays 85 to 86 percent (80 percent); Porto 1M +x: 60 to 85 percent exact (55 percent), differences only extras (65 percent).
