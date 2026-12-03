# Results: traversal order on hand built trees (2026-12-03, triton, GPU 1)
Predictions: model/predictions_trav_sem.md and .json, committed (4b2294f) before any GPU run. Code: ttu/bench/Trav_sem (trees.py, run.py, analyze.py), setup3 --gas-patch and --cands. Raw files private, never overwritten: notes/trav_sem/raw. Reproduce the numbers: `analyze.py notes/trav_sem/raw`.

## What ran
27 well formed custom primitive trees (1 to 5 levels of nodes; 1 to 7, 8, 9, 11 and 12 children; 1 to 27 candidates), 32 rays each (both directions of x, eight oblique octants, origins inside boxes, tmin and tmax cuts, off axis, misses). Stage 0: every tree, no TTU instruction; OptiX's reference launch traversed the edited tree; the tree read back from the device matched the intended bytes. Stage 1: the one child tree once, then every tree, 100 full traversals of the 32 rays, for each of four ray flag word sets. No fault, no hang, every lane finished.

## Results (864 tree and ray pairs per flag set; all four flag sets identical)
| check | matched |
|---|---|
| candidate sequence = prediction (depth first, entry distance clamped to tmin, ties by slot) | 864 of 864 |
| candidate set = float64 slab test | 864 of 864 |
| = order of OptiX's own intersection calls on the same edited tree | 864 of 864 |
| 100 traversals identical (all returned answer words) | 27 of 27 trees, per flag set |

Other rules, rays matched out of 864: slot order 366; exit distance 661; global best first 667; box centre 693; ties by reverse slot 781; entry distance not clamped to tmin 835.

## Answers
1. Which child first: the one whose box the ray enters first, with the entry clamped to tmin. Equal entries (including every box that already contains the point at tmin) go in slot order, lowest first. Not slot order, exit distance or box centre. Leaf and internal siblings follow the same rule.
2. Depth first: yes, on every tree, including four levels with pending siblings at every level. Global best first is refuted.
3. Origin and direction change the order only through entry distances. Terminate on first hit, disable any hit and enforce any hit change nothing.
4. Deterministic: 100 of 100.
5. Fewer children: 1 to 12 children and chains of single child nodes behave the same; one session per candidate; 193 of 864 traversals needed one extra, empty session at the end.
All seven predictions held. The first two were partly known from builder made trees (F53, F70, F447), so the new content is the tie rule, the clamping, depth first with pending work on several levels, and the controlled trees.

## Pending words (observed, NOT decoded)
Each answer returns four 64 bit words. In one node trees they read as the earlier two entries (an entry and a restart cursor). In deeper trees one answer can hold a leaf entry plus two different node addresses, and at depth 4 the root's remaining child is not named in the first answers, yet it is visited later, in the right order. Some later start words carry the high bit seen before ("root flags plus bit 31"). So the unit can recover work the returned words do not name; how (a restart trail is one guess) is not tested. `analyze.py --pending notes/trav_sem/raw depth4 0` prints them.

## Limits
- Nothing is ever reported or committed: closest hit with a shrinking tmax was not tested here (F70 covers tmax culling); the flag test says the flag words alone do not change order, nothing about behaviour after a commit.
- Cull flags and ray masks not varied. P0 false (terminate plus disable closest hit) not run.
- Box faces are at least 5 grid units apart or exactly equal: how near ties are rounded is not tested. One node scale (unit 1/16) only.
- Exact ties between a leaf sibling and an internal sibling were not specifically isolated.
- Custom primitives only; triangles, instances and builder made large trees not repeated. One warp, one ray per lane, GPU 1 of triton only.
- 10 children in one node not run as its own tree.
