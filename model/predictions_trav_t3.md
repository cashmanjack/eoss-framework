# Predictions: parent pointer test (T0, T1) and zero length rays (2026-12-03, triton, written before any of these runs)
Driver ttu/bench/Trav_t3/t3.py. Custom primitive trees, late patch (OptiX never traverses them), own checked build, one lane first, then 32, GPU 1, stop at the first fault, hang or unfinished lane.

## T0: fresh query at an inner node, bit 31 of the start word off (control) and on. No memory edit of node links.
Trees depth4 and wide4; every ray (16 along +x, 16 along -x) hits every box, so a climb always has a valid cursor and nothing can loop.
Sequences are fixed by the code (t3.t0_pred): bit off = the start node's subtree only; bit on = subtree, then up the parent chain, children after each node's own slot.
T0a. bit off: subtree only, all rays. (90 percent)
T0b. bit on: subtree, then the climb. (65 percent; the ways to be wrong: the bit alone does not enable it, because the count field must also match, or a climb needs words the unit wrote itself.)

## T1: one node's stored slot replaced by a slot LATER in visit order (rays along +x only; the driver refuses any other edit)
Exact sequences come from the words of the unedited control runs and are written to model/predictions_trav_t1.json and committed after those controls, before any edited run.
T1a. Under the stored link reading the edited trees give shorter sequences exactly as in that file. (70 percent, given T0b holds)
T1b. No candidate appears twice and every lane finishes. (92 percent)

## Zero length rays (well formed trees; boxes containing the ray's point in shuffled slot order)
Rays: tmin = tmax = 0; tmax = 1e-16; tmin = tmax = 2 (a point further along); long rays from inside as control.
Z1. Candidates are exactly the boxes containing the point (slab test). (85 percent)
Z2. All tie, so order is depth first in slot order, on every ray with tmin = 0. (85 percent)
Z3. tmin = tmax = 2 behaves the same way (entry clamped to tmin). (75 percent)
