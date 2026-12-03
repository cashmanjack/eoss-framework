# Results: code read, resume words, slot gaps, child outside parent (2026-12-03, triton)

## 1. optixTraverse and reorder (SER), live code read (F523). Predictions: model/predictions_ser.md
Three one triangle pipelines (optixTrace; optixTraverse + optixInvoke; the same with optixReorder), one launch each, 192 KB of live code below our module. Device reports SER support; 512 of 4096 hits in all three. No TTU code of ours. Driver 580.196.11. The reads ran on GPU 0, not GPU 1 (my runner did not pin it; rule broken, no effect seen).
- All three hold the 19 slot traversal group (13 TTU instructions), byte identical to each other and to the Setup_4 optixTrace dump. So optixTraverse does use the unit with the same group.
- Every TTU instruction found in any of the three lies in that group or in a shorter 7 instruction sequence that the optixTrace dump also holds (byte identical). No other TTU instruction or sequence appears.
- The traverse and reorder dumps hold TWO copies of the traversal group, the optixTrace dump one (plus extra short sequences). The code around the copies differs. Which copy each program calls was not worked out.
- NOT answered: whether the reorder routine itself is free of TTU instructions. I did not locate it. What can be said: inside the 192 KB read, the reorder build adds no TTU sequence of a new kind.
Predictions: 1, 2, 5 held. 3 missed (two copies, not one). 4 missed as written (40 TTU instructions against 47 for the traverse form, fewer rather than more).

## 2. Resume words (F524). ttu/bench/Trav_sem/resume_model.py
Reading: a leaf header (record pointer) with items (entry distance, record offset, record count), and node entries (node address, cursor = slot of the last child taken, 16 = none); then, if bit 31 of the first word is set, climb from the last node entry by its stored parent and slot. Children after a cursor follow the F520 order.
- F520 files: remaining candidates rebuilt exactly for 18,668 of 18,668 answers; the listed words alone give 16,508 (2,160 answers need the climb). The reading was fitted on these files.
- Held out (the 2026-12-03 gap and outside parent runs, made after the reading): 2,465 of 2,465; listed words alone 1,810.
- The root's unnamed child (F521): the unit is handed only a node and a cursor, and its next answer names that node's parent. At depth 4, a query given only node 4 returns an answer that names node 1 (node 4's parent) with cursor = node 4's slot; later a query given only node 1 continues in the root's other child, which no word ever named.
- NOT shown: that the hardware really reads the parent field. A restart from the root that uses the instance node and a path would need the same inputs. The test that separates them edits or flags start words: notes/trav_sem_parent_proposal.md.
- Also fits the 2026-11-10 result that a fresh query at an inner node stays in the subtree: such a start has bit 31 clear.
- Not decoded: the other high bits (count field), how the list decides what to drop.

## 3. Slot gaps (F525). Predictions: model/predictions_trav_mal.md (3bd3794)
Six trees with empty slots between used ones (5 to 27 candidates, up to four levels), 32 rays, one lane first, then 32 lanes x 20. No fault, no hang. 32 of 32 rays on all six trees match the rule; ties go by actual slot number; cursors and stored slot nibbles count gaps. Two well formed control trees through the same late patch matched.

## 4. Child box outside the box its parent declares (F526)
Six trees, same stages. No fault, no hang, no candidate twice. 32 of 32 rays on all six match "each child is tested on its own box only".
| tree | own box (predicted) | clip by ancestors | declared inner boxes ignored |
|---|---|---|---|
| o_partial | 32 | 32 | 30 |
| o_after | 32 | 20 | 19 |
| o_before | 32 | 21 | 19 |
| o_side | 32 | 31 | 30 |
| o_inner | 32 | 20 | 17 |
| o_shuffle | 32 | 16 | 9 |
So: no clipping by the parent; but the parent's declared box still decides whether the node is entered and its place among its siblings. A child outside it is silently lost for rays that miss the parent.
All six predictions held.

## Safety
OptiX traversed only the unedited dummy structure (setup3 --gas-patch-late), so there is no independent reference for these trees; the check is the committed prediction. Own --emit --smfilter build, check_seq ALL PASS. GPU 1.

## Limits
Nothing committed. Custom primitives only, one warp, one GPU, small trees. No DAG, cycle, zero child node, duplicate record, or child offset outside the buffer.
