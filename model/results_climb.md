# Climb flag and the low 10 bit field of a node entry (2026-12-06, tethys, RTX 4090 GPU 1; predictions_climb_slotorder.md, b54600f)
Setup: own encoder build (Trav_sem machinery), stage 0 gate passed for all 24 first trees and then for all 110 (first set plus 105 grid trees) before any stage 1 run; one warp, 32 rays of the F520 set per tree (hit and miss rays inside), one launch per tree and rep, no fault, no hang. Raw notes/tethys/climb (not in git). Code ttu/bench/Climb_1 (climb.py, stackstr.py).

## Hand trees, nodes only waiting (first answer, exact CPU walk's stack)
| shape | waiting nodes | climb flag |
|---|---|---|
| one level, root with k+1 one leaf nodes (W1..W8) | 1, 2, 3 | clear (all answers) |
| one level | 4, 5, 8 | set |
| chain, one waiting node per level (C1..C5) | 1, 2, 3 (1, 2, 3 levels) | clear |
| chain | 4, 5 (4, 5 levels) | set |
| two levels, (2,2), (3,1), (1,3), (2,1,1), (1,1,2) | 4 | set |
So with nodes only the threshold is 4 waiting nodes, the same at one level and across levels. Leaf items only (L5, 5 leaves in one node, up to 8 items waiting): never set.
## Mixed (grid, first answer, +x; n waiting nodes at the root, i waiting leaf items)
G = items inside the first node (n root nodes wait behind them): set exactly when n >= 1 and n + i >= 4 (n 1: i >= 3; n 2: i >= 2; n 3: i >= 1; n 4, 5: any i); n = 0: never set, up to 8 items.
H = items beside the nodes at the root, nodes first in distance order: n 1 and 2: never set (up to 8 items); n 3: set once i >= 1; n 4, 5: set for every i.
## Facts about the flag
- Sticky: once set in a traversal it stays set in every later session of that traversal, down to the last one (a final session with an empty stack, a cursor to the root and nothing waiting still carries it); the session with no pending words has it clear.
- The same stack can give both values. Stack "one item, then 3 nodes" (one level) is set when it comes from a fresh start (H22, -x ray) and clear when the session before had put the whole remainder into ONE cursor entry (H24: words = a single cursor entry C4, flag clear). Example words: the stack "3 items then 3 nodes" gives list "item item cursor" (flag clear), the stack "2 items, then 1 node above them" gives "item item cursor" with flag SET.
- What the list shows when the flag is set: nodes only: the first three waiting nodes are listed, the 4th is not (flag set); with a cursor entry covering the remainder of the OUTERMOST level (nothing above it) the flag is clear. So the flag looks like "waiting entries exist that the three entry list does not cover and the unit has to find by climbing", plus stickiness. This is a reading of the tables, not a tested rule: a packer written from it was not run.
- Entries (bits 26:25): number of list entries, at most 3, as before; W1..W3 give 1, 2, 3.
## Low 10 bit field (bits 9:0 of the high word of a node entry)
It equals bits 48:39 of the GAS address, the part of the node's address above the 39 bits held by the low word (low word = address bits 38:7). 295 of 295 launches with node entries (hand trees, fan trees, order runs, 1,000 point trees) match gas_address >> 39 exactly; values 0xfd to 0xff are the top bits of 0x7ef.. to 0x7ff.. user addresses. So the node entry is the whole node address >> 7 (42 bits): not a separate field.

Predictions: C1 held (70), C2 missed (W1 clear), C3 missed (k = 1 clear, k = 5 set), C4 missed both readings (the threshold is 4 nodes, not levels; "something else" 20 percent was right), C5 missed (W gives min(k, 3) entries), C6 partly (nodes only: yes; with items no), C7 held on "constant per launch" and found the rule (20 percent).
