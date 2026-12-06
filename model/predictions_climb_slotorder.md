# Predictions: climb flag rule (task 1), slot order timing (task 2) (2026-12-06, tethys, RTX 4090 GPU 1; written before any new run)

## Task 1: climb flag (bit 31 of the first pending word), hand trees, one warp, 32 rays of the F520 set
Known (F666): flag set whenever more nodes wait than the list holds; set in 92 percent of OptiX sessions with 3 or fewer waiting; set in every hand tree session with one or more waiting node. Hand trees there mixed levels and waiting leaf items, so they could not separate the cases.
New trees (all without waiting leaf items unless named): W1..W5 = root with k+1 nodes of one leaf each, all waiting nodes at ONE level (k = 1 to 5, k = 8); C1..C5 = a chain, one waiting node at each of k levels; D = 2 waiting at each of 2 levels; Wl = nodes plus waiting leaf items; L = leaf items only. Per answer: nodes waiting and levels (exact CPU walk), flag, number of entries (bits 26:25).
- C1: with ZERO nodes waiting (only leaf items), the flag is clear in at least 90 percent of answers: 70 percent.
- C2: W1 (exactly one node waiting, the entry fits in the list): flag SET: 55 percent (clear: 45).
- C3: for waiting nodes at ONE level (W1..W5) the flag does not depend on k except when the entry count is capped; flag same for k = 1 and k = 5: 55 percent.
- C4: across levels (C1..C5): flag set once the waiting nodes sit at 2 or more levels, clear for one level: 35 percent. Alternative: set whenever any node waits: 45 percent. Something else (entry count or list full): 20 percent.
- C5: number of entries (bits 26:25) is min(number of waiting levels, 3) for C1..C5 and 1 for W1..W5: 50 percent.
- C6: the flag is exactly "entries beyond the list exist" i.e. set iff waiting levels (or items) exceed 3: 15 percent.
- C7: low 10 bit field: constant within a launch, in 0xfd to 0xff again, differs between launches of the same tree, no relation to waiting counts: 80 percent. Found its rule: 20 percent.
Stop at the first fault or hang. Stage 0 gate of the whole new tree set first.

## Task 2: slot order timing
- T1 (builder pass for large trees): the patch machinery of F667 scales to 1M point trees (uniform and Porto) and passes the CPU validity check (each node and record once, parent slots consistent) for all orders: 60 percent.
- T2: on 1,000 queries OptiX and our unit return the same candidate set for original and reordered trees: 70 percent.
- T3: effect of reordering on exact kNN K 16 (Porto 1M, 65,536 queries; uniform 262,144): sessions per query change by under 5 percent: 60 percent; the time changes by under 5 percent: 65 percent. If it changes, "nearest the data centre first" helps by more than 5 percent: 15 percent; "most points first" helps by more than 5 percent: 15 percent.
- T4: radius search (F551 sizes): time changes by under 5 percent for both orders: 75 percent (a radius search has no early stop, order only changes which leaves are met first).
- T5: exactness against the CPU holds on every reordered tree: 85 percent.
