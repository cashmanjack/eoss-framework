# Predictions: node entry format (task 1), slot order design step (task 2), RTIndeX baseline x10 (task 3) (2026-12-06, tethys, RTX 4090 GPU 1; written before any new run)

Observation that motivates task 1 (CPU only, from the saved N = 1,000 words, 64 queries): where an entry names a node that is not the CPU's pending node, the difference between the entry's memory index and the expected node's index is the SAME for every child of one parent node (parent at memory index 7: minus 2 for all its children; parent 8: plus 10; parent 3: plus 7; parent 4: minus 10; root, parents 6 and 10: 0). So the entries look like a block of children moved as a whole. Two explanations: (A) the tree I decode with is a different layout than the tree the unit walked (my GAS dump came from a separate process, a separate OptiX build); (B) the unit's entry names a child block position that differs from the node header's child offset.

## Task 1
Part A (same process dump): stage 1 run of s100, s1000, s10000, s100000 (64 queries each) with --dump-gas in the SAME process as the words; decode with that dump. Also a second process dump of s1000 to see if OptiX builds are laid out the same twice.
- A1: two builds of the same scene differ in the memory layout of child blocks (node order), same structure and records: 65 percent.
- A2: with the same process dump, 95 percent or more of all node entries name a node of the query's CPU walk on s1000, and the list plus climb decode (F524) rebuilds the remaining order in 90 percent or more of sessions: 60 percent. (If this holds, F524 holds on OptiX trees too and the F659 failure was my dump, not the unit.)
- A3: if A2 fails, the failure is the constant per parent offset above, and the entry address is a child block position not given by the header's child offset: 70 percent given A2 fails.
Part B (only if A2 fails): hand built trees with OptiX's fan out: 3 and 4 levels, 12 wide, some children out of slot order (node blocks permuted in memory), single rays with known paths, one warp. The user's hypothesis (an entry names a node plus a mask or count of children left) is tested by the cursor field: B1: the cursor is a slot index (one value, last slot taken), not a mask: 85 percent (all values seen so far, 2 to 16, are single slots, and 16 = none).
Part C: reconstruction of uniform (40,960) and Porto (65,536) with the layout from Part A fixed: node entries naming a node of the query's CPU walk at least 90 percent on uniform if A2 holds: 50 percent.
F524 and F534 statement written after the runs. Expected: F524 holds on OptiX trees (55 percent); F534 (3 waiting nodes, then climb) holds where the list shows three entries (60 percent).
Stop rule: any fault, hang, unfinished lane or session limit stops the run. Stage 0 gate before every stage 1 build use.

## Task 2 (design step only, no timing)
Reorder children of every node of the dumped s1000 GAS: (a) nearest to a fixed corner first, (b) densest (most points) first; update parent slot fields, child offsets, child block order and record order; CPU validity check (tree, each node and record once, children inside parent, the CPU walk of 1,000 queries gives the same set of leaves as the original).
- S1: CPU validity passes for both orders: 90 percent.
- S2: OptiX (traversing the patched tree) and our unit return the same set of candidate leaves per query on 1,000 queries, for both orders: 55 percent. The unit may rely on the OptiX order in a way I do not know (F528: order of slot).
- S3: the order of returned candidates follows the new slot order: 75 percent.

## Task 3 (RTIndeX 2^22 keys, 2^22 point probes, GPU 1)
- R1: the median probe launch of 10 runs lies within 10 percent of the single run 0.80 ms: 75 percent; spread (max over min) under 1.15: 70 percent.
- R2: build 7.4 ms single run, median within 20 percent: 65 percent.
