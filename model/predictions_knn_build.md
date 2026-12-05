# Tree build time of the three exact kNN versions on Porto (2026-12-05, triton, RTX 6000 Ada, GPU 1, K 16, written before any run of this task)

Porto 1M points, 65,536 queries, 11 rounds. F571 build totals (ms, sessions 1 / 2): program 19.15 / 19.64, register heap 21.17 / 21.16, ours 23.98 / 23.42.
Read from the sources before writing: all three use custom primitives, 1M boxes, stride 24, one SBT record, geometry flags none, allow update plus prefer fast trace, no compaction, every tree kept alive.
Known host differences: ours builds on the default stream and synchronizes the device; the programs use their own stream. Ours reallocates if a tree would cross a 4 GB boundary.

Measurement: the build phase split into box kernel, memory calls before the build, optixAccelBuild plus synchronize, and freeing the temporary buffer. Two modes: build alone (only the 11 trees, nothing else in a round)
and inside the whole search. 30 warm searches per version and mode, three processes of 11 each, versions interleaved.

- B1: temporary size, output size and the bytes of the box buffer are equal in all three versions in every round. So neither build input nor options is the cause.
- B2: build alone, the three totals are within 1.5 ms of each other.
- B3: in the whole search, optixAccelBuild plus synchronize differs between versions by under 1.5 ms. The extra of ours (against the program) sits mostly in the memory calls and the free.
- B4: in the whole search, ours is still at least 2 ms above the program, as in F571.
- B5: so there is nothing in input or options to make identical, and the F571 totals stand.

## Follow up (written after the first measurement: B1, B2 and B3 held; memory calls in the search 2.7, 5.0, 7.4 ms for program, register heap, ours, and about 13 ms when the trees are built back to back)
Hypothesis: the memory calls wait for deferred work left by the tree before; time between trees hides it. Test on the program only, trees alone, with an idle host wait of 0, 1, 2, 4, 8 ms after each tree (not counted in the build).
- G1: memory calls fall steadily with the wait, from about 13 ms at 0 to under 4 ms at 4 ms of wait per tree.
- G2: of the memory calls, the allocation of the tree's output buffer plus temporary buffer is over 90 percent; the size query is under 10 percent.
