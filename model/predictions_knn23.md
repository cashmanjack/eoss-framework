# kNN rehost: heap in registers (gate 2), timing (gate 3), breakdown (2026-12-04, triton, before any build or run)

Ray along +x (gate 1). Uniform 262,144 (queries = points, r0 0.0125) and Porto 1M with its first 65,536 points (r0 4.29e-6). "The program" = our growing radius kNN with
the three fixes it needs to run at all and fresh heaps each round.
Already read from the data (not a prediction): the program's stop rule (offered 16 points) lets many queries stop while their true 16th neighbour is beyond r (CPU, rule counted
on box membership: about 79,000 of 262,144 uniform queries, thousands on Porto).

## Kernel
16 entry sorted heap in 32 registers, insert by masks and selects (no branch, no memory), same distance expression order as the radius kernel. No radius test.

## Gate 2
- G1: every round, every active query: our heap equals the program's (distances; ids except among equal distances); same active sets.
- G2: distances are equal bit for bit for at least 99 percent of entries.
- G3: the program's final answers differ from CPU exact 16 nearest for 15 to 30 percent of uniform queries and 5 to 25 percent of Porto queries.
- G4: the same program with its ray along +z gives a different final answer for 0.05 to 5 percent of queries on each input.
- G5: the program without fresh heaps (as first written, plus only the fixes to run) is wrong for most queries that reach round 2.
- G6: our kernel with the corrected stop rule (16 offered and 16th distance within r) is exact against CPU for every query.

## Gate 3 (search launches only, summed over rounds; warm launches in one process; tree and table builds excluded for all)
- T1: ours is 2 to 8 times faster than the program on both inputs.
- T2: ours over the register heap any hit program (F138): 0.7 to 2 times faster on uniform, 1 to 3 on Porto.
- T3: the register heap program is 1.5 to 4 times faster than the program.

## Breakdown (builds with parts removed; identical traversal)
- B1: traversal alone (no inner loop) is 30 to 60 percent of the full launch time; adding load and distance costs 10 to 30 percent of full; the heap insert 25 to 55 percent.
- B2: BITTU's sessions per query equal the kernel's own count; lanes per session 10 to 24 of 32.
