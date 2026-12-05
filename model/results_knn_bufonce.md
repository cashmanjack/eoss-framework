# Exact kNN, three versions, tree buffers allocated once (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

Predictions: predictions_knn_bufonce.md. Uniform 262,144 points = queries; Porto 1,000,000 points, first 65,536 as queries (11 rounds). K 16, ray +x, warm, median of 10, two sessions. All 0 wrong against CPU exact.
Change, in all three: one temporary build buffer and one tree buffer per round, made in the first (discarded) search and reused. Programs: Knn_3 variants fixedgub / fixedreggub. Ours: rtnn_e2e.h.
Search kernel, traversal group and device programs unchanged. check_seq, stage 0, hit and miss variants and first block rerun. No fault, no hang.

Total ms, session 1 / session 2:

| input | program | register heap program | ours |
|---|---|---|---|
| uniform 262,144 queries | 19.14 / 19.29 | 9.24 / 9.37 | **7.50 / 7.34** |
| Porto 65,536 queries | 29.66 / 29.51 | 27.39 / 26.77 | **22.03 / 22.13** |

Porto tree builds (11 trees), session 1 / 2: program 15.45 / 15.38, register heap 16.06 / 15.74, ours 15.30 / 15.37.

Same day control, one session of the previous programs (allocating per search): Porto tree builds 19.80 and 21.54, totals 34.60 and 32.49. (Its "ours" column is the new binary: uniform 7.62, Porto 22.07, so it is a third sample of ours, not a control for ours.)
Against F571 (earlier the same day): ours Porto was 30.9 / 30.3 with tree builds of about 24 / 23.4.

- **Ours is lowest.** Porto: 1.24 and 1.21 times faster than the register heap program, 1.35 and 1.33 than the program; ranges do not overlap. Uniform: 1.23 and 1.28 times faster than the register heap program, 2.55 and 2.63 than the program.
- Porto's lead over the register heap program grew from 4 to 5 percent less time (F571) to 17 to 20 percent. The tree build differences between versions that were larger than our lead are now under 0.8 ms.
- Not changed: the two programs still allocate and free their small launch parameter buffer each round; ours allocates nothing in a warm search for the tree.
- Not tested: whether reusing one tree address for two different trees in one search is safe for our kernel. The design avoids it.

## Predictions
B1 HELD. B2: programs HELD; ours 22.0 and 22.1, predicted 23 to 28, MISSED (lower); lead HELD. B3 HELD. B4: builds not below 15 ms, HELD; how much of the wait reappears was not measured. B5 HELD.
