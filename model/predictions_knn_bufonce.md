# Predictions: tree buffers allocated once in all three exact kNN versions (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before any code change or run)

Uniform 262,144 points = queries; Porto 1M points, first 65,536 as queries; K 16; ray +x; median of 10 warm searches; two sessions.
Design: the temporary build buffer once and one tree buffer per round, all allocated before the timed searches and reused by later searches. One buffer per round, not one in total, so that no search puts two
different trees at one address (our kernel reads the tree through the RT core, and what it keeps cached between launches is not known).

Compared with F571 (totals program / register heap / ours: uniform 19.6 / 9.7 / 8.0; Porto 33.5 / 32.2 / 30.9, second session 34.5 / 32.0 / 30.3):
- B1: Porto tree builds fall in all three and come within 2 ms of each other, at 15 to 19 ms (F571: 19 to 24).
- B2: Porto totals: program 28 to 32, register heap 26 to 30, ours 23 to 28 ms. Ours lowest in both sessions, by 8 percent or more over the register heap program.
- B3: uniform totals change by less than 1 ms for every version; ours stays lowest by 15 percent or more.
- B4: part of the removed wait reappears in the build call itself (as F573 saw for idle waits), so no version's Porto tree builds go below the 15 ms the OptiX builds alone took in F573.
- B5: 0 wrong queries everywhere.
