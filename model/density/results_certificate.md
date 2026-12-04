# Completeness certificate and fallback: results (2026-12-04, tethys, CPU only; F618). Predictions predictions_certificate.md, committed first.

A: found neighbours' radii only (not sound). B: all rows within D (sound, but the query cannot get this minimum; an upper bound on the rule). C: grid of per cell minima (sound, 8 lookups). D = distance to the K th nearest candidate found.
Candidates are multiples of K per query, summed over round 1 and the fallback. "own": fallback counted with each query's own radius D (one tree cannot do this: the radius belongs to the boxes; a lower bound in intent, though a loose D can make it larger than r99). "shared": every fallback uses the one radius r99 tree.

| set | K | c | round 1 mean | complete after round 1 | A passed | A wrong among passed | B fallback | C fallback | B total mean / median (own) | C total mean / median (own) | C total mean (shared) | still unresolved (C, shared) | single radius mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Porto 1M | 5 | 1 | 1.6 | 56.2 % | 16.2 % | 0.7 % | 84.0 % | 90.5 % | 16305.8 / 3.2 | 16305.9 / 3.4 | 323 | 9.8 % | 370 |
| Porto 1M | 5 | 1.5 | 3.3 | 85.1 % | 73.7 % | 3.0 % | 29.2 % | 60.2 % | 1525.5 / 3.8 | 1526.0 / 4.2 | 210 | 2.2 % | 370 |
| Porto 1M | 5 | 2 | 5.7 | 93.2 % | 92.2 % | 2.3 % | 10.5 % | 37.9 % | 166.6 / 6.0 | 167.0 / 6.4 | 134 | 1.2 % | 370 |
| Porto 1M | 5 | 3 | 12.3 | 97.6 % | 98.0 % | 1.1 % | 3.3 % | 19.2 % | 52.6 / 12.6 | 52.9 / 12.8 | 76 | 0.9 % | 370 |
| Porto 1M | 50 | 1 | 1.3 | 32.9 % | 1.5 % | 0.0 % | 98.5 % | 99.0 % | 367.4 / 3.0 | 367.5 / 3.0 | 600 | 2.8 % | 606 |
| Porto 1M | 50 | 1.5 | 2.8 | 81.1 % | 72.9 % | 0.4 % | 27.5 % | 52.8 % | 38.3 / 3.3 | 38.6 / 3.7 | 308 | 1.5 % | 606 |
| Porto 1M | 50 | 2 | 4.8 | 91.8 % | 89.0 % | 0.3 % | 11.3 % | 31.8 % | 11.3 / 4.9 | 11.6 / 5.2 | 168 | 1.0 % | 606 |
| Porto 1M | 50 | 3 | 9.8 | 96.9 % | 96.5 % | 0.2 % | 3.7 % | 18.0 % | 10.1 / 9.5 | 10.3 / 9.7 | 90 | 0.9 % | 606 |
| Porto 1M | 128 | 1 | 1.3 | 26.4 % | 0.4 % | 0.0 % | 99.6 % | 99.8 % | 233.7 / 2.9 | 233.7 / 2.9 | 865 | 2.1 % | 866 |
| Porto 1M | 128 | 1.5 | 2.7 | 77.5 % | 69.7 % | 0.2 % | 30.4 % | 54.1 % | 23.5 / 3.2 | 23.8 / 3.5 | 447 | 1.3 % | 866 |
| Porto 1M | 128 | 2 | 4.7 | 89.2 % | 86.3 % | 0.2 % | 13.9 % | 36.4 % | 20.0 / 4.9 | 20.3 / 5.2 | 280 | 1.1 % | 866 |
| Porto 1M | 128 | 3 | 11.0 | 96.0 % | 95.2 % | 0.1 % | 4.9 % | 22.1 % | 11.2 / 10.9 | 11.5 / 11.1 | 159 | 0.8 % | 866 |
| Gowalla | 5 | 1 | 1.9 | 49.6 % | 7.8 % | 0.3 % | 92.2 % | 95.5 % | 333.1 / 4.0 | 333.1 / 4.0 | 851 | 3.2 % | 891 |
| Gowalla | 5 | 1.5 | 4.5 | 74.2 % | 56.1 % | 3.2 % | 45.7 % | 72.3 % | 117.7 / 5.6 | 118.1 / 6.0 | 647 | 2.1 % | 891 |
| Gowalla | 5 | 2 | 8.4 | 84.1 % | 79.2 % | 4.2 % | 24.1 % | 58.0 % | 102.2 / 8.8 | 102.8 / 9.4 | 520 | 1.6 % | 891 |
| Gowalla | 5 | 3 | 19.8 | 92.2 % | 91.0 % | 3.0 % | 11.8 % | 43.4 % | 47.7 / 19.4 | 48.3 / 20.0 | 366 | 1.2 % | 891 |
| Gowalla | 50 | 1 | 1.8 | 32.7 % | 0.8 % | 0.0 % | 99.2 % | 99.5 % | 48.6 / 4.2 | 48.6 / 4.2 | 259 | 2.5 % | 259 |
| Gowalla | 50 | 1.5 | 4.6 | 64.9 % | 45.6 % | 0.9 % | 54.8 % | 76.2 % | 19.4 / 6.0 | 19.7 / 6.3 | 200 | 2.1 % | 259 |
| Gowalla | 50 | 2 | 8.5 | 78.4 % | 69.4 % | 1.0 % | 31.3 % | 62.7 % | 15.4 / 9.1 | 15.9 / 9.6 | 166 | 1.7 % | 259 |
| Gowalla | 50 | 3 | 19.4 | 88.7 % | 84.9 % | 0.9 % | 15.8 % | 48.9 % | 21.7 / 19.1 | 22.3 / 19.7 | 134 | 1.3 % | 259 |
| Gowalla | 128 | 1 | 1.9 | 29.1 % | 0.4 % | 0.0 % | 99.6 % | 99.7 % | 27.6 / 4.3 | 27.6 / 4.3 | 168 | 2.0 % | 166 |
| Gowalla | 128 | 1.5 | 4.7 | 63.3 % | 44.0 % | 0.3 % | 56.1 % | 76.6 % | 18.7 / 6.1 | 19.0 / 6.3 | 131 | 2.1 % | 166 |
| Gowalla | 128 | 2 | 8.7 | 77.3 % | 67.5 % | 0.2 % | 32.7 % | 63.9 % | 14.4 / 9.4 | 14.8 / 9.8 | 112 | 1.5 % | 166 |
| Gowalla | 128 | 3 | 19.5 | 87.4 % | 83.7 % | 0.5 % | 16.8 % | 50.3 % | 20.7 / 18.8 | 21.3 / 19.4 | 98 | 1.3 % | 166 |

## Predictions
- Q1 MISSED: A is wrong on only 0 to 4.2 percent of the queries it passes, not over 5.
- Q2 MISSED: B passes 45 to 90 percent at c 1.5 and 2, not under 30.
- Q3 half: C never passes more than B (held); it passes 24 to 68 percent at c 1.5 and 2, not under 20 (missed).
- Q4 held: B and C have no false pass in any cell.
- Q5 held: wherever B or C sends over half the queries to fallback, the shared r99 total is at least half the single radius mean.
- Q6 held: no setting has a mean total under 10 x K. The closest is Porto K 50, c 3, certificate B, own radius, at 10.1.

## Reading
- A query can be certified, soundly and with 8 lookups, but the grid version certifies only about half to four fifths of queries even at c 3 (fallback 18 to 50 percent there).
- The median query is cheap (3 to 20 x K); the mean is not, because uncertified queries are expensive. Medians must not be quoted alone.
- With the implementable fallback (shared r99 tree) the grid certificate saves 1.7 to 6.7 times against one radius at c 3 (Porto 4.8 to 6.7, Gowalla 1.7 to 2.4), at 76 to 366 x K, and about 1 percent of queries need a third round.
- A is not a certificate: it is rarely wrong here, but it gives no guarantee, and its false passes are silent.
- Why a cheaper bound does not come for free: d_K changes by at most the distance moved, which bounds a hidden neighbour's radius only by about zero at distance D. The minimum has to be stored, not derived.

## Limits
Counts only: no time, no tree, no grid memory or build cost; d_K of every row is itself a kNN. Queries are data points. Rows with d_K = 0 (twins; Porto 1.3 percent at K 5) force the minimum to zero near them.
