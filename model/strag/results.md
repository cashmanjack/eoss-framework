# Finishing TrueKNN stragglers with a brute force kernel (2026-12-05, tethys, RTX 4090 GPU 1; OptiX and plain CUDA; F642)
Predictions: predictions.md (committed first). Code ttu/bench/Strag_1 (our kernel and host patch). Raw (not in git): notes/tethys/strag.
Change, in our port of the fixed program only: after a round, if at most T queries are still active, no further round is run. One CUDA kernel computes those queries' K nearest
neighbors over all points: each query's points are split over many threads, each keeps its K closest, and the lists are then merged.
Inputs: 1,000,000 uniform 3D points and 1,000,000 Porto points (z 0), queries = points, ray +x. Whole search = tree build, buffer reset, rounds, straggler step (point upload and
allocations included); warm, median of 10. "Original" and "fixed" are our port without and with the F637 stop rule fix.

| input, K | original (wrong lists) | fixed | T = 1 | T = 64 | T = 1024 |
|---|---|---|---|---|---|
| uniform 5, ms | 76.8 (78,878) | 77.8 | 78.4 | 78.5 | 80.5 |
| uniform 50, ms | 1,767 (1,430) | 1,771 | 1,775 | 1,767 | 1,796 |
| Porto 5, ms | 1,044 (56,402) | 1,846 | 175 | 164 | 160 |
| Porto 50, ms | 4,368 (120,343) | 6,885 | 1,887 | 1,796 | 1,721 |

- Fixed and every T: 0 wrong of 1,000,000 against a CPU exact kNN in all four cells.
- Porto, rounds and queries finished by brute force (T = 1, 64, 1024): K 5: 13, 12, 11 rounds; 1, 33, 706 queries. K 50: 16, 15, 14 rounds; 1, 16, 520 queries.
- The straggler step takes 9.9 to 11.9 ms (K 5) and 12.5 to 18.8 ms (K 50). Its parts were not timed.
- Uniform: no round ever ends with 1 to 1024 queries active, so the step never runs.
- A first build scanned the host buffer twice in the last round (uniform 5: 84 to 86 ms with the step never running). Fixed, rebuilt, all rechecked and re-timed. First raw kept.
- Small scene (40 clustered = hit rays, 24 isolated = miss rays): 0 wrong for fixed and every T.

## Limits
One GPU, one start radius per input, whole search only. K at most 64 in the kernel. The program's full buffer download each round is unchanged.

## Predictions
Held: G1 to G6 (G5 only after the double scan was removed). G7 MISSED for one query at K 50 (12.5 ms, predicted under 10).
