# TrueKNN exactness by ray direction
2026-12-05, tethys GPU 1 (RTX 4090, OptiX only). F633's four port builds and inputs, 1,000,000 uniform 3D and 1,000,000 Porto (z 0), queries = points. CPU exact kNN (cKDTree, self excluded by index; brute force check 200 queries per cell). Right = sorted distances equal the exact ones (relative 1e-6), K distinct non self indices. One run per cell; +x repeat was identical in F633. Predictions in predictions.md (written first).

Lists exactly right, of 1,000,000:
| cell | +x | +y | +z (port's own) | random | wrong in all four | wrong in any |
|---|---|---|---|---|---|---|
| uniform K 5 | 921,122 | 921,094 | 920,996 | 920,985 | 74,525 | 84,328 |
| uniform K 50 | 998,570 | 998,542 | 998,547 | 998,567 | 1,349 | 1,501 |
| Porto K 5 | 943,598 | 943,555 | 943,552 | 943,551 | 56,273 | 56,576 |
| Porto K 50 | 879,657 | 879,607 | 879,620 | 879,602 | 119,773 | 120,942 |
- No direction is exact in any cell: 0.14 to 12 percent of lists are wrong.
- +x has the most right lists in all four cells, but by at most 137 lists per million: direction does not decide exactness.
- Most wrong lists are wrong in every direction, so the main error is not direction. Cause not tested.
Predictions: E1, E2, E3 held. E4 MISSED (+x best everywhere, by tiny margins). E5 MISSED (uniform K 5 7.9 percent, Porto 5.6 and 12 percent).

(Finding 635.)
