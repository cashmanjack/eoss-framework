# Density aware boxes, CPU only: results (2026-12-04, tethys; F612). Predictions predictions_density_boxes.md, committed first.

Sets rebuilt from the public sources with model/diag/prep_tethys.py. Porto and Gowalla match the committed hashes; Glove 3D does not (same as on 2026-12-03; PCA rounding or axis sign suspected, not verified). Every row, 5,000 sampled queries.

Candidates are rows whose box holds the query, as multiples of K. "Complete": the true K nearest are all candidates. "Sphere": the same if the program also drops points outside c x d_K(p). "Fallback": fewer than K candidates, the only failure a program can see.

| set | K | radius | median x K | p99 x K | complete | complete (sphere) | fallback | passes |
|---|---|---|---|---|---|---|---|---|
| Porto 1M | 5 | single r99 | 218.6 | 2019.7 | 98.58 % | 98.48 % | 1.40 % |  |
| Porto 1M | 5 | c = 1 | 1.6 | 3.0 | 56.24 % | 40.54 % | 8.54 % |  |
| Porto 1M | 5 | c = 1.5 | 3.2 | 6.0 | 85.14 % | 80.04 % | 0.78 % |  |
| Porto 1M | 5 | c = 2 | 5.8 | 10.4 | 93.16 % | 91.30 % | 0.12 % |  |
| Porto 1M | 5 | c = 3 | 12.4 | 23.0 | 97.56 % | 97.06 % | 0.02 % |  |
| Porto 1M | 50 | single r99 | 469.2 | 2064.9 | 98.64 % | 98.62 % | 1.30 % |  |
| Porto 1M | 50 | c = 1 | 1.3 | 2.2 | 32.90 % | 18.22 % | 18.44 % |  |
| Porto 1M | 50 | c = 1.5 | 2.8 | 5.2 | 81.12 % | 76.78 % | 1.98 % |  |
| Porto 1M | 50 | c = 2 | 4.7 | 9.3 | 91.80 % | 89.78 % | 0.36 % |  |
| Porto 1M | 50 | c = 3 | 9.4 | 20.3 | 96.90 % | 96.36 % | 0.00 % |  |
| Porto 1M | 128 | single r99 | 818.1 | 1987.4 | 98.90 % | 98.80 % | 1.06 % |  |
| Porto 1M | 128 | c = 1 | 1.3 | 2.2 | 26.42 % | 14.52 % | 21.40 % |  |
| Porto 1M | 128 | c = 1.5 | 2.6 | 5.0 | 77.52 % | 72.76 % | 1.82 % |  |
| Porto 1M | 128 | c = 2 | 4.6 | 9.2 | 89.20 % | 86.94 % | 0.14 % |  |
| Porto 1M | 128 | c = 3 | 10.8 | 19.3 | 95.98 % | 95.40 % | 0.00 % |  |
| Gowalla | 5 | single r99 | 355.8 | 7484.6 | 99.32 % | 99.26 % | 0.64 % |  |
| Gowalla | 5 | c = 1 | 1.8 | 4.2 | 49.60 % | 29.28 % | 11.76 % |  |
| Gowalla | 5 | c = 1.5 | 4.2 | 10.4 | 74.16 % | 64.84 % | 0.66 % |  |
| Gowalla | 5 | c = 2 | 7.8 | 18.2 | 84.10 % | 77.82 % | 0.02 % |  |
| Gowalla | 5 | c = 3 | 18.8 | 40.8 | 92.18 % | 88.72 % | 0.00 % |  |
| Gowalla | 50 | single r99 | 150.8 | 998.3 | 99.24 % | 99.02 % | 0.72 % |  |
| Gowalla | 50 | c = 1 | 1.7 | 4.1 | 32.66 % | 16.88 % | 11.70 % |  |
| Gowalla | 50 | c = 1.5 | 4.3 | 10.4 | 64.90 % | 52.96 % | 0.50 % |  |
| Gowalla | 50 | c = 2 | 7.9 | 20.2 | 78.44 % | 70.96 % | 0.06 % |  |
| Gowalla | 50 | c = 3 | 18.4 | 44.1 | 88.70 % | 84.92 % | 0.00 % |  |
| Gowalla | 128 | single r99 | 116.9 | 467.4 | 99.16 % | 98.94 % | 0.76 % |  |
| Gowalla | 128 | c = 1 | 1.8 | 4.3 | 29.08 % | 14.76 % | 11.70 % |  |
| Gowalla | 128 | c = 1.5 | 4.4 | 11.4 | 63.32 % | 50.76 % | 0.40 % |  |
| Gowalla | 128 | c = 2 | 8.1 | 20.1 | 77.26 % | 69.20 % | 0.04 % |  |
| Gowalla | 128 | c = 3 | 17.9 | 44.1 | 87.38 % | 83.76 % | 0.00 % |  |
| Glove 3D | 5 | single r99 | 230.2 | 1232.6 | 99.20 % | 98.80 % | 0.64 % |  |
| Glove 3D | 5 | c = 1 | 2.0 | 3.0 | 71.22 % | 33.44 % | 1.32 % |  |
| Glove 3D | 5 | c = 1.5 | 6.4 | 8.8 | 99.30 % | 97.02 % | 0.00 % | yes |
| Glove 3D | 5 | c = 2 | 15.6 | 20.2 | 99.94 % | 99.90 % | 0.00 % |  |
| Glove 3D | 5 | c = 3 | 56.6 | 76.6 | 100.00 % | 100.00 % | 0.00 % |  |
| Glove 3D | 50 | single r99 | 232.9 | 1066.0 | 99.02 % | 98.88 % | 0.64 % |  |
| Glove 3D | 50 | c = 1 | 1.9 | 2.3 | 62.44 % | 11.94 % | 0.08 % |  |
| Glove 3D | 50 | c = 1.5 | 6.6 | 8.1 | 99.78 % | 99.60 % | 0.00 % | yes |
| Glove 3D | 50 | c = 2 | 16.2 | 21.7 | 99.94 % | 99.92 % | 0.00 % |  |
| Glove 3D | 50 | c = 3 | 61.9 | 86.3 | 100.00 % | 100.00 % | 0.00 % |  |
| Glove 3D | 128 | single r99 | 228.5 | 902.6 | 98.94 % | 98.90 % | 0.60 % |  |
| Glove 3D | 128 | c = 1 | 1.9 | 2.2 | 45.62 % | 4.20 % | 0.16 % |  |
| Glove 3D | 128 | c = 1.5 | 6.7 | 8.4 | 99.38 % | 98.60 % | 0.02 % | yes |
| Glove 3D | 128 | c = 2 | 16.7 | 23.0 | 99.90 % | 99.80 % | 0.00 % |  |
| Glove 3D | 128 | c = 3 | 66.9 | 92.5 | 100.00 % | 99.98 % | 0.00 % |  |

## Reading
- Kill rule not met: Glove 3D at c = 1.5 passes at all three K (median 6.4 to 6.7 x K, p99 8.1 to 8.8 x K, complete 99.3 to 99.8 percent), against 229 to 233 x K for one radius.
- Porto and Gowalla pass nowhere. Porto at c = 3: median 9 to 12 x K but complete only 96 to 98 percent. Gowalla at c = 3: median about 18 x K, complete 87 to 92 percent.
- The misses are silent. At c = 2 on Gowalla K 50, 22 percent of queries are incomplete and 0.06 percent have fewer than K candidates. A fallback round triggered by a short list does not make the answer exact, and no certificate for variable radii was designed here.
- Single radius means (606, 259, 312 x K at K 50) agree with F517 (270 to 610); its medians are 469, 151, 233.

## Predictions
P1, P2, P3 held. P4 half held (c = 2 part held; at c = 1 Glove 3D is 62 to 71 percent complete at K 5 and 50, not below 60). P5 MISSED (p99 is 1.3 to 2.6 times the median, not 3 or more). P6 MISSED (Glove 3D passes; Porto does not).

## Limits
Counts only: no time, no BVH, no node visits, no cost of building boxes (d_K(p) is itself a kNN of every point, taken from a kd tree here). The queries are the data points.
