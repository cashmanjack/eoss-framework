# Exact kNN on the four F750 sets, brute force finisher and automatic start radius (2026-12-28, triton GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_knn_exact2.md (committed first, with the split added before the run). Code: ttu/rehost/rtnn_e2e.h (E2E_AUTO_R, E2E_BRUTE, off unless set; E2E_TOLERATE is set only by ttu/bench/Knn_6/run.py), Knn_6 (run.py, table3b.py, diag.py). Raw (private): /local/scratch/a/cashman3/raw/knn4. Stage 0 gate and one warp first block passed for the rebuilt binaries (18 and 14 cases) before any search. No fault, no hang.
Setup as F750: K 16, every point a query, all N queries, device scope = tree builds + extra OptiX launch + point table + search launches + auto radius + brute force; whole call adds uploads, status and list downloads, host work. Ours automatic: start radius = median 16th neighbour distance (own point counted) of 512 sampled queries by the same brute force kernel, over 4, one rule and one setting for all sets, its time in the totals. Medians of 3 processes of 10 warm searches. Hubs: CLOVER hubs 3 processes of 10 warm calls (own span; host wall). **Exactness: every list of every query against the CPU kd tree: 0 failures on all four sets (ours, auto radius and brute force), and hubs 0.**

| set | N | ours auto device ms | ours auto whole call | auto radius ms | brute force ms | brute forced (session limit / round cap) | failures | hubs device | hubs with copies | auto r0 | tuned best (factor, ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform1m | 1000000 | 18.3 | 38.0 | 5.85 | 0.00 | 0 (0 / 0) | 0 | 91.7 | 152.2 | 0.00381 | f1, 7.9 |
| porto1m | 1000000 | 41.1 | 62.1 | 3.03 | 1.29 | 12 (11 / 1) | 0 | 98.6 | 156.3 | 1.82e-06 | f2, 36.7 |
| glove3d | 1193514 | 45.0 | 69.2 | 6.61 | 2.58 | 81 (81 / 0) | 0 | 134.7 | 207.8 | 0.00089 | f1, 32.8 |
| gowalla | 1280969 | 66.0 | 94.7 | 3.66 | 1.71 | 272 (236 / 36) | 0 | 107.7 | 182.3 | 9.29e-06 | f16, 60.5 |

Brute forced queries are the queries dropped by the 1000 session limit in a dense box (first number) and those still active after round 15 (second); "tuned best" is the best of five fixed factors of the same median (1/16, 1/8, 1/4, 1/2, 1), device ms, its own radius not counting the 3 to 6.6 ms the automatic rule costs, 0 failures too (brute force on, 0 to 2,662 queries brute forced). Share brute forced: 0, 0.0012, 0.0068, 0.0212 percent of the queries, none above 0.1 percent.
Tuned sweep, device ms (brute forced queries): uniform 1M f16 17.4 (0), f8 14.9, f4 12.5, f2 10.2, f1 7.9 (0). Porto f16 39.3 (15), f8 38.2, f4 37.4, f2 36.7, f1 37.4 (10). Glove 3D f16 44.6 (78), f8 41.6, f4 38.5, f2 35.5, f1 32.8 (78). Gowalla f16 60.5 (419), f8 61.3 (313), f4 63.4 (264), f2 67.8 (261), f1 81.9 (2,662).

## Energy per query (whole call, sustained 6 s windows, NVML power integral, idle subtracted for net)
| set | ours auto: W, gross, net uJ | hubs: W, gross, net uJ | hubs over ours (gross) |
|---|---|---|---|
| uniform 1M | 205, 7.79, 6.49 | 164, 24.69, 19.60 | 3.2 |
| Porto 1M | 200, 12.45, 10.26 | 150, 23.50, 18.11 | 1.9 |
| Glove 3D | 216, 12.50, 10.49 | 173, 29.38, 23.59 | 2.4 |
| Gowalla | 205, 15.11, 12.55 | 161, 22.59, 17.78 | 1.5 |
Ours (whole search with its host work) and hubs (dispatch_knn with its copies) are whole calls on both sides; ours draws more power and uses less energy because it is faster.

## Who wins
Ours wins all four sets, at device scope (5.0, 2.4, 3.0, 1.6 times faster than hubs), in the whole call (38.0 / 62.1 / 69.2 / 94.7 ms against 152 / 156 / 208 / 182) and in energy (1.5 to 3.2 times less per query), with 0 failures. F750's verdict (hubs wins three sets) was because of failures; they are now finished exactly.

## Why queries were left over (CPU diagnosis of the F750 lists, diag.py, and the split now measured)
Gowalla with the TrueKNN rule radius (1.5e-8): 12.1 percent of all queries need more than 15 doublings and the box holds at most 86 points at the needed radius: start radius too small against the round cap, not the session limit. Porto and Glove 3D: 87 and 100 percent of the dropped queries have more than 1000 points inside the box at the radius the stop rule needs: the 1000 session limit in a dense box. With the automatic radius the session limit share is 0, 11, 81, 236 and the round cap share 0, 1, 0, 36 (uniform, Porto, Glove 3D, Gowalla). The heap itself was not found to limit anything.

## Predictions scored
K1 held. K2 held (0, 12, 81, 272). K3: brute force phase 0.3 to 3 ms held (1.29, 2.58, 1.71); auto radius 0.5 to 3 ms MISSED (3.0 to 6.6 ms: 512 sampled queries each scan all N points with a per thread insertion list; sampling fewer queries is the obvious saving, not tried). K4 held on all four. K5 held (within 2 percent). K6 held, margins in range. K7 held (1.5 to 3.2). K8 MISSED on uniform and Glove 3D (tuned 7.9 and 32.8 against auto 18.3 and 45.0, partly the radius cost) and held on Porto (11 percent) and Gowalla (8). K9 held except the Gowalla round cap share (36, predicted 0 to 3). K10 held.
## Limits
One GPU; one rule (factor 1/4) for all sets, chosen from F750's tuned try, not tuned per set; the failure rate of the original F750 runs is not reproduced here; energy: one window per side, ours includes host work in its whole search.
