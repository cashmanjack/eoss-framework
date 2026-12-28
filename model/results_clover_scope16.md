# Our exact kNN against CLOVER hubs, K 16, every point a query, device scope (2026-12-28, triton, GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_clover_scope16.md (committed first). Runner ttu/bench/Knn_6 (run.py, table.py); ours is the Knn_3 end to end build (OptiX any hit heap, our TTU kernel, cap 64) with the F568 stop rule (16 offered and the 16th within the radius), radius doubling each round, at most 15 rounds. CLOVER hubs: clover-knn 03cfaa2, its own span (index build plus search, no copies) and the host wall time of the whole call (copies included). Points: first N rows of the files of results_fair_table.md, scaled to the unit cube, the same bytes for both. Raw (private): /local/scratch/a/cashman3/raw/knn4.
Scope. Device: ours = tree builds + extra OptiX launch + point table + search launches; hubs = CLOVER's own span. Whole call: ours = device plus upload, per round status downloads, final list download, host work; hubs = host wall of dispatch_knn. Median of the 10 warm calls after one discarded call, ms.
Exactness. Every list of every query (all N) checked against a CPU kd tree (distances within 1e-5 relative, ids distinct and valid). **A query ours dropped (cap 64 overflow, the host reports it unfinished) or left active after round 15 counts as a failure.** Hubs and ours both answer all N queries.

| input | queries | hubs device | hubs with host copies | ours device | ours whole call | ours failed queries | winner at device scope |
|---|---|---|---|---|---|---|---|
| uniform1m, ours rule start | 1000000 | 91.1 | 150.9 | 17.3 | 40.6 | 0 (0.0000 %) | ours |
| uniform1m, ours tuned start | 1000000 | 91.1 | 150.9 | 12.0 | 31.3 | 0 (0.0000 %) | ours |
| porto1m, ours rule start | 1000000 | 95.8 | 159.5 | 36.7 | 59.1 | 8 (0.0008 %) | hubs (ours faster but 8 failed) |
| porto1m, ours tuned start | 1000000 | 95.8 | 159.5 | 35.6 | 57.3 | 11 (0.0011 %) | hubs (ours faster but 11 failed) |
| glove3d, ours rule start | 1193514 | 134.3 | 204.0 | 42.6 | 72.1 | 85 (0.0071 %) | hubs (ours faster but 85 failed) |
| glove3d, ours tuned start | 1193514 | 134.3 | 204.0 | 35.8 | 60.3 | 78 (0.0065 %) | hubs (ours faster but 78 failed) |
| gowalla, ours rule start | 1280969 | 107.9 | 181.9 | 54.9 | 110.3 | 155177 (12.1140 %) | hubs (ours faster but 155177 failed) |
| gowalla, ours tuned start | 1280969 | 107.9 | 181.9 | 61.5 | 89.2 | 292 (0.0228 %) | hubs (ours faster but 292 failed) |

Ours "rule start" = the start radius of the TrueKNN rule used in results_fair_table.md (scaled); "tuned start" = median 16th neighbour distance of 3,000 sampled queries over 4 (a rule of mine, not tuned per set beyond that). Failure counts are the same on every repetition.

## Who wins
- **uniform 1M: ours.** 17.3 ms (12.0 tuned) against hubs 91.1 at device scope, 5.3 (7.6) times faster; with copies 40.6 (31.3) against 150.9. 0 failures in 1,000,000 queries.
- **Porto 1M: hubs, by the exactness rule.** Ours is faster (36.7 ms against 95.8, 2.6 times) but fails 8 of 1,000,000 queries (7 dropped at the cap 64, 1 still active after 15 rounds; tuned start: 11). Hubs fails none.
- **Glove 3D: hubs, by the rule.** Ours 42.6 ms (35.8 tuned) against 134.3 (3.2 and 3.8 times faster) but 85 (78) of 1,193,514 queries fail, all dropped at the cap.
- **Gowalla: hubs, by the rule.** With the rule start radius (1.5e-8) ours stops after 15 rounds with 155,177 queries still active: 155,177 failures (12.1 percent). With the tuned start it is 61.5 ms against 107.9 (1.8 times faster) and 292 of 1,280,969 fail (266 dropped, 26 still active).
- Where ours is exact it is faster at both scopes. Where it is faster it is not exact: the cap 64 (and the 15 round limit) drops 0.001 to 0.02 percent of the queries on the three clustered or duplicate heavy sets. Hubs, a pruned linear scan, was exact on all 4.57 million queries.
- Hubs with and without host copies: 91.1 / 150.9 (uniform), 95.8 / 159.5 (Porto), 134.3 / 204.0 (Glove 3D), 107.9 / 181.9 (Gowalla).

## Predictions scored
S1 hubs device range: HELD on all four. S2 hubs with copies 150 to 320: HELD (151 to 204). S3 ours device: MISSED on all four, ours is 2 to 8 times faster than I predicted (17, 37, 43, 55 ms against 30 to 80, 100 to 400, 100 to 600, 150 to 1,500). S4 winners: HELD under the decision rule (ours only on uniform); on speed alone ours would win all four, which I did not predict. S5: uniform 0 failures HELD; Glove 3D 0 failures MISSED (85); Porto and Gowalla have failures HELD (Porto only 8). S6 hubs 0 wrong HELD.

## Limits
One GPU, one input file per set; hubs span read from CLOVER's own timer (as F245); the unit cube scaling changes float rounding against the raw files of the earlier table; ours at a start radius matters (Gowalla); no energy measured here. The host change E2E_TOLERATE (ttu/rehost/rtnn_e2e.h, host only, drops an unfinished query and counts it instead of stopping) was needed: without it Porto stops at round 8 with 1 unfinished query and Glove 3D and Gowalla likewise. Stage 0 gate passed for the rebuilt binaries (30 and 22 cases), one warp first block passed (it accepts 0 queries at these start radii, so it checks no list). No fault, no hang.
