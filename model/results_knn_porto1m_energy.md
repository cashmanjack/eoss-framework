# Results: our exact kNN on Porto 1M, queries = points, against CLOVER hubs (2026-12-06, triton, GPU 1 RTX 6000 Ada)
Predictions: predictions_l3_runs.md (committed first, 615e2e2). Runner ttu/bench/Energy_4 (E4_ROUNDS=400000). Build: Knn_3 end to end, cap 64, stage 1 with 400,000 rounds, check_seq ALL PASS, stage gate 24 cases passed, first block exact. K 16, same NVML sampler (10 ms), sustained windows, whole searches.
Workload: Porto 1,000,000 points, queries = points minus ONE far outlier (16th neighbour 0.718 away, beyond the host's 15th round radius 0.0703): 999,999 queries for ours, 1,000,000 for hubs (it answers all points).
| | ours | CLOVER hubs |
|---|---|---|
| time per search/call | 52.05 ms (150 searches, window 7.81 s) | 158 ms (38 calls, window 6.01 s) |
| board power | 184 W, 2,685 MHz, util 83 % | 132 W, 2,685 MHz, util 60 % |
| energy per query, gross (net of idle) | 9.57 uJ (8.12) | 20.90 uJ (16.19) |
| exact | 0 wrong of 999,999 (all checked), 12 rounds | 0 wrong of 1,000 sampled |
Ratio hubs / ours: 2.18 (gross). Ours is cheaper per query and 3.0 times faster. The search needed the cap: before the L3 edit the same input stopped (F705).
Scoring: L1 held. L2 missed (52 ms, predicted 60 to 250). L3 missed (9.6 uJ, predicted 10 to 40; power 184 W held). L4 held for hubs (20.9 uJ, 132 W); ratio 2.18 outside 0.6 to 2.5? inside, but central 1.2 missed (ours cheaper than predicted). L5 held.
Not done in this session: task 2 (K 50 Arkade rehost on Porto): only the host side is written (rtnn_host --knn-k, --topk-heap; compiled, never launched), no K 50 run, no timing.
