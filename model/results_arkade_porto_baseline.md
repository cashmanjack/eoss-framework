# Results: Arkade on Porto 1M, R 0.00128, K 50, 10,000 queries: baseline timing, and where the K 50 heap rehost stops (2026-12-06, triton, GPU 1 RTX 6000 Ada)
Predictions: predictions_arkade_porto_baseline.md (committed first, 403b625). Runner ttu/bench/Arkade_3/run.py. Arkade (third party, outside git, the F701 build with the event timed ARK_REPS loop), OptiX only, no TTU instruction.
Workload: Porto 1,000,000 points (2D, unit cube scale 6.9922), queries = the first 10,000 points, R 0.00128 (float32 0.0012799999), K 50. Points within R per query (CPU count): mean 59,842, median 48,316, max 173,224; 10 queries have fewer than 50.
## Arkade
- Exact: its lists against a CPU kd tree (50 nearest within R, same float32 coordinates): 0 of 10,000 queries differ in count or distances.
- Time (CUDA events around owlLaunch2D, first launch discarded, median of 10 launches per process, 3 processes): 728.9, 732.2, 730.7 ms; median of process medians 730.7 ms (min to max within a process 723.7 to 737.7 ms). Spread across processes 0.5 percent.
## Our K 50 heap rehost: built, checked, NOT run
- ttu/rehost/build_rtnn.py now takes --knn-k K (default 16: the K 16 builds are byte identical to before, sha256 compared on three builds). K 50: heap R128..R177 (distances), ids R178..R227, masks R228..R230, 236 registers; the out record holds the 50 ids only; metadata knn_k 50.
- check_seq ALL PASS on the K 50 builds (stage 0, stage 0 with 5 rounds, stage 1 with 1,000 rounds), with the new K0, K2, K3 rules (the K 50 heap registers are now covered by K3, which was vacuous before).
- Why it stops: the stage 1 loop needs one round per candidate session of the longest query, 173,224 or more here (the points within R of the worst query; the box test offers about a quarter more), and check_seq rule L3 allows at most 1,000 rounds. A build with 1,000 rounds would stop with unfinished queries (the same refusal as the Porto 1M kNN, F705). The L3 cap is not mine to change: it needs your approval.
- Size of a launch if it were allowed: 6e8 candidate sessions in total, about 173,000 on the longest lane. At 1 to 2 microseconds per session that lane takes 0.2 to 0.4 s; the whole launch is expected in the range 0.3 to 3 s, far below the 30 s wrapper, so no batching is needed (estimate, not measured).
## Scoring
B1 MISSED: predicted 20 to 300 ms (central 80); measured 730.7 ms. B2 held (0.5 percent). B3 held (0 queries wrong). B4 held in the sense that the baseline is far below 30 s (for our launch only the estimate above).
