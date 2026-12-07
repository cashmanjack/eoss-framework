# Results: K 50 register heap rehost against Arkade on Porto 1M (2026-12-06, triton, GPU 1 RTX 6000 Ada)
Predictions: predictions_l3_runs.md (committed first, 615e2e2). Runner ttu/bench/Arkade_4/run.py. Workload: Porto 1,000,000 points (2D), 10,000 queries (the first 10,000 points, padded to 10,112 lanes by the first 112 again; only the first 10,000 compared), R 0.00128, K 50. Ours: build_rtnn --knn-k 50 (236 registers), stage 1 with 400,000 rounds, check_seq ALL PASS (stage 0 and 1), stage gate 4 cases, 2 warps x 158 blocks. Timed span: ttu_one plus the post kernel (distance recompute and the R filter, 0.033 ms) in one event span, no sync between; warm (first launch discarded), median of 10 launches per process, 3 processes.
## Safety ladder (all clean, no fault, no hang, no unfinished query)
one warp, 32 queries: hit 125.7 ms (32 of 32 lists non empty), far (miss) 0.015 ms (0 entries); 512 queries 189.0 ms (20 x = 3.8 s, under the 10 s rule); full launch about 203 ms.
## Exactness
Ours against the CPU kd tree (50 nearest within R, same float32 coordinates): 0 of 10,000 queries differ; ours against Arkade's lists 0; Arkade against the CPU 0. Mean entries 49.96. Distances within 1e-5 relative.
A first full run (before the fix below) returned 5 queries that differed from the CPU: the post kernel took the filter radius from the heap build's test value (huge), so entries beyond R were kept. Caught by the exactness check, fixed in rtnn_host.cu (the post kernel now uses R squared), builds, gate and every step rerun; the numbers here are from the fixed build.
## Time
Ours: 202.7, 203.5, 203.5 ms (medians of 10, 3 processes; spread 0.4 percent). Arkade (F707, same points, 10,000 queries): 730.7 ms. Ratio ours / Arkade 0.278: ours is 3.6 times faster. Caveats: ours ran 10,112 lanes, Arkade 10,000 queries; our build is a timing build (clock reads); one GPU, one workload; Arkade's span is its owlLaunch2D.
## Scoring
A1 held. A2 MISSED: predicted 0.4 to 6 s, ratio 0.5 to 8 (ours slower); measured 0.203 s and 0.28. A3 not tested (no instruction count measured). A4 held (largest launch 0.2 s). A5 not measured.
