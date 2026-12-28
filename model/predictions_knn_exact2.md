# Exact kNN on all four F750 sets, brute force finisher and automatic start radius (2026-12-28, triton GPU 1 RTX 6000 Ada; written before any run of the new code)

Changes (host code only, ttu/rehost/rtnn_e2e.h, env switches off by default): (1) every query the rounds leave over (dropped as unfinished by the 1000 session limit, or still active after round 15) is finished by a brute force CUDA kernel, one block of 256 threads per query, all N points; its time is in our total (phase brute_force). (2) one start radius rule for all sets and the same settings: median 16th neighbour distance (own point counted) of 512 queries sampled evenly, by the same brute force kernel on the GPU, divided by 4; its time is in our total (phase auto_radius). The tuned radius (best of a factor sweep 1/16 .. 1 of the same median) is reported separately as a best case.
Scope as F750: K 16, every point a query, device scope = tree builds + extra OptiX launch + point table + search launches + auto radius + brute force; whole call also adds uploads, status downloads, list download. Hubs rerun in 3 processes of 11 calls (F750 had one process). Ours 3 processes of 11 searches, median of process medians. Energy: sustained 6 s windows, NVML power integral, whole calls (ours: whole search with its host work; hubs: dispatch_knn with its copies), gross and net of idle, per query. Exactness: every list of every query against the CPU kd tree (relative 1e-5, ids distinct and valid); zero failures is required, otherwise stop and report.
CPU diagnosis of F750's failures (ttu/bench/Knn_6/diag.py, written before the new code): Gowalla with the rule start radius: 12.1 percent of all queries need more than 15 doublings, the box holds at most 86 points at the needed radius: the cause is a too small start radius with the 15 round cap. Porto and Glove 3D: the dropped queries have 87 and 100 percent more than 1000 points inside the box at the radius the stop rule needs: the cause is the per query session limit (1000) in a dense box, plus 1 Porto query needing 21 rounds.

- K1 0 failures on all four sets (all queries, CPU kd tree). If not, stop.
- K2 brute forced queries per search (automatic radius): uniform 0 to 5; Porto 5 to 40; Glove 3D 50 to 150; Gowalla 150 to 600.
- K3 auto radius phase 0.5 to 3 ms; brute force phase 0.3 to 3 ms on Porto, Glove 3D, Gowalla (under 0.1 on uniform).
- K4 ours device ms with auto radius: uniform 12 to 20, Porto 37 to 47, Glove 38 to 50, Gowalla 62 to 80 (F750: 17.3 / 36.7, 42.6 / 54.9, rule radius).
- K5 hubs device ms stays within 10 percent of F750 (91.1, 95.8, 134.3, 107.9).
- K6 ours wins every set at device scope and in the whole call, margins: uniform 4.5 to 7, Porto 2.0 to 2.7, Glove 2.7 to 3.5, Gowalla 1.3 to 1.8.
- K7 energy per query, whole call: ours below hubs on all four sets, hubs over ours 1.5 to 6.
- K8 the tuned radius is within 15 percent of the automatic one on every set (factor 1/8 to 1/2 best).

## Added before the run (2026-12-28, Jack's instruction): split of the brute forced queries by cause
Reported per set: queries dropped by the session limit (1000 sessions in one round) and queries still active after the round 15 cap, with the time of the brute force phase. If more than 0.1 percent of a set is brute forced the run is still finished and recorded, and a fix is proposed.
- K9 with the automatic radius the round cap share is 0 to 3 queries on every set (the radius rule starts near the 16th neighbour distance); the session limit share is the rest: Porto 5 to 40, Glove 3D 50 to 150, Gowalla 150 to 600, uniform 0.
- K10 no set exceeds 0.1 percent brute forced (1,000 to 1,300 queries).
