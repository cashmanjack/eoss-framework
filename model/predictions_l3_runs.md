# Predictions: runs unblocked by the L3 rounds cap 400,000 (2026-12-06, triton, RTX 6000 Ada GPU 1; written before any run of these tasks)
Approved by Jack (2026-12-06). Rules kept: stage gate (stage 0 first), smallest launch first, hit and miss, `timeout -k 2 30` wrapper, idle GPU 1, stop at the first fault or hang, and STOP if any single launch passes 10 s.
## Task 1: our exact kNN on Porto 1M, queries = points, against CLOVER hubs, K 16, time and energy per query, same sampler
Workload: Porto 1,000,000 points (unit cube, F595 input), queries = the points, K 16, our end to end build (Knn_3, cap 64) with stage 1 rounds 400,000, growing radius from 4.29e-6 doubling, host limit 15 rounds. CPU fact (no GPU): ONE query (a far outlier, 16th neighbour 0.718 away) needs a radius beyond the 15th round (0.0703) and a cube of about 1M points; I drop that one query (queries 999,999; the file and its CPU truth are made without it) and say so. The largest cube at a query's finishing round is 12,002 candidates (p99.99: 1,816). Hubs answers all N points (1,000,000 queries; F237).
- L1: the search finishes, 0 wrong lists, no unfinished query. (80) Rounds needed per query up to about 4,000 (12,002 candidates, 3 to 4 per round).
- L2: whole search (tree builds, tables, launches, downloads) 60 to 250 ms, central 120 ms. (60)
- L3: power 150 to 250 W, energy per query 10 to 40 uJ gross, central 18 uJ. (60)
- L4: hubs (F702 repeat, same input): 19 to 25 uJ at 130 to 145 W. (80) Ratio hubs / ours 0.6 to 2.5, central 1.2: ours cheaper or equal. (60)
- L5: the sustained process stays under the 30 s wrapper by choosing the repetitions from the measured search time. (90)
## Task 2: the K 50 Arkade rehost on Porto 1M, 10,000 queries, against the 730.7 ms baseline (F707)
Workload: Porto 1M points, queries = the first 10,000 points padded to 10,112 by the first 112 again (lane count a multiple of 64; only the first 10,000 are compared), R 0.00128, K 50 register heap, ids out, post kernel recomputes distances and drops entries not below R (same timer span: ttu_one then the post kernel, no sync between), warps 2 x 158 blocks. Build: K 50, stage 1 rounds 400,000, check_seq ALL PASS first.
- A1: lists exact against the CPU kd tree and against Arkade's lists (distances within 1e-5 relative; ids may differ only at ties): 0 wrong of 10,000. (75)
- A2: launch time (events, warm, median of 10): 0.4 to 6 s, central 1.5 s; ratio ours / Arkade 0.5 to 8, central 2 (ours slower). (50)
- A3: the heap insert (about 300 instructions per candidate at K 50) makes ours instruction bound: time grows roughly with the candidates of the longest lane (about 190,000) x 1 to 3 microseconds. (60)
- A4: no launch passes 10 s. (85)
- A5: sessions per query in the output equal the cube candidate count within about 5 percent. (60)
Ladder: stage gate, one warp hit and miss, 512 queries, then 10,112. The full launch is run only if 20 times the 512 query launch time is under 10 s.
