# Results: Arkade's search rehosted on our radius search kernel (2026-12-06, triton, GPU 1, RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_arkade_rehost.md (committed first). Runner ttu/bench/Arkade_2/run.py; host option --topk (rtnn_host.cu, plain CUDA kernel, no TTU change). Raw in /local/scratch/a/cashman3/raw/ark2 (private).

## What was built
The checked radius search kernel of F544 (fix 3, with its timing build, cap 256, ray +z like Arkade's, test d2 <= R squared with our fma order, ids of every candidate within R stored) plus a plain CUDA kernel (one query per thread, 50 entry replace the largest rule like Arkade's intersection program, device output buffer) that picks the 50 smallest distances per query from the stored ids. No new TTU sequence type; the kernel and group are unchanged (check_seq ALL PASS on the new build, stage gate 3 cases, one warp hit and miss queries first: 32 of 32 lists non empty on hit queries, 0 entries on 32 miss queries (z = 1, outside every box), every list equal to OptiX).

## Uniform 100,000 points (ark_a1e5.txt, 2D), 10,112 queries (the 10,000 + the first 112 points), K 50, R 0.0170908 (blind dry run's rule: doubled until 99 percent of queries have their 50th neighbour within R)
Within R per query: mean 90.6, max 128 (cap 256 never reached, 0 capped queries); 59 queries (0.6 percent) have fewer than 50 points within R.
**Exactness (10,112 queries):** sorted squared distances equal to 1e-5 relative, id sets equal, counts equal: ours against the CPU kd tree (float32 coordinates, K 50 within R): 0 queries differ (counts, distances, id sets); Arkade (fixed build, DEVOUT, its own dump of the final buffer) against the CPU: 0; ours against Arkade: 0. (A first comparison against a CPU tree on the unrounded text coordinates showed 8,730 queries off by 1e-5 to 1e-4 relative in the smallest distances: my CPU truth, not either program; fixed before any conclusion.)
**Warm time, device output buffer (3 processes; ours: 9 launches, first discarded, events around ttu_one and the top 50 kernel together; Arkade: its KERNEL line, second launch, events):**
| | ms | note |
|---|---|---|
| ours total | 0.347 (0.3466 to 0.3474) | ttu_one 0.130 + top 50 kernel 0.217 |
| Arkade kernel | 0.820 (0.8194 to 0.8276) | OptiX launch, intersection program with the heap |
| ours over Arkade | 0.42 | different timers around different amounts of work (our top kernel reads stored ids; ours includes an event sync between the two kernels and the clock reads of the timing build) |
The traversal part alone is 0.130 ms against Arkade's 0.820 total; the plain top 50 kernel is 62 percent of our time.

## Porto 1,000,000 points (10,000 queries): NOT RUN, and why
At the blind dry run's rule (R 0.00128 in unit cube scale 6.9922) a query has 61,195 points within R on average (p50 50,992, p99 167,041, max 173,532; CPU count, scipy); 9,133 of 10,000 queries have more than 4,096, 9,594 more than 1,024. Storing the candidates (cap 4,096 is the largest build used so far) truncates over 90 percent of the queries, so a rehost with stored ids cannot be exact there. Arkade itself offers each of those 61,195 points to its heap (50 entries, replace the largest). An exact Porto rehost needs a K 50 heap inside the kernel: K above about 24 does not fit the register heap (F553, design_knn_rehost.md "open choices"), so it means a shared or global memory heap in the SASS loop, a new kernel design with its own check_seq rules. Decision for Jack: build that (days), or accept Arkade on Porto as OptiX only.

## Scoring
A1 held (better: 0 differences against Arkade too). A2 held. A3: range 0.4 to 1.5 held (0.42, at the low edge), the narrower 1.0 to 1.5 missed. A4 missed (the top kernel is 62 percent, predicted under 30). A5 (BITTU) not run. A6 held.
