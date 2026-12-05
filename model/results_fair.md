# Results: fair baselines, and the kernel choice from a GPU sample (2026-12-04, triton, GPU 1)
Predictions model/predictions_fair.md, committed first. Driver ttu/bench/Fair_1/run.py. Raw on local scratch (private). No fault, no hang. Every stage 1 build passed the gate; every neighbor set equals every OptiX reference.

## CORRECTION first: our earlier RTNN times came from an instrumented build
A RTNN build with only compatibility edits and the three line launch timer is 23 to 53 percent FASTER than the build used in F546 to F550 (our added probe code, switched off; the cause inside it was not isolated).
So those comparisons overstated our lead. F550's "1.2 times faster than RTNN on uniform" is wrong: RTNN is 1.3 times faster than us there (0.208 against 0.269 ms).

## Launch ms, every neighbor stored (medians; ours and references: same process, same tree)
ref-pay: our OptiX program, same radius test, count in a payload register. ref-mem: count in global memory. ref-count: the old harness reference (also counts candidates). The pick is step 1 for uniform, step 2 otherwise.
| input, order | step 1 | step 2 | ref-pay | ref-mem | ref-count | RTNN plain | RTNN instrumented |
|---|---|---|---|---|---|---|---|
| uniform, file | 0.324 | 0.351 | 0.301 | 0.350 | 0.367 | 0.339 | 0.486 (3/5) |
| uniform, RTNN | 0.269 | 0.268 | 0.196 | 0.232 | 0.249 | 0.208 (3/5) | 0.319 |
| Porto, file | 0.158 | 0.125 | 0.362 | 0.387 | 0.403 | 0.380 | 0.505 |
| Porto, RTNN | 0.149 | 0.116 | 0.363 | 0.389 | 0.410 | 0.396 | 0.529 |
| Gowalla, file | 0.326 | 0.294 | 0.683 | 0.739 | 0.781 | 0.714 (4/5) | 0.985 |
| Gowalla, RTNN | 0.323 | 0.300 | 0.631 | 0.689 | 0.738 | 0.721 (4/5) | 0.966 (4/5) |
| Glove 3D, file | 0.171 | 0.167 | 0.237 | 0.252 | 0.261 | 0.268 | 0.363 |
| Glove 3D, RTNN | 0.187 | 0.175 | 0.286 | 0.310 | 0.319 | 0.286 (4/5) | 0.352 |
(n/5): RTNN runs at full clock when fewer than 5.

## The lead over RTNN, split (a product)
| input, order | RTNN's own overhead (RTNN / ref-pay) | rehosting (ref-pay / step 1) | step 2 (step 1 / step 2) | RTNN / our pick |
|---|---|---|---|---|
| uniform, file | 1.13 | 0.93 | 0.92 (not picked) | 1.04 |
| uniform, RTNN | 1.06 | 0.73 | 1.00 (not picked) | 0.77 |
| Porto, file | 1.05 | 2.29 | 1.26 | 3.03 |
| Porto, RTNN | 1.09 | 2.44 | 1.28 | 3.42 |
| Gowalla, file | 1.05 | 2.10 | 1.11 | 2.43 |
| Gowalla, RTNN | 1.14 | 1.95 | 1.08 | 2.40 |
| Glove 3D, file | 1.13 | 1.39 | 1.02 | 1.61 |
| Glove 3D, RTNN | 1.00 | 1.53 | 1.07 | 1.64 |
- On clustered data most of the lead is rehosting. Step 2 adds 2 to 28 percent. RTNN itself costs 0 to 14 percent over our reference (which uses our tree, not RTNN's, so this includes the tree and output layout).
- **On uniform data rehosting loses**: the payload reference is 1.08 (file) and 1.37 (RTNN order) times faster than our kernel. F544's "within 1.1 times of OptiX" was against the counting reference.

## Warm against first launch (not a clean comparison)
Ours and the references are medians of repeated launches in one process; RTNN is one launch per process. Our kernel's FIRST launch is much slower than its median (Porto step 2: 0.23 against 0.125 ms; uniform step 1: 0.43 against 0.32); the references' first timed launch is 3 to 10 percent slower. With our first launch (repeat 0 of one process) against RTNN, the pick would be about 1.7 to 1.8 times faster on Porto and Gowalla, 1.0 on Glove 3D, 0.6 to 0.8 on uniform. The cause of our first launch cost was not examined.

## Kernel choice from a GPU sample (1,024 queries, OptiX, candidates per query; rule S >= 3)
| input | spread, file / RTNN order | pick | sample launch ms | whole choice ms | CPU estimate ms |
|---|---|---|---|---|---|
| uniform | 1.6 / 1.6 | step 1 | 0.07 / 0.06 | 0.09 / 0.09 | 109 |
| Porto | 13 / 11 | step 2 | 0.18 / 0.22 | 0.21 / 0.24 | 135 |
| Gowalla | 23 / 37 | step 2 | 0.47 / 0.45 | 0.49 / 0.46 | 159 |
| Glove 3D | 7.2 / 6.6 | step 2 | 0.19 / 0.21 | 0.21 / 0.23 | 212 |
Same pick as the CPU rule in all eight. The first sample launch costs 1.1 to 1.6 times a later one. Whole choice = gather (on the host), upload, clear, launch, read back, percentiles.
**Cheaper than the CPU estimate by about 300 to 1,200 times, but not free:** on Gowalla it costs more than a full kernel launch (0.49 against 0.29 ms). It pays back after about 7 (Porto), 15 (Gowalla) and 50 (Glove 3D, file order) launches. The counting program keeps its counter in global memory; a payload counter would likely be cheaper (not tried).

## Predictions
- B1 partly missed: ref-pay 6 to 16 percent faster than ref-mem (said 0 to 15); ref-mem only 3 to 7 percent faster than the counting reference (said 5 to 30).
- B2 held, except uniform in RTNN order (0.73, said 0.75 to 0.95).
- B3 MISSED: RTNN's overhead is 1.00 to 1.14, not 1.2 to 1.8. B4 MISSED badly.
- C1 held. C2 MISSED for the launch (under 0.1 ms only on uniform), held for the whole choice. C3 MISSED.

## Limits
One radius per input; one GPU; RTNN's sorted order differs slightly between two of its own runs, so our "RTNN order" is one of them; the probe free RTNN got the same grid ratio as the instrumented one but its launch order was not dumped; clock is checked only for RTNN runs.

## Correction (2026-12-04, results_clean.md)
The lead over RTNN above compares our warm median with RTNN's first launch. Matched warm medians give 2.5 to 3.0 on Porto, 2.1 to 2.2 on Gowalla, 1.4 on Glove 3D, 0.99 and 0.73 on uniform. The first launch estimate of 1.7 to 1.8 (Porto, Gowalla) and 1.0 (Glove 3D) is withdrawn: those first launches ran without a warm up.
