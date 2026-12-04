# Results: rescheduled inner loop, step 1 (2026-12-04, triton, GPU 1). Prediction model/predictions_sched4.md. Driver ttu/bench/Step1/run.py
Fixed stalls of the inner loop 102 -> 54. check_seq unchanged. No fault. Exact: every query's neighbour count and (up to 64) set equal to the harness OptiX launch on all inputs (2,481 Porto queries have more than 64 neighbours: their counts are compared, not their sets).

## Launch ms (medians of 3 processes, 7 repeats each)
| input | before (fix 3) | step 1 | change | harness OptiX (counts every candidate) | RTNN launch event, order kept / sorted by RTNN |
|---|---|---|---|---|---|
| uniform 262,144 | 0.3248 | 0.3225 | -0.7% | 0.367 | 0.485 / 0.310 |
| Porto, trajectory order | 0.1656 | 0.1518 | -8.3% | 0.334 | 0.228 / 0.228 |
| Porto, Morton order | 0.1793 | 0.1630 | -9.1% | 0.416 | 0.245 / 0.228 |

RTNN: K 50 build, radius mode, no partition. It stops a query at 50 neighbours, so on Porto it does less work than we do; ours returns every neighbour count and the first 64 ids. Its own "time search compute" is 0.46 to 0.68 ms with its sorting and about 10.5 ms with the order kept; the table uses its KERNEL event of the launch. RTNN runs: 5 each, runs below full clock excluded (3 to 5 used). Load checks: its points and queries equal the files.
Predictions held (Porto both orders inside the ranges, uniform within 3 percent). Both Porto orders pass the 8 percent rule for step 2 (trajectory only just) and uniform is not worse.

## Process failure found while doing this (see the report)
Stage 0 stopped at Porto for the first build, and the command hid its exit status, so stage 1 ran anyway. The same had happened in the occupancy study (F545): its stage 0 stopped at the third input of its first build, so three of its four builds never ran stage 0 before stage 1. No fault occurred. Cause of the stop: a host bug (the OptiX count stand in of --nocpu was applied in inject mode; 2,481 "wrong" lanes = the 2,481 capped queries). Fixed; stage 0 then completed for every build here with exit status 0, and stage 1 was repeated.

## Correction (2026-12-04, F551)
The RTNN times here come from our instrumented RTNN build. A build without that code is 23 to 53 percent faster, so every comparison with RTNN above overstates our lead. See results_fair.md.
