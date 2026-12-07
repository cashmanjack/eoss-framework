# RTX 5090 (pc14) session 11, part 1: RTNN callback calibration with clean builds (F433), scored against model/predictions_5090_batch11.md (commit 690aa0f), 2026-12-06
Workload: RTNN (commit 5532e70) radius search, u100000.csv (100,000 uniform points, queries = points), k 50, r 0.05 and 0.025, OptiX only (no TTU code), GeForce RTX 5090 (170 SMs, driver 580.196.07), GPU 0 with pc14_gpucheck.sh before every process. Scorer: model/score_5090_batch11.py (/usr/bin/python3). Code: ttu/bench/pc14/run_rtnn_clean_pc14.sh. Raw (private): notes/pc14_workloads/clean_* and ncuclean_*.
Builds: pristine tree plus build fixes only (CMake and nvcc regex, CUDA 12.8 includes, two thrust includes, uint_as_float and float_as_uint helpers, RTNN_DRAM_GB override). No recorder, lane histogram, clock64, candidate counter or event code. Stub = one line in the radius intersection program (return at once). Kernel time = ncu gpu__time_duration of optixLaunch, 3 repetitions per cell (clean builds have no event timer).
One failed first attempt (device code did not compile without the two helpers; no GPU fault; raw file kept).

| cell | clean kernel (ms) | stub kernel (ms) | stub / real | search compute real / stub (ms) | F422 probed real kernel (ms) |
|---|---|---|---|---|---|
| r 0.05 | 0.2944 | 0.2206 | 0.75 | 0.366 / 0.283 | 0.479 |
| r 0.025 | 0.0728 | 0.0603 | 0.83 | 0.139 / 0.117 | 0.098 |

Model (v1, model/priorworks/model_v1_rtnn.py, 170 SMs, 2.5 GHz constant):
| | uncalibrated pred (ms) | uncal. ratio (kernel / pred) | callback cost (cycles per candidate, real minus stub) | calibrated pred (ms) | calibrated ratio |
|---|---|---|---|---|---|
| r 0.05 | 0.1364 | 2.16 | 3.0 | 0.1821 | 1.62 |
| r 0.025 | 0.0436 | 1.67 | 3.7 | 0.0533 | 1.37 |
Same on the probed builds (F422/F416): uncalibrated 3.33 and 2.22, calibrated 1.46 and 1.25. Against "search compute" (not kernel) the calibrated ratios are 2.01 and 2.60 (outside a factor 2 at r 0.025). Calibrated = the callback cost measured on this same input and radius, so not blind.

Predictions: 1 clean real within 15 percent of F422's real: MISSED (0.294 against 0.479 is 39 percent lower at r 0.05, 0.073 against 0.098 is 26 percent lower); faster than F422: HELD. 2 stub over real 0.4 to 0.8 at both: r 0.05 HELD (0.75), r 0.025 MISSED (0.83). 3 callback 7 to 14 cycles: MISSED (3.0, 3.7). 4 calibrated inside a factor 2 at both, kernel basis: HELD (1.62, 1.37); within 25 percent of F422's ratios: HELD (+11 and +10 percent). 5 uncalibrated 2.0 to 4.0 and 1.5 to 3.0: HELD (2.16, 1.67).
Reading: the probe code in the F422 real build (clock and counter writes in the raygen and intersection programs) added about 26 to 39 percent to the kernel and made the callback look 2.5 to 3 times too costly (9.6 to 10.9 against 3.0 to 3.7 cycles per candidate). F422's callback share (38 to 49 percent) was mostly probe cost: clean, real minus stub is 25 percent (r 0.05) and 17 percent (r 0.025) of the kernel. The model's miss shrinks with it: uncalibrated 2.16 and 1.67 times too fast (was 3.33 and 2.22), and the calibrated form is 1.62 and 1.37 times too fast, still inside a factor 2 but now in the same direction as the uncalibrated one (the form's 4.9 cycles per candidate is not too low any more: the measured callback, 3.0 to 3.7, is below it; the remaining gap is base traversal, the stub alone is 1.7 and 1.4 times the form's whole prediction).
Caveats: kernel from ncu (clocks not locked, --clock-control none); r 0.025 is a 0.07 ms launch near the floor; ncu stub r 0.025 spread 0.053 to 0.060; real minus stub may understate the callback (the stub also drops RTNN's stop after K hits); all queries hit (queries are data points), no miss rays; one input, one GPU; the F415 rescore (15 of 15 rows) used the probed callback cost and is not redone here.
