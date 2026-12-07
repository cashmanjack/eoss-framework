# RTX 5090 (pc14) session 11, predictions before any run, 2026-12-06
Part 1: RTNN callback calibration (F422) rerun with CLEAN builds (pristine RTNN 5532e70 plus build fixes and the RTNN_DRAM_GB override only; no recorder, lane histogram, clock or event code; stub = one line in the radius intersection program). Same input as F422/F424: u100000.csv, k 50, r 0.05 and 0.025, OptiX only, GPU 0. Kernel time = ncu gpu__time_duration of optixLaunch (no events in the clean build); RTNN's own "search compute" timer also logged. 3 repetitions plain, 3 ncu per cell.
1. Clean real kernel is within 15 percent of the F422 real (0.479 and 0.098 ms): 70 percent. Faster than F422 (probes removed): 60 percent.
2. Stub over real 0.4 to 0.8 at both radii: 75 percent.
3. Callback cost 7 to 14 cycles per candidate at both radii: 70 percent.
4. Calibrated model ratio (kernel over prediction) inside a factor 2 at both radii: 75 percent. Within 25 percent of F422's 1.46 and 1.25: 55 percent.
5. Uncalibrated model ratio 2.0 to 4.0 at r 0.05 and 1.5 to 3.0 at r 0.025 (F416: 3.33, 2.22): 70 percent.
Scope: RTNN queries are the data points, so every ray hits; a miss ray workload is not part of this rerun (no change to the input).
