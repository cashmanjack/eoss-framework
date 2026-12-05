# Why the RTNN radius stub was about 6 times slower than the real build (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1; OptiX only)

Predictions: predictions_blind211.md. Script: ttu/bench/Stub_1/run.py. CP-RTNN sample (50,000 queries, seed 11), K 50, "time search compute", median of 3.

**Cause.** The real radius program ends a ray at its K th neighbor. The stub returns before it counts, so its rays never end and it is called for every point in the box.

| input | box points per query (mean) | called by the real build (estimate) | real ms | stub ms | no termination build ms |
|---|---|---|---|---|---|
| Porto, 1,000,000 points, r 0.00527149 | 30,427 | 62 | 7.05 | 65.31 | 105.36 |
| uniform, 100,000 points, r 0.0640416 | 192 | 92 | 0.346 | 0.359 | 0.437 |

**Fix (RULE.md revision 2.12).** Calibration now compares a build of the real program with only the termination removed against the stub; both visit every box point; the cost is divided by the box count.
Cost per box point: Porto 8.5 cycles, uniform 2.6. Full runs still time the unchanged clean build.

**Limits.** At most K points per query write a result, so on dense data the average is below the cost of a call in the real program. The reference constant was not remeasured with the new pair.
Few of these short runs met the full clock threshold.

**Predictions.** S1 MISSED (stub over no termination 0.62 on Porto, predicted 0.7 to 1.0). S2 MISSED (15 times the real build, predicted 4 to 10). S3 HELD (8.5). S4 HELD (positive).
