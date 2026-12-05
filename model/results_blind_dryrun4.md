# Blind tools, dry run 4 after rule revision 2.14 (2026-12-05, triton, RTX 6000 Ada, GPU 1; F586). DRY RUN: the set was measured before; not a blind result.

Porto 1M points, queries = points, RTNN and Arkade K 50, TrueKNN and kNN K 16. Files: model/blind/dry_run_porto1m_v214. Predictions of this run: predictions_tpc_triton.md, task 3.
Preflight passed and **all ten steps completed**. Ratio = measured / predicted. Times in ms; relative rows are ratios.

| row | predicted | measured | ratio | inside 2x |
|---|---|---|---|---|
| RTNN v3 (primary), kNN mode | 873.9 | 809.4 | 0.93 | yes |
| RTNN v2, kNN mode | 462.0 | 809.4 | 1.75 | yes |
| RTNN v1 uncalibrated, radius mode | 1.263 | 16.14 | 12.8 | no |
| RTNN v1-S calibrated, radius mode | 2.740 | 16.14 | 5.89 | no |
| TrueKNN | 73.96 | 73.93 | 1.00 | yes |
| Arkade | 243.9 | 560.8 | 2.30 | no |
| R1 Arkade pinned over device | 1.005 | 0.999 | 0.99 | yes |
| R2 register heap speedup | 3.57 | 1.05 | 0.29 | no |
| R3 RTNN unsorted over sorted | 1.005 | 2.18 | 2.17 | no |

- TrueKNN: 20 rounds in every run, 20 predicted (dry run 3 dropped four of them in the tool). Calibration 841 cycles per box hit.
- R2: 21 rounds; rounds beyond 15 are 379 of 440 ms (original) and 386 of 419 ms (register heap): the one outlier query (RULE.md note of 2026-12-05).
- Runs below full clock, kept and flagged: all 3 kNN mode RTNN runs, 1 radius mode, 1 in R1.
- The chain took 48 minutes, 39 of them the CPU primary prediction step.
- Predictions D1 to D6 all held.
