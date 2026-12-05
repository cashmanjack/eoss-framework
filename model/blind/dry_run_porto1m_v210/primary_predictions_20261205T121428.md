# DRY RUN: PRIMARY (calibrated v1-S) predictions for porto1m_v210, 20261205T121428, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data porto1m.csv (1000000 points, sha256 prefix c164ee6d3425), SM 142, clock 2.5e9, calibration file model/blind/dry_run_porto1m_v210/calibration_20261205T121252.json (commit e317ad4), rule hash 44d713046ae1.

- RTNN K 50: primary 1.06656 ms (d_S -1.01102, radius 0.00527082785); secondary uncalibrated 1.26328 ms
- TrueKNN k 16: primary 2373.91 ms over 20 rounds
- Arkade: primary 301.083 ms (A 301.083, B 163.193), radius 0.009216
- Relative R1 (Arkade pinned over device kernel time): 1.00438; R2 (kNN register heap over original): 3.57; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.00653}
