# DRY RUN: PRIMARY (calibrated v1-S) predictions for porto1m_v214, 20261205T165546, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data porto1m.csv (1000000 points, sha256 prefix c164ee6d3425), SM 142, clock 2.5e9, calibration file model/blind/dry_run_porto1m_v214/calibration_20261205T165353.json (commit 23e7af9), rule hash 5028330402ed.

- RTNN K 50: primary 2.73967 ms (d_S 7.59061, radius 0.00527148912); secondary uncalibrated 1.26306 ms
- TrueKNN k 16: primary 73.9647 ms over 20 rounds
- Arkade: primary 243.901 ms (A 243.901, B 138.98), radius 0.0078125
- Relative R1 (Arkade pinned over device kernel time): 1.00541; R2 (kNN register heap over original): 3.57; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.00475}
