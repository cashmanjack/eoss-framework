# DRY RUN: PRIMARY (calibrated v1-S) predictions for porto1m_v212, 20261205T134213, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data porto1m.csv (1000000 points, sha256 prefix c164ee6d3425), SM 142, clock 2.5e9, calibration file model/blind/dry_run_porto1m_v212/calibration_20261205T134014.json (commit f2cd093), rule hash d39cd63d0ea5.

- RTNN K 50: primary 2.73574 ms (d_S 7.57041, radius 0.00527148912); secondary uncalibrated 1.26306 ms
- TrueKNN k 16: primary 74.4639 ms over 20 rounds
- Arkade: primary 244.232 ms (A 244.232, B 138.98), radius 0.0078125
- Relative R1 (Arkade pinned over device kernel time): 1.0054; R2 (kNN register heap over original): 3.57; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.00484}
