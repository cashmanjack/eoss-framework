# DRY RUN: PRIMARY (calibrated v1-S) predictions for u100000_v210, 20261205T120821, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data u100000_space.txt (100000 points, sha256 prefix 975d87d3548e), SM 142, clock 2.5e9, calibration file model/blind/dry_run_u100000_v210/calibration_20261205T120706.json (commit 661dde2), rule hash 44d713046ae1.

- RTNN K 50: primary 0.143221 ms (d_S -1.01102, radius 0.0640415525); secondary uncalibrated 0.172399 ms
- TrueKNN k 16: primary 1.45695 ms over 5 rounds
- Arkade: primary 0.303667 ms (A 0.303667, B 0.135551), radius 0.0170893
- Relative R1 (Arkade pinned over device kernel time): 5.34687; R2 (kNN register heap over original): 3.57; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.29466}
