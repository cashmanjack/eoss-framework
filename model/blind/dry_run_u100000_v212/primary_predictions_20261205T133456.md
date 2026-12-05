# DRY RUN: PRIMARY (calibrated v1-S) predictions for u100000_v212, 20261205T133456, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data u100000_space.txt (100000 points, sha256 prefix 975d87d3548e), SM 142, clock 2.5e9, calibration file model/blind/dry_run_u100000_v212/calibration_20261205T133322.json (commit e8ab451), rule hash d39cd63d0ea5.

- RTNN K 50: primary 0.221183 ms (d_S 1.69038, radius 0.0640415541); secondary uncalibrated 0.172399 ms
- TrueKNN k 16: primary 1.45669 ms over 5 rounds
- Arkade: primary 0.300579 ms (A 0.300579, B 0.135551), radius 0.017089
- Relative R1 (Arkade pinned over device kernel time): 5.39153; R2 (kNN register heap over original): 3.57; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.29466}
