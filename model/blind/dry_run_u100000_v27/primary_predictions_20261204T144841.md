# DRY RUN: PRIMARY (calibrated v1-S) predictions for u100000_v27, 20261204T144841, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data u100000_space.txt (100000 points, sha256 prefix 975d87d3548e), SM 142, clock 2.5e9, calibration file model/blind/dry_run_u100000_v27/calibration_20261204T144725.json (commit 286502a), rule hash ac640b25b5d1.

- RTNN K 50: primary 0.340715 ms (d_S 5.83219, radius 0.0640415525); secondary uncalibrated 0.172399 ms
- TrueKNN k 16: primary 1.45717 ms over 5 rounds
- Arkade: primary 0.302321 ms (A 0.302321, B 0.135551), radius 0.0170893
- Relative R1 (Arkade pinned over device kernel time): 5.36622; R2 (kNN register heap over original): 4.02; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.29466}
