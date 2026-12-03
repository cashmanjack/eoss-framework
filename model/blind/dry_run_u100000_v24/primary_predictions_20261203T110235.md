# DRY RUN: PRIMARY (calibrated v1-S) predictions for u100000_v24, 20261203T110235, before any full run

**DRY RUN: the dataset was measured before. Tests the tools and procedures, not the model. Not a blind result.**

Data u100000_space.txt (100000 points, sha256 prefix 975d87d3548e), SM 128, clock 2.5e9, calibration file model/blind/dry_run_u100000_v24/calibration_20261203T110119.json (commit 18d0b01), rule hash e9a55078325a.

- RTNN K 50: primary 0.376633 ms (d_S 5.79008, radius 0.0640415525); secondary uncalibrated 0.191255 ms
- TrueKNN k 16: primary 1.53555 ms over 5 rounds
- Arkade: primary 0.290783 ms (A 0.290783, B 0.135551), radius 0.0170893
- Relative R1 (Arkade pinned over device kernel time): 5.53947; R2 (kNN register heap over original): 4.02; R3 (RTNN unsorted over sorted kernel time) by K: {'50': 1.29406}
