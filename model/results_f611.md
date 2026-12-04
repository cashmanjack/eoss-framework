# Results: F611 fix and blind dry run (2026-12-04, triton, GPU 1). Prediction model/predictions_f611.md
`model/priorworks/results_blind_cal.md` restored from 83522fe~1 (hash equals the one in FROZEN.md); the F517 version kept as `results_blind_cal_f517.md`; restore recorded in FROZEN.md. No other frozen file changed. 8 v1 and 6 v2 hashes verify.
One tool change outside the frozen set: `ttu/bench/Base_1/base_common.py` now uses the system OptiX library when it matches the driver (it hard coded tethys' extracted copy).

## Dry run u100000_v26 (model/blind/dry_run_u100000_v26; DRY RUN, not blind)
The whole chain completed (v2 and density predictions, calibration, predictions, both measure steps, both scores), each step committed and pushed first. K 50, RTX 6000 Ada (v24 was a 4090).
Primary: RTNN 2.04, TrueKNN 2.00, Arkade 2.60 (measured over predicted); relative rows 0.67, 1.09, 0.84.

## Two things to look at before a real blind run
1. Not all timed runs reached the "full clock" test (at least 2,400 MHz) on triton; the flag in the score files is False.
2. `blind_measure.py` times RTNN with `-sm knn`, while RULE.md revision 2.2 says the v1 RTNN rows (primary and secondary) are radius mode. Its score (secondary prediction 0.17 ms against 1.30 ms, ratio 7.5) therefore compares different launches; v2 (0.398 ms) is the model meant for that file. Not changed.
