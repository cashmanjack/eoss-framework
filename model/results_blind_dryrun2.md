# Blind tools, whole chain dry run (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1). DRY RUN: both sets were measured before; not a blind result.

Predictions: predictions_blind_dryrun2.md. Rule and tools unchanged. Files: model/blind/dry_run_u100000_v210, dry_run_porto1m_v210. RTNN and Arkade K 50, TrueKNN and kNN K 16. OptiX and CPU only.

## u100000 (100,000 points, queries = points): all ten steps ran and wrote their files
The last push got a GitHub internal server error; pushed again by hand. CPU predictions (v3, v2, density, v1) equal v29's; calibration based predictions within 0.1 percent; measured RTNN, TrueKNN and Arkade within 2 percent.
| row (ms unless relative) | predicted | measured | ratio |
|---|---|---|---|
| RTNN v3 (primary), kNN mode | 0.924 | 1.299 | 1.41 |
| RTNN v2, kNN mode | 0.398 | 1.299 | 3.27 |
| RTNN v1 uncalibrated, radius mode | 0.172 | 0.499 | 2.89 |
| RTNN v1-S calibrated, radius mode | 0.143 | 0.499 | 3.48 |
| TrueKNN | 1.457 | 2.925 | 2.01 |
| Arkade | 0.304 | 0.787 | 2.59 |
| R1 pinned over device | 5.35 | 3.59 | 0.67 |
| R2 register heap speedup | 3.57 | 3.31 | 0.93 |
| R3 unsorted over sorted | 1.29 | 1.44 | 1.11 |

## Porto 1M (queries = points): eight of ten steps ran; two problems that would hurt a real blind test
1. **The primary measure step refuses, after calibration and predictions are already committed.** "v2 radius for K 50 differs (0.00527149 against 0.00527083)". Cause (checked on the CPU, digit for digit): `blind_primary.py` computes with the float64
   values of the text file; RULE.md says "points are float32 widened to float64", which the v1, v2 and v3 prediction tools do. With coordinates like longitude and latitude the radius differs by 1.25e-4 (limit 1e-5); on values in [0, 1] by 3e-8, so no earlier dry run saw it.
   On a real blind set this would use up the one allowed calibration. R2, TrueKNN, Arkade and the v1-S row were therefore not measured on Porto.
2. **The kNN mode RTNN rows (v3 primary and v2) were lost to the full clock rule.** All three runs stayed below 2,400 MHz in 4 attempts each (lowest 1,815 to 2,220 MHz, search about 800 ms; probably the power limit, not checked). The row is "missing". Radius mode: 1 run excluded.
Also:
3. The tools push without pulling: a push from the other machine between two steps stopped the chain (step 6). Its files were already committed; recovered by merge and push, and the remaining steps run with a merge before each.
4. CP-RTNN on Porto: the stub build took 60.8 ms against 10.4 ms for the real build, so the callback cost clamps to 0. My reading, not tested: the real program stops a ray after K neighbors and the stub does not, so on dense data the stub is not "traversal unchanged".
Steps that ran on Porto: v3, v2, density, calibrate, v1 prediction, primary prediction, v1/v2/v3 measure, score (v3 and v2 missing; v1 radius mode 1.26 predicted, 16.14 measured). Not run: primary measure (refused), primary score (needs it).

## Recommended before a real blind set (not done; rule and tools unchanged)
- One line in `blind_primary.py` load(): cast to float32, as the rule already says; new tool hash in RULE.md.
- Pull before push in `blind_common.commit`.
- Jack to decide what the clock rule should do when no run can reach full clock (item 2), and what to do about item 4. Both are rule matters.

## Predictions
D1 HELD (apart from the server error). D2 MISSED (a primary step failed, and not for the reason predicted). D3 HELD. D4: u100000 HELD, Porto not measured. D5: not scorable (row missing).
