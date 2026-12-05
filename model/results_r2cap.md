# R2 without a round cap (rule 2.13) and the dump move (2026-12-05, triton, RTX 6000 Ada, GPU 1). DRY RUN, not blind.

Predictions: predictions_r2cap.md. Files: the new primary_measured and primary_scores files in model/blind/dry_run_u100000_v212 and dry_run_porto1m_v212.
Only the measure and score steps were rerun (the earlier calibration and prediction files). Both uncapped builds were first checked against the CPU: 0 wrong lists on both sets. No fault.

K 16, queries = points, GPU time of all optixLaunch kernels, medians of 3, ms.

| set | build | rounds used | all rounds | rounds beyond 15 | rounds 1 to 15 (difference) |
|---|---|---|---|---|---|
| 100,000 uniform | original | 5 | 5.46 | 0 | 5.46 |
| 100,000 uniform | register heap | 5 | 1.66 | 0 | 1.66 |
| Porto 1M | original | 21 | 440.2 | 379.3 | 60.9 |
| Porto 1M | register heap | 21 | 420.4 | 387.7 | 32.7 |

R2 (original over register heap): uniform 3.28 (dry run 3: 3.36). Porto **1.05** (dry run 3 with the cap: 1.96).

On Porto exactly one query is unfinished after round 15. Rounds 16 to 21 are 86 % (original) and 92 % (register heap) of the sums, so R2 on this input now mostly times one lane
working through up to 1,000,000 boxes (round 21), where the register heap does not help. Rounds 1 to 15 alone give 1.86 (a difference of medians, not a separate row).

Predictions: C1 HELD. C2 MISSED (379 and 388 ms; predicted 500 ms to 2 s and 400 ms to 2 s). C3 HELD. C4 HELD. D1 HELD (home 44,188 to 42,968 MB; 200 files compared equal).
Dumps: 1.3 GB now in local scratch (directory mode 700), outside git.
