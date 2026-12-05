# Blind tools, dry run 3 under rule revisions 2.11 and 2.12 (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1). DRY RUN: both sets were measured before; not a blind result.

Predictions: predictions_blind_dryrun3.md. Files: model/blind/dry_run_u100000_v212, dry_run_porto1m_v212. Queries = points. RTNN and Arkade K 50, TrueKNN and kNN K 16.
**Preflight passed and all ten steps completed on both sets.** No fault.

Times in ms (relative rows are ratios). Ratio = measured / predicted.

| row | uniform 100,000: predicted | measured | ratio | Porto 1,000,000: predicted | measured | ratio |
|---|---|---|---|---|---|---|
| RTNN v3 (primary), kNN mode | 0.924 | 1.300 | 1.41 | 873.9 | 807.9 | 0.92 |
| RTNN v2, kNN mode | 0.398 | 1.300 | 3.27 | 462.0 | 807.9 | 1.75 |
| RTNN v1 uncalibrated, radius mode | 0.172 | 0.502 | 2.9 | 1.263 | 16.1 to 16.4 | 13 |
| RTNN v1-S calibrated, radius mode | 0.221 | 0.502 | 2.27 | 2.736 | 16.4 | 6.0 |
| TrueKNN | 1.457 | 2.930 | 2.01 | 74.5 | 60.8 | 0.82 |
| Arkade | 0.301 | 0.804 | 2.67 | 244.2 | 560.6 | 2.30 |
| R1 pinned over device | 5.39 | 3.66 | 0.68 | 1.005 | 0.999 | 0.99 |
| R2 register heap speedup | 3.57 | 3.36 | 0.94 | 3.57 | 1.96 | 0.55 |
| R3 unsorted over sorted | 1.29 | 1.46 | 1.13 | 1.005 | 2.14 | 2.13 |

- v1-S is now a valid row on both (d_S 1.69 uniform, 7.57 Porto). Before, it clamped on both.
- Porto kNN mode RTNN: all 3 kept runs were below the full clock (12 attempts); radius mode 1 of 3. Flagged, not dropped. The uniform set had 2 flagged kNN mode runs.
- Primary radius on Porto now equals the CPU tools' radius, so the primary measure step ran.
- Preflight took 20 s on Porto. The whole Porto chain took about 45 minutes, most of it the CPU primary prediction step (R3 replay).

## Seen, not fixed (rule matters)
- **R2 on Porto with queries = points: the kNN programs stop at 15 rounds and one query needs a larger radius than round 15 reaches** (CPU check: its 16th neighbor is beyond 0.125). R2 therefore times a search that leaves 1 query unfinished.
- TrueKNN on Porto: the replay predicted 20 rounds, the program ran 16. The cause was not looked at.
- The pull before push was not exercised by the chain (no one else pushed). Checked separately in a throwaway repository with origin ahead.

## Predictions
E1 HELD. E2 HELD (within 2 percent). E3 HELD. E4 HELD (v3 ratio 0.92). E5 HELD (3.36 and 1.96).
T1 HELD. T2 HELD (a bad line is refused before any GPU work). T3 HELD (separate check).
