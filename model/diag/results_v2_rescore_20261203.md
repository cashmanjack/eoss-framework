# v2 and v1 rescored with the corrected times (2026-12-03, F516)

Measured: model/diag/measured_comma_20261203.json (nine cells, triton). The other 15 cells as before. v2 is unchanged. Its nine values for the corrected cells were committed before those runs (model/priorworks/predictions_rtnn_comma.md), so those nine are blind; the other 15 are not.

| model | cells | mean abs ln error | within 2x | r (ln) | mean abs error ms |
|---|---|---|---|---|---|
| v2 | all 24 | 0.74 (was 0.63) | 13 (was 15) | 0.986 | 211 |
| v2 | 9 corrected, blind | 0.60 | 6 of 9 | 0.988 | 254 |
| v2 | 15 others | 0.83 | 7 | 0.984 | 186 |
| v2a (no output buffer term) | all 24 | 0.85 (was 0.70) | 12 (was 15) | | |
| v1 frozen | all 24 | 3.31 (was 4.16) | 1 (was 0) | 0.571 | 380 |

v2 under predicts every cell (predicted over measured 0.21 to 0.95). On the blind nine, measured over v2 is 1.05 to 3.11 and grows with K in Glove 3D and Manuscript, the same K trend as the other cells.

The recorder counts, slow warp, occupancy and leave one dataset out rows of results_diag_misses.md for the three files describe the (x, 0, 0) data that was run, with its times. They are consistent with each other and say nothing about the real datasets. The candidates per query used here for the corrected cells are the CPU replay of the 3D data; no recorder run has checked them.
