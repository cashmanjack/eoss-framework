# Predictions for F633 and F635, written before the runs; first published 2026-12-05

# Task 2 predictions (2026-12-05, tethys; written before any run)
Setup: TrueKNN port, ray direction +x, +y, +z, random per query; +x repeated. 1M uniform and 1M Porto, K 5 and 50 (the K of F630), start radius 0.004 uniform.
Note: the port's own direction is +z, not +x.
- T1: +x repeated gives identical lists (distances). (90 percent)
- T2: every other direction differs from +x for some queries in every cell, by sorted distances. (90 percent)
- T3: uniform: differing queries are between 50 and 5,000 per million in every cell. (60 percent)
- T4: not equal to F630's fixed radius numbers (236 to 991); within a factor 3 of them on uniform. (50 percent)
- T5: Porto differs more than uniform. (65 percent)
- T6: on Porto there are also index only differences (equal distances, duplicates) beyond the distance differences. (80 percent)
Sat Dec  5 12:00:57 AM EST 2026

# exactness by direction (written 2026-12-05 09:55:57, before any run of this task)
Four F633 builds (+x, +y, +z the port's own, random per query), 1M uniform and 1M Porto, K 5 and 50, against a CPU exact kNN (self excluded by index, distances of float32 coordinates).
A list is right if its sorted true distances equal the exact ones (ties agnostic, relative tolerance 1e-6) and it has K distinct non self indices.
- E1: every direction has some wrong lists in all four cells. (75 percent)
- E2: no direction is exact in every cell. (92 percent)
- E3: uniform K 5: wrong lists above 5,000 per million in every direction. (60 percent)
- E4: no direction has the fewest wrong lists in all four cells. (60 percent)
- E5: wrong lists are fewer than 5 percent in every cell and direction. (55 percent)
