# Predictions: R2 without a round cap (rule 2.13) and the dump move (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before the code and before any run)

CPU count first (not a prediction): Porto 1M, queries = points, K 16, r0 7.63e-6 needs 21 rounds; exactly 1 query is unfinished after round 15. Its radius 0.25 to 2 boxes hold 1 point, round 20 holds 852, round 21 all 1,000,000.
100,000 uniform points need 5 rounds.

- C1: Porto, both builds: 21 rounds, 21 optixLaunch kernels, 0 queries left.
- C2: Porto, GPU time of rounds 16 to 21: original 0.5 to 2 s, register heap 0.4 to 2 s, almost all in round 21 (one lane, 1,000,000 calls).
- C3: Porto R2 (original over register heap) falls from 1.96 to between 0.9 and 1.3: the one outlier query is then most of both sums.
- C4: 100,000 uniform: 5 rounds, nothing beyond 15, R2 3.2 to 3.5 (dry run 3.36).
- D1: moving the dumps lowers home use by about 1,300 MB (44,190 MB now), every copied file compares equal.
