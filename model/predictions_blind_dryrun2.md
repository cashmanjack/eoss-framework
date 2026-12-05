# Blind tool dry run, whole chain (2026-12-05, triton, RTX 6000 Ada, GPU 1, written before any step runs). DRY RUN: both sets were measured before; nothing here is a blind result.

Sets: u100000 (100,000 uniform points, queries = points; last chain run: v29) and Porto 1M (1,000,000 points, queries = points), the one treated as if new. RTNN and Arkade K 50, TrueKNN and kNN K 16. Frozen rule and tools unchanged.
Steps in order: v3, v2, density, calibrate, v1 prediction, primary prediction, v1/v2/v3 measure, primary measure, score, primary score.
- D1: every step runs and writes its files for u100000.
- D2: every step runs and writes its files for Porto 1M. If one fails it is most likely in the TrueKNN or Arkade part of calibrate or measure.
- D3: u100000 CPU predictions (v2, v3, density) equal v29's; measured RTNN times within 10 percent of v29's.
- D4: R2 measured: u100000 2.5 to 4.0; Porto with queries = points 1.1 to 2.0 (3.57 predicted, so Porto misses).
- D5: v3 RTNN K 50 ratio on Porto inside 0.5 to 2.
