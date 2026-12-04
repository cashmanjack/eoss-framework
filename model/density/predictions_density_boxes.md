# Density aware boxes, CPU only: predictions (2026-12-04, tethys, committed before any count)

Sets: Porto 1M, Gowalla, Glove 3D, the comma files of F516 (rebuilt from the public sources, hash checked), every row (the 10,000 appended query rows included).
d_K(p) = distance from p to its K th nearest OTHER row (by index; coincident rows count). Box of point p: half side c x d_K(p). Candidate of query q: a row p != q whose box holds q (L infinity), which is what an intersection program would be called for.
Queries: 5,000 rows, seed 11. A query is COMPLETE if at least K of its candidates lie within d_K(q) (1 + 1e-6): its true K nearest are all among the candidates, ties allowed.
A FALLBACK round that the program can see: fewer than K candidates. An incomplete query with K or more candidates cannot tell that it is incomplete.
Baseline: one radius for all, r99 of the K (99 percent of sampled queries have K other rows inside), box candidates counted the same way.
Pass rule (the kill rule): some (set, K, c) has MEDIAN candidates under 10 x K and at least 99 percent of queries complete. The 99th percentile is reported beside it.

Predictions:
- P1: baseline median candidates at K 50 are 100 to 700 times K on all three sets.
- P2: variable radius cuts the median by at least 10 times against the baseline on all three at K 50, for c up to 2.
- P3: median candidates at c = 1 are 1 to 4 x K; at c = 2 are 4 to 20 x K.
- P4: complete fraction at c = 1 is below 60 percent on every set and K; at c = 2 below 99 percent on at least two of the three sets at every K.
- P5: p99 candidates are at least 3 times the median.
- P6 (kill rule): no setting on Glove 3D passes. I expect at most a few settings to pass anywhere, if any (Porto, which is planar, at c = 2, is the likeliest).
