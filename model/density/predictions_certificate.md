# Completeness certificate and fallback for density aware boxes: predictions (2026-12-04, tethys, committed before any count)

Setup as predictions_density_boxes.md (box half side R_p = c x d_K(p), 5,000 queries seed 11, brute force), Porto and Gowalla, K 5, 50, 128, c 1, 1.5, 2, 3. D = Euclidean distance to the K th nearest candidate found in round 1 (no certificate if fewer than K).
Certificates:
- A, found neighbours only: D <= smallest R_p over the K found. NOT sound (a missed row is never seen); its false passes are counted.
- B, ideal neighbourhood: D <= smallest R_p over ALL rows within D of q. Sound: then every such row's box holds q. A query cannot get this minimum for free; B bounds what any implementation of this rule can pass.
- C, grid: the same minimum taken over the at most 8 cells of a power of two grid (side at least 2 D) that cover the cube of half side D. Sound, looser than B, 8 lookups.
Fallback round for every query without a certificate: all rows within box half side D of q (per query radius, the cheapest possible), or, with fewer than K found, one radius r99. Second form: one shared radius r99 for all fallbacks (resolved only if D <= r99).
Total candidates per query = round 1 + fallback.
Pass rule: some (set, K, c) with certificate C or B has mean total candidates under 10 x K ... median is not meaningful for a sum over rounds, so both mean and median are reported and the rule uses the MEAN.

Predictions:
- Q1: A has false passes: at c 1 and 1.5 more than 5 percent of the queries it passes are incomplete, on both sets.
- Q2: B passes under 30 percent of queries at every setting with c <= 2 on both sets, because some row nearby always has a much smaller radius.
- Q3: C passes no more than B everywhere, under 20 percent at c <= 2.
- Q4: B and C have zero false passes (a correctness check of the code, not a prediction about data).
- Q5: mean total candidates with the shared r99 fallback are at least half of the single radius baseline's mean wherever the fallback rate exceeds 50 percent.
- Q6: no setting passes the rule.
