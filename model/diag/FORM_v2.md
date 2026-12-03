# Proposed model v2 for the RTNN knn search launch (2026-12-03; a proposal, model v1 stays frozen and unchanged)

T(launch) = max(T_thr, T_chain) + T_buf
- T_thr = (110 + 4.9 q_mean) N / (SM x CLK), SM = 142, CLK = 2.5e9, as v1.
- q = 1.10 C + 1 per query. No early stop term: RTNN's knn intersection program never reports a hit, so a ray visits every candidate. (The v1 rule Ce = K (C + 1) / (S + 1) holds for radius mode only.)
- C and N are of the points the program actually built: replay the program's own parsed points (here, a dump or the program's reader), never the file as we would read it.
- T_chain = largest q x 575 / CLK, as v1. It binds in none of the 24 cells.
- T_buf = 3.7 microseconds per MB of the N x K x 4 byte output buffer (F220; this host time is inside "time search compute"). Added after seeing the errors.
No constant is fitted on these 24 cells. The structure was chosen after seeing them, so nothing here is blind.

## Expected error (24 cells, results_diag_misses.md, per cell table there)
| | mean abs ln error | typical factor | within 2x | mean abs error ms | r (ln) | r (linear) |
|---|---|---|---|---|---|---|
| v1 frozen | 4.16 | 64 | 0 of 24 | 999 | 0.579 | 0.196 |
| v2 | 0.63 | 1.9 | 15 of 24 | 284 | 0.982 | 0.947 |
Without T_buf: 0.70, 15 of 24, r (ln) 0.979. With one cost per candidate fitted leave one dataset out: 0.57 (with T_buf), 16 of 24, but 794 ms.

## Where it still misses
Predicted over measured falls as K rises on 3DRoad, uniform, bunny and dragon (down to 0.21 at K 128): the cost of one candidate grows with K, as a K entry list kept in the intersection program would (insertTopKQ rescans K entries on a replacement). Not modelled and not tested.
The occupancy form (callbacks x 32 in place of candidates) had the lowest leave one dataset out error (0.48, 18 of 24) but needs a recorder count, and its gain (0.11) is below the 0.15 rule set in advance.
