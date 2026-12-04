# Model v3 CANDIDATE, POST HOC, NOT FROZEN: form and predictions (2026-12-04, committed before it is computed)

Chosen with all 24 measured times already known. Not blind. v1 and v2 stay frozen.

Form, per cell (triton, SM 142, 2.5 GHz): T = max(T_thr, T_chain) + T_buf (T_buf as v2).
- q = 1.10 C + 1 (v2's candidates per query, mean over queries).
- nodes per query n = ceil(log8 N) + q / b. NOT measured: no node counts exist for these cells. b = 6 candidates per node is an assumption; b = 3 and 12 are reported beside it.
- T_thr = N (n x c_node + q x (a0 + a1 K)) / (SM x CLK). c_node measured: 0.56 (identical rays, F530, F614) or 5.5 (independent random rays, F538, F614); both variants reported. RTNN's sorted queries lie between.
- T_chain = largest query's n x 301 / CLK (measured L2 latency per node, one warp). The largest q is taken from v2's chain term. L1 (40) and DRAM (636) are reported as sensitivity.
- a0, a1 >= 0 are the ONLY fitted constants: least mean absolute ln error on the 24 cells; also leave one dataset out (the honest column).

Predictions:
- R1: with c_node = 0.56 the node term is under 10 percent of T_thr in most cells.
- R2: a1 > 0; leave one dataset out mean abs ln error between 0.35 and 0.60 (v2: 0.74) with 15 to 20 of 24 within a factor 2 (v2: 13).
- R3: the gain is at K 128; at K 5 v3 is no better than v2.
- R4: mean absolute error in ms improves on v2's 211 by less than half.
- R5: the chain term binds in no cell.
