# Predictions: why R3 on Porto 1M missed (2026-12-05, triton, RTX 6000 Ada; written before any replay was changed or rerun). CPU only, no GPU.

Facts read from files first (no run): R3 predicted 1.005, measured 2.18 (kernel 15.51 ms sorted, 33.80 ms unsorted, K 50, radius mode, Porto 1M, queries = points, RTX 6000 Ada). The R3 features come from model/replay (replay_aabb, reuse_aabb), which never ends a ray: it counts the primitives of every entered leaf slot of the full radius search. The program ends a ray after K sphere hits (F116), and the primary prediction (v1-S) already uses that (q 69). The R3 form q was 30,226 per query, the miss term 1.4 to 2.3 thousand cycles of 170,000, so the ratio was about 1 by construction.

Hypothesis H: this is a bug of the prediction (features computed without K termination), not a model limit. Test: add an optional K cap to the two replay tools (env KCAP, default off, so every old result is byte identical), end a ray after K sphere hits in traversal order, recompute the R3 features on the SAME existing dumps (dry_run_porto1m_v214, sorted and unsorted), constants frozen. Post hoc: the measured 2.18 is already known, so this is a diagnosis, not a test of the rule. A rule revision would be justified by F116, not by the number.

- X1: absolute check: 15.51 ms x 2.5 GHz x 142 SMs / 1M queries is about 5,500 SM cycles per query; the untruncated form (169,471) is over 20 times too high. Truncated q (mean primitives tested per query) is 60 to 1,000. (80 percent)
- X2: truncated nodes per query fall from 484 to under 100. (80 percent)
- X3: the truncated R3 is 1.1 to 2.5 on Porto. (60 percent). Inside 2x of 2.18 (at least 1.09): 70 percent. Close to 2.18 (1.9 to 2.4): 25 percent.
- X4: the truncated form on the u100000 dumps (dry_run_u100000_v210) stays within 10 percent of the untruncated 1.29 (the sphere holds few more than K points there). (65 percent)
- X5: if the truncated Porto R3 stays under 1.3, the cause is not (only) the missing cap: the form has no term for where the candidate points sit in memory (unsorted points, -ps 0), and I say so and leave the rule. (This is the alternative; X3 and X5 are exclusive.)
