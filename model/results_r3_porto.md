# R3 on Porto 1M: bug or limit (2026-12-05, triton; CPU only; post hoc on existing dumps)

Dumps: dry_run_porto1m_v214 (K 50, radius mode, queries = points, sorted and unsorted `-qs 0 -ps 0`), 1,000,000 queries each, on local scratch (private). Kernel times from the same dry run: RTX 6000 Ada, GPU 1, driver 580.196.11, sorted 15.51 ms, unsorted 33.80 ms (medians of 3, full clock), ratio 2.18. Predicted 1.005.

## What the form computed
cycles per query = 114.09 + 5.52 q + 1.43 miss (constants frozen, F127), q = primitives tested per query in the replay, miss = node reuse miss term.

| replay | order | q | nodes | leaf slots | miss | cycles per query |
|---|---|---|---|---|---|---|
| no cap (as predicted) | sorted | 30,226 | 484 | 4,942 | 1,756 | 169,471 |
| no cap | unsorted | 30,226 | 484 | 4,942 | 2,319 | 170,276 |
| cap at K 50 sphere hits | sorted | 1,059 | 13.0 | 50.8 | 1.9 | 5,965 |
| cap at K 50 | unsorted | 1,059 | 13.0 | 50.8 | 8.9 | 5,975 |

R3: no cap 1.005, cap 1.0017, measured 2.18.

## Findings
1. Bug (prediction): no cap. The real program ends a ray at K sphere hits (F116, FROZEN.md); the primary prediction (v1-S) uses it (q 69); the R3 replay did not. Absolute check from the measurement alone: 15.51 ms x 2.5 GHz x 142 / 1e6 = about 5,500 SM cycles per query; uncapped form 169,471 (31 times too high), capped 5,965 (1.08 times). Predicted X1 held; X2 held (13 nodes); my q range (60 to 1,000) missed narrowly (1,059).
2. Not the cause of 2.18: with the bug fixed the ratio is 1.0017. X3 (1.1 to 2.5) MISSED; X5 (rest is a limit of the form) held.
3. Limit: the form's order term is the BVH node reuse miss, which is 2 to 9 cycles of 6,000 here. The unsorted run costs about 6,500 more cycles per query. Not in the form: the memory placement of the candidate points (about 1,000 tested per query). Proxy, not a model: of the 1,060 nearest points per query (3,000 random queries, 128 byte lines, 12 byte points) 366 distinct lines sorted, 583 unsorted (16 byte points: 433, 601). Cross query line sharing inside a warp not measured.
4. Control, 100,000 uniform points, K 50 (dry_run_u100000_v210 dumps): uncapped reproduces the recorded 1.2947 exactly (pipeline check); capped 1.2720 (X4 held, within 2 percent). Measured there 1.44.
5. Tool: KCAP environment variable in model/replay/replay_aabb.cpp and reuse_aabb.cpp (off by default; output with it off byte identical to the old binary on 20,000 rays), blind_primary.reorder_features passes KCAP = K. Old binaries kept as ~/thirdparty/blind/rp/*.nocap.
6. Not done: a candidate point term for the form. That would be fitted to this very result; it needs data that is not this dry run (a revision before blind data would be tuning).
