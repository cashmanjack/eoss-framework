# v3 primary, F422 marked, the CLOVER table at RTNN's best setting, kNN rehost gate 1 (2026-12-04, triton, RTX 6000 Ada, GPU 1)

Predictions: predictions_next4.md (committed first). Raw (private): local scratch raw/clean and raw/knn1.

## 1. Blind test: v3 is the primary RTNN row (FROZEN.md revision, RULE.md 2.8)
No model file, constant or hash changed. New tool blind_predict_v3.py (frozen counts and code; builds RTNN's tree with nothing timed); both measure steps refuse without v3 predictions. TrueKNN and Arkade rows are unchanged, since v3 does not predict them. The old calibration row is secondary, with the written expectation (F555): d_S = -1.011, so it equals uncalibrated v1 with its per candidate cost lowered by that constant (a constant per candidate, not a constant number of milliseconds).

Dry run u100000_v29 completed (not blind; K 50): v3 0.924 ms against 1.310 measured, ratio 1.42; v2 ratio 3.29; v1 uncalibrated 2.93; calibration row 3.53 (it clamped as written).

## 2. F422
F422 (the finding, results_5090_batch7.md section 3 and the cross chip table rows) is marked as probe build results. F424 is for tethys to rerun on the 4090.

## 3. CLOVER table with RTNN at its best setting (the 9 cells F623 measured: uniform, Porto, Gowalla)
Clean builds. Scope: the table's (sort or partition + geometry + search) plus the initial traversal, GAS sort and gather timers where printed. 3 runs, medians. Every query's list checked. The other 15 cells keep the table setting: F623 did not measure them.

| cell | hubs | RTNN, table (p0 s0) | p0 s0 today | best strictly exact setting | ms | fastest measured with a few wrong lists | ms | wrong lists | RTNN best exact / hubs |
|---|---|---|---|---|---|---|---|---|---|
| Porto 1M K 5 | 93.0 | 85.5 | 86.0 | p1s2a0 | 68.3 | - | - | - | 0.73 |
| Porto 1M K 50 | 95.9 | 827.2 | 837.8 | p0s2 | 732.7 | - | - | - | 7.64 |
| Porto 1M K 128 | 116.5 | 3957.0 | 4062.5 | p0s2 | 3687.5 | p1s2 | 1339.9 | 23 | 31.65 |
| uniform 1M K 5 | 89.6 | 37.5 | 38.4 | p0s0 | 38.4 | - | - | - | 0.43 |
| uniform 1M K 50 | 105.8 | 46.3 | 45.4 | p0s0 | 45.4 | - | - | - | 0.43 |
| uniform 1M K 128 | 129.8 | 79.0 | 76.6 | p0s0 | 76.6 | - | - | - | 0.59 |
| Gowalla K 5 | 104.7 | 151.5 | 153.3 | p1s2a0 | 132.7 | - | - | - | 1.27 |
| Gowalla K 50 | 112.0 | 324.7 | 322.8 | p0s2 | 316.7 | p1s2 | 277.2 | 260 | 2.83 |
| Gowalla K 128 | 135.1 | 843.4 | 867.4 | p0s2 | 839.5 | p1s2 | 621.0 | 276 | 6.21 |

old column: hubs fastest or within 2x 16 of 24; RTNN faster than hubs on 11; RTNN against hubs flips none; fastest label changes none
best strictly exact (today's ratio applied to the table value): hubs fastest or within 2x 16 of 24; RTNN faster than hubs on 11; RTNN against hubs flips none; fastest label changes none
same, measured ms of today: hubs fastest or within 2x 16 of 24; RTNN faster than hubs on 11; RTNN against hubs flips none; fastest label changes none
allowing a few wrong lists, measured ms: hubs fastest or within 2x 16 of 24; RTNN faster than hubs on 11; RTNN against hubs flips none; fastest label changes none

- **No flip. hubs stays fastest or within 2 times in 16 of 24,** with the best strictly exact setting or allowing a few wrong lists.
- **F623's partitioned choices are not fully exact.** Every query checked: Porto K 128 p1 s2 has 23 wrong lists of 989,062, Gowalla K 50 and 128 have 260 and 276 of about 1.28 million; with exact partitioning (-a 0) still 10, 215 and 213. F623 checked a sample of about 5,000, which does not show rates of 0.02 percent or less. Cause not examined. For those three cells the best strictly exact setting is GAS sort without partitioning (p0 s2), run as a follow up chosen after seeing the errors.
- Best exact setting gains over the table's: 21 percent on Porto K 5, 13 percent on Porto K 50 and Gowalla K 5, 9 percent or less on the others.
- Not covered: F517 had partitioned Glove 3D K 50 and 128 and bunny much faster than the table setting; their exactness was only sampled. hubs stays fastest on those cells either way.

## 4. kNN rehost, gate 1: are the same points offered?
Our unchanged loop with the distance threshold at the largest float stores every record it tests; no new traversal code (host switches only). Rounds, radii and active sets as the program runs them: uniform 262,144 (3 rounds), Porto 1M with 65,536 queries (11 rounds). Both builds (one and four candidates per iteration). The program is our growing radius kNN with fresh heaps, in a copy that only records its intersection calls.

**First attempt (our ray along +z, as in all our radius searches): FAILED.**
- Against the OptiX reference on the same tree: equal on every query and round except ONE of 262,144 (uniform round 1), where our loop was handed one extra point. A session trace shows the unit itself returns it as a separate answer of one record, from a leaf slot whose box does not contain the query (outside by 0.28 of a grid cell along z). OptiX's first six calls match our first six answers; it has no seventh. Reproducible. Cause not known.
- Against the kNN program: thousands of queries differ (uniform round 1: 11,940), only in points outside the query's own box. Giving our host the program's tree build flags changed nothing.

**Second attempt (follow up, chosen after the failure): our ray and reference along +x, the program's direction. PASSED.**
| input | rounds | query rounds | queries differing: our loop, same tree OptiX, the kNN program | points offered twice | active sets |
|---|---|---|---|---|---|
| uniform 262,144 | 3 | 525,751 | 0 | 0 | equal in every round |
| Porto, 65,536 queries | 11 | 147,018 | 0 | 0 | equal in every round |

Points offered are 1.03 to 1.11 times the points whose box holds the query (at most 4,096 stored per query; none cut).

- **What offered points depend on includes the ray direction,** although the ray has no length: leaf slots the query sits just outside of are accepted or not depending on it. The rehost must fire the program's ray (+x).
- The +z anomaly (our loop accepting what OptiX did not) did not appear in the +x runs. It is not explained, so it can not be ruled out on other inputs. Gate 1 must be rerun on every new input before its results are trusted.
- Nothing was timed and no heap was built.

## Predictions scored
- V1 HELD. V2 v3 ratio 1.3 to 4: HELD (1.42). V3 calibration row clamps: HELD.
- T1 chosen setting faster on the four larger cells: HELD; K 5 gains under 10 percent: MISSED (21 and 13). T2 Porto K 128 p1 s2 3 to 5 times: HELD (3.0). T3 no flip, 16 of 24: HELD. T4 -a 0 exact on all: MISSED; default at least 99.5 percent: HELD.
- K1 same points as OptiX on the same tree: MISSED as first run (1 query), held at +x. K2 as the program: MISSED at +z, held at +x. K3 no point twice: HELD. K4 active sets: HELD at +x (the +z run differed in the done decision for some queries). K5 1.0 to 1.2: HELD.
