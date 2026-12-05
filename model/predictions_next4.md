# Predictions: v3 primary and dry run, CLOVER table at RTNN's best setting, kNN rehost gate 1 (2026-12-04, triton, before any build or run of these)

## 1. v3 as the blind test's primary RTNN row (kNN mode), dry run again on the 100,000 point dry run set
- V1: the chain of tools completes.
- V2: v3 under predicts the K 50 kNN launch: measured / predicted 1.3 to 4. (A small launch with fixed costs v3 has no term for. Known data: not a test of v3.)
- V3: the old calibration row again clamps to a zero callback cost (d_S = -1.011), as in F555.

## 3. CLOVER table, RTNN at the fastest exact setting of F623 (9 cells tethys measured: uniform, Porto, Gowalla; K 5, 50, 128)
Clean build. Device scope: sort or partition + geometry + search, plus initial traversal, GAS sort and gather timers where printed, summed over batches. Exactness over every query.
- T1: the chosen setting is faster than partitioning and GAS sort off on Porto K 50, K 128, Gowalla K 50, K 128; on the two K 5 cells the gain is under 10 percent either way.
- T2: Porto K 128 with p1 s2 is 3 to 5 times faster.
- T3: no RTNN against hubs winner changes; hubs fastest or within 2 times stays 16 of 24.
- T4: with exact partitioning (-a 0) every query with K neighbors inside the radius is exact; with default approximate partitioning (p1 s2) at least 99.5 percent of them, not necessarily all.

## 4. kNN rehost gate 1: the same points offered
Our unchanged traversal loop with the distance threshold set to the largest float (boxes keep half width r), so every record it tests is stored. Reference: OptiX intersection calls, same tree. Second reference: the intersection calls of our own kNN program (its own process, tree and ray direction), per round.
Rounds as that program runs them: r doubles, a query leaves when it has been offered 16 points. Uniform 262,144 (r0 = 0.0125) and Porto 1M with its first 65,536 points as queries (r0 = 4.29e-6, 11 rounds).
- K1: in every round, every query: our multiset of tested points equals the intersection calls on the same tree.
- K2: and equals the kNN program's calls.
- K3: no point is offered twice to a query.
- K4: the active set of every round equals the program's.
- K5: points offered per query are 1.0 to 1.2 times the points whose box holds it.
