# Results: OptiX only traversal speed, fast build against default build GAS (F687), 2026-12-07, tethys
Predictions: model/predictions_fastbuild_speed.md (committed first). RTX 4090, GPU 1 (idle by nvidia-smi before every process), OptiX 8.1, driver 580.178.04. Code ttu/bench/Occ_1 (oxtime.cu, oxtime_dev.cu, run_ox.py, ox_sum.py). OptiX only, no TTU code, so no stage 0 gate. Each process `timeout -k 2 30`, builds alternated, 3 processes per build per input, median of 30 launches per process (cudaEvent, no output fill), no fault, no hang. Raw per ray results and summary in /dev/shm/occ1/oxraw (also a 1 process smoke run, summary_20261207T160739.json). Event timer steps are about 0.001 ms, so differences under about 1 percent are noise.
Trees (compacted, F686): default = ALLOW_COMPACTION, fast = PREFER_FAST_BUILD + ALLOW_COMPACTION.

| input | launch | rays | default ms | fast ms | fast / default | hit rays |
|---|---|---|---|---|---|---|
| soup 100k triangles | miss tile | 1,024 | 0.0174 | 0.0174 | 1.00 | 0 |
| soup 100k | camera tile | 1,024 | 0.0236 | 0.0236 | 1.00 | 1 |
| soup 100k | camera | 1,016,064 | 0.1229 | 0.1311 | 1.067 | 174,085 |
| soup 100k | random | 1,017,856 | 0.4772 | 0.5837 | 1.223 | 128,107 |
| soup 1M triangles | miss tile | 1,024 | 0.0174 | 0.0174 | 1.00 | 0 |
| soup 1M | camera tile | 1,024 | 0.0246 | 0.0236 | 0.96 (noise) | 3 |
| soup 1M | camera | 1,016,064 | 0.2458 | 0.2540 | 1.033 | 326,858 |
| soup 1M | random | 1,017,856 | 1.2870 | 1.4490 | 1.126 | 248,058 |
| 262,144 uniform custom boxes (r 0.021) | point queries, unconditional intersection program, any hit counts | 262,144 | 0.2458 | 0.2550 | 1.038 | n/a |
| same | point queries, intersection program tests the box exactly | 262,144 | 0.3942 | 0.4260 | 1.081 | n/a |
Process medians agree within 2 percent on every cell above 0.1 ms (the three processes per build are in oxraw summary_20261207T160829.json; ox_sum.py prints them).
- Correctness (process 0 of each build): every ray of all 8 triangle launches has the identical t bits and identical primitive id on both GASes (e.g. 1,017,856 of 1,017,856 random rays on the 100k soup). Custom points with the exact box test: the same candidate count on 262,144 of 262,144 queries (5,198,960 candidates, 19.83 per query).
- Intersection program calls per query (custom points, unconditional program): default 22.05, fast 24.76 (+12.3 percent; F650 saw +5 to +14 percent prims per query). This is why the fast build is slower on points even with 25 percent fewer nodes.
- Reading: fast build costs 3 to 7 percent on coherent camera rays and 13 to 22 percent on random rays for triangles (less benefit of the 58 percent fewer nodes than the lost quality of the tree), 4 to 8 percent on points.

## Predictions scored
- S1 held (100 percent identical t and primitive; points exact 100 percent).
- S2: slower on every full triangle launch: held. Ranges: soup 100k random 1.223 (1.05 to 1.25 held), camera 1.067 (1.03 to 1.20 held); soup 1M random 1.126 (1.08 to 1.35 held), camera 1.033 (1.05 to 1.25, just under: missed).
- S3: points 1.038 (0.97 to 1.05 held; the exact box test variant 1.081 is outside, not predicted).
- S4: default times: soup 100k random 0.477 (0.3 to 0.5 held), camera 0.123 (0.1 to 0.2 held); soup 1M camera 0.246 (0.12 to 0.3 held), random 1.287 (0.5 to 0.9 missed).
- S5 held: the two 1,024 ray launches take 0.017 and 0.024 ms on both builds.
- Not compared: other GPUs, the order of rays inside the random launch (sorted rays), instance level traversal (an IAS on top).
