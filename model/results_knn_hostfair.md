# Exact kNN end to end with equal host changes (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

Predictions: predictions_knn_hostfair.md. Code: ttu/bench/Knn_3 (make.py variants fixedg, fixedregg; pack.cu; run.py time2). Raw (private): local scratch raw/knnx (e2eg_*). K 16, ray +x, warm, median of 10.
**Uniform**: 262,144 points = queries. **Porto**: 1,000,000 points, first 65,536 as queries.

Change to the two OptiX programs, host path only: after each launch a plain CUDA kernel writes one status word per active query (the stop rule is already applied by the raygen program) and keeps finished lists
on the GPU; the status words are downloaded per round, the final lists once. Device programs are byte identical to F568's. Ours is unchanged from F568.

## Whole search (ms, session 1 / session 2)
| uniform 262,144 | program | register heap program | ours |
|---|---|---|---|
| point table + extra OptiX launch | 0 | 0 | 0.21 |
| search launches | 13.10 / 12.92 | 3.87 / 3.85 | 1.35 / 1.35 |
| downloads | 1.97 / 1.94 | 1.96 / 2.03 | 1.96 / 1.95 |
| other host work | 2.49 / 2.50 | 2.54 / 2.63 | 4.63 / 4.65 |
| tree builds | 2.31 / 2.28 | 2.38 / 2.37 | 2.29 / 2.33 |
| **total** | **19.86 / 19.63** | **10.71 / 10.89** | **10.43 / 10.50** |
| wrong against CPU exact | 0 | 0 | 0 |

| Porto 65,536 queries | program | register heap program | ours |
|---|---|---|---|
| point table + extra OptiX launch | 0 | 0 | 1.23 |
| search launches | 13.66 / 13.04 | 9.60 / 10.12 | 4.24 / 4.26 |
| downloads | 0.69 / 0.68 | 0.67 / 0.68 | 0.62 / 0.63 |
| other host work | 5.78 / 5.78 | 5.78 / 5.79 | 7.03 / 7.02 |
| tree builds | 18.94 / 18.41 | 18.98 / 19.58 | 21.05 / 20.02 |
| **total** | **39.11 / 37.89** | **35.03 / 36.26** | **34.17 / 33.17** |
| wrong against CPU exact | 0 | 0 | 0 |

## Fastest end to end
- **Uniform 262,144: ours, by 3 and 4 percent (0.28 and 0.39 ms) over the register heap program.** The ranges of the 10 totals do not overlap in either session. It is a small margin.
- **Porto 65,536: ours, by 2.5 and 8.5 percent (0.86 and 3.09 ms) over the register heap program.** In session 1 the ranges overlap. The spread comes from tree builds (18 to 21 ms), which are the same work in all three.
- Over the original program: uniform 1.90 and 1.87 times, Porto 1.14 and 1.14 times.
- Our search launches are 2.9 (uniform) and 2.3 to 2.4 (Porto) times shorter than the register heap program's. Our host work is longer by 2.1 (uniform) and 1.2 ms (Porto), which uses up most of that.

## Predictions scored
H1 HELD. H2 HELD. H3: program and register heap HELD in session 1 (session 2 register heap 36.26 held); ours 34.17 in session 1 MISSED by 0.17, 33.17 held. H4 HELD (largest 6.8 percent). H5: uniform within 10 percent HELD; Porto 1 to 10 percent HELD.
