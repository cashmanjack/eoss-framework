# The missing cost of the Arkade row, and RTNN v1-S on Porto (2026-12-05, triton, RTX 6000 Ada, GPU 1). Not blind. OptiX only, no fault.

Predictions: predictions_arkmiss.md. Code: ttu/bench/ArkMiss_1/run.py. Medians of 3. Arkade: K 50, 2D, float distance, device output, probe off unless said. RTNN: clean build, K 50, radius mode.

**Not a bug in the prediction code, and not F151's double precision.** The probe build is the float build (flags and source), and the A and B terms are computed exactly as RULE.md words them. The rule is left unchanged.

## Arkade, Porto 1M points, 10,000 queries, R 0.0078125: a latency chain (known since F220)

| launch | kernel ms | with probe: ms, warp calls |
|---|---|---|
| warp 161 alone (32 queries) | 480.9 | 542.4, 314,068 |
| all 10,000 | 557.6 | 630.4, 95.7 million |

The B term is 139 ms. One warp alone is already 3.46 times that: 1.88 warp calls per candidate of its largest lane (B assumes 1.1 hardware candidates per box candidate, one call each: factor 1.71), times 3,828 cycles per warp call at 2.5 GHz (B uses 21,000 x 0.09 = 1,890: factor 2.03).
The other 1.16 to 557.6 ms appears with all 313 warps resident (not split further).
0.09 is a ratio of whole launch times (F151); used as a per call latency ratio it is about 2 times low (F220 said 0.18 to 0.19).

## Arkade, 100,000 uniform points, R 0.017089: a fixed floor (F602)

| queries | 32 | 1,000 | 10,000 |
|---|---|---|---|
| kernel ms | 0.623 | 0.778 | 0.803 |

32 queries already take 78 % of the 10,000 query launch. The form has no fixed term (A = 0.301, B = 0.136 ms).

## RTNN v1-S on Porto (measured/predicted 6.0): a model limit

| queries | 3,200 | 50,000 (sampled) | 1,000,000 |
|---|---|---|---|
| search compute ms | 5.57 | 7.17 | 16.23 |

v1-S predicts 2.74 ms for 1M. Two things are missing: about 5.5 ms that a launch takes even with 3,200 queries (v1's chain term is 0.25 ms: it counts only program calls, no tree traversal), and the slope: from 50,000 to 1M the time grows by about 9 ms, about 3,400 SM cycles per query against the form's about 970 (110 fixed per query, which does not grow with the tree's overlap).
Neither part was split further. The form is as frozen; nothing changed.

Predictions: A1 HELD (0.862). A2 HELD (1.88). A3 HELD (3,828). U1 MISSED in part (32 queries 0.62 ms, below the 0.65 bound; the ratio 1.29 held). R1 HELD (5.6 ms).
