# Why TrueKNN's lists are wrong, and the fix (2026-12-05, tethys, RTX 4090 GPU 1, OptiX only; F637)
Predictions: predictions_cause.md (committed first). Code ttu/bench/Dir_3. Data: classify_summary.json, time_summary.json.
Inputs of F635: 1,000,000 uniform 3D points and 1,000,000 Porto points (z 0), queries = points, start radius 0.001834 and 0.000009, ray +x. "Original" = our port (device memory frame buffer) of vani-nag/OWLRayTracing s01-trueknn.

## Cause
A query stops once K distinct points have been offered to its intersection program. Nothing checks that the Kth distance is within the round's radius. Boxes offer points out to their corners, so nearer points outside the offered set can be missed. Read in our port and in the original source (d50b109: same intersection and ray generation logic). The original itself was not run.

| cell | wrong lists | of these, Kth beyond the stop radius | Kth within it | right lists with Kth beyond it (right by luck) |
|---|---|---|---|---|
| uniform K 5 | 78,878 | 78,878 | 0 | 136,747 |
| uniform K 50 | 1,430 | 1,430 | 0 | 3,713 |
| Porto K 5 | 56,402 | 56,402 | 0 | 323,508 |
| Porto K 50 | 120,343 | 120,343 | 0 | 121,732 |

One cause covers every wrong list. The wrong counts equal F635's.

## Fix
One statement after the trace: the query stays active unless its Kth listed distance is within this round's radius. Checked against a CPU exact kNN: 0 wrong of 1,000,000 in all four cells (probe build and timing build). Small scene first (40 clustered points, 24 isolated): original 2 isolated wrong, fixed 0.

## Time, original against fixed
Whole search = tree build + frame buffer reset upload + all rounds (launch, copy of the whole buffer to the host, host scan, refit). Not included: file read, pipeline and SBT set up. Warm: repeats inside one process after a discarded one; median of 10 repeats (2 to 10 processes, builds alternated). Probes compiled out. Every process's last lists were checked (original wrong as above, fixed 0).

| cell | rounds | whole search ms | ratio | launches only ms | ratio |
|---|---|---|---|---|---|
| uniform K 5 | 5, 5 | 75.9, 77.8 | 1.02 | 8.5, 9.5 | 1.12 |
| uniform K 50 | 6, 6 | 1,771, 1,772 | 1.00 | 1,162, 1,169 | 1.01 |
| Porto K 5 | 20, 21 | 1,035, 1,844 | 1.78 | 802, 1,596 | 1.99 |
| Porto K 50 | 20, 21 | 4,328, 6,905 | 1.60 | 2,626, 5,063 | 1.93 |

Each pair is original, fixed.

## Limits
- One GPU, one start radius per input, ray +x (the port's own direction is +z).
- The host path (full buffer copy each round) is the program's; it is much of the uniform K 5 total and was not optimised.
- Why Porto's one extra round costs so much was not measured. A likely reason (not tested): the radius has doubled again and the queries still active are offered very many points.

## Predictions
Held: C1, C2, C3, C4, C5. C6 MISSED on Porto (1.78 and 1.60, above 1.5).
