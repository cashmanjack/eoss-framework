# The original TrueKNN source: wrong lists, the fix, and the expensive Porto round (2026-12-05, tethys, RTX 4090 GPU 1, OptiX only; F639, F640)
Predictions: predictions_task1.md, predictions_task2.md (committed first). Code ttu/bench/Orig_1. Raw (not in git): notes/tethys/trueknn_orig.
Original = vani-nag/OWLRayTracing samples/s01-trueknn at d50b109 with its own OWL tree, managed frame buffer and ray direction (+z). Its source is not in this repo.
Added: 3 lines of build fixes in OWL, and an observer that writes the final buffer after the program's own timer. "Fixed" adds one statement after the trace.
Inputs: 1,000,000 uniform 3D and 1,000,000 Porto points (z 0), queries = points, start radius 0.001834 and 0.000009.

## Wrong lists against a CPU exact kNN (of 1,000,000), and time
Time = the program's own "Total time" (tree build + round loop), one cold run per process, median of 5.

| input, K | wrong, original | wrong, our port +z (F635) | wrong, fixed | rounds original, fixed | total s original, fixed | ratio |
|---|---|---|---|---|---|---|
| uniform 5 | 79,004 | 79,004 | 0 | 5, 5 | 0.0618, 0.0632 | 1.02 |
| uniform 50 | 1,453 | 1,453 | 0 | 6, 6 | 1.728, 1.727 | 1.00 |
| Porto 5 | 56,448 | 56,448 | 0 | 20, 21 | 0.932, 1.670 | 1.79 |
| Porto 50 | 120,380 | 120,380 | 0 | 20, 21 | 3.815, 6.358 | 1.67 |

- The original and our port give the same wrong counts at +z in all four cells (counts, not list by list).
- Ratios are close to F637's on the port at +x (1.02, 1.00, 1.78, 1.60). The absolute times are not comparable: F637 timed warm repeats, this times one cold run.
- Small scene (40 clustered points = hit rays, 24 isolated = miss rays, K 5): original 0 and 2 wrong, fixed 0 and 0.
Predictions O1 to O5 held.

## The Porto round 21 (and round 20)
It is one query. Original source with the fix, Porto 1M.

| | K 5 | K 50 |
|---|---|---|
| active queries in rounds 14 to 21 | 1 from round 14 | 1 from round 17 |
| intersection program calls, round 20 | 995,115 | 995,115 |
| intersection program calls, round 21 | 1,000,000 | 1,000,000 |
| round 20 time, original / fixed, ms | 726 / 726 | 2,546 / 2,424 |
| round 21 time, fixed, ms | 733 | 2,538 |
| launch alone, rounds 20, 21, ms | 708, 713 | 2,340, 2,328 |
| time per call in round 21, microseconds | 0.71 | 2.33 |
| round 21 share of the fixed round loop | 44 % | 40.0 % (just under) |

- That query's true Kth neighbor is at 5.01 (K 5) and 5.05 (K 50); the round 20 radius is 4.72. The original stops after round 20 with a list whose Kth is outside the radius; the fix needs radius 9.44.
- From round 20 the box covers the whole data set, so one lane runs the intersection program about a million times in series. The original pays this once, the fixed program twice.
- Counts come from a build that reads the whole buffer after each round (it perturbs timing, so only its counts are used). Launch times come from a build with one timer. Round times are the program's own.
Predictions: R1, R2, R3, R5 held (R5 is one query). R4 MISSED at K 50 (39.96 %, predicted at least 40 %).

## Limits
One GPU, one start radius per input. The time per call was not split into causes.
