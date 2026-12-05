# RTNN: two prior changes, one at a time (2026-12-04, tethys, RTX 4090). Predictions in predictions.md
Base = upstream source plus compatibility edits, a launch event timer and an output check after all timers. once = base + output buffers (device and pinned host) allocated once and reused. fast = base + prefer fast trace build flag. 5 timed runs each, interleaved, medians, all at full clock. Radius r99 (u100k: 0.05). Drivers ttu/bench/RTNN_fix; raw /dev/shm/priorfix only.

| config (one batch = -p 0 -s 0) | total ms | search launch ms | result copy timer, base -> once | search timer, base -> once |
|---|---|---|---|---|
| u100k K50, one batch | 59.6 | 0.33 | 6.53 -> 0.79 | 0.44 -> 6.24 |
| uniform 1M K5, one batch | 63.3 | 0.50 | 6.54 -> 0.77 | 0.95 -> 6.74 |
| uniform 1M K50, one batch | 122 | 2.85 | 63.0 -> 7.7 | 3.5 -> 58.9 |
| Porto 1M K5, one batch | 75 | 1.78 | 6.54 -> 0.77 | 2.2 -> 8.0 |
| Porto 1M K50, one batch | 144 | 13.9 | 63.0 -> 7.7 | 14.5 -> 70.1 |
| u100k K50, defaults | 1,267 | 0.34 | 6.59 -> 0.79 | 0.43 -> 6.26 |
| uniform 1M K5, defaults | 290 | 0.51 | 6.57 -> 0.77 | 0.60 -> 6.43 |
| uniform 1M K50, defaults | 2,494 | 2.96 | 63.3 -> 7.7 | 3.3 -> 59.0 |
| Porto 1M K5, defaults | 66 | 1.33 | 6.58 -> 0.77 | 1.4 -> 7.3 |
Porto 1M K50 with defaults: out of device memory in all three builds, not measured.

## Allocate once
- Total unchanged (within 0.2 percent) in all nine. Every one of these runs has ONE search launch, so there is nothing to reuse: the pinned host allocation only moved from the "result copy" timer into the "search" timer.
- What that shows: the "result copy" time is mostly the pinned allocation (about 55 of 63 ms at K 50, 5.8 of 6.5 ms at K 5), not the copy. At 1M K 50, one batch, it is about 45 percent of RTNN's total.
- A program that searches repeatedly could pay it once. NOT TESTED. Several batches also not tested (no config produced more than one).

## Fast trace flag
- Search launch unchanged: within 1.5 percent, inside the run to run spread, all nine.
- Geometry build 0.01 to 0.15 ms slower; total unchanged.
- Whether the flag changes the tree for these custom primitives was not checked.

## Output check
Per query neighbour counts equal in all three builds, neighbour sets equal for queries with fewer than K, no neighbour outside the radius, all nine configs. Sets of queries that reach K (most at r99) are not compared.
My check first crashed in partitioned runs: the program keeps host copies of the queries only with -c 1. Check runs now pass it (without the brute force).

## Predictions
O1 held. O2 NOT TESTED. F1 held. F2 held (geometry slower, total within 5 percent).

## Also seen
The defaults (partitioning on) take far longer in total than -p 0 -s 0 on uniform data (u100k 1,267 against 60 ms; uniform 1M K 50 2,494 against 122) while the search launch is about the same. Where the time goes was not examined.
