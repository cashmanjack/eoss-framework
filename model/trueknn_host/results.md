# TrueKNN host time: results (2026-12-04, tethys RTX 4090, GPU 1; F613). Predictions predictions.md, committed first

Five runs per build and size, interleaved, warmup before each, all at full clock. K 16, start radius 0.004, five rounds. Times are medians of the sum over rounds, in ms. Driver run.py; build patch private (third party source).

| segment | 100k before | 100k after | 400k before | 400k after |
|---|---|---|---|---|
| round loop, total | 34.56 | 18.18 | 111.55 | 37.48 |
| launches | 5.60 | 5.55 | 15.72 | 15.80 |
| refits (two groups) | 5.27 | 7.70 | 2.95 | 6.56 |
| neighbour buffer copy to host | 12.97 | 2.56 (once, at the end) | 48.97 | 9.84 (once) |
| "points left" scan (our own print) | 8.28 | 0.15 (device) | 32.52 | 0.33 (device) |
| program's stop scan | 1.22 | none | 7.25 | none |
| recorder reset and readback (ours) | 1.23 | 2.09 | 4.17 | 4.88 |
| BVH build, outside the loop | 3.36 | 3.35 | 4.20 | 4.20 |

- The change: the unfinished count is a CUDA kernel on the device buffer; no per round copy, no host scan. Loop speedup 1.90 (100k) and 2.98 (400k). Launches and refits are still host calls.
- **Part of the old host time was ours.** The "points left" scan was added by us for printing, and the recorder is ours. Taking both out of the before numbers (subtraction, not a run): 25.1 and 74.9 ms before, against 16.1 and 32.6 ms after without the recorder, so 1.6 and 2.3 times from removing the program's own copy and stop scan. The per round copy is itself part of our port (the original uses managed memory).
- This lowers the reading of F452 ("about 90 percent host work"): a large part of that was instrumentation and the port's copy, not the algorithm. The original managed memory program was not measured here.
- Refits and the recorder reset got slower in the after build, in rounds 1 or 2 only (for example 100k round 2: refit 0.47 to 3.09 ms). Cause not examined; it takes back about 3 to 5 ms.
- Correctness: index, distance and both counters identical before and after for every point at both sizes. Exact against a CPU kd tree on 5,000 sampled queries: 71.30 percent (100k), 77.16 percent (400k), the same in both. The inexactness is the program's stop rule (F218, F452), unchanged.

## Predictions
H5, H6 held. H1 half: the copy is the largest host segment but 37 and 44 percent, not over half. H2 MISSED (scans 27 and 36 percent). H3: recorder held; refits MISSED at 100k (15.2 percent). H4: 400k held (3.0), 100k MISSED (1.9).
