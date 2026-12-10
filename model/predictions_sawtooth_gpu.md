# Predictions: software Sawtooth Tiled Traversal on the RTX 4090 (Sawtooth_1, task 2), tethys, 2026-12-09. Written before any GPU run of the prototype.

Seen before writing: F448 numbers (OptiX natural 11.3 ms, Morton 5.5 ms end to end, pinned oracle 4.2 ms) and the soup half of the DMD model (task 1; its best treelet configuration is d = 3, 256k, no octants; it ranks Morton below every treelet configuration). Nothing else.
Workload: 8,000,000 triangle soup, 7,574,432 random rays (F448 set), closest hit, light kernel with one ray per lane and a per ray start node.

Rule (fixed now): "sawtooth tiling passes" only if its end to end time, binning, sorting and queues included, is at least 1.2 times faster than the better of natural order and Morton end to end (our kernel), with 0 wrong rays.

- G1 (85): exact: 0 wrong rays in every arm (ties of equal t with another primitive allowed).
- G2 (70): our kernel in natural order takes 8 to 13 ms; Morton pre sorted (trace only) 1.8 to 3.5 ms; Morton end to end 3.5 to 6 ms.
- G3 (65): the best sawtooth configuration's trace time alone (all passes) is slower than the Morton pre sorted trace.
- G4 (90): the rule fails: no sawtooth configuration is 1.2 times faster than Morton end to end.
- G5 (55): the best sawtooth configuration beats natural order end to end, by less than 2 times.
- G6 (70): binning, sorting, gathering and write back take more than 40 percent of the sawtooth end to end time.
- G7 (70): antipodal sawtooth is within 10 percent of no octant binning at the same d and batch.
- G8 (75): d = 3 is faster than d = 2 on trace time; (50) also end to end.
- G9 (90): per ray start with the root as start word gives the same result words as the base light kernel on a hit ray and on a miss ray.
