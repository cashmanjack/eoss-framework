# Finishing TrueKNN stragglers with a brute force kernel: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any build or run of this task)
Change, in our port of the fixed program only: when at the end of a round at most T queries are still active (T = 1, 64, 1024), no further round is run; one CUDA brute force kernel
computes their K nearest neighbors over all points. Inputs of F639: 1,000,000 uniform 3D and 1,000,000 Porto points (z 0), queries = points, K 5 and 50. Ray +x (the port's, as F637).
Time = whole search (tree build, buffer reset, rounds, and for the new versions the straggler step with its point upload and allocations), warm, median of 10.
- G1: every version at every T gives 0 wrong lists against the CPU. (90 percent)
- G2: Porto K 5, T = 1: at most 0.35 times the fixed version, and below the original. (80 percent)
- G3: Porto K 50, T = 1: at most 0.5 times the fixed version, and below the original. (75 percent)
- G4: Porto: the best T is 64 or 1024, not 1. (65 percent)
- G5: uniform: T = 1 is within 3 percent of the fixed version in both K. (55 percent)
- G6: uniform: no T changes the whole search by more than 15 percent. (55 percent)
- G7: the straggler step takes under 10 ms for 1 query and under 150 ms for 1024 queries at K 50. (65 percent)
