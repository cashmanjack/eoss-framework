# The original TrueKNN source on the F637 inputs: predictions (2026-12-05, tethys, RTX 4090 GPU 1; written before any run of this task)
Original = vani-nag/OWLRayTracing samples/s01-trueknn at d50b109, its own OWL tree and managed frame buffer, its own ray direction (+z, read in deviceCode.cu).
Added by us: build fixes only (3 lines of OWL) and an observer that writes the final buffer after the program's own timer; the fix build adds one statement after the trace.
Inputs of F637: 1,000,000 uniform 3D points and 1,000,000 Porto points (z 0), queries = points, K 5 and 50.
- O1: wrong lists vs CPU are within 0.1 percent of our port's +z counts (F635: 79,004; 1,453; 56,448; 120,380). (85 percent)
- O2: rounds equal the port's: 5, 6, 20, 20. (90 percent)
- O3: with the stop rule fix, 0 wrong lists in all four cells. (85 percent)
- O4: rounds with the fix: 5, 6, 21, 21. (85 percent)
- O5: the program's own total time (build + round loop, one cold run per process, median of 5), fixed over original: 0.95 to 1.15 on uniform, 1.3 to 2.0 on Porto. (60 percent)
