# Predictions: per test costs (2026-12-03, triton, GPU 1, written after the --no-ttu dumps of the structures' shapes and before any timed run)
Driver ttu/bench/Cost_1/run.py. Box tests: hand built chains of M = 4, 8, 16 nodes with N = 1..12 used slots per node (one child the ray enters, N - 1 leaf boxes it misses; the last node N missed leaves). Triangles: OptiX built par:N:s (no hit). One session per ray, every lane the same ray; 1 warp (latency) and 32 warps on one SM (throughput); 30 launches, first dropped.
Fixed reference points: F67 latency 934 + 343 per node + 113 per leaf + 52 per triangle (4090 and earlier); F194 rate 4.7 + 1.34 node + 0.06 slot + 0.67 triangle (RTX 4090). This is the RTX 6000 Ada.
P1 Latency per chain node is between 300 and 450 cycles at every N (F67's 343). (60 percent)
P2 Latency per node rises by at most 25 percent from N = 1 to N = 12: box tests of one node are not done one at a time. (70 percent) A step form in groups of three fits no better than a line. (55 percent)
P3 Rate: a chain node costs 1 to 2.5 cycles per ray per SM and the cost per extra child is below 0.15 cycles. (55 percent)
P4 One node, 12 leaf slots, 12 to 59 triangles: latency 30 to 60 cycles per extra triangle (F67's 52 and 45). (60 percent)
P5 Same scenes, rate 0.55 to 0.85 cycles per extra triangle (F194's 0.67). (70 percent)
P6 All par scenes: measured / F67 latency within 0.85 to 1.15 at the median; measured / F194 rate within 0.75 to 1.25 at the median. (60 percent)
Limits stated in advance: identical lanes only (F197: distinct rays cost 4.5 to 5.9 times more); missed leaf boxes only for box tests; triangle leaf assignment by containment.
