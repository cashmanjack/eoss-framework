# Predictions: where the fixed indirect kernel stalls, and ray prefetching (tethys, RTX 4090 GPU 1, written 2026-12-09 after task 1, before any ncu or strip run beyond the one warp checks)

Workload: 8,000,000 triangle soup, 7,574,432 random rays, indirect 16 bit Morton, sorted hits with index, fixed loads. The strip builds trace 2 or 4 sorted rays per lane in turn (st2, st4), with or without CCTL.E.PF1 of the next ray (st2p, st4p).

- T1 (60): in ncu's per instruction stall samples of the one ray per lane kernel, the wait on the indirect ray loads before the traversal group holds 5 to 35 percent of long scoreboard samples; the wait for the traversal results holds more.
- T2 (55): at equal strip length, prefetch changes the trace time by less than 8 percent.
- T3 (60): strips without prefetch are not more than 5 percent faster than the one ray per lane kernel.
- T4 (70): no strip and prefetch arm beats the one ray per lane kernel end to end by more than 8 percent (best 2.58 ms).
