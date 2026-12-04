# TrueKNN host time: predictions (2026-12-04, tethys RTX 4090, GPU 1, OptiX and plain CUDA only; committed before any run)

Program: our port of the TrueKNN sample used in F452 (device frame buffer, our recorder compiled in), inputs u100000 and u400000, K 16, start radius 0.004.
Read from the source: per round it resets and reads back the recorder buffer, copies the whole neighbour buffer to the host (24 B x 16 x N: 38 and 154 MB), scans it twice (a "points left" count that we added for printing, then the program's own stop scan), and refits both groups. No rebuild happens.
Before: the F452 program with host timers around each of these segments, nothing else changed.
After, one change: no per round copy and no host scan; a CUDA kernel counts the unfinished points on the device and the host reads one integer. Launches and refits stay host calls (OptiX API). The after build copies the result to the host once at the end, and that copy is inside its total.

Predictions:
- H1: the frame buffer copy is the largest host segment on both sizes, over half of the round loop time.
- H2: the two host scans together are under 20 percent of the loop.
- H3: refits are under 15 percent of the loop; recorder reset and readback under 10 percent.
- H4: the loop with the final copy gets 2 to 4 times faster at both sizes.
- H5: the device scan costs under 0.2 ms per round.
- H6: the final neighbour buffer is byte identical before and after; exact lists against a CPU kd tree on 5,000 sampled queries stay near F452's full shares (71 percent at 100,000, 77 percent at 400,000, the program's stop rule being approximate).
