# OxGap_1 task 1: how OptiX runs a camera or bounce ray launch (2026-12-09, triton, RTX 6000 Ada GPU 1). Written before any probe, ncu or timing run.

Workloads: Rungholt 6.7 M triangles, 5,730,048 depth 3 bounce rays in pixel order (F440 set, regenerated here); random soups of 1 M and 8 M triangles with 1,017,856 camera rays (1024 x 996, already stored in 8 x 4 pixel tiles).

Known from our code before running: F694's OptiX launch was one dimensional (width = number of rays). The Rungholt rays have no pixel coordinates (dead rays dropped), so a 2D tile mapping cannot be what OptiX did there unless it regroups 1D indices.

- P1. 1D launch: a warp holds 32 consecutive launch indices, lane = index mod 32. 2D launch: a warp holds a small 2D tile (8 x 4 or 4 x 8), not a 32 x 1 row.
- P2. No persistent loop: a hardware lane takes a new launch index only when its whole warp does.
- P3. OptiX: 128 threads per block, 100 to 120 registers, about 12 warps per SM. Our light kernel: 512 threads per block, 96 registers, one block (16 warps) resident per SM.
- P4. Rungholt: our kernel keeps fewer warps busy than OptiX (a 16 warp block frees its slot only when its slowest warp ends). Average active warps per SM, ours below 11, OptiX above 11. On the camera soups ours is above 11.
- P5. OptiX executes at least 3 times as many warp instructions per ray as our kernel, so the instructions around the traversal group do not make OptiX faster.
- P6. Neither kernel's time is dominated by local memory spill traffic.
- P7. OptiX is faster than our kernel on Rungholt by 1.3 to 1.7 times on this GPU, and not faster on the camera soups.
