# OxGap_1 task 2: closing the Rungholt gap (2026-12-09, triton, RTX 6000 Ada GPU 1). Written after the task 1 profile, before any run of the arms below.

Task 1 facts used: OptiX maps a 1D launch to 32 consecutive indices per warp (as our kernel does) and a 2D launch to 8 x 4 or 4 x 8 tiles; no lane refill seen. Every ray takes one traversal round. Rungholt, one profiled launch: OptiX 0.73 to 0.76 ms, ours 1.32 ms, same resident warps, similar L1, L2 and DRAM volume, ours executes 4.2 times fewer warp instructions. Ours has one L2 slice with 4.07 M sectors against a 2.16 M average (OptiX: 2.60 M against 2.36 M). Our kernel loads 15 lane invariant setup words per warp without L1 allocation, 10 of them from one 128 byte line (10 x 179,072 warps = 1.79 M requests).

Arms: ours = the F694 kernel; ours-L1c = the same with those 15 loads made L1 allocating; both against OptiX, 1D launch.

- Q1. Rungholt, 5,730,048 bounce rays: ours-L1c takes 0.95 ms or less (ours about 1.32), and its busiest L2 slice is within 1.3 times the average.
- Q2. Camera soups 1 M and 8 M triangles, 1,017,856 rays: ours is slower than OptiX now (one ray per lane, unlike the persistent kernel of F723) and ours-L1c is within 15 percent of OptiX.
- Q3. 4 warps per block instead of 16 changes ours-L1c by less than 10 percent.
- Q4. Camera soups: 8 x 4 tile order against row order (32 x 1 per warp) makes OptiX and ours-L1c faster by 5 to 40 percent and moves ours/OptiX by less than 10 percent.
- Q5. Rungholt: surviving rays regrouped by their primary 8 x 4 pixel tile against the F440 order changes OptiX and ours-L1c by less than 10 percent.
- Q6. After the change, ours/OptiX on Rungholt is between 0.9 and 1.25; register count and instruction scheduling account for no more than the remainder.
