# OxGap_1: why OptiX beat our light triangle kernel on Rungholt (triton, RTX 6000 Ada GPU 1, 2026-12-09)

Predictions committed first (model/predictions_oxgap_1.md, predictions_oxgap_2.md). Code ttu/bench/OxGap_1/ (and MortonOpt_1 build kind indc). Raw /dev/shm/oxg (cleared by a reboot).

Workloads: Rungholt (6,704,264 triangles) 5,730,048 depth 3 bounce rays (the F440 set, regenerated; count and order reproduced); random soups of 1,000,000 and 8,000,000 triangles (seed 99) with 1,017,856 camera rays. Kernel "ours" is the one of F694: one ray per lane, 16 warps per block, rays read from OptiX's own 32 byte array through an identity index. Closest hit. Every ray of every timed arm equals OptiX (0 wrong). Times: CUDA events, median of 10 warm launches per process, median over processes.

## Answer
Our kernel loaded 15 lane invariant setup words per warp from global memory without L1 allocation. With one ray per lane that is once per ray, and 10 of the words share one 128 byte line, so every SM hit the same L2 slice. Making those 15 loads L1 allocating closes the whole gap. It was not the warp to ray mapping, occupancy, registers, spills or the code around the traversal group.

## 1. Launch shape (OptiX only probe: SM, warp slot, lane and clock of every launch index)
| launch | warp holds | warps per SM inside the trace, time average / peak |
|---|---|---|
| 1D, Rungholt 5.73 M | 32 consecutive indices, lane = index mod 32 | 12.5 / 16 |
| 1D, camera, soup 1 M | 32 consecutive indices | 10.4 / 16 |
| 2D 1024 x 994, camera, soup 1 M | 8 x 4 tile | 11.4 / 16 |
| 2D 2048 x 2798, Rungholt | 4 x 8 tile | 12.8 / 16 |
No lane refill: whole warps start and end together, no persistent loop. OptiX virtualizes %tid and %ctaid (both read back the launch index). The F694 OptiX launch was 1D, so our mapping already equalled OptiX's.

## 2. Profile, Rungholt 5,730,048 rays (one launch each, ncu, clocks and caches not controlled)
| | OptiX | ours | ours, L1 setup loads |
|---|---|---|---|
| time ms | 0.73 to 0.76 | 1.32 | 0.69 |
| threads per block / registers | 128 / 113 | 512 / 96 | 512 / 96 |
| active warps per scheduler | 3.42 | 3.32 | 3.29 |
| warp instructions per warp | 640 | 153 | 153 |
| global loads / stores per warp | 18 / 9 | 26 / 1 (same loads) | 26 / 1 |
| local loads / stores per warp | 1 / 2 | 0 / 0 | 0 / 0 |
| L1 / L2 sectors, M | 304 / 113 | 272 / 104 | n.r. / 100 |
| DRAM MB | 394 to 437 | 378 | 378 |
| L2 sectors per slice, M: average / busiest | 2.36 / 2.60 | 2.16 / 4.07 | 2.08 / 2.36 |
| stalled: long scoreboard / MIO throttle, per issue | 15.7 / 7.3 | 158.8 / 40.0 | 64.3 / 28.4 |
Every ray takes one traversal round on all three workloads (all rays of a warp), so no resume loop cost.

Instructions around the traversal group. OptiX's traversal function (stored SM89 listing from Setup_4, private): 2,294 static instructions, of which one contiguous group of 19 traversal unit instructions, 415 register moves, 105 loads, 49 stores. Ours: 153 slots in all, 76 before the group, the same 19 instruction group, 58 after. OptiX executes 4.2 times more instructions per warp and was still faster before the fix, so instruction count and moves are not what mattered.

## 3. Timed arms, ms
| workload, 1D launch | OptiX | ours, 16 warps | ours, 4 warps | ours L1, 16 warps | ours L1, 4 warps |
|---|---|---|---|---|---|
| Rungholt 5.73 M, F440 order | 0.728 | 1.297 | 1.312 | 0.664 | 0.691 |
| Rungholt, regrouped by pixel tile | 0.688 | 1.244 | | 0.614 | 0.656 |
| soup 1 M, camera, 8 x 4 tiles | 0.122 | 0.193 | 0.192 | 0.132 | 0.103 |
| soup 1 M, camera, rows (32 x 1) | 0.130 | 0.207 | | 0.154 | 0.109 |
| soup 8 M, camera, 8 x 4 tiles | 0.138 | 0.201 | 0.200 | 0.149 | 0.115 |
| soup 8 M, camera, rows (32 x 1) | 0.154 | 0.223 | | 0.174 | 0.130 |
(OptiX: 9 to 12 processes; ours: 3.)

- Rungholt, ours over OptiX: 1.78 before, 0.91 after (16 warps).
- 8 x 4 tiling is not what closes the gap: on Rungholt it gains OptiX 6 percent and ours 7 percent. On the camera rays tiles against rows gain OptiX 6 to 11 percent and ours with L1 loads 6 to 17 percent.
- 4 warps per block changes nothing before the fix; after it, camera rays are 22 to 23 percent faster than with 16, Rungholt 4 percent slower. Why was not looked into.
- No remaining delta is left to assign to registers or scheduling: with the fix ours is faster than this OptiX launch on Rungholt, and 16 to 17 percent faster on the camera rays at 4 warps (8 percent slower at 16).

## Predictions
Task 1: P1, P2, P3, P5, P6 held. P4 missed (ours 13.3 active warps per SM on Rungholt, not below 11; camera not profiled). P7 missed twice (Rungholt ratio 1.78, above 1.7; OptiX was 1.45 to 1.59 times faster on the camera rays, because this kernel is not the persistent kernel of F723).
Task 2: Q1, Q2, Q4, Q5, Q6 held. Q3 held on Rungholt, missed on camera.

## Limits
One GPU. The RTX 4090 numbers of F694 and the Morton ordered soup trace (1.91 against 2.14 ms) were not re run. Earlier findings that timed a one ray per lane light kernel with these loads (F689 to F694) likely carry this cost in "ours"; not re measured. OptiX's launch writes a 32 byte record per ray, ours 16 bytes. The persistent kernel (F721 to F723) loads the words once per lane lifetime, not once per ray, and was not re run.
