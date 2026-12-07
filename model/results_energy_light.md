# Results: energy per ray, light triangle kernel against OptiX and the best software tracer (2026-12-07, triton, GPU 1 = RTX 6000 Ada, 300 W board, driver 580.196.11)
Predictions: predictions_energy_light.md (committed before the first window). Workload: closest hit, 1,017,856 rays per launch, soups of 100,000, 1,000,000 and 8,000,000 random small triangles (edge 3/cbrt(N) in [-1,1]^3, opaque), random rays (rnd) and camera rays (cam, 1024 x 996 pinhole, 8 x 4 pixel tiles per warp).
Sides: ours = light kernel chldR (G 142 W 16 R 14, compact 32 byte rays, no output fill); OptiX = its own launch of the same rays; software = own wide SAH tree, one triangle per leaf (variant 3, leaf 1, block 128), a different tree from OptiX's.
Method: NVML total energy counter before and after a 5 s window of back to back launches (sync every 20 launches, counter not polled), one process per window, 3 processes per cell in alternating order (54 windows), idle power from nvidia-smi before each window (median 38 W), SM clock = mean of NVML samples inside the window (about 3 samples per window: coarse). "loop ms" = window seconds / launches; "event ms" = CUDA event median of single launches. Net of idle = gross x (1 - 38 W / power). Every unit ray (ours in every process, OptiX side process too) equal to OptiX: 0 wrong rays in all 36 unit windows; software at most 52 differing rays of 1,017,856 (under the 100 per million bound). Stage 0 gate (2 cases per build) and smallest launch (512 rays, soup 100k rnd and cam, tri1 hit, par:1024:s miss) passed first. No fault, no hang.
Raw: /dev/shm/light_raw/energy_light_20261207T150254_486592.jsonl (copy in /var/tmp/cashman3_raw), pilot file of one cell kept, not used.

| soup | rays | side | loop ms (event ms) | power | SM MHz | gross nJ per ray (range of 3) |
|---|---|---|---|---|---|---|
| 100k | rnd | ours | 0.347 (0.337) | 297 W | 2366 | 101.2 (99.2 to 101.8) |
| 100k | rnd | OptiX | 0.373 (0.359) | 296 W | 2009 | 108.7 (106.5 to 109.6) |
| 100k | rnd | software | 2.379 (2.259) | 297 W | 2337 | 693.6 (684 to 698) |
| 100k | cam | ours | 0.089 (0.097) | 277 W | 2604 | 24.2 (23.1 to 24.2) |
| 100k | cam | OptiX | 0.101 (0.105) | 294 W | 2304 | 29.2 (29.1 to 29.6) |
| 100k | cam | software | 0.509 (0.469) | 298 W | 2233 | 148.6 (146 to 149) |
| 1M | rnd | ours | 0.512 (0.487) | 296 W | 2240 | 148.3 (148.0 to 152.7) |
| 1M | rnd | OptiX | 0.567 (0.499) | 301 W | 1528 | 165.1 (164.6 to 167.9) |
| 1M | rnd | software | 3.362 (2.756) | 299 W | 1340 | 986 (970 to 996) |
| 1M | cam | ours | 0.106 (0.115) | 273 W | 2651 | 28.6 (28.2 to 28.7) |
| 1M | cam | OptiX | 0.117 (0.122) | 295 W | 2364 | 34.0 (33.7 to 34.3) |
| 1M | cam | software | 0.712 (0.657) | 301 W | 2257 | 210.6 (207 to 212) |
| 8M | rnd | ours | 1.289 (1.288) | 298 W | 2335 | 376.5 (376.3 to 379.1) |
| 8M | rnd | OptiX | 1.337 (1.339) | 297 W | 2318 | 390.2 (389 to 394) |
| 8M | rnd | software | 5.087 (4.861) | 300 W | 1665 | 1498.7 (1498 to 1502) |
| 8M | cam | ours | 0.120 (0.130) | 286 W | 2654 | 33.8 (33.4 to 33.8) |
| 8M | cam | OptiX | 0.140 (0.139) | 290 W | 2450 | 39.8 (39.5 to 40.7) |
| 8M | cam | software | 1.118 (0.927) | 299 W | 1889 | 328.8 (326 to 331) |

## Ratios (software over our light kernel; OptiX over ours)
| soup | rays | F725 time ratio (event, no fill) | time ratio here (event) | time ratio (loop) | energy ratio (gross) | energy ratio (net of idle) | OptiX energy / ours | ours / OptiX time (event) |
|---|---|---|---|---|---|---|---|---|
| 100k | rnd | 6.78 | 6.70 | 6.85 | 6.85 | 6.86 | 1.075 | 0.94 |
| 1M | rnd | 5.59 | 5.66 | 6.57 | 6.65 | 6.66 | 1.113 | 0.98 |
| 8M | rnd | 3.77 | 3.77 | 3.95 | 3.98 | 3.99 | 1.037 | 0.96 |
| 100k | cam | 4.93 | 4.83 | 5.74 | 6.15 | 6.22 | 1.208 | 0.92 |
| 1M | cam | 5.78 | 5.73 | 6.71 | 7.37 | 7.48 | 1.189 | 0.94 |
| 8M | cam | 7.13 | 7.13 | 9.29 | 9.73 | 9.80 | 1.179 | 0.94 |
The software tracer costs 4.0 to 9.7 times the energy of our light kernel per ray on every cell. Random rays: energy ratio equals the time ratio (every side at the 300 W limit). Camera rays: our kernel draws 273 to 286 W, software 298 to 301 W and runs at a lower clock, so the energy ratio is 1.07 to 1.36 times the time ratio. OptiX uses 4 to 21 percent more energy per ray than our kernel (3.7 to 11 percent on random rays, 18 to 21 percent on camera rays, where it also draws 3 to 8 percent more power).
Comparison to F594 (same chip, light kernel with the old 16 byte record, 11.6 million random rays, 100k soup, 3 s loops): 132 to 136 nJ per ray gross at 1,530 MHz and 301 W; here 101 nJ at 2,366 MHz and 297 W (1 million rays per launch, compact rays, no fill). The clock does not fall as far on 0.3 to 1.3 ms launches with a sync every 20 launches.

## Scoring of the predictions
P1 missed: for camera rays the loop time per launch is below the event median (ours 8 to 12 percent, OptiX 4 to 14 percent: back to back launches overlap launch overhead that a single timed launch includes), not above it. Random rays: loop 0.347, 0.512, 1.289 ms against predicted 0.37 to 0.45, 0.50 to 0.60, 1.30 to 1.55: held at 1M only.
P2: power random 296 to 298 W held; clock random 2,240 to 2,366 (predicted 1,350 to 1,900) missed; camera power 273 to 286 W (predicted 180 to 260) missed, camera clock 2,604 to 2,654 held. Software and OptiX at 1M random fall to 1,340 and 1,528 MHz, as F594 saw.
P3: random 101, 148, 377 nJ against 110 to 150 (below), 150 to 215 (just below), 400 to 560 (below): missed (the clock stays higher than F594's); camera 24.2, 28.6, 33.8 inside 20 to 40, 25 to 45, 28 to 50: held.
P4: power within 10 percent held; ours/OptiX time 0.92 to 0.98 held; ours below OptiX in energy in 6 of 6 cells (held); ours/OptiX energy 0.93, 0.90, 0.96 random inside 0.85 to 1.05, camera 0.83, 0.84, 0.85 (two just below the band): partly held.
P5 held: random energy ratios 6.85, 6.65, 3.98 against time ratios 6.78, 5.59, 3.77 (within 20 percent); camera 6.15, 7.37, 9.73 inside the predicted 5 to 9, 5.8 to 8 and 7 to 10, and 1.25 to 1.36 times the time ratios (predicted 1.0 to 1.4).
P6 held: ours cheaper than software in all six cells (at least 3.98 times); camera energy ratio above the time ratio in all three camera cells.
P7 held (0 wrong unit rays in 36 windows, software at most 52 rays, gate and smallest launch first, no fault or hang).
P8 missed in sign: the loop time is not above the event time for camera rays, so no idle gap penalty was seen.
Mishaps: a push of the pc14 patches was rejected twice by tethys pushes during the 5 minute scan; my local merge commit then carried conflict markers (a bad script ran git add after its assertion failed), fixed by a new commit, and push_scan flags the marker line (a git commit id of 24 hex characters, no NVIDIA bytes) in that local merge commit. Not pushed; asked Jack.
