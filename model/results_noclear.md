# Results: quick loop comparisons without the output fill, and F720's ratios restated (2026-12-07, triton, RTX 6000 Ada GPU 1 (142 SMs), driver 580.196.11, CUDA 12.8; predictions model/predictions_noclear.md, committed first)
Workload for every number: closest hit on soup:N (N random small triangles in [-1,1]^3, N = 100k, 1M, 8M), opaque, 1,017,856 rays per launch, rnd = random rays, cam = 1024 x 996 pinhole camera, 8 x 4 pixel tiles per warp (coherent). Time: CUDA events, median of the warm launches of a process, then median of 3 processes (cells in alternating order, conditions in alternating order). Unit kernels: every ray compared with OptiX (hit, t bits, primitive): 0 wrong in all 54 full unit launches. Software: up to 53 differing rays per million (float edge cases, as F720; the stop limit was 100). Safety: check_seq ALL PASS on every build, stage 0 gate (2 cases per build) before each stage 1, smallest launch first (one block: rnd and cam rays plus the hit ray tri1 and the miss ray par:1024:s, 0 wrong), no fault, no hang. Runner ttu/bench/Light_1/nofill_f720.py (summary nofill_sum.py), raw /dev/shm/light_raw/nofill_f720_20261207T125033_513954.json and /dev/shm/swrt_raw/swnf_*.json, copy in /var/tmp/cashman3_raw.
## 1. Audit: which earlier ours against OptiX times carry the fill
Group A, setup3 --quick (our output filled with a byte pattern before every timed launch, OptiX's launch not; setup3.cu quick loop): F720 (unit kernel, 0.85 to 2.05 ms), F721 (the light kernel, old ray layout), F722's first columns; the older persistent loop tools Throughput_6L long_run.py and ablate.py (F73 to F78: launches of 3 to 17 ms, 56 byte records). TPC_1, Conc_6, Sus, ShortQ and similar runners use OptiX only as an exactness reference (optix-repeat 1): no time ratio, not affected.
Group B, rtnn_host (rehost kernel, F502, F546, F547, F638 ours column, F717, F719): the output is refilled by a host copy before every timed launch. The kernel returns at once if it is not refilled (rtnn_host.cu, 2026-12-06), so the fill cannot be dropped and --noclear does not exist there. Not re measured. F717 and F719 compare against a software walk that also clears its output before each launch, so the two sides are treated alike; F502, F546, F547 and F638 compare against OptiX's launch, which is not filled.
## 2. Result: F720's unit kernel (13 stored words per ray) barely changes
| scene | rays | unit kernel, fill before every launch (F720 protocol) | no fill | change | light kernel no fill | OptiX |
|---|---|---|---|---|---|---|
| soup 100k | rnd | 1.016 | 1.002 | -1.3% | 0.334 | 0.351 |
| soup 100k | cam | 0.846 | 0.843 | -0.4% | 0.095 | 0.105 |
| soup 1M | rnd | 1.056 | 1.064 | +0.7% | 0.490 | 0.507 |
| soup 1M | cam | 0.859 | 0.857 | -0.2% | 0.114 | 0.122 |
| soup 8M | rnd | 2.044 | 1.980 | -3.1% | 1.289 | 1.338 |
| soup 8M | cam | 0.859 | 0.856 | -0.4% | 0.129 | 0.138 |
(ms, 1,017,856 rays, G 142 x W 28 x R 8 for the unit kernel; light kernel chldR 142 x 16 x 14.) F720's own table (1.017, 0.851, 1.083, 0.862, 2.048, 0.865) is reproduced within 2 percent. So the fill matters for the light kernel (launches of 0.1 to 1.3 ms with a 16 byte record per ray, F723) but not for F720's heavy kernel, whose own 52 byte stores per ray keep the memory system busy either way. The light kernel without fill reproduces F723 (0.095, 0.114, 0.129 cam; 0.334, 0.490, 1.289 rnd; 0.91 to 0.97 of OptiX on every cell).
## 3. Result: the software tracer's own clear
The software tracer clears its 8 MB output before every timed launch; skipping it (SWRT_NOCLEAR, first launch only) changes best software (wide tree, leaf 1, shared head) by -0.3 to +0.2 percent, binary tree by -0.7 to +1.2 percent. No effect.
## 4. F720's software over unit ratios, restated with the light kernel and no fill
| scene | rays | OptiX | light kernel | best software (wide, leaf 1, shared head, own SAH tree) | software / light kernel (F720: over the heavy unit kernel) | software / OptiX (F720) | software / heavy unit kernel |
|---|---|---|---|---|---|---|---|
| soup 100k | rnd | 0.351 | 0.334 | 2.264 | **6.78** (2.23) | 6.45 (6.46) | 2.23 |
| soup 100k | cam | 0.105 | 0.095 | 0.466 | **4.93** (0.55) | 4.43 (4.41) | 0.55 |
| soup 1M | rnd | 0.507 | 0.490 | 2.743 | **5.59** (2.54) | 5.41 (5.52) | 2.60 |
| soup 1M | cam | 0.122 | 0.114 | 0.657 | **5.78** (0.76) | 5.40 (5.39) | 0.77 |
| soup 8M | rnd | 1.338 | 1.289 | 4.861 | **3.77** (2.38) | 3.63 (3.64) | 2.38 |
| soup 8M | cam | 0.138 | 0.129 | 0.920 | **7.13** (1.07) | 6.66 (7.14) | 1.07 |
The software tracer on our own SAH tree is 3.8 to 7.1 times slower than the RT unit (our light kernel) on every cell, random and coherent. F720's statement that on coherent rays it is as fast as or faster than our unit kernel (0.55, 0.76, 1.07) was the heavy kernel's floor, not a software property. Against OptiX's launch the ratios stay 3.6 to 6.7 (OptiX was never filled). The tree is a different tree from OptiX's (F720), so the ratio mixes the unit with the tree.
## 5. Scoring of predictions
N1 half held: the cost is not 20 to 30 microseconds for every kernel: 0 to 60 microseconds for the heavy kernel (largest 64 microseconds at 8M random, the rest under 15), so the "2 to 25 percent" of F723 applies to the light kernel only. N2 held on the bound (every cell under 5 percent) and missed the size (predicted 3 to 4 percent on cam, got 0.2 to 0.4). N3 held (within 3 percent; 100k random 0.334 against 0.343). N4 held (under 2 percent everywhere). N5 held (within 3 percent of every predicted ratio: 6.6, 5.6, 3.8, 4.9, 5.8, 7.2 against 6.78, 5.59, 3.77, 4.93, 5.78, 7.13). N6 held (0 wrong unit, 53 per million at most for software).
## 6. Limits
One GPU, one scene family. F73 to F78 (3 to 17 ms launches) were not re run: their fill of 20 to 30 microseconds would be under 1 percent, and F720's heavy kernel moved 3 percent at most. Group B not re measured (see section 1). The mechanism of the fill effect on the light kernel (dirty L2 lines) is still not isolated.
