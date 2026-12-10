# Results: Warp_1, per warp runtime of the Porto radius search (triton GPU 1, RTX 6000 Ada, 2026-12-09)

Predictions: model/predictions_warp_1.md (written first). Code: ttu/bench/Warp_1 (build_warp.py, warp_host.cu, run.py). Raw: /dev/shm/warp1/raw (private, cleared by a reboot).
Workload: Porto 1M points, 65,536 queries (one per lane), r 4.29e-6 of the data range, 256 blocks of 8 warps, on 142 SMs. Every query exact against the CPU neighbor list.
Kernel times are medians of 10 launches of one process, of the profiled build (clock reads added), so they are not new benchmark numbers; they match F730 (0.145, 0.114, 0.102 ms).

## 1. Where the time goes, per warp
Warp duration = latest lane end minus earliest lane start, SM clock cycles. Timer columns are the global timer.

| kernel | profiled ms | warp cycles min / median / p95 / max | max / median | p95 / median | median warp ends | last warp ends | warps still running at 80 / 90 percent of the span |
|---|---|---|---|---|---|---|---|
| K=1, one candidate per iteration | 0.1435 | 68,900 / 167,242 / 259,696 / 367,802 | 2.20 | 1.55 | 63.5 us | 138.2 us | 1.7 / 0.7 percent |
| K=1, four per iteration | 0.1122 | 70,913 / 160,540 / 220,859 / 283,370 | 1.77 | 1.38 | 60.4 us | 107.5 us | 3.4 / 0.7 percent |
| K=8, four per iteration | 0.1012 | 81,280 / 148,807 / 198,013 / 250,775 | 1.69 | 1.33 | 56.3 us | 94.2 us | 4.6 / 1.0 percent |

- All 2,048 warps are resident and start together (about 14 per SM).
- The tail is long: at K=1 the median warp ends at 46 percent of the kernel, and only 293 of 2,048 warps are still resident at 60 percent. At K=8: 959 at 60 percent, 95 at 80.
- A warp's duration follows its longest query: correlation with the largest session count of its 32 lanes 0.91 to 0.95, with the largest neighbor count 0.86 to 0.91. Median of that maximum 37 sessions, largest 100 (K=1).
- So there is a real straggler tail. A query cannot be split, so dynamic chunking can only move work between warps, not shorten the longest query.

Predictions: 1 held (all warps start together), 3 held (under 5 percent in the last 20 percent), 4 held (correlation above 0.7), p95 / median held at K=1, missed slightly at K=4 and K=8 (1.38, 1.33 against 1.4 to 2.5); 2's max / median at least 2.5 missed (1.69 to 2.20).

## 2. (a) persistent warps: built, NOT measured
The first stage 0 run of the persistent kernel (4 warps sharing 16 chunks of 32 queries, no traversal instruction in the binary) faulted with an illegal memory access. By the stop at first fault rule no further GPU launch was made. GPU 1 was idle with no process afterwards.
Cause, found by decoding the faulted binary (CPU only): the chunk head computed the out pointer before the lane record pointer. Both address multiplies take their multiplier (4) from R5, and the first one writes R4:R5, so the second multiplied by the high word of the out pointer. That is a wild address, which matches the illegal access.
A second weakness in the same binary: the added atomic and shuffle had a 2 cycle stall and were each directly followed by a wait on their scoreboard, which can pass too early (F691). An earlier version of this file named that as the likely cause; the register order is the certain one.
Fixed: R5 is set to 4 in every chunk and the lane pointer is computed first; stall 6 on the atomic and shuffle; both instructions now come from the EoSS encoder (bit identical to the compiler's below the control word). Checker rules for layouts with a `warp` entry only (W1 to W6): the faulted binary is refused (W3, W5), the fixed build passes at stage 0 and 1. The fixed build has NOT run on the GPU.
On 198 earlier builds the old and new checker gave identical output, all pass (compared before W5, which is also inside the `warp` branch).

(b) prefetch and (c) shared candidate verification: not built.
