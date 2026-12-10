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

## 2. Timing method for sections 3 to 5
Unprofiled builds. Each number is the median over 3 processes of the median of 10 launches (warm GPU). All 65,536 queries exact against the CPU neighbor list in every process; every build passed check_seq, the stage 0 gate, then one warp hit and miss.
Plain = one query per lane, 256 blocks of 8 warps (the F730 kernel). "x4" = four candidates per iteration, as in F730's best.

## 3. (a) persistent warps taking chunks of 32 queries from an atomic counter
| warps per block x blocks | K=1, one per iteration | K=1, x4 | K=8, x4 |
|---|---|---|---|
| plain | 0.1435, 0.1446 | 0.1135, 0.1144, 0.1138 | 0.1003, 0.1012, 0.1003 |
| 4 x 142 | 0.1917 | 0.1398 | 0.1203 |
| 8 x 142 | 0.1464 | 0.1069 | 0.0918 |
| 12 x 142 | 0.1353, 0.1336 | 0.0993, 0.1007 | 0.0880, 0.0870 |
| 14 x 142 | 0.1248 | 0.0912, 0.0922 | **0.0812, 0.0809** |
| 16 x 128 | 0.1275 | 0.0942 | 0.0828 |

(Several values in a cell are separate sessions.) Best against plain in the same session: K=1 1.16x, K=1 x4 1.23 to 1.25x, K=8 1.24x. The gain depends on the shape: at 4 warps per block it is slower than plain. 16 warps on 142 blocks needs more threads than there are queries and was refused by the host before launch.

## 4. (b) prefetch of the next pending node (CCTL.E.PF1 after each session)
The first node entry of the two words from TTULD 0x3C0, prefetched only if its address is inside our own GAS. A counting build checked the reading of the word: every node address seen was in range (4.35 per query, against 11.95 sessions, so at most that share of sessions prefetches).

| kernel | without | with | speed with / without |
|---|---|---|---|
| plain K=1 | 0.1446 | 0.1492 | 0.97 |
| plain K=1 x4 | 0.1144 | 0.1178 | 0.97 |
| plain K=8 x4 | 0.1012 | 0.1077 | 0.94 |
| (a) 12 x 142 K=1 | 0.1336 | 0.1402 | 0.95 |
| (a) 12 x 142 K=1 x4 | 0.1007 | 0.1044 | 0.96 |
| (a) 12 x 142 K=8 x4 | 0.0870 | 0.0916 | 0.95 |

Slower in all six. Why was not measured.

## 5. (c) sessions append candidate runs to a shared memory buffer; all 32 lanes drain it
Per chunk: a traversal phase in which the session loop only appends (point pointer, count, lane), a drain phase after the warp reconverges (one entry per lane, one atomic per neighbor), repeated by a warp vote while any lane has traversal left. Buffer E entries per warp; lanes leave the loop at E - 64. On top of (a), 142 blocks, x4.

| build | warps per block | K=1 | K=8 |
|---|---|---|---|
| (a) alone, same session | 14 | 0.0922 | 0.0809 |
| (a)+(c), E=320 | 8 | 0.1106 | 0.0983 |
| (a)+(c), E=320 | 12 | 0.1044 | 0.0964 |
| (a)+(c), E=320 | 14 | 0.1075 | 0.0923 |
| (a)+(c), E=192 | 14 | 0.1064 | 0.0901 |
| (a)+(b)+(c), E=320 | 14 | 0.1101 | 0.0947 |
| (a)+(c), E=96 (first run, exercises many phases) | 8 | not run | 0.1009 |

Exact, but 0.85 to 0.90 times the speed of (a) alone (E 192 to 320, 14 warps). Why it loses was not measured. Candidates: the shared memory taken from the SM's L1 (about 47 KB per block at 14 warps), the serialized atomic per neighbor, and the point tests no longer running while other lanes are in the traversal unit. Lane occupancy inside the drain was not measured either, so "the 32 lanes are now full" is not a finding.

## 6. Summary against the earlier numbers (Porto 1M, 65,536 queries, RTX 6000 Ada)
OptiX 0.386 ms and the software walk 0.207 ms are from F727's session on the same input, not re run here; both are K=1.

| step (best, K=8 x4) | ms | over K=1 rehosted (0.145) | over F730 best (0.102) | over OptiX (0.386) | over software walk (0.207) |
|---|---|---|---|---|---|
| (a) 14 x 142 | 0.0809 | 1.79 | 1.26 | 4.8 | 2.6 |
| (a)+(b) 12 x 142 | 0.0916 | 1.58 | 1.11 | 4.2 | 2.3 |
| (a)+(c) 14 x 142, E=192 | 0.0901 | 1.61 | 1.13 | 4.3 | 2.3 |
| (a)+(b)+(c) 14 x 142, E=320 | 0.0947 | 1.53 | 1.08 | 4.1 | 2.2 |

The hosts fill the output buffer before every timed launch, as in F730 (F723, F724).

## 7. Predictions (model/predictions_warp_1.md)
- 5 missed: (a) gives 1.16 to 1.25x, I said at most 1.10.
- 6 held in part: 16 warps (on 128 blocks) is slightly slower than 14; other chunk sizes were not tried.
- 7 mostly held: (b) 0.94 to 0.97 (said 0.95 to 1.05).
- 8 held: (c) exact on its first GPU run.
- 9 and 10 held as written, against (a)+(b): 0.95 and 0.97. Against (a) alone at 14 warps (c) is 0.85 to 0.90.
- 11 held: best step 1.26x over 0.102 ms, under 1.3.

## 8. Faults and fixes
- First stage 0 of the persistent kernel: illegal memory access (plain CUDA). Cause, from decoding the faulted binary: both address multiplies take their multiplier from R5 and the first writes R4:R5, so the second used the out pointer's high word. Fixed and given a rule (W5). A second weakness, a wait directly after a 2 cycle stall (F691), fixed too. Rerun with Jack's approval: passed. No fault or hang since.
- Caught on the CPU before any run: the drain build first computed the warp's shared memory region from R0, the thread number across the launch, instead of R3, the thread number in the block. It would have faulted.

## 9. Checker changes (ttu/harness/setup3/check_seq.py)
New rules only for layouts with a `warp` entry (W1 to W6), `pf` (P1 to P4) or `dec` (D1 to D9); for `dec` the rules that describe the inline test loop are switched off. On 219 earlier builds (all without the pf and dec options) the checker in the previous pushed commit and the new one give identical output, all pass.
