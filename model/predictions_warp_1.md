# Predictions: Warp_1, straggler warps and three kernel changes on the Porto radius search (triton GPU 1, RTX 6000 Ada, before any build or run, 2026-12-09)

Workload: Porto 1M points, 65,536 queries, r 4.29e-6 of the data range (F730 input), 256 blocks of 8 warps, one query per lane. Baselines (F730, same input): K=1 one candidate per iteration 0.145 ms,
K=1 four per iteration 0.114 ms, K=8 four per iteration 0.102 ms.

Profile (existing kernel plus a clock read at start and end):
1. All 2,048 warps start within 10 percent of the kernel time of each other (75): everything is resident at once.
2. Per warp duration (end minus start): max over median at least 2.5 (70), p95 over median 1.4 to 2.5 (60).
3. Fewer than 5 percent of warps are still running during the last 20 percent of the kernel (65).
4. The slowest 5 percent of warps are the ones with the most sessions (their maximum lane): correlation of warp duration with its largest session count above 0.7 (75).

(a) persistent warps taking query chunks from an atomic counter:
5. Speedup over the same kernel without it is at most 1.10 at K=1 and at K=8 (70). A query cannot be split, so the longest chunk bounds the kernel.
6. It is slower at 16 or more warps per block than the best persistent setting (50). The best setting uses chunks of 32.

(b) prefetch of the next pending node before the candidate loop:
7. Speedup between 0.95 and 1.05 over (a) at both K (75). The GAS (20 MB) fits in the 96 MB L2, and the node the next session needs first is not known to the SM.

(c) candidate runs verified by all 32 lanes from a shared memory buffer:
8. Exact on every query (80 for the first correct build to be reached without a design change).
9. K=1: slower than (a+b), 0.7 to 1.0 times its speed (65): runs are short, and the append, the drain and one atomic per neighbor cost more than the idle lanes they save.
10. K=8: 0.9 to 1.2 times (a+b) (60).
11. No step reaches 1.3 times over F730's best (0.102 ms) (75).
