# Predictions: where the rehosted kernel's extra time goes (2026-12-04, triton, GPU 1, written before these runs)
Known going in (F502): 1.37 (C3) and 1.71 (BIG) times OptiX's launch time; sessions 46 to 47 percent of loop cycles, inline distance test about a third, rest 21 percent; lane efficiency about 0.62; the kernel declares 128 registers per thread.
Driver ttu/bench/Prof_1/run.py: timing at 4, 8, 16 warps per block (the timing build), ncu (work, issue stalls, memory) for ours, the harness's OptiX launch and the RTNN program (radius mode, no sort, no partition).
P1 The timing ratios of F502 reproduce within 15 percent. (80 percent)
P2 We keep fewer warps resident per SM than OptiX: at most 0.6 of OptiX's average on BIG. (70 percent)
P3 We execute at least 1.3 times as many thread instructions per query as OptiX. (60 percent)
P4 16 warps per block is faster than 8 on BIG by at least 10 percent. (40 percent)
P5 Our L1 or L2 traffic per query is at least 1.5 times OptiX's (record reloads, output stores). (50 percent)
This is a profile: fixes are proposed, not implemented.
