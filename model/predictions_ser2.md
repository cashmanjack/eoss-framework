# Predictions: the reorder routine (2026-12-04, triton, GPU 1, written before the new code read)
Known going in: the cached reorder raygen is split into states with pack and restore functions and holds no TTU instruction; absolute calls in the 2026-12-03 live image point below the window read then. Code read only: one OptiX launch per pipeline, memdump with one more 64 KB window. No TTU code of ours.
Q1 The call targets below the old window are readable in the new one and belong to code only the reorder pipeline calls. (55 percent)
Q2 Neither the routines that code consists of, nor anything reachable from them by direct calls, holds a TTU instruction. (80 percent)
Q3 Every TTU instruction in the larger window again lies in the traversal group or the shorter 7 instruction sequence. (70 percent)
