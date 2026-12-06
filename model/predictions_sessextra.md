# Predictions: extra sessions per ray (F649 anomaly) and leaf slot cost on all SMs (2026-12-05, tethys, RTX 4090 GPU 1; written before any code or GPU run of these tasks)

What can be observed. OptiX's own sessions are invisible (no NVBit, no ncu per instruction counts for them). What OptiX shows per ray is its intersection program call log
(setup3 islog: number of calls and the primitive indices, first 64). Our side: setup3's host driven resume path (one session per round, tmax unchanged, no commit = the
--nocommit loop kernel's semantics) gives per ray the number of sessions and the candidate answers; the --cands mode (one warp) logs the raw answer words of every session.
So "compare with OptiX" means: candidates per ray and their order against OptiX's call log, and sessions per ray against our loop kernel; OptiX's own session count per ray stays unobserved
(the extra sessions could be ours only, or OptiX's too; I cannot tell which from OptiX's side without a counter).

Setup: F649's tree and queries (uniform 1M points, boxes point +- K 5 radius, 40,960 distinct point queries, +z, leaf fraction 1). Same build recipe as LeafSlot_1.

## Task 1
- S1: per ray, the host driven resume path takes the same number of sessions as the loop kernel (nocommit build, per ray rounds). (85 percent)
- S2: our candidate answers per ray are the same primitives in the same order as OptiX's intersection calls, for at least 99 percent of rays (F500 had exact lists as sets). (70 percent)
- S3: every extra session (sessions above candidate answers plus one) is an answer with no candidate: an answer whose hit flag is 0 but whose pending entries are not empty. (55 percent)
  Alternatives: a candidate returned twice (15 percent), an answer with two candidates making sessions fewer than candidates, not more (that would give OptiX calls above our sessions; it does: 26.3 against 22.7 on the first 4,096 rays).
- S4: rays with 2 to 5 extra sessions are the rays whose CPU walk has more than three nodes pending at some point (F534's climb rule). (60 percent; checked with a stack depth walk of my own.)
- S5: OptiX makes more intersection calls than leaf slots per ray (about 1.16 primitives per slot, F650), and ours returns about one candidate per session, so candidates per ray equal in both. (65 percent)

## Task 2
Kernel: the F649 loop kernel (--nocommit, 16 byte record, no distance test, no per candidate store) on all SMs of GPU 1, 20 warps per SM, uniform 1M points, K 5 radius, fraction of leaf slots in reach 0, 0.5, 1,
queries in random order and in Morton order. Cycles per ray per SM = time x SM clock (nvidia-smi sampled) x SMs / rays.
- A1: slope all SMs, random order: 6 to 9 cycles per leaf slot per SM (one SM 6.9). (60 percent)
- A2: Morton order slope is below random order slope. (65 percent)
- A3: f = 0 (nodes only, 18.3 nodes) cycles per ray per SM within 20 percent of the one SM 59. (50 percent)
- A4: the f = 0.5 point lies within 5 percent of the f = 0 to 1 line. (70 percent)
