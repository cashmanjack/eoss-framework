# Prior mapping changes, one at a time: predictions (2026-12-04, tethys, RTX 4090 GPU 1; written before any run)

## RT-BarnesHut (measure only, no change): one force step, 100,000 and 1,000,000 bodies, stock binary, program timers plus nsys
- H1: the GPU force launch is under 5 percent of process wall time at both sizes. (80 percent)
- H2: CPU work (input parsing, sort, tree build, depth first and rope setup) is over half of wall time at 1,000,000 bodies. (70 percent)
- H3: at 100,000 bodies fixed OptiX/OWL setup (context, module, pipeline) is the largest single part. (60 percent)

## RTNN: probe free base (upstream plus compatibility edits, a launch timer, an output check after all timers) against one change at a time
Radius search, K 5 and 50, uniform 1M and Porto 1M at r99, and u100000 at 0.05, K 50. Two configurations: flags of the earlier runs (-p 0 -s 0 -m 0 -d 0) and program defaults (partitioning on).
- O1: with -p 0 (one batch, one search launch per process) allocating once changes the program's total by less than 3 percent. (80 percent)
- O2: with defaults (several batches) it lowers the total by the repeated pinned allocations, but by less than 15 percent. (50 percent)
- F1: fast trace lowers the search launch time by less than 10 percent on custom primitives. (70 percent)
- F2: fast trace raises the "create and upload geometry" time, and total time changes by less than 5 percent. (60 percent)
Output check: per query neighbour counts equal in all builds; sets equal for queries below K; no neighbour outside the radius.
