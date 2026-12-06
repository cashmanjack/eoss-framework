# Predictions: clock, power and energy per query of sustained TTU runs (2026-12-06, triton, GPU 1, RTX 6000 Ada, 300 W board; written before any build or run of this task)

Method (fixed now). Each workload runs the same launch back to back for about 3 s (light kernels: setup3 --energy 3, NVML total energy counter; whole searches: repeated e2e searches in one process for 5 s or more). nvidia-smi samples SM clock and board power every 20 ms in the same time (samples with utilization above 0; first 25 percent and last 5 percent dropped). Idle power: nvidia-smi samples over 4 s with nothing running, before each workload. Energy per query = energy over the window / queries completed, gross (board) and net of idle power. Every launch's rays or answers are compared with OptiX (light kernels) or CPU (kNN exactness) as before; stage gate and hit and miss rays first. Light kernel = TPCFast_1's `new` build (one 16 byte record per ray), all 142 SMs, 20 warps, 64 rounds, scene soup:100000, rays: random (make_rays), split by OptiX's answer into hit rays (all hit) and miss rays (all miss); coherent miss = one miss ray repeated by every lane. Radius search = our rehosted search (rtnn_host, fix 3 build of F544, 4 warps per block), Porto 1M (65,536 queries, radius 3e-5) and uniform 262,144 points as queries, with a new `--sustain S` option in the host (repeat the same launch, no TTU change). kNN = our exact growing radius kNN (Knn_3 end to end, K 16, Porto 1M with 65,536 queries and uniform 262,144), whole search repeated, including host steps. Plain CUDA grid search for comparison: none known in the repo except the host's CPU reference (rtnn_host.cu); to be confirmed by search before saying so.

## Predictions (chance in brackets)
- E1: sustained SM clock of every light kernel workload is 2,550 to 2,685 MHz, no workload below 2,400. (60)
- E2: idle board power 15 to 40 W. (65)
- E3: board power, light kernel on 142 SMs: coherent miss 200 to 290 W, random miss 160 to 260 W, random hit 160 to 260 W; coherent miss above both random ones. (45 for the ordering)
- E4: gross energy per ray: coherent miss 15 to 60 nJ, random miss and random hit 40 to 200 nJ (the random rate on 142 SMs is 3,000 to 7,000 rays/us, F588 gave 1,741 on 35 SMs); random hit above random miss. (40)
- E5: radius search (Porto, 65,536 queries): board power 100 to 220 W, lower than the light kernels (the traversal waits on callbacks and loads); energy per query 0.2 to 5 microjoules gross. (40)
- E6: kNN whole search: power 80 to 200 W (host steps and tree builds leave the GPU idle part of the time); energy per query higher than the radius search by 3 to 30 times (rounds, builds). (40)
- E7: net energy per query (above idle) is 70 to 95 percent of the gross one for every workload except whole kNN searches (idle fraction larger). (50)
- E8: no wrong ray or answer, no fault, no hang in any run. (90)

## Decision rules fixed now
- Clock reported as median of the kept samples with min to max; "throttled" only if the median is below 2,500 MHz while power is at or above 290 W.
- A workload whose sustained rate (rays or searches per second over the loop) is more than 10 percent below the single launch median is reported with both, and the energy per query uses the loop rate.
- Plain CUDA grid search: "none in the repo" is stated only after a search of ttu/, model/ and the thirdparty builds; if none, skipped as the request says.
