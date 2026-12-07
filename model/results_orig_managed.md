# Results: the original TrueKNN and CUDA managed memory (2026-12-06, triton, RTX 6000 Ada GPU 1; no predictions file: a measurement of third party code as written, stated so it is not mistaken for a predicted result)
Program: vani-nag/OWLRayTracing d50b109, samples/s01-trueknn (third party, source and build kept in /var/tmp/cashman3_tk, never in git). Built with the three library fixes of ttu/bench/Orig_1/build.py (CUDA 12.8 build compatibility only); the program's own code, stop rule and timers unchanged (the build's observer line only runs if NBOUT is set and was not set). OptiX only, no TTU instruction. The earlier tethys build sits on that machine's local disk, so this is a fresh build on triton.
## Does it use managed memory for the neighbor buffer? Yes.
- hostCode.cpp line 162: `frameBuffer = owlManagedMemoryBufferCreate(context, OWL_USER_TYPE(neighbors[0]), neighbors.size(), neighbors.data())`. OWL implements it with cudaMallocManaged (owl/DeviceMemory.h line 58). The buffer holds one 24 byte record per point per neighbor (n x K x 24 bytes: 19.2 MB for 50,000 points and K 16, 192 MB for 500,000 points and K 16, 60 MB for 500,000 and K 5). The spheres buffer is a plain device buffer.
- nsys CUDA API trace of the run: 9 cudaMallocManaged calls (the frame buffer and OWL's own).
- Access pattern: the kernel writes the buffer; after every round the host reads `fb[j*K].numNeighbors` of the points in order until it finds one that still needs neighbors, so the pages of the buffer move between host and device. No prefetch or memory advise calls anywhere in the program.
## Time, the program's own timers, one cold process each, 5 processes per row, no dump, GPU 1 (RTX 6000 Ada, Linux, driver 580.196.07, CUDA 12.8)
Start radius = the program's estimator (README: random_sample.py: 100 random sample points, nearest other sample point, smallest distance over the sample; the script as shipped indexes columns 1 to 3 of a 1 neighbor query and would fail, so the intended 4 neighbor version is used, seed 1, scipy kd tree instead of sklearn ball tree).
| data (3D) | n | K | start radius | rounds | True KNN time (median of 5, min to max) | total with build |
|---|---|---|---|---|---|---|
| KITTI drive 0001 velodyne, first points | 50,000 | 16 | 0.1134 | 8 | 0.0256 s (0.0255 to 0.0257) | 0.0289 s |
| KITTI, same drive | 500,000 | 16 | 0.1392 | 8 | 0.2307 s (0.2299 to 0.2423) | 0.2358 s |
| Porto taxi (porto1m.csv, z = 0), first points | 500,000 | 16 | 0.000369 | 9 | 0.1754 s (0.1748 to 0.1763) | 0.1807 s |
| Porto, same | 500,000 | 5 | 0.000369 | 8 | 0.0701 s (0.0691 to 0.0710) | 0.0756 s |
First round of the 50,000 point KITTI run: 0.0079 s (round times 7.9, 5.6, 1.1, 1.2, 1.6, 2.3, 1.1, 4.7 ms). The run does NOT reach 120 s for one round, or for the whole search; wall time of a process including setup 0.37 s.
## Unified memory page faults (nsys 2024.6.2, --cuda-um-cpu-page-faults --cuda-um-gpu-page-faults, K 16, one profiled process each; profiling slows nothing noticeably: True KNN 0.26 s on KITTI 500K)
| data | n | CPU page faults | GPU page faults | host to device MB | device to host MB |
|---|---|---|---|---|---|
| KITTI | 50,000 | 67 | 149 | 0.9 | 20.1 |
| KITTI | 500,000 | 815 | 576 | 89.1 | 281.1 |
| Porto | 500,000 | 1,020 | 651 | 158.8 | 350.8 |
## What this says and does not say
- The managed buffer is real, and on this machine it costs little: hundreds of faults and a few hundred MB moved over a run of 0.03 to 0.26 s. Not a 120 s effect.
- Tethys's 0.93 s on Porto 1M (K 5) and these numbers are the same kind of run (own timers, same original source, same fixes), so the program as written is not slow here for 50,000 to 1,000,000 points at K 5 to 16.
- Not tested, so not claimed: why Fouad's run did not finish one round in 120 s. Possible differences, untested: a GPU or OS without hardware page fault migration (on those, a managed buffer is moved as a whole at every launch and host access), a start radius so large that the first round is all pairs (50,000 x 50,000 candidates), or a different program version. Next step if wanted: ask for his command line, start radius, GPU and OS.
- Raw: notes/orig2/time_*.json (timers), nsys reports in /dev/shm/orig2/nsys (private, not kept). The exactness of the original (its stop rule) is a separate question (F-series on TrueKNN exactness); these runs did not check answers.
