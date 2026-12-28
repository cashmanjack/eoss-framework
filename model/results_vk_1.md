# Vulkan compute ray query radius search against OptiX and our RT unit kernel (2026-12-28, triton GPU 1 RTX 6000 Ada, driver 580.196.11, Vulkan 1.4.312)
Predictions: predictions_vk_1.md (committed first; one sentence about the timestamps in it is garbled, the timing is around the dispatch only, the output clear is outside, as in the other timings). Code: ttu/bench/Vk_1 (rq.comp, vk_radius.cpp, run.py). glslang from the Khronos source (commit 75ba47b) built in user space outside the repo. GPU 1 chosen by UUID, nvidia-smi compute list empty before every run. Raw (private): /local/scratch/a/cashman3/raw/vk1.
The program: AABB BLAS (each point +- r, Morton order as the unit kernel's host), one identity instance TLAS, a compute shader with one invocation per query: a zero length ray (+x, tmax 1e-16) with rayQueryEXT, the distance test in the shader, count and ids to the same output layout (cap words per query) as the OptiX program.
**Tiny test first: 1,024 points, 256 queries, r 0.1 against the CPU lists: 256 of 256 exact (it first crashed on a null function pointer, vkGetBufferDeviceAddressKHR without the extension; fixed to the core entry point).**
Both inputs as SwHw_1: uniform 262,144 points = queries, r 0.021 (10.9 neighbors per query); Porto 1M points, 65,536 queries, r 4.29e-6 (15.3). Every query of every Vulkan run exact against the CPU lists (3 processes per local size, 4 local sizes). Time = GPU timestamps around the dispatch, median of 10 warm dispatches, median of 3 processes. OptiX = our OptiX program (rtnn_dev.cu with -DNOCOUNT, no candidate counter), optix_ms of rtnn_host, median of 3 processes; its lists were not checked in these runs (--optix-only; the same tree and program were checked equal in SwHw_1). Our kernel = the best unit kernel of F751 on the same files, exact on every query.

| input | Vulkan ray query (best local size) | OptiX program | our RT unit kernel | Vulkan / OptiX | Vulkan / ours |
|---|---|---|---|---|---|
| uniform 262,144 | 0.4584 ms (32), 0.5850 (64), 0.5899 (128), 0.5967 (256) | 0.3327 | 0.2217 | 1.38 | 2.07 |
| Porto 1M / 65,536 | 0.2923 ms (32), 0.3012 (64), 0.2941 (128), 0.2955 (256) | 0.3696 | 0.0922 | 0.79 | 3.17 |
Acceleration structure: Vulkan BLAS 9,809,792 bytes (uniform), 37,416,064 (Porto): the same sizes as OptiX's GAS (9.8 MB, 37.4 MB).

## Reading
- Ray queries work on this machine and give the exact lists. In time Vulkan is 1.38 times slower than our OptiX program on uniform points and 1.27 times faster on Porto; both pay a shader round trip per AABB candidate.
- Our RT unit kernel is 2.07 and 3.17 times faster than the Vulkan version. It does not go through a shader per candidate.
- Local size matters on uniform (32 is 22 percent faster than 64 to 256) and not on Porto (spread 3 percent).

## Predictions scored
V0, V1 held. V2: uniform 1.0 to 1.8 held (1.38); Porto 1.0 to 1.8 MISSED (0.79, Vulkan faster). V3: uniform 1.4 to 2.5 held (2.07); Porto 1.5 to 3.0 MISSED just above (3.17). V4 held (equal). V5 MISSED on uniform (22 percent), held on Porto.
## Limits
One GPU, one driver; the OptiX number is our NOCOUNT reference program, not a tuned application; one shader (no persistent invocations or sorted queries); the OptiX lists were not re-checked in these runs.
