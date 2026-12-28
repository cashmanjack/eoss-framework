# Vulkan compute ray query radius search against OptiX and our kernel (2026-12-28, triton RTX 6000 Ada; written before the first run of the Vulkan program)

Vulkan 1.4.312 with VK_KHR_ray_query and VK_KHR_acceleration_structure is listed for both GPUs (vulkaninfo). glslang built from the Khronos source in user space (commit 75ba47b, outside the repo). Program: ttu/bench/Vk_1 (rq.comp, vk_radius.cpp). GPU 1 selected by UUID (Vulkan ignores CUDA_VISIBLE_DEVICES), nvidia-smi compute process list empty before every run.
Same boxes (each point +- r, Morton sorted order as the unit kernel's host), same radius, same output (count, ids per query, cap words), a zero length ray (tmax 1e-16, direction +x) per query, the distance test in the shader as in the OptiX intersection program. Time = GPU timestamps around the output clear plus dispatch... no: around the dispatch only; the clear is outside the timestamps, as in the other timings.
Inputs: uniform 262,144 points = queries, r 0.021 (SwHw_1's files, 10.7 neighbours); Porto 1M points, 65,536 queries, r 4.29e-6 (15.3 neighbours). Compared with: our OptiX program (rtnn_dev.cu compiled with -DNOCOUNT, no candidate counter, the optix_ms of rtnn_host) and our best RT unit kernel (HwSw_2). Local size 32, 64, 128, 256 tried (the best of each reported).

- V0 first a tiny test (1,024 points, 256 queries, r 0.1) against the CPU lists: exact. If it is not, stop.
- V1 all queries exact against the CPU on both inputs (0 wrong).
- V2 time, Vulkan over our OptiX program: uniform 1.0 to 1.8, Porto 1.0 to 1.8 (same RT core, but a shader round trip per AABB candidate, as the OptiX intersection program).
- V3 time, Vulkan over our best unit kernel: uniform 1.4 to 2.5, Porto 1.5 to 3.0.
- V4 acceleration structure bytes within 0.5 to 2 times of OptiX's GAS (uniform 9.8 MB).
- V5 best local size within 15 percent of the others at 64 to 128.
