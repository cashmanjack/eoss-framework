// L1 hit throughput of one SM (plain CUDA, no TTU): the peak the T9 traversal traffic is compared with.
//   l1peak SM MODE     MODE 4: lane i loads 16 B at 16 i (512 B per warp load, full sectors)
//                      MODE 1: every lane loads the same 16 B (one sector per warp load)
//                      MODE 2: every lane loads the same 4 B (highest request rate)
//                      MODE 3: lane i loads 4 B at 4 i (128 B per warp load)
// 32 warps on SM, each 4,000 rounds of 8 independent ld.global.ca float4 from eight 4 KB sets in turn. Prints span cycles and warp loads.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define ROUNDS 4000
template <int MODE>
__global__ void l1peak(unsigned sm, unsigned step, const float4 *buf, unsigned long long *t, float *sink)
{
    unsigned me; asm volatile("mov.u32 %0, %smid;" : "=r"(me));
    if (me != sm) return;
    const unsigned lane = threadIdx.x & 31;
    // addresses fixed before the loop, one independent load instruction each, no arithmetic on the results inside the loop (the results are only summed, so the loads stay)
    const float4 *p4 = buf + (MODE == 4 ? lane : 0);
    const float *p1 = (const float *)buf + (MODE == 3 ? lane : 0);
    float x = 0, y = 0, z = 0, w = 0, acc = 0;
    atomicMin(&t[0], (unsigned long long)clock64());
    for (unsigned r = 0; r < ROUNDS; ++r) {
        const float4 *q4 = p4 + ((r * step) & 7) * 256;      // eight 4 KB sets in turn, step known only at run time: no load can be hoisted or reused
        const float *q1 = p1 + ((r * step) & 7) * 1024;
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            if (MODE == 2 || MODE == 3) { asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(x) : "l"(q1 + 32 * k)); acc += x; }
            else { asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(q4 + 32 * k)); acc += x + y + z + w; }
        }
    }
    atomicMax(&t[1], (unsigned long long)clock64());
    if (acc == 12345.f) *sink = acc;
}
int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "l1peak SM MODE(1..4)\n"); return 2; }
    const unsigned sm = atoi(argv[1]); const int mode = atoi(argv[2]); const unsigned step = argc > 3 ? atoi(argv[3]) : 1;
    float4 *buf; unsigned long long *t; float *sink;
    CK(cudaMalloc(&buf, 32768)); CK(cudaMemset(buf, 0, 32768)); CK(cudaMalloc(&t, 16)); CK(cudaMalloc(&sink, 4));
    unsigned long long h[2] = {~0ull, 0};
    CK(cudaMemcpy(t, h, 16, cudaMemcpyHostToDevice));
    if (mode == 1) l1peak<1><<<142, 1024>>>(sm, step, buf, t, sink); else if (mode == 2) l1peak<2><<<142, 1024>>>(sm, step, buf, t, sink);
    else if (mode == 3) l1peak<3><<<142, 1024>>>(sm, step, buf, t, sink); else if (mode == 4) l1peak<4><<<142, 1024>>>(sm, step, buf, t, sink); else return 2;
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, t, 16, cudaMemcpyDeviceToHost));
    printf("{\"sm\": %u, \"mode\": %d, \"span\": %llu, \"warp_loads\": %d}\n", sm, mode, h[1] - h[0], 32 * ROUNDS * 8);
}
