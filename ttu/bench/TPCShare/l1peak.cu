// L1 hit throughput of one SM (plain CUDA, no TTU): the peak the T9 traversal traffic is compared with.
//   l1peak SM MODE     MODE 4: lane i loads 16 B at 16 i (512 B per warp load, full sectors)
//                      MODE 1: every lane loads the same 16 B (one sector per warp load)
//                      MODE 2: every lane loads the same 4 B (highest request rate)
//                      MODE 3: lane i loads 4 B at 4 i (128 B per warp load)
// 32 warps on SM, each 4,000 rounds of 8 independent ld.global.ca float4 from a 4 KB buffer. Prints span cycles and warp loads.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define ROUNDS 4000
__global__ void l1peak(unsigned sm, int mode, const float4 *buf, unsigned long long *t, float *sink)
{
    unsigned me; asm volatile("mov.u32 %0, %smid;" : "=r"(me));
    if (me != sm) return;
    const unsigned lane = threadIdx.x & 31, off = mode == 4 ? lane : 0;
    float acc = 0;
    atomicMin(&t[0], (unsigned long long)clock64());
    for (unsigned r = 0; r < ROUNDS; ++r) {
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            const float4 *p = buf + ((mode == 4 ? k * 32 : ((r + k) & 7) * 32 + k) + off) % 256;
            float a, b, c, d;
            if (mode == 2 || mode == 3) {
                const float *q = (const float *)p + (mode == 3 ? lane : 0);
                asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(a) : "l"(q)); acc += a;
            } else {
                asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "l"(p));
                acc += a + b + c + d;
            }
        }
    }
    atomicMax(&t[1], (unsigned long long)clock64());
    if (acc == 12345.f) *sink = acc;
}
int main(int argc, char **argv)
{
    if (argc != 3) { fprintf(stderr, "l1peak SM MODE(1..4)\n"); return 2; }
    const unsigned sm = atoi(argv[1]); const int mode = atoi(argv[2]);
    float4 *buf; unsigned long long *t; float *sink;
    CK(cudaMalloc(&buf, 4096)); CK(cudaMemset(buf, 0, 4096)); CK(cudaMalloc(&t, 16)); CK(cudaMalloc(&sink, 4));
    unsigned long long h[2] = {~0ull, 0};
    CK(cudaMemcpy(t, h, 16, cudaMemcpyHostToDevice));
    l1peak<<<142, 1024>>>(sm, mode, buf, t, sink); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, t, 16, cudaMemcpyDeviceToHost));
    printf("{\"sm\": %u, \"mode\": %d, \"span\": %llu, \"warp_loads\": %d}\n", sm, mode, h[1] - h[0], 32 * ROUNDS * 8);
}
