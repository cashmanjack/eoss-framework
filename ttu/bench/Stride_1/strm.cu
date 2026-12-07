// F679: plain CUDA kernel with setup3's pgstr addressing (no TTU code): 256 blocks x 384 threads, every lane its own 128 B line (16 B read, ld.global.cg),
// 32,768 lines at a stride of S lines, setup3's line hash. strm S ITERS. For ncu L2 slice counters.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
__global__ void k(const uint4 *buf, size_t stride, int iters, unsigned *sink) {
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (int it = 0; it < iters; ++it)
        for (int kk = 0; kk < 32; ++kk) {
            const unsigned L = ((unsigned)threadIdx.x * 7919u + (unsigned)kk * 4099u + (unsigned)it * 1021u + blockIdx.x * 37u) & ((1u << 15) - 1);
            const uint4 v = __ldcg(buf + ((size_t)L * stride * 8 + (threadIdx.x & 7)));
            acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w;
        }
    if (acc.x == 0xdeadbeef) sink[0] = acc.y;
}
int main(int argc, char **argv) {
    size_t S = atoi(argv[1]); int iters = atoi(argv[2]);
    uint4 *b; unsigned *sink; cudaMalloc(&b, (size_t)1 << 30); cudaMemset(b, 1, (size_t)1 << 30); cudaMalloc(&sink, 4);
    k<<<256, 384>>>(b, S, 2, sink); cudaDeviceSynchronize();      // warm
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
    k<<<256, 384>>>(b, S, iters, sink); cudaEventRecord(e1); cudaDeviceSynchronize();
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    printf("stride %zu lines: %.3f ms, %.2f G lines/s (%s)\n", S, ms, 256.0 * 384 * 32 * iters / ms / 1e6, cudaGetErrorString(cudaGetLastError()));
    return 0;
}
