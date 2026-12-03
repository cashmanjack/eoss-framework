// Plain CUDA (no TTU): which SMs share a clock64 counter (one per GPC, Finding 65). One block per SM; all wait for the same global timer tick, then read clock64.
#include <cuda_runtime.h>
#include <cstdio>
__global__ void k(unsigned long long *o, unsigned *sm, unsigned long long t)
{
    if (threadIdx.x) return; unsigned long long g, c; unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); } while (g < t);
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); o[blockIdx.x] = c; sm[blockIdx.x] = s;
}
__global__ void now(unsigned long long *g) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*g)); }
int main()
{
    unsigned long long *o, *g, ho[142], t; unsigned *s, hs[142];
    cudaMalloc(&o, sizeof ho); cudaMalloc(&s, sizeof hs); cudaMalloc(&g, 8);
    for (int rep = 0; rep < 3; ++rep) {
        now<<<1, 1>>>(g); cudaMemcpy(&t, g, 8, cudaMemcpyDeviceToHost);
        k<<<142, 1024>>>(o, s, t + 20000000ull); if (cudaDeviceSynchronize() != cudaSuccess) return 2;
        cudaMemcpy(ho, o, sizeof ho, cudaMemcpyDeviceToHost); cudaMemcpy(hs, s, sizeof hs, cudaMemcpyDeviceToHost);
        for (int b = 0; b < 142; ++b) printf("%d %u %llu\n", rep, hs[b], ho[b]);
    }
    return 0;
}
