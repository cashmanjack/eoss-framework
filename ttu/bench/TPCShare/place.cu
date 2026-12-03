// TPC sharing study, test 1 (plain CUDA, no TTU): which SMs do launches of 1..16 blocks land on.
//   place OUT.json   For threads/block in {32, 1024} and g = 1..16: 10 launches; each block records %smid and its clock span (spins so all g are resident together).
#include <cuda_runtime.h>
#include <cstdio>
__global__ void k(unsigned *sm, unsigned long long *gt, unsigned long long spin)
{
    if (threadIdx.x == 0) { unsigned s; unsigned long long a, b; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); sm[blockIdx.x] = s;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a)); gt[2 * blockIdx.x] = a; do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); } while (b - a < spin); gt[2 * blockIdx.x + 1] = b; }
}
int main(int argc, char **argv)
{
    FILE *f = fopen(argv[1], "wx"); if (!f) { perror("out"); return 2; }
    unsigned *d, h[16]; unsigned long long *t, ht[32];
    cudaMalloc(&d, sizeof h); cudaMalloc(&t, sizeof ht);
    fprintf(f, "[");
    const int th[2] = {32, 1024}; bool first = true;
    for (int ti = 0; ti < 2; ++ti) for (int g = 1; g <= 16; ++g) for (int rep = 0; rep < 10; ++rep) {
        cudaMemset(d, 0xff, sizeof h); k<<<g, th[ti]>>>(d, t, 5000000ull);
        if (cudaDeviceSynchronize() != cudaSuccess) return 3;
        cudaMemcpy(h, d, g * 4, cudaMemcpyDeviceToHost); cudaMemcpy(ht, t, g * 16, cudaMemcpyDeviceToHost);
        unsigned long long ls = 0, fe = ~0ull; for (int b = 0; b < g; ++b) { if (ht[2 * b] > ls) ls = ht[2 * b]; if (ht[2 * b + 1] < fe) fe = ht[2 * b + 1]; }
        fprintf(f, "%s\n{\"threads\": %d, \"blocks\": %d, \"rep\": %d, \"overlap\": %d, \"sm\": [", first ? "" : ",", th[ti], g, rep, ls < fe); first = false;
        for (int b = 0; b < g; ++b) fprintf(f, "%s%u", b ? ", " : "", h[b]);
        fprintf(f, "]}");
    }
    fprintf(f, "\n]\n"); fclose(f); return 0;
}
