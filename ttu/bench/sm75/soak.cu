// Three minute plain CUDA soak at locked clocks (no TTU): every SM runs FFMA chains; after each launch a witness reads clock64 against globaltimer.
//   soak OUT.csv [SECONDS]        (OUT opened with "wx": never overwrites)
// One row per launch: seconds since start, launch ms, witness GHz of the slowest and fastest SM over the launch, and the largest gap between two globaltimer reads
// of block 0 thread 0 (a gap far above a loop iteration means the GPU ran something else, for example display work).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long ck() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }

__global__ void k_soak(unsigned long long *o, float *sink, unsigned long long ns) {
    float a = threadIdx.x + 1.f, b = 0.5f, c = blockIdx.x + 1.f, d = 0.25f;
    unsigned long long g0 = gt(), c0 = ck(), g = g0, p = g0, mx = 0;
    while (g - g0 < ns) {
        for (int i = 0; i < 64; ++i) { a = fmaf(a, 0.999f, b); b = fmaf(b, 0.998f, c); c = fmaf(c, 0.997f, d); d = fmaf(d, 0.996f, a); }
        g = gt(); if (g - p > mx) mx = g - p; p = g;
    }
    unsigned long long c1 = ck(), g1 = gt();
    if (a + b + c + d == 12345.f) sink[0] = a;
    if (threadIdx.x == 0) { unsigned long long *r = o + 3 * blockIdx.x; r[0] = c1 - c0; r[1] = g1 - g0; r[2] = mx; }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: soak OUT.csv [SECONDS]\n"); return 2; }
    FILE *f = fopen(argv[1], "wx"); if (!f) { perror(argv[1]); return 2; }
    double secs = argc > 2 ? atof(argv[2]) : 180;
    int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    int nb = 4 * nsm;   // four blocks of 256 threads per SM
    unsigned long long *d; float *sink; CK(cudaMalloc(&d, 3 * nb * 8)); CK(cudaMalloc(&sink, 4));
    std::vector<unsigned long long> h(3 * nb);
    fprintf(f, "t_s,launch_ms,ghz_min,ghz_max,max_gap_ns_b0\n");
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        auto a = std::chrono::steady_clock::now();
        k_soak<<<nb, 256>>>(d, sink, 100000000ull); CK(cudaDeviceSynchronize());
        auto b = std::chrono::steady_clock::now();
        CK(cudaMemcpy(h.data(), d, 3 * nb * 8, cudaMemcpyDeviceToHost));
        double lo = 1e9, hi = 0; for (int i = 0; i < nb; ++i) { double g = (double)h[3 * i] / (double)h[3 * i + 1]; if (g < lo) lo = g; if (g > hi) hi = g; }
        double t = std::chrono::duration<double>(b - t0).count();
        fprintf(f, "%.3f,%.3f,%.6f,%.6f,%llu\n", t, std::chrono::duration<double, std::milli>(b - a).count(), lo, hi, h[2]); fflush(f);
        if (t >= secs) break;
    }
    fclose(f); return 0;
}
