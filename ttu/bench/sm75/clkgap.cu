// Which clock moves, and who sees the periodic gap (plain CUDA, no TTU). One block of one thread per SM spins for a fixed number of clock64 cycles.
//   clkgap OUT.csv SECONDS CYCLES_PER_LAUNCH [THREADS FFMA]     (OUT opened "wx"; FFMA 1: every thread runs FFMA chains between timer reads, the soak's load)
// cyc_at_gap = the clock64 step across the same pair of reads as block 0's largest globaltimer gap.
// Row per launch: host CLOCK_MONOTONIC_RAW ns at launch call and after sync; over the SMs: clock64 cycles and globaltimer ns of block 0, min and max of cycles/ns,
// the largest gap between two globaltimer reads (ns) per block: max over blocks, how many blocks saw a gap above 100 us, and the spread of the gap end times.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <time.h>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long ck() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }

__global__ void k(unsigned long long *o, unsigned long long cyc, int ffma, float *sink) {
    float x = threadIdx.x + 1.f, y = 0.5f, z = blockIdx.x + 1.f, w = 0.25f;
    unsigned long long g0 = gt(), c0 = ck(), p = g0, q = c0, mx = 0, at = 0, dc = 0, c;
    do {
        if (ffma) for (int i = 0; i < 64; ++i) { x = fmaf(x, 0.999f, y); y = fmaf(y, 0.998f, z); z = fmaf(z, 0.997f, w); w = fmaf(w, 0.996f, x); }
        unsigned long long g = gt(); c = ck(); if (g - p > mx) { mx = g - p; at = g; dc = c - q; } p = g; q = c;
    } while (c - c0 < cyc);
    if (x + y + z + w == 12345.f) sink[0] = x;
    unsigned long long g1 = gt(), c1 = ck();
    if (threadIdx.x == 0) { unsigned long long *r = o + 4 * blockIdx.x; r[0] = c1 - c0; r[1] = g1 - g0; r[2] = mx; r[3] = at; o[4 * gridDim.x + blockIdx.x] = dc; }
}
static long long now() { timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec * 1000000000ll + t.tv_nsec; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: clkgap OUT.csv SECONDS CYCLES [BUSY_THREADS]\n"); return 2; }
    FILE *f = fopen(argv[1], "wx"); if (!f) { perror(argv[1]); return 2; }
    const double secs = atof(argv[2]); const unsigned long long cyc = strtoull(argv[3], 0, 0); const int th = argc > 4 ? atoi(argv[4]) : 1, ffma = argc > 5 ? atoi(argv[5]) : 0; const int nbps = ffma ? 4 : 1;
    int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    const int nb = nbps * nsm; unsigned long long *d; CK(cudaMalloc(&d, 5 * nb * 8)); float *sink; CK(cudaMalloc(&sink, 4)); std::vector<unsigned long long> h(5 * nb);
    fprintf(f, "host0_ns,host1_ns,cyc_b0,gt_ns_b0,ratio_min,ratio_max,gap_max_ns,blocks_gap_gt100us,gap_end_spread_ns,gap_end_gt_ns,cyc_at_gap\n");
    k<<<nb, th>>>(d, cyc, ffma, sink); CK(cudaDeviceSynchronize());
    const long long start = now();
    while (now() - start < secs * 1e9) {
        const long long a = now(); k<<<nb, th>>>(d, cyc, ffma, sink); CK(cudaDeviceSynchronize()); const long long b = now();
        CK(cudaMemcpy(h.data(), d, 5 * nb * 8, cudaMemcpyDeviceToHost));
        double lo = 1e9, hi = 0; unsigned long long mx = 0, elo = ~0ull, ehi = 0; int n = 0;
        for (int i = 0; i < nb; ++i) {
            const double r = (double)h[4 * i] / h[4 * i + 1]; if (r < lo) lo = r; if (r > hi) hi = r;
            if (h[4 * i + 2] > mx) mx = h[4 * i + 2];
            if (h[4 * i + 2] > 100000) { ++n; if (h[4 * i + 3] < elo) elo = h[4 * i + 3]; if (h[4 * i + 3] > ehi) ehi = h[4 * i + 3]; }
        }
        fprintf(f, "%lld,%lld,%llu,%llu,%.6f,%.6f,%llu,%d,%llu,%llu,%llu\n", a, b, h[0], h[1], lo, hi, mx, n, n ? ehi - elo : 0ull, n ? ehi : 0ull, h[4 * nb]);
    }
    fclose(f); return 0;
}
