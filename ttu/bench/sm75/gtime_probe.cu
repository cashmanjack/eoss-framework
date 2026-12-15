// globaltimer on this GPU (plain CUDA, no TTU): update step, clock64 per globaltimer ns over spans, agreement across SMs.
//   gtime_probe OUT.json      (OUT opened with "wx": never overwrites)
// step:  one thread reads %globaltimer 65536 times back to back; distinct consecutive differences are the update steps.
// ratio: one thread spins until clock64 advanced by K cycles (K = 1e3 .. 1e8), recording globaltimer and clock64 at both ends; 5 repeats each.
// sms:   one block per SM; all blocks wait on a flag the host... (no host flag: each block reads globaltimer, clock64 and its SM id at entry
//        and again after spinning 200 us of globaltimer); the spread of the entry times across SMs and the per SM clock per ns.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long ck() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }

__global__ void k_step(unsigned long long *o, int n) { for (int i = 0; i < n; ++i) o[i] = gt(); }
__global__ void k_step_reg(unsigned long long *o, int n) {   // no stores inside the loop: counts of steps by size, max step, span
    unsigned long long p = gt(), t0 = p, mx = 0, c32 = 0, c64 = 0, cbig = 0, czero = 0, c2us = 0, s2us = 0, c20us = 0, s20us = 0;
    for (int i = 0; i < n; ++i) { unsigned long long t = gt(), s = t - p; p = t; if (!s) ++czero; else if (s <= 32) ++c32; else if (s <= 64) ++c64; else ++cbig; if (s > mx) mx = s; if (s > 2000) { ++c2us; s2us += s; } if (s > 20000) { ++c20us; s20us += s; } }
    o[0] = p - t0; o[1] = czero; o[2] = c32; o[3] = c64; o[4] = cbig; o[5] = mx; o[6] = c2us; o[7] = s2us; o[8] = c20us; o[9] = s20us;
}
__global__ void k_ratio(unsigned long long *o, unsigned long long cyc) {
    unsigned long long g0 = gt(), c0 = ck(), c1;
    do { c1 = ck(); } while (c1 - c0 < cyc);
    unsigned long long g1 = gt(); o[0] = c0; o[1] = c1; o[2] = g0; o[3] = g1;
}
__global__ void k_sms(unsigned long long *o, unsigned long long ns) {
    if (threadIdx.x) return;
    unsigned long long g0 = gt(), c0 = ck(), g1;
    do { g1 = gt(); } while (g1 - g0 < ns);
    unsigned long long c1 = ck(); unsigned long long *r = o + 6 * blockIdx.x;
    r[0] = smid(); r[1] = g0; r[2] = g1; r[3] = c0; r[4] = c1; r[5] = 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gtime_probe OUT.json\n"); return 2; }
    FILE *jf = fopen(argv[1], "wx"); if (!jf) { perror(argv[1]); return 2; }
    int nsm = 0; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    unsigned long long *d; CK(cudaMalloc(&d, 65536 * 8));
    // step
    const int N = 65536; std::vector<unsigned long long> h(N);
    k_step<<<1, 1>>>(d, N); CK(cudaDeviceSynchronize());   // warm up
    k_step<<<1, 1>>>(d, N); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), d, N * 8, cudaMemcpyDeviceToHost));
    std::map<unsigned long long, int> steps; int same = 0;
    for (int i = 1; i < N; ++i) { unsigned long long s = h[i] - h[i - 1]; if (s) steps[s]++; else ++same; }
    fprintf(jf, "{\"sms\": %d,\n \"step\": {\"reads\": %d, \"span_ns\": %llu, \"zero_diffs\": %d, \"nonzero\": {", nsm, N, h[N - 1] - h[0], same);
    int k = 0; for (auto &p : steps) { if (k < 40) fprintf(jf, "%s\"%llu\": %d", k ? ", " : "", p.first, p.second); ++k; }
    fprintf(jf, "}, \"distinct_steps\": %d},\n", k);
    for (int rep = 0; rep < 3; ++rep) {   // the same without stores (the stores of k_step can stall the reading thread)
        k_step_reg<<<1, 1>>>(d, 1 << 20); CK(cudaDeviceSynchronize()); unsigned long long q[10]; CK(cudaMemcpy(q, d, 80, cudaMemcpyDeviceToHost));
        fprintf(jf, " \"step_noStore_%d\": {\"reads\": %d, \"span_ns\": %llu, \"zero\": %llu, \"le32\": %llu, \"le64\": %llu, \"gt64\": %llu, \"max\": %llu, \"gaps_gt2us\": %llu, \"ns_in_gt2us\": %llu, \"gaps_gt20us\": %llu, \"ns_in_gt20us\": %llu},\n", rep, 1 << 20, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9]);
        printf("step without stores: span %llu ns, >64 %llu, max %llu ns, gaps >2us %llu (%llu ns), >20us %llu (%llu ns)\n", q[0], q[4], q[5], q[6], q[7], q[8], q[9]);
    }
    fprintf(jf, " \"ratio\": [");
    printf("step: %d reads over %llu ns, %d zero diffs, %d distinct nonzero steps, smallest %llu ns\n", N, h[N - 1] - h[0], same, k, steps.empty() ? 0ull : steps.begin()->first);
    // ratio
    const unsigned long long Ks[] = {1000ull, 10000ull, 100000ull, 1000000ull, 10000000ull, 100000000ull};
    bool firstr = true;
    for (unsigned long long K : Ks) for (int r = 0; r < 5; ++r) {
        k_ratio<<<1, 1>>>(d, K); CK(cudaDeviceSynchronize()); unsigned long long q[4]; CK(cudaMemcpy(q, d, 32, cudaMemcpyDeviceToHost));
        double ghz = (double)(q[1] - q[0]) / (double)(q[3] - q[2] ? q[3] - q[2] : 1);
        fprintf(jf, "%s{\"K\": %llu, \"cyc\": %llu, \"ns\": %llu, \"ghz\": %.6f}", firstr ? "" : ", ", K, q[1] - q[0], q[3] - q[2], ghz); firstr = false;
        if (r == 0) printf("ratio K %9llu: %llu cycles in %llu ns -> %.4f GHz\n", K, q[1] - q[0], q[3] - q[2], ghz);
    }
    // sms
    k_sms<<<nsm, 32>>>(d, 200000ull); CK(cudaDeviceSynchronize());
    std::vector<unsigned long long> s(6 * nsm); CK(cudaMemcpy(s.data(), d, s.size() * 8, cudaMemcpyDeviceToHost));
    unsigned long long gmin = ~0ull, gmax = 0; fprintf(jf, "],\n \"sms_run\": [");
    for (int b = 0; b < nsm; ++b) {
        unsigned long long *r = &s[6 * b]; if (r[1] < gmin) gmin = r[1]; if (r[1] > gmax) gmax = r[1];
        fprintf(jf, "%s{\"block\": %d, \"sm\": %llu, \"g0\": %llu, \"g1\": %llu, \"c0\": %llu, \"c1\": %llu, \"ghz\": %.6f}", b ? ", " : "", b, r[0], r[1], r[2], r[3], r[4], (double)(r[4] - r[3]) / (double)(r[2] - r[1]));
    }
    fprintf(jf, "],\n \"sms_entry_spread_ns\": %llu}\n", gmax - gmin); fclose(jf);
    printf("sms: %d blocks, entry spread %llu ns\n", nsm, gmax - gmin);
    return 0;
}
