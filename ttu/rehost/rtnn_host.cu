// Host of the rehosted RTNN style radius search (R3 to R5).
//   rtnn_host PTX WORDS OUT.json --mode real|inject [--pts N] [--r R] [--seed S] [--warps W] [--blocks B] [--repeat K] [--optix-repeat K] [--optix-only] [--stats-only]
// One query per lane (B blocks x W warps x 32 lanes). The data points (N, uniform in the unit cube), the AABB custom primitive GAS (box = point +- r) and an OptiX
// reference pipeline (rtnn_dev.cu) are built in this process; then the patched ttu_one (build_rtnn.py) runs the same queries in a loop of TTU sessions with the
// inline distance test. Gate: per query the neighbour count and set equal in ours, OptiX and a CPU grid search with the same float expression.
//   inject (stage 0 builds, --rounds 1): each lane gets a fake candidate answer (tag, hit flag, pointer to a record) in its input image; the TTU group is NOPs.
// The patched kernel runs only through ttu/rehost/rtnn_run.py (check_seq marker, idle GPU, timeout).
#include <time.h>
#include <cfloat>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "rtnn_params.h"

#define N 96
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)

extern "C" __global__ void ttu_one(const unsigned *in, unsigned *out)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const volatile unsigned *p = in + t * N;
    unsigned r[N];
#pragma unroll
    for (int k = 0; k < N; ++k) r[k] = p[k];
    __syncthreads();
    volatile unsigned *q = out + t * N;
#pragma unroll
    for (int k = 0; k < N; ++k) q[k] = r[k];
    if (t == 0xffffffffu) {   // never true: only adds instruction slots for the builder
#pragma unroll
        for (int k = 0; k < 520; ++k) asm volatile("nanosleep.u32 0;");
    }
}

static std::string read_file(const char *path) { std::ifstream f(path); std::stringstream s; s << f.rdbuf(); return s.str(); }
// Matched launch protocol (2026-12-04): plain CUDA helpers, no traversal unit code. warm_spin keeps every SM busy; clk_probe returns clock cycles and nanoseconds over a short spin (the SM clock right then).
__global__ void warm_spin(long long cycles, float *o) { float a = threadIdx.x * 1e-3f + 1.f; const long long t0 = clock64(); while (clock64() - t0 < cycles) for (int i = 0; i < 64; i++) a = fmaf(a, 1.0000001f, 1e-7f); if (a == 12345.f) o[0] = a; }
__global__ void clk_probe(unsigned long long *o) { unsigned long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); const long long c0 = clock64(); do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < 20000ull); o[0] = (unsigned long long)(clock64() - c0); o[1] = t1 - t0; }
static unsigned fbits(float x) { unsigned u; memcpy(&u, &x, 4); return u; }
static float bitsf(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static double now_ms() { return 0; }
// The words of one lane's input record that do not depend on the mode (query, direction, instance node, root, store words).
static void lane_image(unsigned *R, const float4 q, unsigned long long A, unsigned long long st0, unsigned start_flags, const unsigned *words, bool dir_x)
{
    R[12] = fbits(q.z); R[13] = 0; R[82] = fbits(q.x); R[83] = fbits(q.y);   // 0x40: origin xy in R82:R83, z and tmin in R12:R13
    R[16] = fbits(1.f); R[17] = fbits(1e-16f); R[14] = 0; R[15] = 0;           // 0x50: direction (0, 0, 1), tmax
    if (dir_x) { R[14] = fbits(1.f); R[16] = 0; }   // direction words x, y, z are R14, R15, R16
    R[52] = R[12]; R[53] = R[13]; R[56] = R[82]; R[57] = R[83]; R[30] = R[16]; R[31] = R[17]; R[46] = R[14]; R[47] = R[15];
    R[54] = 0; R[55] = 0; R[34] = (unsigned)(A >> 6); R[35] = ((((unsigned)(A >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u;
    R[70] = (unsigned)(st0 >> 7); R[71] = ((unsigned)(st0 >> 32) >> 7) | start_flags;
    R[68] = words[0]; R[69] = words[1]; R[62] = words[2]; R[63] = words[3]; R[60] = words[4]; R[61] = words[5]; R[58] = words[6]; R[59] = words[7];
}

template <class T> static T *dalloc_lo32(size_t n)   // device buffer that does not straddle a 4 GB boundary (the kernel does 32 bit pointer arithmetic on it)
{
    for (int tries = 0; tries < 8; ++tries) {
        T *p; CK(cudaMalloc((void **)&p, n * sizeof(T)));
        if ((((unsigned long long)p) & 0xffffffffull) + n * sizeof(T) + 4096 < 0x100000000ull) return p;
    }
    fprintf(stderr, "no allocation inside one 4 GB window\n"); exit(2);
}

#include "rtnn_reorder.h"
#include "rtnn_e2e.h"

// Arkade rehost (2026-12-06): the K nearest within r among the stored candidates, one query per thread (heap = the replace the largest rule of Arkade's intersection program; local arrays).
__global__ void topk_kernel(const float4 *P, const float4 *Q, const unsigned *O, unsigned OW, unsigned cap, unsigned total, int K, float r2, int *oi, float *od)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= total) return;
    const unsigned *o = O + (size_t)i * OW; const unsigned n = min(o[0], cap); const float4 q = Q[i];
    float bd[50]; int bi[50]; for (int j = 0; j < K; ++j) { bd[j] = 3.4028235e38f; bi[j] = -1; }
    for (unsigned k = 0; k < n; ++k) {
        const unsigned id = o[3 + k]; const float4 p = P[id]; const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
        if (!(d2 < r2)) continue;
        int m = 0; for (int j = 1; j < K; ++j) if (bd[j] > bd[m]) m = j;
        if (d2 < bd[m]) { bd[m] = d2; bi[m] = (int)id; }
    }
    for (int j = 0; j < K; ++j) { oi[(size_t)i * K + j] = bi[j]; od[(size_t)i * K + j] = bd[j]; }
}
// K entry register heap rehost (--knn-k K, K above 16: ids only in the out record, words 3..2+K, sorted by the kernel's distance): the distance of each id in float32 as topk_kernel computes it, entries not below r2 become -1.
static bool g_topk_heap = false; static int KK = 16;
__global__ void topk_heap_kernel(const float4 *P, const float4 *Q, const unsigned *O, unsigned OW, unsigned total, int K, float r2, int *oi, float *od)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= total) return;
    const unsigned *o = O + (size_t)i * OW; const float4 q = Q[i];
    for (int j = 0; j < K; ++j) {
        const unsigned id = o[3 + j]; int oid = -1; float d2 = 3.4028235e38f;
        if (id != 0xffffffffu) { const float4 p = P[id]; const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx)); if (d2 < r2) oid = (int)id; else d2 = 3.4028235e38f; }
        oi[(size_t)i * K + j] = oid; od[(size_t)i * K + j] = d2;
    }
}

// ---- software walk of OptiX's own tree (2026-12-06, SwHw_1): plain CUDA, no TTU instruction. One thread per query, a per thread stack of node numbers (128 byte units from the GAS start).
// Node: +0 exponents (bytes 1..3), +4 box origin (3 floats), +0x10 base word (address / 8 of the first leaf record of the node, low 32 bits), +0x1c first internal child (128 byte units, relative),
// +0x20 twelve 8 byte slots: x lo, x hi, y lo, y hi, z lo, z hi, 0, type (0 internal, bit 7 leaf, low 6 bits = records of the slot). Child box = origin + [lo, hi + 1] x 2^(e - 135).
// The ray is zero length (tmax 1e-16): a slot is entered when its box holds the query point (tolerance: a few units of the last place, only widens the walk, the distance test below is exact).
#define SW_STACK 128
// SwScale_1 variants (VAR bit 2 with bit 0: 8 shared entries instead of 24; bit 3: byte SIMD box test, the query's grid coordinates per axis are made once per node and compared with the packed slot bytes by __vcmpleu4 / __vcmpgeu4; bit 0: the first SW_SS stack entries of a thread in shared memory, the rest in local memory; bit 1: prefetch the four sectors of a node into L1 when it is pushed (every pushed node is visited: radius search never stops early)).
#define SW_SS 24
template <bool COUNT, int VAR>
__global__ void __launch_bounds__(128) sw_walk(const unsigned char *gas, unsigned root_node, unsigned bias32, const float4 *tab, const float4 *Q, unsigned n, float r2, unsigned cap, unsigned S, unsigned *out, unsigned *cnodes, unsigned *ccands)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
    const float4 q = Q[t]; unsigned stk[SW_STACK]; int sp = 0;
    constexpr int SSN = (VAR & 1) ? ((VAR & 4) ? 8 : SW_SS) : 0; __shared__ unsigned sm[(VAR & 1) ? SSN * 128 : 1];
    unsigned cnt = 0, nn = 0, nc = 0; unsigned *o = out + (size_t)t * S; bool ovf = false;
    auto push = [&](unsigned v) {
        if (sp < SSN) sm[sp * 128 + threadIdx.x] = v; else if (sp - SSN < SW_STACK) stk[sp - SSN] = v; else { ovf = true; return; }
        ++sp;
        if (VAR & 2) { const unsigned char *a = gas + ((size_t)v << 7); asm volatile("prefetch.global.L1 [%0];" ::"l"(a)); asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 32)); asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 64)); asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 96)); }
    };
    push(root_node);
    while (sp) {
        --sp; const unsigned cur = sp < SSN ? sm[sp * 128 + threadIdx.x] : stk[sp - SSN];
        const uint4 *nd = (const uint4 *)(gas + ((size_t)cur << 7)); uint4 h[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = nd[k];
        ++nn;
        const float ux = __int_as_float((int)(((h[0].x >> 8) & 255) - 8) << 23), uy = __int_as_float((int)(((h[0].x >> 16) & 255) - 8) << 23), uz = __int_as_float((int)((h[0].x >> 24) - 8) << 23);
        const float ox = __uint_as_float(h[0].y), oy = __uint_as_float(h[0].z), oz = __uint_as_float(h[0].w);
        const float dx = q.x - ox, dy = q.y - oy, dz = q.z - oz;
        const float tx = 1.5e-7f * (fabsf(q.x) + fabsf(ox)), ty = 1.5e-7f * (fabsf(q.y) + fabsf(oy)), tz = 1.5e-7f * (fabsf(q.z) + fabsf(oz));
        const unsigned node = (unsigned)(((const unsigned char *)nd - gas) >> 7); const int rel = (int)h[1].w; unsigned k = 0, cum = 0; const unsigned base = h[1].x - bias32;
        unsigned Tlo = 0, Thi = 0, Tzl = 0, Tzh = 0;
        if (VAR & 8) {
            const float ix = __int_as_float((int)(262 - (int)((h[0].x >> 8) & 255)) << 23), iy = __int_as_float((int)(262 - (int)((h[0].x >> 16) & 255)) << 23), iz = __int_as_float((int)(262 - (int)(h[0].x >> 24)) << 23);
            const float Ax = fmaf(dx, ix, tx * ix), Ay = fmaf(dy, iy, ty * iy), Az = fmaf(dz, iz, tz * iz), Bx = fmaf(dx, ix, -(tx * ix)), By = fmaf(dy, iy, -(ty * iy)), Bz = fmaf(dz, iz, -(tz * iz));
            if (Ax < 0.f || Ay < 0.f || Az < 0.f || Bx > 256.f || By > 256.f || Bz > 256.f) continue;   // no slot box of this node holds the point
            const unsigned fx = (unsigned)fminf(floorf(Ax), 255.f), fy = (unsigned)fminf(floorf(Ay), 255.f), fz = (unsigned)fminf(floorf(Az), 255.f);
            const unsigned cx = (unsigned)fmaxf(ceilf(Bx) - 1.f, 0.f), cy = (unsigned)fmaxf(ceilf(By) - 1.f, 0.f), cz = (unsigned)fmaxf(ceilf(Bz) - 1.f, 0.f);
            Tlo = fx | (fy << 16); Thi = (cx << 8) | (cy << 24); Tzl = fz; Tzh = cz << 8;
        }
#pragma unroll
        for (int s = 0; s < 12; ++s) {
            const uint4 hh = h[2 + (s >> 1)]; const unsigned w0 = (s & 1) ? hh.z : hh.x, w1 = (s & 1) ? hh.w : hh.y;
            if (w1 == 0xffu) continue;   // empty slot (z lo 0xff, z hi 0, byte 6 0, type 0)
            const unsigned ty_ = w1 >> 24;
            bool hit;
            if (VAR & 8) hit = (((__vcmpleu4(w0 & 0x00ff00ffu, Tlo) & 0x00ff00ffu) | (__vcmpgeu4(w0 & 0xff00ff00u, Thi) & 0xff00ff00u)) == 0xffffffffu) && (((__vcmpleu4(w1 & 0xffu, Tzl) & 0xffu) | (__vcmpgeu4(w1 & 0xff00u, Tzh) & 0xff00u)) == 0xffffu);
            else hit = dx >= (float)(w0 & 255) * ux - tx && dx <= (float)((w0 >> 8 & 255) + 1) * ux + tx && dy >= (float)(w0 >> 16 & 255) * uy - ty && dy <= (float)((w0 >> 24) + 1) * uy + ty
                          && dz >= (float)(w1 & 255) * uz - tz && dz <= (float)((w1 >> 8 & 255) + 1) * uz + tz;
            if (ty_ == 0) { if (hit) push(node + (unsigned)(rel + (int)k)); ++k; }
            else {
                const unsigned c = ty_ & 0x3f;
                if (hit) {
                    for (unsigned j = 0; j < c; ++j) {
                        const float4 p = tab[base + cum + j]; const float ex = p.x - q.x, ey = p.y - q.y, ez = p.z - q.z; const float d2 = fmaf(ez, ez, fmaf(ey, ey, ex * ex));
                        if (COUNT) ++nc;
                        if (d2 <= r2) { if (cnt < cap) o[1 + cnt] = __float_as_uint(p.w); ++cnt; }
                    }
                }
                cum += c;
            }
        }
    }
    o[0] = ovf ? 0xffffffffu : cnt;
    if (COUNT) { cnodes[t] = nn; ccands[t] = nc; }
}

// SwScale_1 cooperative variant: 16 lanes per query. Lane s (s < 12) tests slot s of the node (the unit tests the 12 child boxes at once); ballots give the internal hits (pushed in slot order on a per group stack in shared memory) and the leaf slots whose records the 16 lanes then test together.
#define CO_STACK 96
__global__ void __launch_bounds__(128) sw_coop(const unsigned char *gas, unsigned root_node, unsigned bias32, const float4 *tab, const float4 *Q, unsigned n, float r2, unsigned cap, unsigned S, unsigned *out)
{
    __shared__ unsigned sst[8][CO_STACK];
    const unsigned lane = threadIdx.x & 31, lid = lane & 15, half = lane & 16, grp = threadIdx.x >> 4, gm = 0xffffu << half, lt = (1u << lid) - 1;
    const unsigned qi = (blockIdx.x * blockDim.x + threadIdx.x) >> 4; if (qi >= n) return;
    const float4 q = Q[qi]; unsigned *o = out + (size_t)qi * S; unsigned *st = sst[grp];
    int sp = 1; if (lid == 0) st[0] = root_node; __syncwarp(gm);
    unsigned cnt = 0; bool ovf = false;
    while (sp) {
        --sp; const unsigned node = st[sp]; __syncwarp(gm);
        const unsigned char *nb = gas + ((size_t)node << 7); const uint4 h0 = *(const uint4 *)nb, h1 = *(const uint4 *)(nb + 16);
        const uint2 sl = lid < 12 ? *(const uint2 *)(nb + 32 + 8 * lid) : make_uint2(0u, 0xffu);
        const float ux = __int_as_float((int)(((h0.x >> 8) & 255) - 8) << 23), uy = __int_as_float((int)(((h0.x >> 16) & 255) - 8) << 23), uz = __int_as_float((int)((h0.x >> 24) - 8) << 23);
        const float ox = __uint_as_float(h0.y), oy = __uint_as_float(h0.z), oz = __uint_as_float(h0.w);
        const float dx = q.x - ox, dy = q.y - oy, dz = q.z - oz;
        const float tx = 1.5e-7f * (fabsf(q.x) + fabsf(ox)), ty = 1.5e-7f * (fabsf(q.y) + fabsf(oy)), tz = 1.5e-7f * (fabsf(q.z) + fabsf(oz));
        const unsigned w0 = sl.x, w1 = sl.y, ty_ = w1 >> 24; const bool ne = w1 != 0xffu;
        const bool hit = ne && dx >= (float)(w0 & 255) * ux - tx && dx <= (float)((w0 >> 8 & 255) + 1) * ux + tx && dy >= (float)(w0 >> 16 & 255) * uy - ty && dy <= (float)((w0 >> 24) + 1) * uy + ty
                      && dz >= (float)(w1 & 255) * uz - tz && dz <= (float)((w1 >> 8 & 255) + 1) * uz + tz;
        const unsigned im = (__ballot_sync(gm, ne && ty_ == 0) >> half) & 0xffffu;
        const unsigned c = (ne && ty_ != 0) ? (ty_ & 0x3f) : 0; unsigned inc = c;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) { const unsigned t = __shfl_up_sync(gm, inc, d, 16); if (lid >= d) inc += t; }
        const unsigned cum = inc - c;
        const bool pm1 = hit && ty_ == 0; const unsigned pm = (__ballot_sync(gm, pm1) >> half) & 0xffffu; const unsigned np = __popc(pm);
        if (sp + (int)np > CO_STACK) ovf = true; else if (pm1) st[sp + __popc(pm & lt)] = node + (unsigned)((int)h1.w + (int)__popc(im & lt));
        unsigned lm = (__ballot_sync(gm, hit && ty_ != 0) >> half) & 0xffffu; const unsigned base = h1.x - bias32;
        while (lm) {
            const unsigned s = __ffs(lm) - 1; lm &= lm - 1;
            const unsigned cs = __shfl_sync(gm, c, s, 16), cu = __shfl_sync(gm, cum, s, 16);
            for (unsigned j0 = 0; j0 < cs; j0 += 16) {
                const unsigned j = j0 + lid; bool ok = false; float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
                if (j < cs) { p = tab[base + cu + j]; const float ex = p.x - q.x, ey = p.y - q.y, ez = p.z - q.z; ok = fmaf(ez, ez, fmaf(ey, ey, ex * ex)) <= r2; }
                const unsigned bm = (__ballot_sync(gm, ok) >> half) & 0xffffu;
                if (ok) { const unsigned pos = cnt + __popc(bm & lt); if (pos < cap) o[1 + pos] = __float_as_uint(p.w); }
                cnt += __popc(bm);
            }
        }
        if (!(sp + (int)np > CO_STACK)) sp += np;
        __syncwarp(gm);
    }
    if (lid == 0) o[0] = ovf ? 0xffffffffu : cnt;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: rtnn_host PTX WORDS OUT.json [options]\n"); return 2; }
    int sw_n = 0, sw_block = 128, sw_var = 0; double sw_sustain = 0, memset_sustain = 0; bool sw_nomemset = false;
    std::string mode = "real"; int npts = 4096, warps = 1, blocks = 1, repeat = 1, orep = 0; unsigned seed = 7; float r = 0.08f; bool optix_only = false, stats_only = false, no_ttu = false, trace = false, serial = false; const char *gas_file = nullptr; int inject_rounds = 1; unsigned cap = 64; int nsample = 0; bool prelaunch = false; int prewarm_ms = 0; float test_r2 = 0.f; const char *dump_lists = nullptr; bool knn_tree = false, dir_x = false; const char *knn_kind = nullptr, *dump_heap = nullptr; bool qpts = false, recpts = false, compact = false, nocpu = false, quad = false, oct = false; const char *load_pts = nullptr, *load_q = nullptr; const char *pts_file = nullptr;
    double sustain_s = 0; int topk_k = 0; const char *topk_out = nullptr; int e2e_reps = 0; const char *e2e_q = nullptr, *e2e_lists = nullptr; bool e2e_dry = false, e2e_first = false, e2e_build_only = false;
    for (int a = 4; a < argc; ++a) {
        if (!strcmp(argv[a], "--mode") && a + 1 < argc) mode = argv[++a];
        else if (!strcmp(argv[a], "--pts") && a + 1 < argc) npts = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--r") && a + 1 < argc) r = (float)atof(argv[++a]);
        else if (!strcmp(argv[a], "--seed") && a + 1 < argc) seed = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--warps") && a + 1 < argc) warps = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--blocks") && a + 1 < argc) blocks = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--repeat") && a + 1 < argc) repeat = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--optix-repeat") && a + 1 < argc) orep = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--prewarm") && a + 1 < argc) prewarm_ms = atoi(argv[++a]);   // spin this long right before each first launch
        else if (!strcmp(argv[a], "--test-r2") && a + 1 < argc) test_r2 = (float)atof(argv[++a]);   // kNN gate 1: distance threshold apart from the box half width r (huge: every tested record is stored, ours and OptiX's)
        else if (!strcmp(argv[a], "--dump-lists") && a + 1 < argc) dump_lists = argv[++a];   // per query: [ours count][ours ids][OptiX count][OptiX ids], sorted (private raw file)
        else if (!strcmp(argv[a], "--knn-tree")) knn_tree = true;   // build flags of our kNN program (allow update, prefer fast trace), so that the tree is the one it builds
        else if (!strcmp(argv[a], "--dir-x")) dir_x = true;   // our ray along +x as our kNN program's (the reference module must match: rtnn_dev.cu -DDIRX)
        else if (!strcmp(argv[a], "--knn") && a + 1 < argc) knn_kind = argv[++a];   // build_rtnn.py --knn: full (16 entry heap), dist (distance, no insert), none (no inner loop); with --test-r2
        else if (!strcmp(argv[a], "--dump-heap") && a + 1 < argc) dump_heap = argv[++a];   // per query 35 words: offered count, sessions, rounds left, 16 ids, 16 distances (private raw file)
        else if (!strcmp(argv[a], "--prelaunch")) prelaunch = true;   // one warp (32 query) launch of our kernel before our first timed launch
        else if (!strcmp(argv[a], "--optix-only")) optix_only = true;
        else if (!strcmp(argv[a], "--stats-only")) stats_only = true;
        else if (!strcmp(argv[a], "--dump-gas") && a + 1 < argc) gas_file = argv[++a];   // the whole GAS of this scene (private raw file)
        else if (!strcmp(argv[a], "--inject-rounds") && a + 1 < argc) inject_rounds = atoi(argv[++a]);   // inject mode: the stage 0 build runs this many rounds; round 1 sees answer 1, rounds 2.. see answer 2 again
        else if (!strcmp(argv[a], "--recpts")) recpts = true;   // build_rtnn.py --fix 2 or 3: R6:R7 = a point table indexed by record (x, y, z, primitive id)
        else if (!strcmp(argv[a], "--compact")) compact = true;   // build_rtnn.py --fix 3: shared constant record, 12 words per lane in, 68 words per lane out
        else if (!strcmp(argv[a], "--load-pts") && a + 1 < argc) load_pts = argv[++a];   // points from a comma separated x,y,z file (replaces --pts / --seed); must lie in the unit cube
        else if (!strcmp(argv[a], "--load-q") && a + 1 < argc) load_q = argv[++a];   // queries from such a file: its first 32 x warps x blocks lines
        else if (!strcmp(argv[a], "--nocpu")) nocpu = true;   // no CPU grid reference (its cells hold too many points on clustered data): the gate is ours equal to OptiX
        else if (!strcmp(argv[a], "--quad")) quad = true;   // build_rtnn.py --quad (with --recpts --compact): point table padded by 3 entries, out record 72 words
        else if (!strcmp(argv[a], "--oct")) quad = oct = true;   // build_rtnn.py --quad --width 8 (with --quad host layout): point table padded by 7 entries, out record cap + 12 words
        else if (!strcmp(argv[a], "--cap") && a + 1 < argc) cap = (unsigned)atoi(argv[++a]);   // build_rtnn.py --cap N: neighbour ids stored per query (ours and OptiX), with --compact
        else if (!strcmp(argv[a], "--sample") && a + 1 < argc) nsample = atoi(argv[++a]);   // kernel choice: one OptiX launch of N queries evenly spaced over the launch, candidates per query (needs the counting rtnn_dev.ptx)
        else if (!strcmp(argv[a], "--qpts")) qpts = true;   // the queries are the points themselves (query i = point i), as RTNN searches
        else if (!strcmp(argv[a], "--dump-pts") && a + 1 < argc) pts_file = argv[++a];   // write the points as text (x y z per line) for RTNN
        else if (!strcmp(argv[a], "--serial")) serial = true;   // for a build_rtnn.py --lane0 kernel: one launch of one warp per query, lane 0 of each warp is the only lane that runs
        else if (!strcmp(argv[a], "--knn-k") && a + 1 < argc) KK = atoi(argv[++a]);   // heap entries of the --knn build (build_rtnn.py --knn-k)
        else if (!strcmp(argv[a], "--topk-heap")) g_topk_heap = true;   // with --topk K and --knn-k K: the post kernel reads the heap's ids instead of a candidate list
        else if (!strcmp(argv[a], "--topk") && a + 1 < argc) topk_k = atoi(argv[++a]);   // after ttu_one each launch: a plain CUDA kernel picks the K smallest distances (d2 < r2) per query from the stored ids (Arkade rehost, ark_topk); device buffer; ttu_ms then covers both launches
        else if (!strcmp(argv[a], "--topk-out") && a + 1 < argc) topk_out = argv[++a];   // per query K ids (int32, -1 empty) then, after all queries, K squared distances (float32, FLT_MAX empty), new file
        else if (!strcmp(argv[a], "--sw") && a + 1 < argc) sw_n = atoi(argv[++a]);   // SwHw_1: software walk of the same tree, this many timed launches (needs --optix-only or no TTU launch wanted)
        else if (!strcmp(argv[a], "--sw-sustain") && a + 1 < argc) sw_sustain = atof(argv[++a]);
        else if (!strcmp(argv[a], "--sw-variant") && a + 1 < argc) sw_var = atoi(argv[++a]);   // SwScale_1: 0 base, 1 shared memory stack head, 2 prefetch on push, 3 both, 100 16 lanes per query (cooperative), 8 byte SIMD box test, bit 2 with bit 0 8 shared entries
        else if (!strcmp(argv[a], "--sw-block") && a + 1 < argc) sw_block = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--sw-nomemset")) sw_nomemset = true;   // sustained software loop without the output refill (the kernel overwrites count and ids)
        else if (!strcmp(argv[a], "--memset-sustain") && a + 1 < argc) memset_sustain = atof(argv[++a]);   // sustained loop of the refill alone (same bytes as ours: queries x (cap + 4) words)
        else if (!strcmp(argv[a], "--sustain") && a + 1 < argc) sustain_s = atof(argv[++a]);   // after the --repeat launches: the same launch again, back to back, for S seconds (Energy_2: power and clock under load); CLOCK_MONOTONIC window and launch count in the json
        else if (!strcmp(argv[a], "--reorder") && a + 1 < argc) { g_reorder = argv[++a]; if (g_reorder != "orig" && g_reorder != "slot" && g_reorder != "dense" && g_reorder != "near" && g_reorder != "rev") { fprintf(stderr, "--reorder orig|slot|dense|near|rev\n"); return 2; } }   // slot order of every GAS after its build (rtnn_reorder.h, F667): slot = same slot order in the BFS layout (control), dense = most points first, near = nearest the data centre first
        else if (!strcmp(argv[a], "--e2e") && a + 1 < argc) e2e_reps = atoi(argv[++a]);   // whole growing radius kNN search, REPS times in this process (rtnn_e2e.h)
        else if (!strcmp(argv[a], "--e2e-q") && a + 1 < argc) e2e_q = argv[++a];
        else if (!strcmp(argv[a], "--e2e-lists") && a + 1 < argc) e2e_lists = argv[++a];
        else if (!strcmp(argv[a], "--e2e-dry")) e2e_dry = true;   // every host step and tree build, no ttu_one launch
        else if (!strcmp(argv[a], "--e2e-first")) e2e_first = true;   // smallest first: round 1 of the first 128 queries only
        else if (!strcmp(argv[a], "--e2e-build-only")) e2e_build_only = true;   // only the 11 trees of the Porto search, timed in parts; no launch of ttu_one
        else if (!strcmp(argv[a], "--trace")) trace = true;   // for a build_rtnn.py --trace kernel: per session answer words in a per lane trace area (64 sessions of 128 bytes) behind the out records
        else { fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    if (compact && (!stats_only && !optix_only)) { fprintf(stderr, "--compact needs --stats-only\n"); return 2; }
    if (compact && (!recpts || trace || serial)) { fprintf(stderr, "--compact: with --recpts, no --trace, no --serial\n"); return 2; }
    if (quad && !compact) { fprintf(stderr, "--quad needs --compact\n"); return 2; }
    if (cap < 64 || (cap != 64 && (!compact && !optix_only))) { fprintf(stderr, "--cap: at least 64, with --compact\n"); return 2; }
    const unsigned OW = cap + (oct ? 12 : quad ? 8 : 4);   // words per lane of a compact out record
    const size_t S = (size_t)cap + 1;           // words per query of the OptiX neighbour buffer
    if (warps < 1 || warps > 16 || blocks < 1 || blocks > 4096 || repeat < 1 || repeat > 100 || npts < 1 || (mode != "real" && mode != "inject")) { fprintf(stderr, "bad option value\n"); return 2; }
    const unsigned LANES = 32u * warps, TOTAL = LANES * blocks;
    unsigned words[8]; { std::istringstream ws(read_file(argv[2])); for (auto &w : words) ws >> std::hex >> w; }
    CK(cudaFree(0));
    // ---- data ----
    std::mt19937 rng(seed); std::uniform_real_distribution<float> U(0.f, 1.f);
    std::vector<float4> P(npts), Q(TOTAL);
    for (auto &p : P) p = make_float4(U(rng), U(rng), U(rng), 0.f);
    for (auto &q : Q) q = make_float4(U(rng), U(rng), U(rng), 0.f);
    auto load3 = [](const char *f, std::vector<float4> &v) { FILE *pf = fopen(f, "r"); if (!pf) { fprintf(stderr, "cannot read %s\n", f); exit(2); } v.clear(); float x, y, z; int k; while ((k = fscanf(pf, "%f,%f,%f", &x, &y, &z)) == 3) { if (x < 0 || x > 1 || y < 0 || y > 1 || z < 0 || z > 1) { fprintf(stderr, "%s: point outside the unit cube\n", f); exit(2); } v.push_back(make_float4(x, y, z, 0.f)); } fclose(pf); if (k != EOF || v.empty()) { fprintf(stderr, "%s: bad line\n", f); exit(2); } };
    if (load_pts) { load3(load_pts, P); npts = (int)P.size(); }
    if (load_q) { std::vector<float4> L; load3(load_q, L); if (L.size() < TOTAL) { fprintf(stderr, "--load-q: %zu queries, need %u\n", L.size(), TOTAL); return 2; } Q.assign(L.begin(), L.begin() + TOTAL); }
    if (qpts) { if ((size_t)TOTAL > P.size()) { fprintf(stderr, "--qpts: more queries than points\n"); return 2; } for (unsigned i = 0; i < TOTAL; ++i) Q[i] = P[i]; }
    if (pts_file) { FILE *pf = fopen(pts_file, "w"); for (auto &p : P) fprintf(pf, "%.9g,%.9g,%.9g\n", p.x, p.y, p.z); fclose(pf); }
    const bool have_cl = TOTAL <= 16384;   // the OptiX candidate log is kept for small launches only
    const float r2 = test_r2 > 0.f ? test_r2 : r * r;
    if (knn_kind && (!compact || !(test_r2 > 0.f))) { fprintf(stderr, "--knn: with --compact and --test-r2\n"); return 2; }
    if (test_r2 > 0.f && !nocpu && mode != "inject") { fprintf(stderr, "--test-r2: with --nocpu (the CPU grid reference assumes r2 = r * r)\n"); return 2; }
    float4 *dP = dalloc_lo32<float4>(npts), *dQ; CK(cudaMalloc((void **)&dQ, (size_t)TOTAL * sizeof(float4)));
    CK(cudaMemcpy(dP, P.data(), npts * sizeof(float4), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dQ, Q.data(), (size_t)TOTAL * sizeof(float4), cudaMemcpyHostToDevice));
    std::vector<float> bb; bb.reserve((size_t)npts * 6);
    for (auto &p : P) { bb.push_back(p.x - r); bb.push_back(p.y - r); bb.push_back(p.z - r); bb.push_back(p.x + r); bb.push_back(p.y + r); bb.push_back(p.z + r); }
    // ---- OptiX GAS and pipeline ----
    OptixDeviceContextOptions co{}; OptixDeviceContext ctx; OX(optixInit()); OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr dbb; CK(cudaMalloc((void **)&dbb, bb.size() * 4)); CK(cudaMemcpy((void *)dbb, bb.data(), bb.size() * 4, cudaMemcpyHostToDevice));
    unsigned gflags = OPTIX_GEOMETRY_FLAG_NONE; OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &dbb; bi.customPrimitiveArray.numPrimitives = npts; bi.customPrimitiveArray.strideInBytes = 24; bi.customPrimitiveArray.flags = &gflags; bi.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.buildFlags = knn_tree ? (OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE) : OPTIX_BUILD_FLAG_NONE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    if (const char *bf = getenv("RTNN_BUILD_FLAGS")) ao.buildFlags = (unsigned)atoi(bf);   // build options study (2026-12-05): OptixBuildFlags as a number; ALLOW_COMPACTION (2) also compacts
    OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, gas; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes));
    { std::vector<CUdeviceptr> held; for (int tries = 0; tries < 16; ++tries) { CK(cudaMalloc((void **)&gas, bs.outputSizeInBytes)); if (((unsigned long long)gas & 0xffffffffull) + bs.outputSizeInBytes + 4096 < 0x100000000ull) break; held.push_back(gas); }   // the kernel advances the record pointer in 32 bits: keep the GAS inside one 4 GB window
      for (auto h_ : held) cudaFree((void *)h_); }
    OptixTraversableHandle h; CUdeviceptr dcs; CK(cudaMalloc((void **)&dcs, 8)); OptixAccelEmitDesc em{}; em.result = dcs; em.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; const bool compaction = (ao.buildFlags & OPTIX_BUILD_FLAG_ALLOW_COMPACTION) != 0;
    OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, compaction ? &em : nullptr, compaction ? 1 : 0)); CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp));
    if (compaction) {   // compacted copy, again inside one 4 GB window; the original is freed
        unsigned long long cs = 0; CK(cudaMemcpy(&cs, (void *)dcs, 8, cudaMemcpyDeviceToHost));
        CUdeviceptr small = 0; std::vector<CUdeviceptr> held; for (int tries = 0; tries < 16; ++tries) { CK(cudaMalloc((void **)&small, cs)); if (((unsigned long long)small & 0xffffffffull) + cs + 4096 < 0x100000000ull) break; held.push_back(small); }
        for (auto h_ : held) cudaFree((void *)h_);
        OptixTraversableHandle h2; OX(optixAccelCompact(ctx, 0, h, small, cs, &h2)); CK(cudaDeviceSynchronize()); CK(cudaFree((void *)gas));
        printf("compacted: %zu -> %llu bytes\n", (size_t)bs.outputSizeInBytes, cs); gas = small; h = h2; bs.outputSizeInBytes = cs;
    } else printf("gas bytes: %zu\n", (size_t)bs.outputSizeInBytes);
    if (const char *lk = getenv("RTNN_LEAF_KEEP")) {   // Leaf slot cost (2026-12-04): only a fraction of the leaf slot boxes stays in reach; the others move to the far grid cell of their node. Both OptiX and the rehosted kernel traverse this tree. Off unless set.
        const double keep = atof(lk);
        std::vector<unsigned char> b(bs.outputSizeInBytes); CK(cudaMemcpy(b.data(), (void *)gas, b.size(), cudaMemcpyDeviceToHost));
        unsigned long long root_off0 = 0; unsigned nn = 0; memcpy(&root_off0, &b[0x20], 8); memcpy(&nn, &b[0x58], 4);
        std::vector<unsigned long long> todo{root_off0}; size_t nleaf = 0, kept = 0; double acc = 0.0;
        for (size_t i = 0; i < todo.size(); ++i) {
            const unsigned long long o = todo[i]; if (o + 128 > b.size() || todo.size() > nn) { fprintf(stderr, "RTNN_LEAF_KEEP: walk left the tree\n"); return 2; }
            int rel; memcpy(&rel, &b[o + 0x1c], 4); int k = 0;
            for (int sl = 0; sl < 12; ++sl) {
                unsigned char *e = &b[o + 0x20 + 8 * sl];
                if (e[4] == 0xff && e[5] == 0 && e[6] == 0 && e[7] == 0) continue;
                if (e[7] == 0) todo.push_back(o + 128ll * (rel + k++));
                else { ++nleaf; acc += keep; if (acc >= 1.0 - 1e-9) { acc -= 1.0; ++kept; } else memset(e, 0xff, 6); }
            }
        }
        if (todo.size() != nn) { fprintf(stderr, "RTNN_LEAF_KEEP: %zu nodes walked, header %u\n", todo.size(), nn); return 2; }
        CK(cudaMemcpy((void *)gas, b.data(), b.size(), cudaMemcpyHostToDevice));
        fprintf(stderr, "RTNN_LEAF_KEEP %g: %u nodes, %zu of %zu leaf slots kept\n", keep, nn, kept, nleaf);
    }
    if (!reorder_gas_dev((unsigned long long)gas)) return 2;
    if (g_reorder != "orig") printf("reorder %s: tree rewritten in %.2f ms\n", g_reorder.c_str(), g_reorder_ms);
    OptixModuleCompileOptions mo{}; OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS; po.numPayloadValues = 1; po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    std::string ptx = read_file(argv[1]); char log[4096]; size_t ls = sizeof log; OptixModule m;
    OX(optixModuleCreate(ctx, &mo, &po, ptx.c_str(), ptx.size(), log, &ls, &m));
    OptixProgramGroupOptions go{}; OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleIS = m; d[2].hitgroup.entryFunctionNameIS = "__intersection__is";
    OptixProgramGroup g[3]; ls = sizeof log; OX(optixProgramGroupCreate(ctx, d, 3, &go, log, &ls, g));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; OptixPipeline pipe; ls = sizeof log; OX(optixPipelineCreate(ctx, &po, &lo, g, 3, log, &ls, &pipe));
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    Rec rec[3]; for (int k = 0; k < 3; ++k) OX(optixSbtRecordPackHeader(g[k], &rec[k]));
    CUdeviceptr drec; CK(cudaMalloc((void **)&drec, sizeof rec)); CK(cudaMemcpy((void *)drec, rec, sizeof rec, cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt{}; sbt.raygenRecord = drec; sbt.missRecordBase = drec + sizeof(Rec); sbt.missRecordStrideInBytes = sizeof(Rec); sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = drec + 2 * sizeof(Rec); sbt.hitgroupRecordStrideInBytes = sizeof(Rec); sbt.hitgroupRecordCount = 1;
    if (e2e_reps > 0) {
        if (!knn_kind || !compact || !recpts || cap != 64 || !e2e_q || !load_pts || warps != 4) { fprintf(stderr, "--e2e: with --knn full --recpts --compact --cap 64 --warps 4 --load-pts --e2e-q\n"); return 2; }
        std::vector<float4> EQ; load3(e2e_q, EQ);
        return run_e2e(ctx, pipe, sbt, P, EQ, r, words, dir_x, e2e_reps, e2e_dry, e2e_first, e2e_lists, argv[3], e2e_build_only);
    }
    RParams prm{}; prm.q = dQ; prm.pts = dP; prm.r2 = r2; prm.n = TOTAL; prm.handle = h; prm.cap = cap;
    prm.candlog = nullptr; if (have_cl) { CK(cudaMalloc((void **)&prm.candlog, (size_t)TOTAL * 256 * 4)); CK(cudaMemset(prm.candlog, 0, (size_t)TOTAL * 256 * 4)); } CK(cudaMalloc((void **)&prm.nbr, (size_t)TOTAL * S * 4)); CK(cudaMalloc((void **)&prm.ncand, (size_t)TOTAL * 4)); CK(cudaMalloc((void **)&prm.inst, 18 * 8));
    CK(cudaMemset(prm.nbr, 0, (size_t)TOTAL * S * 4)); CK(cudaMemset(prm.ncand, 0, (size_t)TOTAL * 4)); CK(cudaMemset(prm.inst, 0, 18 * 8));
    CUdeviceptr dprm; CK(cudaMalloc((void **)&dprm, sizeof prm)); CK(cudaMemcpy((void *)dprm, &prm, sizeof prm, cudaMemcpyHostToDevice));
    // ---- kernel choice from a GPU sample (before any full launch, so the first sample launch is the pipeline's first) ----
    std::vector<float> sample_ms; double sample_wall_ms = 0, sample_p50 = 0, sample_p99 = 0;
    if (nsample > 0) {
        float4 *sq; unsigned *scand, *snbr; CK(cudaMalloc((void **)&sq, (size_t)nsample * sizeof(float4))); CK(cudaMalloc((void **)&scand, (size_t)nsample * 4)); CK(cudaMalloc((void **)&snbr, (size_t)nsample * S * 4));
        RParams sp = prm; sp.q = sq; sp.n = nsample; sp.ncand = scand; sp.nbr = snbr; sp.candlog = nullptr;
        CUdeviceptr dsp; CK(cudaMalloc((void **)&dsp, sizeof sp)); CK(cudaMemcpy((void *)dsp, &sp, sizeof sp, cudaMemcpyHostToDevice));
        std::vector<float4> hq(nsample); std::vector<unsigned> hc(nsample);
        cudaEvent_t s0, s1; CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1));
        for (int k = 0; k < 8; ++k) {   // each pass is one whole choice: gather, upload, clear, launch, read back, percentiles
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < nsample; ++i) hq[i] = Q[((size_t)i * TOTAL) / nsample];
            CK(cudaMemcpy(sq, hq.data(), (size_t)nsample * sizeof(float4), cudaMemcpyHostToDevice)); CK(cudaMemset(scand, 0, (size_t)nsample * 4));
            CK(cudaEventRecord(s0)); OX(optixLaunch(pipe, 0, dsp, sizeof sp, &sbt, nsample, 1, 1)); CK(cudaEventRecord(s1));
            CK(cudaMemcpy(hc.data(), scand, (size_t)nsample * 4, cudaMemcpyDeviceToHost));
            std::sort(hc.begin(), hc.end());
            auto at = [&](double f) { const double x = f * (nsample - 1); const int lo = (int)x; return hc[lo] + (x - lo) * ((double)hc[std::min(lo + 1, nsample - 1)] - hc[lo]); };
            sample_p50 = at(0.5); sample_p99 = at(0.99);
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CK(cudaEventSynchronize(s1)); float ms; CK(cudaEventElapsedTime(&ms, s0, s1)); sample_ms.push_back(ms);
            if (k == 7) sample_wall_ms = wall;
        }
    }
    // the pipeline's true first launch, timed (clock just before it; --prewarm spins first)
    float *dwarm; CK(cudaMalloc(&dwarm, 4)); unsigned long long *dclk; CK(cudaMalloc(&dclk, 16)); int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    auto before_first = [&]() { if (prewarm_ms > 0) { warm_spin<<<sms * 4, 256>>>((long long)prewarm_ms * 2500000ll, dwarm); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); } };
    auto mhz = [&]() { unsigned long long c[2]; clk_probe<<<1, 1>>>(dclk); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(c, dclk, 16, cudaMemcpyDeviceToHost)); return 1e3 * (double)c[0] / (double)c[1]; };
    float optix_first_ms = 0; double mhz_optix = 0, mhz_ttu = 0;
    { cudaEvent_t f0, f1; CK(cudaEventCreate(&f0)); CK(cudaEventCreate(&f1)); before_first(); mhz_optix = mhz();
      CK(cudaEventRecord(f0)); OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, TOTAL, 1, 1)); CK(cudaEventRecord(f1)); CK(cudaDeviceSynchronize()); CK(cudaEventElapsedTime(&optix_first_ms, f0, f1)); }
    std::vector<unsigned> onbr((size_t)TOTAL * S), oncand(TOTAL); unsigned long long inst[18];
    std::vector<unsigned> ocl(have_cl ? (size_t)TOTAL * 256 : 1); if (have_cl) CK(cudaMemcpy(ocl.data(), prm.candlog, ocl.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(onbr.data(), prm.nbr, onbr.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(oncand.data(), prm.ncand, TOTAL * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(inst, prm.inst, sizeof inst, cudaMemcpyDeviceToHost));
    std::vector<float> optix_ms;
    if (orep > 0) {
        cudaEvent_t a0, a1; CK(cudaEventCreate(&a0)); CK(cudaEventCreate(&a1));
        for (int k = 0; k < orep; ++k) {
            CK(cudaMemset(prm.nbr, 0, (size_t)TOTAL * S * 4)); CK(cudaMemset(prm.ncand, 0, (size_t)TOTAL * 4)); CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(a0)); OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, TOTAL, 1, 1)); CK(cudaEventRecord(a1)); CK(cudaEventSynchronize(a1));
            float ms; CK(cudaEventElapsedTime(&ms, a0, a1)); optix_ms.push_back(ms);
        }
    }
    // ---- checks before anything is handed to ttu_one ----
    const unsigned long long A = inst[0]; const unsigned ident[16] = {0, 1, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0};
    bool inst_ok = true; for (int k = 0; k < 16; ++k) inst_ok &= (unsigned)inst[1 + k] == ident[k];
    const unsigned c3_34 = (unsigned)inst[17]; const bool c3_ok = c3_34 == 0x00011000u;
    unsigned long long off = 0; CK(cudaMemcpy(&off, (void *)(gas + 0x20), 8, cudaMemcpyDeviceToHost)); const unsigned long long root = (unsigned long long)gas + off;
    const bool handle_ok = (h & ~0x3fULL) == (unsigned long long)gas && (h & 0x3f) == 0xc && (gas & 0x7f) == 0, align_ok = (A & 0x3f) == 0 && (root & 0x7f) == 0;
    unsigned rec_off = 0; CK(cudaMemcpy(&rec_off, (void *)(gas + 0xa0), 4, cudaMemcpyDeviceToHost));
    if (gas_file) { std::vector<char> gb(bs.outputSizeInBytes); CK(cudaMemcpy(gb.data(), (void *)gas, gb.size(), cudaMemcpyDeviceToHost)); FILE *gf = fopen(gas_file, "wb"); fwrite(gb.data(), 1, gb.size(), gf); fclose(gf); }
    if (((unsigned long long)gas & 0xffffffffull) + bs.outputSizeInBytes >= 0x100000000ull) { fprintf(stderr, "the GAS straddles a 4 GB boundary (the record pointer is advanced in 32 bits)\n"); return 2; }
    printf("rtnn: %d points r %g, %u queries (%d blocks x %d warps), gas 0x%llx size %zu root 0x%llx inst 0x%llx inst_ok %d c3_34 0x%x handle_ok %d align_ok %d rec_off 0x%x\n", npts, r, TOTAL, blocks, warps,
           (unsigned long long)gas, (size_t)bs.outputSizeInBytes, root, A, inst_ok, c3_34, handle_ok, align_ok, rec_off);
    // ---- CPU reference (same float expression, uniform grid) ----
    const int G = std::max(1, std::min(256, (int)std::floor(1.0 / std::max(r, 1e-4f)))); std::vector<std::vector<int>> cell((size_t)G * G * G);
    auto cidx = [&](float v) { int c = (int)(v * G); return std::min(G - 1, std::max(0, c)); };
    for (int i = 0; i < npts && !nocpu; ++i) cell[((size_t)cidx(P[i].x) * G + cidx(P[i].y)) * G + cidx(P[i].z)].push_back(i);
    auto cpu_nbrs = [&](unsigned qi, size_t *ambig) {
        std::vector<unsigned> res; if (nocpu) { for (unsigned k = 0; k < std::min<unsigned>(onbr[(size_t)qi * S], cap); ++k) res.push_back(onbr[(size_t)qi * S + 1 + k]); std::sort(res.begin(), res.end()); return res; } const float4 q = Q[qi]; const int cx = cidx(q.x), cy = cidx(q.y), cz = cidx(q.z); const int span = 1 + (int)std::ceil(r * G);
        for (int x = std::max(0, cx - span); x <= std::min(G - 1, cx + span); ++x) for (int y = std::max(0, cy - span); y <= std::min(G - 1, cy + span); ++y) for (int z = std::max(0, cz - span); z <= std::min(G - 1, cz + span); ++z)
            for (int i : cell[((size_t)x * G + y) * G + z]) {
                const float4 p = P[i]; const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                if (d2 <= r2) res.push_back(i);
                const double D = (double)dx * dx + (double)dy * dy + (double)dz * dz; if (ambig && std::fabs(D - (double)r2) < 1e-6 * r2) ++*ambig;
            }
        std::sort(res.begin(), res.end()); return res;
    };
    if (!inst_ok || !c3_ok || !handle_ok || !align_ok) { fprintf(stderr, "check failed, ttu_one not launched\n"); return 3; }
    FILE *jf = fopen(argv[3], "w");
    size_t onb_total = 0, ocand_total = 0; for (unsigned i = 0; i < TOTAL; ++i) { onb_total += onbr[(size_t)i * S]; ocand_total += oncand[i]; }
    fprintf(jf, "{\n \"mode\": \"%s\", \"pts\": %d, \"r\": %.9g, \"seed\": %u, \"queries\": %u, \"blocks\": %d, \"warps\": %d, \"gas\": \"0x%llx\", \"gas_size\": %zu, \"rec_off\": %u, \"c3_34\": \"0x%08x\",\n",
            mode.c_str(), npts, r, seed, TOTAL, blocks, warps, (unsigned long long)gas, (size_t)bs.outputSizeInBytes, rec_off, c3_34);
    if (nsample > 0) {
        const double sS = sample_p99 / std::max(sample_p50, 1.0);
        fprintf(jf, " \"sample\": {\"n\": %d, \"p50\": %.4f, \"p99\": %.4f, \"S\": %.4f, \"build\": \"%s\", \"choice_wall_ms\": %.5f, \"launch_ms\": [", nsample, sample_p50, sample_p99, sS, sS >= 3.0 ? "quad" : "sched", sample_wall_ms);
        for (size_t k = 0; k < sample_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", sample_ms[k]);
        fprintf(jf, "]},\n");
        printf("sample %d: S %.3f (p50 %.1f p99 %.1f) -> %s; first launch %.4f ms, later %.4f ms, whole choice %.4f ms\n", nsample, sS, sample_p50, sample_p99, sS >= 3.0 ? "quad" : "sched", sample_ms[0], sample_ms.back(), sample_wall_ms);
    }
    fprintf(jf, " \"optix_first_ms\": %.6f, \"mhz_before_optix_first\": %.1f, \"prewarm_ms\": %d, \"prelaunch\": %d,\n", optix_first_ms, mhz_optix, prewarm_ms, (int)prelaunch);
    fprintf(jf, " \"optix_ms\": [");
    for (size_t k = 0; k < optix_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", optix_ms[k]);
    fprintf(jf, "], \"optix_neighbours\": %zu, \"optix_candidates\": %zu", onb_total, ocand_total);
    if (sw_n > 0) {   // software walk of OptiX's own tree in this process (SwHw_1): table of the points by record, launches timed with events, checked against OptiX's lists, node and candidate counts in a separate launch
        std::vector<unsigned> recs((size_t)npts * 2); CK(cudaMemcpy(recs.data(), (void *)(gas + rec_off), recs.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float4> T(npts); for (int j = 0; j < npts; ++j) { const unsigned pr = recs[2 * (size_t)j]; if (pr >= (unsigned)npts) { fprintf(stderr, "sw: record %d names primitive %u\n", j, pr); return 2; } T[j] = make_float4(P[pr].x, P[pr].y, P[pr].z, bitsf(pr)); }
        float4 *dT; CK(cudaMalloc((void **)&dT, T.size() * 16)); CK(cudaMemcpy(dT, T.data(), T.size() * 16, cudaMemcpyHostToDevice));
        unsigned *dsw, *dcn, *dcc; const size_t msz = (size_t)TOTAL * (cap + 4) * 4; CK(cudaMalloc((void **)&dsw, std::max(msz, (size_t)TOTAL * S * 4))); CK(cudaMalloc((void **)&dcn, (size_t)TOTAL * 4)); CK(cudaMalloc((void **)&dcc, (size_t)TOTAL * 4));
        const unsigned bias32 = (unsigned)(((unsigned long long)gas + rec_off) >> 3), rootn = (unsigned)((root - (unsigned long long)gas) >> 7); const unsigned grid = (TOTAL + sw_block - 1) / sw_block;
        cudaEvent_t s0, s1; CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1)); std::vector<float> sw_ms;
        if (!(sw_var == 0 || sw_var == 1 || sw_var == 2 || sw_var == 3 || sw_var == 5 || sw_var == 8 || sw_var == 9 || sw_var == 10 || sw_var == 11 || sw_var == 13 || sw_var == 15 || (sw_var == 100 && sw_block == 128))) { fprintf(stderr, "--sw-variant: bit sums of 1 (shared stack 24), 5 (shared stack 8), 2 (prefetch), 8 (SIMD box test) or 100 (16 lanes per query, block 128)\n"); return 2; }
        const unsigned cgrid = (unsigned)(((size_t)TOTAL * 16 + 127) / 128);
        auto launch = [&]() {
            const unsigned char *g_ = (const unsigned char *)gas;
            switch (sw_var) {
#define SWC(V) case V: sw_walk<false, V><<<grid, sw_block>>>(g_, rootn, bias32, dT, dQ, TOTAL, r2, cap, (unsigned)S, dsw, nullptr, nullptr); break;
              SWC(0) SWC(1) SWC(2) SWC(3) SWC(5) SWC(8) SWC(9) SWC(10) SWC(11) SWC(13) SWC(15)
default: sw_coop<<<cgrid, 128>>>(g_, rootn, bias32, dT, dQ, TOTAL, r2, cap, (unsigned)S, dsw); }
        };
        for (int k = 0; k < sw_n; ++k) { CK(cudaMemset(dsw, 0, (size_t)TOTAL * S * 4)); CK(cudaDeviceSynchronize()); CK(cudaEventRecord(s0)); launch(); CK(cudaEventRecord(s1)); CK(cudaEventSynchronize(s1)); CK(cudaGetLastError()); float ms; CK(cudaEventElapsedTime(&ms, s0, s1)); sw_ms.push_back(ms); }
        std::vector<unsigned> swo((size_t)TOTAL * S); CK(cudaMemcpy(swo.data(), dsw, swo.size() * 4, cudaMemcpyDeviceToHost));
        size_t sw_bad = 0, sw_ovf = 0, sw_capped = 0; long long sw_first = -1;
        for (unsigned i = 0; i < TOTAL; ++i) {
            const unsigned *a = &swo[(size_t)i * S], *b = &onbr[(size_t)i * S]; bool ok = a[0] == b[0];
            if (a[0] == 0xffffffffu) { ++sw_ovf; ok = false; }
            else if (b[0] > cap) ++sw_capped;
            else if (ok) { std::vector<unsigned> x(a + 1, a + 1 + a[0]), y(b + 1, b + 1 + b[0]); std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end()); ok = x == y; }
            if (!ok) { ++sw_bad; if (sw_first < 0) sw_first = i; }
        }
        if (sw_var == 100) { CK(cudaMemset(dcn, 0, TOTAL * 4)); CK(cudaMemset(dcc, 0, TOTAL * 4)); } else { CK(cudaMemset(dsw, 0, msz)); sw_walk<true, 0><<<grid, sw_block>>>((const unsigned char *)gas, rootn, bias32, dT, dQ, TOTAL, r2, cap, (unsigned)S, dsw, dcn, dcc); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
        std::vector<unsigned> hn(TOTAL), hc(TOTAL); CK(cudaMemcpy(hn.data(), dcn, TOTAL * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hc.data(), dcc, TOTAL * 4, cudaMemcpyDeviceToHost));
        double sn = 0, sc = 0; for (unsigned i = 0; i < TOTAL; ++i) { sn += hn[i]; sc += hc[i]; }
        double sus_t0 = 0, sus_t1 = 0; long sus_n = 0;
        if (sw_sustain > 0) {
            auto mono = []() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; };
            sus_t0 = mono(); while (mono() - sus_t0 < sw_sustain) { if (!sw_nomemset) CK(cudaMemset(dsw, 0, msz)); launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); ++sus_n; } sus_t1 = mono();
        }
        double ms_t0 = 0, ms_t1 = 0; long ms_n = 0;
        if (memset_sustain > 0) {
            auto mono = []() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; };
            ms_t0 = mono(); while (mono() - ms_t0 < memset_sustain) { CK(cudaMemset(dsw, 0, msz)); CK(cudaDeviceSynchronize()); ++ms_n; } ms_t1 = mono();
        }
        fprintf(jf, ",\n \"sw_block\": %d, \"sw_variant\": %d, \"sw_ms\": [", sw_block, sw_var); for (size_t k = 0; k < sw_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", sw_ms[k]); fprintf(jf, "]");
        fprintf(jf, ", \"sw_bad_vs_optix\": %zu, \"sw_overflow\": %zu, \"sw_capped_queries\": %zu, \"sw_first_bad\": %lld, \"sw_nodes_per_query\": %.4f, \"sw_candidates_per_query\": %.4f", sw_bad, sw_ovf, sw_capped, sw_first, sn / TOTAL, sc / TOTAL);
        fprintf(jf, ", \"sw_sustain_t0\": %.6f, \"sw_sustain_t1\": %.6f, \"sw_sustain_launches\": %ld, \"memset_t0\": %.6f, \"memset_t1\": %.6f, \"memset_launches\": %ld, \"memset_bytes\": %zu", sus_t0, sus_t1, sus_n, ms_t0, ms_t1, ms_n, msz);
        printf("sw: bad vs OptiX %zu (overflow %zu, capped %zu), nodes/query %.2f candidates/query %.2f, last launch %.4f ms\n", sw_bad, sw_ovf, sw_capped, sn / TOTAL, sc / TOTAL, sw_ms.back());
        if (sw_bad) { fprintf(stderr, "software walk differs from OptiX (first bad query %lld)\n", sw_first); }
    }
    if (optix_only || (no_ttu)) { fprintf(jf, "\n}\n"); fclose(jf); printf("optix only: neighbours %zu candidates %zu\n", onb_total, ocand_total); return 0; }
    // ---- register image ----
    const size_t IMG = (size_t)TOTAL * N;
    const size_t TRW = trace ? (size_t)TOTAL * 2048 : 0;   // trace words (8 KB per lane)
    const size_t ONW = compact ? std::max(IMG, (size_t)TOTAL * OW) : IMG;   // out words: a compact record is OW words per lane, more than N when --cap > 88 (stage 0 caught the old IMG size, 2026-12-04)
    unsigned *dout = dalloc_lo32<unsigned>(ONW + TRW), *din; CK(cudaMalloc((void **)&din, IMG * 4));
    int *dti = nullptr; float *dtd = nullptr; if (topk_k) { if (topk_k < 1 || topk_k > 50 || !compact) { fprintf(stderr, "--topk K (1..50) needs --compact\n"); return 2; } CK(cudaMalloc((void **)&dti, (size_t)TOTAL * topk_k * 4)); CK(cudaMalloc((void **)&dtd, (size_t)TOTAL * topk_k * 4)); }
    std::vector<float> topk_ms;
    unsigned long long *drecs = nullptr; std::vector<unsigned> fake_prim(TOTAL, 0);
    unsigned *dr = nullptr; if (mode == "inject") { dr = dalloc_lo32<unsigned>((size_t)TOTAL * 256); }   // 2 runs of up to 64 records (2 words each) per lane
    std::vector<unsigned> in(IMG, 0), outv(ONW + TRW, 0x77777777u);
    const unsigned long long st0 = root; const unsigned start_flags = 0x2484000u;
    static const unsigned CNTS[7] = {1, 2, 3, 8, 17, 31, 63}; std::vector<std::vector<unsigned>> fake_run(TOTAL), fake_run2(TOTAL); std::vector<unsigned> cnt1(TOTAL, 0), cnt2(TOTAL, 0);
    // inject: lane i gets answer 1 for CNTS[i % 7] records in round 1 and answer 2 (CNTS[(i / 7 + 3) % 7] records, the next consecutive run) in every later round
    if (mode == "inject") { std::vector<unsigned> rv((size_t)TOTAL * 256, 0); std::mt19937 r2g(seed + 99);
        for (unsigned i = 0; i < TOTAL; ++i) { cnt1[i] = CNTS[i % 7]; cnt2[i] = CNTS[(i / 7 + 3) % 7];
            for (unsigned j = 0; j < cnt1[i]; ++j) { const unsigned p = (unsigned)(r2g() % npts); fake_run[i].push_back(p); rv[(size_t)i * 256 + 2 * j] = p; }
            for (unsigned j = 0; j < cnt2[i]; ++j) { const unsigned p = (unsigned)(r2g() % npts); fake_run2[i].push_back(p); rv[(size_t)i * 256 + 128 + 2 * j] = p; } }
        CK(cudaMemcpy(dr, rv.data(), rv.size() * 4, cudaMemcpyHostToDevice)); }
    for (unsigned i = 0; i < TOTAL; ++i) {
        unsigned *R = &in[(size_t)i * N];
        lane_image(R, Q[i], A, st0, start_flags, words, dir_x);
        // the trace address is absolute: the template's stores are [R.64] with a memory descriptor, not base + offset
        if (trace) { const unsigned long long tro = (unsigned long long)dout + (unsigned long long)IMG * 4 + (unsigned long long)i * 8192; R[18] = (unsigned)tro; R[19] = (unsigned)(tro >> 32); }
        R[90] = 0; R[6] = (unsigned)(unsigned long long)dP; R[7] = (unsigned)((unsigned long long)dP >> 32); R[8] = fbits(r2);
        if (mode == "inject") { const unsigned long long ra = (unsigned long long)(dr + 256 * i) >> 3, rb = (unsigned long long)(dr + 256 * i + 128) >> 3; R[33] = 0xa0000000u | cnt1[i]; R[3] = 1; R[44] = (unsigned)ra; R[45] = (unsigned)(ra >> 32);
            R[59] = 0xa0000000u | cnt2[i]; R[60] = (unsigned)rb; R[61] = (unsigned)(rb >> 32); }   // answer 2 reaches R33, R44:R45 through the swap (R33 <- R59, R44:R45 <- R60:R61), R3 <- R71
    }
    if (recpts) {   // the point of record j at table[j]: the kernel computes table + 2 x (record address - record table) in 32 bits (R6), high word R7
        const size_t nrec = mode == "inject" ? (size_t)TOTAL * 128 : (size_t)npts;
        std::vector<unsigned> recs(nrec * 2);
        const unsigned long long recbase = mode == "inject" ? (unsigned long long)dr : (unsigned long long)gas + rec_off;
        CK(cudaMemcpy(recs.data(), (void *)recbase, nrec * 8, cudaMemcpyDeviceToHost));
        std::vector<float4> T(nrec + (oct ? 7 : quad ? 3 : 0), make_float4(0.f, 0.f, 0.f, 0.f));   // --quad reads up to 3 entries past a run: never used (the kernel tests the run's count)
        for (size_t j = 0; j < nrec; ++j) { const unsigned pr = recs[2 * j]; if (pr >= (unsigned)npts) { fprintf(stderr, "record %zu names primitive %u of %d\n", j, pr, npts); return 2; } T[j] = make_float4(P[pr].x, P[pr].y, P[pr].z, bitsf(pr)); }
        float4 *dT = dalloc_lo32<float4>(T.size()); CK(cudaMemcpy(dT, T.data(), T.size() * 16, cudaMemcpyHostToDevice));
        if ((recbase & 0xffffffffull) + nrec * 8 >= 0x100000000ull || ((unsigned long long)dT & 15)) { fprintf(stderr, "record or point table unsuitable\n"); return 2; }
        const unsigned r6 = (unsigned)((unsigned long long)dT) - 2u * (unsigned)recbase, r7 = (unsigned)((unsigned long long)dT >> 32);
        for (unsigned i = 0; i < TOTAL; ++i) { in[(size_t)i * N + 6] = r6; in[(size_t)i * N + 7] = r7; }
    }
    if (compact) {   // shared constant record (lane 0's words), then each lane's words that differ between lanes
        static const int PL[10] = {12, 82, 83, 3, 33, 44, 45, 59, 60, 61};
        bool per[N] = {false}; for (int k : PL) per[k] = true; per[52] = per[56] = per[57] = true;
        std::vector<unsigned> cin((size_t)N + (size_t)TOTAL * 12, 0);
        for (int k = 0; k < N; ++k) cin[k] = in[k];
        for (unsigned i = 0; i < TOTAL; ++i) {
            const unsigned *R = &in[(size_t)i * N];
            for (int k = 0; k < N; ++k) if (!per[k] && R[k] != in[k]) { fprintf(stderr, "--compact: word %d differs between lanes\n", k); return 2; }
            if (R[52] != R[12] || R[56] != R[82] || R[57] != R[83]) { fprintf(stderr, "--compact: origin copies differ\n"); return 2; }
            for (int s = 0; s < 10; ++s) cin[(size_t)N + (size_t)i * 12 + s] = R[PL[s]];
        }
        CK(cudaMemcpy(din, cin.data(), cin.size() * 4, cudaMemcpyHostToDevice));
    } else CK(cudaMemcpy(din, in.data(), IMG * 4, cudaMemcpyHostToDevice));
    // the kernel adds to the out pointer in 32 bits (neighbour cursor): refuse a window that crosses 4 GB
    if ((((unsigned long long)dout) & 0xffffffffull) + (ONW + TRW) * 4 >= 0x100000000ull) { fprintf(stderr, "out buffer straddles a 4 GB boundary\n"); return 2; }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<float> ttu_ms; cudaError_t e = cudaSuccess;
    for (int it = 0; it < repeat && e == cudaSuccess; ++it) {
        std::vector<unsigned> fill(ONW + TRW, 0x77777777u); CK(cudaMemcpy(dout, fill.data(), (ONW + TRW) * 4, cudaMemcpyHostToDevice));
        if (it == 0) {
            before_first();
            if (prelaunch) { ttu_one<<<1, LANES>>>(din, dout); e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize(); if (e != cudaSuccess) break; }
            mhz_ttu = mhz();
        }
        CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
        if (serial) { for (unsigned q = 0; q < TOTAL && e == cudaSuccess; ++q) { ttu_one<<<1, 32>>>(din + (size_t)q * N, dout + (size_t)q * N); e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize(); } }
        else ttu_one<<<blocks, LANES>>>(din, dout);
        cudaEvent_t t0 = nullptr, t1 = nullptr;   // 2026-12-06 (Arkade timing, same timer): no host synchronization between the two kernels inside the e0..e1 span; the top kernel's own time is read after e1
        if (topk_k && e == cudaSuccess) { CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1)); CK(cudaEventRecord(t0)); if (g_topk_heap) topk_heap_kernel<<<(TOTAL + 127) / 128, 128>>>(dP, dQ, dout, OW, TOTAL, topk_k, r * r, dti, dtd); else topk_kernel<<<(TOTAL + 127) / 128, 128>>>(dP, dQ, dout, OW, cap, TOTAL, topk_k, r2, dti, dtd); CK(cudaEventRecord(t1)); }
        CK(cudaEventRecord(e1)); e = cudaGetLastError(); if (e == cudaSuccess) e = cudaEventSynchronize(e1);
        if (e == cudaSuccess) { float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ttu_ms.push_back(ms); if (t0) { float tm; CK(cudaEventElapsedTime(&tm, t0, t1)); topk_ms.push_back(tm); } }
    }
    double sus_t0 = 0, sus_t1 = 0; long sus_n = 0;
    if (sustain_s > 0 && e == cudaSuccess) {   // same launch with the out buffer refilled by a device memset (0x77 bytes = 0x77777777 words) before each launch (without the refill the kernel returns at once: 2026-12-06)
        auto mono = []() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; };
        sus_t0 = mono();
        while (mono() - sus_t0 < sustain_s && e == cudaSuccess) { CK(cudaMemset(dout, 0x77, (ONW + TRW) * 4)); ttu_one<<<blocks, LANES>>>(din, dout); e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize(); ++sus_n; }
        sus_t1 = mono();
    }
    if (topk_k && e == cudaSuccess && topk_out) { std::vector<int> hi((size_t)TOTAL * topk_k); std::vector<float> hd((size_t)TOTAL * topk_k); CK(cudaMemcpy(hi.data(), dti, hi.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hd.data(), dtd, hd.size() * 4, cudaMemcpyDeviceToHost));
        FILE *tf = fopen(topk_out, "wbx"); if (!tf) { fprintf(stderr, "cannot create %s\n", topk_out); return 2; } fwrite(hi.data(), 4, hi.size(), tf); fwrite(hd.data(), 4, hd.size(), tf); fclose(tf); }
    if (topk_k) { fprintf(jf, ",\n \"topk_k\": %d, \"topk_ms\": [", topk_k); for (size_t k = 0; k < topk_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", topk_ms[k]); fprintf(jf, "]"); }
    if (e == cudaSuccess) CK(cudaMemcpy(outv.data(), dout, (ONW + TRW) * 4, cudaMemcpyDeviceToHost));
    fprintf(jf, ",\n \"sustain_t0\": %.6f, \"sustain_t1\": %.6f, \"sustain_launches\": %ld", sus_t0, sus_t1, sus_n);
    fprintf(jf, ",\n \"mhz_before_ttu_first\": %.1f, \"ttu_status\": \"%s\", \"ttu_ms\": [", mhz_ttu, cudaGetErrorString(e));
    for (size_t k = 0; k < ttu_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", ttu_ms[k]);
    fprintf(jf, "]");
    // ---- compare ----
    size_t bad_ours_optix = 0, bad_ours_cpu = 0, bad_optix_cpu = 0, ambiguous = 0, unfinished = 0, capped = 0, checked = 0, same_order = 0, ses_eq_cand = 0, ses_cand_p1 = 0, ses_other = 0; long long first_bad = -1; unsigned maxnb = 0;
    std::vector<unsigned> ses(TOTAL), cnt(TOTAL), sess_cyc(TOTAL), tot_cyc(TOTAL), left(TOTAL); std::vector<std::vector<unsigned>> expv(TOTAL);
    for (unsigned i = 0; i < TOTAL && e == cudaSuccess; ++i) {
        const unsigned *O = &outv[(size_t)i * (compact ? OW : N)];
        cnt[i] = O[compact ? 0 : 6]; ses[i] = O[compact ? 1 : 7]; sess_cyc[i] = compact ? 0 : O[9] - O[8]; tot_cyc[i] = compact ? 0 : O[11] - O[10]; left[i] = O[compact ? 2 : 13];
        std::vector<unsigned> ours; for (unsigned k = 0; k < std::min<unsigned>(cnt[i], cap); ++k) ours.push_back(O[(compact ? 3 : 16) + k]);
        std::vector<unsigned> ox; for (unsigned k = 0; k < std::min<unsigned>(onbr[(size_t)i * S], cap); ++k) ox.push_back(onbr[(size_t)i * S + 1 + k]);
        std::vector<unsigned> cpu;
        if (mode == "inject") {   // expected: the fake candidate's primitive, if within r (same expression)
            auto inside = [&](unsigned pp) { const float4 p = P[pp], q = Q[i]; const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; return fmaf(dz, dz, fmaf(dy, dy, dx * dx)) <= r2; };
            for (unsigned pp : fake_run[i]) if (inside(pp)) cpu.push_back(pp);
            for (int rr = 1; rr < inject_rounds; ++rr) for (unsigned pp : fake_run2[i]) if (inside(pp)) cpu.push_back(pp);
            ox = cpu;   // no OptiX reference in inject mode
            if (ses[i] != (unsigned)inject_rounds) ++unfinished;
        } else { cpu = cpu_nbrs(i, &ambiguous); }
        expv[i] = cpu;
        if (knn_kind) {   // the reference heap: a CPU insert of the candidates in OptiX's call order (as the any hit program: accept if d < worst, place after equal distances)
            const unsigned *O = &outv[(size_t)i * OW]; const bool ocap_k = onbr[(size_t)i * S] > cap; capped += ocap_k; ++checked; maxnb = std::max(maxnb, onbr[(size_t)i * S]);
            const std::vector<unsigned> cand = mode == "inject" ? cpu : ox;
            if (dump_heap) { static FILE *hf = nullptr; if (!hf) { hf = fopen(dump_heap, "wbx"); if (!hf) { fprintf(stderr, "cannot create %s\n", dump_heap); return 2; } } fwrite(O, 4, KK == 16 ? 35 : 3 + KK, hf); if (i + 1 == TOTAL) fclose(hf); }
            const unsigned left_w = O[2]; unfinished += mode == "inject" ? (O[1] != (unsigned)inject_rounds) : (left_w == 0);
            if (ocap_k && mode != "inject") continue;   // the reference list was cut: not checked here (counted in capped_queries)
            const unsigned want_n = !strcmp(knn_kind, "none") ? 0u : (unsigned)cand.size();
            bool ok = O[0] == want_n;
            if (!strcmp(knn_kind, "full")) {
                auto dist = [&](unsigned pp) { const float4 p = P[pp], q = Q[i]; const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; return fmaf(dz, dz, fmaf(dy, dy, dx * dx)); };
                std::vector<std::pair<float, unsigned>> h(KK, {FLT_MAX, 0xffffffffu});
                for (unsigned pp : cand) { const float d = dist(pp); if (d < h[KK - 1].first) { int k = KK - 1; while (k > 0 && h[k - 1].first > d) { h[k] = h[k - 1]; --k; } h[k] = {d, pp}; } }
                std::vector<std::pair<unsigned, unsigned>> mine, ref; const float last = h[KK - 1].first;
                for (int k = 0; k < KK; ++k) {
                    const unsigned id = O[3 + k], db = KK == 16 ? O[19 + k] : (id != 0xffffffffu ? fbits(dist(id)) : fbits(FLT_MAX)); ok &= db == fbits(h[k].first);
                    if (id != 0xffffffffu) ok &= id < (unsigned)npts && fbits(dist(id)) == db;
                    if (bitsf(db) < last) mine.push_back({db, id}); if (h[k].first < last) ref.push_back({fbits(h[k].first), h[k].second});
                }
                std::sort(mine.begin(), mine.end()); std::sort(ref.begin(), ref.end()); ok &= mine == ref;   // below the 16th distance the ids must agree; at it any of the tied points
            }
            if (!ok) { ++bad_ours_cpu; if (mode != "inject") ++bad_ours_optix; if (first_bad < 0) { first_bad = i; printf("knn bad lane %u: count %u want %u, first ids %u %u %u d %g %g\n", i, O[0], want_n, O[3], O[4], O[5], bitsf(O[19]), bitsf(O[20])); } }
            continue;
        }
        const bool ocap = onbr[(size_t)i * S] > cap; maxnb = std::max(maxnb, onbr[(size_t)i * S]); capped += ocap; ++checked; if (nocpu && ocap && mode != "inject") cpu.resize(onbr[(size_t)i * S]);   // the CPU stand in carries OptiX's full count
        std::vector<unsigned> a = ours, b = ox, c = cpu; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); std::sort(c.begin(), c.end());
        if (dump_lists) { static FILE *df = nullptr; if (!df) { df = fopen(dump_lists, "wbx"); if (!df) { fprintf(stderr, "cannot create %s\n", dump_lists); return 2; } } const unsigned na = (unsigned)a.size(), nb = (unsigned)b.size(); fwrite(&na, 4, 1, df); fwrite(a.data(), 4, na, df); fwrite(&nb, 4, 1, df); fwrite(b.data(), 4, nb, df); if (i + 1 == TOTAL) fclose(df); }
        const bool eq_ob = mode == "inject" ? true : (cnt[i] == onbr[(size_t)i * S] && a == b), eq_oc = (cnt[i] == cpu.size() || (ocap && cnt[i] > cap)) && (ocap || a == c), eq_xc = mode == "inject" ? true : (onbr[(size_t)i * S] == cpu.size() && (ocap || b == c));
        if (mode == "inject") { if (!(cnt[i] == cpu.size() && ours == std::vector<unsigned>(cpu.begin(), cpu.begin() + std::min<size_t>(cpu.size(), cap)))) { ++bad_ours_cpu; if (first_bad < 0) first_bad = i; if (bad_ours_cpu <= 12) printf("bad lane %u (warp %u, lane %u, count1 %u): ours cnt %u [%u %u %u ...] expect %zu\n", i, i / 32, i % 32, cnt1[i], cnt[i], a.size() > 0 ? a[0] : 0u, a.size() > 1 ? a[1] : 0u, a.size() > 2 ? a[2] : 0u, cpu.size()); } continue; }
        bad_ours_optix += !eq_ob; bad_ours_cpu += !eq_oc; bad_optix_cpu += !eq_xc; if ((!eq_ob || !eq_oc) && first_bad < 0) first_bad = i;
        same_order += (ours == ox);
        if (ses[i] == oncand[i]) ++ses_eq_cand; else if (ses[i] == oncand[i] + 1) ++ses_cand_p1; else ++ses_other;
        unfinished += left[i] == 0 && (compact || (O[85] | O[86] | O[87] | O[88] | O[89] | O[90] | O[91] | O[92]) != 0);   // last answer's pending words (slots 80..92)
    }
    auto pct = [&](std::vector<unsigned> v, double f) { if (v.empty()) return 0u; std::sort(v.begin(), v.end()); return v[(size_t)(f * (v.size() - 1))]; };
    double sum_ses = 0, sum_eff_num = 0, sum_eff_den = 0, sum_cyc = 0, sum_sess = 0;
    for (unsigned i = 0; i < TOTAL && e == cudaSuccess; ++i) { sum_ses += ses[i]; sum_cyc += tot_cyc[i]; sum_sess += sess_cyc[i]; }
    for (unsigned w = 0; w < TOTAL / 32 && e == cudaSuccess; ++w) { unsigned mx = 0, sm = 0; for (int l = 0; l < 32; ++l) { mx = std::max(mx, ses[w * 32 + l]); sm += ses[w * 32 + l]; } sum_eff_num += sm; sum_eff_den += 32.0 * mx; }
    fprintf(jf, ",\n \"checked\": %zu, \"bad_ours_vs_optix\": %zu, \"bad_ours_vs_cpu\": %zu, \"bad_optix_vs_cpu\": %zu, \"ambiguous_boundary_pairs\": %zu, \"capped_queries\": %zu, \"unfinished\": %zu, \"first_bad\": %lld,\n",
            checked, bad_ours_optix, bad_ours_cpu, bad_optix_cpu, ambiguous, capped, unfinished, first_bad);
    fprintf(jf, " \"cap\": %u, \"max_neighbours\": %u, \"order_equal\": %zu, \"sessions_eq_candidates\": %zu, \"sessions_eq_candidates_plus1\": %zu, \"sessions_other\": %zu,\n", cap, maxnb, same_order, ses_eq_cand, ses_cand_p1, ses_other);
    fprintf(jf, " \"mean_sessions\": %.6f, \"sessions_p50\": %u, \"sessions_p90\": %u, \"sessions_max\": %u, \"lane_efficiency\": %.6f, \"mean_neighbours\": %.6f,\n",
            sum_ses / TOTAL, pct(ses, 0.5), pct(ses, 0.9), pct(ses, 1.0), sum_eff_den > 0 ? sum_eff_num / sum_eff_den : 0.0, (double)onb_total / TOTAL);
    fprintf(jf, " \"loop_cycles_mean\": %.1f, \"loop_cycles_p50\": %u, \"loop_cycles_p90\": %u, \"session_cycles_mean\": %.1f, \"session_cycles_p50\": %u, \"session_cycles_p90\": %u",
            sum_cyc / TOTAL, pct(tot_cyc, 0.5), pct(tot_cyc, 0.9), sum_sess / TOTAL, pct(sess_cyc, 0.5), pct(sess_cyc, 0.9));
    if (!stats_only) {   // per lane detail for the first 64 lanes
        fprintf(jf, ",\n \"lanes\": [");
        for (unsigned i = 0; i < std::min<unsigned>(TOTAL, 64) && e == cudaSuccess; ++i) {
            const unsigned *O = &outv[(size_t)i * N]; fprintf(jf, "%s{\"cnt\": %u, \"ses\": %u, \"optix_cnt\": %u, \"optix_cand\": %u, \"sess_cyc\": %u, \"loop_cyc\": %u, \"left\": %u, \"ours\": [", i ? "," : "", cnt[i], ses[i], onbr[(size_t)i * S], oncand[i], sess_cyc[i], tot_cyc[i], left[i]);
            for (unsigned k = 0; k < std::min<unsigned>(cnt[i], 64); ++k) fprintf(jf, "%s%u", k ? "," : "", O[16 + k]);
            fprintf(jf, "], \"expect\": ["); for (size_t k = 0; k < expv[i].size() && k < 64; ++k) fprintf(jf, "%s%u", k ? "," : "", expv[i][k]);
            fprintf(jf, "], \"optix\": ["); for (unsigned k = 0; k < std::min<unsigned>(onbr[(size_t)i * S], 64); ++k) fprintf(jf, "%s%u", k ? "," : "", onbr[(size_t)i * S + 1 + k]);
            fprintf(jf, "], \"last\": [%u,\"%08x\",\"%08x\",\"%08x\",\"%08x\"], \"dbg\": [", O[80], O[81], O[82], O[83], O[84]);
            for (int k = 20; k < 32; ++k) fprintf(jf, "%s\"%08x\"", k > 20 ? "," : "", O[k]);
            fprintf(jf, "]}");
        }
        fprintf(jf, "]");
    }
    { std::vector<unsigned> rt((size_t)npts * 2); CK(cudaMemcpy(rt.data(), (void *)(gas + rec_off), rt.size() * 4, cudaMemcpyDeviceToHost));   // the GAS record table (word 0 = primitive index) and OptiX's full candidate sequence per query
      fprintf(jf, ",\n \"rec_prim\": ["); for (int k = 0; k < npts; ++k) fprintf(jf, "%s%u", k ? "," : "", rt[(size_t)k * 2]);
      fprintf(jf, "],\n \"optix_cands\": ["); for (unsigned i = 0; have_cl && i < std::min<unsigned>(TOTAL, 64); ++i) { fprintf(jf, "%s[", i ? "," : ""); for (unsigned k = 0; k < std::min<unsigned>(oncand[i], 256); ++k) fprintf(jf, "%s%u", k ? "," : "", ocl[(size_t)i * 256 + k]); fprintf(jf, "]"); }
      fprintf(jf, "]"); }
    if (trace && e == cudaSuccess) {   // the answer registers of every session of the first 64 lanes: [R2,R3,R30,R31,R32,R33,R34,R35,R44,R45,R56..R63,R68,R69,R70,R71]
        fprintf(jf, ",\n \"trace\": [");
        for (unsigned i = 0; i < std::min<unsigned>(TOTAL, 64); ++i) {
            fprintf(jf, "%s[", i ? "," : "");
            for (unsigned k = 0; k < std::min<unsigned>(ses[i], 64); ++k) { fprintf(jf, "%s[", k ? "," : ""); for (int w = 0; w < 22; ++w) fprintf(jf, "%s\"%08x\"", w ? "," : "", outv[IMG + (size_t)i * 2048 + k * 32 + w]); fprintf(jf, "]"); }
            fprintf(jf, "]");
        }
        fprintf(jf, "]");
    }
    fprintf(jf, "\n}\n"); fclose(jf);
    printf("ttu_one: %s | checked %zu | ours vs optix bad %zu | ours vs cpu bad %zu | optix vs cpu bad %zu | ambiguous %zu | unfinished %zu | sessions mean %.3f max %u | lane eff %.3f | neighbours %.2f/query\n",
           cudaGetErrorString(e), checked, bad_ours_optix, bad_ours_cpu, bad_optix_cpu, ambiguous, unfinished, sum_ses / TOTAL, pct(ses, 1.0), sum_eff_den > 0 ? sum_eff_num / sum_eff_den : 0.0, (double)onb_total / TOTAL);
    printf("cycles per query (mean): loop %.0f, in sessions %.0f | ttu ms %s | optix ms %s\n", sum_cyc / TOTAL, sum_sess / TOTAL, ttu_ms.empty() ? "-" : std::to_string(ttu_ms.back()).c_str(), optix_ms.empty() ? "-" : std::to_string(optix_ms.back()).c_str());
    return e == cudaSuccess && bad_ours_optix == 0 && bad_ours_cpu == 0 && bad_optix_cpu == 0 && unfinished == 0 ? 0 : 4;
}
