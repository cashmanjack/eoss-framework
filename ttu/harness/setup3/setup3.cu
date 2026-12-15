// Setup_3 host: triangle GAS, an OptiX reference launch, then ttu_one<<<1, 32 * W>>>.
//
//   setup3 PTX WORDS RAY FILL OUT.json [options]
//     PTX    setup3_dev.ptx
//     WORDS  8 hex words: TTUST 0 then TTUST 0x80, low to high (made at build time)
//     RAY    hit | miss | t2 | back | moved | moved2 | hitB | tri:I   (every lane the same ray)
//            tri:I = straight down (+z) onto the centroid of triangle I
//            perlane = lane i onto the centroid of triangle (7919 i + 13) mod N (different paths)
//            jitter  = lane i onto a different point of triangle 0 (same path, different hit data)
//            random  = lane i: its own random origin in [-1,1]^3 and random direction
//            random1 = every lane traces lane 0's random ray (coherent control)
//            randomz = lane i: its own random origin, direction +z
//            file:F  = rays from F (8 float32 each: origin, tmin, direction, tmax); the count must be a
//                      multiple of 32 W; rays [32 W c, 32 W (c + 1)) run as chunk c, one chunk after another
//            pairs:F = lane i reads line i (wrapping) of F, "src dst": origin above the centroid of
//                      triangle src (z - 1), aimed at the centroid of triangle dst (src == dst: +z ray)
//     FILL   zero | random   (value of the words OptiX leaves uninitialized: 0x180 high, 0x190)
//   options
//     --scene S      tri1 (default) | tri2 (2 triangles, 1 build input) | tri2g (2 build inputs) | grid:N
//                    | soup:N[:E] (N random small triangles in [-1,1]^3, edge E/cbrt(N), E default 3)
//                    | par:N:s|o[:DELTA] (full traversal: N triangles parallel to a +z ray at x = y = 0,
//                      DELTA (default 1e-3) off it, stacked along z (s) or all overlapping (o); every box, no hit)
//                    | layers:N:L[:DZ] (L copies of grid:N at z = DZ k, DZ default 0.5)
//                    | stack:L (L copies of triangle 0 at z = 0.01 k, k = 0..L-1, all on the hit ray)
//     --warps W      warps in the single block, 1..21 (default 1); build_patch.py --regs 96 sets the register count
//     --repeat N     timed launches in this process, 1..100 (default 1)
//     --blocks G     blocks of W warps (default 1); with an --smfilter build only blocks on SM A or B run
//     --sms A,B      the SMs allowed to run (VIRTUALSMID; words 18, 19), default 0,0
//     --flush MB     before every ttu_one launch, a plain kernel reads MB megabytes (L2 eviction)
//     --dump-gas F   write the GAS bytes to F
//     --dump-ias F   with --ias: write the IAS buffer bytes to F (refuses to overwrite)
//     --thrash       allocate a 4 MB buffer; words 26, 27 = buffer + 128 x lane (for build_patch --thrash)
//     --thrash-gas   (with --thrash) words 26, 27 = the GAS start + 128 x lane instead (build_patch --prewarm / --thrash N then load the BVH lines with ordinary loads)
//     --resume K     then up to K follow up queries per lane, built as OptiX's loop builds them
//     --dump-tris F  write all triangles (9 floats each) to F, for the CPU reference
//     --start OFF[:FLAGS]  first query starts at the node at GAS + OFF (hex, 128 byte aligned) instead
//                    of the GAS root: 0x180 low = node >> 7, high word (node_hi >> 7) | FLAGS (hex,
//                    default 0x2484000 = the root word's flags). Resumed queries use the TTU's own words.
//     --start-file F one slot path per ray (same order as the rays; "root" allowed), FLAGS as --start
//     --start-path P[:FLAGS]  same, but the node is named by its slot path from the root (e.g. 3,5 = the
//                    internal child in slot 3 of the root, then its slot 5; "root" = the root). OptiX
//                    places nodes in a different memory order in each process; the slot path is stable.
//     --passes P     run the whole chunk sequence P times (1..8, default 1); pass p chunk c > 0 writes
//                    OUT.json.p<p>c<c> (pass 0 chunk 0 is OUT.json itself)
//     --flush MB also flushes before every resume round
//     --active L --idle mask|tmax0   only lanes 0..L-1 of every warp carry a query (1 <= L <= 32). mask: the
//                    other lanes get SM words 18, 19 = 0xffffffff, so an --smfilter build makes them exit
//                    before any TTU instruction (run with --sms of the block's SM, 0 for one block);
//                    tmax0: they run the group with tmax 0 (riding along like finished resume lanes);
//                    tneg: tmax -1; empty: tmin 1, tmax 0
//     --wactive L0,L1,..  per warp lane counts (warp w of each block gets list[w mod size]); overrides --active
//     --sched M      run the whole ray set with a scheduler instead of chunks (needs an --smfilter build,
//                    --sms 0,0): round 0 = every ray from its start node in file order; then rounds of
//                    resumed queries (tmax = best t, 0x180/0x190 from the returned pending entries) until no
//                    ray has pending entries (at most --resume K rounds). M = inplace: rays keep their lane,
//                    finished lanes are masked; compact: the rays still running are packed into full warps in
//                    their previous order; regroup: packed after sorting by the pending node pointer they resume
//                    at. Padding lanes are masked. --passes P repeats the whole schedule; the last is reported.
//     --smem BYTES   ttu_one launches reserve BYTES of dynamic shared memory (unused), which shrinks L1
//                    (Memory_1; measured with chase.cu: any reservation gives L1 about 16..24 KB, none about 90 KB)
//     --optix-repeat K  time K more OptiX reference launches with CUDA events (Throughput_7), after one untimed
//     --blockrays    (file:F rays) every block gets its own rays: F holds G x 32 W rays, block b lane i = ray b 32 W + i
//     --slim         for a build_patch --slim binary: the lane's 8 ray words go to slots 8..15 of its record, the
//                    13 stored result words (slots 0..12 of its out record) are mapped back to the standard
//                    register layout after every launch; per launch GPU time (CUDA events) is in "ms"
//     --ias          BVH_4 / F91: the GAS goes under one instance (identity transform, visibility 255) in an IAS (single level instancing pipeline); the OptiX reference
//                    traces the IAS handle; the register image is the one of the IAS group (build_patch.py --ias): ray words in R10..R17, store 0 / 0x80 words from
//                    WORDS (ias_words.py: R2 R3 R48 R49 then R52 R53 R48 R49), R6:R7 = IAS + the word at IAS+0x20 with 0x10000000 added to the high word, R24:R25 = 0,
//                    R90 = 0 (P0 true: a fresh query). Plain launches only (no slim, sched, resume, start options).
//     --no-ttu       stop after the OptiX reference
//
// ttu_one as compiled here only loads 96 words into registers and stores them
// back. build_patch.py rewrites its body (stage 0: no TTU code; stage 1: one
// TTU group). Run the patched copy only through run.py.
#include <cuda_runtime.h>
#include <nvml.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <random>
#include <sstream>
#include <string>
#include <vector>
// --omm L (Omm_2, 2026-12-06): a 2 state opacity micromap array (unknown = opaque) at subdivision level L on the triangle scene, micromap (primitive index & 3) = a disc shaped hole around barycentrics (1/3, 1/3) of radius 0.15, 0.25, 0.35, 0.45.
// Host code only (the traversal group and every build are unchanged). Needs ttu/bench/Omm_1/omm_bary.cpp linked in (a plain C++ unit: OptiX's index to barycentrics helper has no host path inside a CUDA unit); weak, so builds without it still link.
void omm_bary(unsigned t, unsigned L, float *b) __attribute__((weak));
static double omm_dseg(double px, double py, double ax, double ay, double bx, double by)
{ const double dx = bx - ax, dy = by - ay; double t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy); t = std::max(0.0, std::min(1.0, t)); const double qx = ax + t * dx - px, qy = ay + t * dy - py; return std::sqrt(qx * qx + qy * qy); }
// 0 transparent (the whole micro triangle inside the hole), 1 opaque (whole outside), 2 unknown (kept as opaque in a 2 state map)
static int omm_classify(double cx, double cy, double r, const float2 *v)
{
    double mx = 0; for (int k = 0; k < 3; ++k) mx = std::max(mx, std::hypot(v[k].x - cx, v[k].y - cy));
    double mn;
    auto sgn = [&](double ax, double ay, double bx, double by) { return (cx - bx) * (ay - by) - (ax - bx) * (cy - by); };
    const double d1 = sgn(v[0].x, v[0].y, v[1].x, v[1].y), d2 = sgn(v[1].x, v[1].y, v[2].x, v[2].y), d3 = sgn(v[2].x, v[2].y, v[0].x, v[0].y);
    const bool neg = d1 < 0 || d2 < 0 || d3 < 0, pos = d1 > 0 || d2 > 0 || d3 > 0;
    if (!(neg && pos)) mn = 0; else mn = std::min({omm_dseg(cx, cy, v[0].x, v[0].y, v[1].x, v[1].y), omm_dseg(cx, cy, v[1].x, v[1].y, v[2].x, v[2].y), omm_dseg(cx, cy, v[2].x, v[2].y, v[0].x, v[0].y)});
    const double eps = 1e-6;
    if (mx < r - eps) return 0; if (mn > r + eps) return 1; return 2;
}
#include "setup3_params.h"
#include "poke.h"

#define N 96
#define MAXW 32   // one block; the register count build_patch declares sets the real limit
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { \
    fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)

// Template for build_patch.py: 96 loads into live registers, then 96 stores.
// Load k and store k use word k of this lane's record (= register k after patching).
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
    if (t == 0xffffffffu) {   // never true: only adds instruction slots for build_patch.py
#pragma unroll
        for (int k = 0; k < 160; ++k) asm volatile("nanosleep.u32 0;");
    }
}

// Plain kernel: read a large buffer so the L2 (96 MB) holds none of the BVH.

// ---- TPC_1 (--compute TYPE:PLACE): a persistent plain CUDA compute kernel on a second stream; it owns SMs by parity (blocks on other SMs exit at once) ----
__device__ static unsigned smid_() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
template <int TYPE>
__device__ void compute_body(int parity, int limit, int half, const volatile int *stop, unsigned long long *iters, unsigned long long *resident, const uint4 *buf, size_t nbuf, unsigned wmask)
{
    __shared__ int ok; __shared__ unsigned my_sm; __shared__ uint4 sm4[TYPE == 4 ? 1024 : 1];
    if (threadIdx.x == 0) { const unsigned s = smid_(); my_sm = s; ok = parity < 0 || (parity < 2 ? (int)(s & 1) == parity : parity == 2 ? (int)s >= half : ((s & 1) && (int)s < half)); if (ok && atomicAdd(&resident[s], 1ull) >= (unsigned long long)limit) { atomicAdd(&resident[s], (unsigned long long)-1); ok = 0; } }   // at most LIMIT resident blocks per SM: the rest exit at once
    __syncthreads(); if (!ok) return;
    float x = 1.f + threadIdx.x * 1e-3f, y = 0.5f; unsigned long long it = 0; uint4 acc = make_uint4(0, 0, 0, 0);
    const size_t base = ((size_t)blockIdx.x * 2048) % (nbuf > 4096 ? nbuf - 2048 : 1);
    size_t pos = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 7919 % (nbuf ? nbuf : 1); size_t spos = ((size_t)blockIdx.x * 12288 * 37) % (nbuf ? nbuf : 1);
    while (!*stop) {
        if (TYPE == 0) { for (int k = 0; k < 1024; ++k) { x = fmaf(x, 1.0000001f, y); y = fmaf(y, 0.9999999f, x); } }
        else if (TYPE == 1) { for (int k = 0; k < 32; ++k) { const uint4 v = buf[base + ((threadIdx.x + 256 * k) & 2047)]; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
        else if (TYPE == 5) { _Pragma("unroll 4") for (int k = 0; k < 32; ++k) { const uint4 v = buf[base + ((threadIdx.x + 256 * k) & wmask)]; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
        else if (TYPE == 4) { for (int k = 0; k < 32; ++k) { const uint4 v = sm4[(threadIdx.x + 384 * k) & 1023]; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; sm4[(threadIdx.x * 5 + k) & 1023] = acc; } }
        else if (TYPE == 3) { for (int k = 0; k < 32; ++k) { const uint4 v = buf[(pos + (size_t)k * 4099) & wmask]; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } pos += 1024 * 256 + 1; }
        else if (TYPE == 14) {   // l2fp (Conc_4): every lane its own 128 B line, uniformly random over a footprint of nbuf/8 lines (set by the type name l2fp<MB>); every 16th iteration lane 0 times the first load until its value is consumed (latency under load, SM cycles)
            const unsigned NL = (unsigned)((nbuf & ((1ull << 40) - 1)) / 8); const unsigned PG = (unsigned)(nbuf >> 40); const unsigned NP = NL / 16384u ? NL / 16384u : 1u; const bool tm = (it & 15) == 0 && (threadIdx.x & 31) == 0; unsigned long long c0 = 0, c1 = 0;   // PG (Phase 10i, type name l2fp<MB>p<P>): the 32 lanes of a warp load use PG distinct 2 MB pages (32 / PG lines each); 0 = the original hash
            for (int k = 0; k < 32; ++k) { const unsigned h = ((unsigned)threadIdx.x * 7919u + (unsigned)k * 4099u + (unsigned)it * 1021u + blockIdx.x * 37u) * 2654435761u; unsigned L = (h >> 5) % NL;
                if (PG) { const unsigned grp = (threadIdx.x & 31) / (32 / PG); const unsigned hp = ((((unsigned)(threadIdx.x >> 5)) * 131u + grp * 977u + (unsigned)k * 4099u + (unsigned)it * 1021u + blockIdx.x * 37u) * 2654435761u); const unsigned hl = ((unsigned)threadIdx.x * 7919u + (unsigned)k * 31u + (unsigned)it * 17u + blockIdx.x * 5u) * 2246822519u; L = ((hp >> 7) % NP) * 16384u + ((hl >> 9) % 16384u); }
                if (k == 0 && tm) asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
                const uint4 v = __ldcg(buf + ((size_t)L * 8 + (threadIdx.x & 7)));
                if (k == 0 && tm) { asm volatile("" :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)); asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1)); atomicAdd(&iters[1024 + my_sm], c1 - c0); atomicAdd(&iters[1280 + my_sm], 1ull); }
                acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
        else if ((TYPE >= 8 && TYPE <= 11) || TYPE == 13 || TYPE == 15) {   // 15 pgstr<S> (F679): pgfew's line hash with a runtime stride of S lines (stride in nbuf >> 40)   // 13 pgodd: stride 241 lines (30.8 KB, not a power of two), 1.01 GB
   // page test (Conc_3): every lane its own 128 B line, same line hash in all types; only where the lines live differs. 8 pgfew 4 MB contiguous, 9 pgmany same lines 32 KB apart (1 GB), 10 pgfar 512 KB apart (16 GB), 11 dramfew 256 MB contiguous
            constexpr unsigned NLN = TYPE == 11 ? (1u << 21) : (1u << 15); const size_t STR = TYPE == 15 ? (size_t)(nbuf >> 40) : TYPE == 9 ? 256 : TYPE == 10 ? 4096 : TYPE == 13 ? 241 : 1;   // lines in the set, stride in lines
            for (int k = 0; k < 32; ++k) { const unsigned L = ((unsigned)threadIdx.x * 7919u + (unsigned)k * 4099u + (unsigned)it * 1021u + blockIdx.x * 37u) & (NLN - 1); const uint4 v = __ldcg(buf + ((size_t)L * STR * 8 + (threadIdx.x & 7))); acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
        else if (TYPE == 12) {   // seqpg: coalesced (512 contiguous bytes per warp load), every load on a new 2 MB page (512 pages over 1 GB)
            for (int k = 0; k < 32; ++k) { const unsigned u = (((unsigned)blockIdx.x * 12u + (threadIdx.x >> 5)) * 131u + (unsigned)k * 17u + (unsigned)it * 7919u) & 511u; const unsigned sg = ((unsigned)k + (unsigned)it * 32u) & 4095u; const uint4 v = __ldcg(buf + ((size_t)u * 131072 + (size_t)sg * 32 + (threadIdx.x & 31)));  acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
        else if (TYPE == 7) { for (int k = 0; k < 32; ++k) { size_t ix = spos + (size_t)k * 384 + threadIdx.x; if (ix >= nbuf) ix -= nbuf; const uint4 v = buf[ix]; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } spos += 12288; if (spos >= nbuf) spos -= nbuf; }   // memseq: coalesced contiguous stream
        else if (TYPE == 6) { for (int k = 0; k < 32; ++k) { const uint4 v = __ldcg(buf + pos); pos += 1024 * 256 + 1; if (pos >= nbuf) pos -= nbuf; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }   // memcg: same stream, ld.global.cg (L1 bypass)
        else { for (int k = 0; k < 32; ++k) { const uint4 v = buf[pos]; pos += 1024 * 256 + 1; if (pos >= nbuf) pos -= nbuf; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
        ++it; if (threadIdx.x == 0) atomicAdd(&iters[my_sm], 1ull);
        if ((TYPE == 2 || TYPE == 6 || TYPE == 7 || TYPE >= 8) && wmask) { unsigned d = wmask; while (d) { const unsigned q = d > 1000000u ? 1000000u : d; __nanosleep(q); d -= q; } }   // throttle: wmask = sleep ns per iteration (set with the third field of --compute TYPE:PLACE:LIM:NS)
    }
    if (x == 12345.f || acc.x == 0xdeadbeef) iters[1023] += 1;
}
template <int TYPE> __global__ void __maxnreg__(24) compute_k(int p, int lim, int hf, const volatile int *s, unsigned long long *i, unsigned long long *r, const uint4 *b, size_t n, unsigned wm) { compute_body<TYPE>(p, lim, hf, s, i, r, b, n, wm); }

// F728 (--probe FILE): after every ttu_one launch, one thread times one L1 bypassing load of every 32 byte sector of the GAS, in random order. A short latency = the sector is in L2, i.e. the launch (flush first) brought it there.
extern "C" __global__ void probe_k(const unsigned *g, const unsigned *ord, unsigned n, unsigned zero, unsigned *lat)
{
    unsigned acc = 0;
    for (unsigned k = 0; k < n; ++k) {
        const unsigned i = ((const volatile unsigned *)ord)[k];
        unsigned long long c0, c1; unsigned v;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(g + (size_t)i * 8) : "memory");
        acc ^= v & zero;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1) : "r"(acc) : "memory");
        lat[i] = (unsigned)(c1 - c0);
    }
    if (acc == 0x12345678u) lat[0] = acc;
}

extern "C" __global__ void tlb_touch(const uint4 *p, size_t pages, unsigned *sink)   // q18: one line in each 2 MB page of a big buffer (translation pressure, almost no L2 traffic)
{
    unsigned acc = 0; const size_t step = (2u << 20) / sizeof(uint4);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < pages; i += (size_t)gridDim.x * blockDim.x) { const uint4 v = p[i * step]; acc ^= v.x; }
    if (acc == 0x12345678u) sink[0] = acc;
}

// ---- q20 --sibling SM:KB:PASSES: a plain CUDA block on SM `target` (the TPC sibling or a control SM) that waits for flag1 (set by the patched TTU warp after its first session),
// streams ordinary cached loads (ld.ca) over its own buffer PASSES times, then sets flag2 (the TTU warp waits for it before its second session). Flags: byte 0 flag1, byte 128 flag2, byte 256 ticket.
struct SibStat { volatile unsigned ready, sm, timedout, pad; volatile unsigned long long t0, t1, acc; volatile unsigned ready2, sm2, pad2, pad3; };   // ready2, sm2: the second fence block (q21 mode 6 / SIB_SM2)
__device__ static unsigned long long gtimer_() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// --clkwit US (Phase D runner, Cashman-laptop 2026-12-14): a plain one warp kernel after each ttu_one launch: SM clock64 cycles over US microseconds of globaltimer, and its SM.
// globaltimer on the RTX 2060 moves in 32 ns steps with jumps of about 1 us (gtime_probe), so a 200 us window gives the clock to about 0.5 percent.
__global__ void clkwit_k(unsigned long long *o, unsigned long long ns) {
    if (threadIdx.x) return;
    unsigned long long g0 = gtimer_(), c0, c1, g1; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
    do { g1 = gtimer_(); } while (g1 - g0 < ns);
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1)); o[0] = c1 - c0; o[1] = g1 - g0; o[2] = smid_();
}
// --settle MS: every SM busy for MS ms of globaltimer before the first launch (from idle the RTX 2060 needs about 0.4 s to climb from 300 to 1920 MHz)
__global__ void settle_k(unsigned long long ns) { const unsigned long long g0 = gtimer_(); while (gtimer_() - g0 < ns) { } }
// ---- TPC sharing study T4 (--victim SM:TYPE): a persistent plain CUDA block on SM `target` that runs fixed chunks until the host sets *stop, beside the ttu_one launches.
//   TYPE 0 lat: one thread, dependent loads over a 16 KB ring (every load timed). 1 l1: 256 threads re read one 32 KB window (L1 heavy, no DRAM). 2 dram: 384 threads stream a 1 GB buffer.
//   Sample per chunk: [0] gtimer start, [1] gtimer end, [2] SM clocks of the chunk, [3] probe loads under 150 clocks (L1 hits), [4] probe loads. Thread 0 times the probes (l1: one dependent ring load per sweep, in the window).
extern "C" __global__ void victim_k(unsigned target, int type, const uint4 *buf, size_t nbuf, const unsigned *ring, volatile int *stop, unsigned long long *samp, unsigned maxs, unsigned *smout)
{
    __shared__ int go, quit;
    if (threadIdx.x == 0) { go = smid_() == target && atomicAdd(&smout[1], 1u) == 0; quit = 0; if (go) smout[0] = smid_(); }
    __syncthreads(); if (!go) return;
    uint4 acc = make_uint4(0, 0, 0, 0); unsigned p = 0; size_t pos = (size_t)threadIdx.x;
    const unsigned long long born = gtimer_();
    for (unsigned s = 0; s < maxs; ++s) {
        __syncthreads();
        unsigned long long g0 = 0, c0 = 0, hits = 0, probes = 0;
        if (threadIdx.x == 0) { g0 = gtimer_(); asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0)); }
        __syncthreads();
        if (type == 0) {
            if (threadIdx.x == 0) for (int k = 0; k < 256; ++k) { unsigned long long a, b; asm volatile("mov.u64 %0, %%clock64;" : "=l"(a)); asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(p) : "l"(ring + p) : "memory"); { unsigned q; asm volatile("add.u32 %0, %1, 1;" : "=r"(q) : "r"(p)); acc.x += q; /* waits for the load */ } asm volatile("mov.u64 %0, %%clock64;" : "=l"(b)); hits += b - a < 150; ++probes; }
        } else {
            for (int sw = 0; sw < (type == 1 ? 16 : 4); ++sw) {
                if (type == 1) { for (int k = 0; k < 8; ++k) { const uint4 v = __ldca(buf + ((threadIdx.x + 256 * k) & 2047)); acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
                else for (int k = 0; k < 16; ++k) { const uint4 v = buf[pos]; pos += blockDim.x; if (pos >= nbuf) pos -= nbuf; acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; }
                if (threadIdx.x == 0) { unsigned long long a, b; asm volatile("mov.u64 %0, %%clock64;" : "=l"(a)); asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(p) : "l"(ring + p) : "memory"); { unsigned q; asm volatile("add.u32 %0, %1, 1;" : "=r"(q) : "r"(p)); acc.x += q; /* waits for the load */ } asm volatile("mov.u64 %0, %%clock64;" : "=l"(b)); hits += b - a < 150; ++probes; }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) { unsigned long long c1; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1)); unsigned long long *o = samp + 5 * (size_t)s; o[0] = g0; o[1] = gtimer_(); o[2] = c1 - c0; o[3] = hits; o[4] = probes; smout[2] = s + 1; quit = *stop || o[1] - born > 20000000000ull; }
        __syncthreads(); if (quit) break;
    }
    if (acc.x == 0x12345678u && p == 0xffffffffu) smout[3] = acc.y;
}

// Stale after refit test (--refit-mode write-*): the sibling protocol (mode 10). Block on SM `target`: waits for flag1 (the TTU warp finished its first session) by relaxed polling, writes n words (word offset, value) into OUR OWN GAS
// with relaxed gpu stores, then flag2 by a release store (a memory barrier, no cache invalidate). The values are those OptiX's own update build produced (or the unchanged bytes: control).
extern "C" __global__ void sib_write(unsigned target, const uint2 *list, unsigned n, unsigned *gas, volatile unsigned *flags, SibStat *st)
{
    __shared__ int go;
    if (threadIdx.x == 0) { go = 0; if (smid_() == target && atomicAdd((unsigned *)&flags[64], 1u) == 0) go = 1; }
    __syncthreads(); if (!go || threadIdx.x != 0) return;
    st->sm = smid_(); st->ready = 1; unsigned v = 0; const unsigned long long t = gtimer_();
    for (;;) { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flags) : "memory"); if (v || gtimer_() - t > 3000000000ull) break; }
    if (v == 0) { st->timedout = 1; return; }   // never write unless the first session is over
    st->t0 = gtimer_();
    for (unsigned i = 0; i < n; ++i) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(gas + list[i].x), "r"(list[i].y) : "memory");
    st->t1 = gtimer_();
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flags + 32), "r"(1u) : "memory");
}

extern "C" __global__ void sib_thrash(unsigned target, const uint4 *buf, unsigned nvec, int passes, volatile unsigned *flags, SibStat *st, unsigned pollns)
{
    __shared__ int go;
    if (threadIdx.x == 0) { go = 0; if (smid_() == target && atomicAdd((unsigned *)&flags[64], 1u) == 0) go = 1; }
    __syncthreads(); if (!go) return;
    if (threadIdx.x == 0) {
        st->sm = smid_(); __threadfence_system(); st->ready = 1; __threadfence_system();
        const unsigned long long t = gtimer_(); while (flags[0] == 0 && gtimer_() - t < 3000000000ull) { if (pollns) __nanosleep(pollns); }
        st->timedout = flags[0] == 0; st->t0 = gtimer_();
    }
    __syncthreads();
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (int p = 0; p < passes; ++p) for (unsigned i = threadIdx.x; i < nvec; i += blockDim.x) { const uint4 v = __ldca(buf + i); acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; }
    if (acc.x == 0x12345678u && acc.y == 0x9abcdef0u) st->acc = acc.z;
    __syncthreads();
    if (threadIdx.x == 0) { st->t1 = gtimer_(); __threadfence(); flags[32] = 1; __threadfence_system(); }
}

// q20b --sibling ...:MODE (1..3): the plain block with NO fence of its own and a chosen wait. mode 1: waits on %globaltimer only (SIB_WAITNS, no loads or stores while waiting);
// mode 2: polls flag1 with ld.relaxed.gpu, no fence; mode 3: as 2, then exactly one fence.acq_rel.gpu; then flag2 by st.relaxed.gpu. No timestamps or counters are written (thrash_ns stays 0).
// q21 modes (fence decomposition): 4 = as 3 but fence.acq_rel.cta; 3 with target = the TTU's own SM = (f); with target2 >= 0 a second block on SM target2 does the same and the last of the two stores flag2 (g).
extern "C" __global__ void sib_fence(unsigned target, unsigned mode, unsigned long long waitns, volatile unsigned *flags, SibStat *st, int target2)
{
    __shared__ int go;
    if (threadIdx.x == 0) { go = 0; const unsigned s = smid_(); if (s == target && atomicAdd((unsigned *)&flags[64], 1u) == 0) go = 1; else if (target2 >= 0 && s == (unsigned)target2 && atomicAdd((unsigned *)&flags[65], 1u) == 0) go = 2; }
    __syncthreads(); if (!go) return;
    if (threadIdx.x == 0) {
        if (go == 1) { st->sm = smid_(); st->ready = 1; } else { st->sm2 = smid_(); st->ready2 = 1; }
        const unsigned long long t = gtimer_(); unsigned v = 0;
        if (mode == 1) { while (gtimer_() - t < waitns) { } }
        else {
            for (;;) { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flags) : "memory"); if (v || gtimer_() - t > 3000000000ull) break; }
            if (v == 0) st->timedout = 1;
            if (mode == 3) asm volatile("fence.acq_rel.gpu;" ::: "memory");
            if (mode == 4) asm volatile("fence.acq_rel.cta;" ::: "memory");
        }
        if (target2 < 0) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flags + 32), "r"(1u) : "memory");
        else { unsigned old; asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(flags + 66) : "memory"); if (old == 1) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flags + 32), "r"(1u) : "memory"); }
    }
    __syncthreads();
}


// q32 (i) modes 6 and 7: block B on SM `target` (plain CUDA, no TTU). Warms an L1 sized buffer with ordinary cached loads (ld.ca, every sector of every line, 4 passes; the last pass is timed: t1), sets ready,
// waits for flag1 (the TTU warp finished its first session), waits dns on the global timer (no loads, no stores), mode 7: one fence.acq_rel.gpu (MEMBAR, ERRBAR, CCTL.IVALL = cold L1 control), then one timed pass over
// the same buffer (t0 = cycles), then flag2 by a relaxed store. No fence anywhere in mode 6 after the warm up. The TTU warp's TTUCCTL (arm P, X) is executed by the other build, not here.
extern "C" __global__ void sib_l1(unsigned target, unsigned mode, unsigned long long dns, const uint4 *buf, unsigned nvec, volatile unsigned *flags, SibStat *st)
{
    __shared__ int go; __shared__ unsigned long long tw, tr;
    if (threadIdx.x == 0) { go = 0; if (smid_() == target && atomicAdd((unsigned *)&flags[64], 1u) == 0) go = 1; }
    __syncthreads(); if (!go) return;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (int p = 0; p < 4; ++p) {
        __syncthreads(); const unsigned long long c = clock64();
        for (unsigned i = threadIdx.x; i < nvec; i += blockDim.x) { const uint4 v = __ldca(buf + i); acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; }
        __syncthreads(); if (threadIdx.x == 0 && p == 3) tw = clock64() - c;
    }
    if (threadIdx.x == 0) {
        st->sm = smid_(); st->ready = 1;   // no fence: nothing may invalidate this L1 before the reload
        const unsigned long long t = gtimer_(); unsigned v = 0;
        for (;;) { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flags) : "memory"); if (v || gtimer_() - t > 3000000000ull) break; }
        if (v == 0) st->timedout = 1;
        const unsigned long long t2 = gtimer_(); while (gtimer_() - t2 < dns) { }
        if (mode == 7) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    __syncthreads(); const unsigned long long c = clock64();
    for (unsigned i = threadIdx.x; i < nvec; i += blockDim.x) { const uint4 v = __ldca(buf + i); acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; }
    __syncthreads();
    if (threadIdx.x == 0) { tr = clock64() - c; st->t0 = tr; st->t1 = tw; asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flags + 32), "r"(1u) : "memory"); }
    if (acc.x == 0x12345678u && acc.y == 0x9abcdef0u) st->acc = acc.z;
}

// q32 (ii) modes 8 and 9: a plain block co-resident on the TTU warp's OWN SM (launched after the TTU kernel; the sibling build's flag protocol). Waits for flag1 by relaxed gpu polling (F157 b, no fence),
// mode 8: streams the whole buffer once with ordinary cached loads (ld.ca, every sector; sib_kb KB); mode 9: waits dns on the global timer, no loads (F157 a style, started AFTER flag1). Then flag2 by a relaxed store.
// t0, t1 = global timer at the start and end of the stream (mode 8) or of the wait (mode 9). No fence anywhere.
extern "C" __global__ void sib_own(unsigned target, unsigned mode, unsigned long long dns, const uint4 *buf, unsigned nvec, volatile unsigned *flags, SibStat *st)
{
    __shared__ int go;
    if (threadIdx.x == 0) { go = 0; if (smid_() == target && atomicAdd((unsigned *)&flags[64], 1u) == 0) go = 1; }
    __syncthreads(); if (!go) return;
    if (threadIdx.x == 0) {
        st->sm = smid_(); st->ready = 1; unsigned v = 0; const unsigned long long t = gtimer_();
        for (;;) { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(flags) : "memory"); if (v || gtimer_() - t > 3000000000ull) break; }
        if (v == 0) st->timedout = 1;
        st->t0 = gtimer_();
    }
    __syncthreads();
    uint4 acc = make_uint4(0, 0, 0, 0);
    if (mode == 8) { for (unsigned i = threadIdx.x; i < nvec; i += blockDim.x) { const uint4 v = __ldca(buf + i); acc.x += v.x; acc.y ^= v.y; acc.z += v.z; acc.w ^= v.w; } }
    else if (threadIdx.x == 0) { const unsigned long long t2 = gtimer_(); while (gtimer_() - t2 < dns) { } }
    __syncthreads();
    if (threadIdx.x == 0) { st->t1 = gtimer_(); asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flags + 32), "r"(1u) : "memory"); }
    if (acc.x == 0x12345678u && acc.y == 0x9abcdef0u) st->acc = acc.z;
}

extern "C" __global__ void flush_read(const uint4 *p, size_t n, unsigned *sink)
{
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) sink[0] = acc;   // keep the loads
}

static std::string read_file(const char *path)
{
    std::ifstream f(path); if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
static unsigned fbits(float x) { unsigned u; memcpy(&u, &x, 4); return u; }

struct Tri { float3 a, b, c; };

static std::vector<std::vector<Tri>> make_scene(const std::string &s)
{
    const Tri t0{{-0.5f, -0.5f, 0.f}, {0.5f, -0.5f, 0.f}, {0.f, 0.5f, 0.f}};
    const Tri t1{{1.5f, -0.5f, 0.f}, {2.5f, -0.5f, 0.f}, {2.f, 0.5f, 0.f}};
    if (s == "tri1") return {{t0}};
    if (s == "tri2") return {{t0, t1}};
    if (s == "tri2g") return {{t0}, {t1}};
    if (s.rfind("tris:", 0) == 0) {   // Prec_1: FILE = 9 float32 per triangle
        FILE *f = fopen(s.c_str() + 5, "rb"); if (!f) { fprintf(stderr, "tris:FILE\n"); exit(2); }
        std::vector<Tri> v; Tri t; static_assert(sizeof(Tri) == 36, "Tri"); while (fread(&t, sizeof t, 1, f) == 1) v.push_back(t); fclose(f);
        if (v.empty()) { fprintf(stderr, "tris: no triangles\n"); exit(2); }
        return {v};
    }
    if (s.rfind("pts:", 0) == 0) {   // Boxcost (--aabb only): FILE:R, FILE = float32 x y z per point; box k = point k +- R, as RTNN builds its radius search boxes
        const size_t c = s.rfind(':'); const float r = (float)atof(s.c_str() + c + 1);
        FILE *f = fopen(s.substr(4, c - 4).c_str(), "rb"); if (!f || !(r > 0)) { fprintf(stderr, "pts:FILE:R\n"); exit(2); }
        std::vector<Tri> v; float p[3]; while (fread(p, 4, 3, f) == 3) v.push_back(Tri{{p[0] - r, p[1] - r, p[2] - r}, {p[0] + r, p[1] + r, p[2] + r}, {p[0] - r, p[1] - r, p[2] - r}}); fclose(f);
        if (v.empty()) { fprintf(stderr, "pts: no points\n"); exit(2); }
        return {v};
    }
    // box scenes (--aabb only): a Tri holds lo in a and hi in b; its AABB is the box of the three vertices
    auto bx = [](float x0, float y0, float z0, float x1, float y1, float z1) { return Tri{{x0, y0, z0}, {x1, y1, z1}, {x0, y0, z0}}; };
    if (s == "box1") return {{bx(-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f)}};
    if (s == "box2") return {{bx(-0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f), bx(1.5f, -0.5f, -0.5f, 2.5f, 0.5f, 0.5f)}};
    if (s.rfind("boxov:", 0) == 0) {   // K nested boxes around the origin: box k = [-(0.5 + 0.05 k), 0.5 + 0.05 k]^3 (all contain the point (0,0,0))
        const int K = atoi(s.c_str() + 6);
        if (K < 1 || K > 4096) { fprintf(stderr, "boxov:K with 1 <= K <= 4096\n"); exit(2); }
        std::vector<Tri> v; for (int k = 0; k < K; ++k) { const float r = 0.5f + 0.05f * k; v.push_back(bx(-r, -r, -r, r, r, r)); }
        return {v};
    }
    if (s.rfind("grid:", 0) == 0) {
        const int n = atoi(s.c_str() + 5);
        if (n < 1 || n > 1 << 23) { fprintf(stderr, "grid:N with 1 <= N <= 2^23\n"); exit(2); }
        const int k = (int)std::ceil(std::sqrt((double)n));
        const float c = 2.f / k;
        std::vector<Tri> v;
        for (int i = 0; i < n; ++i) {
            const float x = -1.f + (i % k) * c, y = -1.f + (i / k) * c;
            v.push_back({{x + 0.1f * c, y + 0.1f * c, 0.f}, {x + 0.9f * c, y + 0.1f * c, 0.f}, {x + 0.5f * c, y + 0.9f * c, 0.f}});
        }
        return {v};
    }
    if (s.rfind("clus:", 0) == 0) {   // Traversal_2b: a first hit that is not the closest (ray along +z at x = y = 0)
        // A: a long slanted triangle, box z in [0, 9], hit by the ray at z = 4.5; then K - 1 small triangles on the
        // ray at z = 4 k / K (k = 1..K-1), all closer than A's hit but with boxes that start after A's.
        const int K = atoi(s.c_str() + 5);
        if (K < 1 || K > 4096) { fprintf(stderr, "clus:K with 1 <= K <= 4096\n"); exit(2); }
        std::vector<Tri> v{{{-1.f, 0.5f, 0.f}, {1.f, 0.5f, 0.f}, {0.f, -0.5f, 9.f}}};
        for (int k = 1; k < K; ++k) { const float z = 4.f * k / K; v.push_back({{-0.05f, -0.05f, z}, {0.05f, -0.05f, z}, {0.f, 0.05f, z}}); }
        return {v};
    }
    if (s.rfind("par:", 0) == 0) {   // full traversal scene for a ray along +z at x = y = 0 (Traversal_2a)
        // triangle k lies in the plane y = x tan(th_k) + DELTA, x in [-0.5, 0.5]: its box holds the ray's line,
        // but the plane is parallel to the ray and DELTA away, so the ray never hits it.
        // s: stacked along z (k-th at z in [2k/N - 1, 2(k+1)/N - 1]); o: all overlapping at z in [-1, 1].
        int n = 0; char mode = 's'; float delta = 1e-3f;
        if (sscanf(s.c_str() + 4, "%d:%c:%f", &n, &mode, &delta) < 2 || n < 1 || n > (1 << 22) || (mode != 's' && mode != 'o') || !(delta > 0.f)) {
            fprintf(stderr, "par:N:s|o[:DELTA]\n"); exit(2); }
        std::vector<Tri> v; std::mt19937 g(99); std::uniform_real_distribution<float> U(0.5f, 2.f);
        for (int k = 0; k < n; ++k) {
            const float t = U(g) * (k % 2 ? -1.f : 1.f);
            const float z0 = mode == 's' ? 2.f * k / n - 1.f : -1.f, z1 = mode == 's' ? 2.f * (k + 1) / n - 1.f : 1.f;
            v.push_back({{-0.5f, -0.5f * t + delta, z0}, {0.5f, 0.5f * t + delta, z0}, {0.f, delta, z1}});
        }
        return {v};
    }
    if (s.rfind("layers:", 0) == 0) {   // L copies of grid:N at z = DZ k, k = 0..L-1 (triangle index = k N + i)
        int n = 0, L = 0; float dz = 0.5f;
        if (sscanf(s.c_str() + 7, "%d:%d:%f", &n, &L, &dz) < 2 || n < 1 || L < 1 || (long long)n * L > (1 << 23) || !(dz > 0.f)) {
            fprintf(stderr, "layers:N:L[:DZ]\n"); exit(2); }
        auto g = make_scene("grid:" + std::to_string(n))[0];
        std::vector<Tri> v;
        for (int k = 0; k < L; ++k) for (Tri t : g) { t.a.z = t.b.z = t.c.z = dz * k; v.push_back(t); }
        return {v};
    }
    if (s.rfind("ring:", 0) == 0) {   // box heavy (TPC sharing study): N tiny triangles on a spiral of radius 0.5 around a +z ray at x = y = 0, P per turn, DZ apart along z: node boxes hold the ray, leaf boxes do not (checked by CPU replay, never assumed)
        int n = 0, P = 36; float dz = 0.2f;
        if (sscanf(s.c_str() + 5, "%d:%d:%f", &n, &P, &dz) < 1 || n < 1 || n > (1 << 20) || P < 3 || !(dz > 0.f)) { fprintf(stderr, "ring:N[:P[:DZ]]\n"); exit(2); }
        std::vector<Tri> v; for (int k = 0; k < n; ++k) { const float a = 6.2831853f * (k % P) / P, x = 0.5f * cosf(a), y = 0.5f * sinf(a), z = dz * k, e = 0.002f; v.push_back({{x - e, y - e, z}, {x + e, y - e, z}, {x, y + e, z}}); }
        return {v};
    }
    if (s.rfind("stack:", 0) == 0) {
        const int L = atoi(s.c_str() + 6);
        if (L < 1 || L > 4096) { fprintf(stderr, "stack:L with 1 <= L <= 4096\n"); exit(2); }
        std::vector<Tri> v;
        for (int k = 0; k < L; ++k) { Tri t = t0; t.a.z = t.b.z = t.c.z = 0.01f * k; v.push_back(t); }
        return {v};
    }
    if (s.rfind("twin:", 0) == 0) {   // soup:N and a second copy of the same triangles shifted by +16 in x (two separate subtrees of equal shape in one structure; Sus_1)
        std::vector<Tri> v = make_scene("soup:" + s.substr(5))[0]; const size_t n = v.size();
        for (size_t i = 0; i < n; ++i) { Tri t = v[i]; t.a.x += 16.f; t.b.x += 16.f; t.c.x += 16.f; v.push_back(t); }
        return {v};
    }
    if (s.rfind("soup:", 0) == 0) {
        const int n = atoi(s.c_str() + 5);
        if (n < 1 || n > 1 << 23) { fprintf(stderr, "soup:N with 1 <= N <= 2^23\n"); exit(2); }
        const size_t colon = s.find(':', 5);
        const float E = colon == std::string::npos ? 3.f : (float)atof(s.c_str() + colon + 1);
        if (!(E > 0.f && E <= 100.f)) { fprintf(stderr, "soup:N:E with 0 < E <= 100\n"); exit(2); }
        const float e = E / std::cbrt((float)n);            // edge length: E sets the overlap
        std::mt19937 g(1234); std::uniform_real_distribution<float> U(-1.f, 1.f);
        std::vector<Tri> v; v.reserve(n);
        for (int i = 0; i < n; ++i) {
            const float3 c{U(g), U(g), U(g)};
            auto pt = [&]() { return float3{c.x + 0.5f * e * U(g), c.y + 0.5f * e * U(g), c.z + 0.5f * e * U(g)}; };
            v.push_back({pt(), pt(), pt()});
        }
        return {v};
    }
    fprintf(stderr, "unknown scene %s\n", s.c_str()); exit(2);
}

#include <chrono>
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double t_start = now_s();
#define TICK(name) do { if (getenv("SETUP3_TICKS")) fprintf(stderr, "tick %7.2f s  %s\n", now_s() - t_start, name); } while (0)
// SM count and block placement come from the device (was 142 / 71, the RTX 6000 Ada): block b lands on SM 2b for b < NSM/2, then on the odd SMs (verified per GPU by ttu/config/probe_placement.cu)
static int NSM = 0, HALF = 0;
static std::vector<unsigned> SMTAB;   // --smtable FILE: measured block to SM table (pc14, RTX 5090: the Ada rule does not hold there); empty = the Ada rule
static inline unsigned SMOF(unsigned b) { return !SMTAB.empty() ? SMTAB[b % SMTAB.size()] : (unsigned)(b < (unsigned)HALF ? 2 * b : 2 * (b - HALF) + 1); }
__global__ void copy_node(const unsigned *s, unsigned *d, int n) { for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i]; }
int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: see header of setup3.cu\n"); return 2; }
    const bool random_fill = !strcmp(argv[4], "random");
    double energy_s = 0;
    int sib_sm = -1, sib_kb = 4096, sib_passes = 4; unsigned sib_poll = 0, sib_mode = 0;
    const char *gas_patch = nullptr; bool gas_patch_late = false; int cands = 0; std::string commit = "none";   // Trav_sem: --gas-patch F (own tree written into the custom primitive GAS), --cands R (R full traversals, every answer logged)
    const char *dump_r3 = nullptr;   // Prec_1: append register 3 (1 = the session returned a candidate) of every lane, last launch of each chunk
    bool leaf_far = false; unsigned long long lf_ans = 0, lf_pend = 0, lf_lanes = 0;
    bool aabb = false;   // rehosting R1: custom primitive GAS (one AABB per scene triangle: the box of its three vertices), OptiX reference with an intersection program that logs its calls
    bool poke_cycle_ok = false, poke_leaf = false, poke_window = false, poke_pad = false; const char *poke_file = nullptr;   // --poke FILE (Dag_1, 2026-12-06): after the OptiX reference launch, write the int32 words of FILE into the device GAS (poke.h: checks, tree/dag/cycle classification, cycles refused), read back and compare
    bool ray32 = false, noclear = false, optix_clear = false; bool omm4 = false; int omm_level = 0, omm_flag = 0; bool gopaque = false; unsigned imask = 255; std::string imat = "id"; bool ias = false, sm120 = false, sm75 = false; int clkwit_us = 0, settle_ms = 0; bool decoy = false, thrash_near = false, thrash_node = false; size_t tlbpages = 0; bool run_ttu = true, thrash = false, thrash_gas = false; unsigned thrash_lane = 128; int resume = 0; const char *dump_tris = nullptr; long long start_off = -1; unsigned start_flags = 0x2484000u; std::string start_path; bool use_path = false; const char *start_file = nullptr; int slim = 0; int loopk = 0; std::set<unsigned> smset; const char *dump_final = nullptr; int blockrays = 0; int outer = 1, quick = 0, lean = 0, coal = 0; const char *dump_ref = nullptr; int optix_repeat = 0; double optix_energy_s = 0; int oclk = 0, lclock = 0, onrep = 1, orot = 0; int smem = 0; int passes = 1; std::string sched; int active = 32; std::vector<int> wact; std::string compute_opt; int ccarve = -1, csmem = 0; std::string idle = "mask"; int repeat = 1, warps = 1, blocks = 1; unsigned sm_a = 0, sm_b = 0; double flush_mb = 0; std::string scene = "tri1", scene2; int tcarve = -1; int vic_sm = -1, vic_type = 0; const char *dump = nullptr; const char *dump_ias = nullptr; std::string refit, refit_mode;
    const char *probe_file = nullptr;
    for (int a = 6; a < argc; ++a) {
        if (!strcmp(argv[a], "--no-ttu")) run_ttu = false;
        else if (!strcmp(argv[a], "--ias")) ias = true;
        else if (!strcmp(argv[a], "--smtable") && a + 1 < argc) { std::ifstream tf(argv[++a]); std::string ln; while (std::getline(tf, ln)) { if (ln.empty() || ln[0] == '#') continue; std::istringstream ts(ln); unsigned v; while (ts >> v) SMTAB.push_back(v); } if (SMTAB.empty()) { fprintf(stderr, "empty --smtable\n"); return 2; } }
        else if (!strcmp(argv[a], "--sm120")) sm120 = true;
        else if (!strcmp(argv[a], "--sm75")) sm75 = true;   // Cashman-laptop (RTX 2060): with --ias, register image of the SM75 IAS group (build_patch.py --sm 75; F902, ias_words_sm75.py)   // pc14 (RTX 5090): register image of the SM120 GAS group (build_patch.py --sm 120); plain builds only. Role table: see the block below
        else if (!strcmp(argv[a], "--gopaque")) gopaque = true;
        else if (!strcmp(argv[a], "--poke") && a + 1 < argc) poke_file = argv[++a];
        else if (!strcmp(argv[a], "--poke-leaf")) poke_leaf = true;   // BVH_7: --poke FILE writes words of the triangle block section only (poke.h poke_plan_leaf), not node words
        else if (!strcmp(argv[a], "--poke-pad")) poke_pad = true;   // BVH_7 part 3: --poke FILE writes only bits 0 to 23 of node word +0x14 (poke.h poke_plan_pad)
        else if (!strcmp(argv[a], "--poke-window")) poke_window = true;   // BVH_7: --poke FILE writes only the leaf window words of nodes (poke.h poke_plan_window)
        else if (!strcmp(argv[a], "--poke-allow-cycle")) poke_cycle_ok = true;   // Dag_2 step 4 only (Jack 2026-12-06: ECN told and fine): lifts the cycle refusal of --poke; the stage gate and run.py rules still apply
        else if (!strcmp(argv[a], "--omm4")) omm4 = true;   // with --omm L: 4 state micromap array (straddling micro triangles become unknown, hints alternate), geometry still DISABLE_ANYHIT (--gopaque)
        else if (!strcmp(argv[a], "--ommflag")) omm_flag = 1;   // pipeline flag allowOpacityMicromaps only, no micromap array (which of the two changes the traversal setup word c3_34?)
        else if (!strcmp(argv[a], "--omm") && a + 1 < argc) omm_level = atoi(argv[++a]);   // 2 state opacity micromap array at this subdivision level (1 to 8) on the triangle scene; use with --gopaque (no any hit)
        else if (!strcmp(argv[a], "--aabb")) aabb = true;
        else if (!strcmp(argv[a], "--leaf-far")) leaf_far = true;
        else if (!strcmp(argv[a], "--dump-r3") && a + 1 < argc) dump_r3 = argv[++a];
        else if (!strcmp(argv[a], "--gas-patch") && a + 1 < argc) gas_patch = argv[++a];
        else if (!strcmp(argv[a], "--gas-patch-late") && a + 1 < argc) { gas_patch = argv[++a]; gas_patch_late = true; }   // malformed trees: OptiX only ever traverses the unedited GAS
        else if (!strcmp(argv[a], "--cands") && a + 1 < argc) cands = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--commit") && a + 1 < argc) commit = argv[++a];   // --cands: next query's tmax: none (the ray's) | near (a nearer answer's t) | fix:T (T after the first answer with a hit)
        else if (!strcmp(argv[a], "--imat") && a + 1 < argc) imat = argv[++a];   // --ias (Xform_1): instance object to world transform: id (default) | rz37 | rz90s2 | rx37 | snu
        else if (!strcmp(argv[a], "--imask") && a + 1 < argc) imask = (unsigned)strtoul(argv[++a], nullptr, 0);   // --ias: instance visibility mask (default 255; Mask_1)
        else if (!strcmp(argv[a], "--thrash")) thrash = true;
        else if (!strcmp(argv[a], "--thrash-gas")) thrash_gas = true;
        else if (!strcmp(argv[a], "--sibling") && a + 1 < argc) { if (sscanf(argv[++a], "%d:%d:%d:%u:%u", &sib_sm, &sib_kb, &sib_passes, &sib_poll, &sib_mode) < 3 || sib_mode > 10 || sib_sm < 0 || sib_kb < 1 || sib_passes < 0) { fprintf(stderr, "--sibling SM:KB:PASSES[:POLLNS]\n"); return 2; } }   // q20: needs build_patch --sibling --smfilter and --sms A,A (the block that lands on SM A runs, the others leave)
        else if (!strcmp(argv[a], "--thrash-near")) thrash_near = true;   // (with --thrash) words 26, 27 = a 64 KB buffer allocated right after the GAS (same 2 MB chunk if it prints so): warms the translation of the BVH page, no BVH line
        else if (!strcmp(argv[a], "--tlbflush") && a + 1 < argc) tlbpages = (size_t)atoll(argv[++a]);   // q18: before every timed launch (after --flush) touch one line in each of P 2 MB pages of a P x 2 MB buffer
        else if (!strcmp(argv[a], "--thrash-node")) thrash_node = true;   // q18 (with --thrash): lane 31 loads the OptiX instance node line (address A) instead of GAS line 31
        else if (!strcmp(argv[a], "--decoy")) decoy = true;   // q18: a second one triangle GAS (z = 3, hit by the same ray); words 36..39 = its instance node and root words (build_patch --decoy loads them into the first session only)
        else if (!strcmp(argv[a], "--thrash-lane") && a + 1 < argc) thrash_lane = (unsigned)atoi(argv[++a]);   // bytes between the lanes' pointers (default 128: a line per lane; 4: one line for the whole warp)
        else if (!strcmp(argv[a], "--repeat") && a + 1 < argc) repeat = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--energy") && a + 1 < argc) energy_s = atof(argv[++a]);   // after the checked launches: run the same launch (and flush) back to back for S seconds, NVML total energy before and after, clocks, launch count (stdout line ENERGY)
        else if (!strcmp(argv[a], "--passes") && a + 1 < argc) passes = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--smem") && a + 1 < argc) smem = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--carve") && a + 1 < argc) tcarve = atoi(argv[++a]);   // TPC sharing study: preferred shared memory carveout (percent) of ttu_one
        else if (!strcmp(argv[a], "--optix-repeat") && a + 1 < argc) optix_repeat = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--optix-energy") && a + 1 < argc) optix_energy_s = atof(argv[++a]);   // F726: after the timed OptiX launches, repeat the OptiX launch back to back for S seconds (sync every 20), NVML total energy before and after (stdout line OXENERGY)
        else if (!strcmp(argv[a], "--optix-clk")) oclk = 1;   // HG_1 (hg1_dev.cu PTX): the timed OptiX launches (--optix-repeat) run with params.oclk = 1 (no instance node read) and the raygen probes ta, tb, tc, td of every launch index go to the JSON ("optix_clk"); --flush MB flushes L2 before each
        else if (!strcmp(argv[a], "--optix-nrep") && a + 1 < argc) onrep = atoi(argv[++a]);   // HG_1b (hg1b_dev.cu PTX): traces per raygen (1..3)
        else if (!strcmp(argv[a], "--optix-rot")) orot = 1;   // HG_1b: trace k uses the ray of launch index (i + k) mod n
        else if (!strcmp(argv[a], "--clkwit") && a + 1 < argc) clkwit_us = atoi(argv[++a]);   // per launch clock witness (see clkwit_k), JSON "wit": [cycles, ns, sm] per launch, "wit_pre" before the first
        else if (!strcmp(argv[a], "--settle") && a + 1 < argc) settle_ms = atoi(argv[++a]);   // settle_k on every SM before the first launch (and before wit_pre)
        else if (!strcmp(argv[a], "--lclock")) lclock = 1;   // HG_1: build_patch --lclock --slim --remap --loop binary: per lane clock start and end (words 88, 89 and 92, 93 of the record); the JSON warp_clk is [min start, max end] over the 32 lanes
        else if (!strcmp(argv[a], "--blockrays")) blockrays = 1;
        else if (!strcmp(argv[a], "--optix-clear")) optix_clear = true;   // F722: fill the OptiX output (32 bytes per ray) with 0x77 before every timed OptiX launch, as the quick loop does for ours
        else if (!strcmp(argv[a], "--probe") && a + 1 < argc) probe_file = argv[++a];   // F728: L2 residency probe of every GAS sector after every launch (two passes: the second is the warm control). Raw u32 records: nsec, first probed sector, nsec latencies
        else if (!strcmp(argv[a], "--noclear")) noclear = true;   // --quick: fill the output with 0x77 before the first launch only (F722: the fill before every timed launch leaves 16 MB of dirty L2 lines)
        else if (!strcmp(argv[a], "--ray32")) ray32 = true;   // build_patch --ray32 binary (F722): compact ray array, 32 bytes per ray at byte 0x200 of the input (OptiX's own ray layout); words 0..95 of record 0 stay the lane invariant constants
        else if (!strcmp(argv[a], "--outer") && a + 1 < argc) outer = atoi(argv[++a]);   // build_patch --outer R binary: R records per lane (ray k G W 32 + lane of round k); needs --blockrays
        else if (!strcmp(argv[a], "--quick")) quick = 1;
        else if (!strcmp(argv[a], "--coal")) coal = 1;   // build_patch --coal binary: one 16 byte record per ray at out + 16 x (record index): words R3, R44, R45, rounds left
        else if (!strcmp(argv[a], "--lean")) lean = 1;   // build_patch --lean binary: stored words are R3 R44 R45 (slots 0..2) and rounds left (slot 13)   // only the last launch is copied back and checked (the others are timed only)
        else if (!strcmp(argv[a], "--dump-ref") && a + 1 < argc) dump_ref = argv[++a];   // OptiX reference result of every ray (RefOut, 32 bytes each)
        else if (!strcmp(argv[a], "--slim")) slim = 1;
        else if (!strcmp(argv[a], "--sm-set") && a + 1 < argc) { char *s = argv[++a]; for (char *t = strtok(s, ","); t; t = strtok(nullptr, ",")) smset.insert((unsigned)atoi(t)); }   // with an --smfilter build: only blocks whose SM (block b -> SM 2b, b < 71, then 2(b-71)+1) is in the set run
        else if (!strcmp(argv[a], "--loop")) loopk = 1;   // build_patch --loop binary: 14 result words (slot 13 = rounds left), results are final
        else if (!strcmp(argv[a], "--dump-final") && a + 1 < argc) dump_final = argv[++a];
        else if (!strcmp(argv[a], "--active") && a + 1 < argc) active = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--ccarve") && a + 1 < argc) ccarve = atoi(argv[++a]);   // compute kernel: preferred shared memory carveout percent
        else if (!strcmp(argv[a], "--csmem") && a + 1 < argc) csmem = atoi(argv[++a]);   // compute kernel: dynamic shared memory per block (unused)
        else if (!strcmp(argv[a], "--compute") && a + 1 < argc) compute_opt = argv[++a];   // TPC_1: TYPE:PLACE, TYPE alu|l1|mem, PLACE all (2 blocks of 384 threads on every SM) | odd (4 blocks on each odd SM); runs on a second stream during the ttu_one launches
        else if (!strcmp(argv[a], "--wactive") && a + 1 < argc) { char *s = argv[++a]; for (char *t = strtok(s, ","); t; t = strtok(nullptr, ",")) wact.push_back(atoi(t)); }   // Throughput_9: active lanes of warp w of every block = list[w mod size] (masked lanes need an --smfilter build)
        else if (!strcmp(argv[a], "--sched") && a + 1 < argc) sched = argv[++a];
        else if (!strcmp(argv[a], "--idle") && a + 1 < argc) idle = argv[++a];
        else if (!strcmp(argv[a], "--warps") && a + 1 < argc) warps = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--blocks") && a + 1 < argc) blocks = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--sms") && a + 1 < argc) { if (sscanf(argv[++a], "%u,%u", &sm_a, &sm_b) != 2) { fprintf(stderr, "--sms A,B\n"); return 2; } }
        else if (!strcmp(argv[a], "--flush") && a + 1 < argc) flush_mb = atof(argv[++a]);
        else if (!strcmp(argv[a], "--scene") && a + 1 < argc) scene = argv[++a];
        else if (!strcmp(argv[a], "--victim") && a + 1 < argc) { if (sscanf(argv[++a], "%d:%d", &vic_sm, &vic_type) != 2 || vic_sm < 0 || vic_type < 0 || vic_type > 2) { fprintf(stderr, "--victim SM:TYPE\n"); return 2; } }
        else if (!strcmp(argv[a], "--scene2") && a + 1 < argc) scene2 = argv[++a];   // TPC sharing study: blocks on SM B (--sms, --smfilter build) trace their own GAS of this scene (a separate build, also when the name equals --scene)
        else if (!strcmp(argv[a], "--dump-gas") && a + 1 < argc) dump = argv[++a];
        else if (!strcmp(argv[a], "--dump-ias") && a + 1 < argc) dump_ias = argv[++a];   // --ias: the instance acceleration structure buffer (OptiX data: keep private)
        else if (!strcmp(argv[a], "--resume") && a + 1 < argc) resume = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--dump-tris") && a + 1 < argc) dump_tris = argv[++a];
        else if (!strcmp(argv[a], "--start-file") && a + 1 < argc) start_file = argv[++a];
        else if (!strcmp(argv[a], "--start-path") && a + 1 < argc) {
            std::string v = argv[++a]; const size_t c = v.find(':'); use_path = true;
            if (c != std::string::npos) { char *end; start_flags = (unsigned)strtoul(v.c_str() + c + 1, &end, 16); v = v.substr(0, c);
                if (*end || (start_flags & 0xffu)) { fprintf(stderr, "--start-path P[:FLAGS]\n"); return 2; } }
            start_path = v == "root" ? "" : v;
        }
        else if (!strcmp(argv[a], "--start") && a + 1 < argc) {
            const char *v = argv[++a]; char *end; start_off = strtoll(v, &end, 16);
            if (*end == ':') start_flags = (unsigned)strtoul(end + 1, &end, 16);
            if (*end || start_off < 0 || (start_off & 0x7f) || (start_flags & 0xffu)) { fprintf(stderr, "--start OFF[:FLAGS], OFF 128 byte aligned, FLAGS low byte 0\n"); return 2; }
        }
        else if (!strcmp(argv[a], "--refit") && a + 1 < argc) refit = argv[++a];   // z:DZ | x:DX (every vertex moved along that axis); the GAS is built with ALLOW_UPDATE
        else if (!strcmp(argv[a], "--refit-mode") && a + 1 < argc) refit_mode = argv[++a];   // apply (update before everything: the fresh reference) | mid (OptiX update in place before launch 1) | write-all | write-node | write-leaf | write-same (with --sibling SM:4:0:0:10)
        else { fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    if ((!sched.empty() && sched != "inplace" && sched != "compact" && sched != "regroup") || active < 1 || active > 32 || (idle != "mask" && idle != "tmax0" && idle != "tneg" && idle != "empty") || passes < 1 || passes > 8 || repeat < 1 || repeat > 100 || warps < 1 || warps > MAXW || blocks < 1 || blocks > 1024 || flush_mb < 0 || flush_mb > 4096) {
        fprintf(stderr, "bad option value\n"); return 2;
    }
    if (!refit.empty() && (aabb || ias || (refit.rfind("z:", 0) != 0 && refit.rfind("x:", 0) != 0) || (refit_mode != "apply" && refit_mode != "mid" && refit_mode != "write-all" && refit_mode != "write-node" && refit_mode != "write-leaf" && refit_mode != "write-same"))) { fprintf(stderr, "--refit z:DZ|x:DX --refit-mode apply|mid|write-all|write-node|write-leaf|write-same (triangles)\n"); return 2; }
    if ((sib_mode == 10) != (refit_mode.rfind("write-", 0) == 0)) { fprintf(stderr, "--sibling mode 10 and --refit-mode write-* go together\n"); return 2; }
    unsigned words[8];
    { std::istringstream ws(read_file(argv[2])); for (auto &w : words) ws >> std::hex >> w; }
    { cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, ttu_one));
      printf("ttu_one: numRegs %d maxThreadsPerBlock %d localBytes %zu\n", fa.numRegs, fa.maxThreadsPerBlock, fa.localSizeBytes); }

    // ---- OptiX GAS ------------------------------------------------------------
    CK(cudaFree(0)); { int dv = 0; CK(cudaGetDevice(&dv)); CK(cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, dv)); HALF = NSM / 2; if (NSM & 1) { fprintf(stderr, "odd SM count %d: placement rule unknown\n", NSM); return 2; } printf("device SMs %d (TPCs %d)\n", NSM, HALF); } OX(optixInit());
    OptixDeviceContextOptions co{}; OptixDeviceContext ctx; OX(optixDeviceContextCreate(0, &co, &ctx));
    const auto geoms = make_scene(scene);
    const unsigned ng = (unsigned)geoms.size();
    std::vector<CUdeviceptr> dverts(ng); std::vector<OptixBuildInput> bis(ng);
    unsigned gflags = gopaque ? OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT : OPTIX_GEOMETRY_FLAG_NONE;   // --gopaque: opaque geometry (Flags_2 follow up, F193)
    std::vector<Tri> all;
    for (unsigned g = 0; g < ng; ++g) {
        const auto &v = geoms[g]; all.insert(all.end(), v.begin(), v.end());
        CK(cudaMalloc((void **)&dverts[g], v.size() * sizeof(Tri)));
        CK(cudaMemcpy((void *)dverts[g], v.data(), v.size() * sizeof(Tri), cudaMemcpyHostToDevice));
        OptixBuildInput &bi = bis[g]; bi = {}; bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi.triangleArray.numVertices = (unsigned)v.size() * 3;
        bi.triangleArray.vertexBuffers = &dverts[g]; bi.triangleArray.flags = &gflags; bi.triangleArray.numSbtRecords = 1;
        if (omm_level > 0 && !aabb) {
            if (!omm_bary || omm_level > 8 || ng != 1) { fprintf(stderr, "--omm L (1..8): one build input, and omm_bary.cpp linked in\n"); return 2; }
            const int L = omm_level; const float radii[4] = {0.15f, 0.25f, 0.35f, 0.45f}; const unsigned nmicro = 1u << (2 * L); const size_t raw = std::max<size_t>(1, omm4 ? (nmicro + 3) / 4 : (nmicro + 7) / 8), stride = (raw + 127) / 128 * 128;
            std::vector<unsigned char> data(4 * stride, 0); std::vector<OptixOpacityMicromapDesc> desc(4); double unk[4];
            for (int p = 0; p < 4; ++p) {
                unsigned nu = 0;
                for (unsigned t = 0; t < nmicro; ++t) {
                    float bb[6]; omm_bary(t, (unsigned)L, bb); const float2 vv[3] = {{bb[0], bb[1]}, {bb[2], bb[3]}, {bb[4], bb[5]}};
                    const int c = omm_classify(1.0 / 3, 1.0 / 3, radii[p], vv); nu += c == 2;
                    if (omm4) { const unsigned s4 = c == 0 ? 0u : c == 1 ? 1u : ((t & 1) ? 2u : 3u); data[p * stride + t / 4] |= (unsigned char)(s4 << (2 * (t % 4))); }   // 4 state: 0 transparent, 1 opaque, 2 unknown transparent, 3 unknown opaque (straddling micro triangles alternate 3, 2 by index)
                    else { const unsigned stt = c == 0 ? 0 : 1; data[p * stride + t / 8] |= (unsigned char)(stt << (t % 8)); }
                }
                unk[p] = (double)nu / nmicro; desc[p].byteOffset = (unsigned)(p * stride); desc[p].subdivisionLevel = (unsigned short)L; desc[p].format = (unsigned short)(omm4 ? OPTIX_OPACITY_MICROMAP_FORMAT_4_STATE : OPTIX_OPACITY_MICROMAP_FORMAT_2_STATE);
            }
            printf("omm level %d: %s, unknown fraction per pattern %.4f %.4f %.4f %.4f\n", L, omm4 ? "4 state (unknown: 3 opaque hint on even micro triangles, 2 transparent hint on odd)" : "2 state (kept opaque)", unk[0], unk[1], unk[2], unk[3]);
            CUdeviceptr din, ddesc, dtmp, domm, didx; CK(cudaMalloc((void **)&din, data.size())); CK(cudaMemcpy((void *)din, data.data(), data.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc((void **)&ddesc, 4 * sizeof(OptixOpacityMicromapDesc))); CK(cudaMemcpy((void *)ddesc, desc.data(), 4 * sizeof(OptixOpacityMicromapDesc), cudaMemcpyHostToDevice));
            static OptixOpacityMicromapHistogramEntry he; he = {4, (unsigned)L, omm4 ? OPTIX_OPACITY_MICROMAP_FORMAT_4_STATE : OPTIX_OPACITY_MICROMAP_FORMAT_2_STATE};
            OptixOpacityMicromapArrayBuildInput mi{}; mi.flags = OPTIX_OPACITY_MICROMAP_FLAG_PREFER_FAST_TRACE; mi.inputBuffer = din; mi.perMicromapDescBuffer = ddesc; mi.perMicromapDescStrideInBytes = 0; mi.numMicromapHistogramEntries = 1; mi.micromapHistogramEntries = &he;
            OptixMicromapBufferSizes ms{}; OX(optixOpacityMicromapArrayComputeMemoryUsage(ctx, &mi, &ms));
            CK(cudaMalloc((void **)&domm, ms.outputSizeInBytes)); CK(cudaMalloc((void **)&dtmp, std::max<size_t>(ms.tempSizeInBytes, 16)));
            OptixMicromapBuffers mb{}; mb.output = domm; mb.outputSizeInBytes = ms.outputSizeInBytes; mb.temp = dtmp; mb.tempSizeInBytes = ms.tempSizeInBytes;
            OX(optixOpacityMicromapArrayBuild(ctx, 0, &mi, &mb)); CK(cudaDeviceSynchronize());
            const size_t NT = v.size(); std::vector<int> idx(NT); for (size_t i = 0; i < NT; ++i) idx[i] = (int)(i & 3); CK(cudaMalloc((void **)&didx, NT * 4)); CK(cudaMemcpy((void *)didx, idx.data(), NT * 4, cudaMemcpyHostToDevice));
            static OptixOpacityMicromapUsageCount uc; uc = {}; uc.count = (unsigned)NT; uc.subdivisionLevel = (unsigned)L; uc.format = omm4 ? OPTIX_OPACITY_MICROMAP_FORMAT_4_STATE : OPTIX_OPACITY_MICROMAP_FORMAT_2_STATE;
            OptixBuildInputOpacityMicromap &om = bi.triangleArray.opacityMicromap; om.indexingMode = OPTIX_OPACITY_MICROMAP_ARRAY_INDEXING_MODE_INDEXED; om.opacityMicromapArray = domm; om.indexBuffer = didx; om.indexSizeInBytes = 4; om.indexStrideInBytes = 0; om.indexOffset = 0;
            om.numMicromapUsageCounts = 1; om.micromapUsageCounts = &uc;
        }
        if (aabb) {   // custom primitives: one box per Tri (min and max over its three vertices), 6 floats each
            std::vector<float> bb; for (const Tri &t : v) { bb.push_back(fminf(t.a.x, fminf(t.b.x, t.c.x))); bb.push_back(fminf(t.a.y, fminf(t.b.y, t.c.y))); bb.push_back(fminf(t.a.z, fminf(t.b.z, t.c.z)));
                                                            bb.push_back(fmaxf(t.a.x, fmaxf(t.b.x, t.c.x))); bb.push_back(fmaxf(t.a.y, fmaxf(t.b.y, t.c.y))); bb.push_back(fmaxf(t.a.z, fmaxf(t.b.z, t.c.z))); }
            CUdeviceptr db; CK(cudaMalloc((void **)&db, bb.size() * 4)); CK(cudaMemcpy((void *)db, bb.data(), bb.size() * 4, cudaMemcpyHostToDevice)); dverts[g] = db;
            bi = {}; bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            bi.customPrimitiveArray.aabbBuffers = &dverts[g]; bi.customPrimitiveArray.numPrimitives = (unsigned)v.size(); bi.customPrimitiveArray.strideInBytes = 24;
            bi.customPrimitiveArray.flags = &gflags; bi.customPrimitiveArray.numSbtRecords = 1;
        }
    }
    if (dump_tris) { FILE *f = fopen(dump_tris, "wb"); fwrite(all.data(), sizeof(Tri), all.size(), f); fclose(f); }
    OptixAccelBuildOptions ao{}; ao.buildFlags = scene.rfind("pts:", 0) == 0 ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : refit.empty() ? OPTIX_BUILD_FLAG_NONE : OPTIX_BUILD_FLAG_ALLOW_UPDATE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, bis.data(), ng, &bs));
    CUdeviceptr tmp, gas, nearbuf = 0; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); CK(cudaMalloc((void **)&gas, bs.outputSizeInBytes));
    if (thrash_near) { CK(cudaMalloc((void **)&nearbuf, 65536)); CK(cudaMemset((void *)nearbuf, 0, 65536)); printf("near buffer 0x%llx gas 0x%llx same 2MB chunk: %d\n", (unsigned long long)nearbuf, (unsigned long long)gas, (int)((nearbuf >> 21) == (gas >> 21))); }
    OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &ao, bis.data(), ng, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0));
    CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp));
    std::vector<unsigned> gasA, gasB; std::vector<uint2> wlist; size_t refit_diff[3] = {0, 0, 0};
    auto refit_update = [&]() {   // OptiX's own update build, in place, with every vertex moved
        const float d = (float)atof(refit.c_str() + 2); const int axis = refit[0] == 'z' ? 2 : 0;
        for (unsigned g = 0; g < ng; ++g) { std::vector<Tri> v = geoms[g]; for (Tri &t : v) { (&t.a.x)[axis] += d; (&t.b.x)[axis] += d; (&t.c.x)[axis] += d; }
            CK(cudaMemcpy((void *)dverts[g], v.data(), v.size() * sizeof(Tri), cudaMemcpyHostToDevice)); }
        OptixAccelBuildOptions au = ao; au.operation = OPTIX_BUILD_OPERATION_UPDATE; CUdeviceptr ut; CK(cudaMalloc((void **)&ut, bs.tempUpdateSizeInBytes ? bs.tempUpdateSizeInBytes : 8));
        OptixTraversableHandle hu = 0; OX(optixAccelBuild(ctx, 0, &au, bis.data(), ng, ut, bs.tempUpdateSizeInBytes, gas, bs.outputSizeInBytes, &hu, nullptr, 0)); CK(cudaDeviceSynchronize()); CK(cudaFree((void *)ut));
        if (hu != h) { fprintf(stderr, "refit changed the handle\n"); exit(2); }
    };
    if (!refit.empty()) {
        const size_t nw = bs.outputSizeInBytes / 4; gasA.resize(nw); gasB.resize(nw);
        CK(cudaMemcpy(gasA.data(), (void *)gas, nw * 4, cudaMemcpyDeviceToHost));
        refit_update(); CK(cudaMemcpy(gasB.data(), (void *)gas, nw * 4, cudaMemcpyDeviceToHost));
        unsigned long long leaf_off = 0, root_off = 0; memcpy(&leaf_off, &gasA[0x10 / 4], 8); memcpy(&root_off, &gasA[0x20 / 4], 8);
        for (size_t w = 0; w < nw; ++w) if (gasA[w] != gasB[w]) {
            const int reg = w * 4 < root_off ? 0 : w * 4 < leaf_off ? 1 : 2;   // header | nodes | leaf section
            ++refit_diff[reg];
            if (refit_mode == "write-all" || (refit_mode == "write-node" && reg == 1) || (refit_mode == "write-leaf" && reg == 2)) wlist.push_back(make_uint2((unsigned)w, gasB[w]));
            if (refit_mode == "write-same") wlist.push_back(make_uint2((unsigned)w, gasA[w]));
        }
        printf("refit %s: differing words header %zu, nodes %zu, leaf section %zu (root 0x%llx leaf 0x%llx size %zu); mode %s, %zu words to write\n", refit.c_str(), refit_diff[0], refit_diff[1], refit_diff[2], root_off, leaf_off, nw * 4, refit_mode.c_str(), wlist.size());
        if (refit_mode != "apply") {   // back to the original bytes (and vertices)
            CK(cudaMemcpy((void *)gas, gasA.data(), nw * 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
            for (unsigned g = 0; g < ng; ++g) CK(cudaMemcpy((void *)dverts[g], geoms[g].data(), geoms[g].size() * sizeof(Tri), cudaMemcpyHostToDevice));
        }
        if (refit_mode.rfind("write-", 0) == 0 && (wlist.empty() || wlist.size() > 100000)) { fprintf(stderr, "refit: nothing to write or too much\n"); return 2; }
    }
    CUdeviceptr gas2 = 0; OptixTraversableHandle h2 = 0;
    const bool s2 = !scene2.empty();
    if (s2 && (decoy || aabb || ias || sm120 || slim || sm_a == sm_b)) { fprintf(stderr, "--scene2: plain triangle GAS, --sms A,B with A != B\n"); return 2; }
    if (decoy || s2) {   // q18 decoy: one triangle at z = 3, its own GAS; --scene2: the second scene
        const Tri dt{{-0.5f, -0.5f, 3.f}, {0.5f, -0.5f, 3.f}, {0.f, 0.5f, 3.f}}; std::vector<Tri> v2{dt}; if (s2) v2 = make_scene(scene2).at(0);
        CUdeviceptr dv; CK(cudaMalloc((void **)&dv, v2.size() * sizeof(Tri))); CK(cudaMemcpy((void *)dv, v2.data(), v2.size() * sizeof(Tri), cudaMemcpyHostToDevice));
        OptixBuildInput bi2{}; bi2.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; bi2.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; bi2.triangleArray.numVertices = (unsigned)v2.size() * 3;
        bi2.triangleArray.vertexBuffers = &dv; bi2.triangleArray.flags = &gflags; bi2.triangleArray.numSbtRecords = 1;
        OptixAccelBufferSizes bs2{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi2, 1, &bs2)); CUdeviceptr tmp2; CK(cudaMalloc((void **)&tmp2, bs2.tempSizeInBytes)); CK(cudaMalloc((void **)&gas2, bs2.outputSizeInBytes));
        OX(optixAccelBuild(ctx, 0, &ao, &bi2, 1, tmp2, bs2.tempSizeInBytes, gas2, bs2.outputSizeInBytes, &h2, nullptr, 0)); CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp2));
    }
    bool bad_patch = false;
    auto patch_and_dump = [&]() {
    if (gas_patch) {   // Trav_sem: before the dump and before the OptiX reference launch, so OptiX traverses the same edited tree. File: u32 magic, root_off, rec_off, nnodes, nrec; nodes (128 B each, +0x10 holds a record index in bits 0..43); records (8 B)
        if (!aabb || ias || s2) { fprintf(stderr, "--gas-patch: --aabb only\n"); bad_patch = true; return; }
        const std::string f = read_file(gas_patch); unsigned hd[5];
        if (f.size() < sizeof hd) { fprintf(stderr, "--gas-patch: short file\n"); bad_patch = true; return; }
        memcpy(hd, f.data(), sizeof hd); const unsigned root_off = hd[1], rec_off = hd[2], nn = hd[3], nr = hd[4];
        unsigned long long groot = 0; unsigned grec = 0, gnprim = 0;
        CK(cudaMemcpy(&groot, (void *)(gas + 0x20), 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&grec, (void *)(gas + 0xa0), 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&gnprim, (void *)(gas + 0x74), 4, cudaMemcpyDeviceToHost));
        if (hd[0] != 0x31565254u || f.size() != sizeof hd + 128ull * nn + 8ull * nr || root_off != groot || rec_off != grec || !nn || !nr || nr > gnprim || root_off + 128ull * nn > bs.outputSizeInBytes || rec_off + 8ull * nr > root_off) {
            fprintf(stderr, "--gas-patch: file does not fit this GAS (root 0x%llx rec 0x%x prims %u size %zu)\n", groot, grec, gnprim, (size_t)bs.outputSizeInBytes); bad_patch = true; return; }
        std::vector<unsigned char> nodes(f.begin() + sizeof hd, f.begin() + sizeof hd + 128ull * nn);
        for (unsigned k = 0; k < nn; ++k) { unsigned long long q; memcpy(&q, &nodes[128 * k + 0x10], 8); const unsigned long long idx = q & ((1ULL << 44) - 1);
            if (idx >= nr) { fprintf(stderr, "--gas-patch: record index out of range\n"); bad_patch = true; return; }
            q = (q & ~((1ULL << 44) - 1)) | ((((unsigned long long)gas + rec_off) >> 3) + idx); memcpy(&nodes[128 * k + 0x10], &q, 8); }
        CK(cudaMemcpy((void *)(gas + root_off), nodes.data(), nodes.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy((void *)(gas + rec_off), f.data() + sizeof hd + 128ull * nn, 8ull * nr, cudaMemcpyHostToDevice));
        CK(cudaMemcpy((void *)(gas + 0x58), &nn, 4, cudaMemcpyHostToDevice));
        printf("gas patched: %u nodes, %u records\n", nn, nr);
    }
    if (leaf_far) {   // Boxcost: every leaf slot's box moved to the far grid cell of its node (bytes 0..5 = 255), so no point query enters a leaf; internal slots, counts and links unchanged
        if (!aabb || ias || s2 || gas_patch || scene.rfind("pts:", 0) != 0) { fprintf(stderr, "--leaf-far: pts: scenes only\n"); bad_patch = true; return; }
        std::vector<unsigned char> b(bs.outputSizeInBytes); CK(cudaMemcpy(b.data(), (void *)gas, b.size(), cudaMemcpyDeviceToHost));
        unsigned long long root = 0; unsigned nn = 0; memcpy(&root, &b[0x20], 8); memcpy(&nn, &b[0x58], 4);
        std::vector<unsigned long long> q{root}; size_t nleaf = 0;
        const double keep = getenv("LEAF_KEEP") ? atof(getenv("LEAF_KEEP")) : 0.0; double acc = 0.0;
        for (size_t i = 0; i < q.size(); ++i) {
            const unsigned long long o = q[i]; if (o + 128 > b.size() || q.size() > nn) { fprintf(stderr, "--leaf-far: walk left the tree\n"); bad_patch = true; return; }
            int rel; memcpy(&rel, &b[o + 0x1c], 4); int k = 0;
            for (int sl = 0; sl < 12; ++sl) {
                unsigned char *e = &b[o + 0x20 + 8 * sl];
                if (e[4] == 0xff && e[5] == 0 && e[6] == 0 && e[7] == 0) continue;
                if (e[7] == 0) q.push_back(o + 128ll * (rel + k++));
                else { acc += keep; if (acc >= 1.0 - 1e-9) acc -= 1.0; else { memset(e, 0xff, 6); ++nleaf; } }   // LEAF_KEEP: that fraction of the slots stays in reach (as rtnn_host's RTNN_LEAF_KEEP)
            }
        }
        if (q.size() != nn) { fprintf(stderr, "--leaf-far: %zu nodes walked, header %u\n", q.size(), nn); bad_patch = true; return; }
        CK(cudaMemcpy((void *)gas, b.data(), b.size(), cudaMemcpyHostToDevice));
        printf("leaf-far: %u nodes, %zu leaf slots moved\n", nn, nleaf);
    }
    if (dump) {
        std::vector<char> b(bs.outputSizeInBytes);
        CK(cudaMemcpy(b.data(), (void *)gas, b.size(), cudaMemcpyDeviceToHost));
        FILE *f = fopen(dump, "wb"); fwrite(b.data(), 1, b.size(), f); fclose(f);
    }
    };
    if (!gas_patch_late) { patch_and_dump(); if (bad_patch) return 2; }

    if (sm75 && (!ias || sm120)) { fprintf(stderr, "--sm75: only with --ias (the SM75 IAS group)\n"); return 2; }
    if (ias && (slim || !sched.empty() || (resume && !sm75) || start_off >= 0 || use_path || start_file || loopk || outer != 1 || !compute_opt.empty() || thrash || !wact.empty() || active != 32 || passes != 1 || energy_s > 0)) { fprintf(stderr, "--ias: plain launches only\n"); return 2; }
    // --ias: one instance of the GAS (identity transform) under an IAS
    CUdeviceptr iasbuf = 0; OptixTraversableHandle ih = 0; size_t ias_size = 0; unsigned long long ias_off = 0;
    if (ias) {
        OptixInstance inst{}; float idm[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        { const float c37 = cosf(0.6458f), s37 = sinf(0.6458f);   // 37 degrees; keep in sync with ref.py IMATS
          if (imat == "rz37") { const float m[12] = {c37, -s37, 0, 0.05f, s37, c37, 0, -0.03f, 0, 0, 1, 0.02f}; memcpy(idm, m, sizeof m); }
          else if (imat == "rz90s2") { const float m[12] = {0, -2, 0, 0.1f, 2, 0, 0, 0.2f, 0, 0, 2, 0.3f}; memcpy(idm, m, sizeof m); }
          else if (imat == "rx37") { const float m[12] = {1, 0, 0, 0, 0, c37, -s37, 0, 0, s37, c37, 0.1f}; memcpy(idm, m, sizeof m); }
          else if (imat == "snu") { const float m[12] = {2, 0, 0, 0.05f, 0, 0.5f, 0, -0.02f, 0, 0, 1.5f, 0.2f}; memcpy(idm, m, sizeof m); }
          else if (imat != "id") { fprintf(stderr, "--imat id|rz37|rz90s2|rx37|snu\n"); return 2; } }
        memcpy(inst.transform, idm, sizeof idm);
        inst.instanceId = 0; inst.sbtOffset = 0; inst.visibilityMask = imask; inst.flags = OPTIX_INSTANCE_FLAG_NONE; inst.traversableHandle = h;
        CUdeviceptr dinst; CK(cudaMalloc((void **)&dinst, sizeof inst)); CK(cudaMemcpy((void *)dinst, &inst, sizeof inst, cudaMemcpyHostToDevice));
        OptixBuildInput ib{}; ib.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES; ib.instanceArray.instances = dinst; ib.instanceArray.numInstances = 1;
        OptixAccelBufferSizes ibs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &ib, 1, &ibs));
        CUdeviceptr itmp; CK(cudaMalloc((void **)&itmp, ibs.tempSizeInBytes)); CK(cudaMalloc((void **)&iasbuf, ibs.outputSizeInBytes)); ias_size = ibs.outputSizeInBytes;
        OX(optixAccelBuild(ctx, 0, &ao, &ib, 1, itmp, ibs.tempSizeInBytes, iasbuf, ibs.outputSizeInBytes, &ih, nullptr, 0));
        CK(cudaDeviceSynchronize()); CK(cudaFree((void *)itmp));
        CK(cudaMemcpy(&ias_off, (void *)(iasbuf + 0x20), 8, cudaMemcpyDeviceToHost));
        if (dump_ias) { std::vector<unsigned char> b(ias_size); CK(cudaMemcpy(b.data(), (void *)iasbuf, ias_size, cudaMemcpyDeviceToHost)); FILE *f = fopen(dump_ias, "wbx"); if (!f) { fprintf(stderr, "refuse to overwrite %s\n", dump_ias); return 2; } fwrite(b.data(), 1, b.size(), f); fclose(f); }
    }

    // ---- pipeline -------------------------------------------------------------
    OptixModuleCompileOptions mo{}; OptixPipelineCompileOptions po{};
    po.traversableGraphFlags = ias ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    po.numPayloadValues = 7; po.numAttributeValues = 2;
    po.pipelineLaunchParamsVariableName = "params";
    po.usesPrimitiveTypeFlags = aabb ? OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM : OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    po.allowOpacityMicromaps = (omm_level > 0 || omm_flag) ? 1 : 0;
    std::string ptx = read_file(argv[1]); char log[4096]; size_t ls = sizeof log; OptixModule m;
    OX(optixModuleCreate(ctx, &mo, &po, ptx.c_str(), ptx.size(), log, &ls, &m));
    OptixProgramGroupOptions go{}; OptixProgramGroupDesc d[3] = {};
    d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d[0].raygen.module = m; d[0].raygen.entryFunctionName = "__raygen__rg";
    d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d[1].miss.module = m; d[1].miss.entryFunctionName = "__miss__ms";
    d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d[2].hitgroup.moduleCH = m; d[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";
    if (aabb) { d[2].hitgroup.moduleIS = m; d[2].hitgroup.entryFunctionNameIS = "__intersection__is"; }
    OptixProgramGroup g[3]; ls = sizeof log; OX(optixProgramGroupCreate(ctx, d, 3, &go, log, &ls, g));
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; OptixPipeline pipe;
    ls = sizeof log; OX(optixPipelineCreate(ctx, &po, &lo, g, 3, log, &ls, &pipe));
    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    std::vector<Rec> rec(2 + ng);   // raygen, miss, one hit record per build input
    OX(optixSbtRecordPackHeader(g[0], &rec[0])); OX(optixSbtRecordPackHeader(g[1], &rec[1]));
    for (unsigned k = 0; k < ng; ++k) OX(optixSbtRecordPackHeader(g[2], &rec[2 + k]));
    CUdeviceptr drec; CK(cudaMalloc((void **)&drec, rec.size() * sizeof(Rec)));
    CK(cudaMemcpy((void *)drec, rec.data(), rec.size() * sizeof(Rec), cudaMemcpyHostToDevice));
    OptixShaderBindingTable sbt{}; sbt.raygenRecord = drec;
    sbt.missRecordBase = drec + sizeof(Rec); sbt.missRecordStrideInBytes = sizeof(Rec); sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = drec + 2 * sizeof(Rec); sbt.hitgroupRecordStrideInBytes = sizeof(Rec); sbt.hitgroupRecordCount = ng;

    // ---- ray and OptiX reference --------------------------------------------------
    const unsigned LANES = 32u * warps;
    struct Named { const char *name; Ray8 r; };
    const Named named[] = {   // keep in sync with ref.py RAYS
        {"hit",    {{0.f, 0.f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f}},
        {"miss",   {{2.f, 2.f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f}},
        {"t2",     {{0.f, 0.f, -2.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f}},
        {"back",   {{0.f, 0.f, 1.f}, 0.f, {0.f, 0.f, -1.f}, 1e16f}},
        {"moved",  {{0.2f, -0.3f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f}},
        {"moved2", {{-0.3f, -0.4f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f}},
        {"hitB",   {{2.f, 0.f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f}},
        {"inside", {{0.f, 0.f, 0.f}, 0.f, {0.f, 0.f, 1.f}, 1e-16f}},    // rehosting: RTNN style point query (origin inside box 0, tmax 1e-16)
        {"inside2", {{2.f, 0.f, 0.f}, 0.f, {0.f, 0.f, 1.f}, 1e-16f}},   // box2: origin inside box 1
        {"outside", {{3.f, 3.f, 0.f}, 0.f, {0.f, 0.f, 1.f}, 1e-16f}},   // point query inside no box
        {"xrow",   {{-1.f, 0.f, 0.f}, 0.f, {1.f, 0.f, 0.f}, 1e16f}},          // crosses every box centred on the x axis (box2: both)
    };
    Ray8 ray{};
    const bool perlane = !strcmp(argv[3], "perlane"), jitter = !strcmp(argv[3], "jitter");
    const bool rnd = !strcmp(argv[3], "random"), rnd1 = !strcmp(argv[3], "random1"), rndz = !strcmp(argv[3], "randomz");
    std::vector<std::pair<int, int>> pairs;
    if (!strncmp(argv[3], "pairs:", 6)) {
        std::istringstream ps(read_file(argv[3] + 6)); int a, b;
        while (ps >> a >> b) {
            if (a < 0 || b < 0 || a >= (int)all.size() || b >= (int)all.size()) { fprintf(stderr, "pairs: index out of range\n"); return 2; }
            pairs.push_back({a, b});
        }
        if (pairs.empty()) { fprintf(stderr, "pairs: empty file\n"); return 2; }
    }
    if (perlane || jitter || rnd || rnd1 || rndz || !pairs.empty() || !strncmp(argv[3], "file:", 5)) {
        ray = {{0.f, 0.f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f};   // replaced per lane below
    } else if (!strncmp(argv[3], "tri:", 4)) {
        const int i = atoi(argv[3] + 4);
        if (i < 0 || i >= (int)all.size()) { fprintf(stderr, "tri:I out of range\n"); return 2; }
        const Tri &t = all[i];
        ray = {{(t.a.x + t.b.x + t.c.x) / 3.f, (t.a.y + t.b.y + t.c.y) / 3.f, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f};
    } else {
        const Ray8 *pick = nullptr;
        for (const Named &n : named) if (!strcmp(argv[3], n.name)) pick = &n.r;
        if (!pick) { fprintf(stderr, "unknown ray %s\n", argv[3]); return 2; }
        ray = *pick;
    }
    std::vector<Ray8> rays(LANES, ray);
    if (!strncmp(argv[3], "file:", 5)) {
        FILE *rf = fopen(argv[3] + 5, "rb"); if (!rf) { fprintf(stderr, "cannot read %s\n", argv[3] + 5); return 2; }
        std::vector<Ray8> fr; Ray8 y; while (fread(&y, sizeof y, 1, rf) == 1) fr.push_back(y); fclose(rf);
        if (fr.empty() || fr.size() % (blockrays ? (size_t)blocks * LANES * outer : (size_t)LANES) || fr.size() > (1u << 24)) { fprintf(stderr, "file: ray count %zu is not a multiple of %u\n", fr.size(), LANES); return 2; }
        rays = fr;
    }
    const unsigned CH = blockrays ? blocks * LANES * outer : LANES, NR = (unsigned)rays.size(), nchunks = NR / CH;
    for (unsigned i = 0; i < LANES && (rnd || rnd1 || rndz); ++i) {
        std::mt19937 g(777 + (rnd1 ? 0 : i)); std::uniform_real_distribution<float> U(-1.f, 1.f);
        float3 o{U(g), U(g), U(g)}, d;
        do { d = {U(g), U(g), U(g)}; } while (d.x * d.x + d.y * d.y + d.z * d.z < 0.01f || d.x * d.x + d.y * d.y + d.z * d.z > 1.f);
        if (rndz) d = {0.f, 0.f, 1.f};
        const float l = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        rays[i] = {{o.x, o.y, o.z}, 0.f, {d.x / l, d.y / l, d.z / l}, 1e16f};
    }
    for (unsigned i = 0; i < LANES && (perlane || jitter); ++i) {
        const Tri &t = all[perlane ? (size_t)((7919ull * i + 13) % all.size()) : 0];
        float u = 1.f / 3, v = 1.f / 3;
        if (jitter) { u = ((i % 8) + 0.5f) / 16.f; v = (((i / 8) % 8) + 0.5f) / 16.f; }   // u, v < 0.5
        const float w = 1.f - u - v;
        rays[i] = {{w * t.a.x + u * t.b.x + v * t.c.x, w * t.a.y + u * t.b.y + v * t.c.y, -1.f}, 0.f, {0.f, 0.f, 1.f}, 1e16f};
    }
    for (unsigned i = 0; i < LANES && !pairs.empty(); ++i) {
        auto cen = [&](int k) { const Tri &t = all[k]; return float3{(t.a.x + t.b.x + t.c.x) / 3.f, (t.a.y + t.b.y + t.c.y) / 3.f, (t.a.z + t.b.z + t.c.z) / 3.f}; };
        const auto &pr = pairs[i % pairs.size()];
        const float3 s = cen(pr.first), t = cen(pr.second);
        const float3 o{s.x, s.y, s.z - 1.f}, d{t.x - o.x, t.y - o.y, t.z - o.z};
        const float l = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        rays[i] = {{o.x, o.y, o.z}, 0.f, {d.x / l, d.y / l, d.z / l}, 1e16f};
    }
    Params prm{}; prm.handle = ias ? ih : h; prm.n = NR; prm.ias = ias ? 1u : 0u;
    if (oclk) CK(cudaMalloc((void **)&prm.clk, (size_t)NR * 8 * 8)); prm.nrep = (unsigned)onrep; prm.rot = (unsigned)orot;
    CK(cudaMalloc((void **)&prm.rays, NR * sizeof(Ray8)));
    CK(cudaMemcpy((void *)prm.rays, rays.data(), NR * sizeof(Ray8), cudaMemcpyHostToDevice));
    CK(cudaMalloc((void **)&prm.out, NR * sizeof(RefOut))); CK(cudaMalloc((void **)&prm.inst, 18 * 8));
    if (aabb) { CK(cudaMalloc((void **)&prm.islog, (size_t)NR * 65 * 4)); CK(cudaMemset(prm.islog, 0, (size_t)NR * 65 * 4)); }
    CUdeviceptr dprm; CK(cudaMalloc((void **)&dprm, sizeof prm)); CK(cudaMemcpy((void *)dprm, &prm, sizeof prm, cudaMemcpyHostToDevice));
    unsigned long long inst2[18] = {0}; RefOut ref2{}; unsigned long long root2 = 0, A2 = 0;
    if (decoy || s2) {   // the decoy handle through the same pipeline first: its own instance node address and root
        Params prm2 = prm; prm2.handle = h2; CK(cudaMalloc((void **)&prm2.out, NR * sizeof(RefOut))); CK(cudaMalloc((void **)&prm2.inst, 18 * 8));
        CUdeviceptr dprm2; CK(cudaMalloc((void **)&dprm2, sizeof prm2)); CK(cudaMemcpy((void *)dprm2, &prm2, sizeof prm2, cudaMemcpyHostToDevice));
        OX(optixLaunch(pipe, 0, dprm2, sizeof prm2, &sbt, NR, 1, 1)); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&ref2, prm2.out, sizeof ref2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(inst2, prm2.inst, sizeof inst2, cudaMemcpyDeviceToHost));
        { unsigned *dn; CK(cudaMalloc((void **)&dn, 1024)); CK(cudaMemset(dn, 0, 1024)); copy_node<<<1, 64>>>((const unsigned *)inst2[0], dn, 64); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
          unsigned nd[64]; CK(cudaMemcpy(nd, dn, 256, cudaMemcpyDeviceToHost)); printf("NODE2 (decoy node, copied by a plain kernel):"); for (int k = 0; k < 64; ++k) printf("%s%08x", k % 8 ? " " : "\n  ", nd[k]); printf("\n");
          inst2[0] = (unsigned long long)dn; A2 = inst2[0]; }
        unsigned long long off2 = 0; CK(cudaMemcpy(&off2, (void *)(gas2 + 0x20), 8, cudaMemcpyDeviceToHost)); root2 = (unsigned long long)gas2 + off2;
        printf("decoy: gas2 0x%llx root2 0x%llx inst2 0x%llx optix hit %u t %g\n", (unsigned long long)gas2, root2, A2, ref2.hit, ref2.t);
    }
    OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, NR, 1, 1));
    CK(cudaDeviceSynchronize());
    std::vector<float> optix_ms; std::vector<std::vector<unsigned long long>> oclk_runs;
    if (optix_repeat > 0) {   // Throughput_7: the same launch again, timed (the first launch above warms caches and JIT)
        cudaEvent_t a0, a1; CK(cudaEventCreate(&a0)); CK(cudaEventCreate(&a1));
        uint4 *ofb = nullptr; unsigned *osink = nullptr; const size_t ofn = (size_t)(flush_mb * 1048576.0) / sizeof(uint4);
        if (oclk) {   // timed launches in probe mode (see hg1_dev.cu); the reference launch above ran with oclk 0 and found the instance node
            prm.oclk = 1; CK(cudaMemcpy((void *)dprm, &prm, sizeof prm, cudaMemcpyHostToDevice));
            if (ofn) { CK(cudaMalloc((void **)&ofb, ofn * sizeof(uint4))); CK(cudaMemset(ofb, 1, ofn * sizeof(uint4))); CK(cudaMalloc((void **)&osink, 4)); }
        }
        for (int k = 0; k < optix_repeat; ++k) {
            if (ofn && ofb) { flush_read<<<NSM * 8, 256>>>(ofb, ofn, osink); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
            if (optix_clear) CK(cudaMemset((void *)prm.out, 0x77, NR * sizeof(RefOut)));
            CK(cudaEventRecord(a0)); OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, NR, 1, 1)); CK(cudaEventRecord(a1));
            CK(cudaEventSynchronize(a1)); float ms; CK(cudaEventElapsedTime(&ms, a0, a1)); optix_ms.push_back(ms);
            if (oclk) { std::vector<unsigned long long> c(8 * (size_t)NR); CK(cudaMemcpy(c.data(), prm.clk, c.size() * 8, cudaMemcpyDeviceToHost)); oclk_runs.push_back(c); }
        }
        if (oclk) { prm.oclk = 0; CK(cudaMemcpy((void *)dprm, &prm, sizeof prm, cudaMemcpyHostToDevice)); }
        if (optix_energy_s > 0) {   // F726: OptiX launches back to back, same method as the energy loop of our kernel (no fill, no flush unless --optix-clear)
            char bus[32]; CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
            nvmlDevice_t nd; unsigned long long e0 = 0, e1 = 0; unsigned smc1 = 0, mc1 = 0, pw = 0;
            if (nvmlInit_v2() != NVML_SUCCESS || nvmlDeviceGetHandleByPciBusId_v2(bus, &nd) != NVML_SUCCESS) { fprintf(stderr, "NVML init failed\n"); return 3; }
            CK(cudaDeviceSynchronize());
            if (nvmlDeviceGetTotalEnergyConsumption(nd, &e0) != NVML_SUCCESS) { fprintf(stderr, "NVML energy counter unavailable\n"); return 3; }
            const double t_a = now_s(); long long nl = 0; unsigned long long ms_sum = 0; int ns = 0;
            while (now_s() - t_a < optix_energy_s) {
                for (int q = 0; q < 20; ++q) { if (optix_clear) CK(cudaMemsetAsync((void *)prm.out, 0x77, NR * sizeof(RefOut))); OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, NR, 1, 1)); ++nl; }
                CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                if (nl % 400 == 0) { nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &smc1); ms_sum += smc1; ++ns; }
            }
            CK(cudaDeviceSynchronize()); const double t_b = now_s();
            nvmlDeviceGetTotalEnergyConsumption(nd, &e1); nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &smc1); nvmlDeviceGetClockInfo(nd, NVML_CLOCK_MEM, &mc1); nvmlDeviceGetPowerUsage(nd, &pw);
            printf("OXENERGY {\"mJ\": %llu, \"s\": %.6f, \"launches\": %lld, \"rays\": %u, \"sm_mhz_end\": %u, \"sm_mhz_mean\": %.1f, \"mem_mhz\": %u, \"power_mW_end\": %u}\n", e1 - e0, t_b - t_a, nl, (unsigned)NR, smc1, ns ? (double)ms_sum / ns : 0.0, mc1, pw);
            nvmlShutdown();
        }
    }
    std::vector<RefOut> ref(NR); unsigned long long inst[18];
    CK(cudaMemcpy(ref.data(), prm.out, NR * sizeof(RefOut), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(inst, prm.inst, sizeof inst, cudaMemcpyDeviceToHost));
    TICK("optix reference done");
    if (leaf_far) { std::vector<unsigned> lg((size_t)NR * 65); CK(cudaMemcpy(lg.data(), prm.islog, lg.size() * 4, cudaMemcpyDeviceToHost)); size_t bad = 0; for (unsigned i = 0; i < NR; ++i) bad += lg[(size_t)i * 65] != 0;
        printf("leaf-far: OptiX made intersection calls for %zu of %u rays\n", bad, NR); if (bad > NR / 1000 && !getenv("LEAF_KEEP")) { fprintf(stderr, "--leaf-far: too many rays still enter a leaf\n"); return 5; } }
    if (gas_patch_late) { patch_and_dump(); if (bad_patch) return 2; CK(cudaDeviceSynchronize()); printf("gas patched after the OptiX reference launch\n"); }
    if (dump_ref) { FILE *rf = fopen(dump_ref, "wb"); fwrite(ref.data(), sizeof(RefOut), NR, rf); fclose(rf); }
    if (poke_file) {   // after every OptiX launch (OptiX never traverses an edited tree), before the TTU launch
        if (ias || s2 || decoy || gas_patch) { fprintf(stderr, "--poke: plain GAS only (triangles or --aabb boxes)\n"); return 2; }
        std::vector<unsigned char> img(bs.outputSizeInBytes), after, back(bs.outputSizeInBytes); CK(cudaMemcpy(img.data(), (void *)gas, img.size(), cudaMemcpyDeviceToHost));
        const std::string ptext = read_file(poke_file); std::string rep, perr; std::vector<PokeWord> pw;
        if (!(poke_pad ? poke_plan_pad(ptext, img, after, rep, perr) : poke_window ? poke_plan_window(ptext, img, after, rep, perr) : poke_leaf ? poke_plan_leaf(ptext, img, after, rep, perr) : poke_plan(ptext, img, after, rep, perr, poke_cycle_ok)) || !poke_parse(ptext, pw, perr, &img)) { fprintf(stderr, "--poke refused: %s\n", perr.c_str()); return 3; }
        for (const PokeWord &w : pw) CK(cudaMemcpy((void *)(gas + w.off), &w.val, 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize()); CK(cudaMemcpy(back.data(), (void *)gas, back.size(), cudaMemcpyDeviceToHost));
        if (back != after) { fprintf(stderr, "--poke: the GAS read back differs from the checked edit\n"); return 3; }
        printf("%s; read back equal (%zu bytes)\n", rep.c_str(), back.size());
    }

    // ---- checks before anything is handed to ttu_one -----------------------------
    const unsigned long long A = inst[0];
    const unsigned ident[16] = {0, 1, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0};
    bool inst_ok = true; for (int k = 0; k < 16 && !ias; ++k) inst_ok &= (unsigned)inst[1 + k] == ident[k];   // --ias: the node A of a GAS only pipeline is not read
    const unsigned c3_34 = (unsigned)inst[17];
    if (decoy || s2) {
        bool ok2 = A2 != 0 && A2 != A && (s2 || ref2.hit == 1) && (A2 & 0x3f) == 0 && (root2 & 0x7f) == 0 && (unsigned)inst2[17] == 0x00011000u;
        for (int k = 0; k < 16; ++k) ok2 &= (unsigned)inst2[1 + k] == ident[k];
        { unsigned *dn1, n1[64], n2[64]; CK(cudaMalloc((void **)&dn1, 1024)); copy_node<<<1, 64>>>((const unsigned *)A, dn1, 64); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(n1, dn1, 256, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(n2, (void *)A2, 256, cudaMemcpyDeviceToHost));
          printf("NODE1 (main node, after the main launch):"); for (int k = 0; k < 64; ++k) printf("%s%08x", k % 8 ? " " : "\n  ", n1[k]); printf("\n");
          printf("node words differing between main and decoy copy:"); for (int k = 0; k < 64; ++k) if (n1[k] != n2[k]) printf(" %d", k); printf("\n"); }
        printf("decoy: A 0x%llx A2 (own copy) 0x%llx c3_34(2) 0x%x ok %d\n", A, A2, (unsigned)inst2[17], (int)ok2);
        if (!ok2) { fprintf(stderr, "decoy check failed, ttu_one not launched\n"); return 3; }
    }
    const bool c3_ok = sm75 || c3_34 == ((omm_level > 0 || omm_flag) ? 0x00011400u : 0x00011000u);   // --sm75: the SM75 store words come from code that reads no constant bank word (ias_words_sm75.py: no LDC among the 53 instructions), so c3_34 is recorded, not required   // the store words were computed for this value (Omm_2, 2026-12-06: a pipeline with allowOpacityMicromaps sends 0x11400 and needs the words made for it; Jack approved)
    unsigned long long off = 0; CK(cudaMemcpy(&off, (void *)(gas + 0x20), 8, cudaMemcpyDeviceToHost));
    const unsigned long long root = (unsigned long long)gas + off;
    const unsigned long long iroot = (unsigned long long)iasbuf + ias_off;
    const bool handle_ok = ias ? ((ih & ~0x3fULL) == (unsigned long long)iasbuf && (ih & 0x3f) == 0x4 && (iasbuf & 0x7f) == 0) : ((h & ~0x3fULL) == (unsigned long long)gas && (h & 0x3f) == 0xc && (gas & 0x7f) == 0);
    const bool align_ok = ias ? ((iroot & 0x7f) == 0 && ias_off != 0 && ias_off < ias_size) : ((A & 0x3f) == 0 && (root & 0x7f) == 0);
    std::vector<unsigned char> G;
    auto walk_path = [&](const std::string &path) -> long long {   // slot path from the root -> byte offset, -1 if invalid
        if (G.empty()) { G.resize(bs.outputSizeInBytes); CK(cudaMemcpy(G.data(), (void *)gas, G.size(), cudaMemcpyDeviceToHost)); }
        long long cur = (long long)off; std::istringstream ps(path == "root" ? std::string() : path); std::string tok;
        while (std::getline(ps, tok, ',')) {
            const int want = atoi(tok.c_str()); int rel; memcpy(&rel, &G[cur + 0x1c], 4); int k = 0; bool found = false;
            for (int sl = 0; sl < 12 && !found; ++sl) {
                const unsigned char *b = &G[cur + 0x20 + 8 * sl];
                if (b[4] == 0xff && b[5] == 0 && b[6] == 0 && b[7] == 0) continue;   // empty slot
                if (b[7] == 0) { if (sl == want) { cur += 0x80LL * (rel + k); found = true; } ++k; }
            }
            if (!found || cur < 0 || cur + 0x80 > (long long)G.size()) return -1;
        }
        return cur;
    };
    if (use_path) {   // walk the slot path in this process's GAS (format: see ttu/bench/BVH_5/gas.py)
        start_off = walk_path(start_path.empty() ? "root" : start_path);
        if (start_off < 0) { fprintf(stderr, "--start-path: not a path of internal children\n"); return 2; }
    }
    const bool start_ok = start_off < 0 || (start_off >= (long long)off && start_off + 0x80 <= (long long)bs.outputSizeInBytes);
    const unsigned long long start = start_off < 0 ? root : (unsigned long long)gas + (unsigned long long)start_off;
    std::vector<unsigned long long> ray_start(NR, start);   // --start-file: one slot path per ray
    size_t n_nonroot = 0;
    if (start_file) {
        std::istringstream sf(read_file(start_file)); std::string line; size_t k = 0; std::map<std::string, long long> memo;
        while (std::getline(sf, line) && k < NR) {
            auto it = memo.find(line); long long o = it != memo.end() ? it->second : (memo[line] = walk_path(line));
            if (o < 0) { fprintf(stderr, "--start-file: line %zu is not a path of internal children\n", k + 1); return 2; }
            ray_start[k++] = (unsigned long long)gas + (unsigned long long)o; n_nonroot += o != (long long)off;
        }
        if (k != NR) { fprintf(stderr, "--start-file: %zu lines for %u rays\n", k, NR); return 2; }
    }

    FILE *jf = fopen(argv[5], "w");
    fprintf(jf, "{\n \"scene\": \"%s\", \"geoms\": %u, \"tris\": [", scene.c_str(), ng);
    if (all.size() <= 64)
        for (size_t i = 0; i < all.size(); ++i) {
            const Tri &t = all[i];
            fprintf(jf, "%s[[%.9g,%.9g,%.9g],[%.9g,%.9g,%.9g],[%.9g,%.9g,%.9g]]", i ? "," : "",
                    t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z);
        }
    fprintf(jf, "], \"ntris\": %zu,\n \"ray_name\": \"%s\", \"ray\": [[%.9g,%.9g,%.9g],[%.9g,%.9g,%.9g]],\n", all.size(), argv[3],
            ray.o[0], ray.o[1], ray.o[2], ray.d[0], ray.d[1], ray.d[2]);
    fprintf(jf, " \"gas\": \"0x%llx\", \"gas_size\": %zu, \"handle\": \"0x%llx\", \"root_off\": \"0x%llx\", \"root\": \"0x%llx\",\n",
            (unsigned long long)gas, (size_t)bs.outputSizeInBytes, (unsigned long long)h, off, root);
    fprintf(jf, " \"imat\": \"%s\",\n", ias ? imat.c_str() : "none");
    fprintf(jf, " \"sm120\": %d,\n", sm120 ? 1 : 0);
    fprintf(jf, " \"sm75\": %d,\n", sm75 ? 1 : 0);
    fprintf(jf, " \"ias\": %d, \"ias_addr\": \"0x%llx\", \"ias_handle\": \"0x%llx\", \"ias_root_off\": \"0x%llx\", \"ias_size\": %zu,\n", ias ? 1 : 0, (unsigned long long)iasbuf, (unsigned long long)ih, ias_off, ias_size);
    fprintf(jf, " \"inst\": \"0x%llx\", \"inst_ok\": %s, \"c3_34\": \"0x%08x\", \"handle_ok\": %s, \"align_ok\": %s,\n", A,
            inst_ok ? "true" : "false", c3_34, handle_ok ? "true" : "false", align_ok ? "true" : "false");
    fprintf(jf, " \"optix_ms\": [");
    for (size_t k = 0; k < optix_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", optix_ms[k]);
    fprintf(jf, "],\n");
    if (oclk) {   // per timed launch: 4 values (ta, tb, tc, td) per launch index
        fprintf(jf, " \"optix_clk_stride\": 8, \"optix_nrep\": %d, \"optix_rot\": %d, \"optix_clk\": [", onrep, orot);
        for (size_t r = 0; r < oclk_runs.size(); ++r) { fprintf(jf, "%s[", r ? ",\n  " : ""); for (size_t k = 0; k < oclk_runs[r].size(); ++k) fprintf(jf, "%s%llu", k ? "," : "", oclk_runs[r][k]); fprintf(jf, "]"); }
        fprintf(jf, "],\n");
    }
    fprintf(jf, " \"start_file\": \"%s\", \"rays_not_from_root\": %zu,", start_file ? start_file : "", n_nonroot);
    fprintf(jf, " \"start_path\": \"%s\",", use_path ? (start_path.empty() ? "root" : start_path.c_str()) : "");
    fprintf(jf, " \"start_off\": \"0x%llx\", \"start\": \"0x%llx\", \"start_flags\": \"0x%x\", \"start_ok\": %s,\n",
            start_off < 0 ? off : (unsigned long long)start_off, start, start_flags, start_ok ? "true" : "false");
    const unsigned NJ = quick ? std::min(NR, 4096u) : NR;   // --quick: JSON lists only the first 4096 rays
    fprintf(jf, " \"lane_rays\": [");
    for (unsigned i = 0; i < NJ; ++i)
        fprintf(jf, "%s[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]", i ? "," : "", rays[i].o[0], rays[i].o[1], rays[i].o[2], rays[i].d[0], rays[i].d[1], rays[i].d[2]);
    fprintf(jf, "],\n");
    if (!scene2.empty()) fprintf(jf, " \"scene2\": \"%s\", \"ref2\": {\"hit\": %u, \"t\": \"%08x\", \"prim\": %u},\n", scene2.c_str(), ref2.hit, fbits(ref2.t), ref2.prim);
    fprintf(jf, " \"warps\": %d, \"flush_mb\": %g, \"fill\": \"%s\",\n \"ref\": [", warps, flush_mb, argv[4]);
    for (unsigned i = 0; i < NJ; ++i)
        fprintf(jf, "%s{\"hit\": %u, \"t\": \"0x%08x\", \"prim\": %u, \"u\": \"0x%08x\", \"v\": \"0x%08x\", \"front\": %u, \"gas_index\": %u}",
                i ? ", " : "", ref[i].hit, fbits(ref[i].t), ref[i].prim, fbits(ref[i].u), fbits(ref[i].v), ref[i].front, ref[i].gas_index);
    fprintf(jf, "]");
    if (aabb) {   // intersection program call log of the OptiX reference launch: per ray [count, primitive indices (first 64)]
        std::vector<unsigned> lg((size_t)NR * 65); CK(cudaMemcpy(lg.data(), prm.islog, lg.size() * 4, cudaMemcpyDeviceToHost));
        fprintf(jf, ",\n \"aabb\": 1, \"islog\": [");
        for (unsigned i = 0; i < NJ; ++i) { const unsigned c = lg[(size_t)i * 65]; fprintf(jf, "%s[%u", i ? "," : "", c); for (unsigned k = 0; k < c && k < 64; ++k) fprintf(jf, ",%u", lg[(size_t)i * 65 + 1 + k]); fprintf(jf, "]"); }
        fprintf(jf, "]");
    }
    printf("scene %s (%zu tris, %u inputs) gas 0x%llx size %zu root 0x%llx inst 0x%llx inst_ok %d c3_34 0x%x handle_ok %d align_ok %d\n",
           scene.c_str(), all.size(), ng, (unsigned long long)gas, (size_t)bs.outputSizeInBytes, root, A, inst_ok, c3_34, handle_ok, align_ok);
    printf("optix ref lane 0: hit %u t %g prim %u front %u gas_index %u\n", ref[0].hit, ref[0].t, ref[0].prim, ref[0].front, ref[0].gas_index);
    if (!inst_ok || !handle_ok || !align_ok || !c3_ok || !start_ok) {
        fprintf(jf, "\n}\n"); fclose(jf); fprintf(stderr, "check failed, ttu_one not launched\n"); return 3;
    }
    if (!run_ttu) { fprintf(jf, "\n}\n"); fclose(jf); return 0; }

    if (!sched.empty()) {   // ---- scheduler over the whole ray set (Memory_4a) ----
        auto init_regs = [&](unsigned *R, const Ray8 &y, unsigned long long st0) {   // same image as the chunk loop
            std::fill(R, R + N, 0u);
            R[12] = fbits(y.o[2]); R[13] = fbits(y.tmin); R[82] = fbits(y.o[0]); R[83] = fbits(y.o[1]);
            R[16] = fbits(y.d[2]); R[17] = fbits(y.tmax); R[14] = fbits(y.d[0]); R[15] = fbits(y.d[1]);
            R[52] = R[12]; R[53] = R[13]; R[56] = R[82]; R[57] = R[83];
            R[30] = R[16]; R[31] = R[17]; R[46] = R[14]; R[47] = R[15];
            R[34] = (unsigned)(A >> 6); R[35] = ((((unsigned)(A >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u;
            R[70] = (unsigned)(st0 >> 7); R[71] = ((unsigned)(st0 >> 32) >> 7) | start_flags;
            R[68] = words[0]; R[69] = words[1]; R[62] = words[2]; R[63] = words[3];
            R[60] = words[4]; R[61] = words[5]; R[58] = words[6]; R[59] = words[7];
            R[18] = sm_a; R[19] = sm_b;
        };
        auto pend = [](const unsigned *R) { return (R[56] | R[57] | R[58] | R[59] | R[60] | R[61] | R[70] | R[71]) != 0; };
        auto absf = [](unsigned u) { u &= 0x7fffffffu; float f; memcpy(&f, &u, 4); return f; };
        const unsigned LL = (unsigned)blocks * LANES;   // lanes per launch (--blocks G: G blocks, one per SM)
        auto sm_of = [&](unsigned lane) -> unsigned {     // the SM a block lands on (measured for Throughput_8);
            if (blocks == 1) return sm_a;                   // a wrong guess makes the lane exit, which the store check catches
            const unsigned b = lane / LANES; return SMOF(b);
        };
        cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1)); std::vector<float> launch_ms;
        unsigned *din, *dout, *sink; uint4 *fbuf = nullptr; const size_t fn = (size_t)(flush_mb * 1048576.0) / sizeof(uint4);
        CK(cudaMalloc((void **)&din, (size_t)LL * N * 4)); CK(cudaMalloc((void **)&dout, (size_t)LL * N * 4)); CK(cudaMalloc((void **)&sink, 4));
        if (fn) { CK(cudaMalloc((void **)&fbuf, fn * sizeof(uint4))); CK(cudaMemset(fbuf, 1, fn * sizeof(uint4))); }
        cudaError_t e = cudaSuccess;
        std::vector<unsigned> img((size_t)NR * N); std::vector<int> nq, done; std::vector<float> best_t; std::vector<unsigned> best_p;
        std::vector<double> lat; std::string rounds_json; int round = 0; long long launches = 0;
        for (int pass = 0; pass < passes && e == cudaSuccess; ++pass) {
            for (unsigned r = 0; r < NR; ++r) init_regs(&img[(size_t)r * N], rays[r], ray_start[r]);
            nq.assign(NR, 0); done.assign(NR, 0); best_t.assign(NR, -1.f); best_p.assign(NR, 0); lat.assign(NR, 0.0);
            std::vector<unsigned long long> key(NR, 0); rounds_json.clear(); launches = 0; launch_ms.clear();
            for (round = 0; round <= resume && e == cudaSuccess; ++round) {
                std::vector<long long> slots;   // ray per lane, -1 = masked
                if (round == 0 || sched == "inplace") {
                    for (unsigned c = 0; c * LL < NR; ++c) {
                        bool any = false; for (unsigned i = 0; i < LL && c * LL + i < NR; ++i) any |= !done[c * LL + i];
                        if (any) for (unsigned i = 0; i < LL; ++i) { const unsigned r = c * LL + i; slots.push_back(r >= NR || done[r] ? -1 : (long long)r); }
                    }
                } else {
                    std::vector<unsigned> act; for (unsigned r = 0; r < NR; ++r) if (!done[r]) act.push_back(r);
                    if (sched == "regroup") std::stable_sort(act.begin(), act.end(), [&](unsigned a, unsigned b) { return key[a] < key[b]; });
                    for (unsigned r : act) slots.push_back(r);
                    while (slots.size() % LL) slots.push_back(-1);
                }
                if (slots.empty()) break;
                double kpw = 0; int nw = 0; std::set<unsigned long long> allk;   // distinct resume nodes per warp (rounds >= 1)
                for (size_t w0 = 0; w0 < slots.size(); w0 += 32) {
                    std::set<unsigned long long> ks; for (size_t l = w0; l < w0 + 32; ++l) if (slots[l] >= 0) { ks.insert(key[slots[l]]); allk.insert(key[slots[l]]); }
                    if (!ks.empty()) { kpw += ks.size(); ++nw; }
                }
                char hb[192]; snprintf(hb, sizeof hb, "%s{\"round\": %d, \"nodes_per_warp\": %.2f, \"distinct_nodes\": %zu, \"launches\": [", round ? ", " : "", round, round ? kpw / nw : 1.0, round ? allk.size() : (size_t)1); rounds_json += hb;
                std::vector<unsigned> hin((size_t)LL * N), hout((size_t)LL * N);
                for (size_t L0 = 0; L0 < slots.size() && e == cudaSuccess; L0 += LL) {
                    int nact = 0;
                    for (unsigned i = 0; i < LL; ++i) {
                        const long long r = slots[L0 + i]; unsigned *R = &hin[(size_t)i * N];
                        if (r >= 0) { memcpy(R, &img[(size_t)r * N], N * 4); R[18] = R[19] = sm_of(i); ++nact; }
                        else { memcpy(R, &img[0], N * 4); R[18] = R[19] = 0xffffffffu; }   // masked: exits before TTUOPEN
                    }
                    CK(cudaMemcpy(din, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice));
                    std::fill(hout.begin(), hout.end(), 0x77777777u);
                    CK(cudaMemcpy(dout, hout.data(), hout.size() * 4, cudaMemcpyHostToDevice));
                    if (fn) { flush_read<<<NSM * 8, 256>>>(fbuf, fn, sink); CK(cudaGetLastError()); }
                    CK(cudaEventRecord(ev0));
                    ttu_one<<<blocks, LANES>>>(din, dout); ++launches;
                    CK(cudaEventRecord(ev1));
                    e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
                    { float ms = 0; if (e == cudaSuccess) CK(cudaEventElapsedTime(&ms, ev0, ev1)); launch_ms.push_back(ms); }
                    if (e != cudaSuccess) break;
                    CK(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost));
                    std::string wj;
                    for (int w = 0; w < warps * blocks; ++w) {
                        int l0 = -1; for (int l = 0; l < 32 && l0 < 0; ++l) if (slots[L0 + 32 * w + l] >= 0) l0 = l;
                        if (l0 < 0) continue;
                        const unsigned *O = &hout[(size_t)(32 * w + l0) * N];
                        const unsigned long long s0 = ((unsigned long long)O[85] << 32) | O[84], s1 = ((unsigned long long)O[87] << 32) | O[86];
                        char b[64]; snprintf(b, sizeof b, "%s[%llu,%llu]", wj.empty() ? "" : ",", s0, s1); wj += b;
                        for (int l = 0; l < 32; ++l) { const long long r = slots[L0 + 32 * w + l]; if (r >= 0) lat[r] += (double)(s1 - s0); }
                    }
                    char lb[96]; snprintf(lb, sizeof lb, "%s{\"active\": %d, \"ms\": %.6f, \"warp_clk\": [", L0 ? ", " : "", nact, launch_ms.back()); rounds_json += lb; rounds_json += (blocks == 1 ? wj : std::string()) + "]}";
                    for (unsigned i = 0; i < LL; ++i) {
                        const long long r = slots[L0 + i]; if (r < 0) continue;
                        const unsigned *O = &hout[(size_t)i * N]; unsigned *R = &img[(size_t)r * N];
                        if (O[12] == 0x77777777u && O[84] == 0x77777777u) { fprintf(stderr, "ray %lld: lane did not store\n", r); e = cudaErrorUnknown; break; }
                        ++nq[r];
                        if (O[3]) { const float t = absf(O[45]); if (best_t[r] < 0 || t < best_t[r]) { best_t[r] = t; best_p[r] = O[44] & 0x1fffffffu; } }
                        if (!pend(O)) { done[r] = 1; continue; }
                        key[r] = ((unsigned long long)(O[57] & 0xffu) << 32) | O[56];   // node the resume starts at (address >> 7)
                        R[17] = R[31] = fbits(best_t[r] >= 0.f ? best_t[r] : rays[r].tmax);
                        R[70] = O[56]; R[71] = O[57]; R[32] = O[58]; R[33] = O[59];
                        R[44] = O[60]; R[45] = O[61]; R[2] = O[70]; R[3] = O[71];
                    }
                }
                rounds_json += "]}";
            }
        }
        size_t ndone = 0; int maxq = 0; for (unsigned r = 0; r < NR; ++r) { ndone += done[r]; maxq = std::max(maxq, nq[r]); }
        double tot_ms = 0; for (float m : launch_ms) tot_ms += m;
        fprintf(jf, ",\n \"blocks\": %d, \"total_ms\": %.6f", blocks, tot_ms);
        fprintf(jf, ",\n \"sched\": \"%s\", \"passes\": %d, \"launches_total\": %lld, \"rounds_used\": %d, \"status\": \"%s\",\n \"rounds\": [%s],\n \"ray_queries\": [",
                sched.c_str(), passes, launches, round, cudaGetErrorString(e), rounds_json.c_str());
        for (unsigned r = 0; r < NR; ++r) fprintf(jf, "%s%d", r ? "," : "", done[r] ? nq[r] : -nq[r]);
        fprintf(jf, "],\n \"ray_lat\": [");
        for (unsigned r = 0; r < NR; ++r) fprintf(jf, "%s%.0f", r ? "," : "", lat[r]);
        fprintf(jf, "],\n \"ray_best\": [");
        for (unsigned r = 0; r < NR; ++r) fprintf(jf, "%s[\"0x%08x\", %u]", r ? "," : "", best_t[r] >= 0 ? fbits(best_t[r]) : 0xffffffffu, best_p[r]);
        fprintf(jf, "]\n}\n"); fclose(jf);
        printf("sched %s: %s, %d round(s), %lld launches (last pass), %zu of %u rays finished, max queries %d\n", sched.c_str(), cudaGetErrorString(e), round, launches, ndone, NR, maxq);
        return e == cudaSuccess && ndone == NR ? 0 : 1;
    }
    fprintf(jf, ",\n \"smem\": %d", smem);
    fprintf(jf, ",\n \"nchunks\": %u, \"passes\": %d, \"active\": %d, \"idle\": \"%s\"", nchunks, passes, active, idle.c_str());
    cudaError_t e_all = cudaSuccess;
    for (int pc = 0; pc < passes * (int)nchunks && e_all == cudaSuccess; ++pc) {
    const int pass = pc / (int)nchunks, chunk = pc % (int)nchunks;
    const Ray8 *crays = &rays[(size_t)chunk * CH];
    if (pc > 0) {   // next chunk file
        const std::string cn = std::string(argv[5]) + ".p" + std::to_string(pass) + "c" + std::to_string(chunk);
        jf = fopen(cn.c_str(), "w"); fprintf(jf, "{\"pass\": %d, \"chunk\": %d", pass, chunk);
    } else fprintf(jf, ",\n \"pass\": 0, \"chunk\": 0");
    // ---- register image for ttu_one: word r of a thread = register r --------------
    const size_t TOTAL = (size_t)blocks * LANES * outer;   // records (--outer: R per lane)
    std::vector<unsigned> in(TOTAL * N, 0), out(TOTAL * N, 0x77777777u);
    unsigned unk_vals[6] = {0, 0, 0, 0, 0, 0};
    if (random_fill) { std::mt19937 lane_rng(12345); for (int k = 0; k < 6; ++k) unk_vals[k] = (unsigned)lane_rng(); }
    for (size_t i = 0; i < TOTAL; ++i) {
        unsigned *R = &in[i * N];
        const Ray8 &y = blockrays ? crays[i] : crays[i % LANES];
        if (slim && i > 0) {   // slim: only record 0 carries the lane invariant words (broadcast loads); the others only their ray words and SM words
            R[8] = fbits(y.o[2]); R[9] = fbits(y.tmin); R[10] = fbits(y.d[0]); R[11] = fbits(y.d[1]); R[12] = fbits(y.d[2]); R[13] = fbits(y.tmax); R[14] = fbits(y.o[0]); R[15] = fbits(y.o[1]);
            R[18] = sm_a; R[19] = sm_b;
            if (!smset.empty()) { const size_t gid = i % ((size_t)blocks * LANES); const unsigned bb = (unsigned)(gid / LANES), sm = SMOF(bb); R[18] = R[19] = smset.count(sm) ? sm : 0xffffffffu; }
            if ((int)(i % 32) >= (wact.empty() ? active : wact[(i / 32 % warps) % wact.size()]) && idle == "mask") R[18] = R[19] = 0xffffffffu;
            continue;
        }
        R[12] = fbits(y.o[2]); R[13] = fbits(y.tmin); R[82] = fbits(y.o[0]); R[83] = fbits(y.o[1]);   // 0x40
        R[16] = fbits(y.d[2]); R[17] = fbits(y.tmax); R[14] = fbits(y.d[0]); R[15] = fbits(y.d[1]);   // 0x50
        R[52] = R[12]; R[53] = R[13]; R[56] = R[82]; R[57] = R[83];                                   // 0xC0
        R[30] = R[16]; R[31] = R[17]; R[46] = R[14]; R[47] = R[15];                                   // 0xD0
        R[54] = 0; R[55] = 0;                                                                          // 0x100 high
        R[34] = (unsigned)(A >> 6); R[35] = ((((unsigned)(A >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u;
        const unsigned long long st0 = ray_start[(size_t)chunk * LANES + i % LANES];
        R[70] = (unsigned)(st0 >> 7); R[71] = ((unsigned)(st0 >> 32) >> 7) | start_flags;           // 0x180 low (root by default)
        unsigned *unk[6] = {&R[32], &R[33], &R[2], &R[3], &R[44], &R[45]};                             // 0x180 high, 0x190
        for (int k = 0; k < 6; ++k) *unk[k] = unk_vals[k];   // same pattern in every lane
        R[68] = words[0]; R[69] = words[1]; R[62] = words[2]; R[63] = words[3];                        // 0
        R[60] = words[4]; R[61] = words[5]; R[58] = words[6]; R[59] = words[7];                        // 0x80
        R[90] = 0;   // (R37 & 0xC0000) for flags NONE: P0 true
        if (slim) {   // ray words to slots 8..15 (one 32 byte sector); the other slots stay lane invariant
            const unsigned tmp[8] = {R[12], R[13], R[14], R[15], R[16], R[17], R[82], R[83]};
            for (int k = 0; k < 8; ++k) R[8 + k] = tmp[k];
        }
        if (ias && !sm75) {   // register image of the IAS group (build_patch.py --ias): see the option text
            for (int k = 0; k < N; ++k) R[k] = 0;
            R[10] = fbits(y.o[0]); R[11] = fbits(y.o[1]); R[12] = fbits(y.o[2]); R[13] = fbits(y.tmin);   // 0x40
            R[14] = fbits(y.d[0]); R[15] = fbits(y.d[1]); R[16] = fbits(y.d[2]); R[17] = fbits(y.tmax);   // 0x50
            R[2] = words[0]; R[3] = words[1]; R[48] = words[2]; R[49] = words[3];                          // 0
            R[52] = words[4]; R[53] = words[5];                                                            // 0x80 (high pair = R48:R49 again)
            if (words[6] != words[2] || words[7] != words[3]) { fprintf(stderr, "--ias: words 6, 7 must equal words 2, 3 (R48:R49 serve stores 0 and 0x80)\n"); exit(2); }
            R[6] = (unsigned)iroot; R[7] = (unsigned)(iroot >> 32) + 0x10000000u;                          // 0x200 low pair; R24:R25 (its high pair), R90 stay 0
        }
        if (ias && sm75) {   // register image of the SM75 IAS group (build_patch.py --sm 75, F902). TTUST off, Rb, Rc: Rc pair = low 64 bits, Rb pair = high (F441).
            for (int k = 0; k < N; ++k) R[k] = 0;
            R[10] = fbits(y.o[0]); R[11] = fbits(y.o[1]); R[12] = fbits(y.o[2]); R[13] = fbits(y.tmin);   // 0x40: low R10:R11, high R12:R13
            R[14] = fbits(y.d[0]); R[15] = fbits(y.d[1]); R[16] = fbits(y.d[2]); R[17] = fbits(y.tmax);   // 0x50: low R14:R15, high R16:R17
            R[52] = words[0]; R[53] = words[1]; R[50] = words[2]; R[51] = words[3];                        // 0: low R52:R53, high R50:R51 (ias_words_sm75.py order)
            R[28] = words[4]; R[29] = words[5];                                                            // 0x80: low R28:R29, high R50:R51 again
            if (words[6] != words[2] || words[7] != words[3]) { fprintf(stderr, "--sm75: words 6, 7 must equal words 2, 3 (R50:R51 serve stores 0 and 0x80)\n"); exit(2); }
            R[2] = (unsigned)iroot; R[3] = (unsigned)(iroot >> 32) | 0x10000000u;                          // @P0 0x200: low R2:R3 = IAS root pointer (SM75 code: LOP3 OR 0x10000000); high R6:R7 = 0; R90 = 0 (P0 true)
        }
        if (sm120) {   // register image of the SM120 GAS group (build_patch.py --sm 120; registers read from the SM120 live OptiX code, notes/protocol.md SM120). Every pair by the store that reads it:
            for (int k = 0; k < N; ++k) R[k] = 0;
            R[24] = fbits(y.o[0]); R[25] = fbits(y.o[1]); R[56] = fbits(y.o[2]); R[57] = fbits(y.tmin);   // 0xC0 (low pair Rc = R24, high pair Rb = R56)
            R[32] = fbits(y.d[0]); R[33] = fbits(y.d[1]); R[30] = fbits(y.d[2]); R[31] = fbits(y.tmax);   // 0xD0 (Rc = R32, Rb = R30)
            R[34] = (unsigned)(A >> 6); R[35] = ((((unsigned)(A >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u;   // 0x100 and 0x200 low pair (Rc = R34); high pair R54:R55 = 0
            R[70] = (unsigned)(ray_start[(size_t)chunk * LANES + i % LANES] >> 7); R[71] = ((unsigned)(ray_start[(size_t)chunk * LANES + i % LANES] >> 32) >> 7) | start_flags;   // 0x180 low (Rc = R70); high R52:R53 and 0x190 (R38:R39, R66:R67) = unk fill below
            { const unsigned long long u6[6] = {unk_vals[0], unk_vals[1], unk_vals[2], unk_vals[3], unk_vals[4], unk_vals[5]}; R[52] = (unsigned)u6[0]; R[53] = (unsigned)u6[1]; R[38] = (unsigned)u6[2]; R[39] = (unsigned)u6[3]; R[66] = (unsigned)u6[4]; R[67] = (unsigned)u6[5]; }
            R[68] = words[0]; R[69] = words[1]; R[62] = words[2]; R[63] = words[3];                        // 0 (Rc = R68, Rb = R62)
            R[60] = words[4]; R[61] = words[5]; R[58] = words[6]; R[59] = words[7];                        // 0x80 (Rc = R60, Rb = R58)
            R[78] = fbits(y.o[0]); R[79] = fbits(y.o[1]); R[12] = fbits(y.o[2]); R[13] = fbits(y.tmin);   // 0x40 (Rc = R78, Rb = R12)
            R[14] = fbits(y.d[0]); R[15] = fbits(y.d[1]); R[6] = fbits(y.d[2]); R[7] = fbits(y.tmax);     // 0x50 (Rc = R14, Rb = R6); R90 = 0 (P0 true)
        }
        if (decoy) { R[36] = (unsigned)(A2 >> 6); R[37] = ((((unsigned)(A2 >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u; R[38] = (unsigned)(root2 >> 7); R[39] = ((unsigned)(root2 >> 32) >> 7) | start_flags; }
        if (s2 && SMOF((unsigned)((i % ((size_t)blocks * LANES)) / LANES)) == sm_b) { R[34] = (unsigned)(A2 >> 6); R[35] = ((((unsigned)(A2 >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u; R[70] = (unsigned)(root2 >> 7); R[71] = ((unsigned)(root2 >> 32) >> 7) | start_flags; }
        R[18] = sm_a; R[19] = sm_b;   // used only by --smfilter builds
        if (!smset.empty()) { const unsigned bb = (unsigned)((i % ((size_t)blocks * LANES)) / LANES), sm = SMOF(bb); R[18] = R[19] = smset.count(sm) ? sm : 0xffffffffu; }
        if ((int)(i % 32) >= (wact.empty() ? active : wact[(i / 32 % warps) % wact.size()])) {
            if (idle == "mask") R[18] = R[19] = 0xffffffffu;   // no SM has this id: the lane exits before TTUOPEN
            else if (idle == "tmax0") R[17] = R[31] = 0u;        // tmax 0 in 0x50 and 0xD0
            else if (idle == "tneg") R[17] = R[31] = fbits(-1.f); // tmax -1
            else { R[13] = R[53] = fbits(1.f); R[17] = R[31] = 0u; }   // empty: tmin 1 > tmax 0 (0x40 and 0xC0 high)
        }
    }
    TICK("input image built");
    unsigned char *tbuf = nullptr;
    if (thrash) {
        CK(cudaMalloc((void **)&tbuf, 4u << 20)); CK(cudaMemset(tbuf, 0, 4u << 20)); if ((((unsigned long long)tbuf) & 0xffffffffull) + (4u << 20) > 0x100000000ull) { fprintf(stderr, "--thrash buffer straddles a 4 GB boundary (build_patch --stream advances the low word only)\n"); return 4; }
        for (size_t i = 0; i < TOTAL; ++i) {
            const unsigned long long a = (thrash_near ? (unsigned long long)nearbuf : thrash_gas ? (unsigned long long)gas : (unsigned long long)tbuf) + (unsigned long long)thrash_lane * (i % 32);
            const unsigned long long a2 = (thrash_node && i % 32 == 31) ? (A & ~127ULL) : a;
            in[i * N + 26] = (unsigned)a2; in[i * N + 27] = (unsigned)(a2 >> 32);
        }
    }
    unsigned *sib_flags = nullptr; uint4 *sib_buf = nullptr; SibStat *sib_st = nullptr, *sib_st_d = nullptr; cudaStream_t ssib = nullptr;
    if (sib_sm >= 0) {
        CK(cudaMalloc((void **)&sib_flags, 4096)); CK(cudaMemset(sib_flags, 0, 4096));
        CK(cudaMalloc((void **)&sib_buf, (size_t)sib_kb * 1024)); CK(cudaMemset(sib_buf, 1, (size_t)sib_kb * 1024));
        CK(cudaHostAlloc((void **)&sib_st, sizeof(SibStat), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&sib_st_d, sib_st, 0));
        CK(cudaStreamCreateWithFlags(&ssib, cudaStreamNonBlocking));
        for (size_t i = 0; i < TOTAL; ++i) { in[i * N + 26] = (unsigned)(unsigned long long)sib_flags; in[i * N + 27] = (unsigned)((unsigned long long)sib_flags >> 32); }
        printf("sibling: target SM %d, thrash %d KB x %d passes, flags %p\n", sib_sm, sib_kb, sib_passes, (void *)sib_flags);
    }
    uint2 *dwlist = nullptr; if (!wlist.empty()) { CK(cudaMalloc((void **)&dwlist, wlist.size() * 8)); CK(cudaMemcpy(dwlist, wlist.data(), wlist.size() * 8, cudaMemcpyHostToDevice)); }
    unsigned *din, *dout, *sink; uint4 *fbuf = nullptr; size_t fn = (size_t)(flush_mb * 1048576.0) / sizeof(uint4);
    std::vector<unsigned> cin;   // --ray32: constants (record 0, words 0..95) then one 32 byte ray per record from word 128 (ray words = slots 8..15 of each record)
    if (ray32) { if (!slim || !outer || N > 128) { fprintf(stderr, "--ray32: needs --slim and --outer (build_patch --ray32)\n"); return 2; }
        cin.assign(128 + TOTAL * 8, 0); memcpy(cin.data(), in.data(), N * 4);
        for (size_t i = 0; i < TOTAL; ++i) memcpy(&cin[128 + i * 8], &in[i * N + 8], 32); }
    const std::vector<unsigned> &up = ray32 ? cin : in;
    CK(cudaMalloc((void **)&din, up.size() * 4)); CK(cudaMalloc((void **)&dout, out.size() * 4)); CK(cudaMalloc((void **)&sink, 4));
    CK(cudaMemcpy(din, up.data(), up.size() * 4, cudaMemcpyHostToDevice));
    if (fn) { CK(cudaMalloc((void **)&fbuf, fn * sizeof(uint4))); CK(cudaMemset(fbuf, 1, fn * sizeof(uint4))); }
    uint4 *tbig = nullptr; if (tlbpages) CK(cudaMalloc((void **)&tbig, tlbpages * (2u << 20)));

    // Each launch: one group per lane. Clock words R84:R85 (before TTUOPEN) and R86:R87
    // (after all results), global timer R22:R23 / R24:R25, SM id R20, if patched in.
    // A block ran if its lane 0 stored anything (the output is filled with 0x77777777 first).
    auto ran = [&](const std::vector<unsigned> &o, int b) { return slim ? o[(size_t)b * LANES * N + 3] != 0x77777777u : (o[(size_t)b * LANES * N + 84] != 0x77777777u || o[(size_t)b * LANES * N + 12] != 0x77777777u); };
    auto u64 = [](const unsigned *R, int r) { return ((unsigned long long)R[r + 1] << 32) | R[r]; };
    cudaError_t e = cudaSuccess;
    cudaEvent_t ev_a, ev_b; CK(cudaEventCreate(&ev_a)); CK(cudaEventCreate(&ev_b));
    unsigned long long *dwit = nullptr, wit[3] = {0, 0, 0}, wit_pre[3] = {0, 0, 0};
    if (clkwit_us > 0 || settle_ms > 0) {
        CK(cudaMalloc((void **)&dwit, 64));
        if (settle_ms > 0) { settle_k<<<NSM * 2, 32>>>((unsigned long long)settle_ms * 1000000ull); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
        if (clkwit_us > 0) { clkwit_k<<<1, 32>>>(dwit, (unsigned long long)clkwit_us * 1000ull); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(wit_pre, dwit, 24, cudaMemcpyDeviceToHost)); }
    }
    std::vector<unsigned> first;
    std::vector<int> ran_blocks;
    fprintf(jf, ",\n \"blocks\": %d, \"sms\": [%u, %u],\n \"launches\": [", blocks, sm_a, sm_b);
    bool same_all = true;
    // compute kernel on a second stream (TPC_1)
    cudaStream_t sc = nullptr, ss = nullptr; int *dstop = nullptr; unsigned long long *diters = nullptr, *dres = nullptr; uint4 *dcbuf = nullptr; std::thread wdog; std::atomic<bool> cdone(false); bool comp = !compute_opt.empty();
    double calone_s = 0; unsigned long long calone_it = 0; unsigned long long res_blocks[1024]; memset(res_blocks, 0, sizeof res_blocks);
    unsigned long long clat_s = 0, clat_n = 0;   // l2fp: summed load latency (SM cycles) and sample count of the stream, filled by csample
    auto csample = [&]() -> unsigned long long { if (!comp) return 0; unsigned long long a[2048]; CK(cudaMemcpyAsync(a, diters, 2048 * 8, cudaMemcpyDeviceToHost, ss)); CK(cudaStreamSynchronize(ss)); unsigned long long t = 0; clat_s = clat_n = 0; for (int q = 0; q < NSM; ++q) { t += a[q]; clat_s += a[1024 + q]; clat_n += a[1280 + q]; } return t; };
    auto now_s = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if (comp) {
        const size_t colon = compute_opt.find(':'); const std::string ctype = compute_opt.substr(0, colon); std::string cplace = compute_opt.substr(colon + 1);
        int lim_opt = 0, kb_opt = 0; { const size_t c2 = cplace.find(':'); if (c2 != std::string::npos) { std::string rest = cplace.substr(c2 + 1); cplace = cplace.substr(0, c2); lim_opt = atoi(rest.c_str()); const size_t c3 = rest.find(':'); if (c3 != std::string::npos) kb_opt = atoi(rest.c_str() + c3 + 1); } }   // TYPE:PLACE[:LIM[:KB]]
        const bool l2fp = ctype.rfind("l2fp", 0) == 0; const int fp_mb = l2fp ? atoi(ctype.c_str() + 4) : 0; const size_t pg_opt = (l2fp && ctype.find('p', 4) != std::string::npos) ? (size_t)atoi(ctype.c_str() + ctype.find('p', 4) + 1) : 0; const int tp = l2fp ? 14 : ctype == "alu" ? 0 : ctype == "l1" ? 1 : ctype == "mem" ? 2 : ctype == "l2" ? 3 : ctype == "smem" ? 4 : ctype == "l1w" ? 5 : ctype == "memcg" ? 6 : ctype == "memseq" ? 7 : ctype == "pgfew" ? 8 : ctype == "pgmany" ? 9 : ctype == "pgfar" ? 10 : ctype == "dramfew" ? 11 : ctype == "seqpg" ? 12 : ctype == "pgodd" ? 13 : ctype.rfind("pgstr", 0) == 0 ? 15 : -1; if (tp < 0 || (cplace != "all" && cplace != "odd" && cplace != "high" && cplace != "sib") || lim_opt < 0 || lim_opt > 4) { fprintf(stderr, "--compute alu|l1|mem|memcg|memseq|pgfew|pgmany|pgfar|pgodd|dramfew|seqpg|l2|smem|l1w:all|odd|high|sib[:LIM 1..4[:KB]]\n"); return 2; }
        unsigned wmask = (tp == 2 || tp == 6 || tp == 7 || tp >= 8) ? (unsigned)kb_opt : tp == 5 ? (unsigned)((kb_opt ? kb_opt : 32) * 64 - 1) : tp == 3 ? (unsigned)((kb_opt ? kb_opt : 32768) * 64 - 1) : 0;   // l1: KB per block window (default 32 KB = 2048 uint4); l2: KB window over the whole buffer (default 32 MB)
        if (tp == 5 && (wmask & (wmask + 1))) { fprintf(stderr, "l1 KB must be a power of two\n"); return 2; } if (tp == 3 && (wmask & (wmask + 1))) { fprintf(stderr, "l2 KB must be a power of two\n"); return 2; }
        CK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
        const size_t nbuf = tp == 15 ? ((size_t)1 << 26) + ((size_t)atoi(ctype.c_str() + 5) << 40) : tp == 14 ? (size_t)fp_mb * 65536 + (pg_opt << 40) : tp == 10 ? (size_t)1 << 30 : (size_t)1 << 26;   // tp 14: footprint in uint4 (MB * 2^20 / 16); the buffer below is then max(nbuf, 1 GB)   // 1 GB of uint4 (pgfar: 16 GB)
        CK(cudaMalloc((void **)&dstop, 4)); CK(cudaMemset(dstop, 0, 4)); CK(cudaMalloc((void **)&diters, 2048 * 8)); CK(cudaMemset(diters, 0, 2048 * 8)); CK(cudaMalloc((void **)&dres, 1024 * 8)); CK(cudaMemset(dres, 0, 1024 * 8));
        const size_t nalloc = (tp == 14 || tp == 15) ? (size_t)1 << 26 : nbuf; CK(cudaMalloc((void **)&dcbuf, nalloc * 16)); CK(cudaMemset(dcbuf, 1, nalloc * 16));
        const int parity = cplace == "odd" ? 1 : cplace == "high" ? 2 : cplace == "sib" ? 3 : -1, lim = lim_opt ? lim_opt : cplace != "all" ? 4 : 2, grid = NSM * lim * 40;
        auto setcarve = [&](const void *k) { if (ccarve >= 0) CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, ccarve)); if (csmem) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, csmem)); };   // --ccarve P (percent shared), --csmem BYTES per block (unused, shrinks the L1)
        setcarve((const void *)compute_k<0>); setcarve((const void *)compute_k<1>); setcarve((const void *)compute_k<2>); setcarve((const void *)compute_k<3>); setcarve((const void *)compute_k<4>); setcarve((const void *)compute_k<5>); setcarve((const void *)compute_k<6>); setcarve((const void *)compute_k<7>); setcarve((const void *)compute_k<8>); setcarve((const void *)compute_k<9>); setcarve((const void *)compute_k<10>); setcarve((const void *)compute_k<11>); setcarve((const void *)compute_k<12>); setcarve((const void *)compute_k<13>); setcarve((const void *)compute_k<14>);
        if (tp == 0) compute_k<0><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 1) compute_k<1><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 2) compute_k<2><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 3) compute_k<3><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 4) compute_k<4><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 6) compute_k<6><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 7) compute_k<7><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 8) compute_k<8><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 9) compute_k<9><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 10) compute_k<10><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 11) compute_k<11><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 12) compute_k<12><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 13) compute_k<13><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 14) compute_k<14><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else if (tp == 15) compute_k<15><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask); else compute_k<5><<<grid, 384, csmem, sc>>>(parity, lim, NSM / 2, dstop, diters, dres, dcbuf, nbuf, wmask);
        CK(cudaGetLastError());
        wdog = std::thread([&]() { for (int k = 0; k < 250 && !cdone; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(100)); int o = 1; cudaMemcpyAsync(dstop, &o, 4, cudaMemcpyHostToDevice, ss); });   // watchdog: stop the compute kernel after 25 s
        std::this_thread::sleep_for(std::chrono::milliseconds(400));   // blocks settle on their SMs
        CK(cudaMemcpy(res_blocks, dres, 1024 * 8, cudaMemcpyDeviceToHost));
        unsigned long long be = 0, bo = 0; for (int q = 0; q < NSM; ++q) (q & 1 ? bo : be) += res_blocks[q];
        unsigned long long blo = 0, bhi = 0; for (int q = 0; q < NSM; ++q) (q < NSM / 2 ? blo : bhi) += res_blocks[q];
        printf("compute %s: resident blocks on even SMs %llu, odd SMs %llu, SMs below %d: %llu, from %d: %llu\n", compute_opt.c_str(), be, bo, NSM / 2, blo, NSM / 2, bhi);
        { const unsigned long long a0 = csample(); const double t0 = now_s(); std::this_thread::sleep_for(std::chrono::milliseconds(300)); const unsigned long long a1 = csample(); calone_it = a1 - a0; calone_s = now_s() - t0; }   // compute alone, before any ttu_one launch
    }
    // --victim (TPC sharing study T4): launch the persistent plain block, let it run alone, then the ttu_one launches below, then 30 ms more alone
    cudaStream_t vs = nullptr, vc = nullptr; int *vstop = nullptr; unsigned long long *vsamp = nullptr; unsigned *vsm = nullptr; const unsigned VMAX = 200000;
    if (vic_sm >= 0) {
        if (comp || sib_sm >= 0) { fprintf(stderr, "--victim: not with --compute or --sibling\n"); return 2; }
        CK(cudaStreamCreateWithFlags(&vs, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&vc, cudaStreamNonBlocking));
        const size_t nbuf = vic_type == 2 ? (size_t)1 << 26 : 2048; uint4 *vbuf = nullptr; unsigned *vring = nullptr;
        CK(cudaMalloc((void **)&vbuf, nbuf * 16)); CK(cudaMemset(vbuf, 1, nbuf * 16)); CK(cudaMalloc((void **)&vring, 16384)); CK(cudaMalloc((void **)&vstop, 4)); CK(cudaMemset(vstop, 0, 4));
        std::vector<unsigned> ring(4096, 0); { std::vector<unsigned> ord(128); for (unsigned k = 0; k < 128; ++k) ord[k] = k; std::mt19937 g(7); std::shuffle(ord.begin() + 1, ord.end(), g); for (unsigned k = 0; k < 128; ++k) ring[ord[k] * 32] = ord[(k + 1) % 128] * 32; }   // 128 lines of 128 B, one random cycle
        CK(cudaMemcpy(vring, ring.data(), 16384, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void **)&vsamp, (size_t)VMAX * 40)); CK(cudaMemset(vsamp, 0, (size_t)VMAX * 40)); CK(cudaMalloc((void **)&vsm, 16)); CK(cudaMemset(vsm, 0, 16)); CK(cudaDeviceSynchronize());
        victim_k<<<NSM, vic_type == 0 ? 32 : vic_type == 1 ? 256 : 384, 0, vs>>>((unsigned)vic_sm, vic_type, vbuf, nbuf, vring, vstop, vsamp, VMAX, vsm); CK(cudaGetLastError());
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    for (int it = 0; it < repeat && e == cudaSuccess; ++it) {
        if (quick) { if (it == 0 || it == repeat - 1 || !noclear) CK(cudaMemset(dout, 0x77, out.size() * 4)); } else CK(cudaMemcpy(dout, out.data(), out.size() * 4, cudaMemcpyHostToDevice));
        if (fn) { flush_read<<<NSM * 8, 256>>>(fbuf, fn, sink); CK(cudaGetLastError()); }
        if (tlbpages) { tlb_touch<<<NSM, 256>>>(tbig, tlbpages, sink); CK(cudaGetLastError()); }
        if (tcarve >= 0 && it == 0) CK(cudaFuncSetAttribute(ttu_one, cudaFuncAttributePreferredSharedMemoryCarveout, tcarve));
        if (smem && it == 0) CK(cudaFuncSetAttribute(ttu_one, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        if (sib_mode == 10) { CK(cudaMemcpy((void *)gas, gasA.data(), gasA.size() * 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize()); }   // every launch starts from the original bytes
        if (sib_sm >= 0) {   // reset the flags, start the plain block on the target SM, wait until it is resident (it then spins on flag1), then launch the TTU warp
            CK(cudaMemset(sib_flags, 0, 4096)); CK(cudaDeviceSynchronize());
            memset((void *)sib_st, 0, sizeof(SibStat));
            if (sib_mode == 5) { /* q22 (h): no plain block; the second TTU block (build_patch --sibccctl, --sms A,B --blocks NSM) is the sibling */ }
            else if (sib_mode == 10) sib_write<<<NSM, 32, 0, ssib>>>((unsigned)sib_sm, dwlist, (unsigned)wlist.size(), (unsigned *)gas, sib_flags, sib_st_d);
            else if (sib_mode >= 8) sib_own<<<NSM, 128, 0, ssib>>>((unsigned)sib_sm, sib_mode, getenv("SIB_DNS") ? strtoull(getenv("SIB_DNS"), 0, 10) : 100000ull, sib_buf, (unsigned)((size_t)sib_kb * 1024 / sizeof(uint4)), sib_flags, sib_st_d);
            else if (sib_mode >= 6) sib_l1<<<NSM, 128, 0, ssib>>>((unsigned)sib_sm, sib_mode, getenv("SIB_DNS") ? strtoull(getenv("SIB_DNS"), 0, 10) : 100000ull, sib_buf, (unsigned)((size_t)sib_kb * 1024 / sizeof(uint4)), sib_flags, sib_st_d);
            else if (sib_mode) sib_fence<<<NSM, 384, 0, ssib>>>((unsigned)sib_sm, sib_mode, getenv("SIB_WAITNS") ? strtoull(getenv("SIB_WAITNS"), 0, 10) : 8000000ull, sib_flags, sib_st_d, getenv("SIB_SM2") ? atoi(getenv("SIB_SM2")) : -1);
            else sib_thrash<<<NSM * (getenv("SIB_GRIDX") ? atoi(getenv("SIB_GRIDX")) : 1), getenv("SIB_THREADS") ? atoi(getenv("SIB_THREADS")) : 384, 0, ssib>>>((unsigned)sib_sm, sib_buf, (unsigned)((size_t)sib_kb * 1024 / sizeof(uint4)), sib_passes, sib_flags, sib_st_d, sib_poll);
            CK(cudaGetLastError());
            if (sib_mode != 5) for (int w = 0; w < 100000 && !(sib_st->ready && (!getenv("SIB_SM2") || sib_st->ready2)); ++w) std::this_thread::sleep_for(std::chrono::microseconds(50));
            if (sib_mode != 5 && !(sib_st->ready && (!getenv("SIB_SM2") || sib_st->ready2))) { fprintf(stderr, "--sibling: no block landed on SM %d, ttu_one not launched\n", sib_sm); return 3; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));   // the other thrash blocks have left their SMs
        }
        if (refit_mode == "mid" && it == 1) refit_update();
        const unsigned long long c_before = csample(); const unsigned long long lat_b[2] = {clat_s, clat_n}; const double w_before = now_s();
        CK(cudaEventRecord(ev_a));
        ttu_one<<<blocks, LANES, smem>>>(din, dout);
        CK(cudaEventRecord(ev_b));
        e = cudaGetLastError();                     // launch errors (e.g. too many resources)
        if (e == cudaSuccess) e = comp || vic_sm >= 0 ? cudaEventSynchronize(ev_b) : cudaDeviceSynchronize();   // with the persistent compute kernel running, only wait for this launch
        if (e != cudaSuccess) break;
        const double w_after = now_s(); const unsigned long long c_after = csample();
        if (clkwit_us > 0) { clkwit_k<<<1, 32>>>(dwit, (unsigned long long)clkwit_us * 1000ull); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(wit, dwit, 24, cudaMemcpyDeviceToHost)); }
        if (probe_file) {
            const unsigned nsec = (unsigned)(bs.outputSizeInBytes / 32); static unsigned *dord = nullptr, *dlat = nullptr; static std::mt19937 prg(4242);
            if (!dord) { CK(cudaMalloc((void **)&dord, nsec * 4)); CK(cudaMalloc((void **)&dlat, nsec * 4)); }
            std::vector<unsigned> ord(nsec), lat(nsec); for (unsigned q = 0; q < nsec; ++q) ord[q] = q; std::shuffle(ord.begin(), ord.end(), prg);
            CK(cudaMemcpy(dord, ord.data(), nsec * 4, cudaMemcpyHostToDevice));
            FILE *pf = fopen(probe_file, it == 0 ? "wbx" : "ab"); if (!pf) { perror("probe file"); return 4; }
            for (int pp = 0; pp < 2; ++pp) {
                probe_k<<<1, 1>>>((const unsigned *)gas, dord, nsec, 0u, dlat); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(lat.data(), dlat, nsec * 4, cudaMemcpyDeviceToHost));
                fwrite(&nsec, 4, 1, pf); fwrite(&ord[0], 4, 1, pf); fwrite(lat.data(), 4, nsec, pf);
            }
            fclose(pf);
        }
        float launch_ms = 0; CK(cudaEventElapsedTime(&launch_ms, ev_a, ev_b));
        char cinfo[400] = ""; if (comp) snprintf(cinfo, sizeof cinfo, ", \"citers\": %llu, \"cwin_s\": %.6f, \"clat_cyc\": %llu, \"clat_n\": %llu", c_after - c_before, w_after - w_before, clat_s - lat_b[0], clat_n - lat_b[1]);
        { const size_t cl = strlen(cinfo); snprintf(cinfo + cl, sizeof cinfo - cl, ", \"t0\": %.6f, \"t1\": %.6f", w_before, w_after); }
        if (clkwit_us > 0) { const size_t cl = strlen(cinfo); snprintf(cinfo + cl, sizeof cinfo - cl, ", \"wit\": [%llu, %llu, %llu]%s", wit[0], wit[1], wit[2], "");
            if (it == 0) { const size_t c2 = strlen(cinfo); snprintf(cinfo + c2, sizeof cinfo - c2, ", \"wit_pre\": [%llu, %llu, %llu]", wit_pre[0], wit_pre[1], wit_pre[2]); } }   // Conc_1 clock sampling: CLOCK_MONOTONIC stamps of this launch
        if (quick && it < repeat - 1) { fprintf(jf, "%s{\"ms\": %.6f%s}", it ? ", " : "", launch_ms, cinfo); continue; }
        std::vector<unsigned> o(out.size());
        if (coal) {   // compact records (4 words per ray): copy only those, then expand in place, last record first (record i is written at N i >= 4 i, never over a compact record still to be read)
            CK(cudaMemcpy(o.data(), dout, TOTAL * 16, cudaMemcpyDeviceToHost));
            for (size_t i = TOTAL; i-- > 0;) {
                unsigned w[4]; memcpy(w, &o[i * 4], 16); unsigned *Q = &o[i * N];
                for (int k = 0; k < 14; ++k) Q[k] = 0x77777777u;
                Q[3] = w[0]; Q[44] = w[1]; Q[45] = w[2]; Q[84] = w[3];
            }
        } else
        CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
        if (slim && !coal) {   // 13 result words in slots 0..12 -> standard register slots (3, 32, 33, 44, 45, 56..61, 70, 71)
            static const int SO[14] = {3, 32, 33, 44, 45, 56, 57, 58, 59, 60, 61, 70, 71, 84};
            const int nso = loopk ? 14 : 13;
            for (size_t i = 0; i < TOTAL; ++i) {
                unsigned *Q = &o[i * N]; unsigned w[14]; memcpy(w, Q, nso * 4);
                unsigned wc[4] = {Q[16], Q[17], Q[18], Q[19]};
                for (int k = 0; k < 14; ++k) Q[k] = 0x77777777u;   // slots 14.. were never stored: still the fill
                if (lclock) { Q[88] = wc[0]; Q[89] = wc[1]; Q[92] = wc[2]; Q[93] = wc[3]; Q[16] = Q[17] = Q[18] = Q[19] = 0x77777777u; }
                if (lean) { Q[3] = w[0]; Q[44] = w[1]; Q[45] = w[2]; Q[84] = w[13]; }
                else for (int k = 0; k < nso; ++k) Q[SO[k]] = w[k];
            }
        }
        if (it == 0 && !quick) first = o;
        std::vector<int> rb;
        for (int b = 0; b < blocks; ++b) if (ran(o, b)) rb.push_back(b);
        if (it == 0 || quick) ran_blocks = rb;
        bool same = rb == ran_blocks;
        if (!quick) for (int b : rb)
            for (unsigned i = 0; i < LANES; ++i)
                for (int r : (sm75 ? std::vector<int>{2, 3, 6, 7, 24, 25, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53}   // --sm75: the IAS group's load destinations (0x310 high word = leaf address: same every launch)
                                   : std::vector<int>{2, 3, 30, 31, 32, 33, 34, 35, 44, 45, 56, 57, 58, 59, 60, 61, 62, 63, 68, 69, 70, 71}))
                    same &= o[((size_t)b * LANES + i) * N + r] == first[((size_t)b * LANES + i) * N + r];
        same_all &= same;
        bool lanes_eq = true;
        fprintf(jf, "%s{\"same_as_first\": %s, \"ran\": %zu, \"ms\": %.6f%s, \"per_block\": [", it ? ", " : "", same ? "true" : "false", rb.size(), launch_ms, cinfo);
        std::string wc0;
        for (size_t bi = 0; bi < rb.size(); ++bi) {
            const int b = rb[bi];
            const unsigned *B0 = &o[(size_t)b * LANES * N];
            fprintf(jf, "%s{\"block\": %d, \"sm\": %u, \"warp_clk\": [", bi ? ", " : "", b, B0[20]);
            std::string wc;
            for (int w = 0; w < warps; ++w) {
                const unsigned *L0 = &B0[(32 * w) * N];
                for (int l = 1; l < 32; ++l) {
                    const unsigned *Ll = &B0[(32 * w + l) * N];
                    lanes_eq &= Ll[84] == L0[84] && Ll[85] == L0[85] && Ll[86] == L0[86] && Ll[87] == L0[87];
                }
                unsigned long long cs = u64(L0, 84), ce = u64(L0, 86);
                if (lclock) {   // lanes of a warp leave the resume loop at different rounds: the warp's span is the earliest start to the latest end (64 bit)
                    cs = ~0ull; ce = 0;
                    for (int l = 0; l < 32; ++l) { const unsigned *Ll = &B0[(32 * w + l) * N]; const unsigned long long s0 = u64(Ll, 88), e0 = u64(Ll, 92); if (s0 < cs) cs = s0; if (e0 > ce) ce = e0; }
                }
                char buf[64]; snprintf(buf, sizeof buf, "%s[%llu,%llu]", w ? "," : "", cs, ce); wc += buf;
            }
            fprintf(jf, "%s], \"gt\": [", wc.c_str());
            for (int w = 0; w < warps; ++w) {
                const unsigned *L0 = &B0[(32 * w) * N];
                fprintf(jf, "%s[%llu,%llu]", w ? "," : "", u64(L0, sm75 ? 80 : 22), u64(L0, sm75 ? 82 : 24));   // --sm75: build_patch puts the global timer in R80, R82
            }
            fprintf(jf, "], \"res\": [");   // lane 0 of every warp: registers 3 (hit), 32, 33, 44 (prim), 45 (-t)
            for (int w = 0; w < warps; ++w) { const unsigned *L0 = &B0[(32 * w) * N];   // --sm75 (IAS group): 3 hit, 24 u (sign = face), 25 v, 40 prim | flags, 41 -t
                if (sm75) fprintf(jf, "%s[%u,%u,%u,%u,%u]", w ? "," : "", L0[3], L0[24], L0[25], L0[40], L0[41]); else fprintf(jf, "%s[%u,%u,%u,%u,%u]", w ? "," : "", L0[3], L0[32], L0[33], L0[44], L0[45]); }
            fprintf(jf, "]}");
            if (bi == 0) wc0 = wc;
        }
        fprintf(jf, "], \"warp_clk\": [%s], \"lanes_equal\": %s", wc0.c_str(), lanes_eq ? "true" : "false");
        if (sib_sm >= 0) fprintf(jf, ", \"sib\": {\"sm\": %u, \"sm2\": %u, \"timedout\": %u, \"thrash_ns\": %llu, \"t0\": %llu, \"t1\": %llu}", sib_st->sm, sib_st->sm2, sib_st->timedout, (unsigned long long)(sib_st->t1 - sib_st->t0), (unsigned long long)sib_st->t0, (unsigned long long)sib_st->t1);
        fprintf(jf, "}");
        if (leaf_far && it == repeat - 1) for (size_t i = 0; i < TOTAL; ++i) { const unsigned *R = &o[i * N]; ++lf_lanes; lf_ans += R[3] != 0; lf_pend += (R[56] | R[57] | R[58] | R[59] | R[60] | R[61] | R[70] | R[71]) != 0; }
        if (dump_r3 && it == repeat - 1) { FILE *df = fopen(dump_r3, "ab"); for (size_t i = 0; i < TOTAL; ++i) fwrite(&o[i * N + 3], 4, 1, df); fclose(df); }
        if (it == repeat - 1) out = std::move(o);
        if (vic_sm >= 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (vic_sm >= 0) {   // 30 ms alone, stop, write the samples to OUT.json.victim
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const int one = 1; CK(cudaMemcpyAsync(vstop, &one, 4, cudaMemcpyHostToDevice, vc)); CK(cudaStreamSynchronize(vs));
        unsigned info[4]; CK(cudaMemcpy(info, vsm, 16, cudaMemcpyDeviceToHost));
        std::vector<unsigned long long> sm_(5 * (size_t)info[2]); CK(cudaMemcpy(sm_.data(), vsamp, sm_.size() * 8, cudaMemcpyDeviceToHost));
        FILE *vf = fopen((std::string(argv[5]) + ".victim").c_str(), "wx"); if (!vf) { perror("victim file"); return 4; }
        fprintf(vf, "{\"sm\": %u, \"blocks\": %u, \"type\": %d, \"samples\": [", info[0], info[1], vic_type);
        for (unsigned s = 0; s < info[2]; ++s) fprintf(vf, "%s[%llu,%llu,%llu,%llu,%llu]", s ? "," : "", sm_[5 * s], sm_[5 * s + 1], sm_[5 * s + 2], sm_[5 * s + 3], sm_[5 * s + 4]);
        fprintf(vf, "]}\n"); fclose(vf);
        printf("victim: SM %u, %u samples\n", info[0], info[2]);
    }
    TICK("launches done");
    if (energy_s > 0 && e == cudaSuccess && !comp) {   // energy loop: same kernel, same inputs, no copies; synchronize every 20 launches (each launch is short: display watchdog)
        char bus[32]; CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0));
        nvmlDevice_t nd; unsigned long long e0 = 0, e1 = 0; unsigned smc0 = 0, smc1 = 0, mc1 = 0, pw = 0;
        if (nvmlInit_v2() != NVML_SUCCESS || nvmlDeviceGetHandleByPciBusId_v2(bus, &nd) != NVML_SUCCESS) { fprintf(stderr, "NVML init failed\n"); return 3; }
        CK(cudaDeviceSynchronize());
        if (nvmlDeviceGetTotalEnergyConsumption(nd, &e0) != NVML_SUCCESS) { fprintf(stderr, "NVML energy counter unavailable\n"); return 3; }
        const double t_a = now_s(); long long nl = 0; unsigned long long ms_sum = 0; int ns = 0;
        while (now_s() - t_a < energy_s) {
            for (int q = 0; q < 20; ++q) {
                if (fn) { flush_read<<<NSM * 8, 256>>>(fbuf, fn, sink); }
                ttu_one<<<blocks, LANES, smem>>>(din, dout); ++nl;
            }
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            if (nl % 400 == 0) { nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &smc1); ms_sum += smc1; ++ns; }
        }
        CK(cudaDeviceSynchronize()); const double t_b = now_s();
        nvmlDeviceGetTotalEnergyConsumption(nd, &e1); nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &smc1); nvmlDeviceGetClockInfo(nd, NVML_CLOCK_MEM, &mc1); nvmlDeviceGetPowerUsage(nd, &pw); (void)smc0;
        printf("ENERGY {\"mJ\": %llu, \"s\": %.6f, \"launches\": %lld, \"blocks\": %d, \"warps\": %d, \"flush_mb\": %g, \"sm_mhz_end\": %u, \"sm_mhz_mean\": %.1f, \"mem_mhz\": %u, \"power_mW_end\": %u}\n",
               e1 - e0, t_b - t_a, nl, blocks, warps, flush_mb, smc1, ns ? (double)ms_sum / ns : 0.0, mc1, pw);
        nvmlShutdown();
    }
    fprintf(jf, "]");
    if (comp) {   // stop the compute kernel; resident block counts per SM parity
        cdone = true; int one = 1; CK(cudaMemcpyAsync(dstop, &one, 4, cudaMemcpyHostToDevice, ss)); CK(cudaStreamSynchronize(ss)); CK(cudaStreamSynchronize(sc)); wdog.join();
        unsigned long long be = 0, bo = 0; for (int q = 0; q < NSM; ++q) (q & 1 ? bo : be) += res_blocks[q];
        fprintf(jf, ",\n \"compute_alone_iters\": %llu, \"compute_alone_s\": %.6f", calone_it, calone_s);
        fprintf(jf, ",\n \"compute\": \"%s\", \"compute_blocks_even\": %llu, \"compute_blocks_odd\": %llu", compute_opt.c_str(), be, bo);
        { unsigned long long blo2 = 0, bhi2 = 0; for (int q = 0; q < NSM; ++q) (q < NSM / 2 ? blo2 : bhi2) += res_blocks[q]; fprintf(jf, ",\n \"compute_blocks_low\": %llu, \"compute_blocks_high\": %llu", blo2, bhi2); }
    }
    if (dump_final && e == cudaSuccess) {   // per lane final words of the last launch: R3 R32 R33 R44 R45 R56..R61 R70 R71 R84 (15 u32)
        static const int DF[15] = {3, 32, 33, 44, 45, 56, 57, 58, 59, 60, 61, 70, 71, 84, 3};
        FILE *df = fopen(dump_final, "wb");
        for (size_t i = 0; i < TOTAL; ++i) for (int k = 0; k < 14; ++k) fwrite(&out[i * N + DF[k]], 4, 1, df);
        fclose(df);
    }
    // ---- resume: follow up queries per lane, built the way OptiX's traversal loop builds them ----
    // OptiX (fnaddr-0xd430) sets tmax = |R45| (best t), then loops to fnaddr-0x10000, which stores
    // 0x180 = {R56:R57, R58:R59} and 0x190 = {R60:R61, R70:R71} from the previous TTULD 0x3C0 / 0x3D0.
    // ---- Trav_sem: R full traversals of the same rays; every answer of every lane is logged raw. Next query built exactly as the resume block below builds it for custom primitives (tmax unchanged) ----
    if (cands > 0 && e == cudaSuccess) {
        if (blocks != 1 || warps != 1 || resume <= 0 || outer != 1 || slim || !sched.empty() || (commit != "none" && commit != "near" && commit.rfind("fix:", 0) != 0) || (aabb && commit != "none")) { fprintf(stderr, "--cands R: --resume K, one warp, one block; --commit none|near|fix:T (triangles)\n"); return 2; }
        std::vector<int> W = {3, 32, 33, 44, 45, 56, 57, 58, 59, 60, 61, 70, 71};
        if (!aabb) for (int k : {84, 85, 86, 87}) W.push_back(k);   // --clock build: session start and end clocks
        const float fix_t = commit.rfind("fix:", 0) == 0 ? (float)atof(commit.c_str() + 4) : -1.f;
        fprintf(jf, ",\n \"cand_stride\": %zu, \"commit\": \"%s\", \"cands\": [", W.size(), commit.c_str());
        for (int rr = 0; rr < cands && e == cudaSuccess; ++rr) {
            std::vector<unsigned> cur = in, o(out.size()), fill(out.size(), 0x77777777u);
            std::vector<int> done(LANES, 0); std::vector<std::vector<unsigned>> log(LANES);
            for (unsigned i = (unsigned)active; i < LANES; ++i) done[i] = 1;   // masked lanes (--active L, --smfilter build) never store
            for (int round = 0; round <= resume && e == cudaSuccess; ++round) {
                bool any = false; for (unsigned i = 0; i < LANES; ++i) any |= !done[i];
                if (!any) break;
                CK(cudaMemcpy(din, cur.data(), cur.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dout, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice));
                ttu_one<<<1, LANES>>>(din, dout);
                e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
                if (e != cudaSuccess) break;
                CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
                for (unsigned i = 0; i < LANES; ++i) {
                    unsigned *R = &cur[i * N]; const unsigned *Q = &o[i * N];
                    if (done[i]) continue;
                    for (int k : W) log[i].push_back(Q[k]);
                    done[i] = (Q[56] | Q[57] | Q[58] | Q[59] | Q[60] | Q[61] | Q[70] | Q[71]) == 0;
                    if (done[i]) { R[17] = R[31] = 0u; continue; }
                    if (!aabb && Q[3]) {   // triangle answer: t = |R45|; the commit policy sets the next query's tmax (0x50 and 0xD0)
                        float t, cur_tmax; const unsigned tb = Q[45] & 0x7fffffffu; memcpy(&t, &tb, 4); memcpy(&cur_tmax, &R[17], 4);
                        if (commit == "near" && t < cur_tmax) R[17] = R[31] = fbits(t);
                        if (fix_t > 0.f) R[17] = R[31] = fbits(fix_t);
                    }
                    R[70] = Q[56]; R[71] = Q[57]; R[32] = Q[58]; R[33] = Q[59]; R[44] = Q[60]; R[45] = Q[61]; R[2] = Q[70]; R[3] = Q[71];
                }
            }
            fprintf(jf, "%s{\"finished\": %d, \"lanes\": [", rr ? ",\n  " : "", (int)std::count(done.begin(), done.end(), 1));
            for (unsigned i = 0; i < LANES; ++i) { fprintf(jf, "%s[", i ? "," : ""); for (size_t k = 0; k < log[i].size(); ++k) fprintf(jf, "%s%u", k ? "," : "", log[i][k]); fprintf(jf, "]"); }
            fprintf(jf, "]}");
        }
        fprintf(jf, "], \"cands_status\": \"%s\"", cudaGetErrorString(e));
        printf("cands: %s, %d traversal(s)\n", cudaGetErrorString(e), cands);
    }
    // ---- resume on the SM75 IAS group (2026-12-14, Q1): rule read from the live SM75 OptiX code (IAS pipeline dump 0xa860 .. 0xaf90, loop branch back to 0xa5a0).
    // Answer of a session: hit R3 (0x320 high), t = |R41|, u = |R24|, v = R25, prim | kind R40, pending words R42..R53 (TTULD 0x380, 0x3C0, 0x3D0).
    // Another session iff R43 != 0, and on a no-triangle answer (R25 < 0) additionally f < 3, f + g < 3 and (R25 & 0xfe000000) != 0xe0000000 with f = R43[27:25], g = R43[29:28].
    // Next query: P0 false (R90 = 1), 0x100 = {R42:R43, R44:R45'} with R45' = R45, after a triangle answer (R25 >= 0) R2's top 4 bits (0x320 low) over R45; 0x180 = {R46:R47, R48:R49};
    // 0x190 = {R50:R51, R52:R53}; tmax = best t. Terminate-on-first-hit flag is 0 in our queries. Custom or instance answers (R40 > 0xbfffffff) are not covered: stop.
    if (resume > 0 && sm75 && ias && e == cudaSuccess && blocks == 1 && warps == 1) {
        std::vector<unsigned> cur = in, prev = out;
        std::vector<int> nq(LANES, 1), done(LANES, 0); std::vector<unsigned> bt(LANES, 0xffffffffu), bp(LANES, 0), bu(LANES, 0), bv(LANES, 0), bface(LANES, 0);
        bool unsupported = false;
        auto pend = [](const unsigned *Q) {
            if (!Q[43]) return false;
            if ((int)Q[25] >= 0) return true;
            const unsigned f = (Q[43] >> 25) & 7u, g = (Q[43] >> 28) & 3u;
            return f < 3u && f + g < 3u && (Q[25] & 0xfe000000u) != 0xe0000000u;
        };
        auto absf = [](unsigned u) { u &= 0x7fffffffu; float f; memcpy(&f, &u, 4); return f; };
        auto take = [&](unsigned i, const unsigned *Q) {
            if (!Q[3]) return;
            if (Q[40] > 0xbfffffffu) { unsupported = true; return; }
            if (bt[i] == 0xffffffffu || absf(Q[41]) < absf(bt[i])) { bt[i] = Q[41] & 0x7fffffffu; bp[i] = Q[40] & 0x1fffffffu; bu[i] = Q[24] & 0x7fffffffu; bv[i] = Q[25]; bface[i] = Q[24] >> 31; }
        };
        for (unsigned i = 0; i < LANES; ++i) { take(i, &prev[i * N]); done[i] = !pend(&prev[i * N]); }
        fprintf(jf, ",\n \"sm75_resume\": [");
        int round = 0;
        for (; round < resume && !unsupported; ++round) {
            bool any = false; for (unsigned i = 0; i < LANES; ++i) any |= !done[i];
            if (!any) break;
            for (unsigned i = 0; i < LANES; ++i) {
                unsigned *R = &cur[i * N]; const unsigned *Q = &prev[i * N];
                if (done[i]) { memcpy(R, &in[i * N], 4 * N); R[17] = 0u; continue; }   // finished lane: a fresh query with tmax 0 (answer ignored)
                R[2] = Q[42]; R[3] = Q[43]; R[6] = Q[44]; R[7] = (int)Q[25] >= 0 ? (Q[2] & 0xf0000000u) | (Q[45] & 0x0fffffffu) : Q[45];   // 0x100
                R[24] = Q[46]; R[25] = Q[47]; R[40] = Q[48]; R[41] = Q[49];                                                                 // 0x180
                R[26] = Q[50]; R[27] = Q[51]; R[46] = Q[52]; R[47] = Q[53];                                                                 // 0x190
                R[17] = bt[i] != 0xffffffffu ? bt[i] : in[i * N + 17];
                R[90] = 1;   // P0 false
            }
            CK(cudaMemcpy(din, cur.data(), cur.size() * 4, cudaMemcpyHostToDevice));
            std::vector<unsigned> fill(out.size(), 0x77777777u), o(out.size());
            CK(cudaMemcpy(dout, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice));
            ttu_one<<<1, LANES>>>(din, dout);
            e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
            if (e != cudaSuccess) break;
            CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
            fprintf(jf, "%s{\"round\": %d, \"lanes\": [", round ? ", " : "", round + 1);
            int active = 0, still = 0;
            for (unsigned i = 0; i < LANES; ++i) {
                const unsigned *Q = &o[i * N];
                if (done[i]) { fprintf(jf, "%snull", i ? "," : ""); continue; }
                if (Q[12] == 0x77777777u && Q[84] == 0x77777777u) { fprintf(stderr, "lane %u did not store\n", i); e = cudaErrorUnknown; }
                ++active; ++nq[i]; take(i, Q); done[i] = !pend(Q); still += !done[i];
                fprintf(jf, "%s[%u,%u,%u,%u,%u,%u,%u]", i ? "," : "", Q[3], Q[24], Q[25], Q[40], Q[41], Q[43], Q[2]);
            }
            fprintf(jf, "], \"active\": %d, \"still_pending\": %d}", active, still);
            prev = o;
            if (e != cudaSuccess) break;
        }
        fprintf(jf, "],\n \"sm75_status\": \"%s\", \"sm75_unsupported\": %d, \"sm75_rounds\": %d,\n \"sm75_queries\": [", cudaGetErrorString(e), unsupported ? 1 : 0, round);
        for (unsigned i = 0; i < LANES; ++i) fprintf(jf, "%s%d", i ? "," : "", done[i] ? nq[i] : -nq[i]);
        fprintf(jf, "],\n \"sm75_best\": [");
        for (unsigned i = 0; i < LANES; ++i) fprintf(jf, "%s[%u,%u,%u,%u,%u]", i ? "," : "", bt[i], bp[i], bu[i], bv[i], bface[i]);
        fprintf(jf, "]");
        size_t ndone = 0; int maxq = 0; for (unsigned i = 0; i < LANES; ++i) { ndone += done[i]; maxq = std::max(maxq, nq[i]); }
        printf("sm75 resume: %s, %d round(s), %zu of %u lanes finished, max queries per lane %d%s\n", cudaGetErrorString(e), round, ndone, LANES, maxq, unsupported ? " UNSUPPORTED answer kind" : "");
    }
    if (resume > 0 && !sm75 && !cands && e == cudaSuccess && blocks == 1) {
        auto pend = [](const unsigned *R) { return (R[56] | R[57] | R[58] | R[59] | R[60] | R[61] | R[70] | R[71]) != 0; };
        auto absf = [](unsigned u) { u &= 0x7fffffffu; float f; memcpy(&f, &u, 4); return f; };
        std::vector<unsigned> cur = in, prev = out;
        std::vector<int> nq(LANES, 1), done(LANES, 0), npend0(LANES, 0);
        std::vector<float> best_t(LANES, -1.f); std::vector<unsigned> best_p(LANES, 0); std::vector<unsigned long long> best_leaf(LANES, 0);
        std::vector<std::vector<long long>> cand_rec(LANES), cand_prim(LANES);   // --aabb: per lane, per candidate answer: record index in the GAS record table and the primitive index stored there
        std::vector<unsigned char> GB; unsigned rec_off = 0;
        if (aabb) { GB.resize(bs.outputSizeInBytes); CK(cudaMemcpy(GB.data(), (void *)gas, GB.size(), cudaMemcpyDeviceToHost)); memcpy(&rec_off, &GB[0xa0], 4); }
        auto take = [&](unsigned i, const unsigned *R) {
            if (aabb) {   // a custom primitive candidate: tag 0x50 in the top seven bits of R33, R3 = 1, R45:R44 times 8 = address of the 8 byte record (word 0: primitive index, word 1: SBT index) [F444 follow up, R1]
                if (R[3] && (R[33] >> 25) == 0x50) {
                    const long long off = (long long)((((unsigned long long)R[45] << 32) | R[44]) * 8) - (long long)gas - (long long)rec_off;
                    const long long idx = off >> 3; unsigned pr = 0xffffffffu;
                    if (off >= 0 && (off & 7) == 0 && rec_off + 8 * idx + 8 <= GB.size()) memcpy(&pr, &GB[rec_off + 8 * idx], 4);
                    cand_rec[i].push_back(off); cand_prim[i].push_back(pr);
                }
                return;
            }
            if (R[3]) { const float t = absf(R[45]); if (best_t[i] < 0 || t < best_t[i]) { best_t[i] = t; best_p[i] = R[44] & 0x1fffffffu; best_leaf[i] = ((unsigned long long)R[31] << 32) | R[30]; } }
        };
        auto npairs = [](const unsigned *R) { return (int)((R[56] | R[57]) != 0) + ((R[58] | R[59]) != 0) + ((R[60] | R[61]) != 0) + ((R[70] | R[71]) != 0); };
        for (unsigned i = 0; i < LANES; ++i) { take(i, &prev[i * N]); done[i] = !pend(&prev[i * N]); npend0[i] = npairs(&prev[i * N]); }
        fprintf(jf, ",\n \"resume_rounds\": [");
        int round = 0;
        for (; round < resume; ++round) {
            bool any = false; for (unsigned i = 0; i < LANES; ++i) any |= !done[i];
            if (!any) break;
            for (unsigned i = 0; i < LANES; ++i) {
                unsigned *R = &cur[i * N]; const unsigned *Pv = &prev[i * N];
                if (done[i]) { R[17] = R[31] = 0u; continue; }          // finished lane: tmax 0, no work
                const float tmax = best_t[i] >= 0.f ? best_t[i] : crays[i % LANES].tmax;
                R[17] = R[31] = fbits(tmax);
                R[70] = Pv[56]; R[71] = Pv[57]; R[32] = Pv[58]; R[33] = Pv[59];       // 0x180
                R[44] = Pv[60]; R[45] = Pv[61]; R[2] = Pv[70]; R[3] = Pv[71];         // 0x190
            }
            CK(cudaMemcpy(din, cur.data(), cur.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dout, out.data(), out.size() * 4, cudaMemcpyHostToDevice));
            std::vector<unsigned> fill(out.size(), 0x77777777u);
            CK(cudaMemcpy(dout, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice));
            if (fn) { flush_read<<<NSM * 8, 256>>>(fbuf, fn, sink); CK(cudaGetLastError()); }
            ttu_one<<<1, LANES>>>(din, dout);
            e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
            if (e != cudaSuccess) break;
            std::vector<unsigned> o(out.size());
            CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
            int active = 0, still = 0;
            fprintf(jf, "%s{\"round\": %d, \"warp_clk\": [", round ? ", " : "", round + 1);
            for (int w = 0; w < warps; ++w) {
                const unsigned *L0 = &o[(32 * w) * N];
                fprintf(jf, "%s[%llu,%llu]", w ? "," : "", ((unsigned long long)L0[85] << 32) | L0[84], ((unsigned long long)L0[87] << 32) | L0[86]);
            }
            for (unsigned i = 0; i < LANES; ++i) {
                if (done[i]) continue;
                ++active; ++nq[i]; take(i, &o[i * N]);
                done[i] = !pend(&o[i * N]); still += !done[i];
            }
            { const unsigned *Q = &o[0];   // lane 0's returned words after this query (Traversal_2b)
              fprintf(jf, "], \"lane0\": {\"hit\": %u, \"t\": \"0x%08x\", \"prim\": %u, \"w3c0\": [\"%08x\",\"%08x\",\"%08x\",\"%08x\"], \"w3d0\": [\"%08x\",\"%08x\",\"%08x\",\"%08x\"], \"in180\": [\"%08x\",\"%08x\",\"%08x\",\"%08x\"], \"in190\": [\"%08x\",\"%08x\",\"%08x\",\"%08x\"]}",
                      Q[3], Q[45], Q[44] & 0x1fffffffu, Q[58], Q[59], Q[56], Q[57], Q[70], Q[71], Q[60], Q[61],
                      cur[70], cur[71], cur[32], cur[33], cur[44], cur[45], cur[2], cur[3]); }
            fprintf(jf, ", \"active\": %d, \"still_pending\": %d}", active, still);
            prev = o;
        }
        fprintf(jf, "],\n \"resume_status\": \"%s\", \"resume_rounds_used\": %d,\n \"lane_queries\": [", cudaGetErrorString(e), round);
        for (unsigned i = 0; i < LANES; ++i) fprintf(jf, "%s%d", i ? "," : "", done[i] ? nq[i] : -nq[i]);
        fprintf(jf, "],\n \"lane_pending_pairs_first\": [");
        for (unsigned i = 0; i < LANES; ++i) fprintf(jf, "%s%d", i ? "," : "", npend0[i]);
        fprintf(jf, "],\n \"lane_best\": [");
        for (unsigned i = 0; i < LANES; ++i) fprintf(jf, "%s[\"0x%08x\", %u]", i ? "," : "", best_t[i] >= 0 ? fbits(best_t[i]) : 0xffffffffu, best_p[i]);
        fprintf(jf, "],\n \"lane_leaf_off\": [");   // TTULD 0x310 high of the best hit: leaf block (low 48 bits) minus GAS base, slot bits dropped
        for (unsigned i = 0; i < LANES; ++i) fprintf(jf, "%s%lld", i ? "," : "", best_t[i] >= 0 ? (long long)((best_leaf[i] & 0xffffffffffffULL) - (unsigned long long)gas) : -1LL);
        fprintf(jf, "]");
        if (aabb) {
            fprintf(jf, ",\n \"rec_off\": %u, \"cand_prim\": [", rec_off);
            for (unsigned i = 0; i < LANES; ++i) { fprintf(jf, "%s[", i ? "," : ""); for (size_t k = 0; k < cand_prim[i].size(); ++k) fprintf(jf, "%s%lld", k ? "," : "", cand_prim[i][k]); fprintf(jf, "]"); }
            fprintf(jf, "],\n \"cand_rec_off\": [");
            for (unsigned i = 0; i < LANES; ++i) { fprintf(jf, "%s[", i ? "," : ""); for (size_t k = 0; k < cand_rec[i].size(); ++k) fprintf(jf, "%s%lld", k ? "," : "", cand_rec[i][k]); fprintf(jf, "]"); }
            fprintf(jf, "]");
        }
        int maxq = 0; size_t ndone = 0; for (unsigned i = 0; i < LANES; ++i) { maxq = std::max(maxq, nq[i]); ndone += done[i]; }
        printf("resume: %s, %d round(s), %zu of %u lanes finished, max queries per lane %d\n", cudaGetErrorString(e), round, ndone, LANES, maxq);
    }
    TICK("final dump done");
    printf("ttu_one: %s (%d launch(es) x %d block(s) x %d warp(s), %zu block(s) ran, flush %g MB, results same every launch: %d)\n",
           cudaGetErrorString(e), repeat, blocks, warps, ran_blocks.size(), flush_mb, same_all);
    const int b0 = ran_blocks.empty() ? 0 : ran_blocks[0];
    fprintf(jf, ",\n \"ttu_status\": \"%s\",\n \"in\": [", cudaGetErrorString(e));
    const unsigned keep = LANES < 32 ? LANES : 32;   // first warp of the first block that ran
    for (unsigned i = 0; i < keep; ++i) {
        fprintf(jf, "%s[", i ? ", " : "");
        for (unsigned k = 0; k < N; ++k) fprintf(jf, "%s%u", k ? "," : "", in[((size_t)b0 * LANES + i) * N + k]);
        fprintf(jf, "]");
    }
    fprintf(jf, "],\n \"out\": [");
    for (unsigned i = 0; i < keep; ++i) {
        fprintf(jf, "%s[", i ? ", " : "");
        for (unsigned k = 0; k < N; ++k) fprintf(jf, "%s%u", k ? "," : "", out[((size_t)b0 * LANES + i) * N + k]);
        fprintf(jf, "]");
    }
    // lane 0 of every warp of every block that ran, last launch
    fprintf(jf, "],\n \"warp_out\": [");
    { bool firstw = true;
      for (int b : ran_blocks)
        for (int w = 0; w < warps; ++w) {
            fprintf(jf, "%s[", firstw ? "" : ", "); firstw = false;
            for (unsigned k = 0; k < N; ++k) fprintf(jf, "%s%u", k ? "," : "", out[((size_t)b * LANES + 32 * w) * N + k]);
            fprintf(jf, "]");
        } }
    fprintf(jf, "]");
    if (leaf_far) { fprintf(jf, ",\n \"lf\": {\"lanes\": %llu, \"answers\": %llu, \"pending\": %llu}", lf_lanes, lf_ans, lf_pend); lf_lanes = lf_ans = lf_pend = 0; }
    fprintf(jf, "\n}\n"); fclose(jf);
    CK(cudaFree(din)); CK(cudaFree(dout)); CK(cudaFree(sink)); if (fbuf) CK(cudaFree(fbuf)); if (tbuf) CK(cudaFree(tbuf));
    e_all = e;
    }
    return e_all == cudaSuccess ? 0 : 1;   // pipeline and GAS stay alive until here
}
