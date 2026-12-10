// FatLeaf_1 host: radius search with cluster leaves in the rehosted kernel (build_fat.py patches ttu_one). Pieces (OptiX build, lane image, inject gate) follow ttu/rehost/rtnn_host.cu.
//   fat_host PTX WORDS OUT.json --mode real|inject [options]
// N data points (uniform or file) sorted by 3D Morton code (--nosort: input order); cluster c = sorted points [cK, cK+K); one custom primitive per cluster, box = bounds of its points grown by r.
// Reference: an exact CPU grid search with the kernel's float expression; every query's neighbor set must equal it. OptiX is used only to build the GAS and, with a launch of ZERO rays, to read the
// identity instance node address. The patched kernel runs only through ttu/rehost/rtnn_run.py.
#include <cfloat>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include "rtnn_params.h"

#define N 96
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) { fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)

// the template the builder patches: the same source as rtnn_host's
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
static unsigned fbits(float x) { unsigned u; memcpy(&u, &x, 4); return u; }
static float bitsf(unsigned u) { float f; memcpy(&f, &u, 4); return f; }

static void lane_image(unsigned *R, const float4 q, unsigned long long A, unsigned long long st0, unsigned start_flags, const unsigned *words)
{
    R[12] = fbits(q.z); R[13] = 0; R[82] = fbits(q.x); R[83] = fbits(q.y);
    R[16] = fbits(1.f); R[17] = fbits(1e-16f); R[14] = 0; R[15] = 0;
    R[52] = R[12]; R[53] = R[13]; R[56] = R[82]; R[57] = R[83]; R[30] = R[16]; R[31] = R[17]; R[46] = R[14]; R[47] = R[15];
    R[54] = 0; R[55] = 0; R[34] = (unsigned)(A >> 6); R[35] = ((((unsigned)(A >> 32) >> 6) | 0x402800u) & 0x1ffffffu) | 0x2000000u;
    R[70] = (unsigned)(st0 >> 7); R[71] = ((unsigned)(st0 >> 32) >> 7) | start_flags;
    R[68] = words[0]; R[69] = words[1]; R[62] = words[2]; R[63] = words[3]; R[60] = words[4]; R[61] = words[5]; R[58] = words[6]; R[59] = words[7];
}

template <class T> static T *dalloc_lo32(size_t n)
{
    for (int tries = 0; tries < 8; ++tries) {
        T *p; CK(cudaMalloc((void **)&p, n * sizeof(T)));
        if ((((unsigned long long)p) & 0xffffffffull) + n * sizeof(T) + 4096 < 0x100000000ull) return p;
    }
    fprintf(stderr, "no allocation inside one 4 GB window\n"); exit(2);
}

static unsigned long long spread3(unsigned long long v) { v &= 0x1fffff; v = (v | v << 32) & 0x1f00000000ffffULL; v = (v | v << 16) & 0x1f0000ff0000ffULL; v = (v | v << 8) & (0x100f00f0ull << 32 | 0x0f00f00full); v = (v | v << 4) & (0x10c30c30ull << 32 | 0xc30c30c3ull); v = (v | v << 2) & (0x12492492ull << 32 | 0x49249249ull); return v; }

static float d2of(const float4 &p, const float4 &q) { const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; return fmaf(dz, dz, fmaf(dy, dy, dx * dx)); }

// exact neighbor lists (original point ids, sorted) by a grid with cells not smaller than r
static std::vector<std::vector<unsigned>> reference(const std::vector<float4> &P, const std::vector<float4> &Q, float r, float r2)
{
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (const auto &p : P) { const float v[3] = {p.x, p.y, p.z}; for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); } }
    long long G[3]; double cs[3];
    for (int a = 0; a < 3; ++a) { const double ext = std::max((double)hi[a] - lo[a], 1e-9); G[a] = std::max(1LL, std::min(2048LL, (long long)std::floor(ext / r))); cs[a] = ext / G[a]; }
    auto ci = [&](double v, int a) { long long c = (long long)std::floor((v - lo[a]) / cs[a]); return std::min(G[a] - 1, std::max(0LL, c)); };
    std::vector<std::pair<unsigned long long, unsigned>> K(P.size());
    for (size_t i = 0; i < P.size(); ++i) K[i] = {(unsigned long long)((ci(P[i].x, 0) * G[1] + ci(P[i].y, 1)) * G[2] + ci(P[i].z, 2)), (unsigned)i};
    std::sort(K.begin(), K.end());
    std::vector<float4> S(P.size()); for (size_t i = 0; i < P.size(); ++i) S[i] = P[K[i].second];
    std::vector<std::vector<unsigned>> out(Q.size());
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency()); std::vector<std::thread> th;
    const double w = (double)r * 1.001;
    for (unsigned t = 0; t < nt; ++t) th.emplace_back([&, t]() {
        for (size_t qi = t; qi < Q.size(); qi += nt) {
            const float4 q = Q[qi];
            for (long long x = ci(q.x - w, 0); x <= ci(q.x + w, 0); ++x) for (long long y = ci(q.y - w, 1); y <= ci(q.y + w, 1); ++y) {
                const unsigned long long k0 = (unsigned long long)((x * G[1] + y) * G[2] + ci(q.z - w, 2)), k1 = (unsigned long long)((x * G[1] + y) * G[2] + ci(q.z + w, 2));
                for (auto it = std::lower_bound(K.begin(), K.end(), std::make_pair(k0, 0u)); it != K.end() && it->first <= k1; ++it)
                    if (d2of(S[it - K.begin()], q) <= r2) out[qi].push_back(it->second);
            }
            std::sort(out[qi].begin(), out[qi].end());
        }
    });
    for (auto &t : th) t.join();
    return out;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: fat_host PTX WORDS OUT.json [options]\n"); return 2; }
    std::string mode = "real"; size_t npts = 4096; int warps = 1, blocks = 1, repeat = 1, K = 1, inject_rounds = 1; unsigned seed = 7, cap = 64; float r = 0.08f;
    bool nosort = false, quad = false, table = false, stats = false, trace = false, miss = false, poison = false, stats_only = false;
    const char *load_pts = nullptr, *load_q = nullptr, *gas_file = nullptr, *ref_file = nullptr; double sustain_s = 0;
    for (int a = 4; a < argc; ++a) {
        const std::string o = argv[a]; const bool has = a + 1 < argc;
        if (o == "--mode" && has) mode = argv[++a];
        else if (o == "--pts" && has) npts = strtoull(argv[++a], 0, 10);
        else if (o == "--r" && has) r = (float)atof(argv[++a]);
        else if (o == "--seed" && has) seed = (unsigned)atoi(argv[++a]);
        else if (o == "--warps" && has) warps = atoi(argv[++a]);
        else if (o == "--blocks" && has) blocks = atoi(argv[++a]);
        else if (o == "--repeat" && has) repeat = atoi(argv[++a]);
        else if (o == "--k" && has) K = atoi(argv[++a]);
        else if (o == "--cap" && has) cap = (unsigned)atoi(argv[++a]);
        else if (o == "--inject-rounds" && has) inject_rounds = atoi(argv[++a]);
        else if (o == "--load-pts" && has) load_pts = argv[++a];
        else if (o == "--load-q" && has) load_q = argv[++a];
        else if (o == "--dump-gas" && has) gas_file = argv[++a];
        else if (o == "--ref" && has) ref_file = argv[++a];
        else if (o == "--sustain" && has) sustain_s = atof(argv[++a]);
        else if (o == "--nosort") nosort = true;
        else if (o == "--quad") quad = true;
        else if (o == "--table") table = true;
        else if (o == "--stats") stats = true;
        else if (o == "--trace") trace = true;
        else if (o == "--miss") miss = true;
        else if (o == "--poison") poison = true;
        else if (o == "--stats-only") stats_only = true;
        else { fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    (void)stats_only;
    if (warps < 1 || warps > 16 || blocks < 1 || blocks > 4096 || repeat < 1 || repeat > 100 || npts < 1 || K < 1 || K > 64 || (K & (K - 1)) || (mode != "real" && mode != "inject") || (poison && (!trace || mode != "real")) || (trace && (size_t)32 * warps * blocks > 4096)) { fprintf(stderr, "bad option value\n"); return 2; }
    const unsigned LANES = 32u * warps, TOTAL = LANES * blocks, OW = cap + (quad ? 8 : 4);
    unsigned words[8]; { std::istringstream ws(read_file(argv[2])); for (auto &w : words) ws >> std::hex >> w; }
    CK(cudaFree(0));
    std::mt19937 rng(seed); std::uniform_real_distribution<float> U(0.f, 1.f);
    std::vector<float4> P(load_pts ? 0 : npts), Q(TOTAL);
    for (auto &p : P) p = make_float4(U(rng), U(rng), U(rng), 0.f);
    for (auto &q : Q) q = make_float4(U(rng), U(rng), U(rng), 0.f);
    auto load3 = [](const char *f, std::vector<float4> &v) { FILE *pf = fopen(f, "r"); if (!pf) { fprintf(stderr, "cannot read %s\n", f); exit(2); } v.clear(); float x, y, z; int k; while ((k = fscanf(pf, "%f,%f,%f", &x, &y, &z)) == 3) v.push_back(make_float4(x, y, z, 0.f)); fclose(pf); if (k != EOF || v.empty()) { fprintf(stderr, "%s: bad line\n", f); exit(2); } };
    if (load_pts) { load3(load_pts, P); npts = P.size(); }
    if (load_q) { std::vector<float4> L; load3(load_q, L); if (L.size() < TOTAL) { fprintf(stderr, "--load-q: %zu queries, need %u\n", L.size(), TOTAL); return 2; } Q.assign(L.begin(), L.begin() + TOTAL); }
    if (miss) for (auto &q : Q) q.x += 2.f;
    const float r2 = r * r;
    // ---- Morton clusters ----
    std::vector<unsigned> order(npts); for (size_t i = 0; i < npts; ++i) order[i] = (unsigned)i;
    if (!nosort) {
        float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (const auto &p : P) { const float v[3] = {p.x, p.y, p.z}; for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); } }
        const double ext = std::max({(double)hi[0] - lo[0], (double)hi[1] - lo[1], (double)hi[2] - lo[2], 1e-9});
        std::vector<std::pair<unsigned long long, unsigned>> key(npts);
        for (size_t i = 0; i < npts; ++i) { auto g = [&](float v, int a) { return (unsigned long long)(((double)v - lo[a]) / ext * 2097151.0); }; key[i] = {spread3(g(P[i].x, 0)) | spread3(g(P[i].y, 1)) << 1 | spread3(g(P[i].z, 2)) << 2, (unsigned)i}; }
        std::sort(key.begin(), key.end());
        for (size_t i = 0; i < npts; ++i) order[i] = key[i].second;
    }
    const size_t nc = (npts + K - 1) / K;
    std::vector<float> bb(nc * 6);
    for (size_t c = 0; c < nc; ++c) {
        float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (size_t i = c * K; i < std::min(npts, (c + 1) * K); ++i) { const float4 &p = P[order[i]]; const float v[3] = {p.x, p.y, p.z}; for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], v[a]); hi[a] = std::max(hi[a], v[a]); } }
        for (int a = 0; a < 3; ++a) { bb[c * 6 + a] = lo[a] - r; bb[c * 6 + 3 + a] = hi[a] + r; }
    }
    // ---- OptiX GAS and pipeline ----
    OptixDeviceContextOptions co{}; OptixDeviceContext ctx; OX(optixInit()); OX(optixDeviceContextCreate(0, &co, &ctx));
    CUdeviceptr dbb; CK(cudaMalloc((void **)&dbb, bb.size() * 4)); CK(cudaMemcpy((void *)dbb, bb.data(), bb.size() * 4, cudaMemcpyHostToDevice));
    unsigned gflags = OPTIX_GEOMETRY_FLAG_NONE; OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers = &dbb; bi.customPrimitiveArray.numPrimitives = (unsigned)nc; bi.customPrimitiveArray.strideInBytes = 24; bi.customPrimitiveArray.flags = &gflags; bi.customPrimitiveArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_NONE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
    CUdeviceptr tmp, gas; CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes));
    { std::vector<CUdeviceptr> held; for (int tries = 0; tries < 16; ++tries) { CK(cudaMalloc((void **)&gas, bs.outputSizeInBytes)); if (((unsigned long long)gas & 0xffffffffull) + bs.outputSizeInBytes + 4096 < 0x100000000ull) break; held.push_back(gas); }
      for (auto h_ : held) cudaFree((void *)h_); }
    OptixTraversableHandle h; OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0)); CK(cudaDeviceSynchronize()); CK(cudaFree((void *)tmp)); CK(cudaFree((void *)dbb));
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
    RParams prm{}; prm.n = 0; prm.handle = h; CK(cudaMalloc((void **)&prm.inst, 18 * 8)); CK(cudaMemset(prm.inst, 0, 18 * 8));
    CUdeviceptr dprm; CK(cudaMalloc((void **)&dprm, sizeof prm)); CK(cudaMemcpy((void *)dprm, &prm, sizeof prm, cudaMemcpyHostToDevice));
    OX(optixLaunch(pipe, 0, dprm, sizeof prm, &sbt, 1, 1, 1)); CK(cudaDeviceSynchronize());   // n = 0: no ray is traced
    unsigned long long inst[18]; CK(cudaMemcpy(inst, prm.inst, sizeof inst, cudaMemcpyDeviceToHost));
    const unsigned long long A = inst[0]; const unsigned ident[16] = {0, 1, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0};
    bool inst_ok = true; for (int k = 0; k < 16; ++k) inst_ok &= (unsigned)inst[1 + k] == ident[k];
    const unsigned c3_34 = (unsigned)inst[17];
    unsigned long long off = 0; CK(cudaMemcpy(&off, (void *)(gas + 0x20), 8, cudaMemcpyDeviceToHost)); const unsigned long long root = (unsigned long long)gas + off;
    const bool handle_ok = (h & ~0x3fULL) == (unsigned long long)gas && (h & 0x3f) == 0xc && (gas & 0x7f) == 0, align_ok = (A & 0x3f) == 0 && (root & 0x7f) == 0;
    unsigned rec_off = 0; CK(cudaMemcpy(&rec_off, (void *)(gas + 0xa0), 4, cudaMemcpyDeviceToHost));
    const size_t gsz = bs.outputSizeInBytes;
    if (!inst_ok || c3_34 != 0x00011000u || !handle_ok || !align_ok) { fprintf(stderr, "check failed (inst %d c3 %#x handle %d align %d), ttu_one not launched\n", inst_ok, c3_34, handle_ok, align_ok); return 3; }
    if (((unsigned long long)gas & 0xffffffffull) + gsz >= 0x100000000ull) { fprintf(stderr, "the GAS straddles a 4 GB boundary\n"); return 2; }
    if (gas_file) { std::vector<char> gb(gsz); CK(cudaMemcpy(gb.data(), (void *)gas, gsz, cudaMemcpyDeviceToHost)); FILE *old_ = fopen(gas_file, "rb"); if (old_) { const int c_ = fgetc(old_); fclose(old_); if (c_ != EOF) { fprintf(stderr, "%s holds data: not overwritten\n", gas_file); return 2; } }   // rtnn_run.py creates it empty
        FILE *gf = fopen(gas_file, "wb"); if (!gf) { fprintf(stderr, "cannot create %s\n", gas_file); return 2; } fwrite(gb.data(), 1, gsz, gf); fclose(gf); }
    printf("fat: %zu points K %d -> %zu clusters, r %g, %u queries, gas %zu bytes, rec_off 0x%x\n", npts, K, nc, r, TOTAL, gsz, rec_off);
    // ---- reference ----
    std::vector<std::vector<unsigned>> ref;
    if (mode == "real") {
        FILE *rf = ref_file ? fopen(ref_file, "rb") : nullptr;
        if (rf) {
            unsigned long long hd[3]; if (fread(hd, 8, 3, rf) != 3 || hd[0] != npts || hd[1] != TOTAL || hd[2] != fbits(r)) { fprintf(stderr, "reference file is for another input\n"); return 2; }
            ref.resize(TOTAL); for (auto &v : ref) { unsigned n; if (fread(&n, 4, 1, rf) != 1) return 2; v.resize(n); if (n && fread(v.data(), 4, n, rf) != n) return 2; } fclose(rf);
        } else {
            ref = reference(P, Q, r, r2);
            if (ref_file) { const std::string t = std::string(ref_file) + ".tmp" + std::to_string(getpid()); FILE *wf = fopen(t.c_str(), "wbx"); if (!wf) return 2; const unsigned long long hd[3] = {npts, TOTAL, fbits(r)}; fwrite(hd, 8, 3, wf); for (auto &v : ref) { const unsigned n = (unsigned)v.size(); fwrite(&n, 4, 1, wf); fwrite(v.data(), 4, n, wf); } fclose(wf); if (link(t.c_str(), ref_file)) perror("ref link"); unlink(t.c_str()); }
        }
    }
    // ---- records, point table ----
    unsigned *dr = nullptr; if (mode == "inject") dr = dalloc_lo32<unsigned>((size_t)TOTAL * 256);
    static const unsigned CNTS[7] = {1, 2, 3, 8, 17, 31, 63}; std::vector<std::vector<unsigned>> fake_run(TOTAL), fake_run2(TOTAL); std::vector<unsigned> cnt1(TOTAL, 0), cnt2(TOTAL, 0);
    if (mode == "inject") { std::vector<unsigned> rv((size_t)TOTAL * 256, 0); std::mt19937 r2g(seed + 99);
        for (unsigned i = 0; i < TOTAL; ++i) { cnt1[i] = CNTS[i % 7]; cnt2[i] = CNTS[(i / 7 + 3) % 7];
            for (unsigned j = 0; j < cnt1[i]; ++j) { const unsigned c = (unsigned)(r2g() % nc); fake_run[i].push_back(c); rv[(size_t)i * 256 + 2 * j] = c; }
            for (unsigned j = 0; j < cnt2[i]; ++j) { const unsigned c = (unsigned)(r2g() % nc); fake_run2[i].push_back(c); rv[(size_t)i * 256 + 128 + 2 * j] = c; } }
        CK(cudaMemcpy(dr, rv.data(), rv.size() * 4, cudaMemcpyHostToDevice)); }
    const size_t nrec = mode == "inject" ? (size_t)TOTAL * 128 : nc;
    const unsigned long long recbase = mode == "inject" ? (unsigned long long)dr : (unsigned long long)gas + rec_off;
    std::vector<unsigned> recs(nrec * 2); CK(cudaMemcpy(recs.data(), (void *)recbase, nrec * 8, cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < nrec; ++j) if (recs[2 * j] >= nc) { fprintf(stderr, "record %zu names primitive %u of %zu\n", j, recs[2 * j], nc); return 2; }
    const size_t rows = (table ? nc : nrec) * K + 3;
    std::vector<float4> T(rows, make_float4(1e30f, 1e30f, 1e30f, bitsf(0xffffffffu)));
    for (size_t j = 0; j < (table ? nc : nrec); ++j) {
        const size_t c = table ? j : recs[2 * j];
        for (int m_ = 0; m_ < K && c * K + m_ < npts; ++m_) { const unsigned id = order[c * K + m_]; T[j * K + m_] = make_float4(P[id].x, P[id].y, P[id].z, bitsf(id)); }
    }
    float4 *dT = dalloc_lo32<float4>(rows); CK(cudaMemcpy(dT, T.data(), rows * 16, cudaMemcpyHostToDevice));
    const size_t table_bytes = rows * 16;
    if ((recbase & 0xffffffffull) + nrec * 8 >= 0x100000000ull || ((unsigned long long)dT & 15)) { fprintf(stderr, "record or point table unsuitable\n"); return 2; }
    const unsigned r6 = table ? (unsigned)(unsigned long long)dT : (unsigned)((unsigned long long)dT) - 2u * (unsigned)K * (unsigned)recbase, r7 = (unsigned)((unsigned long long)dT >> 32);
    std::vector<unsigned>().swap(recs); std::vector<float4>().swap(T); std::vector<float>().swap(bb);
    // ---- register image ----
    const size_t ONW = (size_t)TOTAL * OW, TRW = trace ? (size_t)TOTAL * 2048 : 0;
    unsigned *dout = dalloc_lo32<unsigned>(ONW + TRW), *din; CK(cudaMalloc((void **)&din, ((size_t)N + (size_t)TOTAL * 12) * 4));
    std::vector<unsigned> cin((size_t)N + (size_t)TOTAL * 12, 0);
    for (unsigned i = 0; i < TOTAL; ++i) {
        unsigned R[N] = {0};
        lane_image(R, Q[i], A, root, 0x2484000u, words);
        R[6] = r6; R[7] = r7; R[8] = fbits(r2); R[90] = 0;
        if (mode == "inject") { const unsigned long long ra = (unsigned long long)(dr + 256 * i) >> 3, rb = (unsigned long long)(dr + 256 * i + 128) >> 3; R[33] = 0xa0000000u | cnt1[i]; R[3] = 1; R[44] = (unsigned)ra; R[45] = (unsigned)(ra >> 32);
            R[59] = 0xa0000000u | cnt2[i]; R[60] = (unsigned)rb; R[61] = (unsigned)(rb >> 32); }
        if (i == 0) for (int k = 0; k < N; ++k) cin[k] = R[k];
        static const int PL[10] = {12, 82, 83, 3, 33, 44, 45, 59, 60, 61};
        for (int s = 0; s < 10; ++s) cin[(size_t)N + (size_t)i * 12 + s] = R[PL[s]];
        if (trace) { const unsigned long long ta = (unsigned long long)dout + ONW * 4 + (unsigned long long)i * 8192; cin[(size_t)N + (size_t)i * 12 + 10] = (unsigned)ta; cin[(size_t)N + (size_t)i * 12 + 11] = (unsigned)(ta >> 32); }
        bool per[N] = {false}; for (int k : PL) per[k] = true; per[52] = per[56] = per[57] = true;
        for (int k = 0; k < N; ++k) if (!per[k] && R[k] != cin[k]) { fprintf(stderr, "word %d differs between lanes\n", k); return 2; }
        if (R[52] != R[12] || R[56] != R[82] || R[57] != R[83]) { fprintf(stderr, "origin copies differ\n"); return 2; }
    }
    CK(cudaMemcpy(din, cin.data(), cin.size() * 4, cudaMemcpyHostToDevice));
    if ((((unsigned long long)dout) & 0xffffffffull) + (ONW + TRW) * 4 >= 0x100000000ull) { fprintf(stderr, "out buffer straddles a 4 GB boundary\n"); return 2; }

    std::vector<unsigned> outv(ONW + TRW), fill(ONW + TRW, 0x77777777u);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<float> ttu_ms; cudaError_t e = cudaSuccess;
    auto launch = [&](bool timed) {
        CK(cudaMemcpy(dout, fill.data(), (ONW + TRW) * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0)); ttu_one<<<blocks, LANES>>>(din, dout); CK(cudaEventRecord(e1)); e = cudaGetLastError(); if (e == cudaSuccess) e = cudaEventSynchronize(e1);
        if (e == cudaSuccess && timed) { float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ttu_ms.push_back(ms); }
        if (e == cudaSuccess) CK(cudaMemcpy(outv.data(), dout, (ONW + TRW) * 4, cudaMemcpyDeviceToHost));
        return e == cudaSuccess;
    };
    // ---- checks of one launch ----
    struct Res { size_t bad = 0, unfinished = 0, capped = 0; double ses = 0, cand = 0, nb = 0; unsigned ses_max = 0, nb_max = 0, cand_max = 0; long long first_bad = -1; };
    auto check = [&]() {
        Res R_;
        for (unsigned i = 0; i < TOTAL; ++i) {
            const unsigned *O = &outv[(size_t)i * OW];
            const unsigned cnt = O[0], ses = stats ? O[1] & 1023u : O[1], cand = stats ? O[1] >> 10 : 0, left = O[2];
            std::vector<unsigned> exp;
            if (mode == "inject") {
                auto add = [&](const std::vector<unsigned> &run) { for (unsigned c : run) for (int m_ = 0; m_ < K && (size_t)c * K + m_ < npts; ++m_) { const unsigned id = order[(size_t)c * K + m_]; if (d2of(P[id], Q[i]) <= r2) exp.push_back(id); } };
                add(fake_run[i]); for (int rr = 1; rr < inject_rounds; ++rr) add(fake_run2[i]);
                if (ses != (unsigned)inject_rounds) ++R_.unfinished;
                if (stats) { const unsigned want = (cnt1[i] + (inject_rounds - 1) * cnt2[i]) * K; if (cand != want) { ++R_.bad; if (R_.first_bad < 0) R_.first_bad = i; } }
            } else { exp = ref[i]; if (left == 0) ++R_.unfinished; }
            bool ok = cnt == exp.size();
            const size_t n = std::min<size_t>(exp.size(), cap);
            if (ok) {
                std::vector<unsigned> got(O + 3, O + 3 + n);
                if (mode == "inject") ok = std::equal(got.begin(), got.end(), exp.begin());   // order of the runs
                else if (exp.size() <= cap) { std::sort(got.begin(), got.end()); ok = got == exp; }
                else { ++R_.capped; ok = false; }
            }
            if (!ok) { ++R_.bad; if (R_.first_bad < 0) { R_.first_bad = i; printf("bad lane %u: count %u want %zu, ids %u %u %u\n", i, cnt, exp.size(), O[3], O[4], O[5]); } }
            R_.ses += ses; R_.cand += cand; R_.nb += cnt; R_.ses_max = std::max(R_.ses_max, ses); R_.nb_max = std::max(R_.nb_max, cnt); R_.cand_max = std::max(R_.cand_max, cand);
        }
        R_.ses /= TOTAL; R_.cand /= TOTAL; R_.nb /= TOTAL;
        return R_;
    };
    FILE *jf = fopen(argv[3], "w");
    fprintf(jf, "{\n \"mode\": \"%s\", \"pts\": %zu, \"r\": %.9g, \"seed\": %u, \"queries\": %u, \"K\": %d, \"quad\": %d, \"table\": %d, \"stats\": %d, \"trace\": %d, \"miss\": %d, \"nosort\": %d, \"cap\": %u,\n \"clusters\": %zu, \"gas_size\": %zu, \"table_bytes\": %zu",
            mode.c_str(), npts, r, seed, TOTAL, K, quad, table, stats, trace, miss, nosort, cap, nc, gsz, table_bytes);
    Res res; bool pbad = false;
    if (poison) {
        // The records (8 bytes per primitive at gas + rec_off) are overwritten; nodes are not touched. First traversal of this tree is with poisoned records; then intact; then another pattern.
        std::vector<unsigned char> g0(gsz), g1(gsz), orig_recs(nc * 8);
        CK(cudaMemcpy(g0.data(), (void *)gas, gsz, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(orig_recs.data(), (void *)(gas + rec_off), nc * 8, cudaMemcpyDeviceToHost));
        const unsigned long long pats[5] = {(0xdeadbeefull << 32 | 0xdeadbeefull), 0, ~0ull, 0, 0};   // phases: DEADBEEF, intact, all ones, zeros, intact
        const char *names[5] = {"deadbeef", "intact", "allones", "zeros", "intact_again"};
        std::vector<unsigned> base; size_t gas_outside = 0, recs_not_written = 0;
        fprintf(jf, ", \"poison_phases\": [");
        for (int ph = 0; ph < 5; ++ph) {
            std::vector<unsigned long long> w(nc, pats[ph]);
            const bool intact = ph == 1 || ph == 4;
            CK(cudaMemcpy((void *)(gas + rec_off), intact ? (const void *)orig_recs.data() : (const void *)w.data(), nc * 8, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(g1.data(), (void *)gas, gsz, cudaMemcpyDeviceToHost));
            for (size_t b = 0; b < gsz; ++b) if (!(b >= rec_off && b < rec_off + nc * 8) && g1[b] != g0[b]) ++gas_outside;
            size_t nsame = 0; for (size_t j = 0; j < nc; ++j) { unsigned long long v; memcpy(&v, &g1[rec_off + 8 * j], 8); if (!intact && v != pats[ph]) ++recs_not_written; if (memcmp(&g1[rec_off + 8 * j], &orig_recs[8 * j], 8) == 0) ++nsame; }
            if (!launch(false)) break;
            res = check();
            // answer words of every session of every lane (22 registers per session, 32 words apart)
            std::vector<unsigned> tr; size_t answers = 0;
            for (unsigned i = 0; i < TOTAL; ++i) { const unsigned *O = &outv[(size_t)i * OW]; tr.push_back(O[0]); tr.push_back(O[1]); for (unsigned k = 0; k < std::min(O[1], 64u); ++k) { const unsigned *a_ = &outv[ONW + (size_t)i * 2048 + k * 32]; tr.insert(tr.end(), a_, a_ + 22); answers += (a_[5] >> 25) == 0x50; } }   // a_[5] = R33
            size_t diff = 0; if (ph == 0) base = tr; else { diff = tr.size() > base.size() ? tr.size() - base.size() : base.size() - tr.size(); for (size_t k = 0; k < std::min(tr.size(), base.size()); ++k) diff += tr[k] != base[k]; }
            if (res.bad || res.unfinished || diff) pbad = true;
            fprintf(jf, "%s{\"pattern\": \"%s\", \"records_equal_original\": %zu, \"bad_vs_cpu\": %zu, \"unfinished\": %zu, \"sessions\": %.4f, \"sessions_max\": %u, \"candidate_answers\": %zu, \"trace_words\": %zu, \"trace_words_differing_from_first\": %zu}", ph ? ", " : "", names[ph], nsame, res.bad, res.unfinished, res.ses, res.ses_max, answers, tr.size(), diff);
            printf("poison %-12s records equal original %zu/%zu | bad %zu unfinished %zu | sessions %.3f max %u, candidate answers %zu | trace words %zu, differing from first %zu\n", names[ph], nsame, nc, res.bad, res.unfinished, res.ses, res.ses_max, answers, tr.size(), diff);
        }
        fprintf(jf, "], \"gas_bytes_changed_outside_records\": %zu, \"records_not_written\": %zu", gas_outside, recs_not_written);
        if (gas_outside || recs_not_written || res.ses_max > 64) pbad = true;
    } else {
        for (int it = 0; it < repeat && e == cudaSuccess; ++it) launch(true);
        if (e == cudaSuccess) res = check();
    }
    fprintf(jf, ",\n \"ttu_status\": \"%s\", \"ttu_ms\": [", cudaGetErrorString(e));
    for (size_t k = 0; k < ttu_ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", ttu_ms[k]);
    if (e != cudaSuccess) { fprintf(jf, "]}\n"); fclose(jf); printf("ttu_one: %s\n", cudaGetErrorString(e)); return 4; }
    fprintf(jf, "], \"checked\": %u, \"bad_ours_vs_cpu\": %zu, \"unfinished\": %zu, \"capped_queries\": %zu, \"first_bad\": %lld, \"bad_poison\": %d,\n \"mean_sessions\": %.6f, \"sessions_max\": %u, \"mean_candidates\": %.6f, \"max_candidates\": %u, \"mean_neighbours\": %.6f, \"max_neighbours\": %u\n}\n",
            TOTAL, res.bad, res.unfinished, res.capped, res.first_bad, (int)pbad, res.ses, res.ses_max, res.cand, res.cand_max, res.nb, res.nb_max);
    fclose(jf);
    printf("ttu_one: %s | checked %u bad %zu unfinished %zu | sessions %.3f max %u | candidates %.2f neighbours %.3f max %u | ms %s\n", cudaGetErrorString(e), TOTAL, res.bad, res.unfinished, res.ses, res.ses_max, res.cand, res.nb, res.nb_max,
           ttu_ms.empty() ? "-" : std::to_string(ttu_ms.back()).c_str());
    return res.bad == 0 && res.unfinished == 0 && !pbad ? 0 : 4;
}
