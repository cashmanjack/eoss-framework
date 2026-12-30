// --e2e: the whole growing radius kNN search with the rehosted kernel in one process, as a program would run it (included by rtnn_host.cu).
// (2026-12-05, later) the register image is built by a GPU kernel and nothing above 64 KB is copied to the device inside a round (see copy64).
// Per round: boxes on the GPU, a GAS build, one 1 ray OptiX launch to read the instance node address, the point table in the tree's record order (a GPU kernel),
// the register image, one ttu_one launch (the same kernel and traversal group as every other run), a GPU kernel that applies the stop rule and keeps finished lists
// on the GPU, a download of one status word per active query, next round with 2r. The final lists (32 words per query) are downloaded once, after the last round.
// (F565 built the table on the CPU and downloaded every 68 word out record each round.)
// Stop rule: 16 offered AND the 16th distance within the radius. Phases are wall clock with the device synchronized at each boundary.
// Tree buffers are made once (2026-12-05): one temporary buffer and one GAS buffer per round, allocated at first use, which is in the first (discarded) search, and reused by later searches.
// So round i of every search rebuilds the same tree (same radius) at the same address, and one search never has two trees at one address. Pipeline and fixed buffers are made once too.
#pragma once

__global__ void e2e_aabbs(const float4 *geom, float *aabbs, float radius, int count)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) { const float4 p = geom[idx];
        aabbs[idx * 6 + 0] = p.x - radius; aabbs[idx * 6 + 1] = p.y - radius; aabbs[idx * 6 + 2] = p.z - radius;
        aabbs[idx * 6 + 3] = p.x + radius; aabbs[idx * 6 + 4] = p.y + radius; aabbs[idx * 6 + 5] = p.z + radius; }
}

// point table in the tree's record order: T[j] = (xyz of primitive recs[2j], its index). A primitive index out of range sets *bad (the kernel is then not launched).
__global__ void e2e_table(const unsigned *recs, const float4 *pts, float4 *table, unsigned *bad, int count)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    const unsigned pr = recs[2 * (size_t)j];
    if (pr >= (unsigned)count) { *bad = j + 1u; return; }
    const float4 p = pts[pr]; table[j] = make_float4(p.x, p.y, p.z, __uint_as_float(pr));
}

// after a search launch: status word per active query (bit 0 done by the stop rule, bit 1 unfinished); the 32 list words of a finished query go to res[its query index]
__global__ void e2e_pack(const unsigned *out, const int *active, unsigned *status, unsigned *res, int na, int ow, unsigned k, float rr, int keep_all)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;
    const unsigned *o = out + (size_t)i * ow;
    const bool done = o[0] >= k && __uint_as_float(o[19 + k - 1]) <= rr;
    status[i] = (done ? 1u : 0u) | (o[2] == 0 ? 2u : 0u);
    if (done || keep_all) { unsigned *d = res + (size_t)active[i] * 32; for (int w = 0; w < 32; ++w) d[w] = o[3 + w]; }
}

// the per lane register image (the 12 words the CPU loop used to write): 10 constant words of the round, words 0 to 2 replaced by the lane's query (z, x, y)
struct E2eSel { unsigned w[10]; };
__global__ void e2e_image(const float4 *q, const int *act, E2eSel sel, unsigned *lanes, int na, int total)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float4 p = q[act[i % na]]; unsigned *L = lanes + (size_t)i * 12;
    for (int s = 3; s < 10; ++s) L[s] = sel.w[s];
    L[0] = __float_as_uint(p.z); L[1] = __float_as_uint(p.x); L[2] = __float_as_uint(p.y); L[10] = 0; L[11] = 0;
}

// Exact 16 nearest by brute force, one block of 256 threads per query (3b, 2026-12-28): the queries qid[0..] against all points; the list (16 ids, 16 squared distances ascending, the query's own point included
// as everywhere) goes to res[(idx_mode ? qi : qid[qi]) * 32]. Used for the sample of the automatic start radius and for every query the rounds left over.
__global__ void __launch_bounds__(256) e2e_brute(const float4 *pts, int npts, const float4 *qs, const int *qid, unsigned *res, int idx_mode)
{
    const int qi = blockIdx.x, t = threadIdx.x; const float4 q = qs[qid[qi]];
    float bd[16]; unsigned bi[16];
    for (int k = 0; k < 16; ++k) { bd[k] = FLT_MAX; bi[k] = 0xffffffffu; }
    for (int j = t; j < npts; j += 256) {
        const float4 p = pts[j]; const float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
        if (d2 < bd[15]) { int k = 15; while (k > 0 && bd[k - 1] > d2) { bd[k] = bd[k - 1]; bi[k] = bi[k - 1]; --k; } bd[k] = d2; bi[k] = (unsigned)j; }
    }
    __shared__ float sd[256 * 16]; __shared__ unsigned sid[256 * 16]; __shared__ float wv[8]; __shared__ int wi[8];
    for (int k = 0; k < 16; ++k) { sd[t * 16 + k] = bd[k]; sid[t * 16 + k] = bi[k]; }
    __syncthreads();
    int h = 0; unsigned *o = res + (size_t)(idx_mode ? qi : qid[qi]) * 32;
    for (int out = 0; out < 16; ++out) {
        float v = h < 16 ? sd[t * 16 + h] : FLT_MAX; int idx = t;
        for (int m = 16; m; m >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, m); const int oi = __shfl_xor_sync(0xffffffffu, idx, m); if (ov < v || (ov == v && oi < idx)) { v = ov; idx = oi; } }
        if ((t & 31) == 0) { wv[t >> 5] = v; wi[t >> 5] = idx; }
        __syncthreads();
        float bv = wv[0]; int bidx = wi[0];
        for (int w = 1; w < 8; ++w) if (wv[w] < bv || (wv[w] == bv && wi[w] < bidx)) { bv = wv[w]; bidx = wi[w]; }
        if (t == bidx) { o[out] = sid[t * 16 + h]; o[16 + out] = __float_as_uint(bv); ++h; }
        __syncthreads();
    }
}

// Host to device copy in pieces of at most 64 KB. On triton (driver 580.196.11) the first larger copy after a tree build waited about 0.9 ms, whatever its size (2026-12-05).
static void copy64(void *dst, const void *src, size_t bytes)
{
    for (size_t o = 0; o < bytes; o += 65536) CK(cudaMemcpy((char *)dst + o, (const char *)src + o, std::min<size_t>(65536, bytes - o), cudaMemcpyHostToDevice));
}

enum { PH_BUILD, PH_CAPTURE, PH_TABLE, PH_PREP, PH_LAUNCH, PH_DOWN, PH_HOST, PH_AUTO, PH_BRUTE, PH_N };
static const char *PH_NAME[PH_N] = {"tree_build", "extra_optix_launch", "point_table", "prep_upload", "search_launch", "download", "host", "auto_radius", "brute_force"};

static int run_e2e(OptixDeviceContext ctx, OptixPipeline pipe, const OptixShaderBindingTable &sbt, const std::vector<float4> &P, std::vector<float4> Q, float r0,
                   const unsigned *words, bool dir_x, int reps, bool dry, bool first, const char *lists, const char *json, bool build_only = false)
{
    const int K = getenv("E2E_K") ? atoi(getenv("E2E_K")) : 16, LANES = 128, OW = 68, npts = (int)P.size();   // E2E_K (1 to 16, off by default = 16): the stop rule and the automatic radius use the K th neighbour; the heap stays 16 entries (4 candidates per round are not changed)
    if (K < 1 || K > 16) { fprintf(stderr, "E2E_K must be 1 to 16 (the heap of this build holds 16)\n"); return 2; }
    if (first) { Q.resize(std::min<size_t>(Q.size(), LANES)); reps = 1; }
    const int nq = (int)Q.size(); const size_t maxT = (size_t)((nq + LANES - 1) / LANES) * LANES;
    // ---- fixed buffers ----
    float4 *dP = dalloc_lo32<float4>(npts), *dT = dalloc_lo32<float4>(npts), *dQ1; float *daabb;
    unsigned *dout = dalloc_lo32<unsigned>(maxT * N), *din;
    CK(cudaMalloc((void **)&din, maxT * N * 4)); CK(cudaMalloc((void **)&daabb, (size_t)npts * 24)); CK(cudaMalloc((void **)&dQ1, sizeof(float4)));
    CK(cudaMemcpy(dP, P.data(), (size_t)npts * sizeof(float4), cudaMemcpyHostToDevice));
    RParams cp{}; cp.q = dQ1; cp.pts = dP; cp.r2 = FLT_MAX; cp.n = 1; cp.cap = 64;
    CK(cudaMalloc((void **)&cp.nbr, 65 * 4)); CK(cudaMalloc((void **)&cp.ncand, 4)); CK(cudaMalloc((void **)&cp.inst, 18 * 8));
    CUdeviceptr dcp; CK(cudaMalloc((void **)&dcp, sizeof cp));
    int *dact; unsigned *dstat, *dres, *dbad;
    CK(cudaMalloc((void **)&dact, (size_t)nq * 4)); CK(cudaMalloc((void **)&dstat, (size_t)nq * 4)); CK(cudaMalloc((void **)&dres, (size_t)nq * 128)); CK(cudaMalloc((void **)&dbad, 4));
    std::vector<unsigned> cin((size_t)N + maxT * 12), stat(nq), res((size_t)nq * 32);
    float4 *dqs; CK(cudaMalloc((void **)&dqs, (size_t)nq * 16));
    std::vector<float4> q1(1, make_float4(10.f, 10.f, 10.f, 0.f)); std::vector<int> active, next;   // the address ray starts outside the data: it is offered nothing
    const unsigned start_flags = 0x2484000u;
    FILE *jf = fopen(json, "w"); fprintf(jf, "{\n \"e2e_reps\": %d, \"dry\": %d, \"first\": %d, \"pts\": %d, \"queries\": %d, \"r0\": %.9g,\n \"reps\": [", reps, (int)dry, (int)first, npts, nq, r0);
    const char *auto_env = getenv("E2E_AUTO_R"); const bool do_brute = getenv("E2E_BRUTE") != nullptr;   // E2E_AUTO_R=D: start radius = median 16th neighbour distance of 512 sampled queries / D, E2E_BRUTE=1: every left over query by brute force
    size_t unfinished = 0; const bool tolerate_unf = getenv("E2E_TOLERATE") != nullptr || do_brute;
    int *dleft = nullptr, *dsamp = nullptr; unsigned *dsres = nullptr; CK(cudaMalloc((void **)&dleft, (size_t)nq * 4)); CK(cudaMalloc((void **)&dsamp, 512 * 4)); CK(cudaMalloc((void **)&dsres, 512 * 32 * 4));
    CUdeviceptr tmp = 0; size_t tmp_bytes = 0, gas_bytes = 0; std::vector<CUdeviceptr> slots;   // the tree buffers
    for (int rep = 0; rep < reps; ++rep) {
        double ph[PH_N] = {0}; std::string rounds_js;
        double bb[4] = {0};   // the build phase in parts: box kernel, memory calls before the build, optixAccelBuild + synchronize, free of the temporary buffer
        std::chrono::steady_clock::time_point bp;
        auto blap = [&](int k) { const auto t = std::chrono::steady_clock::now(); bb[k] += std::chrono::duration<double, std::milli>(t - bp).count(); bp = t; };
        int straddles = 0;
        unsigned long long st_off = 0, st_ses = 0;   // E2E_STATS=1, first search only: candidates offered (out word 0) and sessions (word 1) of every launched lane, summed over the rounds
        CK(cudaDeviceSynchronize());
        const auto tstart = std::chrono::steady_clock::now(); auto tp = tstart;
        auto lap = [&](int k) { const auto t = std::chrono::steady_clock::now(); ph[k] += std::chrono::duration<double, std::milli>(t - tp).count(); tp = t; };
        active.resize(nq); for (int i = 0; i < nq; ++i) active[i] = i;
        CK(cudaMemset(dres, 0xff, (size_t)nq * 128));   // no list survives from the search before
        copy64(dqs, Q.data(), (size_t)nq * 16); lap(PH_PREP);   // the queries, once per search
        float r = r0; int rd = 0; double auto_r_used = 0; std::vector<int> lost;
        if (auto_env && !dry && !first) {   // automatic start radius, counted in the total
            const int S = std::min(512, nq); std::vector<int> sidx(S); for (int i = 0; i < S; ++i) sidx[i] = (int)((long long)i * nq / S);
            CK(cudaMemcpy(dsamp, sidx.data(), S * 4, cudaMemcpyHostToDevice));
            e2e_brute<<<S, 256>>>(dP, npts, dqs, dsamp, dsres, 1); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            std::vector<unsigned> sr((size_t)S * 32); CK(cudaMemcpy(sr.data(), dsres, sr.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<float> d16(S); for (int i = 0; i < S; ++i) { unsigned u_ = sr[(size_t)i * 32 + 16 + K - 1]; float f_; memcpy(&f_, &u_, 4); d16[i] = sqrtf(f_); }
            std::nth_element(d16.begin(), d16.begin() + S / 2, d16.end()); r = d16[S / 2] / (float)atof(auto_env); if (!(r > 1e-9f)) r = 1e-6f; auto_r_used = r; lap(PH_AUTO);
        }
        while (!active.empty() && rd < ((dry || first) ? (dry ? 2 : 1) : 15)) {
            ++rd; const int na = (int)active.size(); const unsigned blocks = (na + LANES - 1) / LANES, TOTAL = blocks * LANES;
            lap(PH_HOST);
            // ---- tree ----
            bp = std::chrono::steady_clock::now();
            e2e_aabbs<<<(npts + 255) / 256, 256>>>(dP, daabb, r, npts); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); blap(0);
            CUdeviceptr dbb = (CUdeviceptr)daabb; unsigned gflags = OPTIX_GEOMETRY_FLAG_NONE; OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            bi.customPrimitiveArray.aabbBuffers = &dbb; bi.customPrimitiveArray.numPrimitives = npts; bi.customPrimitiveArray.strideInBytes = 24; bi.customPrimitiveArray.flags = &gflags; bi.customPrimitiveArray.numSbtRecords = 1;
            OptixAccelBuildOptions ao{}; ao.buildFlags = OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation = OPTIX_BUILD_OPERATION_BUILD;
            OptixAccelBufferSizes bs{}; OX(optixAccelComputeMemoryUsage(ctx, &ao, &bi, 1, &bs));
            if (!tmp) { CK(cudaMalloc((void **)&tmp, bs.tempSizeInBytes)); tmp_bytes = bs.tempSizeInBytes; gas_bytes = bs.outputSizeInBytes; }
            if (bs.tempSizeInBytes != tmp_bytes || bs.outputSizeInBytes != gas_bytes) { fprintf(stderr, "tree buffer sizes changed in round %d\n", rd); return 2; }
            if ((int)slots.size() < rd) { CUdeviceptr g = 0; std::vector<CUdeviceptr> held; for (int tries = 0; tries < 16; ++tries) { CK(cudaMalloc((void **)&g, bs.outputSizeInBytes)); if (((unsigned long long)g & 0xffffffffull) + bs.outputSizeInBytes + 4096 < 0x100000000ull) break; held.push_back(g); }
              straddles += (int)held.size(); for (auto h_ : held) cudaFree((void *)h_); slots.push_back(g); }
            const CUdeviceptr gas = slots[rd - 1];
            blap(1); OptixTraversableHandle h; OX(optixAccelBuild(ctx, 0, &ao, &bi, 1, tmp, bs.tempSizeInBytes, gas, bs.outputSizeInBytes, &h, nullptr, 0)); CK(cudaDeviceSynchronize()); blap(2); blap(3);
            if (((unsigned long long)gas & 0xffffffffull) + bs.outputSizeInBytes >= 0x100000000ull) { fprintf(stderr, "the GAS straddles a 4 GB boundary\n"); return 2; }
            if (!reorder_gas_dev((unsigned long long)gas)) return 2;   // --reorder: every tree of every round, before its address is read; counted in tree_build
            lap(PH_BUILD);
            if (rep == 0 && getenv("BUILDHASH")) {   // in the discarded search only: what goes into the build
                std::vector<unsigned char> b((size_t)npts * 24); CK(cudaMemcpy(b.data(), daabb, b.size(), cudaMemcpyDeviceToHost));
                unsigned long long f = 1469598103u; for (unsigned char c : b) f = (f ^ c) * 16777619u;
                printf("BH round %d temp %zu output %zu boxes %08x\n", rd, (size_t)bs.tempSizeInBytes, (size_t)bs.outputSizeInBytes, (unsigned)(f ^ (f >> 32))); lap(PH_HOST);
            }
            if (build_only) { r = r * 2.0f; if (rd >= 11) break; continue; }   // the 11 trees of the Porto search and nothing else
            // ---- one OptiX ray: the instance node ----
            cp.handle = h; CK(cudaMemset(cp.inst, 0, 18 * 8)); CK(cudaMemset(cp.nbr, 0, 4)); CK(cudaMemset(cp.ncand, 0, 4));
            CK(cudaMemcpy(dQ1, q1.data(), sizeof(float4), cudaMemcpyHostToDevice)); CK(cudaMemcpy((void *)dcp, &cp, sizeof cp, cudaMemcpyHostToDevice));
            OX(optixLaunch(pipe, 0, dcp, sizeof cp, &sbt, 1, 1, 1)); CK(cudaDeviceSynchronize());
            unsigned long long inst[18], off = 0; unsigned rec_off = 0;
            CK(cudaMemcpy(inst, cp.inst, sizeof inst, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&off, (void *)(gas + 0x20), 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&rec_off, (void *)(gas + 0xa0), 4, cudaMemcpyDeviceToHost));
            const unsigned long long A = inst[0], root = (unsigned long long)gas + off;
            const unsigned ident[16] = {0, 1, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0, 0, 0, 0, 0x3f800000, 0};
            bool ok = (unsigned)inst[17] == 0x00011000u && (h & ~0x3fULL) == (unsigned long long)gas && (h & 0x3f) == 0xc && (gas & 0x7f) == 0 && (A & 0x3f) == 0 && (root & 0x7f) == 0 && A != 0;
            for (int k = 0; k < 16; ++k) ok &= (unsigned)inst[1 + k] == ident[k];
            if (!ok) { fprintf(stderr, "e2e: address checks failed in round %d, ttu_one not launched\n", rd); return 3; }
            lap(PH_CAPTURE);
            // ---- point table in record order ----
            const unsigned long long recbase = (unsigned long long)gas + rec_off;
            if ((recbase & 0xffffffffull) + (size_t)npts * 8 >= 0x100000000ull || ((unsigned long long)dT & 15)) { fprintf(stderr, "record or point table unsuitable\n"); return 2; }
            CK(cudaMemset(dbad, 0, 4));
            e2e_table<<<(npts + 255) / 256, 256>>>((const unsigned *)recbase, dP, dT, dbad, npts); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            unsigned bad = 0; CK(cudaMemcpy(&bad, dbad, 4, cudaMemcpyDeviceToHost));
            if (bad) { fprintf(stderr, "record %u names a primitive out of range\n", bad - 1); return 2; }
            if (dry || first) {   // untimed runs only: the GPU table against one built on the CPU from the same records, byte for byte
                std::vector<unsigned> recs((size_t)npts * 2); std::vector<float4> Tc(npts), Tg(npts);
                CK(cudaMemcpy(recs.data(), (void *)recbase, (size_t)npts * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(Tg.data(), dT, (size_t)npts * 16, cudaMemcpyDeviceToHost));
                for (int j = 0; j < npts; ++j) { const unsigned pr = recs[2 * (size_t)j]; if (pr >= (unsigned)npts) { fprintf(stderr, "record %d names primitive %u\n", j, pr); return 2; } Tc[j] = make_float4(P[pr].x, P[pr].y, P[pr].z, bitsf(pr)); }
                if (memcmp(Tc.data(), Tg.data(), (size_t)npts * 16)) { fprintf(stderr, "GPU point table differs from the CPU table in round %d\n", rd); return 2; }
                printf("e2e table check round %d: %d entries equal\n", rd, npts);
            }
            lap(PH_TABLE);
            // ---- register image (shared record of lane 0, then 10 words per lane; the layout of --compact) ----
            static const int PL[10] = {12, 82, 83, 3, 33, 44, 45, 59, 60, 61};
            unsigned R[N] = {0}; lane_image(R, Q[active[0]], A, root, start_flags, words, dir_x);
            R[90] = 0; R[6] = (unsigned)(unsigned long long)dT - 2u * (unsigned)recbase; R[7] = (unsigned)((unsigned long long)dT >> 32); R[8] = fbits(FLT_MAX);
            E2eSel sel; for (int s = 0; s < 10; ++s) sel.w[s] = R[PL[s]];
            copy64(din, R, N * 4);
            copy64(dact, active.data(), (size_t)na * 4);
            e2e_image<<<(TOTAL + 255) / 256, 256>>>(dqs, dact, sel, din + N, na, (int)TOTAL); CK(cudaGetLastError());
            if (dry || first) {   // untimed runs only: the GPU image against the CPU loop, byte for byte
                memcpy(cin.data(), R, N * 4);
                for (unsigned i = 0; i < TOTAL; ++i) {
                    const float4 q = Q[active[i % na]]; unsigned *L = &cin[(size_t)N + (size_t)i * 12];
                    for (int s = 0; s < 10; ++s) L[s] = R[PL[s]];
                    L[0] = fbits(q.z); L[1] = fbits(q.x); L[2] = fbits(q.y); L[10] = 0; L[11] = 0;
                }
                std::vector<unsigned> got((size_t)N + (size_t)TOTAL * 12);
                CK(cudaMemcpy(got.data(), din, got.size() * 4, cudaMemcpyDeviceToHost));
                if (memcmp(got.data(), cin.data(), got.size() * 4)) { fprintf(stderr, "GPU register image differs from the CPU image in round %d\n", rd); return 2; }
                printf("e2e image check round %d: %u lanes equal\n", rd, TOTAL);
            }
            CK(cudaMemset(dout, 0x77, (size_t)TOTAL * OW * 4)); CK(cudaDeviceSynchronize());
            if (((unsigned long long)dout & 0xffffffffull) + (size_t)TOTAL * N * 4 >= 0x100000000ull) { fprintf(stderr, "out buffer straddles a 4 GB boundary\n"); return 2; }
            lap(PH_PREP);
            if (!dry) { ttu_one<<<blocks, LANES>>>(din, dout); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
            lap(PH_LAUNCH);
            const float rr = r * r;
            e2e_pack<<<(na + 255) / 256, 256>>>(dout, dact, dstat, dres, na, OW, (unsigned)K, rr, (int)(rd == 15 || first)); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            if (rep == 0 && !dry && getenv("E2E_STATS")) { std::vector<unsigned> oo((size_t)na * OW); CK(cudaMemcpy(oo.data(), dout, oo.size() * 4, cudaMemcpyDeviceToHost)); for (int i = 0; i < na; ++i) { st_off += oo[(size_t)i * OW]; st_ses += oo[(size_t)i * OW + 1]; } }
            CK(cudaMemcpy(stat.data(), dstat, (size_t)na * 4, cudaMemcpyDeviceToHost));
            lap(PH_DOWN);
            // ---- next round's queries ----
            next.clear();
            for (int i = 0; i < na; ++i) {
                const bool unf = !dry && (stat[i] & 2u);
                if (unf) ++unfinished;
                if (unf && tolerate_unf) { lost.push_back(active[i]); continue; }   // E2E_TOLERATE=1 (Knn_6): an unfinished query is counted as a failure and dropped, the search goes on without it
                if (dry || !(stat[i] & 1u)) next.push_back(active[i]);
            }
            char js[96]; snprintf(js, sizeof js, "%s[%d, %.9g, %d, %zu]", rd > 1 ? ", " : "", rd, r, na, next.size()); rounds_js += js;
            if (unfinished && !tolerate_unf) { fprintf(stderr, "e2e: %zu unfinished queries in round %d\n", unfinished, rd); return 4; }
            active.swap(next); r = r * 2.0f;
            lap(PH_HOST);
        }
        lap(PH_HOST);
        size_t brute_n = 0, brute_sess = 0, brute_round = 0;
        if (do_brute && !dry && !first) {   // every query the rounds did not finish (dropped as unfinished, or still active after the last round), exactly, by brute force
            std::vector<int> left(lost); left.insert(left.end(), active.begin(), active.end()); brute_n = left.size(); brute_sess = lost.size(); brute_round = active.size();
            if (brute_n) { CK(cudaMemcpy(dleft, left.data(), brute_n * 4, cudaMemcpyHostToDevice)); e2e_brute<<<(unsigned)brute_n, 256>>>(dP, npts, dqs, dleft, dres, 0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
            active.clear(); lost.clear(); lap(PH_BRUTE);
        }
        printf("BB rep %d aabb %.6f mem %.6f accel %.6f free %.6f straddles %d\n", rep, bb[0], bb[1], bb[2], bb[3], straddles);
        if (!dry) CK(cudaMemcpy(res.data(), dres, (size_t)nq * 128, cudaMemcpyDeviceToHost));
        lap(PH_DOWN);
        const double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tstart).count();
        fprintf(jf, "%s\n  {\"brute\": %zu, \"brute_session\": %zu, \"brute_round\": %zu, \"auto_r\": %.9g, \"t0\": %.6f, \"t1\": %.6f, \"total\": %.6f, \"left_active\": %zu", rep ? "," : "", brute_n, brute_sess, brute_round, auto_r_used, std::chrono::duration<double>(tstart.time_since_epoch()).count(), std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(), total, (dry || first) ? (size_t)0 : active.size());
        for (int k = 0; k < PH_N; ++k) fprintf(jf, ", \"%s\": %.6f", PH_NAME[k], ph[k]);
        fprintf(jf, ", \"bb_aabb\": %.6f, \"bb_mem\": %.6f, \"bb_accel\": %.6f, \"bb_free\": %.6f, \"straddles\": %d", bb[0], bb[1], bb[2], bb[3], straddles);
        fprintf(jf, ", \"reorder\": \"%s\", \"reorder_ms_total\": %.6f, \"reorders\": %d, \"st_offered\": %llu, \"st_sessions\": %llu", g_reorder.c_str(), g_reorder_ms, g_reorder_count, st_off, st_ses);
        fprintf(jf, ", \"rounds\": [%s]}", rounds_js.c_str());
        printf("e2e rep %d: %d rounds, total %.3f ms, build %.3f, launch %.4f, table %.3f\n", rep, rd, total, ph[PH_BUILD], ph[PH_LAUNCH], ph[PH_TABLE]); fflush(stdout);
    }
    if (lists && !dry) { FILE *lf = fopen(lists, "wbx"); if (!lf) { fprintf(stderr, "cannot create %s\n", lists); return 2; } fwrite(res.data(), 4, res.size(), lf); fclose(lf); }
    fprintf(jf, "\n ],\n \"ttu_status\": \"%s\", \"unfinished\": %zu\n}\n", cudaGetErrorString(cudaGetLastError()), unfinished); fclose(jf);
    return 0;
}
