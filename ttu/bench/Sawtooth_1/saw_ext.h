// Sawtooth_1: Sawtooth Tiled Traversal in software around the light triangle kernel (ttu_one after build_patch, ray32, per ray start word).
// Included into a generated copy of setup3.cu (saw_build.py), so the GAS build, the instance node discovery, the constants block and every host check are setup3's own.
// Arms (env SAW_ARMS, space separated): ox_nat ox_mo (OptiX launch, natural / Morton pre sorted), nat (our kernel), mo (our kernel, Morton: pre sorted launch AND end to end with sort),
//   saw:D:B:MODE (B = batch rays, 0 = all; MODE none | cyc | saw). Env: SAW_RAYS (Ray8 file), SAW_OUT (jsonl, mode x), SAW_W (warps per block), SAW_REPS, SAW_PROBE (file: one slot path per ray, one warp probe).
// (cub/device/device_radix_sort.cuh is included at the top of the generated file)

struct SawCtx { const unsigned *consts; unsigned long long gas, root; size_t gas_bytes; OptixPipeline pipe; const OptixShaderBindingTable *sbt; Params prm; CUdeviceptr dprm; };
struct TopNode { float lo[12][3], hi[12][3]; int child[12]; };   // child >= 0: top node index; <= -2: treelet rank = -2 - child; -1: empty
struct RayState { float best, cur_e; unsigned prim, hit, cur_r; };
#define SAW_NONE 0xffffffffu

__device__ __forceinline__ unsigned saw_octkey(const float *d, unsigned rank, unsigned ntl, int mode)
{   // antipodal pairs (7,0) (6,1) (5,2) (3,4): the first of a pair sweeps T_0..T_{M-1}, the second T_{M-1}..T_0 (as sawdmd.cpp)
    const unsigned o = (d[0] >= 0) | ((d[1] >= 0) << 1) | ((d[2] >= 0) << 2);
    if (mode == 0) return rank;
    if (mode == 1) return o * ntl + rank;
    const unsigned pos = (0x02476531u >> (4 * o)) & 15u;   // o 0..7 -> 1,3,5,6,7,4,2,0
    const unsigned rev = (0x17u >> o) & 1u;                // o 0,1,2,4 reversed
    return pos * ntl + (rev ? ntl - 1 - rank : rank);   // dense key: fewer radix passes
}
// next treelet after (cur_e, cur_r) in (entry distance, rank) order with entry <= best; returns SAW_NONE if none
__device__ unsigned saw_walk(const TopNode *top, int depth, const Ray8 &r, float best, float cur_e, unsigned cur_r, bool first, float &entry)
{
    float inv[3]; for (int a = 0; a < 3; ++a) inv[a] = 1.f / (fabsf(r.d[a]) > 1e-30f ? r.d[a] : 1e-30f);
    const float lim = best * 1.000001f;
    int st[40]; unsigned char dp[40]; int sp = 0; st[0] = 0; dp[0] = 0; sp = 1;
    unsigned br = SAW_NONE; float be = 3.4e38f;
    while (sp) {
        --sp; const TopNode &n = top[st[sp]]; const int dd = dp[sp] + 1;
        for (int k = 0; k < 12; ++k) {
            const int c = n.child[k]; if (c == -1) continue;
            float a = r.tmin, b = r.tmax;
            for (int x = 0; x < 3; ++x) { float t0 = (n.lo[k][x] - r.o[x]) * inv[x], t1 = (n.hi[k][x] - r.o[x]) * inv[x]; const float u = fminf(t0, t1), v = fmaxf(t0, t1) * 1.0000004f; a = fmaxf(a, u); b = fminf(b, v); }
            if (!(a <= b) || a > lim) continue;
            if (c >= 0) { st[sp] = c; dp[sp] = (unsigned char)dd; ++sp; continue; }   // inner nodes are not pruned by be: a child's quantized box can start before its parent's
            if (a > be) continue;
            const unsigned rank = (unsigned)(-2 - c);
            if (!first && (a < cur_e || (a == cur_e && rank <= cur_r))) continue;
            if (a < be || (a == be && rank < br)) { be = a; br = rank; }
        }
    }
    entry = be; return br;
}
__global__ void saw_bin_first(const TopNode *top, int depth, const Ray8 *rays, RayState *s, unsigned b0, unsigned n, unsigned ntl, int mode, unsigned *keys, unsigned *ids, unsigned *count)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const unsigned id = b0 + i; const Ray8 r = rays[id];
    RayState x{r.tmax, -1.f, SAW_NONE, 0u, 0u}; float e = 0; unsigned t = 0;
    if (depth) { t = saw_walk(top, depth, r, r.tmax, 0.f, 0u, true, e); if (t != SAW_NONE) { x.cur_e = e; x.cur_r = t; } }
    s[id] = x;
    if (t != SAW_NONE) { const unsigned p = atomicAdd(count, 1u); keys[p] = saw_octkey(r.d, t, ntl, mode); ids[p] = id; }
}
__global__ void saw_gather(const Ray8 *rays, const RayState *s, const unsigned *ids, const unsigned *startw, unsigned rootw, unsigned n, unsigned lanes, int use_state, unsigned *din)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= lanes) return;
    uint4 *q = (uint4 *)(din + 128 + 8ull * i);   // 32 byte record: oz, START (tmin slot; tmin is 0), dx, dy, dz, tmax, ox, oy
    if (i >= n) { q[0] = make_uint4(__float_as_uint(100.f), rootw, __float_as_uint(1.f), 0u); q[1] = make_uint4(0u, __float_as_uint(1e-3f), __float_as_uint(100.f), __float_as_uint(100.f)); return; }
    const unsigned id = ids ? ids[i] : i; const Ray8 r = rays[id];
    const unsigned st = use_state ? startw[s[id].cur_r] : startw ? startw[i] : rootw;
    const float tmax = use_state ? s[id].best : r.tmax;
    q[0] = make_uint4(__float_as_uint(r.o[2]), st, __float_as_uint(r.d[0]), __float_as_uint(r.d[1]));
    q[1] = make_uint4(__float_as_uint(r.d[2]), __float_as_uint(tmax), __float_as_uint(r.o[0]), __float_as_uint(r.o[1]));
}
__global__ void saw_update(const TopNode *top, int depth, const Ray8 *rays, RayState *s, const unsigned *ids, const uint4 *res, unsigned n, unsigned ntl, int mode, unsigned *keys, unsigned *nids, unsigned *count, unsigned *unfinished)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const unsigned id = ids[i]; const uint4 o = res[i]; RayState x = s[id];   // o = hit word, primitive word, t word, rounds left
    if (o.w == 0) atomicAdd(unfinished, 1u);
    if (o.x) { const float t = fabsf(__uint_as_float(o.z)); if (t < x.best || !x.hit) { x.best = t; x.prim = o.y & 0x1fffffffu; x.hit = 1; } }
    const Ray8 r = rays[id]; float e = 0; unsigned nt = SAW_NONE;
    if (depth) nt = saw_walk(top, depth, r, x.best, x.cur_e, x.cur_r, false, e);
    if (nt != SAW_NONE) { x.cur_e = e; x.cur_r = nt; const unsigned p = atomicAdd(count, 1u); keys[p] = saw_octkey(r.d, nt, ntl, mode); nids[p] = id; }
    s[id] = x;
}
__global__ void saw_morton(const Ray8 *r, unsigned *key, unsigned *id, unsigned n, float3 lo, float3 inv)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned q[3]; for (int a = 0; a < 3; ++a) { const float l = a == 0 ? lo.x : a == 1 ? lo.y : lo.z, v = a == 0 ? inv.x : a == 1 ? inv.y : inv.z; q[a] = (unsigned)min(max((int)((r[i].o[a] - l) * v * 32.f), 0), 31); }
    unsigned c = 0; for (int b = 0; b < 5; ++b) c |= (((q[0] >> b) & 1u) << (3 * b)) | (((q[1] >> b) & 1u) << (3 * b + 1)) | (((q[2] >> b) & 1u) << (3 * b + 2));
    key[i] = c; id[i] = i;
}
__global__ void saw_scatter(const uint4 *res, const unsigned *ids, unsigned n, uint4 *dst) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[ids[i]] = res[i]; }
__global__ void saw_state_out(const RayState *s, unsigned n, uint4 *dst) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[i] = make_uint4(s[i].hit, s[i].prim, __float_as_uint(s[i].best), 1u); }
__global__ void saw_permute(const Ray8 *src, const unsigned *ids, unsigned n, Ray8 *dst) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[i] = src[ids[i]]; }

// ---- host ----
struct SawTop { std::vector<TopNode> nodes; std::vector<unsigned> startw; unsigned ntl = 1; };
static SawTop saw_top(const std::vector<unsigned char> &G, unsigned long long gas, unsigned long long root, int d)
{
    SawTop T; T.nodes.resize(1); for (int k = 0; k < 12; ++k) T.nodes[0].child[k] = -1;
    if (!d) { T.startw.push_back((unsigned)(root >> 7)); return T; }
    struct It { unsigned code; unsigned long long off; int node, slot; }; std::vector<It> items;
    struct Q { size_t off; int idx, depth; }; std::vector<Q> q{{(size_t)(root - gas), 0, 0}};
    float slo[3] = {1e30f, 1e30f, 1e30f}, shi[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t h = 0; h < q.size(); ++h) {
        const Q c = q[h]; const unsigned char *n = &G[c.off]; float org[3]; memcpy(org, n + 4, 12); float unit[3]; for (int a = 0; a < 3; ++a) unit[a] = ldexpf(1.f, (int)n[1 + a] - 135);
        int rel; memcpy(&rel, n + 0x1c, 4); int k = 0;
        for (int s = 0; s < 12; ++s) {
            const unsigned char *b = n + 0x20 + 8 * s; if (b[4] == 0xff && b[5] == 0 && b[6] == 0 && b[7] == 0) continue;
            if (b[7]) { fprintf(stderr, "saw: leaf slot above the cut depth: not supported\n"); exit(2); }
            TopNode &t = T.nodes[c.idx]; for (int a = 0; a < 3; ++a) { t.lo[s][a] = org[a] + b[2 * a] * unit[a]; t.hi[s][a] = org[a] + (b[2 * a + 1] + 1) * unit[a]; if (!h) { slo[a] = std::min(slo[a], t.lo[s][a]); shi[a] = std::max(shi[a], t.hi[s][a]); } }
            const size_t child = c.off + 128ll * (rel + k); ++k;
            if (c.depth + 1 < d) { const int ni = (int)T.nodes.size(); T.nodes.push_back(TopNode{}); for (int j = 0; j < 12; ++j) T.nodes[ni].child[j] = -1; T.nodes[c.idx].child[s] = ni; q.push_back({child, ni, c.depth + 1}); }
            else { unsigned qq[3]; for (int a = 0; a < 3; ++a) { const int v = (int)((0.5f * (T.nodes[c.idx].lo[s][a] + T.nodes[c.idx].hi[s][a]) - slo[a]) / (shi[a] - slo[a]) * 1024.f); qq[a] = (unsigned)std::min(std::max(v, 0), 1023); }
                unsigned code = 0; for (int bb = 0; bb < 10; ++bb) code |= (((qq[0] >> bb) & 1u) << (3 * bb)) | (((qq[1] >> bb) & 1u) << (3 * bb + 1)) | (((qq[2] >> bb) & 1u) << (3 * bb + 2));
                items.push_back({code, gas + child, c.idx, s}); }
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const It &a, const It &b) { return a.code < b.code; });
    T.ntl = (unsigned)items.size();
    for (unsigned i = 0; i < items.size(); ++i) { T.nodes[items[i].node].child[items[i].slot] = -2 - (int)i; if ((items[i].off >> 39) != (root >> 39)) { fprintf(stderr, "saw: treelet root in another 512 GB region\n"); exit(2); } T.startw.push_back((unsigned)(items[i].off >> 7)); }
    return T;
}

static int saw_main(SawCtx &C)
{
    auto env = [](const char *k, const char *d) { const char *v = getenv(k); return std::string(v ? v : d); };
    const std::string rf = env("SAW_RAYS", ""), outf = env("SAW_OUT", ""), arms_s = env("SAW_ARMS", "ox_nat nat");
    const unsigned W = (unsigned)atoi(env("SAW_W", "4").c_str()); const int reps = atoi(env("SAW_REPS", "5").c_str());
    std::vector<Ray8> rays; { FILE *f = fopen(rf.c_str(), "rb"); if (!f) { fprintf(stderr, "saw: SAW_RAYS %s\n", rf.c_str()); return 2; } fseek(f, 0, SEEK_END); rays.resize(ftell(f) / sizeof(Ray8)); fseek(f, 0, SEEK_SET); if (fread(rays.data(), sizeof(Ray8), rays.size(), f) != rays.size()) return 2; fclose(f); }
    const unsigned n = (unsigned)rays.size(); if (!n || n % 32) { fprintf(stderr, "saw: ray count %u\n", n); return 2; }
    for (const Ray8 &r : rays) if (r.tmin != 0.f) { fprintf(stderr, "saw: tmin must be 0 (the start word travels in the tmin slot)\n"); return 2; }
    FILE *jf = fopen(outf.c_str(), "wx"); if (!jf) { fprintf(stderr, "saw: refusing to overwrite or cannot write %s\n", outf.c_str()); return 2; }
    const bool base_kernel = getenv("SAW_BASE") != nullptr;   // the plain light kernel: the tmin slot really is tmin, so it must hold 0
    const unsigned rootw = base_kernel ? 0u : (unsigned)(C.root >> 7);
    Ray8 *d_rays, *d_sorted; CK(cudaMalloc((void **)&d_rays, (size_t)n * 32)); CK(cudaMalloc((void **)&d_sorted, (size_t)n * 32)); CK(cudaMemcpy(d_rays, rays.data(), (size_t)n * 32, cudaMemcpyHostToDevice));
    const unsigned BL = 32u * W; const unsigned maxlanes = (n + BL - 1) / BL * BL;
    unsigned *din; uint4 *dout, *dres; CK(cudaMalloc((void **)&din, 512 + 32ull * maxlanes)); CK(cudaMalloc((void **)&dout, 16ull * maxlanes)); CK(cudaMalloc((void **)&dres, 16ull * n));
    { std::vector<unsigned> c(128, 0); memcpy(c.data(), C.consts, 96 * 4); CK(cudaMemcpy(din, c.data(), 512, cudaMemcpyHostToDevice)); }
    RayState *d_state; unsigned *k0, *k1, *i0, *i1, *d_count, *d_unf; CK(cudaMalloc((void **)&d_state, sizeof(RayState) * (size_t)n)); CK(cudaMalloc((void **)&k0, 4ull * n)); CK(cudaMalloc((void **)&k1, 4ull * n)); CK(cudaMalloc((void **)&i0, 4ull * n)); CK(cudaMalloc((void **)&i1, 4ull * n));
    CK(cudaMalloc((void **)&d_count, 4)); CK(cudaMalloc((void **)&d_unf, 4)); CK(cudaMemset(d_unf, 0, 4));
    size_t sort_bytes = 0; CK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, k0, k1, i0, i1, (int)n)); void *d_tmp; CK(cudaMalloc(&d_tmp, sort_bytes));
    float olo[3] = {1e30f, 1e30f, 1e30f}, ohi[3] = {-1e30f, -1e30f, -1e30f}; for (const Ray8 &r : rays) for (int a = 0; a < 3; ++a) { olo[a] = std::min(olo[a], r.o[a]); ohi[a] = std::max(ohi[a], r.o[a]); }
    const float3 mlo = make_float3(olo[0], olo[1], olo[2]), minv = make_float3(1.f / std::max(ohi[0] - olo[0], 1e-20f), 1.f / std::max(ohi[1] - olo[1], 1e-20f), 1.f / std::max(ohi[2] - olo[2], 1e-20f));
    // OptiX reference of every ray, natural order
    Params pm = C.prm; pm.n = n; pm.rays = d_rays; CK(cudaMalloc((void **)&pm.out, (size_t)n * sizeof(RefOut))); CK(cudaMalloc((void **)&pm.inst, 18 * 8)); CUdeviceptr dpm; CK(cudaMalloc((void **)&dpm, sizeof pm));
    CK(cudaMemcpy((void *)dpm, &pm, sizeof pm, cudaMemcpyHostToDevice));
    OX(optixLaunch(C.pipe, 0, dpm, sizeof pm, C.sbt, n, 1, 1)); CK(cudaDeviceSynchronize());
    std::vector<RefOut> ref(n); CK(cudaMemcpy(ref.data(), pm.out, (size_t)n * sizeof(RefOut), cudaMemcpyDeviceToHost));
    if (getenv("SAW_REF")) {   // the stored reference of the same ray set (F448 prep, another process): proves this process built the same scene
        FILE *f = fopen(getenv("SAW_REF"), "rb"); if (!f) return 2; std::vector<RefOut> r2(n); if (fread(r2.data(), sizeof(RefOut), n, f) != n) return 2; fclose(f); unsigned bad = 0, tie = 0;
        for (unsigned i = 0; i < n; ++i) { if (ref[i].hit != r2[i].hit || (ref[i].hit && ref[i].t != r2[i].t)) ++bad; else if (ref[i].hit && ref[i].prim != r2[i].prim) ++tie; }
        fprintf(jf, "{\"arm\": \"stored_reference\", \"differ\": %u, \"ties\": %u}\n", bad, tie); printf("SAW stored reference: differ %u ties %u\n", bad, tie); }
    cudaEvent_t ev0, ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    auto blocks_of = [&](unsigned m) { return (m + BL - 1) / BL; };
    auto trace = [&](unsigned m) { ttu_one<<<blocks_of(m), BL>>>(din, (unsigned *)dout); CK(cudaGetLastError()); };
    auto gather = [&](const Ray8 *src, const unsigned *ids, const unsigned *startw, unsigned m, int use_state) { const unsigned lanes = blocks_of(m) * BL; saw_gather<<<(lanes + 255) / 256, 256>>>(src, d_state, ids, startw, rootw, m, lanes, use_state, din); CK(cudaGetLastError()); };
    auto check = [&](const uint4 *dev, const std::vector<unsigned> *order, unsigned &wrong, unsigned &ties, unsigned &unf) {   // our 4 word records against the OptiX reference
        std::vector<uint4> o(n); CK(cudaMemcpy(o.data(), dev, 16ull * n, cudaMemcpyDeviceToHost)); wrong = ties = unf = 0;
        for (unsigned i = 0; i < n; ++i) { const uint4 &x = o[i]; const RefOut &y = ref[order ? (*order)[i] : i]; const bool hit = x.x != 0; float t = fabsf(*(const float *)&x.z); if (!x.w) ++unf;
            if (hit != (y.hit != 0)) ++wrong; else if (hit) { if ((x.y & 0x1fffffffu) != y.prim) { if (std::fabs(t - y.t) <= 1e-5f * std::fabs(y.t) + 1e-7f) ++ties; else ++wrong; } else if (t != y.t) ++wrong; } } };
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.f : v[v.size() / 2]; };
    auto emit = [&](const std::string &arm, const std::vector<float> &ms, const std::string &extra, unsigned wrong, unsigned ties, unsigned unf) {
        fprintf(jf, "{\"arm\": \"%s\", \"rays\": %u, \"warps_per_block\": %u, \"median_ms\": %.4f, \"ms\": [", arm.c_str(), n, W, med(ms)); for (size_t i = 0; i < ms.size(); ++i) fprintf(jf, "%s%.4f", i ? "," : "", ms[i]);
        fprintf(jf, "], \"wrong\": %u, \"ties\": %u, \"unfinished\": %u%s}\n", wrong, ties, unf, extra.c_str()); fflush(jf);
        printf("SAW %s median %.4f ms wrong %u ties %u unfinished %u %s\n", arm.c_str(), med(ms), wrong, ties, unf, extra.c_str()); };

    std::vector<unsigned> mo_order;   // Morton order of the origins (host copy for checks)
    auto morton_sort = [&]() { saw_morton<<<(n + 255) / 256, 256>>>(d_rays, k0, i0, n, mlo, minv); size_t sbz = sort_bytes; CK(cub::DeviceRadixSort::SortPairs(d_tmp, sbz, k0, k1, i0, i1, (int)n, 0, 15)); };
    std::istringstream as(arms_s); std::string arm;
    while (as >> arm) {
        std::vector<float> ms; unsigned wrong = 0, ties = 0, unf = 0; std::string extra;
        if (arm == "ox_nat" || arm == "ox_mo") {
            Params p2 = pm; if (arm == "ox_mo") { morton_sort(); saw_permute<<<(n + 255) / 256, 256>>>(d_rays, i1, n, d_sorted); p2.rays = d_sorted; mo_order.resize(n); CK(cudaMemcpy(mo_order.data(), i1, 4ull * n, cudaMemcpyDeviceToHost)); }
            CK(cudaMemcpy((void *)dpm, &p2, sizeof p2, cudaMemcpyHostToDevice));
            for (int r = 0; r <= reps; ++r) { CK(cudaEventRecord(ev0)); OX(optixLaunch(C.pipe, 0, dpm, sizeof p2, C.sbt, n, 1, 1)); CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1)); float t; CK(cudaEventElapsedTime(&t, ev0, ev1)); if (r) ms.push_back(t); }
            std::vector<RefOut> o(n); CK(cudaMemcpy(o.data(), p2.out, (size_t)n * sizeof(RefOut), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < n; ++i) { const RefOut &x = o[i], &y = ref[arm == "ox_mo" ? mo_order[i] : i]; if (x.hit != y.hit || (x.hit && x.t != y.t)) ++wrong; else if (x.hit && x.prim != y.prim) ++ties; }
            CK(cudaMemcpy((void *)dpm, &pm, sizeof pm, cudaMemcpyHostToDevice));
            emit(arm, ms, extra, wrong, ties, 0);
        } else if (arm == "nat") {
            gather(d_rays, nullptr, nullptr, n, 0);
            for (int r = 0; r <= reps; ++r) { CK(cudaEventRecord(ev0)); trace(n); CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1)); float t; CK(cudaEventElapsedTime(&t, ev0, ev1)); if (r) ms.push_back(t); }
            check(dout, nullptr, wrong, ties, unf); emit(arm, ms, extra, wrong, ties, unf);
        } else if (arm == "mo") {
            // pre sorted launch only
            morton_sort(); mo_order.resize(n); CK(cudaMemcpy(mo_order.data(), i1, 4ull * n, cudaMemcpyDeviceToHost)); gather(d_rays, i1, nullptr, n, 0);
            for (int r = 0; r <= reps; ++r) { CK(cudaEventRecord(ev0)); trace(n); CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1)); float t; CK(cudaEventElapsedTime(&t, ev0, ev1)); if (r) ms.push_back(t); }
            check(dout, &mo_order, wrong, ties, unf); emit("mo_trace_only", ms, extra, wrong, ties, unf);
            // end to end: key, sort, gather, trace, scatter back to natural order
            std::vector<float> e2e, st[4];
            cudaEvent_t m[5]; for (int k = 0; k < 5; ++k) CK(cudaEventCreate(&m[k]));
            for (int r = 0; r <= reps; ++r) {
                CK(cudaEventRecord(m[0])); morton_sort(); CK(cudaEventRecord(m[1])); gather(d_rays, i1, nullptr, n, 0); CK(cudaEventRecord(m[2])); trace(n); CK(cudaEventRecord(m[3])); saw_scatter<<<(n + 255) / 256, 256>>>(dout, i1, n, dres); CK(cudaEventRecord(m[4])); CK(cudaEventSynchronize(m[4]));
                float t; CK(cudaEventElapsedTime(&t, m[0], m[4])); if (r) { e2e.push_back(t); for (int k = 0; k < 4; ++k) { CK(cudaEventElapsedTime(&t, m[k], m[k + 1])); st[k].push_back(t); } } }
            check(dres, nullptr, wrong, ties, unf);
            char b[200]; snprintf(b, sizeof b, ", \"sort_ms\": %.4f, \"gather_ms\": %.4f, \"trace_ms\": %.4f, \"scatter_ms\": %.4f", med(st[0]), med(st[1]), med(st[2]), med(st[3]));
            emit("mo_end_to_end", e2e, b, wrong, ties, unf);
        } else if (arm.rfind("saw:", 0) == 0) {
            int d; unsigned B; char md[8] = {0}; if (sscanf(arm.c_str() + 4, "%d:%u:%7s", &d, &B, md) != 3 || d < 0 || d > 3) { fprintf(stderr, "saw: bad arm %s\n", arm.c_str()); return 2; }
            const int mode = !strcmp(md, "none") ? 0 : !strcmp(md, "cyc") ? 1 : !strcmp(md, "saw") ? 2 : -1; if (mode < 0) return 2; if (!B) B = n; if (B % 32 || (base_kernel && d)) return 2;
            std::vector<unsigned char> G(C.gas_bytes); CK(cudaMemcpy(G.data(), (void *)C.gas, G.size(), cudaMemcpyDeviceToHost));
            const SawTop T = saw_top(G, C.gas, C.root, d);
            TopNode *d_top; unsigned *d_start; CK(cudaMalloc((void **)&d_top, T.nodes.size() * sizeof(TopNode))); CK(cudaMalloc((void **)&d_start, T.startw.size() * 4)); CK(cudaMemcpy(d_top, T.nodes.data(), T.nodes.size() * sizeof(TopNode), cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_start, T.startw.data(), T.startw.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> st[6]; unsigned kernels = 0; unsigned long long traced = 0; unsigned maxpass = 0; int bits = 1; while ((1u << bits) < (mode ? 8u : 1u) * T.ntl) ++bits;
            std::vector<cudaEvent_t> pool(32768); for (auto &e : pool) CK(cudaEventCreate(&e));
            for (int r = 0; r <= reps; ++r) {
                size_t ne = 0; std::vector<std::pair<int, std::pair<cudaEvent_t, cudaEvent_t>>> marks; cudaEvent_t last;
                auto mark = [&]() { if (ne >= pool.size()) { fprintf(stderr, "saw: out of events\n"); exit(2); } cudaEvent_t e = pool[ne++]; CK(cudaEventRecord(e)); return e; };
                auto stage = [&](int k) { cudaEvent_t e = mark(); marks.push_back({k, {last, e}}); last = e; };
                kernels = 0; traced = 0; maxpass = 0;
                CK(cudaDeviceSynchronize()); CK(cudaEventRecord(ev0)); last = mark();
                for (unsigned b0 = 0; b0 < n; b0 += B) {
                    const unsigned bn = std::min(B, n - b0);
                    CK(cudaMemsetAsync(d_count, 0, 4)); saw_bin_first<<<(bn + 255) / 256, 256>>>(d_top, d, d_rays, d_state, b0, bn, T.ntl, mode, k0, i0, d_count); CK(cudaGetLastError());
                    stage(0); unsigned m = 0; CK(cudaMemcpy(&m, d_count, 4, cudaMemcpyDeviceToHost)); stage(5);
                    for (unsigned pass = 0; m; ++pass) {
                        if (pass >= 400) { fprintf(stderr, "saw: pass limit\n"); return 4; }
                        size_t sbz = sort_bytes; CK(cub::DeviceRadixSort::SortPairs(d_tmp, sbz, k0, k1, i0, i1, (int)m, 0, bits)); stage(1);
                        gather(d_rays, i1, d_start, m, 1); stage(2);
                        trace(m); stage(3); ++kernels; traced += m; maxpass = std::max(maxpass, pass + 1);
                        CK(cudaMemsetAsync(d_count, 0, 4)); saw_update<<<(m + 255) / 256, 256>>>(d_top, d, d_rays, d_state, i1, dout, m, T.ntl, mode, k0, i0, d_count, d_unf); CK(cudaGetLastError());
                        stage(0); unsigned nm = 0; CK(cudaMemcpy(&nm, d_count, 4, cudaMemcpyDeviceToHost)); stage(5); m = nm;
                    }
                }
                saw_state_out<<<(n + 255) / 256, 256>>>(d_state, n, dres); CK(cudaGetLastError()); stage(4);
                CK(cudaEventRecord(ev1)); CK(cudaEventSynchronize(ev1)); float t; CK(cudaEventElapsedTime(&t, ev0, ev1));
                if (r) { ms.push_back(t); float acc[6] = {0, 0, 0, 0, 0, 0}; for (auto &mk : marks) { float x; CK(cudaEventElapsedTime(&x, mk.second.first, mk.second.second)); acc[mk.first] += x; } for (int k = 0; k < 6; ++k) st[k].push_back(acc[k]); }
            }
            CK(cudaMemcpy(&unf, d_unf, 4, cudaMemcpyDeviceToHost)); CK(cudaMemset(d_unf, 0, 4));
            unsigned u2; check(dres, nullptr, wrong, ties, u2);
            char b[420]; snprintf(b, sizeof b, ", \"treelets\": %u, \"traces_per_ray\": %.4f, \"kernels\": %u, \"max_passes\": %u, \"bin_ms\": %.4f, \"sort_ms\": %.4f, \"gather_ms\": %.4f, \"trace_ms\": %.4f, \"writeback_ms\": %.4f, \"host_ms\": %.4f, \"key_bits\": %d",
                                  T.ntl, (double)traced / n, kernels, maxpass, med(st[0]), med(st[1]), med(st[2]), med(st[3]), med(st[4]), med(st[5]), bits);
            emit(arm, ms, b, wrong, ties, unf);
            for (auto &e : pool) CK(cudaEventDestroy(e)); CK(cudaFree(d_top)); CK(cudaFree(d_start));
        } else if (arm == "probe") {   // one warp: starts from SAW_PROBE (treelet rank at depth 2 per ray, -1 = root); prints our answers next to OptiX's
            if (n != 32) { fprintf(stderr, "saw: probe needs 32 rays\n"); return 2; }
            std::vector<unsigned char> G(C.gas_bytes); CK(cudaMemcpy(G.data(), (void *)C.gas, G.size(), cudaMemcpyDeviceToHost));
            std::vector<unsigned> sw(32, rootw); std::vector<int> rank(32, -1);
            if (getenv("SAW_PROBE")) { const SawTop T = saw_top(G, C.gas, C.root, 2); std::istringstream ps(env("SAW_PROBE", "")); for (int i = 0; i < 32; ++i) { std::string tok; if (!std::getline(ps, tok, ',')) break; rank[i] = atoi(tok.c_str()) % (int)T.ntl; if (rank[i] >= 0) { if (base_kernel) return 2; sw[i] = T.startw[rank[i]]; } } }
            unsigned *dsw; CK(cudaMalloc((void **)&dsw, 128)); CK(cudaMemcpy(dsw, sw.data(), 128, cudaMemcpyHostToDevice));
            CK(cudaMemset(dout, 0x77, 16ull * maxlanes)); gather(d_rays, nullptr, dsw, 32, 0);
            CK(cudaEventRecord(ev0)); trace(32); CK(cudaEventRecord(ev1)); CK(cudaDeviceSynchronize()); float t; CK(cudaEventElapsedTime(&t, ev0, ev1));
            uint4 o[32]; CK(cudaMemcpy(o, dout, sizeof o, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 32; ++i) fprintf(jf, "{\"lane\": %d, \"treelet\": %d, \"words\": [%u, %u, %u, %u], \"optix\": [%u, %u, %u]}\n", i, rank[i], o[i].x, o[i].y, o[i].z, o[i].w, ref[i].hit, ref[i].prim, *(unsigned *)&ref[i].t);
            printf("SAW probe %.4f ms, lane 0 words %x %x %x %x\n", t, o[0].x, o[0].y, o[0].z, o[0].w);
        } else { fprintf(stderr, "saw: unknown arm %s\n", arm.c_str()); return 2; }
    }
    fclose(jf);
    return 0;
}
