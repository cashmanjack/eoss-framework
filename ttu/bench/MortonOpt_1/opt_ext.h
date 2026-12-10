// MortonOpt_1: host side of the indirect index experiments around the light triangle kernel (ttu_one after build_patch). Included into a generated copy of setup3.cu (opt_build.py).
// din = [128 words constants][ray_idx[MOPT_CAP]][rays, 32 bytes each: the application's {o, tmin, d, tmax}; ray n is a dummy miss ray for the padding lanes].
// MOPT_KIND (which kernel binary is running): base = the plain light kernel (ray records {oz, tmin, dx, dy, dz, tmax, ox, oy} built by a gather), ind = indexed, hits[idx], seq = indexed, hits[lane] with idx.
// Arms (env MOPT_ARMS): ox_nat | gnat (base: gather + trace, natural) | gmo (base: F688's Morton pipeline: key+sort, gather, trace, scatter) | nat (ind/seq: identity index)
//   | K:<key> (ind/seq: key + sort, then trace). Keys: mo:W (30 bit origin Morton, radix bits [30-W, 30); W 32 = [0, 32)) | oct:b:hi|lo (3b bit origin Morton and the 3 bit direction octant)
//   | oh:b:k:om|dm|il (3b origin bits and 2k octahedral direction bits: origin major, direction major, 5D interleave).
// Env: MOPT_RAYS (Ray8 file), MOPT_REF (stored RefOut of the same rays, optional), MOPT_OUT (jsonl, mode x), MOPT_W (warps per block), MOPT_REPS.
#ifndef MOPT_CAP
#define MOPT_CAP (1 << 23)
#endif
#define MOPT_RAYW (128u + MOPT_CAP)   // first ray word of din

__global__ void mo_gather8(const Ray8 *rays, const unsigned *idx, unsigned n, Ray8 *dst) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[i] = rays[idx[i]]; }
__global__ void mo_scatter_ref(const RefOut *res, const unsigned *ids, unsigned n, RefOut *dst) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[ids[i]] = res[i]; }

struct OptCtx { const unsigned *consts; OptixPipeline pipe; const OptixShaderBindingTable *sbt; Params prm; };

__device__ __forceinline__ unsigned mo_part(unsigned v, int bits, int stride, int off) { unsigned c = 0; for (int b = 0; b < bits; ++b) c |= ((v >> b) & 1u) << (stride * b + off); return c; }
__device__ __forceinline__ unsigned mo_m3(const float *o, float3 lo, float3 inv, int b)
{
    unsigned q[3]; const float s = (float)(1u << b);
    for (int a = 0; a < 3; ++a) { const float l = a == 0 ? lo.x : a == 1 ? lo.y : lo.z, v = a == 0 ? inv.x : a == 1 ? inv.y : inv.z; q[a] = (unsigned)min(max((int)((o[a] - l) * v * s), 0), (int)(1u << b) - 1); }
    return mo_part(q[0], b, 3, 0) | mo_part(q[1], b, 3, 1) | mo_part(q[2], b, 3, 2);
}
// type 0: origin Morton (b = 10); 1: octant major; 2: octant minor; 3: origin major; 4: direction major; 5: five way interleave
__global__ void mo_key(const Ray8 *r, unsigned n, int type, int b, int k, float3 lo, float3 inv, unsigned *key, unsigned *val)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const Ray8 y = r[i]; val[i] = i;
    if (type <= 2) {
        const unsigned m = mo_m3(y.o, lo, inv, b), oct = (y.d[0] >= 0) | ((y.d[1] >= 0) << 1) | ((y.d[2] >= 0) << 2);
        key[i] = type == 0 ? m : type == 1 ? (oct << (3 * b)) | m : (m << 3) | oct;
        return;
    }
    const float l1 = fabsf(y.d[0]) + fabsf(y.d[1]) + fabsf(y.d[2]); float u = y.d[0] / l1, v = y.d[1] / l1;
    if (y.d[2] < 0.f) { const float u2 = (1.f - fabsf(v)) * (u >= 0.f ? 1.f : -1.f), v2 = (1.f - fabsf(u)) * (v >= 0.f ? 1.f : -1.f); u = u2; v = v2; }
    const int top = (1 << k) - 1; const unsigned qu = (unsigned)min(max((int)((u * 0.5f + 0.5f) * (float)(1 << k)), 0), top), qv = (unsigned)min(max((int)((v * 0.5f + 0.5f) * (float)(1 << k)), 0), top);
    if (type == 3 || type == 4) {
        const unsigned m = mo_m3(y.o, lo, inv, b), dm = mo_part(qu, k, 2, 0) | mo_part(qv, k, 2, 1);
        key[i] = type == 3 ? (m << (2 * k)) | dm : (dm << (3 * b)) | m;
        return;
    }
    unsigned q[5]; int nb[5] = {b, b, b, k, k};
    const float s = (float)(1u << b);
    for (int a = 0; a < 3; ++a) { const float l = a == 0 ? lo.x : a == 1 ? lo.y : lo.z, w = a == 0 ? inv.x : a == 1 ? inv.y : inv.z; q[a] = (unsigned)min(max((int)((y.o[a] - l) * w * s), 0), (int)(1u << b) - 1); }
    q[3] = qu; q[4] = qv;
    unsigned c = 0; const int mx = b > k ? b : k;
    for (int bit = mx - 1; bit >= 0; --bit) for (int a = 0; a < 5; ++a) { const int p = bit - (mx - nb[a]); if (p >= 0) c = (c << 1) | ((q[a] >> p) & 1u); }   // coordinates aligned at their most significant bits
    key[i] = c;
}
__global__ void mo_gather(const Ray8 *rays, const unsigned *idx, unsigned n, unsigned lanes, unsigned *rec)   // base kernel records {oz, tmin, dx, dy, dz, tmax, ox, oy}
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= lanes) return;
    const Ray8 r = rays[i < n ? (idx ? idx[i] : i) : n]; uint4 *q = (uint4 *)(rec + 8ull * i);
    q[0] = make_uint4(__float_as_uint(r.o[2]), __float_as_uint(r.tmin), __float_as_uint(r.d[0]), __float_as_uint(r.d[1]));
    q[1] = make_uint4(__float_as_uint(r.d[2]), __float_as_uint(r.tmax), __float_as_uint(r.o[0]), __float_as_uint(r.o[1]));
}
__global__ void mo_scatter(const uint4 *res, const unsigned *ids, unsigned n, uint4 *dst) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) dst[ids[i]] = res[i]; }

static int opt_main(OptCtx &C)
{
    auto env = [](const char *k, const char *d) { const char *v = getenv(k); return std::string(v ? v : d); };
    const std::string rf = env("MOPT_RAYS", ""), outf = env("MOPT_OUT", ""), arms_s = env("MOPT_ARMS", ""), kind = env("MOPT_KIND", "");
    std::string outp = outf; { const size_t at = outp.find("PID"); if (at != std::string::npos) outp.replace(at, 3, std::to_string((long)getpid())); }   // the stage gate runs several cases with one environment
    const unsigned W = (unsigned)atoi(env("MOPT_W", "16").c_str()); const int reps = atoi(env("MOPT_REPS", "5").c_str());
    const bool isbase = kind == "base" || kind == "basec", isind = kind == "ind" || kind == "indc", isstrip = kind.rfind("st", 0) == 0, isseq = isstrip || kind == "seq" || kind == "seqc";
    const unsigned S = isstrip ? (unsigned)(kind[2] - '0') : 1u;   // rays per lane (L1Fix_1 strips)
    if (!(isbase || isind || isseq) || (S != 1 && S != 2 && S != 4)) { fprintf(stderr, "mopt: MOPT_KIND\n"); return 2; }
    std::vector<Ray8> rays; { FILE *f = fopen(rf.c_str(), "rb"); if (!f) { fprintf(stderr, "mopt: MOPT_RAYS %s\n", rf.c_str()); return 2; } fseek(f, 0, SEEK_END); rays.resize(ftell(f) / sizeof(Ray8)); fseek(f, 0, SEEK_SET); if (fread(rays.data(), sizeof(Ray8), rays.size(), f) != rays.size()) return 2; fclose(f); }
    const unsigned n = (unsigned)rays.size(); if (!n || n > MOPT_CAP) { fprintf(stderr, "mopt: ray count %u\n", n); return 2; }
    FILE *jf = fopen(outp.c_str(), "wx"); if (!jf) { fprintf(stderr, "mopt: refusing to overwrite %s\n", outp.c_str()); return 2; }
    const unsigned BL = 32u * W, lanes = (n + BL * S - 1) / (BL * S) * BL, blocks = lanes / BL, npos = lanes * S;   // npos = ray positions (padding positions hold the dummy ray)
    if (npos > MOPT_CAP) { fprintf(stderr, "mopt: positions %u\n", npos); return 2; }
    // din of the indexed kernels; the base kernel gets its own din with gathered records at word 128
    unsigned *din, *dbase = nullptr; const size_t din_words = (size_t)MOPT_RAYW + 8ull * (n + 1); CK(cudaMalloc((void **)&din, din_words * 4)); CK(cudaMemset(din, 0, din_words * 4));
    { std::vector<unsigned> c(128, 0); memcpy(c.data(), C.consts, 96 * 4); CK(cudaMemcpy(din, c.data(), 512, cudaMemcpyHostToDevice));
      if (isbase) { CK(cudaMalloc((void **)&dbase, (128ull + 8ull * lanes) * 4)); CK(cudaMemcpy(dbase, c.data(), 512, cudaMemcpyHostToDevice)); } }
    unsigned *didx = din + 128; Ray8 *d_rays = (Ray8 *)(din + MOPT_RAYW);
    CK(cudaMemcpy(d_rays, rays.data(), (size_t)n * 32, cudaMemcpyHostToDevice));
    { const Ray8 dummy{{100.f, 100.f, 100.f}, 0.f, {0.f, 0.f, 1.f}, 1e-3f}; CK(cudaMemcpy(d_rays + n, &dummy, 32, cudaMemcpyHostToDevice)); }
    { std::vector<unsigned> id(npos); for (unsigned i = 0; i < npos; ++i) id[i] = i < n ? i : n; CK(cudaMemcpy(didx, id.data(), 4ull * npos, cudaMemcpyHostToDevice)); }   // identity; the entries past n stay the dummy ray
    const unsigned nout = npos > n + 1 ? npos : n + 1; uint4 *dout, *dres; CK(cudaMalloc((void **)&dout, 16ull * nout)); CK(cudaMalloc((void **)&dres, 16ull * n));
    unsigned *k0, *k1, *v0, *v1; CK(cudaMalloc((void **)&k0, 4ull * n)); CK(cudaMalloc((void **)&k1, 4ull * n)); CK(cudaMalloc((void **)&v0, 4ull * n)); CK(cudaMalloc((void **)&v1, 4ull * n));
    size_t sort_bytes = 0; CK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, k0, k1, v0, v1, (int)n)); void *d_tmp; CK(cudaMalloc(&d_tmp, sort_bytes));
    float olo[3] = {1e30f, 1e30f, 1e30f}, ohi[3] = {-1e30f, -1e30f, -1e30f}; for (const Ray8 &r : rays) for (int a = 0; a < 3; ++a) { olo[a] = std::min(olo[a], r.o[a]); ohi[a] = std::max(ohi[a], r.o[a]); }
    const float3 mlo = make_float3(olo[0], olo[1], olo[2]), minv = make_float3(1.f / std::max(ohi[0] - olo[0], 1e-20f), 1.f / std::max(ohi[1] - olo[1], 1e-20f), 1.f / std::max(ohi[2] - olo[2], 1e-20f));   // origin bounds: computed once on the host, not timed (as F688)
    // OptiX reference of every ray, natural order
    Params pm = C.prm; pm.n = n; pm.rays = d_rays; CK(cudaMalloc((void **)&pm.out, (size_t)n * sizeof(RefOut))); CK(cudaMalloc((void **)&pm.inst, 18 * 8)); CUdeviceptr dpm; CK(cudaMalloc((void **)&dpm, sizeof pm));
    CK(cudaMemcpy((void *)dpm, &pm, sizeof pm, cudaMemcpyHostToDevice));
    OX(optixLaunch(C.pipe, 0, dpm, sizeof pm, C.sbt, n, 1, 1)); CK(cudaDeviceSynchronize());
    std::vector<RefOut> ref(n); CK(cudaMemcpy(ref.data(), pm.out, (size_t)n * sizeof(RefOut), cudaMemcpyDeviceToHost));
    if (getenv("MOPT_REF")) {
        FILE *f = fopen(getenv("MOPT_REF"), "rb"); if (!f) return 2; std::vector<RefOut> r2(n); if (fread(r2.data(), sizeof(RefOut), n, f) != n) return 2; fclose(f); unsigned bad = 0, tie = 0;
        for (unsigned i = 0; i < n; ++i) { if (ref[i].hit != r2[i].hit || (ref[i].hit && ref[i].t != r2[i].t)) ++bad; else if (ref[i].hit && ref[i].prim != r2[i].prim) ++tie; }
        fprintf(jf, "{\"arm\": \"stored_reference\", \"differ\": %u, \"ties\": %u}\n", bad, tie); printf("MOPT stored reference: differ %u ties %u\n", bad, tie); }
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.f : v[v.size() / 2]; };
    // records {hit, prim, t, rounds left | idx}. perm = nullptr: record i answers ray i; by_idx: the fourth word names the ray; else perm[i] names it
    auto check = [&](const uint4 *dev, const unsigned *dperm, bool by_idx, unsigned &wrong, unsigned &ties, unsigned &unf) {
        std::vector<uint4> o(n); CK(cudaMemcpy(o.data(), dev, 16ull * n, cudaMemcpyDeviceToHost)); wrong = ties = unf = 0;
        std::vector<unsigned> perm; if (dperm) { perm.resize(n); CK(cudaMemcpy(perm.data(), dperm, 4ull * n, cudaMemcpyDeviceToHost)); }
        std::vector<unsigned char> seen(by_idx ? n : 0);
        for (unsigned i = 0; i < n; ++i) { const uint4 &x = o[i]; unsigned j = i;
            if (by_idx) { j = x.w; if (j >= n || seen[j]) { ++wrong; continue; } seen[j] = 1; } else { if (dperm) j = perm[i]; if (!x.w) ++unf; }
            const RefOut &y = ref[j]; const bool hit = x.x == 1; const float t = fabsf(*(const float *)&x.z);
            if (x.x > 1 || hit != (y.hit != 0)) ++wrong; else if (hit) { if ((x.y & 0x1fffffffu) != y.prim) { if (std::fabs(t - y.t) <= 1e-5f * std::fabs(y.t) + 1e-7f) ++ties; else ++wrong; } else if (t != y.t) ++wrong; } } };
    cudaEvent_t m[6]; for (auto &e : m) CK(cudaEventCreate(&e));
    auto stamp = [&](int k) { CK(cudaEventRecord(m[k])); };
    auto between = [&](int a, int b) { float t; CK(cudaEventElapsedTime(&t, m[a], m[b])); return t; };
    auto trace = [&](const unsigned *in) { ttu_one<<<blocks, BL>>>(in, (unsigned *)dout); CK(cudaGetLastError()); };
    const int g = (int)((n + 255) / 256);
    std::istringstream as(arms_s); std::string arm;
    while (as >> arm) {
        std::vector<float> e2e, st[4]; unsigned wrong = 0, ties = 0, unf = 0; char extra[240] = {0};
        CK(cudaMemset(dout, 0x77, 16ull * nout)); CK(cudaMemset(dres, 0x77, 16ull * n));
        auto emit = [&](const std::string &name) {
            fprintf(jf, "{\"arm\": \"%s\", \"kind\": \"%s\", \"rays\": %u, \"warps_per_block\": %u, \"median_ms\": %.4f, \"ms\": [", name.c_str(), kind.c_str(), n, W, med(e2e)); for (size_t i = 0; i < e2e.size(); ++i) fprintf(jf, "%s%.4f", i ? "," : "", e2e[i]);
            fprintf(jf, "], \"wrong\": %u, \"ties\": %u, \"unfinished\": %u%s}\n", wrong, ties, unf, extra); fflush(jf);
            printf("MOPT %s %s median %.4f ms wrong %u ties %u unfinished %u %s\n", kind.c_str(), name.c_str(), med(e2e), wrong, ties, unf, extra); };
        if (arm == "ox_nat") {
            for (int r = 0; r <= reps; ++r) { stamp(0); OX(optixLaunch(C.pipe, 0, dpm, sizeof pm, C.sbt, n, 1, 1)); stamp(1); CK(cudaEventSynchronize(m[1])); if (r) e2e.push_back(between(0, 1)); }
            emit(arm);
        } else if (arm == "oxmo") {   // F688's pipeline with OptiX as the trace: key + sort, gather the 32 byte rays, optixLaunch, scatter OptiX's own records back into ray order
            Ray8 *dsr; RefOut *dso, *dsc; CK(cudaMalloc((void **)&dsr, 32ull * n)); CK(cudaMalloc((void **)&dso, (size_t)n * sizeof(RefOut))); CK(cudaMalloc((void **)&dsc, (size_t)n * sizeof(RefOut)));
            Params p2 = pm; p2.rays = dsr; p2.out = dso; CUdeviceptr dp2; CK(cudaMalloc((void **)&dp2, sizeof p2)); CK(cudaMemcpy((void *)dp2, &p2, sizeof p2, cudaMemcpyHostToDevice));
            for (int r = 0; r <= reps; ++r) {
                stamp(0); mo_key<<<g, 256>>>(d_rays, n, 0, 5, 0, mlo, minv, k0, v0); size_t z = sort_bytes; CK(cub::DeviceRadixSort::SortPairs(d_tmp, z, k0, k1, v0, v1, (int)n, 0, 15));
                stamp(1); mo_gather8<<<g, 256>>>(d_rays, v1, n, dsr); stamp(2); OX(optixLaunch(C.pipe, 0, dp2, sizeof p2, C.sbt, n, 1, 1));
                stamp(3); mo_scatter_ref<<<g, 256>>>(dso, v1, n, dsc); stamp(4); CK(cudaEventSynchronize(m[4])); if (r) { e2e.push_back(between(0, 4)); for (int k = 0; k < 4; ++k) st[k].push_back(between(k, k + 1)); } }
            std::vector<RefOut> o(n); CK(cudaMemcpy(o.data(), dsc, (size_t)n * sizeof(RefOut), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < n; ++i) { if (o[i].hit != ref[i].hit || (ref[i].hit && o[i].t != ref[i].t)) ++wrong; else if (ref[i].hit && o[i].prim != ref[i].prim) ++ties; }
            CK(cudaFree(dsr)); CK(cudaFree(dso)); CK(cudaFree(dsc));
            snprintf(extra, sizeof extra, ", \"sort_ms\": %.4f, \"gather_ms\": %.4f, \"trace_ms\": %.4f, \"scatter_ms\": %.4f", med(st[0]), med(st[1]), med(st[2]), med(st[3])); emit(arm);
        } else if (arm == "gnat" || arm == "gmo") {   // base kernel, F688's pipelines
            if (!isbase) return 2; const bool mo = arm == "gmo";
            if (!mo) { mo_gather<<<(lanes + 255) / 256, 256>>>(d_rays, nullptr, n, lanes, dbase + 128); }
            for (int r = 0; r <= reps; ++r) {
                stamp(0);
                if (mo) { mo_key<<<g, 256>>>(d_rays, n, 0, 5, 0, mlo, minv, k0, v0); size_t z = sort_bytes; CK(cub::DeviceRadixSort::SortPairs(d_tmp, z, k0, k1, v0, v1, (int)n, 0, 15)); }
                stamp(1); if (mo) mo_gather<<<(lanes + 255) / 256, 256>>>(d_rays, v1, n, lanes, dbase + 128);
                stamp(2); trace(dbase); stamp(3); if (mo) mo_scatter<<<g, 256>>>(dout, v1, n, dres);
                stamp(4); CK(cudaEventSynchronize(m[4])); if (r) { e2e.push_back(between(0, 4)); for (int k = 0; k < 4; ++k) st[k].push_back(between(k, k + 1)); } }
            check(mo ? dres : dout, nullptr, false, wrong, ties, unf);
            snprintf(extra, sizeof extra, ", \"sort_ms\": %.4f, \"gather_ms\": %.4f, \"trace_ms\": %.4f, \"scatter_ms\": %.4f", med(st[0]), med(st[1]), med(st[2]), med(st[3])); emit(arm);
        } else if (arm == "nat" || arm.rfind("K:", 0) == 0) {
            if (isbase) return 2;
            int type = -1, b = 10, k = 0, lo = 0, hi = 0;
            if (arm != "nat") {
                char a1[8] = {0}; int w = 0;
                if (sscanf(arm.c_str(), "K:mo:%d", &w) == 1 && w >= 3 && w <= 32) { type = 0; b = 10; hi = w == 32 ? 32 : 30; lo = w == 32 ? 0 : 30 - w; }
                else if (sscanf(arm.c_str(), "K:oct:%d:%2s", &b, a1) == 2 && b >= 1 && b <= 9) { type = !strcmp(a1, "hi") ? 1 : !strcmp(a1, "lo") ? 2 : -1; hi = 3 * b + 3; }
                else if (sscanf(arm.c_str(), "K:oh:%d:%d:%2s", &b, &k, a1) == 3 && b >= 1 && b <= 8 && k >= 1 && k <= 10 && 3 * b + 2 * k <= 32) { type = !strcmp(a1, "om") ? 3 : !strcmp(a1, "dm") ? 4 : !strcmp(a1, "il") ? 5 : -1; hi = 3 * b + 2 * k; }
                if (type < 0) { fprintf(stderr, "mopt: bad key %s\n", arm.c_str()); return 2; }
            }
            if (type < 0) { std::vector<unsigned> id(n); for (unsigned i = 0; i < n; ++i) id[i] = i; CK(cudaMemcpy(didx, id.data(), 4ull * n, cudaMemcpyHostToDevice)); }
            for (int r = 0; r <= reps; ++r) {
                stamp(0); if (type >= 0) mo_key<<<g, 256>>>(d_rays, n, type, b, k, mlo, minv, k0, v0);
                stamp(1); if (type >= 0) { size_t z = sort_bytes; CK(cub::DeviceRadixSort::SortPairs(d_tmp, z, k0, k1, v0, didx, (int)n, lo, hi)); }   // the sorted indices land where the kernel reads them
                stamp(2); trace(din); stamp(3); CK(cudaEventSynchronize(m[3])); if (r) { e2e.push_back(between(0, 3)); for (int q = 0; q < 3; ++q) st[q].push_back(between(q, q + 1)); } }
            check(dout, nullptr, isseq, wrong, ties, unf);
            if (getenv("MOPT_DUMPREC")) { std::vector<uint4> o(n); CK(cudaMemcpy(o.data(), dout, 16ull * n, cudaMemcpyDeviceToHost)); FILE *df = fopen(getenv("MOPT_DUMPREC"), "wbx"); if (!df) return 2; fwrite(o.data(), 16, n, df); fclose(df); }   // OxGap_1: raw records {hit, prim, t, rounds left}
            snprintf(extra, sizeof extra, ", \"key_ms\": %.4f, \"sort_ms\": %.4f, \"trace_ms\": %.4f, \"bits\": %d", med(st[0]), med(st[1]), med(st[2]), hi - lo); emit(arm);
        } else if (arm == "words") {   // hit and miss check, one warp: print every lane's record
            if (n != 32 * S || W != 1) return 2;
            if (isbase) { mo_gather<<<(lanes + 255) / 256, 256>>>(d_rays, nullptr, n, lanes, dbase + 128); }
            stamp(0); trace(isbase ? dbase : din); stamp(1); CK(cudaDeviceSynchronize());
            std::vector<uint4> o(n); CK(cudaMemcpy(o.data(), dout, 16ull * n, cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < n; ++i) fprintf(jf, "{\"lane\": %d, \"words\": [%u, %u, %u, %u], \"optix\": [%u, %u, %u]}\n", i, o[i].x, o[i].y, o[i].z, o[i].w, ref[i].hit, ref[i].prim, *(unsigned *)&ref[i].t);
            printf("MOPT %s words %.4f ms lane 0 %x %x %x %x\n", kind.c_str(), between(0, 1), o[0].x, o[0].y, o[0].z, o[0].w);
        } else { fprintf(stderr, "mopt: unknown arm %s\n", arm.c_str()); return 2; }
    }
    fclose(jf);
    return 0;
}
