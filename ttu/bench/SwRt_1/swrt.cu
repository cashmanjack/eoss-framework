// SwRt_1: software closest hit ray tracer on our own SAH BVH (plain CUDA, no OptiX, no TTU instruction). A DIFFERENT tree from OptiX's: binned SAH, binary, at most 4 triangles per leaf,
// and a 4 wide collapse of it. Reads the triangles and rays setup3 dumped (--dump-tris: 9 floats per triangle; rays: 8 floats), checks every ray against OptiX's reference (--dump-ref: 8 u32 per ray:
// hit, t bits, primitive), times launches with CUDA events, runs the energy loop (NVML total energy counter before and after, not polled), writes a JSON.
//   swrt TRIS RAYS REF OUT.json VARIANT BLOCK REPS ENERGY_SECONDS
//   VARIANT bits: 1 first 8 stack entries in shared memory | 2 the 4 wide tree (else binary) | 4 stored entry distance, skip a popped node beyond the closest hit
#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static double med_ms(std::vector<float> v) { if (v.size() > 1) v.erase(v.begin()); std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct V3 { float x, y, z; };
struct Box { V3 lo, hi; };
static inline void grow(Box &b, const V3 &p) { b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)}; b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)}; }
static inline void grow(Box &b, const Box &o) { grow(b, o.lo); grow(b, o.hi); }
static inline Box empty_box() { return {{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}}; }
static inline float area(const Box &b) { const float dx = b.hi.x - b.lo.x, dy = b.hi.y - b.lo.y, dz = b.hi.z - b.lo.z; if (dx < 0) return 0.f; return 2.f * (dx * dy + dy * dz + dz * dx); }

// ---- binary tree, host side
struct BNode { Box box; int left = -1, right = -1; int begin = 0, end = 0; };   // leaf: left == -1
static std::vector<BNode> bn; static std::vector<int> idx; static std::vector<Box> tb; static std::vector<V3> tc;
static int MAXLEAF = 4; static const int NB = 16;

static void build_all(size_t N)
{
    bn.reserve(N); bn.push_back(BNode()); bn[0].begin = 0; bn[0].end = (int)N;
    std::vector<int> stack{0};
    while (!stack.empty()) {
        const int ni = stack.back(); stack.pop_back();
        int b = bn[ni].begin, e = bn[ni].end; const int n = e - b;
        Box box = empty_box(), cb = empty_box();
        for (int i = b; i < e; ++i) { grow(box, tb[idx[i]]); grow(cb, tc[idx[i]]); }
        bn[ni].box = box;
        if (n <= 1) continue;
        const float ex = cb.hi.x - cb.lo.x, ey = cb.hi.y - cb.lo.y, ez = cb.hi.z - cb.lo.z; const int ax = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
        auto C = [&](int t) { const V3 &c = tc[t]; return ax == 0 ? c.x : (ax == 1 ? c.y : c.z); };
        const float lo = ax == 0 ? cb.lo.x : (ax == 1 ? cb.lo.y : cb.lo.z), ext = ax == 0 ? ex : (ax == 1 ? ey : ez);
        int mid = -1;
        if (ext > 1e-12f) {
            Box bb[NB]; int cnt[NB]; for (int k = 0; k < NB; ++k) { bb[k] = empty_box(); cnt[k] = 0; }
            const float sc = NB / ext;
            for (int i = b; i < e; ++i) { const int t = idx[i]; int k = (int)((C(t) - lo) * sc); k = k < 0 ? 0 : (k >= NB ? NB - 1 : k); ++cnt[k]; grow(bb[k], tb[t]); }
            float rA[NB]; int rN[NB]; Box acc = empty_box(); int an = 0;
            for (int k = NB - 1; k >= 1; --k) { grow(acc, bb[k]); an += cnt[k]; rA[k] = area(acc); rN[k] = an; }
            Box lacc = empty_box(); int ln = 0; float best = 1e30f; int bk = -1;
            for (int k = 0; k < NB - 1; ++k) { grow(lacc, bb[k]); ln += cnt[k]; if (ln == 0 || rN[k + 1] == 0) continue; const float c = area(lacc) * ln + rA[k + 1] * rN[k + 1]; if (c < best) { best = c; bk = k; } }
            if (bk >= 0) {
                const float leafc = (float)n * area(box), splitc = best + 0.5f * area(box) * 1.0f;   // node traversal cost 0.5 triangle tests
                if (n <= MAXLEAF && leafc <= splitc) continue;
                int *p = std::partition(&idx[b], &idx[e - 1] + 1, [&](int t) { int k = (int)((C(t) - lo) * sc); k = k < 0 ? 0 : (k >= NB ? NB - 1 : k); return k <= bk; });
                mid = (int)(p - &idx[0]);
            }
        }
        if (mid <= b || mid >= e) { if (n <= MAXLEAF) continue; mid = (b + e) / 2; std::nth_element(&idx[b], &idx[mid], &idx[e - 1] + 1, [&](int x, int y) { return C(x) < C(y); }); }
        BNode L, R; L.begin = b; L.end = mid; R.begin = mid; R.end = e;
        const int li = (int)bn.size(); bn.push_back(L); bn.push_back(R); bn[ni].left = li; bn[ni].right = li + 1; bn[ni].end = e;
        stack.push_back(li + 1); stack.push_back(li);
    }
}

// ---- device node formats
struct __align__(16) BinNode { float4 a, b, c; int2 ch; int2 pad; };   // a: lminx lmaxx lminy lmaxy; b: rminx rmaxx rminy rmaxy; c: lminz lmaxz rminz rmaxz; ch: left, right
struct __align__(16) WideNode { float4 x0, x1, y0, y1, z0, z1; int4 ch; int4 pad; };   // x0 = min x of the 4 children, x1 = max x ... (empty slot: min 1e30 max -1e30, child -1)
#define LEAF(first, count) ((int)(0x80000000u | ((unsigned)(first) << 2) | (unsigned)((count) - 1)))
static std::vector<BinNode> gbin; static std::vector<WideNode> gwide;
struct Stats { size_t internal = 0, leaves = 0, maxdepth = 0; double mean_leaf_depth = 0, sah = 0; };

static Stats make_binary(size_t N)
{   // preorder numbering of the internal nodes; leaves are references with the triangle range
    Stats s; if (bn[0].left < 0) { fprintf(stderr, "tree is a single leaf\n"); exit(2); }
    std::vector<int> num(bn.size(), -1); std::vector<std::pair<int, int>> st{{0, 0}}; int next = 0; std::vector<int> order; double dsum = 0; const float A0 = area(bn[0].box);
    while (!st.empty()) {
        auto [ni, d] = st.back(); st.pop_back();
        if (bn[ni].left < 0) { ++s.leaves; dsum += d; s.maxdepth = std::max<size_t>(s.maxdepth, d); s.sah += area(bn[ni].box) / A0 * (bn[ni].end - bn[ni].begin); continue; }
        num[ni] = next++; order.push_back(ni); ++s.internal; s.sah += 0.5 * area(bn[ni].box) / A0;
        st.push_back({bn[ni].right, d + 1}); st.push_back({bn[ni].left, d + 1});
    }
    s.mean_leaf_depth = dsum / s.leaves;
    gbin.resize(order.size());
    auto ref = [&](int c) { return bn[c].left < 0 ? LEAF(bn[c].begin, bn[c].end - bn[c].begin) : num[c]; };
    for (size_t k = 0; k < order.size(); ++k) {
        const BNode &n = bn[order[k]]; const Box &l = bn[n.left].box, &r = bn[n.right].box; BinNode &g = gbin[k];
        g.a = make_float4(l.lo.x, l.hi.x, l.lo.y, l.hi.y); g.b = make_float4(r.lo.x, r.hi.x, r.lo.y, r.hi.y); g.c = make_float4(l.lo.z, l.hi.z, r.lo.z, r.hi.z);
        g.ch = make_int2(ref(n.left), ref(n.right)); g.pad = make_int2(0, 0);
    }
    (void)N; return s;
}

static Stats make_wide()
{   // collapse: a wide node takes up to 4 children, expanding the internal child of largest area first
    Stats s; std::vector<std::pair<int, int>> st{{0, 0}}; double dsum = 0; const float A0 = area(bn[0].box);
    struct Pend { int bnode; int slot_of; int wide; };
    gwide.clear(); std::vector<int> wnode_bin; gwide.push_back(WideNode()); wnode_bin.push_back(0); std::vector<int> depth{0};
    for (size_t w = 0; w < gwide.size(); ++w) {
        const int root = wnode_bin[w]; std::vector<int> ch{bn[root].left, bn[root].right};
        while (ch.size() < 4) { int bi = -1; float ba = -1; for (size_t k = 0; k < ch.size(); ++k) if (bn[ch[k]].left >= 0 && area(bn[ch[k]].box) > ba) { ba = area(bn[ch[k]].box); bi = (int)k; } if (bi < 0) break; const int c = ch[bi]; ch[bi] = bn[c].left; ch.insert(ch.begin() + bi + 1, bn[c].right); }
        float mn[3][4], mx[3][4]; int cc[4];
        for (int k = 0; k < 4; ++k) {
            if (k >= (int)ch.size()) { for (int a = 0; a < 3; ++a) { mn[a][k] = 1e30f; mx[a][k] = -1e30f; } cc[k] = -1; continue; }
            const Box &b = bn[ch[k]].box; mn[0][k] = b.lo.x; mx[0][k] = b.hi.x; mn[1][k] = b.lo.y; mx[1][k] = b.hi.y; mn[2][k] = b.lo.z; mx[2][k] = b.hi.z;
            if (bn[ch[k]].left < 0) { cc[k] = LEAF(bn[ch[k]].begin, bn[ch[k]].end - bn[ch[k]].begin); ++s.leaves; dsum += depth[w] + 1; s.maxdepth = std::max<size_t>(s.maxdepth, depth[w] + 1); s.sah += area(b) / A0 * (bn[ch[k]].end - bn[ch[k]].begin); }
            else { cc[k] = (int)gwide.size(); gwide.push_back(WideNode()); wnode_bin.push_back(ch[k]); depth.push_back(depth[w] + 1); }
        }
        WideNode &g = gwide[w];
        g.x0 = make_float4(mn[0][0], mn[0][1], mn[0][2], mn[0][3]); g.x1 = make_float4(mx[0][0], mx[0][1], mx[0][2], mx[0][3]); g.y0 = make_float4(mn[1][0], mn[1][1], mn[1][2], mn[1][3]); g.y1 = make_float4(mx[1][0], mx[1][1], mx[1][2], mx[1][3]);
        g.z0 = make_float4(mn[2][0], mn[2][1], mn[2][2], mn[2][3]); g.z1 = make_float4(mx[2][0], mx[2][1], mx[2][2], mx[2][3]); g.ch = make_int4(cc[0], cc[1], cc[2], cc[3]); g.pad = make_int4(0, 0, 0, 0);
        s.sah += 0.5 * area(bn[root].box) / A0; ++s.internal;
    }
    s.mean_leaf_depth = dsum / s.leaves; return s;
}

// ---- device code
struct Ray8 { float o[3], tmin, d[3], tmax; };
struct Hit { float t; int prim; };
__device__ __forceinline__ bool tri_hit(const float4 *tri, int k, const float ox, const float oy, const float oz, const float dx, const float dy, const float dz, float &t)
{   // Moeller Trumbore; tri k = v0, e1, e2 as 3 float4
    const float4 v0 = tri[3 * k], e1 = tri[3 * k + 1], e2 = tri[3 * k + 2];
    const float px = dy * e2.z - dz * e2.y, py = dz * e2.x - dx * e2.z, pz = dx * e2.y - dy * e2.x;
    const float det = e1.x * px + e1.y * py + e1.z * pz; if (det == 0.f) return false;
    const float inv = 1.f / det; const float sx = ox - v0.x, sy = oy - v0.y, sz = oz - v0.z;
    const float u = (sx * px + sy * py + sz * pz) * inv; if (u < 0.f || u > 1.f) return false;
    const float qx = sy * e1.z - sz * e1.y, qy = sz * e1.x - sx * e1.z, qz = sx * e1.y - sy * e1.x;
    const float v = (dx * qx + dy * qy + dz * qz) * inv; if (v < 0.f || u + v > 1.f) return false;
    t = (e2.x * qx + e2.y * qy + e2.z * qz) * inv; return true;
}
#define SS 8
template <bool COUNT, int VAR>   // VAR bit 0: shared stack head; bit 1: wide tree; bit 2: entry distance stored with every stacked node, a popped node farther than the closest hit is skipped
__global__ void __launch_bounds__(128) trace(const BinNode *bnodes, const WideNode *wnodes, const float4 *tris, const int *tid, const Ray8 *rays, unsigned n, Hit *out, unsigned *cnt)
{
    constexpr int SSN = (VAR & 1) ? SS : 0; __shared__ int sm[(VAR & 1) ? SS * 128 : 1]; __shared__ float smd[(VAR & 1) ? SS * 128 : 1]; float stkd[96];
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    const Ray8 ry = rays[r]; const float ox = ry.o[0], oy = ry.o[1], oz = ry.o[2], dx = ry.d[0], dy = ry.d[1], dz = ry.d[2];
    const float ix = 1.f / dx, iy = 1.f / dy, iz = 1.f / dz; const float bx = -ox * ix, by = -oy * iy, bz = -oz * iz;
    float tmax = ry.tmax; int best = -1; int stk[96]; int sp = 0; unsigned nn = 0, nt = 0;
    auto push = [&](int v, float d) { if (sp < SSN) { sm[sp * 128 + threadIdx.x] = v; if (VAR & 4) smd[sp * 128 + threadIdx.x] = d; } else { stk[sp - SSN] = v; if (VAR & 4) stkd[sp - SSN] = d; } ++sp; };
    float popd = 0.f;
    auto pop = [&]() { --sp; if (VAR & 4) popd = sp < SSN ? smd[sp * 128 + threadIdx.x] : stkd[sp - SSN]; return sp < SSN ? sm[sp * 128 + threadIdx.x] : stk[sp - SSN]; };
    auto popnode = [&](int &nd) { for (;;) { if (!sp) return false; nd = pop(); if (!(VAR & 4) || popd <= tmax) return true; } };
    auto leaf = [&](int ref) {
        const int first = (int)(((unsigned)ref & 0x7fffffffu) >> 2), c = (ref & 3) + 1;
        for (int k = 0; k < c; ++k) { float t; if (COUNT) ++nt; if (tri_hit(tris, first + k, ox, oy, oz, dx, dy, dz, t) && t > ry.tmin && t < tmax) { tmax = t; best = first + k; } }
    };
    int node = 0;
    if (VAR & 2) {
        for (;;) {
            const WideNode &w = wnodes[node]; if (COUNT) ++nn;
            const float4 x0 = w.x0, x1 = w.x1, y0 = w.y0, y1 = w.y1, z0 = w.z0, z1 = w.z1; const int4 ch = w.ch;
            float tn[4], hitm[4]; int cc[4] = {ch.x, ch.y, ch.z, ch.w};
            const float ax[4] = {x0.x, x0.y, x0.z, x0.w}, bxx[4] = {x1.x, x1.y, x1.z, x1.w}, ay[4] = {y0.x, y0.y, y0.z, y0.w}, byy[4] = {y1.x, y1.y, y1.z, y1.w}, az[4] = {z0.x, z0.y, z0.z, z0.w}, bzz[4] = {z1.x, z1.y, z1.z, z1.w};
            int ni = 0; int ord[4]; float od[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float t1x = fmaf(ax[k], ix, bx), t2x = fmaf(bxx[k], ix, bx), t1y = fmaf(ay[k], iy, by), t2y = fmaf(byy[k], iy, by), t1z = fmaf(az[k], iz, bz), t2z = fmaf(bzz[k], iz, bz);
                const float tnear = fmaxf(fmaxf(fminf(t1x, t2x), fminf(t1y, t2y)), fmaxf(fminf(t1z, t2z), ry.tmin)), tfar = fminf(fminf(fmaxf(t1x, t2x), fmaxf(t1y, t2y)), fminf(fmaxf(t1z, t2z), tmax));
                tn[k] = tnear; hitm[k] = (cc[k] != -1 && tnear <= tfar) ? 1.f : 0.f;
            }
            // leaves first (in slot order), internal hits collected and sorted by entry distance
#pragma unroll
            for (int k = 0; k < 4; ++k) if (hitm[k] != 0.f) { if (cc[k] < 0) leaf(cc[k]); else { ord[ni] = cc[k]; od[ni] = tn[k]; ++ni; } }
            for (int a = 1; a < ni; ++a) { const int o = ord[a]; const float d = od[a]; int b = a - 1; while (b >= 0 && od[b] > d) { ord[b + 1] = ord[b]; od[b + 1] = od[b]; --b; } ord[b + 1] = o; od[b + 1] = d; }
            if (ni) { for (int a = ni - 1; a >= 1; --a) push(ord[a], od[a]); node = ord[0]; continue; }
            if (!popnode(node)) break;
        }
    } else {
        for (;;) {
            const BinNode &g = bnodes[node]; if (COUNT) ++nn;
            const float4 a = g.a, b = g.b, c = g.c; const int2 ch = g.ch;
            const float t1x = fmaf(a.x, ix, bx), t2x = fmaf(a.y, ix, bx), t1y = fmaf(a.z, iy, by), t2y = fmaf(a.w, iy, by), t1z = fmaf(c.x, iz, bz), t2z = fmaf(c.y, iz, bz);
            const float ln = fmaxf(fmaxf(fminf(t1x, t2x), fminf(t1y, t2y)), fmaxf(fminf(t1z, t2z), ry.tmin)), lf = fminf(fminf(fmaxf(t1x, t2x), fmaxf(t1y, t2y)), fminf(fmaxf(t1z, t2z), tmax));
            const float s1x = fmaf(b.x, ix, bx), s2x = fmaf(b.y, ix, bx), s1y = fmaf(b.z, iy, by), s2y = fmaf(b.w, iy, by), s1z = fmaf(c.z, iz, bz), s2z = fmaf(c.w, iz, bz);
            const float rn = fmaxf(fmaxf(fminf(s1x, s2x), fminf(s1y, s2y)), fmaxf(fminf(s1z, s2z), ry.tmin)), rf = fminf(fminf(fmaxf(s1x, s2x), fmaxf(s1y, s2y)), fminf(fmaxf(s1z, s2z), tmax));
            bool hl = ln <= lf, hr = rn <= rf; int c0 = ch.x, c1 = ch.y;
            if (hl && hr && rn < ln) { const int t = c0; c0 = c1; c1 = t; }   // near child first
            bool h0 = (c0 == ch.x) ? hl : hr, h1 = (c0 == ch.x) ? hr : hl;
            if (h0 && c0 < 0) { leaf(c0); h0 = false; }
            if (h1 && c1 < 0) { leaf(c1); h1 = false; }
            if (h0 && h1) { push(c1, c1 == ch.x ? ln : rn); node = c0; continue; }
            if (h0) { node = c0; continue; }
            if (h1) { node = c1; continue; }
            if (!popnode(node)) break;
        }
    }
    Hit h; h.prim = best < 0 ? -1 : tid[best]; h.t = best < 0 ? 0.f : tmax; out[r] = h;
    if (COUNT) { cnt[2 * r] = nn; cnt[2 * r + 1] = nt; }
}

int main(int argc, char **argv)
{
    if (argc < 9) { fprintf(stderr, "swrt TRIS RAYS REF OUT.json VARIANT BLOCK REPS ENERGY_S\n"); return 2; }
    auto slurp = [](const char *f, size_t &bytes) { FILE *p = fopen(f, "rb"); if (!p) { fprintf(stderr, "cannot read %s\n", f); exit(2); } fseek(p, 0, SEEK_END); bytes = ftell(p); fseek(p, 0, SEEK_SET); std::vector<char> v(bytes); if (fread(v.data(), 1, bytes, p) != bytes) exit(2); fclose(p); return v; };
    size_t bt, br, bf; auto vt = slurp(argv[1], bt); auto vr = slurp(argv[2], br); auto vf = slurp(argv[3], bf);
    if (getenv("SWRT_LEAF")) MAXLEAF = atoi(getenv("SWRT_LEAF")); if (MAXLEAF < 1 || MAXLEAF > 4) { fprintf(stderr, "SWRT_LEAF 1..4\n"); return 2; }
    const int var = atoi(argv[5]), block = atoi(argv[6]), reps = atoi(argv[7]); const double energy_s = atof(argv[8]); const size_t N = bt / 36, n = br / 32;
    if (n * 8 != bf / 4 || var < 0 || var > 7 || (block != 32 && block != 64 && block != 128)) { fprintf(stderr, "bad arguments (rays %zu ref words %zu)\n", n, bf / 4); return 2; }
    const float *T = (const float *)vt.data(); const Ray8 *Rh = (const Ray8 *)vr.data(); const unsigned *ref = (const unsigned *)vf.data();
    double t0 = now_s(); tb.resize(N); tc.resize(N); idx.resize(N);
    for (size_t i = 0; i < N; ++i) { Box b = empty_box(); for (int k = 0; k < 3; ++k) grow(b, V3{T[9 * i + 3 * k], T[9 * i + 3 * k + 1], T[9 * i + 3 * k + 2]}); tb[i] = b; tc[i] = {(b.lo.x + b.hi.x) / 2, (b.lo.y + b.hi.y) / 2, (b.lo.z + b.hi.z) / 2}; idx[i] = (int)i; }
    build_all(N); const double build_s = now_s() - t0;
    Stats sb = make_binary(N), sw = make_wide();
    std::vector<float4> tri(3 * N); std::vector<int> tid(N);
    for (size_t k = 0; k < N; ++k) { const int i = idx[k]; const float *p = T + 9 * (size_t)i; tid[k] = i; tri[3 * k] = make_float4(p[0], p[1], p[2], 0); tri[3 * k + 1] = make_float4(p[3] - p[0], p[4] - p[1], p[5] - p[2], 0); tri[3 * k + 2] = make_float4(p[6] - p[0], p[7] - p[1], p[8] - p[2], 0); }
    if (sb.maxdepth > 90 || sw.maxdepth * 3 > 90) { fprintf(stderr, "tree too deep for the 96 entry stack\n"); return 2; }
    printf("tree: %zu triangles, build %.2f s | binary: %zu internal, %zu leaves, depth max %zu mean leaf %.1f, SAH %.1f, %.1f MB | wide4: %zu nodes, %zu leaves, depth max %zu mean leaf %.1f, SAH %.1f, %.1f MB\n", N, build_s,
           sb.internal, sb.leaves, sb.maxdepth, sb.mean_leaf_depth, sb.sah, (gbin.size() * sizeof(BinNode)) / 1e6, sw.internal, sw.leaves, sw.maxdepth, sw.mean_leaf_depth, sw.sah, (gwide.size() * sizeof(WideNode)) / 1e6);
    CK(cudaSetDevice(0)); BinNode *dbn; WideNode *dwn; float4 *dtri; int *dtid; Ray8 *dr; Hit *dout; unsigned *dcnt;
    CK(cudaMalloc(&dbn, gbin.size() * sizeof(BinNode))); CK(cudaMemcpy(dbn, gbin.data(), gbin.size() * sizeof(BinNode), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dwn, gwide.size() * sizeof(WideNode))); CK(cudaMemcpy(dwn, gwide.data(), gwide.size() * sizeof(WideNode), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dtri, tri.size() * 16)); CK(cudaMemcpy(dtri, tri.data(), tri.size() * 16, cudaMemcpyHostToDevice)); CK(cudaMalloc(&dtid, N * 4)); CK(cudaMemcpy(dtid, tid.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dr, n * 32)); CK(cudaMemcpy(dr, Rh, n * 32, cudaMemcpyHostToDevice)); CK(cudaMalloc(&dout, n * 8)); CK(cudaMalloc(&dcnt, n * 8));
    const unsigned grid = (unsigned)((n + block - 1) / block);
    auto launch = [&]() {
        switch (var) {
#define TC(V) case V: trace<false, V><<<grid, block>>>(dbn, dwn, dtri, dtid, dr, (unsigned)n, dout, nullptr); break;
            TC(0) TC(1) TC(2) TC(3) TC(4) TC(5) TC(6) default: trace<false, 7><<<grid, block>>>(dbn, dwn, dtri, dtid, dr, (unsigned)n, dout, nullptr); } };
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); std::vector<float> ms;
    const bool noclear = getenv("SWRT_NOCLEAR") != nullptr;   // F724: clear the 8 MB output only before the first launch (the kernel stores every record)
    for (int k = 0; k < reps; ++k) { if (k == 0 || !noclear) CK(cudaMemset(dout, 0, n * 8)); CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError()); float m; CK(cudaEventElapsedTime(&m, e0, e1)); ms.push_back(m); }
    std::vector<Hit> out(n); CK(cudaMemcpy(out.data(), dout, n * 8, cudaMemcpyDeviceToHost));
    size_t bad_hit = 0, bad_prim = 0, bad_t = 0, hits = 0; long long first_bad = -1; double maxrel = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool rh = ref[8 * i] != 0; float rt; memcpy(&rt, &ref[8 * i + 1], 4); const int rp = (int)ref[8 * i + 2]; const bool h = out[i].prim >= 0; hits += rh;
        if (h != rh) { ++bad_hit; if (first_bad < 0) first_bad = (long long)i; continue; }
        if (!rh) continue;
        if (out[i].prim != rp) { ++bad_prim; if (first_bad < 0) first_bad = (long long)i; }
        const double rel = fabs((double)out[i].t - rt) / std::max(1.0, (double)fabs(rt)); maxrel = std::max(maxrel, rel); if (rel > 1e-5) ++bad_t;
    }
    // counters (separate launch, same variant family)
    double mn = 0, mt = 0;
    { switch (var) {
#define TCC(V) case V: trace<true, V><<<grid, block>>>(dbn, dwn, dtri, dtid, dr, (unsigned)n, dout, dcnt); break;
        TCC(0) TCC(1) TCC(2) TCC(3) TCC(4) TCC(5) TCC(6) default: trace<true, 7><<<grid, block>>>(dbn, dwn, dtri, dtid, dr, (unsigned)n, dout, dcnt); }
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); std::vector<unsigned> c(2 * n); CK(cudaMemcpy(c.data(), dcnt, n * 8, cudaMemcpyDeviceToHost)); for (size_t i = 0; i < n; ++i) { mn += c[2 * i]; mt += c[2 * i + 1]; } }
    FILE *jf = fopen(argv[4], "wx"); if (!jf) { fprintf(stderr, "cannot create %s (never overwritten)\n", argv[4]); return 2; }
    fprintf(jf, "{\"triangles\": %zu, \"rays\": %zu, \"variant\": %d, \"block\": %d, \"hits\": %zu, \"bad_hit\": %zu, \"bad_prim\": %zu, \"bad_t\": %zu, \"max_rel_t\": %.3g, \"first_bad\": %lld, \"nodes_per_ray\": %.3f, \"tri_tests_per_ray\": %.3f,\n", N, n, var, block, hits, bad_hit, bad_prim, bad_t, maxrel, first_bad, mn / n, mt / n);
    fprintf(jf, " \"build_s\": %.3f, \"binary\": {\"internal\": %zu, \"leaves\": %zu, \"depth_max\": %zu, \"mean_leaf_depth\": %.2f, \"sah\": %.2f, \"bytes\": %zu}, \"wide4\": {\"nodes\": %zu, \"leaves\": %zu, \"depth_max\": %zu, \"mean_leaf_depth\": %.2f, \"sah\": %.2f, \"bytes\": %zu}, \"tri_bytes\": %zu,\n",
            build_s, sb.internal, sb.leaves, sb.maxdepth, sb.mean_leaf_depth, sb.sah, gbin.size() * sizeof(BinNode), sw.internal, sw.leaves, sw.maxdepth, sw.mean_leaf_depth, sw.sah, gwide.size() * sizeof(WideNode), tri.size() * 16 + N * 4);
    fprintf(jf, " \"ms\": ["); for (size_t k = 0; k < ms.size(); ++k) fprintf(jf, "%s%.6f", k ? "," : "", ms[k]); fprintf(jf, "]");
    printf("variant %d block %d: %zu rays, %zu hits | vs OptiX: hit %zu prim %zu t %zu wrong (max rel t %.2g) | nodes/ray %.1f tri tests/ray %.1f | median %.4f ms\n", var, block, n, hits, bad_hit, bad_prim, bad_t, maxrel, mn / n, mt / n, med_ms(ms));
    if (energy_s > 0) {
        char bus[32]; CK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0)); nvmlDevice_t nd; unsigned long long ea = 0, eb = 0; unsigned smc = 0;
        if (nvmlInit_v2() != NVML_SUCCESS || nvmlDeviceGetHandleByPciBusId_v2(bus, &nd) != NVML_SUCCESS) { fprintf(stderr, "NVML init failed\n"); return 3; }
        CK(cudaDeviceSynchronize()); if (nvmlDeviceGetTotalEnergyConsumption(nd, &ea) != NVML_SUCCESS) { fprintf(stderr, "NVML energy counter unavailable\n"); return 3; }
        const double ta = now_s(); long long nl = 0; double msum = 0; int ns = 0;
        while (now_s() - ta < energy_s) { for (int q = 0; q < 20; ++q) { launch(); ++nl; } CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); if (nl % 400 == 0) { nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &smc); msum += smc; ++ns; } }
        CK(cudaDeviceSynchronize()); const double tb2 = now_s(); nvmlDeviceGetTotalEnergyConsumption(nd, &eb); unsigned pw = 0; nvmlDeviceGetPowerUsage(nd, &pw);
        fprintf(jf, ",\n \"energy\": {\"mJ\": %llu, \"s\": %.6f, \"launches\": %lld, \"sm_mhz_mean\": %.1f, \"power_mW_end\": %u}", eb - ea, tb2 - ta, nl, ns ? msum / ns : 0.0, pw);
        printf("ENERGY mJ %llu s %.3f launches %lld -> %.3f uJ per ray, mean %.0f W\n", eb - ea, tb2 - ta, nl, (double)(eb - ea) * 1e3 / ((double)nl * n), (eb - ea) / 1e3 / (tb2 - ta)); nvmlShutdown();
    }
    fprintf(jf, "\n}\n"); fclose(jf);
    return (bad_hit || bad_prim || bad_t) ? 1 : 0;
}
