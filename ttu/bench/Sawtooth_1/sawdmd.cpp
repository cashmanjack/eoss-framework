// Sawtooth_1: CPU only Joint DMD model of sawtooth tiled traversal over a decoded OptiX GAS (treeconv.py). Predictions model/predictions_sawtooth_model.md.
//   sawdmd TREE TRIS RAYS REF OUT.json [THREADS]
// Model (choices, not laws): 128 byte lines; warps of 32 consecutive rays of the launch order, blocks of 16 warps given round robin to 64 TPCs; each TPC keeps 32 warps resident
// (2 SMs x 16); one warp step fetches the distinct lines its live lanes need next (F263 merge). L1 = one LRU of 130 KB per TPC, L2 = one LRU of 72 MB shared by all TPCs.
// DMD = sum of sqrt(stack distance in lines) in the TPC's stream, computed on 4 of the 64 TPCs; a first touch costs sqrt(footprint). nodes = nodes + leaf blocks (+ top walk);
// rays = ray and hit record lines in the stream, plus for sorted schedules the gather and sorted write (cold, footprint of the batch's arrays); queue = key and index traffic (0.5 line per ray per pass, cold).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
typedef uint32_t u32;
struct Child { float lo[3], hi[3]; int32_t node; u32 fr, nr, fb, nb; };
struct Node { u32 first, n; };
struct Ray { float o[3], tmin, d[3], tmax; };
struct Ref { u32 hit; float t; u32 prim; float u, v; u32 front, gi, pad; };
static std::vector<Node> nodes; static std::vector<Child> ch; static std::vector<u32> prims; static std::vector<float> tri; static u32 nn, nblocks;
static std::vector<Ray> rays; static std::vector<Ref> refs;
template <class T> static std::vector<T> slurp(const char *p, size_t skip = 0) { FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); } fseek(f, 0, SEEK_END); size_t n = (ftell(f) - skip) / sizeof(T); fseek(f, skip, SEEK_SET); std::vector<T> v(n); if (fread(v.data(), sizeof(T), n, f) != n) exit(2); fclose(f); return v; }

// ---------------- replay ----------------
struct Item { int32_t child; int32_t node; };   // a treelet: a node (child == -1 means the root) or a leaf slot
struct Trav { float best; u32 prim; };
static inline bool box(const float *lo, const float *hi, const float *o, const float *inv, float tmin, float tmax, float &entry)
{
    float a = tmin, b = tmax;
    for (int k = 0; k < 3; ++k) { float t0 = (lo[k] - o[k]) * inv[k], t1 = (hi[k] - o[k]) * inv[k]; if (t0 > t1) std::swap(t0, t1); t1 *= 1.0000004f; if (t0 > a) a = t0; if (t1 < b) b = t1; }
    entry = a; return a <= b;
}
static inline void leaf(const Child &c, const Ray &r, u32 prim_dummy, Trav &tv, std::vector<u32> &ev)
{
    (void)prim_dummy;
    for (u32 b = 0; b < c.nb; ++b) ev.push_back(nn + c.fb + b);
    for (u32 i = c.fr; i < c.fr + c.nr; ++i) {
        const float *v = &tri[9ull * prims[i]];
        const double e1[3] = {(double)v[3] - v[0], (double)v[4] - v[1], (double)v[5] - v[2]}, e2[3] = {(double)v[6] - v[0], (double)v[7] - v[1], (double)v[8] - v[2]};
        const double d[3] = {r.d[0], r.d[1], r.d[2]}, p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
        const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2]; if (det == 0) continue;
        const double s[3] = {(double)r.o[0] - v[0], (double)r.o[1] - v[1], (double)r.o[2] - v[2]}, u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) / det; if (u < 0 || u > 1) continue;
        const double q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]}, w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det; if (w < 0 || u + w > 1) continue;
        const float t = (float)((e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det);
        if (t > r.tmin && t < tv.best) { tv.best = t; tv.prim = prims[i]; }
    }
}
// front to back depth first (F520): children by entry distance, ties by slot order; leaf slots and nodes in one order
static void trace(const Item &root, const Ray &r, const float *inv, Trav &tv, std::vector<u32> &ev)
{
    struct E { float t; int32_t child; int32_t node; } st[512]; int sp = 0;
    if (root.node < 0) { leaf(ch[root.child], r, 0, tv, ev); return; }
    st[sp++] = {r.tmin, -1, root.node};
    while (sp) {
        const E e = st[--sp];
        if (e.t >= tv.best) continue;
        if (e.node < 0) { leaf(ch[e.child], r, 0, tv, ev); continue; }
        ev.push_back((u32)e.node);
        E h[12]; int nh = 0; const Node &n = nodes[e.node];
        for (u32 k = n.first; k < n.first + n.n; ++k) { float t; if (box(ch[k].lo, ch[k].hi, r.o, inv, r.tmin, tv.best, t)) { E x = {t, (int32_t)k, ch[k].node}; int j = nh++; while (j > 0 && h[j - 1].t > t) { h[j] = h[j - 1]; --j; } h[j] = x; } }
        for (int j = nh - 1; j >= 0; --j) { if (sp >= 512) { fprintf(stderr, "stack\n"); exit(2); } st[sp++] = h[j]; }
    }
}
struct Cut { std::vector<Item> items; std::vector<u32> rank_of_child; std::vector<u32> rank_of_node; int d; };
static u32 morton3(u32 x, u32 y, u32 z) { u32 c = 0; for (int b = 0; b < 10; ++b) c |= (((x >> b) & 1u) << (3 * b)) | (((y >> b) & 1u) << (3 * b + 1)) | (((z >> b) & 1u) << (3 * b + 2)); return c; }
static float slo[3], shi[3];
static Cut make_cut(int d)
{
    Cut c; c.d = d; struct It { u32 code; Item it; }; std::vector<It> v;
    std::vector<u32> lev{0};
    auto code = [&](const float *lo, const float *hi) { u32 q[3]; for (int a = 0; a < 3; ++a) { int k = (int)((0.5f * (lo[a] + hi[a]) - slo[a]) / (shi[a] - slo[a]) * 1024.f); q[a] = (u32)std::min(std::max(k, 0), 1023); } return morton3(q[0], q[1], q[2]); };
    for (int depth = 1; depth <= d; ++depth) {
        std::vector<u32> nx;
        for (u32 n : lev) for (u32 k = nodes[n].first; k < nodes[n].first + nodes[n].n; ++k) {
            if (ch[k].node >= 0 && depth < d) nx.push_back((u32)ch[k].node);
            else if (ch[k].node >= 0) v.push_back({code(ch[k].lo, ch[k].hi), Item{(int32_t)k, ch[k].node}});
            else v.push_back({code(ch[k].lo, ch[k].hi), Item{(int32_t)k, -1}});   // a leaf slot at or above the cut is its own treelet
        }
        lev.swap(nx);
    }
    std::stable_sort(v.begin(), v.end(), [](const It &a, const It &b) { return a.code < b.code; });
    c.rank_of_child.assign(ch.size(), 0xffffffffu); for (u32 i = 0; i < v.size(); ++i) { c.items.push_back(v[i].it); c.rank_of_child[v[i].it.child] = i; }
    return c;
}
// all cut items the ray enters, sorted by (entry, rank); top = node lines walked
static void bin_walk(const Cut &c, const Ray &r, const float *inv, std::vector<std::pair<float, u32>> &out, std::vector<u32> &top)
{
    out.clear(); top.clear(); u32 st[256]; int dep[256]; int sp = 0; st[sp] = 0; dep[sp++] = 0;
    while (sp) {
        const u32 n = st[--sp]; const int dp = dep[sp] + 1; top.push_back(n);
        for (u32 k = nodes[n].first; k < nodes[n].first + nodes[n].n; ++k) {
            float t; if (!box(ch[k].lo, ch[k].hi, r.o, inv, r.tmin, r.tmax, t)) continue;
            if (ch[k].node >= 0 && dp < c.d) { st[sp] = (u32)ch[k].node; dep[sp++] = dp; }
            else out.push_back({t, c.rank_of_child[k]});
        }
    }
    std::sort(out.begin(), out.end());
}

// per ray traces: pass j of ray i = lines [pb[ps[i]+j], pb[ps[i]+j+1]) of the chunk's event array, treelet pt[ps[i]+j]
struct Chunk { std::vector<u32> ev; std::vector<uint64_t> pb; std::vector<u32> pt; std::vector<u32> top; std::vector<u32> topb; std::vector<u32> ps; };
static const u32 CH = 1u << 14;
struct Traces { std::vector<Chunk> c; uint64_t visits = 0, passes = 0, bad = 0, ties = 0, topn = 0; u32 maxpass = 0;
    u32 npass(u32 i) const { const Chunk &k = c[i / CH]; return k.ps[i % CH + 1] - k.ps[i % CH]; }
    void pass(u32 i, u32 j, const u32 *&b, const u32 *&e, u32 &tl) const { const Chunk &k = c[i / CH]; const u32 p = k.ps[i % CH] + j; b = k.ev.data() + k.pb[p]; e = k.ev.data() + k.pb[p + 1]; tl = k.pt[p]; }
};
static Traces replay(int d, int mode_oracle, int threads, u32 &ntl)
{
    Cut cut = make_cut(std::max(d, 0)); ntl = d ? (u32)cut.items.size() : 1;
    // oracle: treelet that holds the reference primitive
    std::vector<u32> tl_of_prim;
    if (mode_oracle) { tl_of_prim.assign(tri.size() / 9, 0); for (u32 i = 0; i < cut.items.size(); ++i) { std::vector<u32> st; auto leafp = [&](u32 k) { for (u32 r = ch[k].fr; r < ch[k].fr + ch[k].nr; ++r) tl_of_prim[prims[r]] = i; };
        if (cut.items[i].node < 0) leafp(cut.items[i].child); else st.push_back(cut.items[i].node); while (!st.empty()) { const u32 n = st.back(); st.pop_back(); for (u32 k = nodes[n].first; k < nodes[n].first + nodes[n].n; ++k) if (ch[k].node >= 0) st.push_back(ch[k].node); else leafp(k); } } }
    Traces T; const u32 N = (u32)rays.size(); T.c.resize((N + CH - 1) / CH); std::atomic<u32> next{0}; std::atomic<uint64_t> vis{0}, pas{0}, bad{0}, ties{0}, topn{0}; std::atomic<u32> mx{0};
    auto work = [&]() {
        std::vector<std::pair<float, u32>> list; std::vector<u32> top;
        for (u32 c; (c = next++) < T.c.size();) {
            Chunk &k = T.c[c]; k.pb.push_back(0); k.ps.push_back(0); k.topb.push_back(0);
            for (u32 i = c * CH; i < std::min(N, (c + 1) * CH); ++i) {
                const Ray &r = rays[i]; float inv[3]; for (int a = 0; a < 3; ++a) inv[a] = 1.f / (std::fabs(r.d[a]) > 1e-30f ? r.d[a] : 1e-30f);
                Trav tv{r.tmax, 0xffffffffu};
                auto one = [&](const Item &it, u32 tl) { const size_t b = k.ev.size(); trace(it, r, inv, tv, k.ev); vis += k.ev.size() - b; k.pb.push_back(k.ev.size()); k.pt.push_back(tl); };
                if (d == 0) one(Item{-1, 0}, 0);
                else {
                    bin_walk(cut, r, inv, list, top); for (u32 x : top) k.top.push_back(x); topn += top.size();
                    if (mode_oracle) { const u32 o = tl_of_prim[refs[i].prim]; one(cut.items[o], o); }
                    else for (auto &x : list) { if (x.first >= tv.best) break; one(cut.items[x.second], x.second); }
                }
                k.topb.push_back((u32)k.top.size()); k.ps.push_back((u32)k.pt.size()); const u32 np = k.ps.back() - k.ps[k.ps.size() - 2]; pas += np; u32 m = mx; while (np > m && !mx.compare_exchange_weak(m, np)) {}
                const bool hit = tv.prim != 0xffffffffu;
                if (hit != (refs[i].hit != 0)) ++bad; else if (hit && tv.prim != refs[i].prim) { if (std::fabs(tv.best - refs[i].t) <= 1e-5f * std::fabs(refs[i].t) + 1e-6f) ++ties; else ++bad; }
            }
        }
    };
    std::vector<std::thread> th; for (int t = 0; t < threads; ++t) th.emplace_back(work); for (auto &t : th) t.join();
    T.visits = vis; T.passes = pas; T.bad = bad; T.ties = ties; T.maxpass = mx; T.topn = topn; return T;
}

// ---------------- cache models ----------------
struct LRU {   // exact LRU of `cap` lines: slots in a doubly linked list + open addressing hash (backward shift delete)
    u32 cap, used = 0, mask, head = 0, tail = 0; std::vector<u32> key, prv, nxt, h;
    LRU(u32 c) : cap(c), key(c + 1), prv(c + 1), nxt(c + 1) { u32 s = 1; while (s < 4 * c) s <<= 1; mask = s - 1; h.assign(s, 0); }
    static u32 mix(u32 x) { x *= 0x9e3779b1u; return x ^ (x >> 15); }
    u32 find(u32 k) const { u32 i = mix(k) & mask; while (h[i] && key[h[i]] != k) i = (i + 1) & mask; return i; }
    void unlink(u32 s) { if (prv[s]) nxt[prv[s]] = nxt[s]; else head = nxt[s]; if (nxt[s]) prv[nxt[s]] = prv[s]; else tail = prv[s]; }
    void front(u32 s) { prv[s] = 0; nxt[s] = head; if (head) prv[head] = s; head = s; if (!tail) tail = s; }
    void erase(u32 k) { u32 i = find(k), j = i; while (true) { j = (j + 1) & mask; if (!h[j]) break; const u32 home = mix(key[h[j]]) & mask; if (((j - home) & mask) >= ((j - i) & mask)) { h[i] = h[j]; i = j; } } h[i] = 0; }
    bool access(u32 k) {
        u32 i = find(k); if (h[i]) { const u32 s = h[i]; if (s != head) { unlink(s); front(s); } return true; }
        u32 s; if (used < cap) s = ++used; else { s = tail; unlink(s); erase(key[s]); i = find(k); }
        key[s] = k; h[i] = s; front(s); return false;
    }
};
struct Stack {   // stack distance (distinct lines since the last access) by a Fenwick tree over access times, with compaction
    static const u32 SZ = 1u << 24; std::vector<u32> fw, owner; std::vector<u32> last; u32 now = 0, live = 0;
    Stack(u32 universe) : fw(SZ + 1, 0), owner(SZ + 1, 0), last(universe, 0) {}
    void add(u32 i, int v) { for (; i <= SZ; i += i & -i) fw[i] += v; }
    u32 sum(u32 i) const { u32 s = 0; for (; i; i -= i & -i) s += fw[i]; return s; }
    int64_t access(u32 k) {   // -1 = first touch
        if (now == SZ) { u32 n = 0; for (u32 t = 1; t <= SZ; ++t) { const u32 id = owner[t]; if (last[id] == t) { ++n; owner[n] = id; last[id] = n; } } std::fill(fw.begin(), fw.end(), 0); for (u32 t = 1; t <= SZ; ++t) { if (t <= n) fw[t] += 1; const u32 p = t + (t & -t); if (p <= SZ) fw[p] += fw[t]; } now = n; }
        const u32 p = last[k]; int64_t rd = -1; if (p) { rd = (int64_t)live - sum(p); add(p, -1); } else ++live;
        ++now; add(now, 1); owner[now] = k; last[k] = now; return rd;
    }
};
static const u32 RAYRING = 1u << 22, NTPC = 64, WPB = 16, SLOTS = 32, L1CAP = 1040, L2CAP = 72u * 1024 * 1024 / 128, SAMPLE = 16;
struct Res { double dmd[3] = {0, 0, 0}; uint64_t acc = 0, l1 = 0, l2 = 0, dram = 0, sample_rays = 0, rays = 0, ray_lines = 0, passes = 0, kernel_passes = 0; };
struct Sim {
    u32 S; std::vector<LRU> l1; std::vector<Stack *> st; LRU l2; u32 ring = 0; Res R; double coldw;
    Sim(u32 S_) : S(S_), l2(L2CAP) { for (u32 t = 0; t < NTPC; ++t) l1.emplace_back(L1CAP); st.assign(NTPC, nullptr); for (u32 t = 0; t < NTPC; t += SAMPLE) st[t] = new Stack(S + RAYRING); coldw = std::sqrt((double)S); }
    ~Sim() { for (auto p : st) delete p; }
    inline void access(u32 t, u32 line, int cat) {
        const bool hit = l1[t].access(line);
        if (st[t]) { const int64_t rd = st[t]->access(line); R.dmd[cat] += rd < 0 ? coldw : std::sqrt((double)rd); }
        bool h2 = false; if (!hit) h2 = l2.access(line);
        if (cat == 0) { ++R.acc; if (hit) ++R.l1; else if (h2) ++R.l2; else ++R.dram; }
    }
    inline u32 rayline() { const u32 x = S + ring; ring = (ring + 1) & (RAYRING - 1); return x; }
    // one kernel: `order` = ray ids in launch order; lane events given by get(i, b0,e0,b1,e1) (two segments: top walk, trace)
    template <class G> void kernel(const std::vector<u32> &order, G get) {
        const u32 n = (u32)order.size(); if (!n) return; ++R.kernel_passes; const u32 nw = (n + 31) / 32;
        struct W { const u32 *p[32], *e[32], *p2[32], *e2[32]; u32 live = 0; };
        std::vector<std::vector<u32>> q(NTPC); for (u32 w = 0; w < nw; ++w) q[(w / WPB) % NTPC].push_back(w);
        std::vector<W> slot(NTPC * SLOTS); std::vector<u32> qh(NTPC, 0); u32 busy = 0;
        auto fill = [&](u32 t, W &w) { w.live = 0; if (qh[t] >= q[t].size()) return false; const u32 id = q[t][qh[t]++]; const u32 lanes = std::min(32u, n - id * 32);
            for (u32 l = 0; l < lanes; ++l) { get(order[id * 32 + l], w.p[l], w.e[l], w.p2[l], w.e2[l]); } w.live = lanes; for (int k = 0; k < 8; ++k) access(t, rayline(), 1); return true; };
        for (u32 s = 0; s < SLOTS; ++s) for (u32 t = 0; t < NTPC; ++t) if (fill(t, slot[t * SLOTS + s])) ++busy;
        while (busy) for (u32 t = 0; t < NTPC; ++t) for (u32 s = 0; s < SLOTS; ++s) {
            W &w = slot[t * SLOTS + s]; if (!w.live) continue;
            u32 want[32]; int nwant = 0; bool any = false;
            for (u32 l = 0; l < w.live; ++l) { u32 x; if (w.p[l] != w.e[l]) x = *w.p[l]++; else if (w.p2[l] != w.e2[l]) x = *w.p2[l]++; else continue; any = true; int j = 0; while (j < nwant && want[j] != x) ++j; if (j == nwant) want[nwant++] = x; }
            for (int j = 0; j < nwant; ++j) access(t, want[j], 0);
            if (!any) { for (int k = 0; k < 4; ++k) access(t, rayline(), 1); if (!fill(t, w)) --busy; }
        }
    }
};
enum Mode { NAT, MORTON, TILE, CYC, SAW, ORACLE };
static const char *MN[] = {"natural", "morton5", "treelet", "treelet_octcyc", "treelet_sawtooth", "oracle"};
static Res run(const Traces &T, u32 ntl, int d, Mode mode, u32 B, u32 S)
{
    Sim sim(S); const u32 N = (u32)rays.size(); if (!B) B = N;
    float olo[3] = {1e30f, 1e30f, 1e30f}, ohi[3] = {-1e30f, -1e30f, -1e30f}; for (const Ray &r : rays) for (int a = 0; a < 3; ++a) { olo[a] = std::min(olo[a], r.o[a]); ohi[a] = std::max(ohi[a], r.o[a]); }
    static const u32 *nul = nullptr;
    // octant of a ray: bit k set = d[k] >= 0. Antipodal pairs (7,0) (6,1) (5,2) (3,4): the first of a pair sweeps T_0..T_{M-1}, the second T_{M-1}..T_0
    static const u32 sawpos[8] = {1, 3, 5, 6, 7, 4, 2, 0};   // position of octant o in the sequence 7,0,6,1,5,2,3,4
    static const u32 sawrev[8] = {1, 1, 1, 0, 1, 0, 0, 0};
    for (u32 b0 = 0; b0 < N; b0 += B) {
        const u32 n = std::min(B, N - b0); const double fr = std::sqrt((double)n * 32 / 128), fq = std::sqrt((double)n * 8 / 128);
        std::vector<u32> pend; pend.reserve(n); for (u32 i = b0; i < b0 + n; ++i) if (T.npass(i)) pend.push_back(i);
        if (d > 0 && mode != ORACLE) {   // binning kernel in natural order: walk the top d levels
            sim.kernel(pend, [&](u32 i, const u32 *&p, const u32 *&e, const u32 *&p2, const u32 *&e2) { const Chunk &k = T.c[i / CH]; p = k.top.data() + k.topb[i % CH]; e = k.top.data() + k.topb[i % CH + 1]; p2 = e2 = nul; });
        }
        for (u32 pass = 0; !pend.empty(); ++pass) {
            std::vector<std::pair<uint64_t, u32>> key(pend.size());
            for (size_t j = 0; j < pend.size(); ++j) {
                const u32 i = pend[j]; const Ray &r = rays[i]; uint64_t k = 0; u32 tl = 0; const u32 *x, *y; if (d > 0 || pass == 0) T.pass(i, pass, x, y, tl);
                const u32 o = (r.d[0] >= 0) | ((r.d[1] >= 0) << 1) | ((r.d[2] >= 0) << 2);
                if (mode == MORTON) { u32 q[3]; for (int a = 0; a < 3; ++a) { int v = (int)((r.o[a] - olo[a]) / std::max(ohi[a] - olo[a], 1e-20f) * 32); q[a] = (u32)std::min(std::max(v, 0), 31); } k = morton3(q[0], q[1], q[2]); }
                else if (mode == TILE || mode == ORACLE) k = tl;
                else if (mode == CYC) k = ((uint64_t)o << 32) | tl;
                else if (mode == SAW) k = ((uint64_t)sawpos[o] << 32) | (sawrev[o] ? ntl - 1 - tl : tl);
                key[j] = {k, i};
            }
            if (mode != NAT) std::stable_sort(key.begin(), key.end(), [](const std::pair<uint64_t, u32> &a, const std::pair<uint64_t, u32> &c) { return a.first < c.first; });
            std::vector<u32> order(key.size()); for (size_t j = 0; j < key.size(); ++j) order[j] = key[j].second;
            const bool walk = d > 0 && mode != ORACLE && pass > 0;
            sim.kernel(order, [&](u32 i, const u32 *&p, const u32 *&e, const u32 *&p2, const u32 *&e2) {
                u32 tl; if (walk) { const Chunk &k = T.c[i / CH]; p = k.top.data() + k.topb[i % CH]; e = k.top.data() + k.topb[i % CH + 1]; } else p = e = nul; T.pass(i, pass, p2, e2, tl); });
            if (mode != NAT) {   // gather (random read), sorted write, scatter; keys and indices. Cold accesses on the batch's arrays, on every TPC; only sampled TPC rays enter the DMD sum
                const double m = (double)order.size() * 4 / NTPC;   // 4 of 64 TPCs sampled
                sim.R.dmd[1] += m * (1.0 + 0.25 + 0.125) * fr; sim.R.dmd[2] += m * 0.5 * fq;
            }
            sim.R.passes += order.size();
            std::vector<u32> nx; for (u32 i : pend) if (T.npass(i) > pass + 1) nx.push_back(i); pend.swap(nx);
        }
        sim.R.rays += n;
    }
    return sim.R;
}

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "sawdmd TREE TRIS RAYS REF OUT.json [THREADS]\n"); return 2; }
    const int threads = argc > 6 ? atoi(argv[6]) : 16;
    {
        FILE *f = fopen(argv[1], "rb"); if (!f) return 2; u32 h[5]; if (fread(h, 4, 5, f) != 5 || h[0] != 0x57415331) return 2; nn = h[1]; nblocks = h[4];
        nodes.resize(h[1]); ch.resize(h[2]); prims.resize(h[3]); if (fread(nodes.data(), 8, h[1], f) != h[1] || fread(ch.data(), sizeof(Child), h[2], f) != h[2] || fread(prims.data(), 4, h[3], f) != h[3]) return 2; fclose(f);
    }
    tri = slurp<float>(argv[2]); rays = slurp<Ray>(argv[3]); refs = slurp<Ref>(argv[4]);
    for (int a = 0; a < 3; ++a) { slo[a] = 1e30f; shi[a] = -1e30f; } for (u32 k = nodes[0].first; k < nodes[0].first + nodes[0].n; ++k) for (int a = 0; a < 3; ++a) { slo[a] = std::min(slo[a], ch[k].lo[a]); shi[a] = std::max(shi[a], ch[k].hi[a]); }
    const u32 S = nn + nblocks;
    FILE *out = fopen(argv[5], "wx"); if (!out) { fprintf(stderr, "refusing to overwrite %s\n", argv[5]); return 2; }
    fprintf(out, "{\"tree\": \"%s\", \"rays\": %zu, \"nodes\": %u, \"blocks\": %u,\n \"replay\": [", argv[1], rays.size(), nn, nblocks);
    std::string rows; bool firstr = true; const u32 Bs[] = {131072, 262144, 524288, 1048576, 0};
    for (int d = 0; d <= 3; ++d) {
        u32 ntl = 1; const Traces T = replay(d, 0, threads, ntl);
        fprintf(out, "%s{\"d\": %d, \"treelets\": %u, \"visits_per_ray\": %.3f, \"treelets_per_ray\": %.3f, \"max_passes\": %u, \"top_nodes_per_ray\": %.2f, \"replay_wrong\": %llu, \"replay_ties\": %llu}", firstr ? "" : ", ", d, ntl,
                (double)T.visits / rays.size(), (double)T.passes / rays.size(), T.maxpass, (double)T.topn / rays.size(), (unsigned long long)T.bad, (unsigned long long)T.ties);
        firstr = false;
        fprintf(stderr, "replay d=%d done: treelets %u visits/ray %.2f treelets/ray %.2f wrong %llu ties %llu\n", d, ntl, (double)T.visits / rays.size(), (double)T.passes / rays.size(), (unsigned long long)T.bad, (unsigned long long)T.ties);
        struct Cfg { Mode m; u32 B; }; std::vector<Cfg> cf;
        for (u32 B : Bs) { if (d == 0) { cf.push_back({NAT, B}); cf.push_back({MORTON, B}); cf.push_back({CYC, B}); cf.push_back({SAW, B}); } else { cf.push_back({TILE, B}); cf.push_back({CYC, B}); cf.push_back({SAW, B}); } }
        Traces To; if (d == 3) { u32 n2; To = replay(3, 1, threads, n2); cf.push_back({ORACLE, 0}); }
        std::vector<Res> res(cf.size()); std::atomic<size_t> next{0}; std::vector<std::thread> th;
        for (int t = 0; t < std::min<int>(threads, 10); ++t) th.emplace_back([&]() { for (size_t k; (k = next++) < cf.size();) res[k] = run(cf[k].m == ORACLE ? To : T, ntl, d, cf[k].m, cf[k].B, S); });
        for (auto &t : th) t.join();
        for (size_t k = 0; k < cf.size(); ++k) {
            const Res &R = res[k]; const double ns = (double)R.rays * 4 / NTPC;   // rays of the 4 sampled TPCs
            const uint64_t vis = cf[k].m == ORACLE ? To.visits : T.visits;
            char buf[512]; snprintf(buf, sizeof buf, "%s{\"d\": %d, \"mode\": \"%s\", \"batch\": %u, \"dmd_nodes\": %.2f, \"dmd_rays\": %.2f, \"dmd_queue\": %.2f, \"dmd_joint\": %.2f, \"l1_hit\": %.4f, \"l2_hit_of_l1_miss\": %.4f, \"dram_lines_per_ray\": %.3f, \"line_requests_per_ray\": %.3f, \"visits_per_ray\": %.3f, \"kernels\": %llu}",
                rows.empty() ? "" : ",\n ", d, MN[cf[k].m], cf[k].B, R.dmd[0] / ns, R.dmd[1] / ns, R.dmd[2] / ns, (R.dmd[0] + R.dmd[1] + R.dmd[2]) / ns, (double)R.l1 / R.acc, (double)R.l2 / std::max<uint64_t>(1, R.acc - R.l1), (double)R.dram / R.rays, (double)R.acc / R.rays, (double)vis / R.rays, (unsigned long long)R.kernel_passes);
            rows += buf; fprintf(stderr, "%s\n", buf);
        }
        fflush(out);
    }
    fprintf(out, "],\n \"rows\": [\n %s\n ]}\n", rows.c_str()); fclose(out); return 0;
}
