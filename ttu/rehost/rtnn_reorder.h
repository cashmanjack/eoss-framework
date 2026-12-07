// Slot order of an OptiX built GAS of custom primitives (our AABB point scenes), C++ port of ttu/bench/NodeEntry_1/reorder.py (F667).
// The children of every node are put in another slot order; the nodes are laid out again in BFS order (the children of one node together, in the NEW slot order)
// and the records in BFS order (a node's leaf slots consecutive in new slot order). Kept per node: header (flags, exponents, origin) and the 8 byte slot entries.
// Changed: slot order, +0x10 (record run start, slot in parent), +0x18 (parent), +0x1c (first child). Node count, record count and both regions' places are unchanged.
//   modes: "orig" (nothing), "slot" (control: BFS layout, slot order kept), "dense" (most points first), "near" (nearest the data centre first), "rev" (reversed)
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <functional>
#include <memory>

struct RoSlot { unsigned char b[8]; bool node; int child; uint32_t rstart, rcount; int slot; };   // child: index into RoTree::nodes; leaf slot: its records are recs[rstart .. rstart + rcount) of the dumped table
struct RoNode { size_t off; unsigned char hdr[0x10]; std::vector<RoSlot> slots, nw; int parent = -1, pslot = 15; long prims = -1; };
struct RoTree { uint64_t root, me; uint32_t rec_off, nn, nr; std::vector<RoNode> nodes; std::vector<uint32_t> recs, recs2; };

static const uint64_t RO_MASK = (1ULL << 44) - 1;
static const unsigned char RO_EMPTY[8] = {0, 0, 0, 0, 0xff, 0, 0, 0};

template <class T> static T ro_rd(const unsigned char *d, size_t o) { T v; memcpy(&v, d + o, sizeof v); return v; }
template <class T> static void ro_wr(unsigned char *d, size_t o, T v) { memcpy(d + o, &v, sizeof v); }

// d: GAS bytes with the header (first 0xe0), the node region and the record region at their own offsets. false and msg on any inconsistency.
static bool ro_parse(const unsigned char *d, size_t size, RoTree &T, std::string &msg) {
    T.root = ro_rd<uint64_t>(d, 0x20); T.rec_off = ro_rd<uint32_t>(d, 0xa0); T.me = ro_rd<uint64_t>(d, 0xd0); T.nn = ro_rd<uint32_t>(d, 0x58); T.nr = ro_rd<uint32_t>(d, 0x74);
    if (T.root + 128ull * T.nn > size || (size_t)T.rec_off + 8ull * T.nr > size) { msg = "regions outside the buffer"; return false; }
    const uint64_t base_idx = (T.me + T.rec_off) >> 3;
    T.recs.resize(T.nr); T.recs2.resize(T.nr);
    for (uint32_t i = 0; i < T.nr; ++i) { T.recs[i] = ro_rd<uint32_t>(d, T.rec_off + 8ull * i); T.recs2[i] = ro_rd<uint32_t>(d, T.rec_off + 8ull * i + 4); }
    std::vector<size_t> offs{(size_t)T.root};
    T.nodes.clear(); T.nodes.reserve(T.nn);
    for (size_t head = 0; head < offs.size(); ++head) {
        if (offs.size() > T.nn) { msg = "more nodes reached than the header says"; return false; }
        const size_t off = offs[head]; if (off + 128 > size || (off - T.root) % 128) { msg = "node outside the region"; return false; }
        RoNode n; n.off = off; memcpy(n.hdr, d + off, 0x10);
        const uint64_t q = ro_rd<uint64_t>(d, off + 0x10); const int ch = ro_rd<int32_t>(d, off + 0x1c);
        const int64_t rec0 = (int64_t)(q & RO_MASK) - (int64_t)base_idx; uint32_t used = 0; int k = 0;
        for (int s = 0; s < 12; ++s) {
            RoSlot sl; memcpy(sl.b, d + off + 0x20 + 8 * s, 8); sl.slot = s; sl.node = false; sl.child = -1; sl.rstart = sl.rcount = 0;
            if (!memcmp(sl.b, RO_EMPTY, 8)) continue;
            if (sl.b[7] == 0) { sl.node = true; sl.child = (int)offs.size(); offs.push_back(off + 128ull * (ch + k)); ++k; }
            else {
                const unsigned c = sl.b[7] & 0x3f;
                if (rec0 < 0 || (uint64_t)(rec0 + used + c) > T.nr) { msg = "record run outside the table"; return false; }
                sl.rstart = (uint32_t)(rec0 + used); sl.rcount = c; used += c;
            }
            n.slots.push_back(std::move(sl));
        }
        T.nodes.push_back(std::move(n));
    }
    if (T.nodes.size() != T.nn) { msg = "node count differs from the header"; return false; }
    for (size_t i = 0; i < T.nodes.size(); ++i) for (auto &sl : T.nodes[i].slots) if (sl.node) { T.nodes[sl.child].parent = (int)i; T.nodes[sl.child].pslot = sl.slot; }
    return true;
}

static void ro_box(const RoNode &n, const unsigned char *b, double lo[3], double hi[3]) {
    float org[3]; memcpy(org, n.hdr + 4, 12);
    for (int a = 0; a < 3; ++a) { const double u = std::ldexp(1.0, (int)n.hdr[1 + a] - 135); lo[a] = org[a] + b[2 * a] * u; hi[a] = org[a] + (b[2 * a + 1] + 1) * u; }
}

static long ro_prims(RoTree &T, int i) {   // subtree primitives, children are always after their parent (BFS discovery order)
    for (int k = (int)T.nodes.size() - 1; k >= 0; --k) { long v = 0; for (auto &sl : T.nodes[k].slots) v += sl.node ? T.nodes[sl.child].prims : (long)sl.rcount; T.nodes[k].prims = v; }
    return T.nodes[i].prims;
}

static bool ro_order(RoTree &T, const std::string &how) {
    double cen[3] = {0, 0, 0};
    if (how == "dense") ro_prims(T, 0);
    if (how == "near") {
        size_t cnt = 0;
        for (auto &n : T.nodes) for (auto &sl : n.slots) if (!sl.node) { double lo[3], hi[3]; ro_box(n, sl.b, lo, hi); for (int a = 0; a < 3; ++a) cen[a] += (lo[a] + hi[a]) / 2; ++cnt; }
        if (!cnt) return false; for (int a = 0; a < 3; ++a) cen[a] /= cnt;
    }
    for (auto &n : T.nodes) {
        std::vector<std::pair<double, int>> key;
        for (size_t i = 0; i < n.slots.size(); ++i) {
            auto &sl = n.slots[i]; double k = sl.slot;
            if (how == "dense") k = -(double)(sl.node ? T.nodes[sl.child].prims : (long)sl.rcount);
            else if (how == "near") { double lo[3], hi[3]; ro_box(n, sl.b, lo, hi); double s = 0; for (int a = 0; a < 3; ++a) { const double c = (lo[a] + hi[a]) / 2 - cen[a]; s += c * c; } k = std::sqrt(s); }
            else if (how == "rev") k = -sl.slot;
            key.push_back({k, (int)i});
        }
        std::stable_sort(key.begin(), key.end(), [&](const std::pair<double, int> &a, const std::pair<double, int> &b) { if (a.first != b.first) return a.first < b.first; return n.slots[a.second].slot < n.slots[b.second].slot; });
        n.nw.clear(); for (auto &kv : key) n.nw.push_back(n.slots[kv.second]);
    }
    return true;
}

// Writes the new node region (at T.root) and record region (at T.rec_off) into d. Returns false and msg if the result is not a valid tree.
static bool ro_compile(const RoTree &T, unsigned char *d, std::string &msg) {
    std::vector<unsigned char> nb(128ull * T.nn); std::vector<uint32_t> recs, recs2; recs.reserve(T.nr); recs2.reserve(T.nr);
    std::vector<int> order{0}; std::vector<int> first(T.nodes.size(), -1);
    for (size_t i = 0; i < order.size(); ++i) { std::vector<int> kids; for (auto &sl : T.nodes[order[i]].nw) if (sl.node) kids.push_back(sl.child); first[order[i]] = kids.empty() ? -1 : (int)order.size(); order.insert(order.end(), kids.begin(), kids.end()); }
    if (order.size() != T.nodes.size()) { msg = "node count changed"; return false; }
    std::vector<int> pos(T.nodes.size()); for (size_t k = 0; k < order.size(); ++k) pos[order[k]] = (int)k;
    const uint64_t base_idx = (T.me + T.rec_off) >> 3;
    for (size_t k = 0; k < order.size(); ++k) {
        const RoNode &n = T.nodes[order[k]]; unsigned char *o = nb.data() + 128 * k; const size_t base = recs.size(); bool has_leaf = false;
        memset(o, 0, 128); memcpy(o, n.hdr, 0x10);
        for (size_t s = 0; s < n.nw.size(); ++s) { memcpy(o + 0x20 + 8 * s, n.nw[s].b, 8); if (!n.nw[s].node) { has_leaf = true; recs.insert(recs.end(), T.recs.begin() + n.nw[s].rstart, T.recs.begin() + n.nw[s].rstart + n.nw[s].rcount); recs2.insert(recs2.end(), T.recs2.begin() + n.nw[s].rstart, T.recs2.begin() + n.nw[s].rstart + n.nw[s].rcount); } }
        for (size_t s = n.nw.size(); s < 12; ++s) memcpy(o + 0x20 + 8 * s, RO_EMPTY, 8);
        int ps = 15;
        if (n.parent >= 0) { ps = -1; const auto &pn = T.nodes[n.parent]; for (size_t s = 0; s < pn.nw.size(); ++s) if (pn.nw[s].node && pn.nw[s].child == order[k]) ps = (int)s; if (ps < 0) { msg = "parent slot not found"; return false; } }
        const uint64_t q = (((has_leaf ? base : 0) & RO_MASK) + base_idx) | ((uint64_t)ps << 60);   // record run start made absolute again, as image_of did
        ro_wr<uint64_t>(o, 0x10, q);
        ro_wr<int32_t>(o, 0x18, n.parent < 0 ? 0 : pos[n.parent] - (int)k);
        ro_wr<int32_t>(o, 0x1c, first[order[k]] < 0 ? 0x7fffffff : first[order[k]] - (int)k);
    }
    if (recs.size() != T.nr) { msg = "record count changed"; return false; }
    { std::vector<char> seen(T.nr, 0); for (uint32_t r : T.recs) { if (r >= T.nr || seen[r]) { seen.clear(); break; } seen[r] = 1; }   // the table is a permutation of 0..nr-1 (checked); the new one must hold the same values, each once
      if (seen.empty()) { std::vector<uint32_t> a = recs, b = T.recs; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); if (a != b) { msg = "records are not a permutation"; return false; } }
      else { std::vector<char> s2(T.nr, 0); for (uint32_t r : recs) { if (r >= T.nr || s2[r]) { msg = "records are not a permutation"; return false; } s2[r] = 1; } } }
    memcpy(d + T.root, nb.data(), nb.size());
    for (uint32_t i = 0; i < T.nr; ++i) { ro_wr<uint32_t>(d, T.rec_off + 8ull * i, recs[i]); ro_wr<uint32_t>(d, T.rec_off + 8ull * i + 4, recs2[i]); }
    return true;
}

// d: the image as above, changed in place (nodes and records only). Returns false on any problem and leaves d unchanged then.
static bool ro_reorder_image(unsigned char *d, size_t size, const std::string &how, std::string &msg) {
    if (how == "orig") return true;
    RoTree T; if (!ro_parse(d, size, T, msg)) return false;
    if (!ro_order(T, how)) { msg = "unknown mode " + how; return false; }
    return ro_compile(T, d, msg);   // writes into d only after every check passed
}

// The same for a GAS in device memory: reads the header, node region and record region, writes the two regions back. get/put copy device<->host (given by the caller).
static bool ro_reorder_device(unsigned long long gas, const std::string &how, std::function<bool(void *, unsigned long long, size_t)> get, std::function<bool(unsigned long long, const void *, size_t)> put, std::string &msg) {
    if (how == "orig") return true;
    unsigned char hd[0xe0]; if (!get(hd, gas, sizeof hd)) { msg = "header copy"; return false; }
    const uint64_t root = ro_rd<uint64_t>(hd, 0x20); const uint32_t rec_off = ro_rd<uint32_t>(hd, 0xa0), nn = ro_rd<uint32_t>(hd, 0x58), nr = ro_rd<uint32_t>(hd, 0x74);
    const size_t end = std::max<size_t>(root + 128ull * nn, rec_off + 8ull * nr), lo = std::min<size_t>(root, rec_off);
    if (!nn || end > (1ull << 32) || lo < 0xe0) { msg = "implausible header"; return false; }
    std::unique_ptr<unsigned char[]> bufp(new unsigned char[end]); unsigned char *bufd = bufp.get(); memcpy(bufd, hd, sizeof hd);
    if (!get(bufd + root, gas + root, 128ull * nn) || !get(bufd + rec_off, gas + rec_off, 8ull * nr)) { msg = "region copy"; return false; }
    if (!ro_reorder_image(bufd, end, how, msg)) return false;
    if (!put(gas + root, bufd + root, 128ull * nn) || !put(gas + rec_off, bufd + rec_off, 8ull * nr)) { msg = "write back"; return false; }
    return true;
}

#ifndef RO_NO_GLUE
// ---- host binary glue (needs cuda_runtime.h and <chrono> before this header is included) ----
static std::string g_reorder = "orig";   // --reorder MODE
static double g_reorder_ms = 0.0;        // host time of all reorders so far (copy, parse, order, write back)
static int g_reorder_count = 0;
static bool reorder_gas_dev(unsigned long long gas) {
    if (g_reorder == "orig") return true;
    const auto t0 = std::chrono::steady_clock::now(); std::string msg;
    const bool ok = ro_reorder_device(gas, g_reorder,
        [](void *h, unsigned long long dv, size_t n) { return cudaMemcpy(h, (const void *)dv, n, cudaMemcpyDeviceToHost) == cudaSuccess; },
        [](unsigned long long dv, const void *h, size_t n) { return cudaMemcpy((void *)dv, h, n, cudaMemcpyHostToDevice) == cudaSuccess; }, msg);
    if (!ok) { fprintf(stderr, "--reorder %s failed: %s\n", g_reorder.c_str(), msg.c_str()); return false; }
    cudaDeviceSynchronize(); ++g_reorder_count;
    g_reorder_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}
#endif
