// poke.h (2026-12-06, predictions model/predictions_poke_host.md): host side checks for setup3 --poke FILE. Plain C++, no CUDA, no OptiX: the CPU selftest ttu/bench/Dag_1/poke_selftest.cpp includes this file.
// An edit is a list of pokes (byte offset in the GAS, int32 value), one `offset value` per line (the file ttu/bench/Dag_1/edit.py emits). Only two words of a tree node may be written:
// +0x1c (offset in 128 byte nodes to the node's first internal child) and +0x10 (the node's leaf base, only to a value another node already has). Node = 128 bytes, node region = [root, root + 128 * nodes),
// root = u64 at GAS+0x20, nodes = u32 at GAS+0x58 (format: ttu/bench/BVH_5/gas.py). A slot is empty when its bytes 4..7 are 0xff 0 0 0; a slot with byte 7 == 0 is an internal child, in slot order.
// The poked structure is classified (tree, dag, cycle); a cycle is REFUSED here with no override: a later code change lifts it after Jack's go (ECN has to reply first).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct PokeWord { unsigned long long off; int32_t val; };
enum { POKE_TREE = 0, POKE_DAG = 1, POKE_CYCLE = 2, POKE_BAD = -1 };
static const size_t POKE_MAX = 8;

static inline unsigned long long poke_u64(const std::vector<unsigned char> &g, size_t o) { unsigned long long v; memcpy(&v, &g[o], 8); return v; }
static inline unsigned poke_u32(const std::vector<unsigned char> &g, size_t o) { unsigned v; memcpy(&v, &g[o], 4); return v; }
static inline int32_t poke_i32(const std::vector<unsigned char> &g, size_t o) { int32_t v; memcpy(&v, &g[o], 4); return v; }

// number of internal children of the node at byte offset n, and whether the node is well formed
static inline int poke_nint(const std::vector<unsigned char> &g, size_t n) {
    int k = 0;
    for (int s = 0; s < 12; ++s) { const unsigned char *b = &g[n + 0x20 + 8 * s]; if (b[4] == 0xff && b[5] == 0 && b[6] == 0 && b[7] == 0) continue; if (b[7] == 0) ++k; }
    return k;
}

// image of the whole GAS (as read back from the device or dumped)
static inline bool poke_header(const std::vector<unsigned char> &g, unsigned long long &root, unsigned &nn, std::string &err) {
    if (g.size() < 0x100) { err = "image too short"; return false; }
    root = poke_u64(g, 0x20); nn = poke_u32(g, 0x58);
    if (!nn || (root & 127) || root + 128ull * nn > g.size()) { err = "header: root or node count does not fit the image"; return false; }
    return true;
}

// SYMBOLIC lines (Dag_2, 2026-12-06): OptiX lays the nodes of the SAME scene out differently in every process (F663), so byte offsets from a dump of another process are useless; a node is named by its PATH,
// the internal child ordinals from the root ("/" = root, "/2/0" = internal child 0 of internal child 2 of the root; same tree shape and boxes in every process). Resolved in the live image:
//   sym 1c P2 firstchild P1   P2's first internal child := P1's first internal child        (share: a DAG)
//   sym 1c N node A           N's first internal child := node A (a loop if A is N or an ancestor)
//   sym 10 P2 base P1         P2's leaf base := P1's leaf base
// "nint K" may follow a path (the node's internal child count, checked). The text of an ordinary file (offset value) is unchanged.
static inline bool poke_path(const std::vector<unsigned char> &g, const std::string &p, unsigned long long &off, int &nint, std::string &err) {
    unsigned long long root; unsigned nn; if (!poke_header(g, root, nn, err)) return false;
    off = root; size_t i = 0;
    while (i < p.size()) {
        if (p[i] != '/') { err = "bad path " + p; return false; } ++i; if (i >= p.size()) break;
        char *e = nullptr; const long k = strtol(p.c_str() + i, &e, 10); if (e == p.c_str() + i || k < 0) { err = "bad path " + p; return false; } i = e - p.c_str();
        const int n = poke_nint(g, off); if (k >= n) { err = "path " + p + " leaves the tree"; return false; }
        const long long first = (long long)off + 128ll * poke_i32(g, off + 0x1c); const long long c = first + 128ll * k;
        if (c < (long long)root || c + 128 > (long long)(root + 128ull * nn) || ((c - (long long)root) & 127)) { err = "path " + p + " leaves the node region"; return false; }
        off = (unsigned long long)c;
    }
    nint = poke_nint(g, off); return true;
}
static inline bool poke_parse(const std::string &text, std::vector<PokeWord> &out, std::string &err, const std::vector<unsigned char> *img = nullptr) {
    std::istringstream in(text); std::string line; out.clear();
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        if (line.compare(0, 4, "sym ") == 0) {
            if (!img) { err = "symbolic line without an image: " + line; return false; }
            std::istringstream ls(line); std::string sym, word, a, how, b, kw; ls >> sym >> word >> a >> how >> b; int exp_a = -1; if (ls >> kw) { if (kw != "nint" || !(ls >> exp_a)) { err = "bad line: " + line; return false; } }
            unsigned long long oa, ob; int na, nb; if (!poke_path(*img, a, oa, na, err) || !poke_path(*img, b, ob, nb, err)) return false;
            if (exp_a >= 0 && na != exp_a) { err = "node " + a + " has " + std::to_string(na) + " internal children, expected " + std::to_string(exp_a); return false; }
            if (word == "1c" && how == "firstchild") { const long long f = (long long)ob + 128ll * poke_i32(*img, ob + 0x1c); out.push_back({oa + 0x1c, (int32_t)((f - (long long)oa) / 128)}); }
            else if (word == "1c" && how == "node") out.push_back({oa + 0x1c, (int32_t)(((long long)ob - (long long)oa) / 128)});
            else if (word == "10" && how == "base") out.push_back({oa + 0x10, poke_i32(*img, ob + 0x10)});
            else { err = "bad symbolic line: " + line; return false; }
            continue;
        }
        char *e1 = nullptr, *e2 = nullptr; const char *s = line.c_str();
        const long long off = strtoll(s, &e1, 10); if (e1 == s) { err = "not a number: " + line; return false; }
        const long long v = strtoll(e1, &e2, 10); if (e2 == e1) { err = "no value: " + line; return false; }
        while (*e2 == ' ' || *e2 == '\t' || *e2 == '\r') ++e2;
        if (*e2) { err = "trailing text: " + line; return false; }
        if (off < 0 || v < INT32_MIN || v > INT32_MAX) { err = "out of range: " + line; return false; }
        out.push_back({(unsigned long long)off, (int32_t)v});
    }
    if (out.empty()) { err = "no pokes"; return false; }
    return true;
}

// walks the internal child graph from the root. Returns POKE_TREE (every node once, count == header), POKE_DAG (a node reached by two parents, no cycle), POKE_CYCLE, POKE_BAD.
// reached = distinct nodes reached; twice = nodes reached more than once (edges into an already finished node). Iterative, with a visit cap of 4 * nodes + 16.
static inline int poke_graph(const std::vector<unsigned char> &g, size_t &reached, size_t &twice, std::string &err) {
    unsigned long long root; unsigned nn; if (!poke_header(g, root, nn, err)) return POKE_BAD;
    std::vector<unsigned char> state(nn, 0);   // 0 new, 1 on the stack, 2 finished
    struct Fr { unsigned node; int k, n; unsigned long long first; };
    std::vector<Fr> st; reached = 0; twice = 0; size_t visits = 0; const size_t cap = 4ull * nn + 16;
    auto push = [&](unsigned long long off) -> int {   // 0 ok, 1 already finished, 2 on the stack (cycle), -1 bad
        if (off < root || off >= root + 128ull * nn || ((off - root) & 127)) return -1;
        const unsigned id = (unsigned)((off - root) / 128);
        if (state[id] == 2) return 1; if (state[id] == 1) return 2;
        state[id] = 1; ++reached; const int n = poke_nint(g, off); const long long rel = poke_i32(g, off + 0x1c);
        st.push_back({id, 0, n, (unsigned long long)((long long)off + 128 * rel)}); return 0; };
    if (push(root)) { err = "root"; return POKE_BAD; }
    while (!st.empty()) {
        if (++visits > cap) { err = "visit cap"; return POKE_CYCLE; }
        Fr &f = st.back();
        if (f.k == f.n) { state[f.node] = 2; st.pop_back(); continue; }
        const unsigned long long child = f.first + 128ull * f.k; ++f.k;
        const int r = push(child); if (r == 2) return POKE_CYCLE; if (r < 0) { err = "a child pointer leaves the node region"; return POKE_BAD; } if (r == 1) ++twice;
    }
    return twice ? POKE_DAG : (reached == nn ? POKE_TREE : POKE_BAD);
}

// checks one edit against the image BEFORE it is written: at most POKE_MAX pokes, 4 byte aligned, inside the node region, only +0x1c or +0x10 of a node, a +0x1c whose first child lies in the node region,
// a +0x10 value that another node already has
static inline bool poke_check(const std::vector<PokeWord> &p, const std::vector<unsigned char> &g, std::string &err) {
    unsigned long long root; unsigned nn; if (!poke_header(g, root, nn, err)) return false;
    if (p.empty() || p.size() > POKE_MAX) { err = "poke count " + std::to_string(p.size()) + " (1 to " + std::to_string(POKE_MAX) + ")"; return false; }
    std::set<int32_t> bases; for (unsigned i = 0; i < nn; ++i) bases.insert(poke_i32(g, root + 128ull * i + 0x10));
    std::set<unsigned long long> seen;
    for (const PokeWord &w : p) {
        if (w.off & 3) { err = "misaligned offset " + std::to_string(w.off); return false; }
        if (w.off < root || w.off + 4 > root + 128ull * nn) { err = "offset outside the node region " + std::to_string(w.off); return false; }
        if (!seen.insert(w.off).second) { err = "offset twice " + std::to_string(w.off); return false; }
        const unsigned long long node = root + (w.off - root) / 128 * 128, word = w.off - node;
        if (word == 0x1c) {
            const long long first = (long long)node + 128ll * w.val;
            if (first < (long long)root || first + 128 > (long long)(root + 128ull * nn) || ((first - (long long)root) & 127)) { err = "first child outside the node region (offset " + std::to_string(w.off) + ")"; return false; }
        } else if (word == 0x10) {
            if (!bases.count(w.val)) { err = "leaf base value that no node has (offset " + std::to_string(w.off) + ")"; return false; }
        } else { { char hx[16]; snprintf(hx, sizeof hx, "%llx", word); err = std::string("word +0x") + hx + " of a node may not be poked (offset " + std::to_string(w.off) + ")"; } return false; }
    }
    return true;
}

static inline void poke_apply(std::vector<unsigned char> &g, const std::vector<PokeWord> &p) { for (const PokeWord &w : p) memcpy(&g[w.off], &w.val, 4); }

// number of leaf bases used by two or more nodes (share_leaf makes one)
static inline size_t poke_shared_bases(const std::vector<unsigned char> &g) {
    unsigned long long root; unsigned nn; std::string e; if (!poke_header(g, root, nn, e)) return 0;
    std::set<int32_t> once, twice; for (unsigned i = 0; i < nn; ++i) { const int32_t b = poke_i32(g, root + 128ull * i + 0x10); if (!once.insert(b).second) twice.insert(b); }
    return twice.size();
}

// the whole decision for a poke file text: parse, check, apply to a copy, classify before and after; returns true if the edit may be written (cycles are refused). `after` receives the edited image.
static inline bool poke_plan(const std::string &text, const std::vector<unsigned char> &gas, std::vector<unsigned char> &after, std::string &report, std::string &err, bool allow_cycle = false) {
    std::vector<PokeWord> p; if (!poke_parse(text, p, err, &gas) || !poke_check(p, gas, err)) return false;
    size_t r0, t0, r1, t1; std::string e0, e1;
    const int c0 = poke_graph(gas, r0, t0, e0); if (c0 != POKE_TREE) { err = "the OptiX tree is not a tree before the edit (" + e0 + ")"; return false; }
    after = gas; poke_apply(after, p);
    const int c1 = poke_graph(after, r1, t1, e1); const char *nm[] = {"tree", "dag", "cycle"};
    report = "poke: " + std::to_string(p.size()) + " words; before: tree, " + std::to_string(r0) + " nodes; after: " + (c1 >= 0 ? nm[c1] : "malformed") + ", " + std::to_string(r1) + " nodes reached, " + std::to_string(t1) + " reached twice, leaf bases shared by two or more nodes " + std::to_string(poke_shared_bases(after));
    if (c1 == POKE_CYCLE && !allow_cycle) { err = "this edit makes a cycle: REFUSED (no override in this build; needs Jack's go after ECN has replied)"; return false; }
    if (c1 == POKE_BAD) { err = "this edit leaves a malformed structure (" + e1 + ")"; return false; }
    return true;
}

// LEAF mode (BVH_7, 2026-12-07, predictions model/predictions_bvh_spec.md C1): words of the triangle block section only. The node region, the header and the footer words (last 16 bytes) of every block stay untouched, so the tree stays a tree.
// Lines are `offset value` (decimal, byte offset in the GAS, 4 byte aligned), at most POKE_MAX words, each inside [u64 at 0x10, size) and not inside the last 16 bytes of a 128 byte block of that section.
static inline bool poke_plan_leaf(const std::string &text, const std::vector<unsigned char> &gas, std::vector<unsigned char> &after, std::string &report, std::string &err) {
    std::vector<PokeWord> p; if (text.find("sym ") != std::string::npos) { err = "no symbolic lines in leaf mode"; return false; }
    if (!poke_parse(text, p, err, &gas)) return false;
    unsigned long long root; unsigned nn; if (!poke_header(gas, root, nn, err)) return false;
    const unsigned long long leaf = poke_u64(gas, 0x10);
    if (leaf < root + 128ull * nn || leaf > gas.size() || (leaf & 127)) { err = "leaf section offset does not fit the image"; return false; }
    if (p.size() > POKE_MAX) { err = "poke count " + std::to_string(p.size()) + " (1 to " + std::to_string(POKE_MAX) + ")"; return false; }
    std::set<unsigned long long> seen;
    for (const PokeWord &w : p) {
        if (w.off & 3) { err = "misaligned offset " + std::to_string(w.off); return false; }
        if (w.off < leaf || w.off + 4 > gas.size()) { err = "offset outside the leaf section " + std::to_string(w.off); return false; }
        if (!seen.insert(w.off).second) { err = "offset twice " + std::to_string(w.off); return false; }
        if ((w.off - leaf) % 128 >= 112) { err = "offset inside the footer of a block (last 16 bytes) " + std::to_string(w.off); return false; }
    }
    after = gas; poke_apply(after, p);
    report = "poke (leaf mode): " + std::to_string(p.size()) + " words in the triangle block section, node region and header untouched";
    return true;
}

// WINDOW mode (BVH_7, 2026-12-07, model/predictions_bvh_window_tiling.md): the leaf window words of a node only. Allowed: word +0x14 of a node, only bits 24 to 27 may change (first reference in the first leaf block); the word at +0x24 + 8 s of a node (bytes 4 to 7 of slot s),
// only for a slot that is a leaf (byte 7 nonzero), only byte 7 may change and the new byte stays nonzero. Child pointers, boxes, +0x10 and +0x18 are never written, so the tree stays a tree. At most POKE_MAX words, 4 byte aligned, each inside the node region.
static inline bool poke_plan_window(const std::string &text, const std::vector<unsigned char> &gas, std::vector<unsigned char> &after, std::string &report, std::string &err) {
    std::vector<PokeWord> p; if (text.find("sym ") != std::string::npos) { err = "no symbolic lines in window mode"; return false; }
    if (!poke_parse(text, p, err, &gas)) return false;
    unsigned long long root; unsigned nn; if (!poke_header(gas, root, nn, err)) return false;
    if (p.size() > POKE_MAX) { err = "poke count " + std::to_string(p.size()) + " (1 to " + std::to_string(POKE_MAX) + ")"; return false; }
    std::set<unsigned long long> seen;
    for (const PokeWord &w : p) {
        if (w.off & 3) { err = "misaligned offset " + std::to_string(w.off); return false; }
        if (w.off < root || w.off + 4 > root + 128ull * nn) { err = "offset outside the node region " + std::to_string(w.off); return false; }
        if (!seen.insert(w.off).second) { err = "offset twice " + std::to_string(w.off); return false; }
        const unsigned long long node = root + (w.off - root) / 128 * 128, word = w.off - node; const uint32_t old = poke_u32(gas, w.off), nw = (uint32_t)w.val;
        if (word == 0x14) { if ((old ^ nw) & ~0x0f000000u) { err = "word +0x14: only bits 24 to 27 may change (offset " + std::to_string(w.off) + ")"; return false; } }
        else if (word >= 0x24 && word < 0x80 && ((word - 0x24) % 8) == 0) {
            if ((old ^ nw) & 0x00ffffffu) { err = "slot word: only byte 7 may change (offset " + std::to_string(w.off) + ")"; return false; }
            if ((old >> 24) == 0 || (nw >> 24) == 0) { err = "slot is not a leaf, or the new byte 7 is zero (offset " + std::to_string(w.off) + ")"; return false; }
        } else { err = "this word of a node may not be poked in window mode (offset " + std::to_string(w.off) + ")"; return false; }
    }
    after = gas; poke_apply(after, p);
    size_t r1, t1; std::string e1; if (poke_graph(after, r1, t1, e1) != POKE_TREE) { err = "the edit changed the tree structure (" + e1 + ")"; return false; }
    report = "poke (window mode): " + std::to_string(p.size()) + " words, tree unchanged (" + std::to_string(r1) + " nodes)";
    return true;
}

// PAD mode (BVH_7 part 3, 2026-12-07, model/predictions_pad_occupancy.md): bits 0 to 23 of node word +0x14 only (zero in every OptiX triangle GAS seen). Bits 24 to 31 of the word must stay as stored, no other word may be written, so the tree stays a tree.
static inline bool poke_plan_pad(const std::string &text, const std::vector<unsigned char> &gas, std::vector<unsigned char> &after, std::string &report, std::string &err) {
    std::vector<PokeWord> p; if (text.find("sym ") != std::string::npos) { err = "no symbolic lines in pad mode"; return false; }
    if (!poke_parse(text, p, err, &gas)) return false;
    unsigned long long root; unsigned nn; if (!poke_header(gas, root, nn, err)) return false;
    if (p.size() > POKE_MAX) { err = "poke count " + std::to_string(p.size()) + " (1 to " + std::to_string(POKE_MAX) + ")"; return false; }
    std::set<unsigned long long> seen;
    for (const PokeWord &w : p) {
        if (w.off & 3) { err = "misaligned offset " + std::to_string(w.off); return false; }
        if (w.off < root || w.off + 4 > root + 128ull * nn) { err = "offset outside the node region " + std::to_string(w.off); return false; }
        if (!seen.insert(w.off).second) { err = "offset twice " + std::to_string(w.off); return false; }
        if ((w.off - root) % 128 != 0x14) { err = "pad mode writes word +0x14 of a node only (offset " + std::to_string(w.off) + ")"; return false; }
        if ((poke_u32(gas, w.off) ^ (uint32_t)w.val) & 0xff000000u) { err = "pad mode: bits 24 to 31 of +0x14 must stay (offset " + std::to_string(w.off) + ")"; return false; }
    }
    after = gas; poke_apply(after, p);
    size_t r1, t1; std::string e1; if (poke_graph(after, r1, t1, e1) != POKE_TREE) { err = "the edit changed the tree structure (" + e1 + ")"; return false; }
    report = "poke (pad mode): " + std::to_string(p.size()) + " words (bits 0 to 23 of +0x14), tree unchanged (" + std::to_string(r1) + " nodes)";
    return true;
}
