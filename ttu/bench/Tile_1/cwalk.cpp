// Tile_1: exact CPU walk of a decoded OptiX custom primitive GAS. usage: cwalk GAS QUERIES.f32(3 floats per query) [OUT.i32: per query candidates, nodes visited]
// Node box rule (corrected spec, F680): slot box = origin + [lo, hi + 1] * 2^(e - 135) per axis, a query is inside when lo <= q <= hi + 1 steps (closed). Leaf slot primitives = low 3 bits of byte 7, 0 meaning 8 (F167).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
int main(int argc, char **argv)
{
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); size_t sz = ftell(f); fseek(f, 0, SEEK_SET); std::vector<uint8_t> g(sz); if (fread(g.data(), 1, sz, f) != sz) return 2; fclose(f);
    uint64_t root; uint32_t nn; memcpy(&root, &g[0x20], 8); memcpy(&nn, &g[0x58], 4); uint64_t leafsec; memcpy(&leafsec, &g[0x10], 8);
    // per node: origin, step, slots
    struct Sl { double lo[3], hi[3]; int kind; int cnt; uint64_t child; };
    std::vector<std::vector<Sl>> N(nn); std::vector<int> depth(nn, 0); long long leafprims = 0, leafslots = 0, maxdepth = 0, nodes_with_leaf = 0;
    std::vector<uint64_t> order; std::vector<int> dep; order.push_back(root); dep.push_back(1);
    for (size_t i = 0; i < order.size(); ++i) {
        uint64_t n = order[i]; float org[3]; memcpy(org, &g[n + 4], 12); double u[3]; for (int a = 0; a < 3; ++a) u[a] = std::ldexp(1.0, (int)g[n + 1 + a] - 135);
        int32_t rel; memcpy(&rel, &g[n + 0x1c], 4); int k = 0; bool haveleaf = false;
        for (int s = 0; s < 12; ++s) {
            const uint8_t *b = &g[n + 0x20 + 8 * s]; if (b[4] == 0xff && b[5] == 0 && b[6] == 0 && b[7] == 0) continue;
            Sl sl; for (int a = 0; a < 3; ++a) { sl.lo[a] = org[a] + b[2 * a] * u[a]; sl.hi[a] = org[a] + (b[2 * a + 1] + 1) * u[a]; }
            if (b[7] == 0) { sl.kind = 0; sl.child = n + 128ull * (rel + k); ++k; order.push_back(sl.child); dep.push_back(dep[i] + 1); sl.cnt = 0; }
            else { sl.kind = 1; sl.cnt = (b[7] & 7) ? (b[7] & 7) : 8; sl.child = 0; leafprims += sl.cnt; ++leafslots; haveleaf = true; maxdepth = std::max<long long>(maxdepth, dep[i]); }
            N[i].push_back(sl);
        }
        (void)haveleaf;
    }
    // map node offset -> index
    std::vector<std::pair<uint64_t, int>> idx; for (size_t i = 0; i < order.size(); ++i) idx.push_back({order[i], (int)i}); std::sort(idx.begin(), idx.end());
    auto find = [&](uint64_t o) { return std::lower_bound(idx.begin(), idx.end(), std::make_pair(o, -1))->second; };
    FILE *q = fopen(argv[2], "rb"); fseek(q, 0, SEEK_END); size_t nq = ftell(q) / 12; fseek(q, 0, SEEK_SET); std::vector<float> Q(nq * 3); if (fread(Q.data(), 4, nq * 3, q) != nq * 3) return 2; fclose(q);
    std::vector<int32_t> out(nq * 2); double sc = 0, sn = 0, sl = 0; std::vector<int> st;
    for (size_t i = 0; i < nq; ++i) {
        const double p[3] = {Q[3 * i], Q[3 * i + 1], Q[3 * i + 2]}; long long cand = 0, nodes = 0, slots = 0; st.clear(); st.push_back(0);
        while (!st.empty()) {
            int ni = st.back(); st.pop_back(); ++nodes;
            for (const Sl &s : N[ni]) {
                if (!(p[0] >= s.lo[0] && p[0] <= s.hi[0] && p[1] >= s.lo[1] && p[1] <= s.hi[1] && p[2] >= s.lo[2] && p[2] <= s.hi[2])) continue;
                if (s.kind) { cand += s.cnt; ++slots; } else st.push_back(find(s.child));
            }
        }
        out[2 * i] = (int32_t)cand; out[2 * i + 1] = (int32_t)nodes; sc += cand; sn += nodes; sl += slots;
    }
    printf("{\"nodes\": %u, \"bytes\": %zu, \"leaf_slots\": %lld, \"leaf_prims\": %lld, \"max_leaf_depth\": %lld, \"queries\": %zu, \"cand_per_query\": %.4f, \"nodes_visited_per_query\": %.4f, \"leaf_slots_hit_per_query\": %.4f, \"leaf_section_bytes\": %llu}\n", nn, sz, leafslots, leafprims, maxdepth, nq, sc / nq, sn / nq, sl / nq, (unsigned long long)(sz - leafsec));
    if (argc > 3) { FILE *o = fopen(argv[3], "wbx"); if (o) { fwrite(out.data(), 4, out.size(), o); fclose(o); } }
    return 0;
}
